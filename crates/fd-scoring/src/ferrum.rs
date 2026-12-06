//! Experimental FerrumScore S0: EFF-FF-inspired heavy-atom physical reference.
//! All distances in angstroms. Energy-like values use the source parameter units
//! (kcal/mol), but are NOT calibrated affinities or an external force field.
//! See docs/ferrumscore-effdock.md for the pinned source and scope.
use crate::custom::QuinticSwitch;
use crate::ferrum_interactions::{self, InteractionFeatures};
use fd_core::{EvalError, Vec3};
use std::collections::BTreeSet;

pub const PROFILE_ID: &str = "ferrum-s0-eff-ff-2.2-v1";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FerrumAtom {
    pub atomic_number: u8,
    pub position: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntraScale {
    Nonbonded,
    OneFour,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntraPair {
    pub a: usize,
    pub b: usize,
    pub scale: IntraScale,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhysicalTerms {
    pub inter_lj_repulsive: f64,
    pub inter_lj_attractive: f64,
    pub inter_steric_barrier: f64,
    pub intra_lj_repulsive: f64,
    pub intra_lj_attractive: f64,
}

impl PhysicalTerms {
    pub fn total(self) -> f64 {
        self.inter_lj_repulsive
            + self.inter_lj_attractive
            + self.inter_steric_barrier
            + self.intra_lj_repulsive
            + self.intra_lj_attractive
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PhysicalEvaluation {
    pub terms: PhysicalTerms,
    /// Derivatives dE/dx (not forces), in the supplied heavy-atom order.
    pub ligand_gradients: Vec<Vec3>,
}

/// Frozen heavy-element parameters shared by the FP64 and FP32 evaluators.
#[derive(Clone, Copy, Debug)]
pub struct ElementParameters {
    pub x: f64,
    pub depth: f64,
    pub radius: f64,
}

// Frozen ordinary main-group heavy-atom subset of EFF-FF 2.2.0.
// No metal/obstacle interpretation is inferred from element alone.
pub fn parameters(z: u8) -> Result<ElementParameters, EvalError> {
    let (x, depth, radius) = match z {
        5 => (4.083, 0.180, 1.92),
        6 => (3.851, 0.105, 1.70),
        7 => (3.660, 0.069, 1.55),
        8 => (3.500, 0.060, 1.52),
        9 => (3.364, 0.050, 1.47),
        14 => (4.295, 0.402, 2.10),
        15 => (4.147, 0.305, 1.80),
        16 => (4.035, 0.274, 1.80),
        17 => (3.947, 0.227, 1.75),
        34 => (4.205, 0.291, 1.90),
        35 => (4.189, 0.251, 1.85),
        53 => (4.500, 0.339, 1.98),
        _ => {
            return Err(EvalError::InvalidInput(
                "FerrumScore S0 unsupported heavy element (including metals)",
            ))
        }
    };
    Ok(ElementParameters { x, depth, radius })
}

fn validated_parameters(atoms: &[FerrumAtom]) -> Result<Vec<ElementParameters>, EvalError> {
    if atoms.is_empty() {
        return Err(EvalError::InvalidInput("FerrumScore requires heavy atoms"));
    }
    atoms
        .iter()
        .map(|atom| {
            if !atom.position.is_finite() {
                return Err(EvalError::NonFinite("FerrumScore position"));
            }
            parameters(atom.atomic_number)
        })
        .collect()
}

#[derive(Clone, Copy, Default)]
struct PairValue {
    repulsive: f64,
    attractive: f64,
    barrier: f64,
    derivative: f64,
}

/// Element-pair mixing, resolved once: `xx = x_a x_b`, `depth = sqrt(d_a d_b)`
/// and the intermolecular steric barrier window. Values use the same operation
/// order as the per-pair expressions they replace.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PairParameters {
    xx: f64,
    depth: f64,
    barrier_safe: f64,
    barrier_switch: QuinticSwitch,
}

impl PairParameters {
    fn new(a: ElementParameters, b: ElementParameters) -> Result<Self, EvalError> {
        let safe = 0.8 * (a.radius + b.radius);
        Ok(Self {
            xx: a.x * b.x,
            depth: (a.depth * b.depth).sqrt(),
            barrier_safe: safe,
            barrier_switch: QuinticSwitch::new(safe, safe + 0.5)?,
        })
    }
}

fn pair(
    p: &PairParameters,
    r: f64,
    scale: f64,
    inter: bool,
    switch: &QuinticSwitch,
) -> Result<PairValue, EvalError> {
    if !r.is_finite() {
        return Err(EvalError::NonFinite("FerrumScore pair distance"));
    }
    if r == 0.0 {
        return Err(EvalError::SingularGeometry("FerrumScore coincident atoms"));
    }
    let mut result = PairValue::default();
    if r < switch.r_off() {
        let rho2 = r * r + 0.75_f64.powi(2);
        let ratio6 = (p.xx / rho2).powi(3);
        let depth = p.depth * scale;
        let rep = depth * ratio6 * ratio6;
        let att = -2.0 * depth * ratio6;
        let (s, ds) = switch.value_and_derivative(r);
        result.repulsive = s * rep;
        result.attractive = s * att;
        result.derivative = ds * (rep + att) - s * r / rho2 * (12.0 * rep + 6.0 * att);
    }
    if inter {
        let barrier_switch = &p.barrier_switch;
        if r < barrier_switch.r_off() {
            let z = (p.barrier_safe - r) / 0.1;
            // Stable softplus and sigmoid for positive and negative z.
            let penetration = 0.1 * (z.max(0.0) + (-z.abs()).exp().ln_1p());
            let sigmoid = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let e = z.exp();
                e / (1.0 + e)
            };
            let (s, ds) = barrier_switch.value_and_derivative(r);
            result.barrier = 10.0 * penetration * penetration * s;
            result.derivative +=
                10.0 * penetration * penetration * ds - 20.0 * penetration * sigmoid * s;
        }
    }
    Ok(result)
}

/// Immutable S0 evaluation plan: the rigid receptor, ligand element identity,
/// resolved element-pair mixing and the checked intra-pair membership are
/// built once; each pose then only supplies ligand heavy-atom coordinates.
/// Receptor and ligand rows stay in their prepared heavy-atom order.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedPhysical {
    receptor_positions: Vec<Vec3>,
    receptor_types: Vec<usize>,
    ligand_types: Vec<usize>,
    type_count: usize,
    table: Vec<PairParameters>,
    intra_pairs: Vec<IntraPair>,
    switch: QuinticSwitch,
}

impl PreparedPhysical {
    /// Validate elements, coordinates and intra-pair membership. Ligand
    /// coordinates in `ligand` are checked only for finiteness here; poses are
    /// validated again on every [`Self::evaluate_into`].
    pub fn new(
        receptor: &[FerrumAtom],
        ligand: &[FerrumAtom],
        intra_pairs: &[IntraPair],
    ) -> Result<Self, EvalError> {
        let rec = validated_parameters(receptor)?;
        let lig = validated_parameters(ligand)?;
        let switch = QuinticSwitch::new(6.0, 8.0)?;
        let mut seen = BTreeSet::new();
        for p in intra_pairs {
            if p.a >= ligand.len() || p.b >= ligand.len() || p.a == p.b {
                return Err(EvalError::InvalidInput("invalid FerrumScore intra pair"));
            }
            if !seen.insert((p.a.min(p.b), p.a.max(p.b))) {
                return Err(EvalError::InvalidInput("duplicate FerrumScore intra pair"));
            }
        }
        let mut numbers: Vec<u8> = receptor
            .iter()
            .chain(ligand)
            .map(|a| a.atomic_number)
            .collect();
        numbers.sort_unstable();
        numbers.dedup();
        let type_of = |z: u8| numbers.binary_search(&z).expect("collected element");
        let mut representative = vec![None; numbers.len()];
        for (atom, params) in receptor.iter().zip(&rec).chain(ligand.iter().zip(&lig)) {
            representative[type_of(atom.atomic_number)] = Some(*params);
        }
        let type_count = numbers.len();
        let mut table = Vec::with_capacity(type_count * type_count);
        for a in &representative {
            for b in &representative {
                table.push(PairParameters::new(
                    a.expect("every type has an atom"),
                    b.expect("every type has an atom"),
                )?);
            }
        }
        Ok(Self {
            receptor_positions: receptor.iter().map(|a| a.position).collect(),
            receptor_types: receptor.iter().map(|a| type_of(a.atomic_number)).collect(),
            ligand_types: ligand.iter().map(|a| type_of(a.atomic_number)).collect(),
            type_count,
            table,
            intra_pairs: intra_pairs.to_vec(),
            switch,
        })
    }

    pub fn ligand_len(&self) -> usize {
        self.ligand_types.len()
    }

    /// Terms and `dE/dx` of the five S0 components at `ligand` heavy-atom
    /// positions. `gradients` is overwritten and must have `ligand_len()`
    /// entries; no allocation happens per call.
    pub fn evaluate_into(
        &self,
        ligand: &[Vec3],
        gradients: &mut [Vec3],
    ) -> Result<PhysicalTerms, EvalError> {
        if ligand.len() != self.ligand_types.len() || gradients.len() != ligand.len() {
            return Err(EvalError::Dimension {
                expected: self.ligand_types.len(),
                actual: ligand.len().min(gradients.len()),
            });
        }
        if ligand.iter().any(|p| !p.is_finite()) {
            return Err(EvalError::NonFinite("FerrumScore position"));
        }
        let n = self.type_count;
        let mut terms = PhysicalTerms::default();
        gradients.fill(Vec3::ZERO);
        for (i, &l) in ligand.iter().enumerate() {
            let row = self.ligand_types[i] * n;
            for (j, &p) in self.receptor_positions.iter().enumerate() {
                let delta = l - p;
                let r = delta.norm();
                let v = pair(
                    &self.table[row + self.receptor_types[j]],
                    r,
                    1.0,
                    true,
                    &self.switch,
                )?;
                terms.inter_lj_repulsive += v.repulsive;
                terms.inter_lj_attractive += v.attractive;
                terms.inter_steric_barrier += v.barrier;
                gradients[i] = gradients[i] + delta * (v.derivative / r);
            }
        }
        for p in &self.intra_pairs {
            let delta = ligand[p.a] - ligand[p.b];
            let r = delta.norm();
            let scale = match p.scale {
                IntraScale::Nonbonded => 1.0,
                IntraScale::OneFour => 0.5,
            };
            let v = pair(
                &self.table[self.ligand_types[p.a] * n + self.ligand_types[p.b]],
                r,
                scale,
                false,
                &self.switch,
            )?;
            terms.intra_lj_repulsive += v.repulsive;
            terms.intra_lj_attractive += v.attractive;
            let g = delta * (v.derivative / r);
            gradients[p.a] = gradients[p.a] + g;
            gradients[p.b] = gradients[p.b] - g;
        }
        if !terms.total().is_finite() || gradients.iter().any(|g| !g.is_finite()) {
            return Err(EvalError::NonFinite("FerrumScore physical evaluation"));
        }
        Ok(terms)
    }
}

/// FP64 direct reference. The rigid receptor has no returned gradients.
/// Intra-pair membership is explicit: the chemistry layer excludes 1-2/1-3
/// and fixed-distance pairs; variable 1-4 pairs receive scale 0.5.
/// No hidden crystal reference, box penalty, torsion correction or XS typing.
/// One-shot wrapper over [`PreparedPhysical`].
pub fn evaluate_s0(
    receptor: &[FerrumAtom],
    ligand: &[FerrumAtom],
    intra_pairs: &[IntraPair],
) -> Result<PhysicalEvaluation, EvalError> {
    let plan = PreparedPhysical::new(receptor, ligand, intra_pairs)?;
    let positions: Vec<Vec3> = ligand.iter().map(|a| a.position).collect();
    let mut ligand_gradients = vec![Vec3::ZERO; ligand.len()];
    let terms = plan.evaluate_into(&positions, &mut ligand_gradients)?;
    Ok(PhysicalEvaluation {
        terms,
        ligand_gradients,
    })
}

pub const S1_PROFILE_ID: &str = "ferrum-s1-eff-ff-2.2-int-1.6-partial-v1";

/// Energy components of the fixed-parameter S1 reference, kcal/mol.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct S1Terms {
    pub physical: PhysicalTerms,
    pub hydrophobic: f64,
    pub hydrogen_bond: f64,
    pub screened_formal_charge: f64,
}

impl S1Terms {
    pub fn interaction_total(self) -> f64 {
        self.hydrophobic + self.hydrogen_bond + self.screened_formal_charge
    }

    pub fn total(self) -> f64 {
        self.physical.total() + self.interaction_total()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct S1Evaluation {
    pub terms: S1Terms,
    /// Derivatives dE/dx (not forces) of [`S1Terms::total`], in heavy-atom order.
    pub ligand_gradients: Vec<Vec3>,
}

/// Fixed-parameter FerrumScore S1 (partial): S0 physical terms plus the EFF
/// hydrophobic, heavy-atom hydrogen-bond and screened formal-charge terms,
/// all with analytic ligand gradients. Pi stacking, cation-pi, halogen, metal
/// and torsion-strain terms are not part of this profile. Feature membership is
/// supplied by the caller; nothing is inferred from elements or XS labels.
pub fn evaluate_s1(
    receptor: &[FerrumAtom],
    ligand: &[FerrumAtom],
    intra_pairs: &[IntraPair],
    receptor_features: &InteractionFeatures,
    ligand_features: &InteractionFeatures,
) -> Result<S1Evaluation, EvalError> {
    let physical = evaluate_s0(receptor, ligand, intra_pairs)?;
    let interaction =
        ferrum_interactions::evaluate(receptor, ligand, receptor_features, ligand_features)?;
    let ligand_gradients: Vec<Vec3> = physical
        .ligand_gradients
        .iter()
        .zip(&interaction.ligand_gradients)
        .map(|(a, b)| *a + *b)
        .collect();
    let terms = S1Terms {
        physical: physical.terms,
        hydrophobic: interaction.hydrophobic,
        hydrogen_bond: interaction.hydrogen_bond,
        screened_formal_charge: interaction.screened_formal_charge,
    };
    if !terms.total().is_finite() || ligand_gradients.iter().any(|g| !g.is_finite()) {
        return Err(EvalError::NonFinite("FerrumScore S1 evaluation"));
    }
    Ok(S1Evaluation {
        terms,
        ligand_gradients,
    })
}
