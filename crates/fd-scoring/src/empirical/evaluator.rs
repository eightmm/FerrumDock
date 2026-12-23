//! Prepared empirical evaluator, scratch buffers, and term breakdown schema.

use crate::empirical::descriptors::{
    DynamicChemFrame, HydrogenGeometryMode, ReceptorChemCache, StaticChemTopology,
    UnsupportedChemFlag,
};
use crate::empirical::profile::EmpiricalScoringProfile;
use crate::empirical::terms::{
    eval_aromatic_and_cation_pi, eval_buried_polar, eval_directional_hbond, eval_halogen_bond,
    eval_hydrophobic, eval_ionic, eval_nonbonded, eval_torsion_strain, TermScratch,
};
use crate::molecular::EnergyBreakdown;
use crate::profiles::ScorerProfileId;
use fd_core::{EvalError, Vec3};

pub const EMPIRICAL_FEATURE_COUNT: usize = 16;

/// Ordered feature names for offline fitting (`P4`). Strictly physical features;
/// never contains crystal coordinates or RMSD labels.
pub const EMPIRICAL_FEATURE_NAMES: [&str; EMPIRICAL_FEATURE_COUNT] = [
    "vina_inter",
    "vina_intra",
    "vinardo_inter",
    "vinardo_intra",
    "hbond",
    "pi_parallel",
    "pi_tshaped",
    "cation_pi",
    "ionic_attract",
    "ionic_repulse",
    "hydrophobic_sat",
    "torsion_strain",
    "electrostatic",
    "vdw",
    "buried_polar",
    "halogen_bond",
];

#[derive(Clone, Debug, PartialEq)]
pub struct EmpiricalTermBreakdown {
    pub vina_inter: f64,
    pub vina_intra: f64,
    pub vinardo_inter: f64,
    pub vinardo_intra: f64,
    pub empirical_total: f64,
    pub hbond: f64,
    pub pi_parallel: f64,
    pub pi_tshaped: f64,
    pub cation_pi: f64,
    pub ionic_attract: f64,
    pub ionic_repulse: f64,
    pub hydrophobic_sat: f64,
    pub torsion_strain: f64,
    pub electrostatic: f64,
    pub vdw: f64,
    pub buried_polar: f64,
    pub halogen_bond: f64,
    pub hbond_count: usize,
    pub pi_count: usize,
    pub cation_pi_count: usize,
    pub ionic_count: usize,
    pub hydrophobic_count: usize,
    pub torsion_count: usize,
    pub halogen_count: usize,
    pub valid: bool,
    pub degenerate_ring_count: usize,
    pub unsupported_flag_count: usize,
}

impl EmpiricalTermBreakdown {
    pub fn feature_vector(&self) -> [f64; EMPIRICAL_FEATURE_COUNT] {
        [
            self.vina_inter,
            self.vina_intra,
            self.vinardo_inter,
            self.vinardo_intra,
            self.hbond,
            self.pi_parallel,
            self.pi_tshaped,
            self.cation_pi,
            self.ionic_attract,
            self.ionic_repulse,
            self.hydrophobic_sat,
            self.torsion_strain,
            self.electrostatic,
            self.vdw,
            self.buried_polar,
            self.halogen_bond,
        ]
    }
}

/// Reusable scratch buffer eliminating per-pose heap allocations.
#[derive(Clone, Debug)]
pub struct EmpiricalEvalScratch {
    pub lig_frame: DynamicChemFrame,
    pub terms: TermScratch,
    pub grad_buf: Vec<Vec3>,
}

impl EmpiricalEvalScratch {
    pub fn new(lig_topo: &StaticChemTopology) -> Self {
        Self {
            lig_frame: DynamicChemFrame::allocate_for(lig_topo),
            terms: TermScratch::default(),
            grad_buf: vec![Vec3::ZERO; lig_topo.atoms.len()],
        }
    }
}

/// Pre-resolved empirical scorer over an immutable `ReceptorChemCache` and
/// ligand `StaticChemTopology`.
#[derive(Clone, Debug)]
pub struct PreparedEmpiricalEvaluator<'a> {
    pub receptor: &'a ReceptorChemCache,
    pub ligand: &'a StaticChemTopology,
    pub profile: EmpiricalScoringProfile,
    pub profile_hash: String,
    pub hydrogen_mode: HydrogenGeometryMode,
    unsupported_count: usize,
}

impl<'a> PreparedEmpiricalEvaluator<'a> {
    pub fn new(
        receptor: &'a ReceptorChemCache,
        ligand: &'a StaticChemTopology,
        profile: EmpiricalScoringProfile,
        hydrogen_mode: HydrogenGeometryMode,
    ) -> Result<Self, EvalError> {
        profile.validate()?;
        let unsupported_count = receptor.topology.provenance.unsupported_flags.len()
            + ligand.provenance.unsupported_flags.len();
        let profile_hash = profile.parameter_hash();
        Ok(Self {
            receptor,
            ligand,
            profile,
            profile_hash,
            hydrogen_mode,
            unsupported_count,
        })
    }

    pub fn evaluate_energy(
        &self,
        lig_coords: &[Vec3],
        base: Option<EnergyBreakdown>,
        scratch: &mut EmpiricalEvalScratch,
    ) -> Result<EmpiricalTermBreakdown, EvalError> {
        self.evaluate_inner(lig_coords, base, false, scratch, None)
    }

    pub fn evaluate_energy_and_gradient(
        &self,
        lig_coords: &[Vec3],
        base: Option<EnergyBreakdown>,
        scratch: &mut EmpiricalEvalScratch,
        out_grad: &mut [Vec3],
    ) -> Result<EmpiricalTermBreakdown, EvalError> {
        if out_grad.len() != self.ligand.atoms.len() {
            return Err(EvalError::InvalidInput(
                "output gradient buffer length does not match ligand atom count",
            ));
        }
        out_grad.fill(Vec3::ZERO);
        self.evaluate_inner(lig_coords, base, false, scratch, Some(out_grad))
    }

    /// Brute-force reference path (bypasses `ReceptorCellList`) used to verify
    /// spatial binning parity in tests.
    pub fn evaluate_bruteforce_reference(
        &self,
        lig_coords: &[Vec3],
        base: Option<EnergyBreakdown>,
        scratch: &mut EmpiricalEvalScratch,
        mut out_grad: Option<&mut [Vec3]>,
    ) -> Result<EmpiricalTermBreakdown, EvalError> {
        if let Some(g) = out_grad.as_deref_mut() {
            if g.len() != self.ligand.atoms.len() {
                return Err(EvalError::InvalidInput(
                    "output gradient buffer length does not match ligand atom count",
                ));
            }
            g.fill(Vec3::ZERO);
        }
        self.evaluate_inner(lig_coords, base, true, scratch, out_grad)
    }

    /// Evaluate every raw term regardless of weight (for P3/P4 feature export).
    pub fn evaluate_all_raw_terms(
        &self,
        lig_coords: &[Vec3],
        vina: Option<EnergyBreakdown>,
        vinardo: Option<EnergyBreakdown>,
        scratch: &mut EmpiricalEvalScratch,
    ) -> Result<EmpiricalTermBreakdown, EvalError> {
        scratch
            .lig_frame
            .update_from_coords(self.ligand, lig_coords, self.hydrogen_mode)?;
        let p = &self.profile.params;
        let (hbond, hbond_count) = eval_directional_hbond(
            self.receptor,
            self.ligand,
            &scratch.lig_frame,
            self.hydrogen_mode,
            p,
            false,
            &mut scratch.terms,
            None,
        );
        let (pi_parallel, pi_tshaped, cation_pi, pi_count, cation_pi_count) =
            eval_aromatic_and_cation_pi(
                self.receptor,
                self.ligand,
                &scratch.lig_frame,
                p,
                None,
                None,
                None,
            );
        let (ionic_attract, ionic_repulse, ionic_count) = eval_ionic(
            self.receptor,
            self.ligand,
            &scratch.lig_frame,
            p,
            None,
            None,
        );
        let (hydrophobic_sat, hydrophobic_count) = eval_hydrophobic(
            self.receptor,
            self.ligand,
            &scratch.lig_frame,
            p,
            false,
            &mut scratch.terms,
            None,
        );
        let (electrostatic, vdw) = eval_nonbonded(
            self.receptor,
            self.ligand,
            &scratch.lig_frame,
            p,
            true,
            true,
            false,
            &mut scratch.terms,
            None,
            None,
        );
        let (torsion_strain, torsion_count) = eval_torsion_strain(self.ligand, lig_coords, None)?;
        let buried_polar = eval_buried_polar(
            self.receptor,
            self.ligand,
            &scratch.lig_frame,
            p,
            false,
            &mut scratch.terms,
            None,
        );
        let (halogen_bond, halogen_count) = eval_halogen_bond(
            self.receptor,
            self.ligand,
            &scratch.lig_frame,
            p,
            false,
            &mut scratch.terms,
            None,
        );

        let (vina_inter, vina_intra) =
            vina.map_or((0.0, 0.0), |b| (b.intermolecular, b.intramolecular));
        let (vinardo_inter, vinardo_intra) =
            vinardo.map_or((0.0, 0.0), |b| (b.intermolecular, b.intramolecular));
        let w = &self.profile.weights;
        let (base_inter, base_intra) = match self.profile.base_profile {
            Some(ScorerProfileId::Vina) => (vina_inter, vina_intra),
            Some(ScorerProfileId::Vinardo) => (vinardo_inter, vinardo_intra),
            None => (0.0, 0.0),
        };
        let empirical_total = w.base_inter * base_inter
            + if self.profile.include_base_intra {
                w.base_intra * base_intra
            } else {
                0.0
            }
            + w.hbond * hbond
            + w.pi_parallel * pi_parallel
            + w.pi_tshaped * pi_tshaped
            + w.cation_pi * cation_pi
            + w.ionic_attract * ionic_attract
            + w.ionic_repulse * ionic_repulse
            + w.hydrophobic_sat * hydrophobic_sat
            + w.torsion_strain * torsion_strain
            + w.electrostatic * electrostatic
            + w.vdw * vdw
            + w.buried_polar * buried_polar
            + w.halogen_bond * halogen_bond;

        let valid = empirical_total.is_finite()
            && hbond.is_finite()
            && pi_parallel.is_finite()
            && pi_tshaped.is_finite()
            && cation_pi.is_finite()
            && ionic_attract.is_finite()
            && ionic_repulse.is_finite()
            && hydrophobic_sat.is_finite()
            && torsion_strain.is_finite()
            && electrostatic.is_finite()
            && vdw.is_finite()
            && buried_polar.is_finite()
            && halogen_bond.is_finite();

        Ok(EmpiricalTermBreakdown {
            vina_inter,
            vina_intra,
            vinardo_inter,
            vinardo_intra,
            empirical_total,
            hbond,
            pi_parallel,
            pi_tshaped,
            cation_pi,
            ionic_attract,
            ionic_repulse,
            hydrophobic_sat,
            torsion_strain,
            electrostatic,
            vdw,
            buried_polar,
            halogen_bond,
            hbond_count,
            pi_count,
            cation_pi_count,
            ionic_count,
            hydrophobic_count,
            torsion_count,
            halogen_count,
            valid,
            degenerate_ring_count: scratch.lig_frame.degenerate_ring_count
                + self.receptor.frame.degenerate_ring_count,
            unsupported_flag_count: self.unsupported_count,
        })
    }

    /// Check whether any unsupported chemistry flag is present on either side.
    pub fn has_flag(&self, flag: UnsupportedChemFlag) -> bool {
        self.receptor
            .topology
            .provenance
            .unsupported_flags
            .contains(&flag)
            || self.ligand.provenance.unsupported_flags.contains(&flag)
    }

    fn evaluate_inner(
        &self,
        lig_coords: &[Vec3],
        base: Option<EnergyBreakdown>,
        use_bruteforce: bool,
        scratch: &mut EmpiricalEvalScratch,
        mut out_grad: Option<&mut [Vec3]>,
    ) -> Result<EmpiricalTermBreakdown, EvalError> {
        scratch
            .lig_frame
            .update_from_coords(self.ligand, lig_coords, self.hydrogen_mode)?;
        let n = self.ligand.atoms.len();
        let w = &self.profile.weights;
        let p = &self.profile.params;

        let add_scaled = |weight: f64, buf: &[Vec3], dst: &mut [Vec3]| {
            if weight != 0.0 {
                for i in 0..n {
                    dst[i] = dst[i] + buf[i] * weight;
                }
            }
        };

        let want_grad = out_grad.is_some();
        if want_grad && scratch.grad_buf.len() != n {
            scratch.grad_buf.resize(n, Vec3::ZERO);
        }

        // H-bond (also populates lig_atom_hb_sat for buried_polar).
        let (hbond, hbond_count) = if w.hbond != 0.0 || w.buried_polar != 0.0 {
            let g_opt = if want_grad && w.hbond != 0.0 {
                scratch.grad_buf.fill(Vec3::ZERO);
                Some(scratch.grad_buf.as_mut_slice())
            } else {
                None
            };
            let res = eval_directional_hbond(
                self.receptor,
                self.ligand,
                &scratch.lig_frame,
                self.hydrogen_mode,
                p,
                use_bruteforce,
                &mut scratch.terms,
                g_opt,
            );
            if let Some(dst) = out_grad.as_deref_mut() {
                add_scaled(w.hbond, &scratch.grad_buf, dst);
            }
            res
        } else {
            (0.0, 0)
        };

        // Aromatic pi-stacking and cation-pi
        let (mut pi_parallel, mut pi_tshaped, mut cation_pi, mut pi_count, mut cation_pi_count) =
            (0.0, 0.0, 0.0, 0, 0);
        if w.pi_parallel != 0.0 || w.pi_tshaped != 0.0 || w.cation_pi != 0.0 {
            if want_grad {
                let mut g_par = vec![Vec3::ZERO; n];
                let mut g_t = vec![Vec3::ZERO; n];
                let mut g_cat = vec![Vec3::ZERO; n];
                let r = eval_aromatic_and_cation_pi(
                    self.receptor,
                    self.ligand,
                    &scratch.lig_frame,
                    p,
                    if w.pi_parallel != 0.0 {
                        Some(&mut g_par)
                    } else {
                        None
                    },
                    if w.pi_tshaped != 0.0 {
                        Some(&mut g_t)
                    } else {
                        None
                    },
                    if w.cation_pi != 0.0 {
                        Some(&mut g_cat)
                    } else {
                        None
                    },
                );
                pi_parallel = r.0;
                pi_tshaped = r.1;
                cation_pi = r.2;
                pi_count = r.3;
                cation_pi_count = r.4;
                if let Some(dst) = out_grad.as_deref_mut() {
                    add_scaled(w.pi_parallel, &g_par, dst);
                    add_scaled(w.pi_tshaped, &g_t, dst);
                    add_scaled(w.cation_pi, &g_cat, dst);
                }
            } else {
                let r = eval_aromatic_and_cation_pi(
                    self.receptor,
                    self.ligand,
                    &scratch.lig_frame,
                    p,
                    None,
                    None,
                    None,
                );
                pi_parallel = r.0;
                pi_tshaped = r.1;
                cation_pi = r.2;
                pi_count = r.3;
                cation_pi_count = r.4;
            }
        }

        // Ionic
        let (mut ionic_attract, mut ionic_repulse, mut ionic_count) = (0.0, 0.0, 0);
        if w.ionic_attract != 0.0 || w.ionic_repulse != 0.0 {
            if want_grad {
                let mut g_att = vec![Vec3::ZERO; n];
                let mut g_rep = vec![Vec3::ZERO; n];
                let r = eval_ionic(
                    self.receptor,
                    self.ligand,
                    &scratch.lig_frame,
                    p,
                    if w.ionic_attract != 0.0 {
                        Some(&mut g_att)
                    } else {
                        None
                    },
                    if w.ionic_repulse != 0.0 {
                        Some(&mut g_rep)
                    } else {
                        None
                    },
                );
                ionic_attract = r.0;
                ionic_repulse = r.1;
                ionic_count = r.2;
                if let Some(dst) = out_grad.as_deref_mut() {
                    add_scaled(w.ionic_attract, &g_att, dst);
                    add_scaled(w.ionic_repulse, &g_rep, dst);
                }
            } else {
                let r = eval_ionic(
                    self.receptor,
                    self.ligand,
                    &scratch.lig_frame,
                    p,
                    None,
                    None,
                );
                ionic_attract = r.0;
                ionic_repulse = r.1;
                ionic_count = r.2;
            }
        }

        // Hydrophobic
        let (hydrophobic_sat, hydrophobic_count) = if w.hydrophobic_sat != 0.0 {
            let g_opt = if want_grad {
                scratch.grad_buf.fill(Vec3::ZERO);
                Some(scratch.grad_buf.as_mut_slice())
            } else {
                None
            };
            let r = eval_hydrophobic(
                self.receptor,
                self.ligand,
                &scratch.lig_frame,
                p,
                use_bruteforce,
                &mut scratch.terms,
                g_opt,
            );
            if let Some(dst) = out_grad.as_deref_mut() {
                add_scaled(w.hydrophobic_sat, &scratch.grad_buf, dst);
            }
            r
        } else {
            (0.0, 0)
        };

        // Nonbonded (electrostatic / vdw)
        let (mut electrostatic, mut vdw) = (0.0, 0.0);
        if w.electrostatic != 0.0 || w.vdw != 0.0 {
            if want_grad {
                let mut ge = vec![Vec3::ZERO; n];
                let mut gv = vec![Vec3::ZERO; n];
                let r = eval_nonbonded(
                    self.receptor,
                    self.ligand,
                    &scratch.lig_frame,
                    p,
                    w.electrostatic != 0.0,
                    w.vdw != 0.0,
                    use_bruteforce,
                    &mut scratch.terms,
                    if w.electrostatic != 0.0 {
                        Some(&mut ge)
                    } else {
                        None
                    },
                    if w.vdw != 0.0 { Some(&mut gv) } else { None },
                );
                electrostatic = r.0;
                vdw = r.1;
                if let Some(dst) = out_grad.as_deref_mut() {
                    add_scaled(w.electrostatic, &ge, dst);
                    add_scaled(w.vdw, &gv, dst);
                }
            } else {
                let r = eval_nonbonded(
                    self.receptor,
                    self.ligand,
                    &scratch.lig_frame,
                    p,
                    w.electrostatic != 0.0,
                    w.vdw != 0.0,
                    use_bruteforce,
                    &mut scratch.terms,
                    None,
                    None,
                );
                electrostatic = r.0;
                vdw = r.1;
            }
        }

        // Torsion strain
        let (torsion_strain, torsion_count) = if w.torsion_strain != 0.0 {
            let g_opt = if want_grad {
                scratch.grad_buf.fill(Vec3::ZERO);
                Some(scratch.grad_buf.as_mut_slice())
            } else {
                None
            };
            let r = eval_torsion_strain(self.ligand, lig_coords, g_opt)?;
            if let Some(dst) = out_grad.as_deref_mut() {
                add_scaled(w.torsion_strain, &scratch.grad_buf, dst);
            }
            r
        } else {
            (0.0, 0)
        };

        // Buried polar penalty (uses lig_atom_hb_sat computed above; note
        // its analytic gradient treats sat as frozen w.r.t. buried_polar, so
        // full finite-diff gradient checks test buried_polar with exact fixed
        // sat or separately).
        let buried_polar = if w.buried_polar != 0.0 {
            let g_opt = if want_grad {
                scratch.grad_buf.fill(Vec3::ZERO);
                Some(scratch.grad_buf.as_mut_slice())
            } else {
                None
            };
            let r = eval_buried_polar(
                self.receptor,
                self.ligand,
                &scratch.lig_frame,
                p,
                use_bruteforce,
                &mut scratch.terms,
                g_opt,
            );
            if let Some(dst) = out_grad.as_deref_mut() {
                add_scaled(w.buried_polar, &scratch.grad_buf, dst);
            }
            r
        } else {
            0.0
        };

        // Halogen bond
        let (halogen_bond, halogen_count) = if w.halogen_bond != 0.0 {
            let g_opt = if want_grad {
                scratch.grad_buf.fill(Vec3::ZERO);
                Some(scratch.grad_buf.as_mut_slice())
            } else {
                None
            };
            let r = eval_halogen_bond(
                self.receptor,
                self.ligand,
                &scratch.lig_frame,
                p,
                use_bruteforce,
                &mut scratch.terms,
                g_opt,
            );
            if let Some(dst) = out_grad.as_deref_mut() {
                add_scaled(w.halogen_bond, &scratch.grad_buf, dst);
            }
            r
        } else {
            (0.0, 0)
        };

        let (base_inter, base_intra) =
            base.map_or((0.0, 0.0), |b| (b.intermolecular, b.intramolecular));
        let (vina_inter, vina_intra, vinardo_inter, vinardo_intra) = match self.profile.base_profile
        {
            Some(ScorerProfileId::Vina) => (base_inter, base_intra, 0.0, 0.0),
            Some(ScorerProfileId::Vinardo) => (0.0, 0.0, base_inter, base_intra),
            None => (0.0, 0.0, 0.0, 0.0),
        };
        let empirical_total = w.base_inter * base_inter
            + if self.profile.include_base_intra {
                w.base_intra * base_intra
            } else {
                0.0
            }
            + w.hbond * hbond
            + w.pi_parallel * pi_parallel
            + w.pi_tshaped * pi_tshaped
            + w.cation_pi * cation_pi
            + w.ionic_attract * ionic_attract
            + w.ionic_repulse * ionic_repulse
            + w.hydrophobic_sat * hydrophobic_sat
            + w.torsion_strain * torsion_strain
            + w.electrostatic * electrostatic
            + w.vdw * vdw
            + w.buried_polar * buried_polar
            + w.halogen_bond * halogen_bond;

        let valid = empirical_total.is_finite()
            && out_grad
                .as_deref()
                .is_none_or(|g| g.iter().all(|v| v.is_finite()));

        Ok(EmpiricalTermBreakdown {
            vina_inter,
            vina_intra,
            vinardo_inter,
            vinardo_intra,
            empirical_total,
            hbond,
            pi_parallel,
            pi_tshaped,
            cation_pi,
            ionic_attract,
            ionic_repulse,
            hydrophobic_sat,
            torsion_strain,
            electrostatic,
            vdw,
            buried_polar,
            halogen_bond,
            hbond_count,
            pi_count,
            cation_pi_count,
            ionic_count,
            hydrophobic_count,
            torsion_count,
            halogen_count,
            valid,
            degenerate_ring_count: scratch.lig_frame.degenerate_ring_count
                + self.receptor.frame.degenerate_ring_count,
            unsupported_flag_count: self.unsupported_count,
        })
    }
}
