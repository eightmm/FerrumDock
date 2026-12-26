//! Prepared empirical evaluator, scratch buffers, and term breakdown schema.

use crate::empirical::descriptors::{
    DynamicChemFrame, HydrogenGeometryMode, ReceptorChemCache, StaticChemTopology,
    UnsupportedChemFlag,
};
use crate::empirical::profile::EmpiricalScoringProfile;
use crate::empirical::terms::{
    eval_aromatic_and_cation_pi, eval_buried_polar, eval_directional_hbond, eval_halogen_bond,
    eval_hbond_geom_resid, eval_hydrophobic, eval_ionic, eval_metal_coord, eval_nonbonded,
    eval_pb_wall, eval_torsion_strain, TermScratch,
};
use crate::molecular::{
    EnergyBreakdown, EvaluationMode, GridEvalScratch, MolecularSystem, PreparedDirectEvaluator,
};
use crate::profiles::ScorerProfileId;
use crate::restraints::RestraintSet;
use fd_core::{EvalError, Pose, Vec3};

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
    /// R2 PoseBusters Pauli hard-wall (`gamma = 0.76`, `>= 0`).
    pub pb_wall: f64,
    /// R2 minimum relative heavy-atom intermolecular distance `r_ij / (R_i + R_j)`.
    pub rho_min: f64,
    /// R3 saturated first-shell metal coordination (`<= 0`, `0.0` on non-metal receptors).
    pub metal_coord: f64,
    /// R4a one-sided flexible-OH cone-max Vina H-bond geometric cancellation residual (`>= 0`).
    pub hbond_geom_resid: f64,
    /// R4a permutation-invariant torsion strain hinge `max(0, torsion_strain - 2.0)` (`>= 0`).
    pub torsion_strain_hinge: f64,
    pub hbond_count: usize,
    pub pi_count: usize,
    pub cation_pi_count: usize,
    pub ionic_count: usize,
    pub hydrophobic_count: usize,
    pub torsion_count: usize,
    pub halogen_count: usize,
    pub metal_count: usize,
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
        self.evaluate_inner(lig_coords, base, None, false, scratch, None)
    }

    pub fn evaluate_energy_with_bases(
        &self,
        lig_coords: &[Vec3],
        base: Option<EnergyBreakdown>,
        vinardo: Option<EnergyBreakdown>,
        scratch: &mut EmpiricalEvalScratch,
    ) -> Result<EmpiricalTermBreakdown, EvalError> {
        self.evaluate_inner(lig_coords, base, vinardo, false, scratch, None)
    }

    /// Evaluate the Cartesian gradient of the empirical total. For weighted
    /// direct scores use [`PreparedEmpiricalPoseEvaluator`], which computes
    /// their gradients too. A nonzero buried-polar weight supports ranking only.
    pub fn evaluate_energy_and_gradient(
        &self,
        lig_coords: &[Vec3],
        base: Option<EnergyBreakdown>,
        scratch: &mut EmpiricalEvalScratch,
        out_grad: &mut [Vec3],
    ) -> Result<EmpiricalTermBreakdown, EvalError> {
        self.evaluate_energy_and_gradient_with_bases(lig_coords, base, None, scratch, out_grad)
    }

    pub fn evaluate_energy_and_gradient_with_bases(
        &self,
        lig_coords: &[Vec3],
        base: Option<EnergyBreakdown>,
        vinardo: Option<EnergyBreakdown>,
        scratch: &mut EmpiricalEvalScratch,
        out_grad: &mut [Vec3],
    ) -> Result<EmpiricalTermBreakdown, EvalError> {
        self.check_cartesian_bases(base, vinardo)?;
        self.evaluate_inner(lig_coords, base, vinardo, false, scratch, Some(out_grad))
    }

    fn check_cartesian_bases(
        &self,
        base: Option<EnergyBreakdown>,
        vinardo: Option<EnergyBreakdown>,
    ) -> Result<(), EvalError> {
        let w = &self.profile.weights;
        let weighted_base =
            w.base_inter != 0.0 || (self.profile.include_base_intra && w.base_intra != 0.0);
        if (base.is_some() && weighted_base)
            || (vinardo.is_some() && self.profile.uses_vinardo_blend())
        {
            return Err(EvalError::InvalidInput(
                "weighted base energies require direct gradients from PreparedEmpiricalPoseEvaluator",
            ));
        }
        Ok(())
    }

    /// Brute-force reference path (bypasses `ReceptorCellList`) used to verify
    /// spatial binning parity in tests.
    pub fn evaluate_bruteforce_reference(
        &self,
        lig_coords: &[Vec3],
        base: Option<EnergyBreakdown>,
        scratch: &mut EmpiricalEvalScratch,
        out_grad: Option<&mut [Vec3]>,
    ) -> Result<EmpiricalTermBreakdown, EvalError> {
        if out_grad.is_some() {
            self.check_cartesian_bases(base, None)?;
        }
        self.evaluate_inner(lig_coords, base, None, true, scratch, out_grad)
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
        let (pb_wall, rho_min) = eval_pb_wall(
            self.receptor,
            self.ligand,
            &scratch.lig_frame,
            0.76,
            false,
            &mut scratch.terms,
            None,
        );
        let (metal_coord, metal_count) =
            eval_metal_coord(self.receptor, self.ligand, &scratch.lig_frame, None);
        let hbond_geom_resid = eval_hbond_geom_resid(
            self.receptor,
            self.ligand,
            &scratch.lig_frame,
            self.hydrogen_mode,
            false,
            &mut scratch.terms,
            None,
        );
        let torsion_strain_hinge = (torsion_strain - 2.0).max(0.0);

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
            + w.vinardo_inter * vinardo_inter
            + if self.profile.include_base_intra {
                w.vinardo_intra * vinardo_intra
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
            + w.halogen_bond * halogen_bond
            + w.pb_wall * pb_wall
            + w.metal_coord * metal_coord
            + w.hbond_geom_resid * hbond_geom_resid
            + w.torsion_strain_hinge * torsion_strain_hinge;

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
            && halogen_bond.is_finite()
            && pb_wall.is_finite()
            && metal_coord.is_finite()
            && hbond_geom_resid.is_finite()
            && torsion_strain_hinge.is_finite();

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
            pb_wall,
            rho_min,
            metal_coord,
            hbond_geom_resid,
            torsion_strain_hinge,
            hbond_count,
            pi_count,
            cation_pi_count,
            ionic_count,
            hydrophobic_count,
            torsion_count,
            halogen_count,
            metal_count,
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

    /// Experimental secondary ordering key, not a reported energy or gradient.
    /// Call only on the leading feasible poses selected by Core v1.
    pub fn core_v1_ms3_key(
        &self,
        core_score: f64,
        coords: &[Vec3],
        scratch: &mut EmpiricalEvalScratch,
    ) -> Result<f64, EvalError> {
        scratch
            .lig_frame
            .update_from_coords(self.ligand, coords, self.hydrogen_mode)?;
        let (strain, _) = eval_torsion_strain(self.ligand, coords, None)?;
        let (metal, _) = eval_metal_coord(self.receptor, self.ligand, &scratch.lig_frame, None);
        let key = core_score + 1.125 * metal + 0.0625 * strain;
        if !key.is_finite() {
            return Err(EvalError::NonFinite("core-v1-ms3 ordering key"));
        }
        Ok(key)
    }

    fn evaluate_inner(
        &self,
        lig_coords: &[Vec3],
        base: Option<EnergyBreakdown>,
        vinardo: Option<EnergyBreakdown>,
        use_bruteforce: bool,
        scratch: &mut EmpiricalEvalScratch,
        mut out_grad: Option<&mut [Vec3]>,
    ) -> Result<EmpiricalTermBreakdown, EvalError> {
        if self.profile.uses_vinardo_blend() && vinardo.is_none() {
            return Err(EvalError::InvalidInput(
                "empirical profile with vinardo weights requires Vinardo base energy",
            ));
        }
        let n = self.ligand.atoms.len();
        let w = &self.profile.weights;
        let p = &self.profile.params;
        if let Some(g) = out_grad.as_deref() {
            if g.len() != n {
                return Err(EvalError::InvalidInput(
                    "output gradient buffer length does not match ligand atom count",
                ));
            }
            if w.buried_polar != 0.0 {
                return Err(EvalError::InvalidInput(
                    "buried_polar gradients require the hydrogen-bond saturation derivative",
                ));
            }
        }
        scratch
            .lig_frame
            .update_from_coords(self.ligand, lig_coords, self.hydrogen_mode)?;
        if let Some(g) = out_grad.as_deref_mut() {
            g.fill(Vec3::ZERO);
        }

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

        // Torsion strain & R4a torsion strain hinge (max(0, E_strain - 2.0))
        let (torsion_strain, torsion_count) =
            if w.torsion_strain != 0.0 || w.torsion_strain_hinge != 0.0 {
                let g_opt = if want_grad {
                    scratch.grad_buf.fill(Vec3::ZERO);
                    Some(scratch.grad_buf.as_mut_slice())
                } else {
                    None
                };
                let r = eval_torsion_strain(self.ligand, lig_coords, g_opt)?;
                if let Some(dst) = out_grad.as_deref_mut() {
                    let eff_w = w.torsion_strain
                        + if r.0 > 2.0 {
                            w.torsion_strain_hinge
                        } else {
                            0.0
                        };
                    add_scaled(eff_w, &scratch.grad_buf, dst);
                }
                r
            } else {
                (0.0, 0)
            };
        let torsion_strain_hinge = (torsion_strain - 2.0).max(0.0);

        // Ranking uses the hydrogen-bond satisfaction computed above.
        let buried_polar = if w.buried_polar != 0.0 {
            eval_buried_polar(
                self.receptor,
                self.ligand,
                &scratch.lig_frame,
                p,
                use_bruteforce,
                &mut scratch.terms,
                None,
            )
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

        // R2: PB Pauli hard-wall (gamma = 0.76)
        let (pb_wall, rho_min) = if w.pb_wall != 0.0 {
            let g_opt = if want_grad {
                scratch.grad_buf.fill(Vec3::ZERO);
                Some(scratch.grad_buf.as_mut_slice())
            } else {
                None
            };
            let r = eval_pb_wall(
                self.receptor,
                self.ligand,
                &scratch.lig_frame,
                0.76,
                use_bruteforce,
                &mut scratch.terms,
                g_opt,
            );
            if let Some(dst) = out_grad.as_deref_mut() {
                add_scaled(w.pb_wall, &scratch.grad_buf, dst);
            }
            r
        } else {
            (0.0, f64::INFINITY)
        };

        // R3: Saturated first-shell metal coordination (inert on non-metal receptors)
        let (metal_coord, metal_count) = if w.metal_coord != 0.0 {
            let g_opt = if want_grad {
                scratch.grad_buf.fill(Vec3::ZERO);
                Some(scratch.grad_buf.as_mut_slice())
            } else {
                None
            };
            let r = eval_metal_coord(self.receptor, self.ligand, &scratch.lig_frame, g_opt);
            if let Some(dst) = out_grad.as_deref_mut() {
                add_scaled(w.metal_coord, &scratch.grad_buf, dst);
            }
            r
        } else {
            (0.0, 0)
        };

        // R4a: One-sided flexible-OH cone-max Vina H-bond geometric cancellation residual
        let hbond_geom_resid = if w.hbond_geom_resid != 0.0 {
            let g_opt = if want_grad {
                scratch.grad_buf.fill(Vec3::ZERO);
                Some(scratch.grad_buf.as_mut_slice())
            } else {
                None
            };
            let r = eval_hbond_geom_resid(
                self.receptor,
                self.ligand,
                &scratch.lig_frame,
                self.hydrogen_mode,
                use_bruteforce,
                &mut scratch.terms,
                g_opt,
            );
            if let Some(dst) = out_grad.as_deref_mut() {
                add_scaled(w.hbond_geom_resid, &scratch.grad_buf, dst);
            }
            r
        } else {
            0.0
        };

        let (base_inter, base_intra) =
            base.map_or((0.0, 0.0), |b| (b.intermolecular, b.intramolecular));
        let (blend_vinardo_inter, blend_vinardo_intra) =
            vinardo.map_or((0.0, 0.0), |b| (b.intermolecular, b.intramolecular));
        let (vina_inter, vina_intra, vinardo_inter, vinardo_intra) = match self.profile.base_profile
        {
            Some(ScorerProfileId::Vina) => (
                base_inter,
                base_intra,
                blend_vinardo_inter,
                blend_vinardo_intra,
            ),
            Some(ScorerProfileId::Vinardo) => (0.0, 0.0, base_inter, base_intra),
            None => (0.0, 0.0, blend_vinardo_inter, blend_vinardo_intra),
        };
        let empirical_total = w.base_inter * base_inter
            + if self.profile.include_base_intra {
                w.base_intra * base_intra
            } else {
                0.0
            }
            + w.vinardo_inter * vinardo_inter
            + if self.profile.include_base_intra {
                w.vinardo_intra * vinardo_intra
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
            + w.halogen_bond * halogen_bond
            + w.pb_wall * pb_wall
            + w.metal_coord * metal_coord
            + w.hbond_geom_resid * hbond_geom_resid
            + w.torsion_strain_hinge * torsion_strain_hinge;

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
            pb_wall,
            rho_min,
            metal_coord,
            hbond_geom_resid,
            torsion_strain_hinge,
            hbond_count,
            pi_count,
            cation_pi_count,
            ionic_count,
            hydrophobic_count,
            torsion_count,
            halogen_count,
            metal_count,
            valid,
            degenerate_ring_count: scratch.lig_frame.degenerate_ring_count
                + self.receptor.frame.degenerate_ring_count,
            unsupported_flag_count: self.unsupported_count,
        })
    }
}

/// Reusable scratch buffers for [`PreparedEmpiricalPoseEvaluator`], avoiding
/// per-pose heap allocations during local optimization.
#[derive(Clone, Debug)]
pub struct EmpiricalPoseEvalScratch {
    pub direct: GridEvalScratch,
    pub vinardo_direct: GridEvalScratch,
    pub empirical: EmpiricalEvalScratch,
    pub atom_coords: Vec<Vec3>,
    pub total_atom_grad: Vec<Vec3>,
    pub emp_atom_grad: Vec<Vec3>,
    pub intra_atom_grad: Vec<Vec3>,
    pub param_gradient: Vec<f64>,
}

impl EmpiricalPoseEvalScratch {
    pub fn new(lig_topo: &StaticChemTopology) -> Self {
        let n = lig_topo.atoms.len();
        Self {
            direct: GridEvalScratch::new(),
            vinardo_direct: GridEvalScratch::new(),
            empirical: EmpiricalEvalScratch::new(lig_topo),
            atom_coords: vec![Vec3::ZERO; n],
            total_atom_grad: vec![Vec3::ZERO; n],
            emp_atom_grad: vec![Vec3::ZERO; n],
            intra_atom_grad: vec![Vec3::ZERO; n],
            param_gradient: Vec::new(),
        }
    }
}

/// Owned evaluation result for one pose under [`PreparedEmpiricalPoseEvaluator`].
#[derive(Clone, Debug, PartialEq)]
pub struct EmpiricalPoseEvaluation {
    /// Exact direct Vina/Vinardo breakdown at the evaluated pose.
    pub direct_breakdown: EnergyBreakdown,
    /// Empirical term breakdown including `empirical_total`.
    pub empirical_breakdown: EmpiricalTermBreakdown,
    /// Full optimization objective:
    /// `empirical_total + direct_breakdown.box_penalty + direct_breakdown.constraint_penalty`.
    pub total_objective: f64,
    /// All ligand atom coordinates in prepared order.
    pub atom_coords: Vec<Vec3>,
    /// Exact analytic gradient with respect to the [`Pose::retract`] increment at zero.
    pub param_gradient: Vec<f64>,
}

/// Combined direct Vina/Vinardo + empirical pose evaluator with exact analytic
/// Cartesian gradients projected into [`fd_core::MolecularKinematics`] pose DOFs
/// (translation, SO(3) rotation, and all active ligand torsions).
///
/// The optimized objective is:
/// `w_inter * E_inter + w_intra * E_intra + E_box + E_restraint + sum_t w_t * E_t(x)`.
///
/// Requires `w_buried_polar == 0.0` so the analytic gradient is exact everywhere
/// away from piecewise kinks.
#[derive(Clone, Debug)]
pub struct PreparedEmpiricalPoseEvaluator<'a> {
    system: &'a MolecularSystem,
    direct: PreparedDirectEvaluator<'a>,
    vinardo_system: Option<&'a MolecularSystem>,
    vinardo_direct: Option<PreparedDirectEvaluator<'a>>,
    empirical: PreparedEmpiricalEvaluator<'a>,
    has_restraints: bool,
}

impl<'a> PreparedEmpiricalPoseEvaluator<'a> {
    pub fn new(
        system: &'a MolecularSystem,
        receptor: &'a ReceptorChemCache,
        ligand: &'a StaticChemTopology,
        profile: EmpiricalScoringProfile,
        hydrogen_mode: HydrogenGeometryMode,
    ) -> Result<Self, EvalError> {
        let direct = PreparedDirectEvaluator::new(system)?;
        let empirical = PreparedEmpiricalEvaluator::new(receptor, ligand, profile, hydrogen_mode)?;
        if system.kinematics.reference_coords().len() != ligand.atoms.len() {
            return Err(EvalError::InvalidInput(
                "molecular system atom count does not match empirical ligand topology",
            ));
        }
        if empirical.profile.weights.buried_polar != 0.0 {
            return Err(EvalError::InvalidInput(
                "empirical pose optimization requires buried_polar weight == 0.0 for exact analytic gradients",
            ));
        }
        if let Some(base) = empirical.profile.base_profile {
            if base != system.scoring_profile() {
                return Err(EvalError::InvalidInput(
                    "empirical profile base_profile does not match MolecularSystem scoring_profile",
                ));
            }
        }
        Ok(Self {
            system,
            direct,
            vinardo_system: None,
            vinardo_direct: None,
            empirical,
            has_restraints: false,
        })
    }

    /// Attach a matching Vinardo [`MolecularSystem`] for profiles with explicit
    /// Vinardo blend weights (`core_v2`: `0.75 * Vina + 0.25 * Vinardo`).
    pub fn with_vinardo_system(
        mut self,
        vinardo_system: &'a MolecularSystem,
    ) -> Result<Self, EvalError> {
        if vinardo_system.scoring_profile() != ScorerProfileId::Vinardo {
            return Err(EvalError::InvalidInput(
                "with_vinardo_system requires a Vinardo MolecularSystem",
            ));
        }
        if vinardo_system.kinematics.reference_coords().len() != self.ligand_atom_count()
            || vinardo_system.kinematics.joints().len() != self.system.kinematics.joints().len()
        {
            return Err(EvalError::InvalidInput(
                "Vinardo MolecularSystem kinematics do not match base system",
            ));
        }
        self.vinardo_direct = Some(PreparedDirectEvaluator::new(vinardo_system)?);
        self.vinardo_system = Some(vinardo_system);
        Ok(self)
    }

    /// Attach validated distance restraints. Supported when `w_base_inter == 1.0`.
    pub fn with_restraints(mut self, restraints: &'a RestraintSet) -> Result<Self, EvalError> {
        let w_inter = if self.empirical.profile.base_profile.is_some() {
            self.empirical.profile.weights.base_inter
        } else {
            0.0
        };
        if (w_inter - 1.0).abs() > 0.0 {
            return Err(EvalError::InvalidInput(
                "empirical pose optimization with restraints requires w_base_inter == 1.0",
            ));
        }
        self.direct = self.direct.with_restraints(restraints)?;
        self.has_restraints = true;
        Ok(self)
    }

    pub fn system(&self) -> &'a MolecularSystem {
        self.system
    }

    pub fn empirical(&self) -> &PreparedEmpiricalEvaluator<'a> {
        &self.empirical
    }

    /// Evaluate combined direct + empirical energy and exact pose-DOF gradient
    /// for `pose` (in `system.kinematics` coordinates).
    pub fn evaluate_pose_with_scratch(
        &self,
        pose: &Pose,
        scratch: &mut EmpiricalPoseEvalScratch,
    ) -> Result<EmpiricalPoseEvaluation, EvalError> {
        let n = self.ligand_atom_count();
        let w = &self.empirical.profile.weights;
        let w_inter = if self.empirical.profile.base_profile.is_some() {
            w.base_inter
        } else {
            0.0
        };
        let w_intra = if self.empirical.profile.base_profile.is_some()
            && self.empirical.profile.include_base_intra
        {
            w.base_intra
        } else {
            0.0
        };

        scratch.total_atom_grad.resize(n, Vec3::ZERO);
        scratch.emp_atom_grad.resize(n, Vec3::ZERO);
        scratch.atom_coords.resize(n, Vec3::ZERO);

        let direct_breakdown = if w_inter == 0.0 && !self.has_restraints {
            // Pure empirical profile (no Vina base): avoid receptor pair loop while
            // preserving exact box penalty and optional intramolecular term.
            self.system
                .kinematics
                .apply_pose(pose, &mut scratch.atom_coords)?;
            scratch.total_atom_grad.fill(Vec3::ZERO);
            let mut box_penalty = 0.0;
            for site in &self.system.ligand_sites {
                let idx = site.atom_index;
                let (e_box, g_box) = self.system.search_box.penalty(scratch.atom_coords[idx]);
                box_penalty += e_box;
                scratch.total_atom_grad[idx] = scratch.total_atom_grad[idx] + g_box;
            }
            let mut intramolecular = 0.0;
            if w_intra != 0.0 {
                for &(a, b) in &self.system.intra_pairs {
                    let (left, right) =
                        (&self.system.ligand_sites[a], &self.system.ligand_sites[b]);
                    let pair = self.system.scorer.evaluate(
                        &left.site_at(scratch.atom_coords[left.atom_index]),
                        &right.site_at(scratch.atom_coords[right.atom_index]),
                    )?;
                    intramolecular += pair.energy;
                    scratch.total_atom_grad[left.atom_index] =
                        scratch.total_atom_grad[left.atom_index] + pair.gradient_left * w_intra;
                    scratch.total_atom_grad[right.atom_index] =
                        scratch.total_atom_grad[right.atom_index] + pair.gradient_right * w_intra;
                }
            }
            EnergyBreakdown {
                intermolecular: 0.0,
                intramolecular,
                box_penalty,
                constraint_penalty: 0.0,
                search_objective: intramolecular + box_penalty,
                evaluation_mode: EvaluationMode::Direct,
            }
        } else {
            let direct_view = self
                .direct
                .evaluate_pose_with_scratch(pose, &mut scratch.direct)?;
            scratch.atom_coords.copy_from_slice(direct_view.atom_coords);
            scratch
                .total_atom_grad
                .copy_from_slice(direct_view.atom_gradients);

            if (w_inter - 1.0).abs() == 0.0 {
                if (w_intra - 1.0).abs() > 0.0 {
                    let delta_intra = w_intra - 1.0;
                    for &(a, b) in &self.system.intra_pairs {
                        let (left, right) =
                            (&self.system.ligand_sites[a], &self.system.ligand_sites[b]);
                        let pair = self.system.scorer.evaluate(
                            &left.site_at(scratch.atom_coords[left.atom_index]),
                            &right.site_at(scratch.atom_coords[right.atom_index]),
                        )?;
                        scratch.total_atom_grad[left.atom_index] = scratch.total_atom_grad
                            [left.atom_index]
                            + pair.gradient_left * delta_intra;
                        scratch.total_atom_grad[right.atom_index] = scratch.total_atom_grad
                            [right.atom_index]
                            + pair.gradient_right * delta_intra;
                    }
                }
            } else {
                // Separate inter, intra, and box gradients so arbitrary w_inter/w_intra
                // remain exact (restraints are disallowed for w_inter != 1.0 in with_restraints).
                scratch.intra_atom_grad.resize(n, Vec3::ZERO);
                scratch.intra_atom_grad.fill(Vec3::ZERO);
                for &(a, b) in &self.system.intra_pairs {
                    let (left, right) =
                        (&self.system.ligand_sites[a], &self.system.ligand_sites[b]);
                    let pair = self.system.scorer.evaluate(
                        &left.site_at(scratch.atom_coords[left.atom_index]),
                        &right.site_at(scratch.atom_coords[right.atom_index]),
                    )?;
                    scratch.intra_atom_grad[left.atom_index] =
                        scratch.intra_atom_grad[left.atom_index] + pair.gradient_left;
                    scratch.intra_atom_grad[right.atom_index] =
                        scratch.intra_atom_grad[right.atom_index] + pair.gradient_right;
                }
                // Subtract box gradient, isolate inter gradient, then recombine.
                for site in &self.system.ligand_sites {
                    let idx = site.atom_index;
                    let (_, g_box) = self.system.search_box.penalty(scratch.atom_coords[idx]);
                    let g_inter =
                        scratch.total_atom_grad[idx] - scratch.intra_atom_grad[idx] - g_box;
                    scratch.total_atom_grad[idx] =
                        g_inter * w_inter + scratch.intra_atom_grad[idx] * w_intra + g_box;
                }
            }
            direct_view.breakdown
        };

        let vinardo_breakdown = if self.empirical.profile.uses_vinardo_blend() {
            let (Some(vin_sys), Some(vin_direct)) =
                (self.vinardo_system, self.vinardo_direct.as_ref())
            else {
                return Err(EvalError::InvalidInput(
                    "empirical profile with vinardo weights requires with_vinardo_system",
                ));
            };
            let vin_view =
                vin_direct.evaluate_pose_with_scratch(pose, &mut scratch.vinardo_direct)?;
            let w_vin_inter = w.vinardo_inter;
            let w_vin_intra = if self.empirical.profile.include_base_intra {
                w.vinardo_intra
            } else {
                0.0
            };
            if (w_vin_inter - w_vin_intra).abs() == 0.0 {
                // `vin_view.atom_gradients` equals `g_vin_inter + g_vin_intra + g_box`;
                // subtract `g_box` (already accounted once from `self.direct`) so box
                // penalty is never double-counted.
                for site in &vin_sys.ligand_sites {
                    let idx = site.atom_index;
                    let (_, g_box) = vin_sys.search_box.penalty(scratch.atom_coords[idx]);
                    let g_vin = vin_view.atom_gradients[idx] - g_box;
                    scratch.total_atom_grad[idx] =
                        scratch.total_atom_grad[idx] + g_vin * w_vin_inter;
                }
            } else {
                scratch.intra_atom_grad.resize(n, Vec3::ZERO);
                scratch.intra_atom_grad.fill(Vec3::ZERO);
                for &(a, b) in &vin_sys.intra_pairs {
                    let (left, right) = (&vin_sys.ligand_sites[a], &vin_sys.ligand_sites[b]);
                    let pair = vin_sys.scorer.evaluate(
                        &left.site_at(scratch.atom_coords[left.atom_index]),
                        &right.site_at(scratch.atom_coords[right.atom_index]),
                    )?;
                    scratch.intra_atom_grad[left.atom_index] =
                        scratch.intra_atom_grad[left.atom_index] + pair.gradient_left;
                    scratch.intra_atom_grad[right.atom_index] =
                        scratch.intra_atom_grad[right.atom_index] + pair.gradient_right;
                }
                for site in &vin_sys.ligand_sites {
                    let idx = site.atom_index;
                    let (_, g_box) = vin_sys.search_box.penalty(scratch.atom_coords[idx]);
                    let g_vin_inter =
                        vin_view.atom_gradients[idx] - scratch.intra_atom_grad[idx] - g_box;
                    scratch.total_atom_grad[idx] = scratch.total_atom_grad[idx]
                        + g_vin_inter * w_vin_inter
                        + scratch.intra_atom_grad[idx] * w_vin_intra;
                }
            }
            Some(vin_view.breakdown)
        } else {
            None
        };

        // The direct gradients are already weighted in total_atom_grad.
        let empirical_breakdown = self.empirical.evaluate_inner(
            &scratch.atom_coords,
            Some(direct_breakdown),
            vinardo_breakdown,
            false,
            &mut scratch.empirical,
            Some(&mut scratch.emp_atom_grad),
        )?;
        if !empirical_breakdown.valid || !empirical_breakdown.empirical_total.is_finite() {
            return Err(EvalError::NonFinite("empirical pose objective"));
        }

        for i in 0..n {
            scratch.total_atom_grad[i] = scratch.total_atom_grad[i] + scratch.emp_atom_grad[i];
        }

        let total_objective = empirical_breakdown.empirical_total
            + direct_breakdown.box_penalty
            + direct_breakdown.constraint_penalty;
        if !total_objective.is_finite() {
            return Err(EvalError::NonFinite("combined empirical pose objective"));
        }

        scratch.param_gradient.resize(pose.dof(), 0.0);
        self.system.kinematics.project_gradient(
            pose,
            &scratch.atom_coords,
            &scratch.total_atom_grad,
            &mut scratch.param_gradient,
        )?;
        if !scratch.param_gradient.iter().all(|g| g.is_finite()) {
            return Err(EvalError::NonFinite("empirical pose parameter gradient"));
        }

        Ok(EmpiricalPoseEvaluation {
            direct_breakdown,
            empirical_breakdown,
            total_objective,
            atom_coords: scratch.atom_coords.clone(),
            param_gradient: scratch.param_gradient.clone(),
        })
    }

    pub fn evaluate_pose(&self, pose: &Pose) -> Result<EmpiricalPoseEvaluation, EvalError> {
        let mut scratch = EmpiricalPoseEvalScratch::new(self.empirical.ligand);
        self.evaluate_pose_with_scratch(pose, &mut scratch)
    }

    fn ligand_atom_count(&self) -> usize {
        self.empirical.ligand.atoms.len()
    }
}

/// Evaluation result for R2 conditional tethered PB clash polish.
#[derive(Clone, Debug, PartialEq)]
pub struct PbClashPolishEvaluation {
    pub direct_breakdown: EnergyBreakdown,
    pub wall_energy: f64,
    pub rho_min: f64,
    pub tether_energy: f64,
    pub total_objective: f64,
    pub atom_coords: Vec<Vec3>,
    pub param_gradient: Vec<f64>,
}

/// R2 conditional tethered direct-Vina + PoseBusters Pauli hard-wall pose evaluator:
///   `E_polish(x) = E_vina_direct(x) + E_box(x) + E_wall(x; gamma) + (k_t / (2 N_h)) * sum_{i in heavy} ||x_i - x_i^(0)||^2`
/// with exact analytic Cartesian gradient projected into `MolecularKinematics` pose DOFs.
#[derive(Clone, Debug)]
pub struct PreparedPbClashPolishEvaluator<'a> {
    system: &'a MolecularSystem,
    direct: PreparedDirectEvaluator<'a>,
    receptor: &'a ReceptorChemCache,
    ligand: &'a StaticChemTopology,
    hydrogen_mode: HydrogenGeometryMode,
    anchor_coords: Vec<Vec3>,
    heavy_indices: Vec<usize>,
    wall_gamma: f64,
    tether_k: f64,
}

impl<'a> PreparedPbClashPolishEvaluator<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        system: &'a MolecularSystem,
        receptor: &'a ReceptorChemCache,
        ligand: &'a StaticChemTopology,
        hydrogen_mode: HydrogenGeometryMode,
        anchor_coords: Vec<Vec3>,
        heavy_indices: Vec<usize>,
        wall_gamma: f64,
        tether_k: f64,
    ) -> Result<Self, EvalError> {
        let direct = PreparedDirectEvaluator::new(system)?;
        if anchor_coords.len() != ligand.atoms.len()
            || system.kinematics.reference_coords().len() != ligand.atoms.len()
        {
            return Err(EvalError::InvalidInput(
                "PB clash polish anchor coordinates must match ligand atom count",
            ));
        }
        if !wall_gamma.is_finite() || wall_gamma <= 0.0 || !tether_k.is_finite() || tether_k < 0.0 {
            return Err(EvalError::InvalidInput(
                "invalid PB clash polish parameters",
            ));
        }
        Ok(Self {
            system,
            direct,
            receptor,
            ligand,
            hydrogen_mode,
            anchor_coords,
            heavy_indices,
            wall_gamma,
            tether_k,
        })
    }

    pub fn with_restraints(mut self, restraints: &'a RestraintSet) -> Result<Self, EvalError> {
        self.direct = self.direct.with_restraints(restraints)?;
        Ok(self)
    }

    pub fn system(&self) -> &'a MolecularSystem {
        self.system
    }

    pub fn evaluate_pose_with_scratch(
        &self,
        pose: &Pose,
        scratch: &mut EmpiricalPoseEvalScratch,
    ) -> Result<PbClashPolishEvaluation, EvalError> {
        let n = self.ligand.atoms.len();
        scratch.atom_coords.resize(n, Vec3::ZERO);
        scratch.total_atom_grad.resize(n, Vec3::ZERO);
        scratch.emp_atom_grad.resize(n, Vec3::ZERO);

        let direct_view = self
            .direct
            .evaluate_pose_with_scratch(pose, &mut scratch.direct)?;
        scratch.atom_coords.copy_from_slice(direct_view.atom_coords);
        scratch
            .total_atom_grad
            .copy_from_slice(direct_view.atom_gradients);

        scratch.empirical.lig_frame.update_from_coords(
            self.ligand,
            &scratch.atom_coords,
            self.hydrogen_mode,
        )?;
        scratch.emp_atom_grad.fill(Vec3::ZERO);
        let (wall_energy, rho_min) = eval_pb_wall(
            self.receptor,
            self.ligand,
            &scratch.empirical.lig_frame,
            self.wall_gamma,
            false,
            &mut scratch.empirical.terms,
            Some(&mut scratch.emp_atom_grad),
        );
        for i in 0..n {
            scratch.total_atom_grad[i] = scratch.total_atom_grad[i] + scratch.emp_atom_grad[i];
        }

        let mut tether_energy = 0.0;
        let nh = self.heavy_indices.len();
        if nh > 0 && self.tether_k > 0.0 {
            let scale = self.tether_k / (nh as f64);
            for &idx in &self.heavy_indices {
                let d = scratch.atom_coords[idx] - self.anchor_coords[idx];
                tether_energy += 0.5 * scale * d.norm_sq();
                scratch.total_atom_grad[idx] = scratch.total_atom_grad[idx] + d * scale;
            }
        }

        let total_objective = direct_view.breakdown.search_objective + wall_energy + tether_energy;
        if !total_objective.is_finite() {
            return Err(EvalError::NonFinite("PB clash polish objective"));
        }

        scratch.param_gradient.resize(pose.dof(), 0.0);
        self.system.kinematics.project_gradient(
            pose,
            &scratch.atom_coords,
            &scratch.total_atom_grad,
            &mut scratch.param_gradient,
        )?;
        if !scratch.param_gradient.iter().all(|g| g.is_finite()) {
            return Err(EvalError::NonFinite("PB clash polish parameter gradient"));
        }

        Ok(PbClashPolishEvaluation {
            direct_breakdown: direct_view.breakdown,
            wall_energy,
            rho_min,
            tether_energy,
            total_objective,
            atom_coords: scratch.atom_coords.clone(),
            param_gradient: scratch.param_gradient.clone(),
        })
    }
}
