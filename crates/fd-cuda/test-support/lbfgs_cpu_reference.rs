//! CPU FP64 `fd-optim` L-BFGS reference for the FD-009 `opt01` history sweep.
//!
//! Evaluates the same fixed chart on the FP32 values the CUDA batch receives
//! (lattice origin, receptor sites, ligand reference coordinates and the
//! all-ROOT benchmark pivot). CPU sampling projects to the physical box;
//! use `--box-clamped` for the corresponding GPU policy. Historical GPU
//! lattice projection is a separate objective outside a nonaligned box.
use super::optimizer_fixture::{build_ligand_desc, grid_layout, Fixture, GRID_SPACING};
use fd_core::{EvalError, MolecularKinematics, Objective, Pose, UnitQuaternion, Vec3};
use fd_cuda::{CudaScoringProfile, LocalOptOptions, LocalOptPoseF32};
use fd_optim::{
    minimize_cautious_lbfgs, minimize_cautious_lbfgs_normalized_first_step, minimize_lbfgs,
    CautiousLbfgsOptions, LbfgsOptions, OptimizationResult, OptimizeError,
};
use fd_scoring::{
    FixedChartObjective, MolecularSystem, PreparedGridEvaluator, ReceptorGrid, ScoringProfileId,
    SearchBox, VinaPairScorer,
};
use std::collections::BTreeSet;

/// Rejects chart points beyond the device's `max_chart_rotation_rad`, as the
/// CUDA optimizer does, so both sides search the same domain.
struct BoundedChart<'a> {
    objective: &'a FixedChartObjective<'a>,
    max_rotation: f64,
}

impl Objective for BoundedChart<'_> {
    fn dimension(&self) -> usize {
        self.objective.dimension()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        if Vec3::new(point[3], point[4], point[5]).norm() >= self.max_rotation {
            return Err(EvalError::OutOfDomain("local chart rotation limit"));
        }
        self.objective.evaluate(point, gradient)
    }
}

#[derive(Clone, Debug)]
pub(super) struct CpuLbfgsOutcome {
    pub(super) initial_energy: f64,
    pub(super) energy: f64,
    pub(super) evaluations: usize,
    pub(super) iterations: usize,
    pub(super) termination: String,
    pub(super) converged: bool,
}

pub(super) struct CpuLbfgsReference {
    system: MolecularSystem,
    grid: ReceptorGrid,
}

fn widen(v: [f32; 3]) -> Vec3 {
    Vec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))
}

fn round_f32(v: Vec3) -> Vec3 {
    widen([v.x as f32, v.y as f32, v.z as f32])
}

fn to_core_pose(pose: &LocalOptPoseF32) -> Result<Pose, String> {
    let [w, x, y, z] = pose.orientation.map(f64::from);
    Ok(Pose {
        translation: widen(pose.translation),
        orientation: UnitQuaternion::new_normalized(w, x, y, z)
            .map_err(|e| format!("start orientation: {e:?}"))?,
        torsions: pose.torsions.iter().copied().map(f64::from).collect(),
    })
}

impl CpuLbfgsReference {
    /// Builds the FP64 system and receptor grid on the bench's lattice and
    /// checks that its torsion tree, typed sites and intramolecular pairs are
    /// the ones packed for the device.
    pub(super) fn build(fx: &Fixture, profile: CudaScoringProfile) -> Result<Self, String> {
        let cpu_profile = match profile {
            CudaScoringProfile::Vina => ScoringProfileId::Vina,
            CudaScoringProfile::Vinardo => ScoringProfileId::Vinardo,
        };
        let (header, _, nodes) = grid_layout(fx.box_center, fx.box_size);
        let receptor = fd_chem::load_prepared_molecule(&fx.dir.join("receptor.fdmol"))
            .map_err(|e| format!("{}: receptor: {e:?}", fx.id))?;
        let size = Vec3::new(fx.box_size.x, fx.box_size.y, fx.box_size.z);
        let origin = widen([header.origin_x, header.origin_y, header.origin_z]);
        let search_box = SearchBox {
            center: origin + size * 0.5,
            size,
            penalty_stiffness: f64::from(header.penalty_stiffness),
        };
        let mut system = fd_chem::build_molecular_system_with_profile(
            &receptor,
            &fx.ligand.mol,
            search_box,
            VinaPairScorer::for_profile(cpu_profile),
            cpu_profile,
        )
        .map_err(|e| format!("{}: molecular system: {e:?}", fx.id))?;

        let desc = build_ligand_desc(fx, profile);
        let joints = system.kinematics.joints().to_vec();
        let same_tree = joints.len() == desc.joints.len()
            && joints.iter().zip(&desc.joints).all(|(a, b)| {
                a.parent_atom == b.parent_atom as usize
                    && a.child_atom == b.child_atom as usize
                    && a.moving_atoms
                        .iter()
                        .map(|&m| m as u32)
                        .eq(b.moving_atoms.iter().copied())
            });
        if !same_tree {
            return Err(format!(
                "{}: CPU torsion tree differs from the device descriptor",
                fx.id
            ));
        }
        let same_sites = system.ligand_sites.len()
            == desc
                .atoms
                .iter()
                .filter(|a| a.type_id != fd_cuda::FD_NO_XS_TYPE)
                .count()
            && system.ligand_sites.iter().all(|s| {
                desc.atoms.get(s.atom_index).map(|a| a.type_id) == Some(u32::from(s.xs_type_id))
            });
        if !same_sites {
            return Err(format!(
                "{}: CPU ligand XS sites differ from the device descriptor",
                fx.id
            ));
        }
        let unordered = |a: usize, b: usize| (a.min(b), a.max(b));
        let cpu_pairs: BTreeSet<_> = system
            .intra_pairs
            .iter()
            .map(|&(a, b)| {
                unordered(
                    system.ligand_sites[a].atom_index,
                    system.ligand_sites[b].atom_index,
                )
            })
            .collect();
        let gpu_pairs: BTreeSet<_> = desc
            .intra_pairs
            .iter()
            .map(|p| unordered(p.atom_a as usize, p.atom_b as usize))
            .collect();
        if cpu_pairs != gpu_pairs || cpu_pairs.len() != desc.intra_pairs.len() {
            return Err(format!(
                "{}: CPU intramolecular pairs differ from the device descriptor",
                fx.id
            ));
        }

        // Round inputs before evaluating distances near the hard 8 A cutoff.
        // This does not force identical arithmetic or trajectories.
        for (position, _) in &mut system.receptor_sites {
            *position = round_f32(*position);
        }
        let reference = desc
            .atoms
            .iter()
            .map(|a| widen([a.ref_x, a.ref_y, a.ref_z]))
            .collect();
        system.kinematics = MolecularKinematics::new(reference, widen(desc.pivot_ref), joints)
            .map_err(|e| format!("{}: rounded kinematics: {e:?}", fx.id))?;
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let grid = ReceptorGrid::build_for_ligand_types(
            &system,
            fx.id,
            fd_chem::TYPING_POLICY,
            GRID_SPACING,
            cpu_profile,
            threads,
        )
        .map_err(|e| format!("{}: CPU receptor grid: {e:?}", fx.id))?;
        if grid.node_counts() != nodes {
            return Err(format!(
                "{}: CPU lattice {:?} differs from device lattice {nodes:?}",
                fx.id,
                grid.node_counts()
            ));
        }
        Ok(Self { system, grid })
    }

    /// `fd-optim` OPT-01 from `start` with the CUDA batch's options mapped
    /// one-to-one and `history` correction pairs.
    pub(super) fn minimize(
        &self,
        start: &LocalOptPoseF32,
        history: u32,
        options: &LocalOptOptions,
    ) -> Result<CpuLbfgsOutcome, String> {
        self.solve(start, options, |chart, origin| {
            minimize_lbfgs(
                chart,
                origin,
                &LbfgsOptions {
                    history_size: history as usize,
                    max_iterations: options.max_iterations as usize,
                    max_evaluations: options.max_evaluations as usize,
                    max_line_search_steps: options.max_line_search_steps as usize,
                    gradient_tolerance: f64::from(options.gradient_tolerance),
                    initial_step: f64::from(options.initial_step),
                    min_step: f64::from(options.min_step),
                    armijo_c1: f64::from(options.armijo_c1),
                    backtrack_factor: f64::from(options.backtrack_factor),
                },
            )
        })
        .map_err(|e| format!("CPU L-BFGS m={history}: {e}"))
    }

    /// One-pair cautious weak-Wolfe L-BFGS (Armijo fallback) on the same
    /// chart and options; `normalized_first_step` selects the RILC-inspired
    /// variant (not exact RILC).
    pub(super) fn minimize_cautious(
        &self,
        start: &LocalOptPoseF32,
        options: &LocalOptOptions,
        normalized_first_step: bool,
    ) -> Result<CpuLbfgsOutcome, String> {
        let cautious = CautiousLbfgsOptions {
            history_size: 1,
            armijo_c1: f64::from(options.armijo_c1),
            max_iterations: options.max_iterations as usize,
            max_evaluations: options.max_evaluations as usize,
            max_line_search_steps: options.max_line_search_steps as usize,
            gradient_tolerance: f64::from(options.gradient_tolerance),
            initial_step: f64::from(options.initial_step),
            min_step: f64::from(options.min_step),
            ..CautiousLbfgsOptions::default()
        };
        self.solve(start, options, |chart, origin| {
            if normalized_first_step {
                minimize_cautious_lbfgs_normalized_first_step(chart, origin, &cautious)
            } else {
                minimize_cautious_lbfgs(chart, origin, &cautious)
            }
        })
        .map_err(|e| format!("CPU cautious L-BFGS (normalized={normalized_first_step}): {e}"))
    }

    fn solve(
        &self,
        start: &LocalOptPoseF32,
        options: &LocalOptOptions,
        run: impl FnOnce(&BoundedChart<'_>, &[f64]) -> Result<OptimizationResult, OptimizeError>,
    ) -> Result<CpuLbfgsOutcome, String> {
        let evaluator = PreparedGridEvaluator::new(&self.system, &self.grid)
            .map_err(|e| format!("evaluator: {e:?}"))?;
        let objective = FixedChartObjective::prepared_grid(evaluator, to_core_pose(start)?)
            .map_err(|e| format!("objective: {e:?}"))?;
        let bounded = BoundedChart {
            objective: &objective,
            max_rotation: f64::from(options.max_chart_rotation_rad),
        };
        let origin = vec![0.0; bounded.dimension()];
        let mut gradient = vec![0.0; origin.len()];
        let initial_energy = bounded
            .evaluate(&origin, &mut gradient)
            .map_err(|e| format!("initial evaluation: {e:?}"))?;
        let result = run(&bounded, &origin).map_err(|e| format!("{e:?}"))?;
        Ok(CpuLbfgsOutcome {
            initial_energy,
            energy: result.energy,
            evaluations: result.evaluations,
            iterations: result.iterations,
            termination: result.termination.to_string(),
            converged: result.converged(),
        })
    }
}

/// Paired GPU-minus-CPU energy differences over matched starts. Non-finite
/// pairs are counted separately and never count as agreeing.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct EnergyAgreement {
    pub(super) pairs: usize,
    pub(super) non_finite: usize,
    pub(super) within_tolerance: usize,
    pub(super) mean_delta: f64,
    pub(super) max_abs_delta: f64,
}

pub(super) fn energy_agreement(gpu: &[f64], cpu: &[f64], tolerance: f64) -> EnergyAgreement {
    assert_eq!(gpu.len(), cpu.len(), "paired energies");
    let deltas: Vec<f64> = gpu.iter().zip(cpu).map(|(g, c)| g - c).collect();
    let finite: Vec<f64> = deltas.iter().copied().filter(|d| d.is_finite()).collect();
    EnergyAgreement {
        pairs: deltas.len(),
        non_finite: deltas.len() - finite.len(),
        within_tolerance: finite.iter().filter(|d| d.abs() <= tolerance).count(),
        mean_delta: if finite.is_empty() {
            f64::NAN
        } else {
            finite.iter().sum::<f64>() / finite.len() as f64
        },
        max_abs_delta: finite.iter().fold(f64::NAN, |m, d| m.max(d.abs())),
    }
}
