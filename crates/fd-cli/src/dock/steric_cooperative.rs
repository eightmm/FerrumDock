//! Single-pair CPU binding for the existing counted cooperative controller.

use super::*;
use crate::manifest::StericSummary;
use fd_optim::search_strategy::REPLICA_LAMBDAS_V2;
use fd_scoring::RepulsionGrid;

impl PreparedDock {
    pub(super) fn search_cooperative(
        &self,
        grid: &ReceptorGrid,
        mut charge: GridCharge,
    ) -> Result<SearchRun, SearchFailure> {
        let search = &self.search_cfg;
        if self.cfg.scoring != ScoringKind::Vina
            || self.cfg.optimizer != OptimizerVariant::Opt00Bfgs
            || search.local_opt.variant != OptimizerVariant::Opt00Bfgs
            || self.cfg.rmsd_metric != RmsdMetricKind::Direct
            || !matches!(search.rmsd_metric, RmsdMetric::DirectAtomOrder)
        {
            return Err(usage_err(format!(
                "{STERIC_COOPERATIVE_V1} requires Vina, opt00 and direct RMSD"
            ))
            .into());
        }
        let cap = search.max_total_evaluations.ok_or_else(|| {
            usage_err(format!(
                "{STERIC_COOPERATIVE_V1} requires an evaluation cap"
            ))
        })?;
        let build = Instant::now();
        let repulsion = RepulsionGrid::build(&self.system, grid, self.cfg.cpu_budget.threads)
            .map_err(|e| exec_err(format!("cannot build intermolecular repulsion grid: {e}")))?;
        charge.build_ms += build.elapsed().as_secs_f64() * 1000.0;

        let start = Instant::now();
        let [hard, soft_a, soft_b, soft_c] = REPLICA_LAMBDAS_V2.map(|lambda| {
            self.cpu_grid_evaluator(grid)?
                .with_steric(&repulsion, lambda)
                .map_err(|e| exec_err(format!("invalid steric grid for lambda {lambda}: {e}")))
        });
        let walkers = [hard?, soft_a?, soft_b?, soft_c?];
        let evaluators = walkers.each_ref().map(|e| e as &dyn PoseSearchEvaluator);
        let bonds: Vec<_> = self
            .ligand
            .bonds
            .iter()
            .map(|b| (b.atom_a, b.atom_b))
            .collect();
        // Match the molecular search-policy benchmark's retained-atom box
        // check in addition to the controller's heavy-atom feasibility check.
        let geometry = GeometryCheckConfig {
            box_feasibility_tolerance: 1e-3,
            ..GeometryCheckConfig::default()
        };
        let bounds = search.search_box;
        let valid = |candidate: &CandidatePose| {
            candidate.pose.torsions.len() == self.system.kinematics.joints().len()
                && validate_pose_geometry(
                    Some(&candidate.pose),
                    &candidate.atom_coords,
                    Some(self.system.kinematics.reference_coords()),
                    &bonds,
                    Some((bounds.center, bounds.size)),
                    &geometry,
                )
                .is_ok_and(|g| g.valid)
        };
        let result =
            fd_optim::run_steric_cooperative(evaluators, evaluators[0], search, &valid, None);
        let search_ms = start.elapsed().as_secs_f64() * 1000.0;
        let observed = walkers
            .iter()
            .map(CpuGridEvaluator::evaluations)
            .sum::<usize>();
        let failure = |message: String, complete: bool| SearchFailure {
            total_evaluations: observed,
            evaluations_complete: complete,
            search_ms,
            ..exec_err(message).into()
        };
        let (counted, diagnostics) = result.map_err(|error| {
            let complete = error.task_work == [LocalOptWork::joint(observed)]
                && error.task_unresolved_evaluations == [0]
                && error.task_indeterminate_evaluations == [false];
            failure(
                format!("{STERIC_COOPERATIVE_V1}: {}", error.error),
                complete,
            )
        })?;
        if counted.work != LocalOptWork::joint(observed) || observed > cap {
            return Err(failure(
                format!("{STERIC_COOPERATIVE_V1} evaluation receipt mismatch"),
                false,
            ));
        }
        Ok(SearchRun {
            cooperative: Some(Box::new(StericSummary {
                diagnostics,
                accounting: counted.result.accounting.clone(),
                repulsion_grid_bytes: repulsion.bytes(),
            })),
            search: counted.result,
            failed_energy_only_evaluations: 0,
            search_ms,
            cuda: None,
            charge,
        })
    }
}
