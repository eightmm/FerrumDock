//! Single-pair CPU binding for the existing counted cooperative controller.

use super::*;
use crate::manifest::StericSummary;
use fd_optim::mc_search::steric_bank::{
    run_steric_cooperative_with_lineage, HardLineage, LineageEvent, LineageSource,
};
use fd_optim::search_strategy::REPLICA_LAMBDAS_V2;
use fd_scoring::RepulsionGrid;
use std::cell::RefCell;
use std::io::{self, Write};

pub(super) const LINEAGE_FLAG: &str = "--audit-steric-lineage";
const LINEAGE_PREFIX: &str = "FD_STERIC_LINEAGE\t";

/// Writes one line per observed hard candidate. After the first failure it
/// stops writing and reports that failure from `finish`.
struct LineageSink<W: Write> {
    writer: RefCell<io::Result<W>>,
}

impl<W: Write> LineageSink<W> {
    fn new(out: W) -> Self {
        Self {
            writer: RefCell::new(Ok(out)),
        }
    }

    fn observe(&self, cand: &CandidatePose, lineage: &HardLineage) {
        let mut writer = self.writer.borrow_mut();
        let Ok(out) = &mut *writer else { return };
        if let Err(error) = line(cand, lineage).and_then(|text| out.write_all(text.as_bytes())) {
            *writer = Err(error);
        }
    }

    fn finish(self) -> io::Result<()> {
        self.writer.into_inner()?.flush()
    }
}

fn line(cand: &CandidatePose, l: &HardLineage) -> io::Result<String> {
    let objective = cand.energy.search_objective;
    if !objective.is_finite() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "non-finite hard search objective",
        ));
    }
    let null = |v: Option<u64>| v.map_or_else(|| "null".to_owned(), |v| v.to_string());
    let event = match l.event {
        LineageEvent::Initialization => "initialization",
        LineageEvent::PrefixMc => "prefix_mc",
        LineageEvent::SuffixMc => "suffix_mc",
        LineageEvent::FreshRestart => "fresh_restart",
        LineageEvent::CheckpointPromotion => "checkpoint_promotion",
        LineageEvent::TerminalPromotion => "terminal_promotion",
    };
    let source = match l.source {
        LineageSource::Independent => "independent",
        LineageSource::Bank => "bank",
        LineageSource::Fresh => "fresh",
        LineageSource::FreshFallback => "fresh_fallback",
    };
    Ok(format!(
            "{LINEAGE_PREFIX}{{\"version\":1,\"seed\":{},\"ligand_identity_hash\":{},\"candidate_id\":{},\"chain\":{},\"slot\":{},\"proposal_index\":{},\"root_id\":{},\"parent_id\":{},\"original_walker\":{},\"current_level\":{},\"source_level\":{},\"source_epoch\":{},\"restart_generation\":{},\"promotion_generation\":{},\"event\":\"{event}\",\"source\":\"{source}\",\"search_objective\":{objective:?}}}\n",
            l.seed,
            l.ligand_identity_hash,
            cand.candidate_id,
            cand.chain_id,
            l.slot,
            l.proposal_index,
            l.root_id,
            null(l.parent_id),
            l.original_slot,
            l.current_level,
            l.source_level,
            null(l.source_epoch.map(|e| e as u64)),
            l.restart_generation,
            l.promotion_generation,
        ))
}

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
        let lineage = self
            .cfg
            .opt_ins
            .audit_steric_lineage
            .then(|| LineageSink::new(io::stderr()));
        let result = match &lineage {
            Some(sink) => run_steric_cooperative_with_lineage(
                evaluators,
                evaluators[0],
                search,
                &valid,
                &|cand, lineage| sink.observe(cand, lineage),
                None,
            ),
            None => {
                fd_optim::run_steric_cooperative(evaluators, evaluators[0], search, &valid, None)
            }
        };
        let lineage_error = lineage.and_then(|sink| sink.finish().err());
        let lineage_note = lineage_error
            .as_ref()
            .map(|e| format!(" ({LINEAGE_FLAG} write failed: {e})"))
            .unwrap_or_default();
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
                format!("{STERIC_COOPERATIVE_V1}: {}{lineage_note}", error.error),
                complete,
            )
        })?;
        if counted.work != LocalOptWork::joint(observed) || observed > cap {
            return Err(failure(
                format!("{STERIC_COOPERATIVE_V1} evaluation receipt mismatch{lineage_note}"),
                false,
            ));
        }
        if lineage_error.is_some() {
            return Err(failure(
                format!("{STERIC_COOPERATIVE_V1}{lineage_note}"),
                true,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate() -> CandidatePose {
        CandidatePose {
            candidate_id: 7,
            chain_id: 3,
            proposal_index: 2,
            pose: fd_core::Pose {
                translation: fd_core::Vec3::new(0.0, 0.0, 0.0),
                orientation: fd_core::UnitQuaternion::IDENTITY,
                torsions: Vec::new(),
            },
            energy: PoseEnergy {
                intermolecular: 0.0,
                intramolecular: 0.0,
                box_penalty: 0.0,
                constraint_penalty: 0.0,
                search_objective: -1.5,
            },
            heavy_coords: Vec::new(),
            atom_coords: Vec::new(),
            local_termination: LocalTermination::GradientConverged,
            local_truncated: false,
            local_evaluations: 1,
            local_iterations: 0,
            max_box_violation_angstrom: 0.0,
            feasible: true,
        }
    }

    fn lineage() -> HardLineage {
        HardLineage {
            seed: u64::MAX,
            ligand_identity_hash: 1,
            slot: 3,
            original_slot: 3,
            current_level: 0,
            source_level: 0,
            root_id: 7,
            parent_id: None,
            proposal_index: 2,
            source_epoch: None,
            restart_generation: 0,
            promotion_generation: 0,
            event: LineageEvent::Initialization,
            source: LineageSource::Independent,
        }
    }

    struct Broken<'a>(&'a std::cell::Cell<usize>);
    impl Write for Broken<'_> {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            self.0.set(self.0.get() + 1);
            Err(io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn cooperative_lineage_write_failure_is_sticky_and_reported() {
        let writes = std::cell::Cell::new(0);
        let sink = LineageSink::new(Broken(&writes));
        for _ in 0..2 {
            sink.observe(&candidate(), &lineage());
        }
        assert_eq!(writes.get(), 1, "writing stops after the failure");
        assert_eq!(sink.finish().unwrap_err().kind(), io::ErrorKind::BrokenPipe);
    }

    #[test]
    fn cooperative_lineage_line_is_compact_json_with_explicit_nulls() {
        let mut c = candidate();
        let text = line(&c, &lineage()).unwrap();
        assert!(text.starts_with(LINEAGE_PREFIX) && text.ends_with("}\n"));
        assert!(text.contains("\"seed\":18446744073709551615,"));
        assert!(text.contains("\"parent_id\":null,\"original_walker\":"));
        assert!(text.contains("\"source_epoch\":null,"));
        assert!(text.contains("\"search_objective\":-1.5}"));
        c.energy.search_objective = f64::NAN;
        assert_eq!(
            line(&c, &lineage()).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
