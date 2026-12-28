//! Opt-in CPU proposal controls. These do not alter initialization, acceptance,
//! scoring, or retention. Each trial still has its own deterministic RNG stream.
use super::*;
use fd_core::MolecularKinematics;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProposalPolicy {
    Lever,
    ParentPair,
    StaleDepth,
    RigidFirst,
}

#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct ProposalWork {
    pub scaled_torsions: usize,
    pub adjacent_pairs: usize,
    pub shortened_solves: usize,
    pub rigid_phase_proposals: usize,
}

struct Progress {
    best: f64,
    stale: usize,
}

pub(super) struct Controller {
    policy: ProposalPolicy,
    scales: Vec<f64>,
    parents: Vec<u32>,
    progress: Vec<Progress>,
    work: ProposalWork,
}

// Small-angle RMS displacement of the moved heavy atoms per radian. Keep the
// original range for short levers; limit the reduction to a factor of four.
fn lever_scales(kin: &MolecularKinematics, heavy: &[usize]) -> Result<Vec<f64>, SearchError> {
    let xyz = kin.reference_coords();
    let mut retained = vec![false; xyz.len()];
    for &i in heavy {
        *retained
            .get_mut(i)
            .ok_or(SearchError::EvaluatorMismatch("invalid lever atom"))? = true;
    }
    kin.joints()
        .iter()
        .map(|joint| {
            let origin = xyz[joint.child_atom];
            let axis = origin - xyz[joint.parent_atom];
            let mut sum = 0.;
            let mut count = 0usize;
            for &i in &joint.moving_atoms {
                if retained[i] {
                    sum += axis.cross(xyz[i] - origin).norm_sq() / axis.norm_sq();
                    count += 1;
                }
            }
            let rms = (sum / count.max(1) as f64).sqrt();
            if !rms.is_finite() {
                return Err(SearchError::EvaluatorMismatch("nonfinite torsion lever"));
            }
            Ok(1. / rms.clamp(1., 4.))
        })
        .collect()
}

impl Controller {
    pub(super) fn prepare(
        &mut self,
        cfg: &SearchConfig,
        id: usize,
        chain: &ChainState,
        budget: usize,
    ) -> (usize, bool) {
        match self.policy {
            ProposalPolicy::RigidFirst => {
                let total = cfg.max_total_evaluations.expect("checked cap");
                let quota = total / cfg.num_chains + usize::from(id < total % cfg.num_chains);
                let rigid = quota - chain.remaining_quota < quota / 3;
                self.work.rigid_phase_proposals += usize::from(rigid);
                (budget, rigid)
            }
            ProposalPolicy::StaleDepth => {
                let p = &mut self.progress[id];
                let e = chain.walker.energy.search_objective;
                if e < p.best {
                    p.best = e;
                    p.stale = 0;
                } else {
                    p.stale += 1;
                }
                // Alternate short and full attempts while stale. Never shorten
                // the initial local solve or increase the remaining quota.
                if p.stale >= 4 && p.stale.is_multiple_of(2) {
                    let cap = budget.min(cfg.local_opt.max_evaluations.div_ceil(2));
                    self.work.shortened_solves += usize::from(cap < budget);
                    return (cap, false);
                }
                (budget, false)
            }
            _ => (budget, false),
        }
    }

    pub(super) fn torsion(
        &mut self,
        pose: &Pose,
        rng: &mut Pcg64,
        cfg: &SearchConfig,
    ) -> Result<Pose, EvalError> {
        if self.scales.is_empty() && self.parents.is_empty() {
            return mutate_pose(pose, MoveKind::Torsion, rng, cfg);
        }
        let mut trial = pose.clone();
        let n = trial.torsions.len();
        let i = (rng.next_u64() as usize) % n;
        let scale = self.scales.get(i).copied().unwrap_or(1.);
        self.work.scaled_torsions += usize::from(scale < 1.);
        let step = cfg.torsion_step_rad * scale;
        perturb_torsion(&mut trial.torsions[i], rng, step)?;
        if let Some(&parent) = self.parents.get(i) {
            let j = parent as usize;
            if j < n {
                perturb_torsion(&mut trial.torsions[j], rng, step)?;
                self.work.adjacent_pairs += 1;
            }
        }
        Ok(trial)
    }
}

/// Single-ligand, fixed-cap experiment on the same prepared system as `eval`.
pub fn run_proposal_control<E: PoseSearchEvaluator + ?Sized>(
    eval: &E,
    cfg: &SearchConfig,
    kin: &MolecularKinematics,
    policy: ProposalPolicy,
    cancel: Option<&AtomicBool>,
) -> Result<(CountedMcSearchResult, ProposalWork), CountedBatchSearchError> {
    let fail = |err| CountedBatchSearchError::before_dispatch(err, 1);
    cfg.validate().map_err(fail)?;
    if cfg.max_total_evaluations.is_none() || kin.joints().len() != eval.active_torsions() {
        return Err(fail(SearchError::InvalidConfig(
            "proposal control requires a cap and matching torsion layout",
        )));
    }
    let mut controller = Controller {
        policy,
        scales: vec![],
        parents: vec![],
        progress: vec![],
        work: ProposalWork::default(),
    };
    match policy {
        ProposalPolicy::Lever => {
            controller.scales = lever_scales(kin, eval.heavy_atom_indices()).map_err(fail)?
        }
        ProposalPolicy::ParentPair => {
            controller.parents = kin
                .fragment_tree_indices()
                .ok_or_else(|| {
                    fail(SearchError::EvaluatorMismatch(
                        "parent pair needs strict fragment tree",
                    ))
                })?
                .0
                .to_vec()
        }
        ProposalPolicy::StaleDepth => {
            controller
                .progress
                .resize_with(cfg.num_chains, || Progress {
                    best: f64::INFINITY,
                    stale: 0,
                })
        }
        ProposalPolicy::RigidFirst => {
            if cfg.mutation_probs.translation + cfg.mutation_probs.rotation <= 0. {
                return Err(fail(SearchError::InvalidConfig(
                    "rigid phase needs rigid moves",
                )));
            }
        }
    }
    let layout = McTaskLayout {
        active_torsions: eval.active_torsions(),
        heavy_atom_indices: eval.heavy_atom_indices(),
    };
    let mut results = run_mc_search_controlled(
        std::slice::from_ref(cfg),
        &[layout],
        cancel,
        None,
        None,
        Some(&mut controller),
        |_, starts, budgets| eval.optimize_batch_counted(starts, &cfg.local_opt, budgets),
    )?;
    Ok((results.pop().expect("single task"), controller.work))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_core::TorsionJoint;

    fn controller(policy: ProposalPolicy) -> Controller {
        Controller {
            policy,
            scales: vec![],
            parents: vec![],
            progress: vec![Progress {
                best: f64::INFINITY,
                stale: 0,
            }],
            work: ProposalWork::default(),
        }
    }

    fn config() -> SearchConfig {
        let mut cfg = SearchConfig::new(
            SearchBoxBounds::new(Vec3::default(), Vec3::new(10., 10., 10.)).unwrap(),
        );
        cfg.num_chains = 1;
        cfg.max_total_evaluations = Some(300);
        cfg.local_opt.max_evaluations = 128;
        cfg
    }

    #[test]
    fn lever_excludes_axis_and_nonheavy_atoms() {
        let kin = MolecularKinematics::new(
            vec![
                Vec3::default(),
                Vec3::new(2., 0., 0.),
                Vec3::new(8., 2., 0.),
                Vec3::new(8., 7., 0.),
            ],
            Vec3::default(),
            vec![TorsionJoint {
                parent_atom: 0,
                child_atom: 1,
                moving_atoms: vec![2, 3],
            }],
        )
        .unwrap();
        assert_eq!(lever_scales(&kin, &[0, 1, 2]).unwrap(), [0.5]);
        assert_eq!(lever_scales(&kin, &[0, 1, 3]).unwrap(), [0.25]);
        assert_eq!(lever_scales(&kin, &[0, 1]).unwrap(), [1.]);
        assert!(lever_scales(&kin, &[4]).is_err());
    }

    #[test]
    fn pair_keeps_primary_draw_and_changes_only_parent() {
        let mut c = controller(ProposalPolicy::ParentPair);
        c.parents = vec![3, 3, 0];
        let cfg = config();
        let mut pose = Pose::identity(3);
        pose.torsions.fill(PI - 0.01);
        for i in 0..32 {
            let mut rng = Pcg64::from_splitmix(42, i);
            let original = mutate_pose(&pose, MoveKind::Torsion, &mut rng.clone(), &cfg).unwrap();
            let trial = c.torsion(&pose, &mut rng, &cfg).unwrap();
            if original.torsions[2] != pose.torsions[2] {
                assert_ne!(trial.torsions[0], original.torsions[0]);
                assert_eq!(trial.torsions[1..], original.torsions[1..]);
                assert!(trial.torsions[0].abs() <= PI);
            } else {
                assert_eq!(trial, original);
            }
        }
        assert!(c.work.adjacent_pairs > 0 && c.work.adjacent_pairs < 32);
    }

    #[test]
    fn short_solve_gate_reverts_after_improvement_and_never_adds_quota() {
        let mut c = controller(ProposalPolicy::StaleDepth);
        let cfg = config();
        let mut chain = ChainState {
            initialized: true,
            walker: WalkerState {
                pose: Pose::identity(0),
                energy: PoseEnergy::default(),
                feasible: true,
                id: 0,
            },
            remaining_quota: 201,
            unresolved_evaluations: 0,
        };
        for expected in [128, 128, 128, 128, 64, 128] {
            assert_eq!(c.prepare(&cfg, 0, &chain, 128), (expected, false));
        }
        assert_eq!(c.prepare(&cfg, 0, &chain, 17), (17, false));
        chain.walker.energy.search_objective = -1.;
        assert_eq!(c.prepare(&cfg, 0, &chain, 128), (128, false));
        assert_eq!(c.progress[0].stale, 0);
        assert_eq!(c.work.shortened_solves, 1);
        let mut c = controller(ProposalPolicy::RigidFirst);
        assert_eq!(c.prepare(&cfg, 0, &chain, 128), (128, true));
        chain.remaining_quota = 200;
        assert_eq!(c.prepare(&cfg, 0, &chain, 128), (128, false));
    }
}
