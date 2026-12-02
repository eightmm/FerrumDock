//! FD-010 cross-ligand batching over one shared immutable receptor grid.
//!
//! The device kernel binds one ligand topology per launch, so requests are
//! batched at two levels:
//!
//! * a [`Bucket`] groups requests whose size limits ([`BucketSpec`]) and total
//!   pose count fit one scheduling unit;
//! * inside a bucket, requests with an identical ligand, options, variant and
//!   parameters are *packed* into one launch (poses concatenated, per-pose
//!   budgets unchanged); all other requests keep their own launch against the
//!   same grid.
//!
//! Heterogeneous ligands are therefore never fused into one kernel launch;
//! that would need a kernel change. Packing is exact: the kernel treats each
//! pose independently, so packed and per-request results must agree, which the
//! live tests verify. Task IDs and per-ligand pose order are preserved.

use crate::{
    CudaError, CudaLocalOptimizerVariant, CudaScoringProfile, GpuLocalOptWorkspace,
    LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32, LocalOptPoseResult,
    LocalOptVariantParams,
};
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;
use std::time::Instant;

/// Size limits of one bucket. Per-request limits apply to each ligand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BucketSpec {
    pub max_atoms: usize,
    pub max_torsions: usize,
    pub max_intra_pairs: usize,
    /// Pose cap per bucket (and so per packed launch).
    pub max_total_poses: usize,
    /// Device workspace cap per launch, from
    /// [`GpuLocalOptWorkspace::estimate_workspace_device_bytes`].
    pub max_workspace_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchMode {
    /// One launch per request on the shared grid (baseline).
    Sequential,
    /// Identical-topology requests in a bucket share one launch.
    Packed,
}

/// One ligand solve. `task_id` identifies the request in the report.
#[derive(Debug, Clone)]
pub struct LigandRequest {
    pub task_id: u64,
    /// Profile the caller prepared this ligand for; must equal the grid's.
    pub profile: CudaScoringProfile,
    pub ligand: LocalOptLigandDesc,
    pub poses: Vec<LocalOptPoseF32>,
    pub options: LocalOptOptions,
    pub variant: CudaLocalOptimizerVariant,
    pub params: LocalOptVariantParams,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BatchError {
    DuplicateTaskId(u64),
    EmptyPoses {
        task_id: u64,
    },
    ProfileMismatch {
        task_id: u64,
    },
    OverBucketLimit {
        task_id: u64,
        limit: &'static str,
    },
    WorkspaceOverBudget {
        task_id: u64,
        bytes: u64,
        budget: u64,
    },
    Invalid {
        task_id: u64,
        reason: String,
    },
    Cuda(CudaError),
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateTaskId(t) => write!(f, "duplicate task id {t}"),
            Self::EmptyPoses { task_id } => write!(f, "task {task_id} has no poses"),
            Self::ProfileMismatch { task_id } => {
                write!(f, "task {task_id} scoring profile differs from the grid")
            }
            Self::OverBucketLimit { task_id, limit } => {
                write!(f, "task {task_id} exceeds bucket limit {limit}")
            }
            Self::WorkspaceOverBudget {
                task_id,
                bytes,
                budget,
            } => write!(
                f,
                "task {task_id} needs {bytes} workspace bytes, budget {budget}"
            ),
            Self::Invalid { task_id, reason } => write!(f, "task {task_id}: {reason}"),
            Self::Cuda(e) => write!(f, "{e}"),
        }
    }
}

impl Error for BatchError {}

impl From<CudaError> for BatchError {
    fn from(e: CudaError) -> Self {
        Self::Cuda(e)
    }
}

/// Requests (by index into the request slice) sharing one launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchGroup {
    pub requests: Vec<usize>,
    pub total_poses: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bucket {
    pub groups: Vec<LaunchGroup>,
    pub total_poses: usize,
}

fn same_launch(a: &LigandRequest, b: &LigandRequest) -> bool {
    a.ligand == b.ligand && a.options == b.options && a.variant == b.variant && a.params == b.params
}

/// Validate every request and partition them into buckets. Everything that can
/// be rejected before a launch is rejected here, and nothing is launched on
/// error. Deterministic: depends only on request order and content.
pub fn plan_buckets(
    requests: &[LigandRequest],
    spec: &BucketSpec,
    grid_profile: CudaScoringProfile,
    mode: BatchMode,
) -> Result<Vec<Bucket>, BatchError> {
    let mut seen = BTreeSet::new();
    for r in requests {
        let id = r.task_id;
        let invalid = |e: CudaError| BatchError::Invalid {
            task_id: id,
            reason: e.to_string(),
        };
        if !seen.insert(id) {
            return Err(BatchError::DuplicateTaskId(id));
        }
        if r.poses.is_empty() {
            return Err(BatchError::EmptyPoses { task_id: id });
        }
        if r.profile != grid_profile {
            return Err(BatchError::ProfileMismatch { task_id: id });
        }
        r.ligand.validate().map_err(invalid)?;
        r.options.validate().map_err(invalid)?;
        r.params.validate(r.variant, &r.options).map_err(invalid)?;
        let over = |limit| BatchError::OverBucketLimit { task_id: id, limit };
        if r.ligand.atoms.len() > spec.max_atoms {
            return Err(over("max_atoms"));
        }
        if r.ligand.joints.len() > spec.max_torsions {
            return Err(over("max_torsions"));
        }
        if r.ligand.intra_pairs.len() > spec.max_intra_pairs {
            return Err(over("max_intra_pairs"));
        }
        if r.poses.len() > spec.max_total_poses {
            return Err(over("max_total_poses"));
        }
        if r.poses
            .iter()
            .any(|p| p.torsions.len() != r.ligand.joints.len())
        {
            return Err(BatchError::Invalid {
                task_id: id,
                reason: "pose torsion count differs from ligand joints".into(),
            });
        }
    }

    // Next-fit by pose count, preserving request order.
    let mut member_lists: Vec<Vec<usize>> = Vec::new();
    let mut fill = 0usize;
    for (i, r) in requests.iter().enumerate() {
        if member_lists.is_empty() || fill + r.poses.len() > spec.max_total_poses {
            member_lists.push(Vec::new());
            fill = 0;
        }
        member_lists.last_mut().expect("bucket").push(i);
        fill += r.poses.len();
    }

    let mut buckets = Vec::with_capacity(member_lists.len());
    for members in member_lists {
        let mut groups: Vec<LaunchGroup> = Vec::new();
        for &i in &members {
            let mergeable = (mode == BatchMode::Packed)
                .then(|| {
                    groups
                        .iter()
                        .position(|g| same_launch(&requests[g.requests[0]], &requests[i]))
                })
                .flatten();
            match mergeable {
                Some(g) => {
                    groups[g].requests.push(i);
                    groups[g].total_poses += requests[i].poses.len();
                }
                None => groups.push(LaunchGroup {
                    requests: vec![i],
                    total_poses: requests[i].poses.len(),
                }),
            }
        }
        for g in &groups {
            let first = &requests[g.requests[0]];
            let l = &first.ligand;
            let moving: usize = l.joints.iter().map(|j| j.moving_atoms.len()).sum();
            let bytes = GpuLocalOptWorkspace::estimate_workspace_device_bytes(
                g.total_poses,
                l.atoms.len(),
                l.joints.len(),
                moving,
                l.intra_pairs.len(),
            )
            .unwrap_or(u64::MAX);
            if bytes > spec.max_workspace_bytes {
                return Err(BatchError::WorkspaceOverBudget {
                    task_id: first.task_id,
                    bytes,
                    budget: spec.max_workspace_bytes,
                });
            }
        }
        let total_poses = groups.iter().map(|g| g.total_poses).sum();
        buckets.push(Bucket {
            groups,
            total_poses,
        });
    }
    Ok(buckets)
}

/// Output of one launch for the concatenated poses of a group.
#[derive(Debug, Clone)]
pub struct LaunchOutput {
    pub results: Vec<LocalOptPoseResult>,
    pub kernel_ms: f64,
    /// Workspace allocation/upload time spent for this launch.
    pub setup_ms: f64,
}

/// Executes one packed launch. Implemented for CUDA by [`CudaLauncher`];
/// tests substitute deterministic fakes.
pub trait GroupLauncher {
    fn launch(
        &mut self,
        first: &LigandRequest,
        poses: &[LocalOptPoseF32],
    ) -> Result<LaunchOutput, String>;
}

#[derive(Debug, Clone)]
pub struct LigandSolve {
    /// Final pose results in the request's pose order.
    pub poses: Vec<LocalOptPoseResult>,
    /// Index into `poses` of the lowest `total_energy` (first on ties).
    pub best_index: usize,
    pub total_evaluations: u64,
}

#[derive(Debug, Clone)]
pub struct LigandOutcome {
    pub task_id: u64,
    pub num_atoms: usize,
    pub result: Result<LigandSolve, String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BatchTiming {
    pub pack_ms: f64,
    pub kernel_ms: f64,
    pub unpack_ms: f64,
    pub setup_ms: f64,
    pub wall_ms: f64,
    pub launches: usize,
    pub buckets: usize,
}

#[derive(Debug, Clone)]
pub struct BatchReport {
    /// One outcome per request, in request order.
    pub outcomes: Vec<LigandOutcome>,
    pub timing: BatchTiming,
}

/// Run a validated plan. Per-launch failures become per-request errors; they
/// never fabricate results and do not stop other launches.
pub fn run_plan<L: GroupLauncher>(
    requests: &[LigandRequest],
    buckets: &[Bucket],
    launcher: &mut L,
) -> BatchReport {
    let wall = Instant::now();
    let mut timing = BatchTiming {
        buckets: buckets.len(),
        ..BatchTiming::default()
    };
    let mut outcomes: Vec<Option<LigandOutcome>> = vec![None; requests.len()];
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.0;

    for group in buckets.iter().flat_map(|b| &b.groups) {
        let t = Instant::now();
        let mut packed = Vec::with_capacity(group.total_poses);
        for &i in &group.requests {
            packed.extend_from_slice(&requests[i].poses);
        }
        timing.pack_ms += ms(t);

        timing.launches += 1;
        let launched = launcher.launch(&requests[group.requests[0]], &packed);

        let t = Instant::now();
        let mut offset = 0usize;
        for &i in &group.requests {
            let r = &requests[i];
            let n = r.poses.len();
            let result = match &launched {
                Err(e) => Err(e.clone()),
                Ok(out) if out.results.len() != packed.len() => Err(format!(
                    "launch returned {} results for {} poses",
                    out.results.len(),
                    packed.len()
                )),
                Ok(out) => {
                    let poses = out.results[offset..offset + n].to_vec();
                    if poses
                        .iter()
                        .any(|p| p.pose.torsions.len() != r.ligand.joints.len())
                    {
                        Err("result torsion count differs from ligand joints".to_string())
                    } else {
                        let best_index = poses.iter().enumerate().fold(0, |b, (k, p)| {
                            if p.total_energy < poses[b].total_energy {
                                k
                            } else {
                                b
                            }
                        });
                        let total_evaluations =
                            poses.iter().map(|p| u64::from(p.evaluations)).sum();
                        Ok(LigandSolve {
                            poses,
                            best_index,
                            total_evaluations,
                        })
                    }
                }
            };
            outcomes[i] = Some(LigandOutcome {
                task_id: r.task_id,
                num_atoms: r.ligand.atoms.len(),
                result,
            });
            offset += n;
        }
        timing.unpack_ms += ms(t);
        if let Ok(out) = &launched {
            timing.kernel_ms += out.kernel_ms;
            timing.setup_ms += out.setup_ms;
        }
    }
    timing.wall_ms = ms(wall);
    BatchReport {
        outcomes: outcomes
            .into_iter()
            .map(|o| o.expect("every request belongs to exactly one group"))
            .collect(),
        timing,
    }
}

/// Plan and run `requests` against one shared grid.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub fn solve_on_device(
    session: &crate::CudaSession,
    grid: &crate::GpuReceptorGrid,
    weights: crate::FdVinaWeightsF32,
    requests: &[LigandRequest],
    spec: &BucketSpec,
    mode: BatchMode,
) -> Result<BatchReport, BatchError> {
    let buckets = plan_buckets(requests, spec, grid.profile(), mode)?;
    let mut launcher = CudaLauncher::new(session, grid, weights);
    Ok(run_plan(requests, &buckets, &mut launcher))
}

/// CUDA launcher on a shared grid. Keeps the most recent workspace and reuses
/// it for a following launch of the identical ligand that fits.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub struct CudaLauncher<'a> {
    session: &'a crate::CudaSession,
    grid: &'a crate::GpuReceptorGrid,
    weights: crate::FdVinaWeightsF32,
    cached: Option<(LocalOptLigandDesc, GpuLocalOptWorkspace)>,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl<'a> CudaLauncher<'a> {
    pub fn new(
        session: &'a crate::CudaSession,
        grid: &'a crate::GpuReceptorGrid,
        weights: crate::FdVinaWeightsF32,
    ) -> Self {
        Self {
            session,
            grid,
            weights,
            cached: None,
        }
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl GroupLauncher for CudaLauncher<'_> {
    fn launch(
        &mut self,
        first: &LigandRequest,
        poses: &[LocalOptPoseF32],
    ) -> Result<LaunchOutput, String> {
        let t = Instant::now();
        let reusable = self
            .cached
            .as_ref()
            .is_some_and(|(l, w)| *l == first.ligand && w.max_batch_size() >= poses.len());
        if !reusable {
            self.cached = None;
            let ws = self
                .session
                .create_local_opt_workspace(self.grid, &first.ligand, self.weights, poses.len())
                .map_err(|e| e.to_string())?;
            self.cached = Some((first.ligand.clone(), ws));
        }
        let setup_ms = t.elapsed().as_secs_f64() * 1000.0;
        let (_, ws) = self.cached.as_mut().expect("workspace");
        let r = ws
            .minimize_batch_with_variant(
                self.grid,
                first.variant,
                poses,
                first.options,
                first.params,
            )
            .map_err(|e| e.to_string())?;
        Ok(LaunchOutput {
            results: r.results,
            kernel_ms: r.timing.kernel_ms,
            setup_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FdLocalOptAtomF32, LocalOptTermination};

    fn ligand(atoms: usize) -> LocalOptLigandDesc {
        LocalOptLigandDesc {
            atoms: (0..atoms)
                .map(|i| FdLocalOptAtomF32 {
                    ref_x: i as f32,
                    radius: 1.9,
                    type_id: 0,
                    flags: 1,
                    ..Default::default()
                })
                .collect(),
            pivot_ref: [0.0; 3],
            joints: vec![],
            intra_pairs: vec![],
        }
    }

    fn pose(x: f32) -> LocalOptPoseF32 {
        LocalOptPoseF32 {
            translation: [x, 0.0, 0.0],
            orientation: [1.0, 0.0, 0.0, 0.0],
            torsions: vec![],
        }
    }

    fn req(task_id: u64, atoms: usize, xs: &[f32]) -> LigandRequest {
        LigandRequest {
            task_id,
            profile: CudaScoringProfile::Vina,
            ligand: ligand(atoms),
            poses: xs.iter().map(|&x| pose(x)).collect(),
            options: LocalOptOptions::default(),
            variant: CudaLocalOptimizerVariant::Opt00Bfgs,
            params: LocalOptVariantParams::default(),
        }
    }

    const SPEC: BucketSpec = BucketSpec {
        max_atoms: 64,
        max_torsions: 8,
        max_intra_pairs: 64,
        max_total_poses: 6,
        max_workspace_bytes: 1 << 30,
    };

    /// Energy = x translation + atoms, so unpacking errors change results.
    struct Fake {
        launches: Vec<usize>,
        fail_atoms: Option<usize>,
    }
    impl GroupLauncher for Fake {
        fn launch(
            &mut self,
            first: &LigandRequest,
            poses: &[LocalOptPoseF32],
        ) -> Result<LaunchOutput, String> {
            self.launches.push(poses.len());
            if self.fail_atoms == Some(first.ligand.atoms.len()) {
                return Err("simulated launch failure".into());
            }
            let n = first.ligand.atoms.len() as f32;
            Ok(LaunchOutput {
                results: poses
                    .iter()
                    .map(|p| LocalOptPoseResult {
                        pose: p.clone(),
                        inter_energy: 0.0,
                        intra_energy: 0.0,
                        box_penalty: 0.0,
                        total_energy: p.translation[0] + n,
                        gradient_norm: 0.0,
                        max_box_violation: 0.0,
                        iterations: 1,
                        evaluations: 7,
                        line_search_steps: 0,
                        termination: LocalOptTermination::GradientConverged,
                    })
                    .collect(),
                kernel_ms: 1.0,
                setup_ms: 0.5,
            })
        }
    }

    fn plan(reqs: &[LigandRequest], mode: BatchMode) -> Result<Vec<Bucket>, BatchError> {
        plan_buckets(reqs, &SPEC, CudaScoringProfile::Vina, mode)
    }

    #[test]
    fn empty_batch_is_empty_report() {
        let b = plan(&[], BatchMode::Packed).unwrap();
        assert!(b.is_empty());
        let rep = run_plan(
            &[],
            &b,
            &mut Fake {
                launches: vec![],
                fail_atoms: None,
            },
        );
        assert!(rep.outcomes.is_empty());
        assert_eq!(rep.timing.launches, 0);
    }

    #[test]
    fn bucketing_is_deterministic_and_packs_identical_ligands() {
        let reqs = vec![
            req(10, 3, &[1.0, 2.0]),
            req(11, 5, &[3.0]),
            req(12, 3, &[4.0, 5.0]),
            req(13, 3, &[6.0, 7.0]), // overflows 6 poses -> second bucket
        ];
        let a = plan(&reqs, BatchMode::Packed).unwrap();
        assert_eq!(a, plan(&reqs, BatchMode::Packed).unwrap());
        assert_eq!(a.len(), 2);
        assert_eq!(a[0].groups.len(), 2); // {10,12} packed, {11}
        assert_eq!(a[0].groups[0].requests, vec![0, 2]);
        assert_eq!(a[0].groups[0].total_poses, 4);
        let s = plan(&reqs, BatchMode::Sequential).unwrap();
        assert_eq!(s[0].groups.len(), 3);
    }

    #[test]
    fn packed_matches_sequential_and_preserves_task_ids() {
        let reqs = vec![
            req(42, 3, &[5.0, 1.0, 3.0]),
            req(7, 5, &[2.0]),
            req(99, 3, &[0.5, 9.0]),
        ];
        let run = |mode| {
            let mut f = Fake {
                launches: vec![],
                fail_atoms: None,
            };
            let rep = run_plan(&reqs, &plan(&reqs, mode).unwrap(), &mut f);
            (rep, f.launches)
        };
        let (packed, pl) = run(BatchMode::Packed);
        let (seq, sl) = run(BatchMode::Sequential);
        assert_eq!(pl, vec![5, 1]);
        assert_eq!(sl, vec![3, 1, 2]);
        let ids: Vec<u64> = packed.outcomes.iter().map(|o| o.task_id).collect();
        assert_eq!(ids, vec![42, 7, 99]);
        for (p, s) in packed.outcomes.iter().zip(&seq.outcomes) {
            let (p, s) = (p.result.as_ref().unwrap(), s.result.as_ref().unwrap());
            assert_eq!(p.best_index, s.best_index);
            let e = |x: &LigandSolve| x.poses.iter().map(|r| r.total_energy).collect::<Vec<_>>();
            assert_eq!(e(p), e(s));
        }
        let first = packed.outcomes[0].result.as_ref().unwrap();
        assert_eq!(first.best_index, 1);
        assert_eq!(first.total_evaluations, 21);
        assert_eq!(packed.outcomes[0].num_atoms, 3);
        assert_eq!(packed.timing.kernel_ms, 2.0);
    }

    #[test]
    fn rejections_happen_before_any_launch() {
        let mut bad_profile = req(1, 3, &[1.0]);
        bad_profile.profile = CudaScoringProfile::Vinardo;
        assert_eq!(
            plan(&[bad_profile], BatchMode::Packed).unwrap_err(),
            BatchError::ProfileMismatch { task_id: 1 }
        );
        assert_eq!(
            plan(&[req(1, 3, &[1.0]), req(1, 3, &[1.0])], BatchMode::Packed).unwrap_err(),
            BatchError::DuplicateTaskId(1)
        );
        assert_eq!(
            plan(&[req(2, 3, &[])], BatchMode::Packed).unwrap_err(),
            BatchError::EmptyPoses { task_id: 2 }
        );
        assert!(matches!(
            plan(&[req(3, 65, &[1.0])], BatchMode::Packed).unwrap_err(),
            BatchError::OverBucketLimit {
                limit: "max_atoms",
                ..
            }
        ));
        assert!(matches!(
            plan(&[req(4, 3, &[0.0; 7])], BatchMode::Packed).unwrap_err(),
            BatchError::OverBucketLimit {
                limit: "max_total_poses",
                ..
            }
        ));
        let tight = BucketSpec {
            max_workspace_bytes: 16,
            ..SPEC
        };
        assert!(matches!(
            plan_buckets(
                &[req(5, 3, &[1.0])],
                &tight,
                CudaScoringProfile::Vina,
                BatchMode::Packed
            )
            .unwrap_err(),
            BatchError::WorkspaceOverBudget { .. }
        ));
    }

    #[test]
    fn launch_failure_isolated_to_its_group() {
        let reqs = vec![req(1, 3, &[1.0]), req(2, 5, &[2.0])];
        let mut f = Fake {
            launches: vec![],
            fail_atoms: Some(5),
        };
        let rep = run_plan(&reqs, &plan(&reqs, BatchMode::Packed).unwrap(), &mut f);
        assert!(rep.outcomes[0].result.is_ok());
        assert!(rep.outcomes[1].result.is_err());
    }
}
