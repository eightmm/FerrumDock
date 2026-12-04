//! FD-010 cross-ligand batching over one shared immutable receptor grid.
//!
//! The homogeneous path batches requests at two levels:
//!
//! * a [`Bucket`] groups requests whose size limits ([`BucketSpec`]) and total
//!   pose count fit one scheduling unit;
//! * inside a bucket, requests with an identical ligand, options, variant and
//!   parameters are *packed* into one launch (poses concatenated, per-pose
//!   budgets unchanged); all other requests keep their own launch against the
//!   same grid.
//!
//! The ragged BFGS path also accepts distinct topologies in one launch.
//! Both paths preserve task IDs and per-ligand pose order.

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub mod resident;

use crate::{
    CudaError, CudaLocalOptimizerVariant, CudaScoringProfile, GpuLocalOptWorkspace,
    LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32, LocalOptPoseResult,
    LocalOptVariantParams,
};
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;
use std::time::Instant;

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use crate::{
    grid::GpuGridBufferLease, heterogeneous::FdRaggedLocalOptPoseU32, CudaBuffer, CudaContext,
    CudaEvent, CudaFunction, CudaSession, CudaStream, FdIntraPairU32, FdLocalOptAtomF32,
    FdTorsionJointU32, FdVinaWeightsF32, GpuReceptorGrid,
};
#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
use crate::{
    heterogeneous::{pack_ragged, LigandTask, RaggedPacking},
    FdLocalOptConfigF32, FdLocalOptSummaryF32, FdVec3F32, FdVec4F32, LocalOptTermination,
};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use std::sync::Arc;

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) const RAGGED_LOCAL_OPT_ENTRY: &str = "fd_vina_local_opt_ragged_f32";

/// Size limits of one bucket. Per-request limits apply to each ligand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BucketSpec {
    pub max_atoms: usize,
    pub max_torsions: usize,
    pub max_intra_pairs: usize,
    /// Pose cap per bucket (and so per packed launch).
    pub max_total_poses: usize,
    /// Device workspace cap per launch. Homogeneous launches use
    /// [`GpuLocalOptWorkspace::estimate_workspace_device_bytes`]. Ragged
    /// launches size their packed device buffers directly.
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

fn validate_requests(
    requests: &[LigandRequest],
    spec: &BucketSpec,
    grid_profile: CudaScoringProfile,
) -> Result<(), BatchError> {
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
    Ok(())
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
    validate_requests(requests, spec, grid_profile)?;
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
    /// Sum of trustworthy per-pose counters, even when pose decoding fails.
    pub observed_evaluations: u64,
    /// False when some submitted poses have no trustworthy counter.
    pub evaluations_complete: bool,
    pub result: Result<LigandSolve, String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BatchTiming {
    pub pack_ms: f64,
    /// Synchronous CUDA copy times, excluding allocation and host packing.
    pub htod_ms: f64,
    pub dtoh_ms: f64,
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

fn summarize_poses(poses: Vec<LocalOptPoseResult>) -> LigandSolve {
    let best_index = poses.iter().enumerate().fold(0, |best, (index, pose)| {
        if pose.total_energy < poses[best].total_energy {
            index
        } else {
            best
        }
    });
    let total_evaluations = poses.iter().map(|pose| u64::from(pose.evaluations)).sum();
    LigandSolve {
        poses,
        best_index,
        total_evaluations,
    }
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
        let first = &requests[group.requests[0]];
        let packed = if group.requests.len() == 1 {
            Cow::Borrowed(first.poses.as_slice())
        } else {
            let mut poses = Vec::with_capacity(group.total_poses);
            for &i in &group.requests {
                poses.extend_from_slice(&requests[i].poses);
            }
            Cow::Owned(poses)
        };
        timing.pack_ms += ms(t);

        timing.launches += 1;
        let launched = launcher.launch(first, &packed);

        let t = Instant::now();
        let mut results = launched.and_then(|out| {
            timing.kernel_ms += out.kernel_ms;
            timing.setup_ms += out.setup_ms;
            if out.results.len() != packed.len() {
                return Err(format!(
                    "launch returned {} results for {} poses",
                    out.results.len(),
                    packed.len()
                ));
            }
            Ok(out.results.into_iter())
        });
        for &i in &group.requests {
            let r = &requests[i];
            let mut observed_evaluations = 0;
            let mut evaluations_complete = false;
            let result = match &mut results {
                Err(e) => Err(e.clone()),
                Ok(remaining) => {
                    let poses: Vec<_> = remaining.by_ref().take(r.poses.len()).collect();
                    observed_evaluations = poses.iter().map(|p| u64::from(p.evaluations)).sum();
                    evaluations_complete = true;
                    if poses
                        .iter()
                        .any(|p| p.pose.torsions.len() != r.ligand.joints.len())
                    {
                        Err("result torsion count differs from ligand joints".to_string())
                    } else {
                        Ok(summarize_poses(poses))
                    }
                }
            };
            outcomes[i] = Some(LigandOutcome {
                observed_evaluations,
                evaluations_complete,
                task_id: r.task_id,
                num_atoms: r.ligand.atoms.len(),
                result,
            });
        }
        timing.unpack_ms += ms(t);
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

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
struct RaggedInput {
    packed: RaggedPacking,
    configs: Vec<FdLocalOptConfigF32>,
    translations: Vec<FdVec3F32>,
    orientations: Vec<FdVec4F32>,
    torsions: Vec<f32>,
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
fn host_buffer<T: Clone>(count: usize, value: T) -> Result<Vec<T>, CudaError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(count)
        .map_err(|_| CudaError::InvalidInput("cannot reserve ragged local opt host buffer"))?;
    buffer.resize(count, value);
    Ok(buffer)
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
fn prepare_ragged(
    requests: &[LigandRequest],
    spec: &BucketSpec,
    profile: CudaScoringProfile,
) -> Result<RaggedInput, BatchError> {
    prepare_ragged_for(requests, spec, profile, false)
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
fn prepare_ragged_for(
    requests: &[LigandRequest],
    spec: &BucketSpec,
    profile: CudaScoringProfile,
    resident: bool,
) -> Result<RaggedInput, BatchError> {
    validate_requests(requests, spec, profile)?;
    let mut total_poses = 0usize;
    let mut tasks = Vec::new();
    for r in requests {
        let invalid = |e: CudaError| BatchError::Invalid {
            task_id: r.task_id,
            reason: e.to_string(),
        };
        if r.variant != CudaLocalOptimizerVariant::Opt00Bfgs
            && !(resident && r.variant == CudaLocalOptimizerVariant::Opt01Lbfgs)
        {
            return Err(invalid(CudaError::InvalidInput(
                "ragged local opt requires opt00 BFGS",
            )));
        }
        crate::local_opt::validate_poses(&r.poses, r.ligand.joints.len(), r.ligand.atoms.len())
            .map_err(invalid)?;
        if r.poses.len() > spec.max_total_poses - total_poses {
            return Err(BatchError::OverBucketLimit {
                task_id: r.task_id,
                limit: "max_total_poses",
            });
        }
        total_poses += r.poses.len();
        tasks.push(LigandTask {
            task_id: r.task_id,
            ligand: &r.ligand,
            chains: r.poses.len() as u32,
        });
    }

    let uses_history = resident
        && requests
            .iter()
            .any(|r| r.variant == CudaLocalOptimizerVariant::Opt01Lbfgs);
    let packed = if uses_history {
        crate::heterogeneous::pack_ragged_with_history(
            &tasks,
            profile,
            spec.max_workspace_bytes,
            true,
        )?
    } else {
        pack_ragged(&tasks, profile, spec.max_workspace_bytes)?
    };
    let mut configs = host_buffer(requests.len(), FdLocalOptConfigF32::default())?;
    let mut translations = host_buffer(total_poses, FdVec3F32::default())?;
    let mut orientations = host_buffer(total_poses, FdVec4F32::default())?;
    let mut torsions = host_buffer(packed.scratch.torsions, 0.0)?;
    for (config, r) in configs.iter_mut().zip(requests) {
        let [pivot_x, pivot_y, pivot_z] = r.ligand.pivot_ref;
        let options = r.options;
        let params = r.params;
        *config = FdLocalOptConfigF32 {
            pivot_x,
            pivot_y,
            pivot_z,
            gradient_tolerance: options.gradient_tolerance,
            initial_step: options.initial_step,
            min_step: options.min_step,
            armijo_c1: options.armijo_c1,
            backtrack_factor: options.backtrack_factor,
            max_chart_rotation_rad: options.max_chart_rotation_rad,
            max_iterations: options.max_iterations,
            max_evaluations: options.max_evaluations,
            max_line_search_steps: options.max_line_search_steps,
            lbfgs_history: params.lbfgs_history,
            profile_id: profile as u32,
            cautious_eps: params.cautious_eps,
            curvature_c2: params.curvature_c2,
            max_step: params.max_step,
            adadelta_rho: params.adadelta_rho,
            adadelta_eps: params.adadelta_eps,
            adadelta_max_step_norm: params.adadelta_max_step_norm,
        };
    }
    for (index, (desc, pose)) in packed
        .poses
        .iter()
        .zip(requests.iter().flat_map(|r| &r.poses))
        .enumerate()
    {
        let [x, y, z] = pose.translation;
        translations[index] = FdVec3F32 { x, y, z, _pad: 0.0 };
        let [w, x, y, z] = pose.orientation;
        orientations[index] = FdVec4F32 { w, x, y, z };
        let offset = desc.torsion_offset as usize;
        torsions[offset..offset + desc.num_torsions as usize].copy_from_slice(&pose.torsions);
    }
    Ok(RaggedInput {
        packed,
        configs,
        translations,
        orientations,
        torsions,
    })
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
fn decode_ragged_pose(
    t: FdVec3F32,
    q: FdVec4F32,
    torsions: &[f32],
    s: FdLocalOptSummaryF32,
    options: LocalOptOptions,
) -> Result<LocalOptPoseResult, CudaError> {
    let translation = [t.x, t.y, t.z];
    let orientation = [q.w, q.x, q.y, q.z];
    if ![
        s.inter_energy,
        s.intra_energy,
        s.box_penalty,
        s.total_energy,
        s.gradient_norm,
        s.max_box_violation,
    ]
    .iter()
    .chain(&translation)
    .chain(&orientation)
    .chain(torsions)
    .all(|v| v.is_finite())
    {
        return Err(CudaError::InvalidInput("nonfinite ragged local opt output"));
    }
    let line_search_limit =
        (u64::from(s.iterations) + 1) * u64::from(options.max_line_search_steps);
    if s.evaluations > options.max_evaluations
        || s.iterations > options.max_iterations
        || u64::from(s.line_search_steps) > line_search_limit
    {
        return Err(CudaError::InvalidInput(
            "ragged local opt exceeded the per-pose budget",
        ));
    }
    let termination = match s.status {
        0 => LocalOptTermination::GradientConverged,
        1 => LocalOptTermination::MaximumIterations,
        2 => LocalOptTermination::MaximumEvaluations,
        3 => LocalOptTermination::LineSearchFailed,
        4 => LocalOptTermination::NumericalFailure,
        _ => {
            return Err(CudaError::InvalidInput(
                "unknown ragged BFGS termination status",
            ))
        }
    };
    Ok(LocalOptPoseResult {
        pose: LocalOptPoseF32 {
            translation,
            orientation,
            torsions: torsions.to_vec(),
        },
        inter_energy: s.inter_energy,
        intra_energy: s.intra_energy,
        box_penalty: s.box_penalty,
        total_energy: s.total_energy,
        gradient_norm: s.gradient_norm,
        max_box_violation: s.max_box_violation,
        iterations: s.iterations,
        evaluations: s.evaluations,
        line_search_steps: s.line_search_steps,
        termination,
    })
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
struct RaggedReadback {
    translations: Vec<FdVec3F32>,
    orientations: Vec<FdVec4F32>,
    summaries: Vec<FdLocalOptSummaryF32>,
    torsions: Vec<f32>,
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
impl RaggedReadback {
    fn outcomes(
        &self,
        requests: &[LigandRequest],
        descriptors: &[crate::heterogeneous::FdRaggedLocalOptPoseU32],
    ) -> Vec<LigandOutcome> {
        let mut start = 0;
        requests
            .iter()
            .map(|r| {
                let end = start + r.poses.len();
                let poses = (start..end)
                    .map(|i| {
                        let desc = descriptors[i];
                        let offset = desc.torsion_offset as usize;
                        decode_ragged_pose(
                            self.translations[i],
                            self.orientations[i],
                            &self.torsions[offset..offset + desc.num_torsions as usize],
                            self.summaries[i],
                            r.options,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>();
                let mut observed_evaluations = 0;
                let mut evaluations_complete = true;
                for summary in &self.summaries[start..end] {
                    if summary.evaluations <= r.options.max_evaluations {
                        observed_evaluations += u64::from(summary.evaluations);
                    } else {
                        evaluations_complete = false;
                    }
                }
                start = end;
                LigandOutcome {
                    observed_evaluations,
                    evaluations_complete,
                    task_id: r.task_id,
                    num_atoms: r.ligand.atoms.len(),
                    result: poses.map(summarize_poses).map_err(|e| e.to_string()),
                }
            })
            .collect()
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) struct RaggedDeviceBuffers {
    pub(crate) atoms: CudaBuffer<FdLocalOptAtomF32>,
    pub(crate) joints: CudaBuffer<FdTorsionJointU32>,
    pub(crate) moving_atoms: CudaBuffer<u32>,
    pub(crate) pairs: CudaBuffer<FdIntraPairU32>,
    pub(crate) weights: CudaBuffer<FdVinaWeightsF32>,
    pub(crate) configs: CudaBuffer<FdLocalOptConfigF32>,
    pub(crate) in_trans: CudaBuffer<FdVec3F32>,
    pub(crate) in_quat: CudaBuffer<FdVec4F32>,
    pub(crate) in_torsions: CudaBuffer<f32>,
    pub(crate) out_trans: CudaBuffer<FdVec3F32>,
    pub(crate) out_quat: CudaBuffer<FdVec4F32>,
    pub(crate) out_torsions: CudaBuffer<f32>,
    pub(crate) out_summary: CudaBuffer<FdLocalOptSummaryF32>,
    pub(crate) work_coords: CudaBuffer<FdVec3F32>,
    pub(crate) work_atom_grads: CudaBuffer<FdVec3F32>,
    pub(crate) work_vecs: CudaBuffer<f32>,
    pub(crate) work_hessian: CudaBuffer<f32>,
    pub(crate) poses: CudaBuffer<FdRaggedLocalOptPoseU32>,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl RaggedDeviceBuffers {
    fn upload(
        context: &Arc<CudaContext>,
        input: &RaggedInput,
        weights: FdVinaWeightsF32,
    ) -> Result<(Self, f64), CudaError> {
        macro_rules! alloc {
            ($count:expr) => {
                CudaBuffer::alloc(Arc::clone(context), $count)?
            };
        }
        let packed = &input.packed;
        let ligands = &packed.ligands;
        let scratch = &packed.scratch;
        let n = packed.poses.len();
        let buffers = Self {
            atoms: alloc!(ligands.atoms.len()),
            joints: alloc!(ligands.joints.len().max(1)),
            moving_atoms: alloc!(ligands.moving_atoms.len().max(1)),
            pairs: alloc!(ligands.pairs.len().max(1)),
            weights: alloc!(1),
            configs: alloc!(input.configs.len()),
            in_trans: alloc!(n),
            in_quat: alloc!(n),
            in_torsions: alloc!(scratch.torsions.max(1)),
            out_trans: alloc!(n),
            out_quat: alloc!(n),
            out_torsions: alloc!(scratch.torsions.max(1)),
            out_summary: alloc!(n),
            work_coords: alloc!(scratch.coords),
            work_atom_grads: alloc!(scratch.coords),
            work_vecs: alloc!(scratch.vecs),
            work_hessian: alloc!(scratch.aux),
            poses: alloc!(n),
        };
        let upload = Instant::now();
        buffers.atoms.copy_from_slice(&ligands.atoms)?;
        if !ligands.joints.is_empty() {
            buffers.joints.copy_from_slice(&ligands.joints)?;
        }
        if !ligands.moving_atoms.is_empty() {
            buffers
                .moving_atoms
                .copy_from_slice(&ligands.moving_atoms)?;
        }
        if !ligands.pairs.is_empty() {
            buffers.pairs.copy_from_slice(&ligands.pairs)?;
        }
        buffers.weights.copy_from_slice(&[weights])?;
        buffers.configs.copy_from_slice(&input.configs)?;
        buffers.in_trans.copy_from_slice(&input.translations)?;
        buffers.in_quat.copy_from_slice(&input.orientations)?;
        if !input.torsions.is_empty() {
            buffers.in_torsions.copy_from_slice(&input.torsions)?;
        }
        buffers.poses.copy_from_slice(&packed.poses)?;
        Ok((buffers, upload.elapsed().as_secs_f64() * 1000.0))
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
struct RaggedCuda {
    context: Arc<CudaContext>,
    grid: GpuGridBufferLease,
    function: CudaFunction,
    stream: CudaStream,
    begin: CudaEvent,
    end: CudaEvent,
    buffers: RaggedDeviceBuffers,
}

/// Reusable thread-per-pose BFGS workspace for a fixed grid and explicit starts.
/// Repeated solves use the same uploaded inputs and an owned stream. The
/// workspace retains the grid buffers independently of the caller's grid.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub struct RaggedLocalOptWorkspace<'a> {
    cuda: Option<RaggedCuda>,
    requests: Cow<'a, [LigandRequest]>,
    pending_htod_ms: f64,
    poses: Vec<FdRaggedLocalOptPoseU32>,
    torsion_count: usize,
    pack_ms: f64,
    setup_ms: f64,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl<'a> RaggedLocalOptWorkspace<'a> {
    /// Validate and upload one batch. All requests must fit the supplied caps
    /// together. The workspace byte limit covers the allocations for this
    /// launch, excluding the shared grid, module and CUDA allocator overhead.
    pub fn new(
        session: &CudaSession,
        grid: &GpuReceptorGrid,
        weights: FdVinaWeightsF32,
        requests: &'a [LigandRequest],
        spec: &BucketSpec,
    ) -> Result<Self, BatchError> {
        Self::from_requests(session, grid, weights, Cow::Borrowed(requests), spec)
    }

    /// Own the validated layout for a series of solves with changing starts.
    pub fn from_owned_requests(
        session: &CudaSession,
        grid: &GpuReceptorGrid,
        weights: FdVinaWeightsF32,
        requests: Vec<LigandRequest>,
        spec: &BucketSpec,
    ) -> Result<RaggedLocalOptWorkspace<'static>, BatchError> {
        RaggedLocalOptWorkspace::from_requests(session, grid, weights, Cow::Owned(requests), spec)
    }

    fn from_requests(
        session: &CudaSession,
        grid: &GpuReceptorGrid,
        weights: FdVinaWeightsF32,
        requests: Cow<'a, [LigandRequest]>,
        spec: &BucketSpec,
    ) -> Result<Self, BatchError> {
        if !Arc::ptr_eq(&session.context, grid.context()) {
            return Err(CudaError::InvalidInput(
                "grid belongs to a different CUDA session/context",
            )
            .into());
        }
        let context = grid.context();
        context.ensure_submissions()?;
        crate::local_opt::validate_weights(weights)?;
        if grid.build_weights().is_some_and(|w| w != weights) {
            return Err(CudaError::InvalidInput(
                "local opt weights differ from the weights the grid was built with",
            )
            .into());
        }
        let start = Instant::now();
        let input = prepare_ragged(&requests, spec, grid.profile())?;
        let pack_ms = start.elapsed().as_secs_f64() * 1000.0;
        let start = Instant::now();
        let (buffers, pending_htod_ms) = RaggedDeviceBuffers::upload(context, &input, weights)?;
        let cuda = RaggedCuda {
            context: Arc::clone(context),
            grid: grid.buffer_lease(),
            function: grid.context().function(RAGGED_LOCAL_OPT_ENTRY)?,
            stream: CudaStream::create(Arc::clone(context))?,
            begin: CudaEvent::create(Arc::clone(context))?,
            end: CudaEvent::create(Arc::clone(context))?,
            buffers,
        };
        Ok(Self {
            cuda: Some(cuda),
            requests,
            pending_htod_ms,
            poses: input.packed.poses,
            torsion_count: input.packed.scratch.torsions,
            pack_ms,
            setup_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Update starts in the original request and pose order without uploading
    /// the immutable topology, grid or optimizer configuration again.
    pub fn replace_starts(&mut self, starts: &[Vec<LocalOptPoseF32>]) -> Result<(), CudaError> {
        if starts.len() != self.requests.len() {
            return Err(CudaError::InvalidInput(
                "ragged start request count changed",
            ));
        }
        let mut trans = Vec::with_capacity(self.poses.len());
        let mut quat = Vec::with_capacity(self.poses.len());
        let mut torsions = Vec::with_capacity(self.torsion_count);
        for (poses, request) in starts.iter().zip(self.requests.iter()) {
            if poses.len() != request.poses.len() {
                return Err(CudaError::InvalidInput("ragged start count changed"));
            }
            crate::local_opt::validate_poses(
                poses,
                request.ligand.joints.len(),
                request.ligand.atoms.len(),
            )?;
            for pose in poses {
                let [x, y, z] = pose.translation;
                let [w, qx, qy, qz] = pose.orientation;
                trans.push(FdVec3F32 { x, y, z, _pad: 0.0 });
                quat.push(FdVec4F32 {
                    w,
                    x: qx,
                    y: qy,
                    z: qz,
                });
                torsions.extend_from_slice(&pose.torsions);
            }
        }
        let cuda = self
            .cuda
            .as_ref()
            .ok_or(CudaError::InvalidInput("ragged workspace is unusable"))?;
        cuda.context.ensure_submissions()?;
        let start = Instant::now();
        let buffers = &cuda.buffers;
        let upload = buffers
            .in_trans
            .copy_from_slice(&trans)
            .and_then(|()| buffers.in_quat.copy_from_slice(&quat))
            .and_then(|()| {
                if torsions.is_empty() {
                    Ok(())
                } else {
                    buffers.in_torsions.copy_from_slice(&torsions)
                }
            });
        self.pending_htod_ms += start.elapsed().as_secs_f64() * 1000.0;
        if upload.is_err() {
            // A partial copy makes the old pose cohort unusable.
            self.cuda.take();
        }
        upload
    }

    /// Submit one synchronous solve. Each request gets one outcome in input
    /// order. Launch or readback errors are reported for every affected task.
    pub fn solve(&mut self) -> BatchReport {
        let start = Instant::now();
        let mut timing = BatchTiming {
            htod_ms: std::mem::take(&mut self.pending_htod_ms),
            buckets: 1,
            ..BatchTiming::default()
        };
        let mut attempted_launch = false;
        let outcomes = self
            .solve_inner(&mut timing, &mut attempted_launch)
            .unwrap_or_else(|error| {
                let reason = error.to_string();
                self.requests
                    .iter()
                    .map(|r| LigandOutcome {
                        observed_evaluations: 0,
                        evaluations_complete: !attempted_launch,
                        task_id: r.task_id,
                        num_atoms: r.ligand.atoms.len(),
                        result: Err(reason.clone()),
                    })
                    .collect()
            });
        timing.wall_ms = start.elapsed().as_secs_f64() * 1000.0;
        BatchReport { outcomes, timing }
    }

    fn solve_inner(
        &mut self,
        timing: &mut BatchTiming,
        attempted_launch: &mut bool,
    ) -> Result<Vec<LigandOutcome>, CudaError> {
        let cuda = self.cuda.as_ref().ok_or(CudaError::InvalidInput(
            "ragged local opt workspace is unusable after a failed synchronization",
        ))?;
        cuda.context.ensure_submissions()?;
        let submitted = cuda.begin.record(&cuda.stream).and_then(|()| {
            *attempted_launch = true;
            cuda.function
                .launch_ragged_local_opt(&cuda.stream, &cuda.grid, &cuda.buffers)?;
            timing.launches = 1;
            cuda.end.record(&cuda.stream)
        });
        // A launch error can follow earlier enqueues. Driver completion
        // leases retain the grid and all remaining allocations after a failed wait.
        if let Err(error) = cuda.stream.synchronize() {
            cuda.context.stop_submissions();
            drop(self.cuda.take());
            return Err(error);
        }
        submitted?;
        timing.kernel_ms = f64::from(cuda.begin.elapsed_ms(&cuda.end)?);

        let n = self.poses.len();
        let mut output = RaggedReadback {
            translations: host_buffer(n, FdVec3F32::default())?,
            orientations: host_buffer(n, FdVec4F32::default())?,
            summaries: host_buffer(n, FdLocalOptSummaryF32::default())?,
            torsions: host_buffer(self.torsion_count, 0.0)?,
        };
        let download = Instant::now();
        cuda.buffers
            .out_trans
            .copy_to_slice(&mut output.translations)?;
        cuda.buffers
            .out_quat
            .copy_to_slice(&mut output.orientations)?;
        cuda.buffers
            .out_summary
            .copy_to_slice(&mut output.summaries)?;
        if !output.torsions.is_empty() {
            cuda.buffers
                .out_torsions
                .copy_to_slice(&mut output.torsions)?;
        }
        timing.dtoh_ms = download.elapsed().as_secs_f64() * 1000.0;
        let start = Instant::now();
        let outcomes = output.outcomes(&self.requests, &self.poses);
        timing.unpack_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(outcomes)
    }
}

/// Run one ragged BFGS launch on a shared grid. For repeated measurements of
/// the same inputs, construct a [RaggedLocalOptWorkspace] and call its solve method.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub fn solve_ragged_on_device(
    session: &CudaSession,
    grid: &GpuReceptorGrid,
    weights: FdVinaWeightsF32,
    requests: &[LigandRequest],
    spec: &BucketSpec,
) -> Result<BatchReport, BatchError> {
    let start = Instant::now();
    let mut workspace = RaggedLocalOptWorkspace::new(session, grid, weights, requests, spec)?;
    let mut report = workspace.solve();
    report.timing.pack_ms = workspace.pack_ms;
    report.timing.setup_ms = workspace.setup_ms;
    report.timing.wall_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(report)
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

    pub(super) fn req(task_id: u64, atoms: usize, xs: &[f32]) -> LigandRequest {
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

    pub(super) const SPEC: BucketSpec = BucketSpec {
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

    #[test]
    fn ragged_rejects_incompatible_inputs_and_aggregate_pose_cap() {
        let profile = CudaScoringProfile::Vina;
        let mut request = req(42, 3, &[1.0]);
        request.variant = CudaLocalOptimizerVariant::Opt01Lbfgs;
        assert!(matches!(
            prepare_ragged(&[request.clone()], &SPEC, profile),
            Err(BatchError::Invalid { task_id: 42, reason }) if reason.contains("opt00")
        ));
        request.variant = CudaLocalOptimizerVariant::Opt00Bfgs;
        request.profile = CudaScoringProfile::Vinardo;
        assert!(matches!(
            prepare_ragged(&[request.clone()], &SPEC, profile),
            Err(BatchError::ProfileMismatch { task_id: 42 })
        ));
        request.profile = profile;
        request.poses[0].orientation = [0.0; 4];
        assert!(matches!(
            prepare_ragged(&[request], &SPEC, profile),
            Err(BatchError::Invalid { task_id: 42, reason }) if reason.contains("unit quaternion")
        ));
        assert!(matches!(
            prepare_ragged(
                &[req(7, 1, &[0.0; 4]), req(9, 2, &[0.0; 3])],
                &SPEC,
                profile
            ),
            Err(BatchError::OverBucketLimit {
                task_id: 9,
                limit: "max_total_poses"
            })
        ));
    }

    #[test]
    fn ragged_readback_preserves_starts_task_order_and_per_pose_caps() {
        let mut flexible = req(42, 3, &[5.0, 1.0]);
        flexible.ligand.joints.push(crate::TorsionJointDesc {
            parent_atom: 0,
            child_atom: 1,
            moving_atoms: vec![2],
        });
        flexible.ligand.pivot_ref = [3.0, 4.0, 5.0];
        flexible.poses[0].torsions = vec![0.7];
        flexible.poses[1].torsions = vec![-0.7];
        flexible.options.max_iterations = 0;
        flexible.options.max_evaluations = 1;
        flexible.options.max_line_search_steps = 2;
        let mut rigid = req(7, 2, &[2.0]);
        rigid.options.max_evaluations = 3;
        let requests = [flexible, rigid];
        let input = prepare_ragged(&requests, &SPEC, CudaScoringProfile::Vina).unwrap();
        let config = input.configs[0];
        assert_eq!(
            [config.pivot_x, config.pivot_y, config.pivot_z],
            [3.0, 4.0, 5.0]
        );
        assert_eq!(
            [
                config.max_iterations,
                config.max_evaluations,
                config.max_line_search_steps
            ],
            [0, 1, 2]
        );
        assert_eq!(input.configs[1].max_evaluations, 3);
        let mut output = RaggedReadback {
            summaries: input
                .translations
                .iter()
                .zip([1, 1, 3])
                .map(|(t, evaluations)| FdLocalOptSummaryF32 {
                    total_energy: t.x,
                    evaluations,
                    ..Default::default()
                })
                .collect(),
            translations: input.translations,
            orientations: input.orientations,
            torsions: input.torsions,
        };
        let outcomes = output.outcomes(&requests, &input.packed.poses);
        assert_eq!(
            outcomes.iter().map(|o| o.task_id).collect::<Vec<_>>(),
            [42, 7]
        );
        let first = outcomes[0].result.as_ref().unwrap();
        assert_eq!(first.best_index, 1);
        assert_eq!(first.total_evaluations, 2);
        for (result, start) in first.poses.iter().zip(&requests[0].poses) {
            assert_eq!(result.pose.translation, start.translation);
            assert_eq!(result.pose.orientation, start.orientation);
            assert_eq!(result.pose.torsions, start.torsions);
        }
        assert_eq!(outcomes[1].result.as_ref().unwrap().poses[0].evaluations, 3);
        output.translations[1].x = f32::NAN;
        let outcomes = output.outcomes(&requests, &input.packed.poses);
        assert!(outcomes[0].result.is_err());
        assert_eq!(outcomes[0].observed_evaluations, 2);
        assert!(outcomes[0].evaluations_complete);
        output.translations[1].x = 1.0;
        output.summaries[1].evaluations = 2;
        let outcomes = output.outcomes(&requests, &input.packed.poses);
        assert!(outcomes[0]
            .result
            .as_ref()
            .unwrap_err()
            .contains("per-pose budget"));
        assert_eq!(outcomes[0].observed_evaluations, 1);
        assert!(!outcomes[0].evaluations_complete);
        assert_eq!(outcomes[1].observed_evaluations, 3);
        assert!(outcomes[1].evaluations_complete && outcomes[1].result.is_ok());
    }
}
