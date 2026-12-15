//! P0 #5: Cooperative GPU local-optimizer execution mapping dispatch and
//! safe reduction verification reference.
//!
//! Selects a deterministic [`ExecutionMapping`] (`ThreadPerPose`, `WarpPerPose`,
//! or `BlockPerPose`) from ligand/problem complexity, batch size, optimizer
//! variant, and device launch geometry, and provides safe FP32 butterfly/tree
//! reduction references for validating cooperative reductions against serial
//! evaluation.

use crate::{CudaError, CudaLocalOptimizerVariant, FD_LBFGS_MAX_HISTORY};
use std::fmt;

/// Standard NVIDIA warp width in lanes.
pub const CUDA_WARP_SIZE: u32 = 32;

/// Device execution granularity for batched pose evaluation and local optimization.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionMapping {
    /// One thread owns an entire pose (highest throughput for small ligands at large batches).
    ThreadPerPose = 0,
    /// One 32-lane warp cooperates on a pose using warp-shuffle reductions.
    WarpPerPose = 1,
    /// One cooperative thread block owns a pose using shared-memory tree reductions.
    BlockPerPose = 2,
}

impl ExecutionMapping {
    pub const ALL: [Self; 3] = [Self::ThreadPerPose, Self::WarpPerPose, Self::BlockPerPose];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ThreadPerPose => "thread-per-pose",
            Self::WarpPerPose => "warp-per-pose",
            Self::BlockPerPose => "block-per-pose",
        }
    }

    /// Number of threads cooperating on one pose for a given CTA block size.
    pub const fn lanes_per_pose(self, block_dim_x: u32) -> u32 {
        match self {
            Self::ThreadPerPose => 1,
            Self::WarpPerPose => CUDA_WARP_SIZE,
            Self::BlockPerPose => block_dim_x,
        }
    }
}

impl fmt::Display for ExecutionMapping {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Complexity and batch inputs driving cooperative local-optimizer dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoopWorkloadSpec {
    pub atom_count: u32,
    pub active_torsion_count: u32,
    pub intra_pair_count: u32,
    /// Parameter space dimension (`6 + active_torsion_count`).
    pub opt_dim: u32,
    pub pose_batch_size: u32,
    pub optimizer_kind: CudaLocalOptimizerVariant,
}

impl CoopWorkloadSpec {
    /// Construct a validated workload spec with `opt_dim = 6 + active_torsion_count`.
    pub fn new(
        atom_count: u32,
        active_torsion_count: u32,
        intra_pair_count: u32,
        pose_batch_size: u32,
        optimizer_kind: CudaLocalOptimizerVariant,
    ) -> Result<Self, CudaError> {
        let opt_dim = 6u32
            .checked_add(active_torsion_count)
            .ok_or(CudaError::InvalidInput("opt_dim overflow"))?;
        let spec = Self {
            atom_count,
            active_torsion_count,
            intra_pair_count,
            opt_dim,
            pose_batch_size,
            optimizer_kind,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validate workload dimensions and `opt_dim == 6 + active_torsion_count`.
    pub fn validate(&self) -> Result<(), CudaError> {
        if self.atom_count == 0 {
            return Err(CudaError::InvalidInput("atom_count must be positive"));
        }
        if self.pose_batch_size == 0 {
            return Err(CudaError::InvalidInput("pose_batch_size must be positive"));
        }
        let expected_dim = 6u32
            .checked_add(self.active_torsion_count)
            .ok_or(CudaError::InvalidInput("active_torsion_count overflow"))?;
        if self.opt_dim != expected_dim {
            return Err(CudaError::InvalidInput(
                "opt_dim must equal 6 + active_torsion_count",
            ));
        }
        Ok(())
    }

    /// Total atom + intra-pair work units per objective evaluation.
    pub const fn parallel_work_units(&self) -> u64 {
        self.atom_count as u64 + self.intra_pair_count as u64
    }

    /// Per-pose auxiliary `f32` count required by the selected optimizer variant.
    pub fn per_pose_aux_floats(&self) -> Result<u64, CudaError> {
        let dim = u64::from(self.opt_dim);
        let aux = match self.optimizer_kind {
            CudaLocalOptimizerVariant::Opt00Bfgs => dim
                .checked_mul(dim)
                .ok_or(CudaError::InvalidInput("aux stride overflow"))?,
            CudaLocalOptimizerVariant::Opt01Lbfgs
            | CudaLocalOptimizerVariant::Opt02CautiousLbfgs => 2u64
                .checked_mul(u64::from(FD_LBFGS_MAX_HISTORY))
                .and_then(|v| v.checked_mul(dim.saturating_add(1)))
                .ok_or(CudaError::InvalidInput("aux stride overflow"))?,
            CudaLocalOptimizerVariant::Opt03Adadelta => dim
                .checked_mul(2)
                .ok_or(CudaError::InvalidInput("aux stride overflow"))?,
        };
        Ok(aux)
    }
}

/// Target GPU SM/CTA launch geometry used for occupancy estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceLaunchProfile {
    pub sm_count: u32,
    pub max_threads_per_sm: u32,
    pub max_blocks_per_sm: u32,
    /// Effective limit for a one-dimensional block.
    pub max_threads_per_block: u32,
    pub max_grid_x: u32,
    /// Per-block shared memory limit without a kernel opt-in.
    pub shared_mem_per_block_bytes: u32,
    pub shared_mem_per_sm_bytes: u32,
    pub registers_per_block: u32,
    pub registers_per_sm: u32,
}

impl Default for DeviceLaunchProfile {
    /// Conservative workstation SM model (32-lane warps, 1536 threads/SM).
    fn default() -> Self {
        Self {
            sm_count: 64,
            max_threads_per_sm: 1536,
            max_blocks_per_sm: 16,
            max_threads_per_block: 1024,
            max_grid_x: i32::MAX as u32,
            shared_mem_per_block_bytes: 49_152,
            shared_mem_per_sm_bytes: 65_536,
            registers_per_block: 65_536,
            registers_per_sm: 65_536,
        }
    }
}

impl DeviceLaunchProfile {
    pub fn validate(&self) -> Result<(), CudaError> {
        if self.sm_count == 0
            || self.max_threads_per_sm < CUDA_WARP_SIZE
            || self.max_blocks_per_sm == 0
            || self.max_threads_per_block < CUDA_WARP_SIZE
            || self.max_threads_per_block > self.max_threads_per_sm
            || self.max_grid_x == 0
            || self.shared_mem_per_block_bytes == 0
            || self.shared_mem_per_sm_bytes == 0
            || self.registers_per_block == 0
            || self.registers_per_sm < CUDA_WARP_SIZE
        {
            return Err(CudaError::InvalidInput("invalid device launch profile"));
        }
        Ok(())
    }
}

/// Primary deterministic reason explaining why a mapping won selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchReason {
    SmallLigandHighBatchThroughput,
    SmallBatchLatencySaturateSms,
    ModerateComplexityWarpCoop,
    HighComplexityBlockCoop,
    OptimizerStatePressureCoop,
}

impl DispatchReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SmallLigandHighBatchThroughput => {
                "small ligand with saturating batch favors thread-per-pose throughput"
            }
            Self::SmallBatchLatencySaturateSms => {
                "small pose batch favors cooperative mapping to saturate SMs"
            }
            Self::ModerateComplexityWarpCoop => {
                "moderate ligand/torsion complexity favors warp-shuffle cooperation"
            }
            Self::HighComplexityBlockCoop => {
                "high atom/pair/torsion complexity favors block-wide cooperative reduction"
            }
            Self::OptimizerStatePressureCoop => {
                "optimizer state footprint favors cooperative distribution over thread-local storage"
            }
        }
    }
}

/// Occupancy, resource, and work-efficiency metrics for one candidate mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MappingCandidateMetrics {
    pub mapping: ExecutionMapping,
    pub block_dim_x: u32,
    pub grid_dim_x: u32,
    pub poses_per_block: u32,
    /// Estimated scratch bytes per block, saturated at `u32::MAX` for display.
    pub dynamic_shared_bytes: u32,
    pub estimated_regs_per_thread: u32,
    /// Zero indicates the proposed candidate fails the host launch model.
    pub estimated_active_warps_per_sm: u32,
    pub estimated_occupancy: f32,
    pub sm_saturation: f32,
    pub lane_utilization: f32,
    pub score: f32,
}

/// Complete deterministic dispatch plan with winner and all evaluated alternatives.
#[derive(Debug, Clone, PartialEq)]
pub struct CoopDispatchPlan {
    pub workload: CoopWorkloadSpec,
    pub selected: ExecutionMapping,
    pub selected_metrics: MappingCandidateMetrics,
    pub reason: DispatchReason,
    pub candidates: [MappingCandidateMetrics; 3],
    pub per_pose_aux_floats: u64,
}

/// Rank launch shapes that fit the host resource model for this workload.
///
/// Scratch and register estimates describe the proposed shapes. The actual
/// JIT-compiled kernel and submitted geometry have their own resource checks.
pub fn select_execution_mapping(
    workload: CoopWorkloadSpec,
    device: DeviceLaunchProfile,
) -> Result<CoopDispatchPlan, CudaError> {
    workload.validate()?;
    device.validate()?;
    let per_pose_aux_floats = workload.per_pose_aux_floats()?;

    let candidates = [
        evaluate_candidate(ExecutionMapping::ThreadPerPose, &workload, &device),
        evaluate_candidate(ExecutionMapping::WarpPerPose, &workload, &device),
        evaluate_candidate(ExecutionMapping::BlockPerPose, &workload, &device),
    ];

    // Strict comparison keeps ties in Thread -> Warp -> Block order.
    let mut best: Option<MappingCandidateMetrics> = None;
    for candidate in candidates {
        if candidate.estimated_active_warps_per_sm > 0
            && best.is_none_or(|current| candidate.score > current.score)
        {
            best = Some(candidate);
        }
    }
    let selected_metrics = best.ok_or(CudaError::LaunchLimit(
        "no cooperative dispatch candidate fits the device launch profile",
    ))?;
    let selected = selected_metrics.mapping;
    let reason = classify_reason(&workload, &device, selected);

    Ok(CoopDispatchPlan {
        workload,
        selected,
        selected_metrics,
        reason,
        candidates,
        per_pose_aux_floats,
    })
}

fn evaluate_candidate(
    mapping: ExecutionMapping,
    w: &CoopWorkloadSpec,
    d: &DeviceLaunchProfile,
) -> MappingCandidateMetrics {
    let work_units = w.parallel_work_units();

    let cooperative_block_limit = d.max_threads_per_block / CUDA_WARP_SIZE * CUDA_WARP_SIZE;
    let opt_dim = u64::from(w.opt_dim);
    let (block_dim_x, poses_per_block, shared_bytes) = match mapping {
        ExecutionMapping::ThreadPerPose => {
            let block = 128u32.min(d.max_threads_per_block);
            (block, block, 0)
        }
        ExecutionMapping::WarpPerPose => {
            let block = if w.pose_batch_size <= d.sm_count {
                CUDA_WARP_SIZE
            } else if w.pose_batch_size <= d.sm_count.saturating_mul(4) {
                (CUDA_WARP_SIZE * 2).min(cooperative_block_limit)
            } else {
                128u32.min(cooperative_block_limit)
            };
            let poses = block / CUDA_WARP_SIZE;
            // Only small per-warp scratch for parameter-gradient/dot reductions.
            let shared = u64::from(poses) * (opt_dim + 8) * 4;
            (block, poses, shared)
        }
        ExecutionMapping::BlockPerPose => {
            let raw_block = if work_units >= 256 || w.opt_dim >= 24 {
                256u32
            } else if work_units >= 96 || w.opt_dim >= 14 {
                128u32
            } else {
                64u32
            };
            let block = raw_block.min(cooperative_block_limit);
            let warps = u64::from(block / CUDA_WARP_SIZE);
            // Shared storage for warp tree reductions, atom coords cache, and parameter gradients.
            let shared = (warps * 8 + opt_dim * 2 + u64::from(w.atom_count.min(256)) * 4) * 4;
            (block, 1, shared)
        }
    };

    let grid_dim_x = w.pose_batch_size.div_ceil(poses_per_block);
    let regs_per_thread = estimate_registers_per_thread(mapping, w);

    let max_warps_per_sm = d.max_threads_per_sm / CUDA_WARP_SIZE;
    let warps_per_block = block_dim_x.div_ceil(CUDA_WARP_SIZE);
    // Model allocation granularity separately from the raw per-thread estimate.
    let allocated_regs_per_thread = regs_per_thread.next_multiple_of(8);
    let allocated_regs_per_warp =
        (allocated_regs_per_thread * CUDA_WARP_SIZE).next_multiple_of(256);
    let regs_per_block = allocated_regs_per_warp * warps_per_block;
    let blocks_by_smem = u64::from(d.shared_mem_per_sm_bytes)
        .checked_div(shared_bytes)
        .map_or(d.max_blocks_per_sm, |blocks| blocks as u32);
    let active_blocks_per_sm = if grid_dim_x > d.max_grid_x
        || shared_bytes > u64::from(d.shared_mem_per_block_bytes)
        || regs_per_block > d.registers_per_block
    {
        0
    } else {
        d.max_blocks_per_sm
            .min(max_warps_per_sm / warps_per_block)
            .min(d.registers_per_sm / regs_per_block)
            .min(blocks_by_smem)
    };
    let active_warps_per_sm = active_blocks_per_sm * warps_per_block;
    let sm_occupancy = (active_warps_per_sm as f32 / max_warps_per_sm as f32).clamp(0.0, 1.0);
    let grid_coverage = (grid_dim_x as f32 / d.sm_count as f32).clamp(0.0, 1.0);
    let estimated_occupancy = sm_occupancy * grid_coverage;

    // Effective active warps driven by actual pose_batch_size (avoid counting padded idle lanes).
    let effective_warps = match mapping {
        ExecutionMapping::ThreadPerPose => w.pose_batch_size.div_ceil(CUDA_WARP_SIZE),
        ExecutionMapping::WarpPerPose => w.pose_batch_size,
        ExecutionMapping::BlockPerPose => w.pose_batch_size.saturating_mul(warps_per_block),
    };
    let target_warps = d.sm_count as f32 * (max_warps_per_sm as f32 * 0.5);
    let sm_saturation = (effective_warps as f32 / target_warps.max(1.0)).clamp(0.0, 1.0);

    // Fraction of lanes in a pose group kept busy by atom + intra-pair work.
    let lanes = mapping.lanes_per_pose(block_dim_x) as f32;
    let lane_utilization = match mapping {
        ExecutionMapping::ThreadPerPose => {
            if w.pose_batch_size < CUDA_WARP_SIZE {
                w.pose_batch_size as f32 / CUDA_WARP_SIZE as f32
            } else {
                1.0
            }
        }
        ExecutionMapping::WarpPerPose | ExecutionMapping::BlockPerPose => {
            (work_units as f32 / lanes).clamp(0.05, 1.0)
        }
    };

    // State pressure penalty when ThreadPerPose carries heavy optimizer state in local registers.
    let opt_pressure_penalty = match (mapping, w.optimizer_kind) {
        (ExecutionMapping::ThreadPerPose, CudaLocalOptimizerVariant::Opt00Bfgs) => {
            ((w.opt_dim as f32 - 9.0).max(0.0) / 5.0).min(1.5)
        }
        (
            ExecutionMapping::ThreadPerPose,
            CudaLocalOptimizerVariant::Opt01Lbfgs | CudaLocalOptimizerVariant::Opt02CautiousLbfgs,
        ) => ((w.opt_dim as f32 - 14.0).max(0.0) / 14.0).min(1.0),
        (ExecutionMapping::ThreadPerPose, CudaLocalOptimizerVariant::Opt03Adadelta) => {
            ((w.opt_dim as f32 - 20.0).max(0.0) / 20.0).min(0.6)
        }
        (ExecutionMapping::WarpPerPose, CudaLocalOptimizerVariant::Opt00Bfgs) => {
            ((w.opt_dim as f32 - 20.0).max(0.0) / 14.0).min(0.8)
        }
        _ => 0.0,
    };

    // Excess complexity beyond a small rigid/near-rigid ligand (work_units <= 36, torsions <= 6).
    let work_excess = (work_units as f32 - 36.0).max(0.0) / 96.0;
    let torsion_excess = (w.active_torsion_count as f32 - 6.0).max(0.0) / 12.0;
    let complexity_excess = (work_excess + torsion_excess).clamp(0.0, 2.5);

    let sync_overhead = match mapping {
        ExecutionMapping::ThreadPerPose => 0.0,
        ExecutionMapping::WarpPerPose => 0.16,
        ExecutionMapping::BlockPerPose => 0.34,
    };

    let score = match mapping {
        ExecutionMapping::ThreadPerPose => {
            let small_ligand_bonus = if work_units <= 36 && w.active_torsion_count <= 9 {
                0.24 * sm_saturation
            } else {
                0.0
            };
            1.35 * sm_saturation
                + 0.45 * estimated_occupancy
                + 0.25 * lane_utilization
                + small_ligand_bonus
                - 0.62 * complexity_excess
                - opt_pressure_penalty
        }
        ExecutionMapping::WarpPerPose => {
            let sweet_spot =
                if (36..=240).contains(&work_units) || (8..=18).contains(&w.active_torsion_count) {
                    0.24
                } else if w.pose_batch_size <= d.sm_count {
                    0.22
                } else {
                    0.0
                };
            1.25 * sm_saturation
                + 0.40 * estimated_occupancy
                + 0.42 * lane_utilization
                + 0.42 * complexity_excess.min(1.4)
                + sweet_spot
                - sync_overhead
                - opt_pressure_penalty
        }
        ExecutionMapping::BlockPerPose => {
            let block_work_excess = (work_units as f32 - 160.0).max(0.0) / 128.0;
            let block_tor_excess = (w.active_torsion_count as f32 - 12.0).max(0.0) / 10.0;
            let block_complexity = (block_work_excess + block_tor_excess).clamp(0.0, 2.5);
            let heavy_bonus = if work_units >= 220 || w.active_torsion_count >= 16 {
                0.48
            } else if w.pose_batch_size <= d.sm_count / 2 {
                0.26
            } else {
                0.0
            };
            1.05 * sm_saturation
                + 0.32 * estimated_occupancy
                + 0.48 * lane_utilization
                + 0.60 * block_complexity
                + heavy_bonus
                - sync_overhead
        }
    };

    MappingCandidateMetrics {
        mapping,
        block_dim_x,
        grid_dim_x,
        poses_per_block,
        dynamic_shared_bytes: u32::try_from(shared_bytes).unwrap_or(u32::MAX),
        estimated_regs_per_thread: regs_per_thread,
        estimated_active_warps_per_sm: active_warps_per_sm,
        estimated_occupancy,
        sm_saturation,
        lane_utilization,
        score,
    }
}

fn estimate_registers_per_thread(mapping: ExecutionMapping, w: &CoopWorkloadSpec) -> u32 {
    let base = match w.optimizer_kind {
        CudaLocalOptimizerVariant::Opt00Bfgs => 56,
        CudaLocalOptimizerVariant::Opt01Lbfgs => 48,
        CudaLocalOptimizerVariant::Opt02CautiousLbfgs => 54,
        CudaLocalOptimizerVariant::Opt03Adadelta => 38,
    };
    let dim_extra = match mapping {
        ExecutionMapping::ThreadPerPose => w.opt_dim.saturating_mul(3),
        ExecutionMapping::WarpPerPose => w.opt_dim,
        ExecutionMapping::BlockPerPose => (w.opt_dim / 2).max(4),
    };
    dim_extra.saturating_add(base).min(255)
}

fn classify_reason(
    w: &CoopWorkloadSpec,
    d: &DeviceLaunchProfile,
    selected: ExecutionMapping,
) -> DispatchReason {
    match selected {
        ExecutionMapping::ThreadPerPose => DispatchReason::SmallLigandHighBatchThroughput,
        ExecutionMapping::WarpPerPose => {
            if w.pose_batch_size < d.sm_count.saturating_mul(2) && w.parallel_work_units() < 40 {
                DispatchReason::SmallBatchLatencySaturateSms
            } else if w.optimizer_kind == CudaLocalOptimizerVariant::Opt00Bfgs && w.opt_dim >= 12 {
                DispatchReason::OptimizerStatePressureCoop
            } else {
                DispatchReason::ModerateComplexityWarpCoop
            }
        }
        ExecutionMapping::BlockPerPose => {
            if w.pose_batch_size <= d.sm_count / 2 && w.parallel_work_units() < 128 {
                DispatchReason::SmallBatchLatencySaturateSms
            } else {
                DispatchReason::HighComplexityBlockCoop
            }
        }
    }
}

/// Thread-serial FP32 sum in ascending index order `0..values.len()`.
pub fn reduce_serial_f32(values: &[f32]) -> Result<f32, CudaError> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(CudaError::InvalidInput("reduction input must be finite"));
    }
    let mut acc = 0.0f32;
    for &v in values {
        acc += v;
    }
    Ok(acc)
}

/// Safe Rust reference for a 32-lane warp-shuffle butterfly reduction
/// (`__shfl_xor_sync(0xffffffff, val, offset)` for `offset = 16, 8, 4, 2, 1`).
pub fn reduce_warp_shuffle_f32(values: &[f32]) -> Result<f32, CudaError> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(CudaError::InvalidInput("reduction input must be finite"));
    }
    let mut lanes = [0.0f32; CUDA_WARP_SIZE as usize];
    for (idx, &v) in values.iter().enumerate() {
        lanes[idx & 31] += v;
    }
    for offset in [16usize, 8, 4, 2, 1] {
        let mut next = [0.0f32; CUDA_WARP_SIZE as usize];
        for lane in 0..CUDA_WARP_SIZE as usize {
            next[lane] = lanes[lane] + lanes[lane ^ offset];
        }
        lanes = next;
    }
    Ok(lanes[0])
}

/// Safe Rust reference for a cooperative block tree reduction across `block_dim_x`
/// threads (strided thread accumulation -> warp butterfly -> shared-memory tree).
pub fn reduce_block_tree_f32(values: &[f32], block_dim_x: u32) -> Result<f32, CudaError> {
    if block_dim_x == 0 || !block_dim_x.is_multiple_of(CUDA_WARP_SIZE) || block_dim_x > 1024 {
        return Err(CudaError::InvalidInput(
            "block_dim_x must be a positive multiple of 32 in 32..=1024",
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(CudaError::InvalidInput("reduction input must be finite"));
    }
    let threads = block_dim_x as usize;
    let num_warps = threads / CUDA_WARP_SIZE as usize;
    let mut thread_acc = vec![0.0f32; threads];
    for (idx, &v) in values.iter().enumerate() {
        thread_acc[idx % threads] += v;
    }

    let mut warp_sums = vec![0.0f32; num_warps];
    for (w, out) in warp_sums.iter_mut().enumerate() {
        let base = w * CUDA_WARP_SIZE as usize;
        let mut lanes = [0.0f32; CUDA_WARP_SIZE as usize];
        lanes.copy_from_slice(&thread_acc[base..base + CUDA_WARP_SIZE as usize]);
        for offset in [16usize, 8, 4, 2, 1] {
            let mut next = [0.0f32; CUDA_WARP_SIZE as usize];
            for lane in 0..CUDA_WARP_SIZE as usize {
                next[lane] = lanes[lane] + lanes[lane ^ offset];
            }
            lanes = next;
        }
        *out = lanes[0];
    }

    let mut stride = num_warps.next_power_of_two() / 2;
    while stride > 0 {
        for w in 0..stride {
            if w + stride < num_warps {
                warp_sums[w] += warp_sums[w + stride];
            }
        }
        stride /= 2;
    }
    Ok(warp_sums[0])
}

/// Parity comparison between thread-serial, warp-shuffle, block-tree, and FP64 sums.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReductionVerificationReport {
    pub serial_f32: f32,
    pub warp_shuffle_f32: f32,
    pub block_tree_f32: f32,
    pub reference_f64: f64,
    pub max_abs_diff_vs_serial: f32,
    pub max_rel_diff_vs_serial: f32,
    pub max_abs_diff_vs_fp64: f64,
    pub within_tolerance: bool,
}

/// Verify that warp-shuffle and block-tree FP32 reductions agree with serial FP32
/// accumulation within `abs_tol + rel_tol * |serial|`.
pub fn verify_cooperative_reduction_f32(
    values: &[f32],
    block_dim_x: u32,
    abs_tol: f32,
    rel_tol: f32,
) -> Result<ReductionVerificationReport, CudaError> {
    if !abs_tol.is_finite() || abs_tol < 0.0 || !rel_tol.is_finite() || rel_tol < 0.0 {
        return Err(CudaError::InvalidInput(
            "tolerances must be finite and non-negative",
        ));
    }
    let serial_f32 = reduce_serial_f32(values)?;
    let warp_shuffle_f32 = reduce_warp_shuffle_f32(values)?;
    let block_tree_f32 = reduce_block_tree_f32(values, block_dim_x)?;
    let reference_f64: f64 = values.iter().map(|&v| f64::from(v)).sum();

    let diff_warp = (warp_shuffle_f32 - serial_f32).abs();
    let diff_block = (block_tree_f32 - serial_f32).abs();
    let max_abs_diff_vs_serial = diff_warp.max(diff_block);
    let denom = serial_f32.abs().max(1e-12);
    let max_rel_diff_vs_serial = max_abs_diff_vs_serial / denom;
    let max_abs_diff_vs_fp64 = (f64::from(serial_f32) - reference_f64)
        .abs()
        .max((f64::from(warp_shuffle_f32) - reference_f64).abs())
        .max((f64::from(block_tree_f32) - reference_f64).abs());

    let threshold = abs_tol + rel_tol * serial_f32.abs();
    let within_tolerance = serial_f32.is_finite()
        && warp_shuffle_f32.is_finite()
        && block_tree_f32.is_finite()
        && max_abs_diff_vs_serial <= threshold;

    Ok(ReductionVerificationReport {
        serial_f32,
        warp_shuffle_f32,
        block_tree_f32,
        reference_f64,
        max_abs_diff_vs_serial,
        max_rel_diff_vs_serial,
        max_abs_diff_vs_fp64,
        within_tolerance,
    })
}

/// Verify component-wise 3D gradient reduction across `items` `[dx, dy, dz]`.
pub fn verify_vec3_reduction_f32(
    vectors: &[[f32; 3]],
    block_dim_x: u32,
    abs_tol: f32,
    rel_tol: f32,
) -> Result<[ReductionVerificationReport; 3], CudaError> {
    let xs: Vec<f32> = vectors.iter().map(|v| v[0]).collect();
    let ys: Vec<f32> = vectors.iter().map(|v| v[1]).collect();
    let zs: Vec<f32> = vectors.iter().map(|v| v[2]).collect();
    Ok([
        verify_cooperative_reduction_f32(&xs, block_dim_x, abs_tol, rel_tol)?,
        verify_cooperative_reduction_f32(&ys, block_dim_x, abs_tol, rel_tol)?,
        verify_cooperative_reduction_f32(&zs, block_dim_x, abs_tol, rel_tol)?,
    ])
}
