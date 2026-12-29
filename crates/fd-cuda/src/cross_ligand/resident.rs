//! Shared-grid device-resident MC with one warp per chain and independent
//! descriptors, budgets and RNG streams for different ligands.
use super::*;
use crate::{ChainInitSpec, FdMcChainStateF32, FdMcConfigF32, McChainSnapshot, McChunkOptions};

pub(crate) const ENTRY: &str = "fd_vina_mc_chunk_ragged_f32";

/// One ordered task in a resident mixed-ligand workspace.
pub struct ResidentRequest {
    pub task_id: u64,
    pub profile: CudaScoringProfile,
    pub ligand: LocalOptLigandDesc,
    pub starts: Vec<LocalOptPoseF32>,
    pub chains: Vec<ChainInitSpec>,
    pub options: McChunkOptions,
}

pub(crate) struct ResidentBuffers {
    pub(crate) configs: CudaBuffer<FdMcConfigF32>,
    pub(crate) states: CudaBuffer<FdMcChainStateF32>,
    pub(crate) cur_t: CudaBuffer<FdVec3F32>,
    pub(crate) cur_q: CudaBuffer<FdVec4F32>,
    pub(crate) cur_tor: CudaBuffer<f32>,
    pub(crate) best_t: CudaBuffer<FdVec3F32>,
    pub(crate) best_q: CudaBuffer<FdVec4F32>,
    pub(crate) best_tor: CudaBuffer<f32>,
}

/// Synchronous chunk boundary; snapshots follow the original task/chain order.
pub struct ResidentRound {
    pub tasks: Vec<Vec<McChainSnapshot>>,
    pub htod_ms: f64,
    pub kernel_ms: f64,
    pub dtoh_ms: f64,
}

/// Failure of one chunk. A rejected prelaunch call consumes no new MC work.
/// If the kernel could have run, previous complete snapshots are a lower bound.
#[derive(Debug)]
pub struct ResidentRoundError {
    pub cause: CudaError,
    pub work_unknown: bool,
}

impl std::fmt::Display for ResidentRoundError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.cause.fmt(f)
    }
}

impl std::error::Error for ResidentRoundError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.cause)
    }
}

pub struct RaggedMcWorkspace {
    context: Arc<CudaContext>,
    grid: GpuGridBufferLease,
    stream: CudaStream,
    function: CudaFunction,
    begin: CudaEvent,
    end: CudaEvent,
    base: RaggedDeviceBuffers,
    mc: ResidentBuffers,
    configs: Vec<FdMcConfigF32>,
    poses: Vec<FdRaggedLocalOptPoseU32>,
    torsion_count: usize,
    unusable: bool,
    init_htod_ms: f64,
}

fn resident_bytes(base: u64, n: usize, nt: usize, tasks: usize) -> Option<u64> {
    use std::mem::size_of;
    [
        (
            n,
            size_of::<FdMcChainStateF32>()
                + 2 * size_of::<FdVec3F32>()
                + 2 * size_of::<FdVec4F32>(),
        ),
        (nt.max(1), 2 * size_of::<f32>()),
        (tasks, size_of::<FdMcConfigF32>()),
    ]
    .into_iter()
    .try_fold(base, |sum, (count, width)| {
        sum.checked_add((count as u64).checked_mul(width as u64)?)
    })
}

impl RaggedMcWorkspace {
    pub fn new(
        session: &CudaSession,
        grid: &GpuReceptorGrid,
        requests: Vec<ResidentRequest>,
        spec: &BucketSpec,
    ) -> Result<Self, BatchError> {
        Self::build(session, grid, requests, spec, false)
    }

    /// Use the bundled warp kernel's in-loop ordered pair fold, without
    /// allocating the per-chain pair staging used by homogeneous launches.
    pub fn new_ordered(
        session: &CudaSession,
        grid: &GpuReceptorGrid,
        requests: Vec<ResidentRequest>,
        spec: &BucketSpec,
    ) -> Result<Self, BatchError> {
        Self::build(session, grid, requests, spec, true)
    }

    fn build(
        session: &CudaSession,
        grid: &GpuReceptorGrid,
        requests: Vec<ResidentRequest>,
        spec: &BucketSpec,
        ordered: bool,
    ) -> Result<Self, BatchError> {
        if !Arc::ptr_eq(&session.context, grid.context()) {
            return Err(
                CudaError::InvalidInput("ragged MC grid belongs to a different context").into(),
            );
        }
        let context = grid.context();
        context.ensure_submissions()?;
        let profile = grid.profile();
        let weights = grid
            .build_weights()
            .unwrap_or_else(|| profile.default_weights());
        crate::local_opt::validate_weights(weights)?;
        let mut states = Vec::new();
        let mut configs = Vec::new();
        let mut local = Vec::new();
        for r in requests {
            r.options.validate()?;
            if r.starts.len() != r.chains.len() {
                return Err(BatchError::Invalid {
                    task_id: r.task_id,
                    reason: "one seed/quota is required per resident start".into(),
                });
            }
            let mut config = r.options.device_config(r.ligand.pivot_ref, r.profile);
            if ordered {
                if r.options.optimizer != crate::CudaLocalOptimizerVariant::Opt00Bfgs {
                    return Err(CudaError::InvalidInput(
                        "ordered ragged pair gradients require opt00",
                    )
                    .into());
                }
                config.opt.lbfgs_history |= crate::mc::ORDERED_PAIR_FLAG;
            }
            configs.push(config);
            for chain in r.chains {
                let (rng_state, rng_inc) = crate::derive_chain_rng_seed(
                    chain.seed,
                    chain.ligand_identity_hash,
                    chain.logical_chain_id,
                );
                states.push(FdMcChainStateF32 {
                    rng_state,
                    rng_inc,
                    remaining_evals: chain.eval_budget.unwrap_or(u32::MAX),
                    ..Default::default()
                });
            }
            local.push(LigandRequest {
                task_id: r.task_id,
                profile: r.profile,
                ligand: r.ligand,
                poses: r.starts,
                options: r.options.local_opt,
                params: r.options.local_opt_params,
                variant: r.options.optimizer,
            });
        }
        let input = prepare_ragged_for(&local, spec, profile, true)?;
        let n = states.len();
        let nt = input.torsions.len();
        let bytes = resident_bytes(
            input.packed.ligands.estimated_device_bytes,
            n,
            nt,
            configs.len(),
        )
        .ok_or(CudaError::InvalidInput("ragged MC workspace byte overflow"))?;
        if bytes > spec.max_workspace_bytes {
            return Err(BatchError::WorkspaceOverBudget {
                task_id: local[0].task_id,
                bytes,
                budget: spec.max_workspace_bytes,
            });
        }
        let (base, base_htod) = RaggedDeviceBuffers::upload(context, &input, weights)?;
        macro_rules! alloc {
            ($n:expr) => {
                CudaBuffer::alloc(Arc::clone(context), $n)?
            };
        }
        let mc = ResidentBuffers {
            configs: alloc!(configs.len()),
            states: alloc!(n),
            cur_t: alloc!(n),
            cur_q: alloc!(n),
            cur_tor: alloc!(nt.max(1)),
            best_t: alloc!(n),
            best_q: alloc!(n),
            best_tor: alloc!(nt.max(1)),
        };
        let start = Instant::now();
        mc.states.copy_from_slice(&states)?;
        for b in [&mc.cur_t, &mc.best_t] {
            b.copy_from_slice(&input.translations)?;
        }
        for b in [&mc.cur_q, &mc.best_q] {
            b.copy_from_slice(&input.orientations)?;
        }
        if nt > 0 {
            for b in [&mc.cur_tor, &mc.best_tor] {
                b.copy_from_slice(&input.torsions)?;
            }
        }
        let init_htod_ms = base_htod + start.elapsed().as_secs_f64() * 1000.;
        Ok(Self {
            context: Arc::clone(context),
            grid: grid.buffer_lease(),
            stream: CudaStream::create(Arc::clone(context))?,
            function: context.function(ENTRY)?,
            begin: CudaEvent::create(Arc::clone(context))?,
            end: CudaEvent::create(Arc::clone(context))?,
            base,
            mc,
            configs,
            poses: input.packed.poses,
            torsion_count: nt,
            unusable: false,
            init_htod_ms,
        })
    }

    /// Execute exactly the requested proposal count for each active ligand.
    /// None leaves every chain of that task unchanged, including its RNG state.
    pub fn run_round(
        &mut self,
        steps: &[Option<u32>],
    ) -> Result<ResidentRound, ResidentRoundError> {
        let mut work_unknown = false;
        self.execute_round(steps, &mut work_unknown)
            .map_err(|cause| ResidentRoundError {
                cause,
                work_unknown,
            })
    }

    fn execute_round(
        &mut self,
        steps: &[Option<u32>],
        work_unknown: &mut bool,
    ) -> Result<ResidentRound, CudaError> {
        if self.unusable || steps.len() != self.configs.len() {
            return Err(CudaError::InvalidInput(
                "invalid ragged MC workspace or step vector",
            ));
        }
        self.context.ensure_submissions()?;
        let configs: Vec<_> = self
            .configs
            .iter()
            .zip(steps)
            .map(|(&original, steps)| {
                let mut cfg = original;
                if let Some(count) = steps {
                    cfg.chunk_steps = *count;
                } else {
                    cfg.max_init_attempts = 0;
                }
                cfg
            })
            .collect();
        let start = Instant::now();
        // A failed transfer can leave an incomplete configuration. The caller
        // must discard this workspace even if no kernel was subsequently launched.
        self.unusable = true;
        self.mc.configs.copy_from_slice(&configs)?;
        let htod_ms =
            std::mem::take(&mut self.init_htod_ms) + start.elapsed().as_secs_f64() * 1000.;
        let submitted = self
            .begin
            .record(&self.stream)
            .and_then(|()| {
                let launch =
                    self.function
                        .launch_ragged_mc(&self.stream, &self.grid, &self.base, &self.mc);
                *work_unknown = launch.is_ok()
                    || matches!(
                        launch,
                        Err(CudaError::DriverCallFailed {
                            fn_name: "cuLaunchKernel",
                            ..
                        })
                    );
                launch
            })
            .and_then(|()| self.end.record(&self.stream));
        if let Err(e) = self.stream.synchronize() {
            self.context.stop_submissions();
            return Err(e);
        }
        submitted?;
        let kernel_ms = f64::from(self.begin.elapsed_ms(&self.end)?);
        let mut dtoh_ms = 0.0;
        let mut read_poses = |ts: &CudaBuffer<FdVec3F32>,
                              qs: &CudaBuffer<FdVec4F32>,
                              tors: &CudaBuffer<f32>|
         -> Result<Vec<LocalOptPoseF32>, CudaError> {
            let mut trans = host_buffer(self.poses.len(), FdVec3F32::default())?;
            let mut quat = host_buffer(self.poses.len(), FdVec4F32::default())?;
            let mut angles = host_buffer(self.torsion_count, 0.0)?;
            let transfer = Instant::now();
            ts.copy_to_slice(&mut trans)?;
            qs.copy_to_slice(&mut quat)?;
            if !angles.is_empty() {
                tors.copy_to_slice(&mut angles)?;
            }
            dtoh_ms += transfer.elapsed().as_secs_f64() * 1000.;
            Ok(self
                .poses
                .iter()
                .zip(trans)
                .zip(quat)
                .map(|((desc, t), q)| {
                    let offset = desc.torsion_offset as usize;
                    LocalOptPoseF32 {
                        translation: [t.x, t.y, t.z],
                        orientation: [q.w, q.x, q.y, q.z],
                        torsions: angles[offset..offset + desc.num_torsions as usize].to_vec(),
                    }
                })
                .collect())
        };
        let cur = read_poses(&self.mc.cur_t, &self.mc.cur_q, &self.mc.cur_tor)?;
        let best = read_poses(&self.mc.best_t, &self.mc.best_q, &self.mc.best_tor)?;
        let mut states = host_buffer(self.poses.len(), FdMcChainStateF32::default())?;
        let transfer = Instant::now();
        self.mc.states.copy_to_slice(&mut states)?;
        dtoh_ms += transfer.elapsed().as_secs_f64() * 1000.;
        let mut tasks = vec![Vec::new(); self.configs.len()];
        for (((desc, state), cur_pose), best_pose) in
            self.poses.iter().zip(states).zip(cur).zip(best)
        {
            tasks[desc.config_index as usize].push(McChainSnapshot {
                state,
                cur_pose,
                best_pose,
            });
        }
        self.unusable = false;
        Ok(ResidentRound {
            tasks,
            htod_ms,
            kernel_ms,
            dtoh_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ragged_resident_lbfgs_reserves_disjoint_history_for_small_ligands() {
        let mut req = super::super::tests::req(5, 3, &[0.0, 1.0]);
        req.variant = CudaLocalOptimizerVariant::Opt01Lbfgs;
        let input = prepare_ragged_for(
            &[req],
            &super::super::tests::SPEC,
            CudaScoringProfile::Vina,
            true,
        )
        .unwrap();
        assert_eq!(input.packed.poses[0].aux_offset, 0);
        let stride = crate::local_opt::local_opt_aux_stride(6).unwrap();
        assert_eq!(input.packed.poses[1].aux_offset as usize, stride);
        assert_eq!(input.packed.scratch.aux, stride * 2);
    }

    #[test]
    fn ragged_resident_workspace_accounts_for_current_best_and_state() {
        let required = resident_bytes(91, 3, 5, 2).unwrap();
        assert_eq!(
            required,
            91 + (3 * (std::mem::size_of::<FdMcChainStateF32>() + 64)
                + 5 * 8
                + 2 * std::mem::size_of::<FdMcConfigF32>()) as u64
        );
        assert!(resident_bytes(u64::MAX, 1, 0, 1).is_none());
    }
}
