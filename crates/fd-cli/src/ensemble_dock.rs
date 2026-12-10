//! Bounded external double-ensemble planning and receptor-group execution.

use std::mem::size_of;
use std::path::Path;
use std::sync::Mutex;

use fd_cuda::multi_gpu::{DeviceExecutor, MultiGpuConfig, MultiGpuPool, TaskError};

use fd_chem::ensemble::{
    load_ligand_ensemble, load_receptor_ensemble, EnsembleError, EnsembleMember, LigandEnsemble,
    LogicalStartId, PairId, ReceptorEnsemble, MAX_ENSEMBLE_PAIRS,
};
use fd_chem::{sha256_hex, PrepareError};
use fd_core::{EvalError, Pose, Vec3};
use fd_cuda::CudaSession;
use fd_optim::mc_search::{derive_stream_rng, OptimizerVariant, RngPhase, SearchConfig};
use fd_scoring::{default_cpu_thread_budget, CpuThreadBudget, CpuThreadSource, SearchBox};

use crate::dock::{
    exec_err, grid_node_counts, parse_bounded_threads, parse_pos_usize, usage_err, BackendKind,
    BoxSpec, BudgetValue, DockArgs, DockGrid, PreparedDock, RmsdMetricKind, ScoringKind,
    SearchStrategyKind, DEFAULT_NUM_MODES, DEFAULT_SEED, DEFAULT_SPACING, ENSEMBLE_CUDA_BYTES,
    REMOVED_DOCK_OPTIONS,
};
use crate::ensemble_output::{
    self, PairCandidate, RunProvenance, SearchEvaluations, StartRecord, WorkLedger,
};
use crate::ensemble_policy::{self, AdaptiveQuotas, Stage};
use crate::Options;

type CliResult<T> = Result<T, (u8, String)>;

const ENSEMBLE_OPTIONS: [&str; 7] = [
    "--receptor-ensemble",
    "--ligand-ensemble",
    "--ensemble-max-proposals",
    "--ensemble-max-evaluations",
    "--ensemble-starts",
    "--ensemble-policy",
    "--ensemble-workers",
];
const JOINT_REFINE_FLAG: &str = "--ensemble-joint-refine";
const STAGE_OPTIONS: [&str; 4] = [
    "--ensemble-stage1-starts",
    "--ensemble-stage2-starts",
    "--ensemble-stage2-pairs",
    "--ensemble-exploratory-pairs",
];
const INIT_RETRIES: usize = 0;
const MAX_STARTS: usize = 4096;
const MAX_CANDIDATE_COORD_BYTES: usize = 128 * 1024 * 1024;
const MAX_OUTPUT_BYTES: usize = 256 * 1024 * 1024;

pub(crate) fn requested(args: &[String]) -> bool {
    args.iter().any(|arg| {
        ENSEMBLE_OPTIONS.contains(&arg.as_str())
            || STAGE_OPTIONS.contains(&arg.as_str())
            || arg == JOINT_REFINE_FLAG
    })
}

struct EnsembleArgs {
    receptor_path: String,
    ligand_path: String,
    out_dir: String,
    backend: BackendKind,
    resident_mc: bool,
    joint_refine: bool,
    device_ordinal: i32,
    cpu_budget: CpuThreadBudget,
    search_workers: usize,
    devices: Vec<i32>,
    spacing: f64,
    seed: u64,
    num_modes: usize,
    mc_steps: usize,
    local_evals: usize,
    starts_per_pair: usize,
    adaptive: Option<AdaptiveQuotas>,
    max_proposals: u64,
    max_evaluations: u64,
}

impl EnsembleArgs {
    fn parse(args: &[String]) -> CliResult<Self> {
        let mut valued = ENSEMBLE_OPTIONS.to_vec();
        valued.extend(STAGE_OPTIONS);
        valued.extend([
            "--out-dir",
            "--backend",
            "--device-ordinal",
            "--devices",
            "--cpu-threads",
            "--spacing",
            "--seed",
            "--num-modes",
            "--mc-steps",
            "--local-evals",
        ]);
        let options = Options::parse_with_removed(
            args,
            &valued,
            &["--resident-mc", JOINT_REFINE_FLAG],
            REMOVED_DOCK_OPTIONS,
        )
        .map_err(|e| usage_err(format!("ensemble dock: {}", e.message)))?;
        let resident_mc = options.switches.contains("--resident-mc");
        let joint_refine = options.switches.contains(JOINT_REFINE_FLAG);
        let required = |flag| {
            options
                .values
                .get(flag)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| usage_err(format!("ensemble dock requires {flag}")))
        };
        let required_positive = |flag| parse_pos_usize(Some(required(flag)?), flag, 1);
        let cap = |flag| {
            required(flag)?
                .parse::<u64>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| usage_err(format!("{flag} requires a positive integer")))
        };
        let backend = match options.value("--backend", "cpu") {
            "cpu" => BackendKind::Cpu,
            "cuda" => BackendKind::Cuda,
            other => {
                return Err(usage_err(format!(
                    "unsupported --backend '{other}'; choose cpu, cuda"
                )))
            }
        };
        crate::dock::resolve_search_capability(
            fd_cli::capability::Operation::Ensemble,
            backend,
            fd_cli::capability::Profile::Vina,
            crate::dock::RefineDirectMode::None,
        )?;
        if joint_refine && backend != BackendKind::Cpu {
            return Err(usage_err(format!(
                "{JOINT_REFINE_FLAG} is a CPU FP64 stage and requires --backend cpu"
            )));
        }
        if resident_mc && backend != BackendKind::Cuda {
            return Err(usage_err("--resident-mc requires --backend cuda"));
        }
        let device_ordinal = match options.values.get("--device-ordinal") {
            None => 0,
            Some(raw) if backend == BackendKind::Cuda => raw
                .parse::<i32>()
                .ok()
                .filter(|&n| n >= 0)
                .ok_or_else(|| usage_err("--device-ordinal requires a non-negative integer"))?,
            Some(_) => return Err(usage_err("--device-ordinal applies only to --backend cuda")),
        };
        let cpu_budget = match options.values.get("--cpu-threads") {
            Some(raw) => {
                let threads = parse_bounded_threads(raw, "--cpu-threads")?;
                if backend == BackendKind::Cuda {
                    return Err(usage_err("--cpu-threads applies to ensemble CPU docking"));
                }
                CpuThreadBudget {
                    threads,
                    source: CpuThreadSource::Explicit,
                }
            }
            None => default_cpu_thread_budget(),
        };
        let devices = match options.values.get("--devices") {
            None => vec![device_ordinal],
            Some(_) if options.values.contains_key("--device-ordinal") => {
                return Err(usage_err(
                    "--device-ordinal and --devices are mutually exclusive",
                ))
            }
            Some(raw) => crate::screen::parse_device_ordinals(raw, backend == BackendKind::Cuda)?,
        };
        let search_workers = match options.values.get("--ensemble-workers") {
            None if backend == BackendKind::Cpu => cpu_budget.threads,
            None => 1,
            Some(_) if backend != BackendKind::Cpu => {
                return Err(usage_err(
                    "--ensemble-workers applies only to --backend cpu",
                ))
            }
            Some(raw) => parse_bounded_threads(raw, "--ensemble-workers")?,
        };
        if search_workers > cpu_budget.threads {
            return Err(usage_err(
                "--ensemble-workers exceeds the CPU thread budget; increase --cpu-threads",
            ));
        }
        let spacing = match options.values.get("--spacing") {
            Some(raw) => raw
                .parse::<f64>()
                .ok()
                .filter(|s| s.is_finite() && *s > 0.0)
                .ok_or_else(|| usage_err("--spacing must be finite and positive"))?,
            None => DEFAULT_SPACING,
        };
        let seed = match options.values.get("--seed") {
            Some(raw) => raw
                .parse::<u64>()
                .map_err(|_| usage_err("--seed requires an unsigned integer"))?,
            None => DEFAULT_SEED,
        };
        let (starts_per_pair, adaptive) = match options.value("--ensemble-policy", "equal") {
            "equal" => {
                if STAGE_OPTIONS
                    .iter()
                    .any(|flag| options.values.contains_key(*flag))
                {
                    return Err(usage_err("stage quotas require --ensemble-policy adaptive"));
                }
                (
                    parse_pos_usize(
                        options.values.get("--ensemble-starts"),
                        "--ensemble-starts",
                        1,
                    )?,
                    None,
                )
            }
            "adaptive" => {
                if options.values.contains_key("--ensemble-starts") {
                    return Err(usage_err(
                        "--ensemble-starts conflicts with --ensemble-policy adaptive",
                    ));
                }
                (
                    required_positive("--ensemble-stage1-starts")?,
                    Some(AdaptiveQuotas {
                        starts: required_positive("--ensemble-stage2-starts")?,
                        pairs: required_positive("--ensemble-stage2-pairs")?,
                        exploratory: required_positive("--ensemble-exploratory-pairs")?,
                    }),
                )
            }
            _ => return Err(usage_err("--ensemble-policy requires equal or adaptive")),
        };
        if starts_per_pair > MAX_STARTS {
            return Err(usage_err(format!(
                "ensemble starts per pair exceeds the {MAX_STARTS} logical start limit"
            )));
        }
        let local_evals = required_positive("--local-evals")?;
        if backend == BackendKind::Cuda && u32::try_from(local_evals).is_err() {
            return Err(usage_err(format!(
                "--local-evals exceeds the CUDA backend limit of {}",
                u32::MAX
            )));
        }
        let mc_steps = required_positive("--mc-steps")?;
        if resident_mc
            && search_evaluation_cap(mc_steps, local_evals)
                .is_none_or(|cap| u32::try_from(cap).is_err())
        {
            return Err(usage_err(
                "--resident-mc per-start evaluation cap exceeds the u32 device limit",
            ));
        }
        Ok(Self {
            receptor_path: required("--receptor-ensemble")?.clone(),
            ligand_path: required("--ligand-ensemble")?.clone(),
            out_dir: required("--out-dir")?.clone(),
            backend,
            resident_mc,
            joint_refine,
            device_ordinal,
            cpu_budget,
            search_workers,
            devices,
            spacing,
            seed,
            num_modes: parse_pos_usize(
                options.values.get("--num-modes"),
                "--num-modes",
                DEFAULT_NUM_MODES,
            )?,
            mc_steps,
            local_evals,
            starts_per_pair,
            adaptive,
            max_proposals: cap("--ensemble-max-proposals")?,
            max_evaluations: cap("--ensemble-max-evaluations")?,
        })
    }

    fn assigned_device(&self, receptor_index: usize) -> Option<i32> {
        (self.backend == BackendKind::Cuda)
            .then(|| self.devices[receptor_index % self.devices.len()])
    }

    fn pair_config(&self, search_box: SearchBox) -> DockArgs {
        DockArgs {
            receptor_path: self.receptor_path.clone(),
            ligand_path: self.ligand_path.clone(),
            out_dir: self.out_dir.clone(),
            box_spec: BoxSpec::Explicit {
                center: search_box.center,
                size: search_box.size,
            },
            backend: self.backend,
            cuda_mapping: Default::default(),
            resident_mc: self.resident_mc,
            search_strategy: SearchStrategyKind::Mc,
            // Only the best feasible grid candidate leaves a start. Pooling
            // uses exact symmetry in reference ligand order after remapping.
            rmsd_metric: RmsdMetricKind::Direct,
            device_ordinal: self.device_ordinal,
            seed: self.seed,
            exhaustiveness: 1,
            num_modes: 1,
            mc_steps: BudgetValue::Explicit(self.mc_steps),
            local_evals: BudgetValue::Explicit(self.local_evals),
            cpu_budget: self.cpu_budget,
            optimizer: OptimizerVariant::Opt00Bfgs,
            auto_optimizer: false,
            scoring: ScoringKind::Vina,
            spacing: self.spacing,
            overwrite: false,
            opt_ins: Default::default(),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Plan {
    starts: usize,
    reserved_proposals: u64,
    reserved_evaluations: u64,
}

impl Plan {
    fn new(receptor_count: usize, ligand_count: usize, args: &EnsembleArgs) -> CliResult<Self> {
        let pair_count = receptor_count
            .checked_mul(ligand_count)
            .filter(|n| (1..=MAX_ENSEMBLE_PAIRS).contains(n))
            .ok_or_else(|| {
                usage_err(format!(
                    "ensemble requires 1..={MAX_ENSEMBLE_PAIRS} member pairs"
                ))
            })?;
        let stage2_starts = match args.adaptive {
            Some(q) => {
                if q.pairs > pair_count
                    || q.exploratory >= q.pairs
                    || q.exploratory >= receptor_count
                {
                    return Err(usage_err("adaptive pair quotas require room for the reference pair and a distinct non-reference receptor per exploratory pair"));
                }
                q.starts
                    .checked_mul(q.pairs)
                    .ok_or_else(|| usage_err("stage 2 start reservation overflows"))?
            }
            None => 0,
        };
        let starts = pair_count
            .checked_mul(args.starts_per_pair)
            .and_then(|broad| broad.checked_add(stage2_starts))
            .filter(|n| (1..=MAX_STARTS).contains(n))
            .ok_or_else(|| {
                usage_err(format!(
                    "ensemble exceeds the {MAX_STARTS} logical start limit"
                ))
            })?;
        let reserved_proposals = (starts as u64)
            .checked_mul(args.mc_steps as u64)
            .ok_or_else(|| usage_err("ensemble proposal reservation overflows"))?;
        // Host MC reuses each local solve's energy for acceptance. There are
        // no acceptance-only evaluations. Explicit starts have no retries.
        // Reserve one additional direct evaluation of the best feasible pose.
        let reserved_evaluations = search_evaluation_cap(args.mc_steps, args.local_evals)
            .and_then(|search| (search as u64).checked_add(1))
            .and_then(|per_start| per_start.checked_mul(starts as u64))
            .ok_or_else(|| usage_err("ensemble evaluation reservation overflows"))?;
        if reserved_proposals > args.max_proposals || reserved_evaluations > args.max_evaluations {
            return Err(usage_err(format!(
                "ensemble requires {reserved_proposals} proposals and {reserved_evaluations} evaluations, caps are {} and {}",
                args.max_proposals, args.max_evaluations
            )));
        }
        Ok(Self {
            starts,
            reserved_proposals,
            reserved_evaluations,
        })
    }
}

fn search_evaluation_cap(mc_steps: usize, local_evals: usize) -> Option<usize> {
    mc_steps
        .checked_add(1 + INIT_RETRIES)?
        .checked_mul(local_evals)
}

fn start_id(
    receptor: &str,
    ligand: &str,
    master_seed: u64,
    start_index: usize,
    stage: Stage,
) -> LogicalStartId {
    let mut key = b"fdensemble-host-mc-seed-v1\0".to_vec();
    if stage != Stage::Equal {
        key.extend_from_slice(stage.name().as_bytes());
        key.push(0);
    }
    key.extend_from_slice(&master_seed.to_be_bytes());
    for member in [receptor, ligand] {
        key.extend_from_slice(&(member.len() as u64).to_be_bytes());
        key.extend_from_slice(member.as_bytes());
    }
    key.extend_from_slice(&(start_index as u64).to_be_bytes());
    let hash = sha256_hex(&key);
    let seed = u64::from_str_radix(&hash[..16], 16).expect("SHA-256 is hexadecimal");
    LogicalStartId {
        pair_id: PairId {
            receptor_member_id: receptor.to_owned(),
            ligand_member_id: ligand.to_owned(),
        },
        seed,
        start_index,
    }
}

pub(crate) fn configure_start(
    id: &LogicalStartId,
    config: &mut SearchConfig,
    torsion_count: usize,
) -> Result<(), EvalError> {
    config.seed = id.seed;
    config.max_init_retries_per_chain = INIT_RETRIES;
    config.max_total_evaluations = Some(
        search_evaluation_cap(config.proposals_per_chain, config.local_opt.max_evaluations).ok_or(
            EvalError::InvalidInput("ensemble search evaluation budget overflows"),
        )?,
    );
    let mut rng = derive_stream_rng(
        config.seed,
        config.ligand_identity_hash,
        0,
        RngPhase::Initialization,
        0,
        0,
    );
    let min = config.search_box.min_corner();
    let max = config.search_box.max_corner();
    let translation = Vec3::new(
        rng.uniform_range(min.x, max.x),
        rng.uniform_range(min.y, max.y),
        rng.uniform_range(min.z, max.z),
    );
    let pose = Pose {
        translation,
        orientation: rng.uniform_rotation()?,
        torsions: vec![0.0; torsion_count],
    };
    pose.validate()?;
    config.initial_poses = Some(vec![pose]);
    Ok(())
}

fn snapshot_error(error: EnsembleError) -> (u8, String) {
    match &error {
        EnsembleError::Snapshot {
            source: PrepareError::Io { error: io, .. },
            ..
        } if !matches!(
            io.kind(),
            std::io::ErrorKind::InvalidInput | std::io::ErrorKind::InvalidData
        ) =>
        {
            exec_err(error)
        }
        _ => usage_err(error.to_string()),
    }
}

fn check_output_bounds(
    receptors: &ReceptorEnsemble,
    ligands: &LigandEnsemble,
    plan: &Plan,
    num_modes: usize,
) -> CliResult<()> {
    let members = || receptors.members.iter().chain(&ligands.members);
    let max_atoms = ligands
        .members
        .iter()
        .map(|m| m.molecule.atoms.len())
        .max()
        .unwrap_or(0);
    // Candidate coordinates plus the heavy-atom centers retained by clustering.
    if plan
        .starts
        .checked_mul(max_atoms)
        .and_then(|n| n.checked_mul(2 * size_of::<Vec3>()))
        .is_none_or(|n| n > MAX_CANDIDATE_COORD_BYTES)
    {
        return Err(usage_err(format!(
            "ensemble candidate coordinates exceed the {MAX_CANDIDATE_COORD_BYTES}-byte limit"
        )));
    }
    let output_bytes = || -> Option<usize> {
        let manifests = receptors
            .manifest_bytes
            .len()
            .checked_add(ligands.manifest_bytes.len())?;
        // Original snapshots and their map rows appear once. Pose output can
        // repeat a ligand snapshot's annotations and atom records.
        let inputs = members().try_fold(manifests, |sum, m| {
            sum.checked_add(m.manifest_bytes.len())?
                .checked_add(m.pdbqt_bytes.len())?
                .checked_add(m.canonical_to_index.len().checked_mul(128)?)?
                .checked_add(1024)
        })?;
        let mut max_pose_bytes = 0;
        for member in &ligands.members {
            let molecule = &member.molecule;
            let bytes = member
                .pdbqt_bytes
                .len()
                .checked_add(molecule.atoms.len().checked_mul(96)?)?
                .checked_add(molecule.branches.len().checked_mul(48)?)?
                .checked_add(molecule.provenance.molecule_id.len())?
                .checked_add(molecule.provenance.typing_policy.len())?
                .checked_add(4096)?;
            max_pose_bytes = max_pose_bytes.max(bytes);
        }
        inputs
            .checked_add(plan.starts.checked_mul(12 * 1024)?)?
            .checked_add(num_modes.min(plan.starts).checked_mul(max_pose_bytes)?)
    };
    if output_bytes().is_none_or(|n| n > MAX_OUTPUT_BYTES) {
        return Err(usage_err(format!(
            "ensemble artifacts exceed the {MAX_OUTPUT_BYTES}-byte output estimate limit"
        )));
    }
    Ok(())
}

fn start_records(
    receptor_ids: impl IntoIterator<Item = impl AsRef<str>>,
    ligand_ids: &[impl AsRef<str>],
    args: &EnsembleArgs,
    plan: &Plan,
) -> Vec<StartRecord> {
    let mut records = Vec::with_capacity(plan.starts);
    for (receptor_index, receptor) in receptor_ids.into_iter().enumerate() {
        for (ligand_index, ligand) in ligand_ids.iter().enumerate() {
            let stage = if args.adaptive.is_some() {
                Stage::Broad
            } else {
                Stage::Equal
            };
            records.extend(pair_records(
                (receptor.as_ref(), ligand.as_ref()),
                (receptor_index, ligand_index),
                args.seed,
                stage,
                args.starts_per_pair,
                args.assigned_device(receptor_index),
            ));
        }
    }
    records
}

fn pair_records<'a>(
    ids: (&'a str, &'a str),
    indices: (usize, usize),
    seed: u64,
    stage: Stage,
    starts: usize,
    cuda_device_ordinal: Option<i32>,
) -> impl Iterator<Item = StartRecord> + 'a {
    (0..starts).map(move |index| StartRecord {
        id: start_id(ids.0, ids.1, seed, index, stage),
        receptor_index: indices.0,
        ligand_index: indices.1,
        stage,
        unsupported: false,
        grid_identity: None,
        cuda_device_ordinal,
        search_evaluations: SearchEvaluations::Known(0),
        proposals: Some(0),
        direct_evaluations: 0,
        error: None,
    })
}

fn grid_identity(
    prepared: &PreparedDock,
    receptors: &ReceptorEnsemble,
    member: &EnsembleMember,
) -> CliResult<String> {
    Ok(format!(
        "{}|ensemble_manifest_sha256={}|member_id={}|member_manifest_sha256={}|member_pdbqt_sha256={}",
        prepared.grid_identity()?, receptors.manifest_sha256, member.member_id,
        member.manifest_sha256, member.pdbqt_sha256
    ))
}

pub(crate) struct PairAttempts<'a> {
    pub(crate) ledger: &'a WorkLedger,
    pub(crate) first_ordinal: usize,
    pub(crate) records: &'a mut [StartRecord],
    pub(crate) candidates: &'a mut Vec<PairCandidate>,
}

impl PairAttempts<'_> {
    pub(crate) fn fail_before_search(&mut self, code: u8, message: &str) -> CliResult<()> {
        for (offset, record) in self.records.iter_mut().enumerate() {
            record.unsupported = code == 2;
            record.error = Some(message.to_owned());
            self.ledger
                .terminal(self.first_ordinal + offset, record, 0)?;
        }
        Ok(())
    }
}

/// One receptor grid per group. The CPU workers borrow its immutable host
/// data, while CUDA grid and workspace handles stay on their owning thread.
struct EnsembleSearch<'a> {
    args: &'a EnsembleArgs,
    receptors: &'a ReceptorEnsemble,
    ligands: &'a LigandEnsemble,
    ledger: &'a WorkLedger,
}

impl EnsembleSearch<'_> {
    fn search_partition(
        &self,
        mut ordinal: usize,
        records: &mut [StartRecord],
        lead: (usize, &PreparedDock),
        prepare: impl Fn(usize) -> CliResult<PreparedDock>,
        search: impl Fn(&PreparedDock, &mut PairAttempts<'_>) -> CliResult<()>,
    ) -> CliResult<Vec<PairCandidate>> {
        let mut output = Vec::new();
        for pair in records.chunk_by_mut(|a, b| a.ligand_index == b.ligand_index) {
            let ligand = pair[0].ligand_index;
            let mut attempts = PairAttempts {
                ledger: self.ledger,
                first_ordinal: ordinal,
                records: pair,
                candidates: &mut output,
            };
            ordinal += attempts.records.len();
            if ligand == lead.0 {
                search(lead.1, &mut attempts)?;
            } else {
                match prepare(ligand) {
                    Ok(prepared) => search(&prepared, &mut attempts)?,
                    Err((code, message)) => {
                        for record in attempts.records.iter_mut() {
                            record.grid_identity = None;
                        }
                        attempts.fail_before_search(code, &message)?;
                    }
                }
            }
        }
        Ok(output)
    }

    fn receptor_group(
        &self,
        first_ordinal: usize,
        records: &mut [StartRecord],
        session: Option<&CudaSession>,
    ) -> CliResult<Vec<PairCandidate>> {
        let receptor = &self.receptors.members[records[0].receptor_index];
        let search_box = self.receptors.search_box;
        let mut cfg = self.args.pair_config(search_box);
        if let Some(session) = session {
            cfg.device_ordinal = session.device_info().ordinal;
        }
        let prepare = |i: usize| {
            PreparedDock::prepare_ensemble_pair(
                &cfg,
                receptor,
                &self.ligands.members[i],
                search_box,
            )
        };
        let mut candidates = Vec::new();
        let mut offset = 0;
        // Pick the first preparable ligand in this stage to build the shared grid.
        while offset < records.len() {
            let tail = &mut records[offset..];
            let ligand_index = tail[0].ligand_index;
            let lead = match prepare(ligand_index) {
                Ok(prepared) => prepared,
                Err((code, message)) => {
                    let len = tail
                        .iter()
                        .take_while(|r| r.ligand_index == ligand_index)
                        .count();
                    PairAttempts {
                        ledger: self.ledger,
                        first_ordinal: first_ordinal + offset,
                        records: &mut tail[..len],
                        candidates: &mut candidates,
                    }
                    .fail_before_search(code, &message)?;
                    offset += len;
                    continue;
                }
            };
            let group_ordinal = first_ordinal + offset;
            let identity = grid_identity(&lead, self.receptors, receptor);
            let grid = match &identity {
                Ok(key) => {
                    for record in &mut *tail {
                        record.grid_identity = Some(key.clone());
                    }
                    DockGrid::build(&lead, session)
                }
                Err(error) => Err(error.clone()),
            };
            let grid = match grid {
                Ok(grid) => grid,
                Err((code, message)) => {
                    PairAttempts {
                        ledger: self.ledger,
                        first_ordinal: group_ordinal,
                        records: tail,
                        candidates: &mut candidates,
                    }
                    .fail_before_search(code, &message)?;
                    break;
                }
            };
            let lead = (ligand_index, &lead);
            // Grid construction has finished. Each independent CPU start has
            // one MC chain, so local optimization runs on its partition's thread.
            let workers = self.args.search_workers.min(tail.len());
            if workers > 1 {
                let cpu = grid
                    .cpu_grid()
                    .expect("CPU ensemble workers require a host grid");
                let len = tail.len().div_ceil(workers);
                std::thread::scope(|scope| -> CliResult<()> {
                    let prepare = &prepare;
                    let mut handles = Vec::new();
                    for (index, chunk) in tail.chunks_mut(len).enumerate() {
                        handles.push(
                            std::thread::Builder::new()
                                .spawn_scoped(scope, move || {
                                    self.search_partition(
                                        group_ordinal + index * len,
                                        chunk,
                                        lead,
                                        prepare,
                                        |prepared, attempts| {
                                            prepared.search_ensemble_cpu(cpu, attempts)
                                        },
                                    )
                                })
                                .map_err(exec_err)?,
                        );
                    }
                    for handle in handles {
                        candidates.extend(
                            handle
                                .join()
                                .map_err(|_| exec_err("ensemble CPU worker panicked"))??,
                        );
                    }
                    Ok(())
                })?;
            } else {
                candidates.extend(self.search_partition(
                    group_ordinal,
                    tail,
                    lead,
                    prepare,
                    |prepared, attempts| prepared.search_ensemble_pair(&grid, session, attempts),
                )?);
            }
            break;
        }
        Ok(candidates)
    }
    fn execute_stage(
        &self,
        mut ordinal: usize,
        records: &mut [StartRecord],
        session: Option<&CudaSession>,
        pool: Option<&MultiGpuPool>,
        candidates: &mut Vec<PairCandidate>,
    ) -> CliResult<()> {
        let groups = records
            .chunk_by_mut(|a, b| a.receptor_index == b.receptor_index)
            .map(|records| {
                let first = ordinal;
                ordinal += records.len();
                (first, records)
            });
        if let Some(pool) = pool {
            // Static pool slots are assigned by task index. Leave gaps for
            // pruned receptors so a receptor stays on its planned device.
            let mut tasks: Vec<_> = (0..self.receptors.members.len()).map(|_| None).collect();
            for (first, records) in groups {
                let receptor = records[0].receptor_index;
                tasks[receptor] = Some((first, Mutex::new(records)));
            }
            let report = pool.run(&tasks, |slot| {
                let session = CudaSession::new(slot.ordinal).map_err(|e| e.to_string())?;
                Ok(GpuReceptorWorker {
                    session,
                    search: self,
                })
            });
            for task in report.records {
                let Some((first, records)) = &tasks[task.task_index] else {
                    continue;
                };
                match task.result {
                    Ok(output) => candidates.extend(output),
                    Err(failure)
                        if failure.kind == fd_cuda::multi_gpu::FailureKind::DeviceInitFailed =>
                    {
                        let mut records = records
                            .lock()
                            .map_err(|_| exec_err("ensemble group lock poisoned"))?;
                        PairAttempts {
                            ledger: self.ledger,
                            first_ordinal: *first,
                            records: &mut records,
                            candidates,
                        }
                        .fail_before_search(1, &failure.message)?;
                    }
                    // Retain the journal if a worker failed partway through.
                    Err(failure) => return Err(exec_err(failure.message)),
                }
            }
        } else {
            for (first, records) in groups {
                candidates.extend(self.receptor_group(first, records, session)?);
            }
        }
        Ok(())
    }
}

type GpuReceptorTask<'a> = Option<(usize, Mutex<&'a mut [StartRecord]>)>;

struct GpuReceptorWorker<'a, 'b> {
    session: CudaSession,
    search: &'a EnsembleSearch<'b>,
}

impl DeviceExecutor<GpuReceptorTask<'_>, Vec<PairCandidate>> for GpuReceptorWorker<'_, '_> {
    fn execute(
        &mut self,
        _index: usize,
        task: &GpuReceptorTask<'_>,
    ) -> Result<Vec<PairCandidate>, TaskError> {
        let Some((first, records)) = task else {
            return Ok(Vec::new());
        };
        let mut records = records
            .lock()
            .map_err(|_| TaskError::fatal("ensemble group lock poisoned"))?;
        self.search
            .receptor_group(*first, &mut records, Some(&self.session))
            .map_err(|(_, error)| TaskError::fatal(error))
    }
}

pub(crate) fn run(args: &[String]) -> CliResult<()> {
    run_with_reservation(args, WorkLedger::reserve)
}

pub(super) fn run_with_reservation(
    args: &[String],
    reserve: impl FnOnce(&Path) -> CliResult<WorkLedger>,
) -> CliResult<()> {
    let args = EnsembleArgs::parse(args)?;
    let out_dir = Path::new(&args.out_dir);
    ensemble_output::check_destination(out_dir).map_err(|(code, mut message)| {
        if code == 2 && args.adaptive.is_some() {
            message.push_str("; see work-ledger.jsonl for recorded work if present");
        }
        (code, message)
    })?;
    let receptors =
        load_receptor_ensemble(Path::new(&args.receptor_path)).map_err(snapshot_error)?;
    let ligands = load_ligand_ensemble(Path::new(&args.ligand_path)).map_err(snapshot_error)?;
    if receptors.frame != ligands.frame || receptors.search_box != ligands.search_box {
        return Err(usage_err(
            "receptor and ligand ensembles require the same frame and search box",
        ));
    }
    let plan = Plan::new(receptors.members.len(), ligands.members.len(), &args)?;
    check_output_bounds(&receptors, &ligands, &plan, args.num_modes)?;
    grid_node_counts(&receptors.search_box, args.spacing)
        .map_err(|(_, message)| usage_err(message))?;
    let reference = ligands
        .members
        .iter()
        .find(|m| m.member_id == ligands.reference_member_id)
        .ok_or_else(|| usage_err("ensemble reference ligand was not found"))?;
    let symmetry = PreparedDock::ensemble_rmsd_metric(&reference.molecule)?;
    if args.joint_refine {
        crate::ensemble_joint::validate(&receptors, &ligands)?;
    }
    // Keep validation before output reservation, including ordinal availability.
    let pool = if args.devices.len() > 1 {
        let config = MultiGpuConfig::new(args.devices.clone(), ENSEMBLE_CUDA_BYTES);
        Some(MultiGpuPool::new(config).map_err(exec_err)?)
    } else {
        None
    };
    let session = if args.backend == BackendKind::Cuda && pool.is_none() {
        Some(CudaSession::new(args.devices[0]).map_err(|e| {
            exec_err(format!(
                "CUDA backend initialization failed on device {}: {e}",
                args.devices[0]
            ))
        })?)
    } else {
        None
    };

    let ligand_ids: Vec<_> = ligands
        .members
        .iter()
        .map(|m| m.member_id.as_str())
        .collect();
    let mut records = start_records(
        receptors.members.iter().map(|m| m.member_id.as_str()),
        &ligand_ids,
        &args,
        &plan,
    );
    let mut provenance = RunProvenance {
        backend: args.backend.as_str().to_owned(),
        cpu_budget: (args.backend == BackendKind::Cpu).then_some(args.cpu_budget),
        resident_mc: args.resident_mc,
        seed: args.seed,
        spacing: args.spacing,
        mc_steps: args.mc_steps,
        local_evals: args.local_evals,
        starts_per_pair: args.starts_per_pair,
        adaptive: args.adaptive,
        pairs: Vec::new(),
        max_proposals: args.max_proposals,
        max_evaluations: args.max_evaluations,
        reserved_proposals: plan.reserved_proposals,
        reserved_evaluations: plan.reserved_evaluations,
        num_modes: args.num_modes,
    };
    let ledger = reserve(out_dir)?;
    ledger.plan(&receptors, &ligands, &provenance, &records, &symmetry)?;
    let mut candidates = Vec::with_capacity(plan.starts);
    let executor = EnsembleSearch {
        args: &args,
        receptors: &receptors,
        ligands: &ligands,
        ledger: &ledger,
    };
    executor.execute_stage(
        0,
        &mut records,
        session.as_ref(),
        pool.as_ref(),
        &mut candidates,
    )?;
    if let Some(quota) = args.adaptive {
        let broad_count = records.len();
        let ranks = ensemble_output::broad_ranks(&candidates, &records, &ligands, &symmetry)?;
        let pairs = ensemble_policy::select_pairs(
            &records,
            args.starts_per_pair,
            &receptors,
            &ligands,
            &ranks,
            quota,
        );
        for pair in pairs.iter().filter(|pair| pair.kept()) {
            records.extend(pair_records(
                (&pair.id.receptor_member_id, &pair.id.ligand_member_id),
                (pair.receptor, pair.ligand),
                args.seed,
                Stage::Focused,
                quota.starts,
                args.assigned_device(pair.receptor),
            ));
        }
        ledger.barrier(&pairs, broad_count, &records[broad_count..])?;
        executor.execute_stage(
            broad_count,
            &mut records[broad_count..],
            session.as_ref(),
            pool.as_ref(),
            &mut candidates,
        )?;
        provenance.pairs = pairs;
        for pair in &mut provenance.pairs {
            pair.finish(&records);
            ledger.pair_terminal(pair)?;
        }
    }
    let joint_report = args
        .joint_refine
        .then(|| crate::ensemble_joint::run(&receptors, &ligands, &candidates, args.num_modes))
        .transpose()?;
    let written = ensemble_output::publish(
        &ledger,
        &receptors,
        &ligands,
        &provenance,
        &records,
        candidates,
        &symmetry,
    )?;
    if let Some(report) = joint_report {
        ensemble_output::write_artifact(
            out_dir,
            crate::ensemble_joint::ARTIFACT,
            report.as_bytes(),
            None,
        )?;
        println!("joint_refinement = {}", crate::ensemble_joint::ARTIFACT);
    }
    let failed = records
        .iter()
        .filter(|record| record.error.is_some())
        .count();
    if failed != 0 || written == 0 {
        return Err(exec_err(format!(
            "ensemble docking wrote {written} poses with {failed}/{} failed starts; see {}",
            records.len(),
            out_dir.join("manifest.json").display()
        )));
    }
    println!(
        "FerrumDock {} double-ensemble docking completed",
        args.backend.as_str().to_uppercase()
    );
    println!("out_dir = {}", args.out_dir);
    println!("logical_starts = {}", records.len());
    println!("modes_written = {written}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use fd_chem::{build_molecular_system, load_prepared_molecule};
    use fd_cli::cpu_runtime::{
        base_search_config, configure_local_opt, heavy_atom_indices, shift_pose_to_kinematics,
        CpuGridEvaluator,
    };
    use fd_optim::mc_search::{run_mc_search, SearchBoxBounds};
    use fd_scoring::{ReceptorGrid, ScoringProfileId, VinaPairScorer};

    fn cli() -> Vec<String> {
        [
            "--receptor-ensemble",
            "receptors.fdensemble",
            "--ligand-ensemble",
            "ligands.fdensemble",
            "--out-dir",
            "output",
            "--mc-steps",
            "3",
            "--local-evals",
            "5",
            "--ensemble-max-proposals",
            "24",
            "--ensemble-max-evaluations",
            "168",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect()
    }

    #[test]
    fn ensemble_flags_are_opt_in_and_preflight_rejects_incompatible_combinations() {
        assert!(!requested(&["--receptor".into(), "receptor.fdmol".into()]));
        assert!(requested(&["--ensemble-starts".into(), "2".into()]));
        assert_eq!(EnsembleArgs::parse(&cli()).unwrap().starts_per_pair, 1);
        let mut auto = cli();
        auto[7] = "auto".into();
        assert!(matches!(EnsembleArgs::parse(&auto), Err((2, _))));
        for extra in [
            vec!["--resident-mc"],
            vec!["--receptor", "receptor.fdmol"],
            vec!["--scoring", "vinardo"],
            vec!["--optimizer", "opt01"],
            vec!["--center", "0,0,0"],
            vec!["--backend", "cuda", "--cpu-threads", "1"],
            vec!["--cpu-threads", "1", "--cpu-threads", "1"],
        ] {
            let mut args = cli();
            args.extend(extra.into_iter().map(str::to_owned));
            assert!(matches!(EnsembleArgs::parse(&args), Err((2, _))));
        }
    }

    #[test]
    fn cpu_search_uses_the_thread_budget_by_default() {
        let mut flags = cli();
        flags.extend(["--cpu-threads", "4"].map(str::to_owned));
        assert_eq!(EnsembleArgs::parse(&flags).unwrap().search_workers, 4);
        flags.extend(["--ensemble-workers", "2"].map(str::to_owned));
        assert_eq!(EnsembleArgs::parse(&flags).unwrap().search_workers, 2);
        *flags.last_mut().unwrap() = "5".into();
        assert!(matches!(EnsembleArgs::parse(&flags), Err((2, _))));

        let mut cuda = cli();
        cuda.extend(["--backend", "cuda"].map(str::to_owned));
        let args = EnsembleArgs::parse(&cuda).unwrap();
        assert_eq!(args.search_workers, 1);
        assert!(!args.resident_mc);
    }

    #[test]
    fn resident_ensemble_requires_cuda_and_reserves_one_initial_solve() {
        let mut flags = cli();
        flags.extend(["--backend", "cuda", "--resident-mc", "--devices", "3,1"].map(str::to_owned));
        let args = EnsembleArgs::parse(&flags).unwrap();
        let search_box = SearchBox::new(Vec3::ZERO, Vec3::new(10.0, 10.0, 10.0)).unwrap();
        assert!(args.pair_config(search_box).resident_mc);
        let plan = Plan::new(2, 1, &args).unwrap();
        assert_eq!(plan.reserved_evaluations, 2 * ((3 + 1) * 5 + 1));
        let starts = start_records(["r1", "r2"], &["l1"], &args, &plan);
        assert_eq!(starts[0].cuda_device_ordinal, Some(3));
        assert_eq!(starts[1].cuda_device_ordinal, Some(1));
        flags[7] = u32::MAX.to_string();
        assert!(matches!(EnsembleArgs::parse(&flags), Err((2, error)) if error.contains("u32")));
    }

    #[test]
    fn cap_reserves_initialization_mc_and_one_direct_evaluation_per_start() {
        let mut args = EnsembleArgs::parse(&cli()).unwrap();
        args.starts_per_pair = 2;
        assert_eq!(
            Plan::new(2, 2, &args).unwrap(),
            Plan {
                starts: 8,
                reserved_proposals: 24,
                reserved_evaluations: 168
            },
        );
        args.max_evaluations -= 1;
        assert_eq!(Plan::new(2, 2, &args).unwrap_err().0, 2);
        args.max_evaluations += 1;
        args.max_proposals -= 1;
        assert_eq!(Plan::new(2, 2, &args).unwrap_err().0, 2);
        assert!(Plan::new(usize::MAX, 2, &args).is_err());
        args.starts_per_pair = MAX_STARTS;
        assert!(Plan::new(2, 1, &args).is_err());
        args.starts_per_pair = 1;
        args.mc_steps = usize::MAX;
        args.max_proposals = u64::MAX;
        args.max_evaluations = u64::MAX;
        assert!(Plan::new(1, 1, &args)
            .unwrap_err()
            .1
            .contains("evaluation reservation overflows"));
    }

    #[test]
    fn adaptive_caps_cover_both_stages_once_and_require_viable_exploration() {
        let mut flags = cli();
        flags.extend(
            [
                "--ensemble-policy",
                "adaptive",
                "--ensemble-stage1-starts",
                "1",
                "--ensemble-stage2-starts",
                "2",
                "--ensemble-stage2-pairs",
                "2",
                "--ensemble-exploratory-pairs",
                "1",
            ]
            .map(str::to_owned),
        );
        let mut args = EnsembleArgs::parse(&flags).unwrap();
        let plan = Plan::new(2, 2, &args).unwrap();
        assert_eq!(plan.starts, 4 + 2 * 2);
        assert_eq!(
            (plan.reserved_proposals, plan.reserved_evaluations),
            (24, 168)
        );
        args.max_proposals -= 1;
        assert!(Plan::new(2, 2, &args)
            .unwrap_err()
            .1
            .contains("requires 24 proposals"));
        args.max_proposals += 1;
        args.max_evaluations -= 1;
        assert!(Plan::new(2, 2, &args)
            .unwrap_err()
            .1
            .contains("168 evaluations"));
        assert!(Plan::new(1, 4, &args)
            .unwrap_err()
            .1
            .contains("distinct non-reference receptor"));
        args.adaptive.as_mut().unwrap().starts = usize::MAX;
        assert!(Plan::new(2, 2, &args).unwrap_err().1.contains("overflows"));

        let stages = [Stage::Equal, Stage::Broad, Stage::Focused];
        let seeds = stages.map(|stage| start_id("r", "l", 42, 0, stage).seed);
        assert_eq!(
            seeds
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            3
        );
    }

    #[test]
    fn lexicographic_pair_and_start_ordinals_do_not_drive_rng() {
        let mut args = EnsembleArgs::parse(&cli()).unwrap();
        args.starts_per_pair = 2;
        args.seed = 42;
        let plan = Plan::new(2, 2, &args).unwrap();
        let starts = start_records(["rA", "rB"], &["lA", "lB"], &args, &plan);
        for (ordinal, start) in starts.iter().enumerate() {
            assert_eq!(start.receptor_index, ordinal / 4);
            assert_eq!(start.ligand_index, ordinal / 2 % 2);
            assert_eq!(start.id.start_index, ordinal % 2);
        }
        assert_eq!(starts[0].id.seed, 6_624_162_866_846_514_316);
        let reduced = Plan::new(1, 1, &args).unwrap();
        let independent = start_records(["rB"], &["lB"], &args, &reduced);
        assert_eq!(independent[1].id, starts[7].id);
        assert_ne!(starts[7].id.seed, starts[6].id.seed);
        assert_ne!(starts[7].id.seed, starts[5].id.seed);
        assert_ne!(starts[7].id.seed, starts[3].id.seed);
        assert_ne!(
            start_id("ab", "c", 42, 0, Stage::Equal).seed,
            start_id("a", "bc", 42, 0, Stage::Equal).seed
        );

        let make_config = || {
            SearchConfig::new(SearchBoxBounds::new(Vec3::ZERO, Vec3::new(4.0, 5.0, 6.0)).unwrap())
        };
        let mut first = make_config();
        let mut second = make_config();
        configure_start(&starts[7].id, &mut first, 2).unwrap();
        configure_start(&independent[1].id, &mut second, 2).unwrap();
        assert_eq!(first, second);
        let pose = &first.initial_poses.as_ref().unwrap()[0];
        assert_eq!(pose.torsions, vec![0.0; 2]);
        assert_eq!(first.search_box.max_violation(&[pose.translation]), 0.0);
        assert_eq!(first.max_init_retries_per_chain, 0);
    }

    fn fixture_member(name: &str) -> EnsembleMember {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let manifest = root.join(format!("{name}.fdmol"));
        let molecule = load_prepared_molecule(&manifest).unwrap();
        let manifest_bytes = std::fs::read(manifest).unwrap();
        EnsembleMember {
            member_id: name.to_owned(),
            pdbqt_sha256: molecule.provenance.input_sha256.clone(),
            molecule,
            canonical_to_index: Default::default(),
            manifest_sha256: sha256_hex(&manifest_bytes),
            manifest_bytes,
            pdbqt_bytes: std::fs::read(root.join(format!("{name}.pdbqt"))).unwrap(),
            generator: "fixture".to_owned(),
        }
    }

    fn with_test_attempts(
        name: &str,
        records: &mut [StartRecord],
        candidates: &mut Vec<PairCandidate>,
        search: impl FnOnce(&mut PairAttempts<'_>),
    ) {
        let path = std::env::temp_dir().join(format!("fd-ensemble-{name}-{}", std::process::id()));
        let ledger = WorkLedger::reserve(&path).unwrap();
        search(&mut PairAttempts {
            ledger: &ledger,
            first_ordinal: 0,
            records,
            candidates,
        });
        drop(ledger);
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn rigid_pair_matches_independent_singleton_search_and_matched_direct_score() {
        let receptor = fixture_member("mini_receptor");
        let ligand = fixture_member("rigid_ligand");
        let search_box =
            SearchBox::new(Vec3::new(4.0, 0.0, 0.0), Vec3::new(24.0, 24.0, 24.0)).unwrap();
        let mut args = EnsembleArgs::parse(&cli()).unwrap();
        args.cpu_budget.threads = 1;
        args.spacing = 2.0;
        args.seed = 42;
        let plan = Plan::new(1, 1, &args).unwrap();
        let mut starts = start_records([&receptor.member_id], &[&ligand.member_id], &args, &plan);
        let cfg = args.pair_config(search_box);
        let prepared =
            PreparedDock::prepare_ensemble_pair(&cfg, &receptor, &ligand, search_box).unwrap();
        let grid = DockGrid::build(&prepared, None).unwrap();
        let mut candidates = Vec::new();
        with_test_attempts("rigid", &mut starts, &mut candidates, |attempts| {
            prepared
                .search_ensemble_pair(&grid, None, attempts)
                .unwrap();
        });
        assert_eq!(starts[0].error, None);
        assert_eq!(starts[0].direct_evaluations, 1);

        // The rigid fixture has no torsion random draws, so the unmodified
        // singleton initialization is an independent explicit-start oracle.
        let system = build_molecular_system(
            &receptor.molecule,
            &ligand.molecule,
            search_box,
            VinaPairScorer::default(),
        )
        .unwrap();
        let singleton_grid = ReceptorGrid::build_for_ligand_types(
            &system,
            &receptor.pdbqt_sha256,
            &receptor.molecule.provenance.typing_policy,
            args.spacing,
            ScoringProfileId::Vina,
            1,
        )
        .unwrap();
        let heavy = heavy_atom_indices(&ligand.molecule);
        let evaluator = CpuGridEvaluator::new(&system, &singleton_grid, &heavy, 1);
        let bounds = SearchBoxBounds::new(search_box.center, search_box.size).unwrap();
        let ligand_hash = u64::from_str_radix(&ligand.pdbqt_sha256[..16], 16).unwrap();
        let mut singleton_cfg =
            base_search_config(bounds, starts[0].id.seed, ligand_hash, 1, args.mc_steps, 1);
        configure_local_opt(
            &mut singleton_cfg,
            OptimizerVariant::Opt00Bfgs,
            args.local_evals,
        );
        let singleton = run_mc_search(&evaluator, &singleton_cfg).unwrap();
        assert_eq!(singleton.accounting.init_attempts, 1);
        let expected = &singleton.candidates[0];
        assert_eq!(
            starts[0].search_evaluations,
            SearchEvaluations::Known(evaluator.evaluations())
        );
        assert_eq!(
            starts[0].proposals,
            Some(singleton.accounting.proposals_attempted)
        );
        assert_eq!(candidates[0].original.coords, expected.atom_coords);
        assert_eq!(
            candidates[0].original.score.search_objective,
            expected.energy.search_objective
        );
        let direct = system
            .evaluate_direct(&shift_pose_to_kinematics(&system, &expected.pose))
            .unwrap();
        assert_eq!(candidates[0].direct, direct.breakdown);
    }

    #[test]
    fn device_failure_retains_observed_work_and_skips_remaining_pair_starts() {
        let receptor = fixture_member("mini_receptor");
        let ligand = fixture_member("rigid_ligand");
        let search_box = SearchBox::new(Vec3::ZERO, Vec3::new(24.0, 24.0, 24.0)).unwrap();
        let mut args = EnsembleArgs::parse(&cli()).unwrap();
        args.starts_per_pair = 2;
        let plan = Plan::new(1, 1, &args).unwrap();
        let mut starts = start_records([&receptor.member_id], &[&ligand.member_id], &args, &plan);
        let prepared = PreparedDock::prepare_ensemble_pair(
            &args.pair_config(search_box),
            &receptor,
            &ligand,
            search_box,
        )
        .unwrap();
        let system = build_molecular_system(
            &receptor.molecule,
            &ligand.molecule,
            search_box,
            VinaPairScorer::default(),
        )
        .unwrap();
        let heavy = heavy_atom_indices(&ligand.molecule);
        let evaluator = fd_cli::cpu_runtime::CpuDirectEvaluator::new(&system, &heavy);
        let mut candidates = Vec::new();
        with_test_attempts("device-failure", &mut starts, &mut candidates, |attempts| {
            prepared
                .run_ensemble_starts(
                    &evaluator,
                    || {
                        (
                            evaluator.observed_evaluations.get(),
                            Some("injected device failure".into()),
                        )
                    },
                    attempts,
                )
                .unwrap();
        });
        let observed = evaluator.observed_evaluations.get();
        assert!(observed > 0);
        assert_eq!(
            starts[0].search_evaluations,
            SearchEvaluations::AtLeast(observed)
        );
        assert_eq!(starts[1].search_evaluations, SearchEvaluations::Known(0));
        assert!(starts[1]
            .error
            .as_ref()
            .unwrap()
            .contains("previously failed"));
        assert!(candidates.is_empty());
    }

    #[test]
    fn no_feasible_pose_still_records_actual_search_work() {
        let receptor = fixture_member("mini_receptor");
        let ligand = fixture_member("rigid_ligand");
        let search_box = SearchBox::new(Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)).unwrap();
        let mut args = EnsembleArgs::parse(&cli()).unwrap();
        args.local_evals = 1;
        args.cpu_budget.threads = 1;
        let plan = Plan::new(1, 1, &args).unwrap();
        let mut starts = start_records([&receptor.member_id], &[&ligand.member_id], &args, &plan);
        let prepared = PreparedDock::prepare_ensemble_pair(
            &args.pair_config(search_box),
            &receptor,
            &ligand,
            search_box,
        )
        .unwrap();
        let grid = DockGrid::build(&prepared, None).unwrap();
        let mut candidates = Vec::new();
        with_test_attempts("infeasible", &mut starts, &mut candidates, |attempts| {
            prepared
                .search_ensemble_pair(&grid, None, attempts)
                .unwrap();
        });
        assert!(candidates.is_empty());
        assert!(starts[0]
            .error
            .as_deref()
            .unwrap()
            .contains("NoFeasiblePoses"));
        assert_eq!(starts[0].proposals, Some(3));
        assert_eq!(starts[0].search_evaluations, SearchEvaluations::Known(4));
        assert_eq!(starts[0].direct_evaluations, 0);
    }
}
