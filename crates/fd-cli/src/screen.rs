//! `ferrumdock screen`: prepared-input batch docking with device-local workers.
//!
//! A [`StreamingPipeline`] owns admission credits, microbatching, the
//! immutable receptor-grid cache lifecycle and exact terminal accounting; this
//! module is its worker. Each CUDA device has an independent owner thread and
//! scheduler shard. Compatible tasks share bounded CUDA launches. Mixed host-MC
//! batches use ragged BFGS when every task keeps its solo kernel mapping.
//! Resident MC can also run distinct-ligand groups
//! concurrently across multiple CUDA streams. With dynamic device scheduling,
//! idle workers claim the next bounded window and retain their grid caches.
//!
//! Exit behavior: usage and manifest errors exit 2 before any task runs.
//! Otherwise every task runs in isolation and `batch_summary.tsv` and
//! `batch_manifest.json` are written even when tasks fail; the exit code is 0
//! only if every task completed, else 1.

#[path = "journal.rs"]
mod journal;
mod json;
mod result_db;
pub(crate) use result_db::{extract, ExportFilter, Selection};
#[path = "screen_journal.rs"]
mod screen_journal;
#[path = "screen_overlap.rs"]
mod screen_overlap;

use json::{parse_json, stream_tasks, Json};

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;
use std::sync::mpsc::{
    channel, sync_channel, Receiver, SendError, SyncSender, TryRecvError, TrySendError,
};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use fd_cli::cpu_runtime::PoseSelectionOptions;
use fd_core::Vec3;
use fd_cuda::coop_dispatch::DeviceLaunchProfile;
use fd_cuda::multi_gpu::{
    DeviceExecutor, DeviceStatus, FailureKind, MultiGpuConfig, MultiGpuPool, PartitionMode,
    TaskError,
};
use fd_cuda::{probe_cuda_devices, CudaSession};
use fd_optim::mc_search::OptimizerVariant;
use fd_optim::streaming::{
    BatchCompatibilityKey, BatchOutcome, DeviceCapacity, Failure, PipelineConfig, ResourceUsage,
    SchedulerUsage, ScientificBudget, ShapeClass, StreamingPipeline, TaskAttempt, TaskId, TaskSpec,
    TerminalStatus, WorkEstimate,
};

use fd_scoring::CpuThreadBudget;

use crate::dock::{
    checked_effort_for_backend, exec_err, failed_search_total_ms, parse_cpu_thread_budget,
    parse_pos_usize, remove_stale_artifacts, usage_err, validate_cuda_execution_options,
    validate_search_strategy_options, BackendKind, BoxSpec, BudgetValue, CudaMappingKind, DockArgs,
    DockGrid, EnsemblePoses, FinishStageTimings, GridCharge, HomogeneousBatchKey, InitSamplerKind,
    InputPins, PoseRankingMode, PoseStoreMode, PreparationFailure, PreparedDock, RefineDirectMode,
    RefinementSpend, ResidentGroupInput, RmsdMetricKind, ScoringKind, SearchFailure, SearchOptIns,
    SearchRun, SearchStrategyKind, TotalClock, CUDA_KERNELS, CUDA_PTX_SOURCE,
    MAX_DIRECT_REFINE_EVALS_PER_POSE, REFINE_RMSD_CUTOFF_ANGSTROM,
};
use crate::manifest::{
    check_output_dir_writable, json_escape, stream_atomic_artifact, write_cpu_thread_budget,
    JsonFields, ManifestWriteError, RefinementSelection,
};
use crate::result_dataset::{self, screen as parquet};

const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;
const MAX_TASKS: usize = 1_000_000;
const DEFAULT_MAX_INFLIGHT: usize = 4;
const DEFAULT_GRID_CACHE_ENTRIES: usize = 4;
/// Nominal accounting budgets. Host and output bytes are not the binding
/// limits (`--max-inflight` is); the device budget bounds grids plus workspaces.
const HOST_BUDGET_BYTES: u64 = 1 << 36;
const DEVICE_BUDGET_BYTES: u64 = 4 << 30;
const TASK_ARTIFACTS: [&str; 4] = ["manifest.json", "poses.pdbqt", "poses.sdf", "scores.tsv"];
const SCREEN_OUTPUT_FILES: [&str; 5] = [
    TASK_ARTIFACTS[0],
    TASK_ARTIFACTS[1],
    TASK_ARTIFACTS[2],
    TASK_ARTIFACTS[3],
    "empirical_pool.json",
];
const BATCH_SCHEMA: &str = "fd-screen-batch-v1";
const MANIFEST_SCHEMA: &str = "fd-screen-manifest-v1";

// --------------------------------------------------------------- arguments

const LEGACY_PRESET_ID: &str = "legacy@1";
const RESIDENT_WIDE_PRESET_ID: &str = "resident-wide@1";
const RESIDENT_DOF_V2_PRESET_ID: &str = "resident-dof-v2";

struct ScreenScientificDefaults {
    backend: BackendKind,
    optimizer: OptimizerVariant,
    search_strategy: SearchStrategyKind,
    rmsd_metric: RmsdMetricKind,
    scoring: ScoringKind,
    seed: u64,
    exhaustiveness: usize,
    num_modes: usize,
    mc_steps: BudgetValue,
    local_evals: BudgetValue,
    spacing: f64,
    refine_direct: RefineDirectMode,
}

const LEGACY_V1_SCIENCE: ScreenScientificDefaults = ScreenScientificDefaults {
    backend: BackendKind::Cpu,
    optimizer: OptimizerVariant::Opt00Bfgs,
    search_strategy: SearchStrategyKind::Mc,
    rmsd_metric: RmsdMetricKind::Direct,
    scoring: ScoringKind::Vina,
    seed: 0,
    exhaustiveness: 8,
    num_modes: 9,
    mc_steps: BudgetValue::Auto,
    local_evals: BudgetValue::Auto,
    spacing: 0.375,
    refine_direct: RefineDirectMode::None,
};

// Future implicit defaults can evolve independently of the versioned recipe.
const DEFAULT_SCREEN_SCIENCE: &ScreenScientificDefaults = &LEGACY_V1_SCIENCE;

// Shared by device-local workers. Progress is diagnostic only: never fail a
// scientific task on a closed stderr, and reserve 100% for published output.
struct Progress {
    start: Instant,
    last: Instant,
    total: usize,
    reused: usize,
    done: usize,
    completed: usize,
}

impl Progress {
    fn new(total: usize, reused: usize, completed: usize) -> Self {
        let start = Instant::now();
        Self {
            start,
            last: start,
            total,
            reused,
            done: reused,
            completed,
        }
    }
    fn report(&self, finalized: bool) {
        use std::io::Write;
        let fresh = self.done - self.reused;
        let eta = if finalized {
            "0".into()
        } else if fresh == 0 {
            "unknown".into()
        } else {
            format!(
                "{:.0}",
                (self.start.elapsed().as_secs_f64() * (self.total - self.done) as f64
                    / fresh as f64)
                    .ceil()
            )
        };
        let _ = writeln!(
            std::io::stderr().lock(),
            "progress {}/{} completed={} failed={} reused={} eta_s={eta}",
            self.done,
            self.total,
            self.completed,
            self.done - self.completed,
            self.reused
        );
    }
    fn record(&mut self, row: &TaskRecord) {
        self.done += 1;
        self.completed += usize::from(row.status == "completed");
        if self.done < self.total && self.last.elapsed() >= Duration::from_secs(5) {
            self.report(false);
            self.last = Instant::now();
        }
    }
}

// Invocation-local aggregates shared by preparation, owner and writer threads.
// Never hold the metrics lock during I/O or while waiting for another worker.
#[derive(Debug, Default)]
struct HostSample {
    count: u64,
    elapsed: Duration,
}

type HostSamples = BTreeMap<&'static str, HostSample>;

#[derive(Clone, Debug, Default)]
struct RecoveryProfile(Option<Arc<Mutex<HostSamples>>>);

impl RecoveryProfile {
    fn measure<T>(&self, name: &'static str, operation: impl FnOnce() -> T) -> T {
        let Some(samples) = &self.0 else {
            return operation();
        };
        let start = Instant::now();
        let result = operation();
        let elapsed = start.elapsed();
        if let Ok(mut map) = samples.lock() {
            let sample = map.entry(name).or_default();
            sample.count += 1;
            sample.elapsed += elapsed;
        }
        result
    }
}

#[derive(Clone)]
struct ScreenArgs {
    recovery_profile: RecoveryProfile,
    progress: Option<Arc<Mutex<Progress>>>,
    manifest: String,
    library: Option<std::sync::Arc<crate::prepared_library::Library>>,
    out_dir: String,
    parquet_dir: Option<PathBuf>,
    parquet_preview: Option<parquet::Shared>,
    result_db: Option<result_db::Shared>,
    result_db_dof: Option<result_db::DofShared>,
    db_requested: bool,
    pose_store: PoseStoreMode,
    store_energy_window: Option<f64>,
    db_digest: Option<fd_optim::cache::Digest256>,
    dof_digests: Option<result_db::DofDigests>,
    retry_source: Option<PathBuf>,
    retry_head: Option<fd_optim::cache::Digest256>,
    store_modes: Option<usize>,
    /// `--result-schema v1`: canonical `fd-result-v1` instead of the preview.
    canonical_results: bool,
    preset: Option<&'static str>,
    preset_auto_exhaustiveness: bool,
    backend: BackendKind,
    cuda_mapping: CudaMappingKind,
    resident_mc: bool,
    ragged_mc: bool,
    reuse_workspaces: bool,
    refill_before_observe: bool,
    dynamic_slots: bool,
    resident_streams: Option<usize>,
    trial: crate::dock::ResidentTrial,
    auto_ragged: bool,
    auto_optimizer: bool,
    search_strategy: SearchStrategyKind,
    rmsd_metric: RmsdMetricKind,
    device_ordinal: i32,
    devices: Vec<i32>,
    partition: PartitionMode,
    device_diversity: bool,
    pose_selection: PoseSelectionOptions,
    optimizer: OptimizerVariant,
    scoring: ScoringKind,
    seed: u64,
    exhaustiveness: usize,
    num_modes: usize,
    mc_steps: BudgetValue,
    local_evals: BudgetValue,
    cpu_budget: CpuThreadBudget,
    spacing: f64,
    max_inflight: usize,
    grid_cache_entries: usize,
    prep_prefetch: bool,
    /// Tasks journaled and verified off the owner thread ahead of admission.
    /// They come out of `max_inflight`, shrinking the search wave.
    verify_overlap: Option<usize>,
    overlap_receptor_limit: usize,
    output_worker: bool,
    parallel_output: bool,
    profile_stages: bool,
    refine_direct: RefineDirectMode,
    refine_selection: Option<RefinementSelection>,
    init_sampler: InitSamplerKind,
    pose_ranking: PoseRankingMode,
    pose_ranking_pool: Option<usize>,
    pose_ranking_pre_rmsd: Option<f64>,
    pb_clash_polish: bool,
    dump_empirical_pool: bool,
    empirical_refine_top_k: Option<usize>,
    empirical_refine_evals: Option<usize>,
    host_budget_bytes: u64,
    device_budget_bytes: u64,
    overwrite: bool,
    resume: bool,
    shard_index: usize,
    shard_count: usize,
    journal: Option<screen_journal::Shared>,
}

impl ScreenArgs {
    /// Overlapping verification requires bounded, pinned owner reads.
    fn use_pinned_inputs(&self) -> bool {
        self.verify_overlap.is_some()
    }

    fn requested_optimizer(&self) -> &'static str {
        if self.auto_optimizer {
            "auto"
        } else {
            self.optimizer.as_str()
        }
    }

    fn configure_output_worker(&mut self, tasks: usize, cores: usize) {
        // The bounded writer holds existing output credits through acknowledgement.
        // A prefetch producer may hold uncredited preparation memory, so only
        // explicit requests enable it.
        self.output_worker |= self.backend == BackendKind::Cuda
            && self.devices.len() == 1
            && tasks > 1
            && self.max_inflight > 1
            && cores.min(self.cpu_budget.threads)
                > 1 + usize::from(self.prep_prefetch || self.verify_overlap.is_some());
    }

    fn configure_parallel_output(&mut self, tasks: usize, cores: usize) {
        // The root lock excludes other screen runs. Only a newly created task
        // parent and exclusive task mkdirs allow concurrent per-file writes.
        // Budget a host thread for the CUDA owner and one for each writer.
        self.parallel_output = !self.db_requested
            && cfg!(target_os = "linux")
            && self.output_worker
            && self.backend == BackendKind::Cuda
            && self.devices.len() == 1
            && !self.resume
            && !self.overwrite
            && !self.prep_prefetch
            && self.refine_direct == RefineDirectMode::None
            && !self.pose_ranking.is_empirical()
            && tasks > 1
            && self.max_inflight > 1
            && cores.min(self.cpu_budget.threads) >= 3
            && fs::create_dir(Path::new(&self.out_dir).join("tasks")).is_ok();
    }

    fn output_worker_count(&self) -> usize {
        usize::from(self.output_worker) + usize::from(self.parallel_output)
    }
}

/// Parse and structurally validate `--devices` with the multi-GPU
/// pool rules (non-empty, non-negative, unique). The result is a usage error
/// before any file is touched. Visibility is checked after manifest validation.
pub(crate) fn parse_device_ordinals(raw: &str, cuda: bool) -> Result<Vec<i32>, (u8, String)> {
    let mut ordinals = Vec::new();
    for part in raw.split(',') {
        let ordinal = part.trim().parse::<i32>().map_err(|_| {
            usage_err(format!(
                "--devices requires comma-separated integers, got '{part}'"
            ))
        })?;
        ordinals.push(ordinal);
    }
    MultiGpuConfig::new(ordinals.clone(), 1)
        .validate()
        .map_err(|error| usage_err(format!("invalid --devices: {error}")))?;
    if !cuda {
        return Err(usage_err("--devices applies only to --backend cuda"));
    }
    Ok(ordinals)
}

fn parse_args(args: &[String]) -> Result<ScreenArgs, (u8, String)> {
    let valued = [
        "--manifest",
        "--ligand-library",
        "--retry-failed",
        "--shard-index",
        "--shard-count",
        "--out-dir",
        "--parquet-dir",
        "--store-modes",
        "--pose-store",
        "--store-energy-window",
        "--result-schema",
        "--preset",
        "--policy-preset",
        "--search-policy",
        "--backend",
        "--cuda-mapping",
        "--search-strategy",
        "--rmsd-metric",
        "--rmsd-cutoff",
        "--energy-window",
        "--optimizer",
        "--opt01-trial",
        "--scoring",
        "--seed",
        "--exhaustiveness",
        "--num-modes",
        "--mc-steps",
        "--local-evals",
        "--cpu-threads",
        "--spacing",
        "--device-ordinal",
        "--devices",
        "--device-schedule",
        "--resident-streams",
        "--max-inflight",
        "--verify-overlap",
        "--verify-overlap-receptors",
        "--grid-cache-entries",
        "--refine-direct",
        "--refine-top-k",
        "--init-sampler",
        "--pose-ranking",
        "--pose-ranking-pool",
        "--pose-ranking-pre-rmsd",
        "--empirical-refine-top-k",
        "--empirical-refine-evals",
        "--host-budget-mib",
        "--device-budget-mib",
    ];
    let mut values: BTreeMap<String, String> = BTreeMap::new();
    let mut device_diversity = false;
    let mut resident_mc = false;
    let mut explicit_resident_mc = false;
    let mut ragged_mc = false;
    let mut reuse_workspaces = false;
    let mut refill_before_observe = false;
    let mut dynamic_slots = false;
    let mut ordered_pairs = false;
    let mut staged_opt00_workspace = false;
    let mut db_requested = false;
    let mut overwrite = false;
    let mut resume = false;
    let mut prep_prefetch = false;
    let mut output_worker = false;
    let mut progress = None;
    let mut profile_stages = false;
    let mut pb_clash_polish = false;
    let mut dump_empirical_pool = false;
    let mut items = args.iter();
    while let Some(key) = items.next() {
        if (key == "--device-diversity" && device_diversity)
            || (key == "--resident-mc" && resident_mc)
            || (key == "--ragged-mc" && ragged_mc)
            || (key == "--reuse-workspaces" && reuse_workspaces)
            || (key == "--refill-before-observe" && refill_before_observe)
            || (key == "--dynamic-slots" && dynamic_slots)
            || (key == "--ordered-pair-gradients" && ordered_pairs)
            || (key == "--staged-opt00-workspace" && staged_opt00_workspace)
            || (key == "--result-db" && db_requested)
            || values.contains_key(key)
            || (key == "--overwrite" && overwrite)
            || (key == "--resume" && resume)
            || (key == "--prep-prefetch" && prep_prefetch)
            || (key == "--output-worker" && output_worker)
            || (key == "--progress" && progress.is_some())
            || (key == "--profile-stages" && profile_stages)
            || (key == "--pb-clash-polish" && pb_clash_polish)
            || (key == "--dump-empirical-pool" && dump_empirical_pool)
        {
            return Err(usage_err(format!("duplicate option '{key}'")));
        }
        if key == "--device-diversity" {
            device_diversity = true;
        } else if key == "--resident-mc" {
            resident_mc = true;
            explicit_resident_mc = true;
        } else if key == "--result-db" {
            db_requested = true;
        } else if key == "--ordered-pair-gradients" {
            ordered_pairs = true;
        } else if key == "--staged-opt00-workspace" {
            staged_opt00_workspace = true;
        } else if key == "--dynamic-slots" {
            dynamic_slots = true;
        } else if key == "--refill-before-observe" {
            refill_before_observe = true;
        } else if key == "--reuse-workspaces" {
            reuse_workspaces = true;
        } else if key == "--ragged-mc" {
            ragged_mc = true;
        } else if key == "--overwrite" {
            overwrite = true;
        } else if key == "--resume" {
            resume = true;
        } else if key == "--prep-prefetch" {
            prep_prefetch = true;
        } else if key == "--progress" {
            progress = Some(Arc::new(Mutex::new(Progress::new(0, 0, 0))));
        } else if key == "--output-worker" {
            output_worker = true;
        } else if key == "--profile-stages" {
            profile_stages = true;
        } else if key == "--pb-clash-polish" {
            pb_clash_polish = true;
        } else if key == "--dump-empirical-pool" {
            dump_empirical_pool = true;
        } else if valued.contains(&key.as_str()) {
            let value = items
                .next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| usage_err(format!("missing value for '{key}'")))?;
            values.insert(key.clone(), value.clone());
        } else {
            return Err(usage_err(crate::unknown_option(
                key,
                &[
                    ("--cpu", "--cpu-threads"),
                    ("--device-ordinals", "--devices"),
                ],
            )));
        }
    }
    let pose_selection = PoseSelectionOptions::parse(&values).map_err(usage_err)?;
    if !pose_selection.is_default() {
        if resume
            || db_requested
            || [
                "--shard-index",
                "--shard-count",
                "--parquet-dir",
                "--result-schema",
            ]
            .iter()
            .any(|key| values.contains_key(*key))
        {
            return Err(usage_err("screen --rmsd-cutoff and --energy-window require a fresh unsharded run without Parquet output or --result-db"));
        }
        if device_diversity {
            return Err(usage_err(
                "screen --rmsd-cutoff and --energy-window cannot be combined with --device-diversity",
            ));
        }
    }
    // Keep defaults separate from flags so optimizer and CUDA mapping
    // selection can distinguish omitted options from explicit overrides.
    let preset_flag_count = usize::from(values.contains_key("--preset"))
        + usize::from(values.contains_key("--policy-preset"))
        + usize::from(values.contains_key("--search-policy"));
    if preset_flag_count > 1 {
        return Err(usage_err(
            "--preset, --policy-preset and --search-policy are aliases; pass one",
        ));
    }
    let preset_raw = values
        .get("--preset")
        .or(values.get("--policy-preset"))
        .or(values.get("--search-policy"));
    let (preset, defaults) = match preset_raw.map(String::as_str) {
        None => (None, DEFAULT_SCREEN_SCIENCE),
        Some(LEGACY_PRESET_ID) => (Some(LEGACY_PRESET_ID), &LEGACY_V1_SCIENCE),
        Some(RESIDENT_WIDE_PRESET_ID) => (Some(RESIDENT_WIDE_PRESET_ID), &LEGACY_V1_SCIENCE),
        Some(RESIDENT_DOF_V2_PRESET_ID) => (Some(RESIDENT_DOF_V2_PRESET_ID), &LEGACY_V1_SCIENCE),
        Some(other) => {
            let message = format!(
                "unsupported --preset '{other}'; choose legacy@1, resident-wide@1, resident-dof-v2"
            );
            return Err(usage_err(message));
        }
    };
    let backend = match values.get("--backend").map(String::as_str) {
        None => defaults.backend,
        Some("cpu") => BackendKind::Cpu,
        Some("cuda") => BackendKind::Cuda,
        Some(other) => {
            return Err(usage_err(format!(
                "unsupported --backend '{other}'; choose cpu, cuda"
            )))
        }
    };
    let resident_wide = preset == Some(RESIDENT_WIDE_PRESET_ID);
    let resident_dof_v2 = preset == Some(RESIDENT_DOF_V2_PRESET_ID);
    let is_resident_preset = resident_wide || resident_dof_v2;
    if is_resident_preset {
        if backend != BackendKind::Cuda {
            let name = preset.unwrap_or(RESIDENT_WIDE_PRESET_ID);
            return Err(usage_err(format!("{name} requires --backend cuda")));
        }
        resident_mc = true;
    }
    let devices = match values.get("--devices") {
        Some(_) if values.contains_key("--device-ordinal") => {
            return Err(usage_err(
                "--device-ordinal and --devices are mutually exclusive",
            ))
        }
        Some(raw) => parse_device_ordinals(raw, backend == BackendKind::Cuda)?,
        None => match values.get("--device-ordinal") {
            Some(raw) => {
                if backend != BackendKind::Cuda {
                    return Err(usage_err("--device-ordinal applies only to --backend cuda"));
                }
                vec![raw
                    .parse::<i32>()
                    .ok()
                    .filter(|ordinal| *ordinal >= 0)
                    .ok_or_else(|| usage_err("--device-ordinal requires a non-negative integer"))?]
            }
            None => vec![0],
        },
    };
    let partition = match values.get("--device-schedule").map(String::as_str) {
        Some(_) if backend != BackendKind::Cuda => {
            return Err(usage_err(
                "--device-schedule applies only to --backend cuda",
            ));
        }
        None | Some("static") => PartitionMode::Static,
        Some("dynamic") => PartitionMode::WorkQueue,
        Some(_) => return Err(usage_err("--device-schedule requires static or dynamic")),
    };
    let device_ordinal = devices[0];
    let optimizer = match values.get("--optimizer").map(String::as_str) {
        None => defaults.optimizer,
        Some("opt00") => OptimizerVariant::Opt00Bfgs,
        Some("opt01") => OptimizerVariant::Opt01Lbfgs,
        Some("opt02") => OptimizerVariant::Opt02CautiousLbfgs,
        Some("opt03") => OptimizerVariant::Opt03Adadelta,
        Some(other) => {
            return Err(usage_err(format!(
                "unsupported --optimizer '{other}'; choose opt00, opt01, opt02, opt03"
            )))
        }
    };
    let search_strategy = SearchStrategyKind::parse(
        values
            .get("--search-strategy")
            .map(String::as_str)
            .unwrap_or(defaults.search_strategy.as_str()),
    )?;
    let init_sampler = InitSamplerKind::parse(
        values
            .get("--init-sampler")
            .map(String::as_str)
            .unwrap_or("random"),
    )?;
    if init_sampler == InitSamplerKind::TorsionBank && search_strategy != SearchStrategyKind::Mc {
        return Err(usage_err(
            "--init-sampler torsion-bank requires --search-strategy mc",
        ));
    }
    let cuda_halton = backend == BackendKind::Cuda && init_sampler == InitSamplerKind::Halton;
    if cuda_halton {
        if search_strategy != SearchStrategyKind::Mc
            || !matches!(
                optimizer,
                OptimizerVariant::Opt00Bfgs | OptimizerVariant::Opt01Lbfgs
            )
        {
            return Err(usage_err(
                "--init-sampler halton on CUDA requires MC search and optimizer opt00 or opt01",
            ));
        }
        if preset == Some(LEGACY_PRESET_ID) {
            return Err(usage_err(
                "legacy@1 conflicts with resident MC (CUDA halton starts)",
            ));
        }
        resident_mc = true;
    }
    let cuda_mapping = validate_cuda_execution_options(
        backend,
        resident_mc,
        values.get("--cuda-mapping").map(String::as_str),
        optimizer,
    )?;
    validate_search_strategy_options(search_strategy, resident_mc)?;
    if ordered_pairs
        && (backend != BackendKind::Cuda
            || !resident_mc
            || search_strategy != SearchStrategyKind::Mc
            || optimizer != OptimizerVariant::Opt00Bfgs
            || !values.contains_key("--optimizer")
            || std::env::var_os("FD_CUDA_MC_WARPS_PER_BLOCK").is_some_and(|v| v != "4"))
    {
        return Err(usage_err("--ordered-pair-gradients requires CUDA --resident-mc --optimizer opt00, with auto or four warps"));
    }
    use crate::dock::ResidentTrial;
    let mut trial = if let Some(value) = values.get("--opt01-trial") {
        if backend != BackendKind::Cuda
            || !resident_mc
            || ragged_mc
            || ordered_pairs
            || search_strategy != SearchStrategyKind::Mc
            || optimizer != OptimizerVariant::Opt01Lbfgs
            || std::env::var_os("FD_CUDA_MC_WARPS_PER_BLOCK").is_some_and(|v| v != "4")
        {
            return Err(usage_err("--opt01-trial requires ordinary CUDA --resident-mc --optimizer opt01 with auto or four warps"));
        }
        let (rechart, value) = value
            .strip_prefix("rechart-")
            .map_or((false, value.as_str()), |m| (true, m));
        let (normalize_first, m) = value
            .strip_prefix("normalized-")
            .map_or((false, value), |m| (true, m));
        let history = match m {
            "1" => 1,
            "3" => 3,
            "5" => 5,
            "7" => 7,
            _ => {
                return Err(usage_err(
                    "--opt01-trial requires [rechart-][normalized-]M with M=1,3,5,7",
                ))
            }
        };
        ResidentTrial::Opt01 {
            history,
            policy: fd_cuda::Opt01Trial {
                normalize_first,
                rechart,
            },
        }
    } else if ordered_pairs {
        ResidentTrial::Ordered
    } else {
        ResidentTrial::Standard
    };
    let max_inflight = parse_pos_usize(
        values.get("--max-inflight"),
        "--max-inflight",
        DEFAULT_MAX_INFLIGHT,
    )?;
    let resident_streams = values.get("--resident-streams").map(|raw| {
        let n = parse_pos_usize(Some(raw), "--resident-streams", crate::dock::DEFAULT_RESIDENT_STREAMS)?;
        if !matches!(n, 16 | 32 | 64 | 128) || n > max_inflight || backend != BackendKind::Cuda || !resident_mc || ragged_mc || search_strategy != SearchStrategyKind::Mc {
            return Err(usage_err("--resident-streams requires 16, 32, 64 or 128, no larger than --max-inflight, and non-ragged CUDA --resident-mc"));
        }
        Ok(n)
    }).transpose()?;
    if (reuse_workspaces || dynamic_slots)
        && (backend != BackendKind::Cuda
            || !resident_mc
            || ragged_mc
            || search_strategy != SearchStrategyKind::Mc)
    {
        return Err(usage_err(
            "--reuse-workspaces and --dynamic-slots require CUDA --resident-mc without --ragged-mc",
        ));
    }
    if ragged_mc
        && (backend != BackendKind::Cuda
            || search_strategy != SearchStrategyKind::Mc
            || (!resident_mc && optimizer != OptimizerVariant::Opt00Bfgs)
            || cuda_mapping == CudaMappingKind::Block
            || (!resident_mc && cuda_mapping == CudaMappingKind::Warp))
    {
        return Err(usage_err("--ragged-mc requires CUDA MC (host: opt00 auto/thread, --resident-mc: opt00/opt01 auto/warp)"));
    }
    let rmsd_metric = RmsdMetricKind::parse(
        values
            .get("--rmsd-metric")
            .map(String::as_str)
            .unwrap_or(defaults.rmsd_metric.as_str()),
    )?;
    crate::dock::validate_device_diversity(
        device_diversity,
        backend,
        search_strategy,
        rmsd_metric,
    )?;
    let mc_steps =
        BudgetValue::parse_cli(values.get("--mc-steps"), "--mc-steps", defaults.mc_steps)?;
    let local_evals = BudgetValue::parse_cli(
        values.get("--local-evals"),
        "--local-evals",
        defaults.local_evals,
    )?;
    let cpu_budget = parse_cpu_thread_budget(values.get("--cpu-threads"))?;
    let explicit_starts = init_sampler == InitSamplerKind::Halton;
    validate_resident_budget_value(
        resident_mc,
        if resident_wide && mc_steps == BudgetValue::Auto {
            BudgetValue::Explicit(crate::dock::resolve_resident_mc_auto_steps(13))
        } else if resident_dof_v2 && mc_steps == BudgetValue::Auto {
            BudgetValue::Explicit(crate::dock::resolve_resident_dof_v2_auto_steps(40))
        } else {
            mc_steps
        },
        if resident_dof_v2 && local_evals == BudgetValue::Auto {
            BudgetValue::Explicit(crate::dock::resolve_resident_dof_v2_auto_local_evals(40))
        } else {
            local_evals
        },
        explicit_starts,
    )?;
    let scoring = ScoringKind::parse(
        values
            .get("--scoring")
            .map(String::as_str)
            .unwrap_or(defaults.scoring.as_str()),
        fd_cli::capability::Operation::Screen,
        backend,
    )?;
    if staged_opt00_workspace {
        if backend != BackendKind::Cuda
            || !explicit_resident_mc
            || ragged_mc
            || !ordered_pairs
            || search_strategy != SearchStrategyKind::Mc
            || optimizer != OptimizerVariant::Opt00Bfgs
            || !values.contains_key("--optimizer")
            || scoring != ScoringKind::Vina
            || values.contains_key("--opt01-trial")
            || std::env::var_os("FD_CUDA_MC_WARPS_PER_BLOCK").is_some_and(|v| v != "4")
        {
            return Err(usage_err(
                "--staged-opt00-workspace requires continuous Vina CUDA --resident-mc --optimizer opt00 --ordered-pair-gradients without --ragged-mc, with auto or four warps",
            ));
        }
        trial = ResidentTrial::StagedOpt00;
    }
    if resident_wide {
        fd_cli::scientific_policy::PolicyPreset::ResidentWideV1
            .check_compatible(
                fd_cli::capability::Backend::Cuda,
                search_strategy.as_str(),
                scoring.profile(),
            )
            .map_err(usage_err)?;
    } else if resident_dof_v2 {
        fd_cli::scientific_policy::PolicyPreset::ResidentDofV2
            .check_compatible(
                fd_cli::capability::Backend::Cuda,
                search_strategy.as_str(),
                scoring.profile(),
            )
            .map_err(usage_err)?;
    }
    let refine_direct = RefineDirectMode::parse(
        values
            .get("--refine-direct")
            .map(String::as_str)
            .unwrap_or(defaults.refine_direct.as_str()),
    )?;
    crate::dock::resolve_search_capability(
        fd_cli::capability::Operation::Screen,
        backend,
        scoring.profile().into(),
        refine_direct,
    )?;
    let refine_selection = match values.get("--refine-top-k") {
        None => None,
        Some(raw) => {
            let top_k = parse_pos_usize(Some(raw), "--refine-top-k", 1)?;
            if refine_direct == RefineDirectMode::None {
                return Err(usage_err(
                    "--refine-top-k requires --refine-direct rescore or minimize",
                ));
            }
            Some(RefinementSelection {
                top_k,
                rmsd_cutoff_angstrom: REFINE_RMSD_CUTOFF_ANGSTROM,
            })
        }
    };
    let pose_ranking = PoseRankingMode::parse(
        values
            .get("--pose-ranking")
            .map(String::as_str)
            .unwrap_or("default"),
    )?;
    if pose_ranking.is_empirical() && !pose_selection.is_default() {
        return Err(usage_err(
            "screen --rmsd-cutoff and --energy-window require default --pose-ranking",
        ));
    }
    if pose_ranking.is_empirical() && scoring != ScoringKind::Vina {
        return Err(usage_err(
            "--pose-ranking empirical profiles require --scoring vina",
        ));
    }
    let pose_ranking_pool = if let Some(raw) = values.get("--pose-ranking-pool") {
        let pool = parse_pos_usize(Some(raw), "--pose-ranking-pool", 1)?;
        if !pose_ranking.is_empirical() {
            return Err(usage_err(
                "--pose-ranking-pool requires an empirical --pose-ranking profile",
            ));
        }
        Some(pool)
    } else {
        None
    };
    let pose_ranking_pre_rmsd = if let Some(raw) = values.get("--pose-ranking-pre-rmsd") {
        let val = raw
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0 && *v <= 2.0)
            .ok_or_else(|| {
                usage_err("--pose-ranking-pre-rmsd requires a finite number in (0, 2.0]")
            })?;
        if !pose_ranking.is_empirical() {
            return Err(usage_err(
                "--pose-ranking-pre-rmsd requires an empirical --pose-ranking profile",
            ));
        }
        Some(val)
    } else {
        None
    };
    pose_ranking.validate_ms3(pose_ranking_pre_rmsd, pb_clash_polish)?;
    if pb_clash_polish && !pose_ranking.is_empirical() {
        return Err(usage_err(
            "--pb-clash-polish requires an empirical --pose-ranking profile",
        ));
    }
    if dump_empirical_pool && !pose_ranking.is_empirical() {
        return Err(usage_err(
            "--dump-empirical-pool requires an empirical --pose-ranking profile",
        ));
    }
    let empirical_refine_top_k = if let Some(raw) = values.get("--empirical-refine-top-k") {
        let top_k = parse_pos_usize(Some(raw), "--empirical-refine-top-k", 1)?;
        if !pose_ranking.refines_poses() {
            return Err(usage_err(
                "--empirical-refine-top-k requires a refining --pose-ranking profile (empirical-core-v1-refine, empirical-core-v2-refine, or empirical-rank-v2-fitted-refine)",
            ));
        }
        Some(top_k)
    } else {
        None
    };
    let empirical_refine_evals = if let Some(raw) = values.get("--empirical-refine-evals") {
        let evals = parse_pos_usize(Some(raw), "--empirical-refine-evals", 1)?;
        if !pose_ranking.refines_poses() {
            return Err(usage_err(
                "--empirical-refine-evals requires a refining --pose-ranking profile (empirical-core-v1-refine, empirical-core-v2-refine, or empirical-rank-v2-fitted-refine)",
            ));
        }
        if evals > MAX_DIRECT_REFINE_EVALS_PER_POSE {
            return Err(usage_err(format!(
                "--empirical-refine-evals must be at most {MAX_DIRECT_REFINE_EVALS_PER_POSE}"
            )));
        }
        Some(evals)
    } else {
        None
    };
    let seed = match values.get("--seed") {
        Some(raw) => raw
            .parse::<u64>()
            .map_err(|_| usage_err("--seed requires an unsigned integer"))?,
        None => defaults.seed,
    };
    let spacing = match values.get("--spacing") {
        Some(raw) => raw
            .parse::<f64>()
            .ok()
            .filter(|s| s.is_finite() && *s > 0.0)
            .ok_or_else(|| usage_err("--spacing must be finite and positive"))?,
        None => defaults.spacing,
    };
    let budget = |flag: &str, default: u64| -> Result<u64, (u8, String)> {
        match values.get(flag) {
            None => Ok(default),
            Some(value) => value
                .parse::<u64>()
                .ok()
                .filter(|n| *n > 0)
                .and_then(|n| n.checked_mul(1024 * 1024))
                .ok_or_else(|| usage_err(format!("{flag} requires positive MiB without overflow"))),
        }
    };
    let mut sharded = false;
    let (shard_index, shard_count) =
        match (values.get("--shard-index"), values.get("--shard-count")) {
            (None, None) => (0, 1),
            (Some(index), Some(count)) => {
                let index: usize = index
                    .parse()
                    .map_err(|_| usage_err("--shard-index requires a nonnegative integer"))?;
                let count: usize = count
                    .parse()
                    .map_err(|_| usage_err("--shard-count requires a positive integer"))?;
                if index >= count || count > MAX_TASKS {
                    return Err(usage_err(format!(
                        "shard requires 0 <= index < count <= {MAX_TASKS}"
                    )));
                }
                resume = true;
                sharded = true;
                (index, count)
            }
            _ => {
                return Err(usage_err(
                    "--shard-index and --shard-count must be specified together",
                ))
            }
        };
    if overwrite && resume {
        return Err(usage_err(
            "--overwrite and resumable screening are mutually exclusive",
        ));
    }
    let out_dir = values
        .get("--out-dir")
        .cloned()
        .ok_or_else(|| usage_err("screen requires --out-dir DIR"))?;
    let parquet_dir = values.get("--parquet-dir").map(PathBuf::from);
    if db_requested
        && (sharded || overwrite || parquet_dir.is_some() || values.contains_key("--result-schema"))
    {
        return Err(usage_err(
            "--result-db does not support shards, --overwrite, --parquet-dir or --result-schema",
        ));
    }
    let retry_source = values.get("--retry-failed").map(PathBuf::from);
    if retry_source.is_some() && !(resume && db_requested) {
        return Err(usage_err(
            "--retry-failed requires --resume --result-db and a separate --out-dir",
        ));
    }
    let pose_store = match values.get("--pose-store") {
        None => PoseStoreMode::Text,
        Some(raw) => {
            if !db_requested {
                return Err(usage_err("--pose-store requires --result-db"));
            }
            PoseStoreMode::parse(raw)?
        }
    };
    if pose_store == PoseStoreMode::Dof && dump_empirical_pool {
        return Err(usage_err(
            "--dump-empirical-pool requires text pose storage, not --pose-store dof",
        ));
    }
    if pose_store == PoseStoreMode::Dof && resume {
        return Err(usage_err(
            "--pose-store dof does not currently support --resume; use --pose-store text for journaled resume",
        ));
    }
    let store_energy_window = values
        .get("--store-energy-window")
        .map(|raw| {
            if !db_requested {
                return Err(usage_err("--store-energy-window requires --result-db"));
            }
            raw.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| {
                    usage_err("--store-energy-window requires a finite positive number (kcal/mol)")
                })
        })
        .transpose()?;
    let store_modes = values
        .get("--store-modes")
        .map(|v| {
            if !db_requested {
                return Err(usage_err("--store-modes requires --result-db"));
            }
            parse_pos_usize(Some(v), "--store-modes", 1)
        })
        .transpose()?;
    // Only the canonical CPU path resumes through the journal; shards stay out.
    let canonical_requested = values.get("--result-schema").map(String::as_str) == Some("v1");
    if let Some(path) = &parquet_dir {
        if backend != BackendKind::Cpu || sharded || (resume && !canonical_requested) {
            return Err(usage_err(if canonical_requested {
                "screen --parquet-dir requires CPU and does not support shards; resume requires --result-schema v1"
            } else {
                "screen --parquet-dir requires CPU and does not support resume or shards; resume requires --result-schema v1"
            }));
        }
        if resume {
            // The journal decides whether an existing dataset is its own commitment.
            result_dataset::check_destination_separate(path, Path::new(&out_dir))
                .map_err(usage_err)?;
        } else {
            result_dataset::check_destination(path, Path::new(&out_dir)).map_err(usage_err)?;
        }
    }
    let canonical_results = match values.get("--result-schema").map(String::as_str) {
        None => false,
        Some(schema @ ("preview" | "v1")) => {
            if parquet_dir.is_none() {
                return Err(usage_err("--result-schema requires --parquet-dir"));
            }
            // Only the fresh CPU independent-MC hard-grid path is canonical so far.
            // Canonical rows come from the strict hard-reference finalizer, so
            // only `--refine-direct rescore` is qualified in this slice.
            if schema == "v1"
                && (refine_direct != RefineDirectMode::Rescore
                    || search_strategy != SearchStrategyKind::Mc
                    || refine_selection.is_some()
                    || pose_ranking.is_empirical())
            {
                return Err(usage_err(
                    "screen --result-schema v1 supports only independent MC search (--search-strategy mc) with --refine-direct rescore, default --pose-ranking and no --refine-top-k",
                ));
            }
            schema == "v1"
        }
        Some(other) => {
            return Err(usage_err(format!(
                "unsupported --result-schema '{other}'; choose preview or v1"
            )))
        }
    };
    let library = values
        .get("--ligand-library")
        .map(|dir| {
            if parquet_dir.is_some() {
                return Err(usage_err("--ligand-library does not support --parquet-dir"));
            }
            crate::prepared_library::Library::open(Path::new(dir))
                .map(std::sync::Arc::new)
                .map_err(exec_err)
        })
        .transpose()?;
    let verify_overlap = values
        .get("--verify-overlap")
        .map(|raw| {
            let limit = parse_pos_usize(Some(raw), "--verify-overlap", 1)?;
            if limit >= max_inflight || max_inflight > screen_overlap::MAX_INFLIGHT {
                Err(usage_err(format!(
                    "--verify-overlap must be below --max-inflight, which is at most {}",
                    screen_overlap::MAX_INFLIGHT
                )))
            } else if !resume || sharded {
                Err(usage_err(
                    "--verify-overlap requires --resume without shards",
                ))
            } else if library.is_none() {
                Err(usage_err("--verify-overlap requires --ligand-library"))
            } else if prep_prefetch {
                Err(usage_err("--verify-overlap conflicts with --prep-prefetch"))
            } else if devices.len() > 1 {
                Err(usage_err("--verify-overlap supports only one device"))
            } else {
                Ok(limit)
            }
        })
        .transpose()?;
    if refill_before_observe
        && (!db_requested
            || verify_overlap.is_none_or(|depth| depth < 2)
            || !reuse_workspaces
            || dynamic_slots
            || !explicit_resident_mc
            || !matches!(trial, ResidentTrial::Ordered)
            || search_strategy != SearchStrategyKind::Mc
            || optimizer != OptimizerVariant::Opt00Bfgs
            || scoring != ScoringKind::Vina)
    {
        return Err(usage_err(
            "--refill-before-observe requires --result-db, --verify-overlap >= 2, --reuse-workspaces and ordered Vina --resident-mc OPT00 without dynamic slots or staged workspace",
        ));
    }
    if refill_before_observe {
        let wave = max_inflight - verify_overlap.expect("validated overlap depth");
        if wave < 2 || wave >= resident_streams.unwrap_or(crate::dock::DEFAULT_RESIDENT_STREAMS) {
            return Err(usage_err(
                "--refill-before-observe needs 2 <= max-inflight minus verify-overlap < resident-streams",
            ));
        }
    }
    let overlap_receptor_limit = if let Some(raw) = values.get("--verify-overlap-receptors") {
        let n = parse_pos_usize(Some(raw), "--verify-overlap-receptors", 1)?;
        if verify_overlap.is_none() || !(2..=4).contains(&n) {
            return Err(usage_err(
                "--verify-overlap-receptors requires --verify-overlap and a limit of 2 to 4",
            ));
        }
        n
    } else {
        1
    };
    Ok(ScreenArgs {
        recovery_profile: RecoveryProfile((resume && profile_stages).then(Default::default)),
        progress,
        library,
        manifest: values
            .get("--manifest")
            .cloned()
            .ok_or_else(|| usage_err("screen requires --manifest PATH"))?,
        out_dir,
        parquet_dir,
        parquet_preview: None,
        result_db: None,
        result_db_dof: None,
        db_requested,
        pose_store,
        store_energy_window,
        db_digest: None,
        dof_digests: None,
        retry_source,
        retry_head: None,
        store_modes,
        canonical_results,
        preset,
        preset_auto_exhaustiveness: is_resident_preset && !values.contains_key("--exhaustiveness"),
        backend,
        cuda_mapping,
        resident_mc,
        ragged_mc,
        reuse_workspaces,
        refill_before_observe,
        dynamic_slots,
        resident_streams,
        trial,
        auto_ragged: backend == BackendKind::Cuda
            && devices.len() == 1
            && search_strategy == SearchStrategyKind::Mc
            && optimizer == OptimizerVariant::Opt00Bfgs
            && !resident_mc
            && !ragged_mc
            && !values.contains_key("--cuda-mapping"),
        // The explicit host-ragged kernel requires full BFGS.
        auto_optimizer: !is_resident_preset
            && !values.contains_key("--optimizer")
            && (!ragged_mc || resident_mc),
        search_strategy,
        rmsd_metric,
        device_ordinal,
        devices,
        partition,
        device_diversity,
        optimizer,
        scoring,
        seed,
        exhaustiveness: parse_pos_usize(
            values.get("--exhaustiveness"),
            "--exhaustiveness",
            if is_resident_preset {
                crate::dock::DEFAULT_RESIDENT_MC_EXHAUSTIVENESS
            } else {
                defaults.exhaustiveness
            },
        )?,
        num_modes: parse_pos_usize(values.get("--num-modes"), "--num-modes", defaults.num_modes)?,
        pose_selection,
        mc_steps,
        local_evals,
        cpu_budget,
        spacing,
        max_inflight,
        grid_cache_entries: parse_pos_usize(
            values.get("--grid-cache-entries"),
            "--grid-cache-entries",
            DEFAULT_GRID_CACHE_ENTRIES,
        )?,
        prep_prefetch,
        verify_overlap,
        overlap_receptor_limit,
        output_worker,
        parallel_output: false,
        profile_stages,
        refine_direct,
        refine_selection,
        init_sampler,
        pose_ranking,
        pose_ranking_pool,
        pose_ranking_pre_rmsd,
        pb_clash_polish,
        dump_empirical_pool,
        empirical_refine_top_k,
        empirical_refine_evals,
        host_budget_bytes: budget("--host-budget-mib", HOST_BUDGET_BYTES)?,
        device_budget_bytes: budget("--device-budget-mib", DEVICE_BUDGET_BYTES)?,
        overwrite,
        resume,
        shard_index,
        shard_count,
        journal: None,
    })
}

// ---------------------------------------------------------------- manifest

#[derive(Clone)]
struct TaskDef {
    id: String,
    packed: Option<crate::prepared_library::PackedRow>,
    ordinal: usize,
    journal_attempt: usize,
    input_identity: Option<fd_optim::cache::Digest256>,
    /// Captured with `input_identity`; preparation then accepts only these bytes.
    pins: Option<InputPins>,
    /// Companion name declared by the receptor manifest that `pins` names,
    /// parsed from the same read, so the overlap worker need not parse it.
    receptor_companion: Option<Arc<str>>,
    dock: DockArgs,
}

fn valid_task_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id != "."
        && id != ".."
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Relative paths resolve against the manifest directory and may not contain
/// `..` or a drive prefix; an absolute path is an explicit declaration.
fn resolve_path(base: &Path, raw: &str, field: &str, task: usize) -> Result<String, (u8, String)> {
    let bad = |why: &str| usage_err(format!("task #{task}: {field} {raw:?}: {why}"));
    if raw.is_empty() || raw.contains('\0') {
        return Err(bad("must be a non-empty path"));
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        return Ok(raw.to_owned());
    }
    if path
        .components()
        .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
    {
        return Err(bad("relative paths may not escape the manifest directory"));
    }
    Ok(base.join(path).to_string_lossy().into_owned())
}

fn get_u64(value: &Json, field: &str, task: usize, allow_zero: bool) -> Result<u64, (u8, String)> {
    match value {
        Json::Uint(0) if !allow_zero => {
            Err(usage_err(format!("task #{task}: {field} must be positive")))
        }
        Json::Uint(v) => Ok(*v),
        _ => Err(usage_err(format!(
            "task #{task}: {field} requires a non-negative integer"
        ))),
    }
}

fn get_usize(
    value: &Json,
    field: &str,
    task: usize,
    allow_zero: bool,
) -> Result<usize, (u8, String)> {
    let v = get_u64(value, field, task, allow_zero)?;
    usize::try_from(v).map_err(|_| usage_err(format!("task #{task}: {field} is out of range")))
}

fn json_f64(value: &Json) -> Option<f64> {
    match value {
        Json::Uint(v) => Some(*v as f64),
        Json::Number(v) => Some(*v),
        _ => None,
    }
}

fn json_vec3(value: &Json, field: &str, task: usize) -> Result<Vec3, (u8, String)> {
    if let Json::Array(items) = value {
        if let [x, y, z] = items.as_slice() {
            if let (Some(x), Some(y), Some(z)) = (json_f64(x), json_f64(y), json_f64(z)) {
                return Ok(Vec3::new(x, y, z));
            }
        }
    }
    Err(usage_err(format!(
        "task #{task}: {field} requires three finite numbers"
    )))
}

fn validate_resident_budget_value(
    enabled: bool,
    steps: BudgetValue,
    evals: BudgetValue,
    explicit_starts: bool,
) -> Result<(), (u8, String)> {
    let check_steps = match steps {
        BudgetValue::Explicit(n) => n,
        BudgetValue::Auto => 32,
    };
    let check_evals = match evals {
        BudgetValue::Explicit(n) => n,
        BudgetValue::Auto => 128,
    };
    if enabled {
        crate::dock::validate_resident_budget(check_steps, check_evals, explicit_starts)?;
    }
    Ok(())
}

fn parse_budget_json(value: &Json, field: &str, task: usize) -> Result<BudgetValue, (u8, String)> {
    match value {
        Json::String(s) if s == "auto" => Ok(BudgetValue::Auto),
        Json::String(_) => Err(usage_err(format!(
            "task #{task}: {field} requires a positive integer or \"auto\""
        ))),
        other => Ok(BudgetValue::Explicit(get_usize(other, field, task, false)?)),
    }
}

fn parse_manifest(text: &str, base: &Path, cfg: &ScreenArgs) -> Result<Vec<TaskDef>, (u8, String)> {
    stream_tasks(text, &cfg.manifest, task_parser(base, cfg))
}

/// Validate every entry and count them without retaining any `TaskDef`.
fn count_manifest(text: &str, base: &Path, cfg: &ScreenArgs) -> Result<usize, (u8, String)> {
    let mut parse = task_parser(base, cfg);
    stream_tasks(text, &cfg.manifest, |index, entry| {
        parse(index, entry).map(drop)
    })
    .map(|tasks| tasks.len())
}

fn task_parser<'a>(
    base: &'a Path,
    cfg: &'a ScreenArgs,
) -> impl FnMut(usize, Json) -> Result<TaskDef, (u8, String)> + 'a {
    let mut seen = BTreeSet::new();
    move |index, entry| {
        let Json::Object(fields) = entry else {
            return Err(usage_err(format!("task #{index}: must be an object")));
        };
        let mut id = None;
        let mut receptor = None;
        let mut ligand = None;
        let mut row = None;
        let mut box_json = None;
        let mut inline_box = None;
        let mut dock = DockArgs {
            receptor_path: String::new(),
            ligand_path: String::new(),
            out_dir: String::new(),
            box_spec: BoxSpec::JsonFile(String::new()),
            backend: cfg.backend,
            cuda_mapping: cfg.cuda_mapping,
            resident_mc: cfg.resident_mc,
            search_strategy: cfg.search_strategy,
            rmsd_metric: cfg.rmsd_metric,
            device_ordinal: cfg.device_ordinal,
            seed: cfg.seed,
            exhaustiveness: cfg.exhaustiveness,
            num_modes: cfg.num_modes,
            mc_steps: cfg.mc_steps,
            local_evals: cfg.local_evals,
            cpu_budget: cfg.cpu_budget,
            optimizer: cfg.optimizer,
            auto_optimizer: cfg.auto_optimizer,
            scoring: cfg.scoring,
            spacing: cfg.spacing,
            overwrite: cfg.overwrite,
            opt_ins: SearchOptIns {
                pose_selection: cfg.pose_selection,
                resident_workspace_trial: if cfg.ragged_mc {
                    crate::dock::ResidentTrial::Standard
                } else {
                    cfg.trial
                },
                ragged_ordered: cfg.ragged_mc
                    && matches!(cfg.trial, crate::dock::ResidentTrial::Ordered),
                device_diversity: cfg.device_diversity,
                parquet_dir: cfg.parquet_dir.clone(),
                canonical_results: cfg.canonical_results,
                init_sampler: cfg.init_sampler,
                pose_ranking: cfg.pose_ranking,
                pose_ranking_pool: cfg.pose_ranking_pool,
                pose_ranking_pre_rmsd: cfg.pose_ranking_pre_rmsd,
                pb_clash_polish: cfg.pb_clash_polish,
                dump_empirical_pool: cfg.dump_empirical_pool,
                empirical_refine_top_k: cfg.empirical_refine_top_k,
                empirical_refine_evals: cfg.empirical_refine_evals,
                keep_ligand_pdbqt: cfg.pose_store == PoseStoreMode::Dof,
                auto_budget: if cfg.preset == Some(RESIDENT_WIDE_PRESET_ID) {
                    crate::dock::AutoBudgetPolicy::CudaResidentWideV1 {
                        auto_exhaustiveness: cfg.preset_auto_exhaustiveness,
                    }
                } else if cfg.preset == Some(RESIDENT_DOF_V2_PRESET_ID) {
                    crate::dock::AutoBudgetPolicy::CudaResidentDofV2 {
                        auto_exhaustiveness: cfg.preset_auto_exhaustiveness,
                    }
                } else {
                    crate::dock::AutoBudgetPolicy::DofScaledV1
                },
                ..SearchOptIns::default()
            },
        };
        for (key, value) in fields {
            let text_field = |value: &Json| match value {
                Json::String(s) => Ok(s.clone()),
                _ => Err(usage_err(format!("task #{index}: {key} requires a string"))),
            };
            match key.as_str() {
                "task_id" => id = Some(text_field(&value)?),
                "receptor" => receptor = Some(text_field(&value)?),
                "ligand" => ligand = Some(text_field(&value)?),
                "ligand_row" => row = Some(get_usize(&value, &key, index, true)?),
                "box_json" => box_json = Some(text_field(&value)?),
                "box" => {
                    let Json::Object(parts) = &value else {
                        return Err(usage_err(format!(
                            "task #{index}: box requires {{\"center\": [x,y,z], \"size\": [x,y,z]}}"
                        )));
                    };
                    let (mut center, mut size) = (None, None);
                    for (part, item) in parts {
                        match part.as_str() {
                            "center" => center = Some(json_vec3(item, "box.center", index)?),
                            "size" => size = Some(json_vec3(item, "box.size", index)?),
                            other => {
                                return Err(usage_err(format!(
                                    "task #{index}: unknown box key '{other}'"
                                )))
                            }
                        }
                    }
                    match (center, size) {
                        (Some(center), Some(size)) => inline_box = Some((center, size)),
                        _ => {
                            return Err(usage_err(format!(
                                "task #{index}: box requires both center and size"
                            )))
                        }
                    }
                }
                "seed" => {
                    dock.seed = match &value {
                        Json::String(s) => s.parse::<u64>().map_err(|_| {
                            usage_err(format!("task #{index}: seed requires an unsigned integer"))
                        })?,
                        other => get_u64(other, "seed", index, true)?,
                    }
                }
                "exhaustiveness" => {
                    dock.exhaustiveness = get_usize(&value, &key, index, false)?;
                    if cfg.preset == Some(RESIDENT_WIDE_PRESET_ID) {
                        dock.opt_ins.auto_budget =
                            crate::dock::AutoBudgetPolicy::CudaResidentWideV1 {
                                auto_exhaustiveness: false,
                            };
                    } else if cfg.preset == Some(RESIDENT_DOF_V2_PRESET_ID) {
                        dock.opt_ins.auto_budget =
                            crate::dock::AutoBudgetPolicy::CudaResidentDofV2 {
                                auto_exhaustiveness: false,
                            };
                    }
                }
                "mc_steps" => dock.mc_steps = parse_budget_json(&value, &key, index)?,
                "local_evals" => dock.local_evals = parse_budget_json(&value, &key, index)?,
                "num_modes" => dock.num_modes = get_usize(&value, &key, index, false)?,
                other => return Err(usage_err(format!("task #{index}: unknown key '{other}'"))),
            }
        }
        let id = id.ok_or_else(|| usage_err(format!("task #{index}: missing task_id")))?;
        if !valid_task_id(&id) {
            return Err(usage_err(format!(
                "task #{index}: task_id {id:?} must be 1-64 characters of [A-Za-z0-9._-] and not '.' or '..'"
            )));
        }
        if !seen.insert(id.clone()) {
            return Err(usage_err(format!("duplicate task_id '{id}'")));
        }
        let receptor =
            receptor.ok_or_else(|| usage_err(format!("task '{id}': missing receptor")))?;
        let packed = match (&cfg.library, row, ligand) {
            (Some(lib), Some(n), None) => {
                let selected = lib.row(n).map_err(usage_err)?;
                dock.ligand_path = selected.label();
                Some(selected)
            }
            (None, None, Some(path)) => {
                dock.ligand_path = resolve_path(base, &path, "ligand", index)?;
                None
            }
            (None, None, None) => return Err(usage_err(format!("task '{id}': missing ligand"))),
            _ => {
                return Err(usage_err(format!(
                    "task '{id}': use ligand, or ligand_row with --ligand-library, not both"
                )))
            }
        };
        dock.receptor_path = resolve_path(base, &receptor, "receptor", index)?;
        dock.box_spec = match (box_json, inline_box) {
            (Some(path), None) => BoxSpec::JsonFile(resolve_path(base, &path, "box_json", index)?),
            (None, Some((center, size))) => {
                fd_scoring::SearchBox::new(center, size)
                    .map_err(|err| usage_err(format!("task '{id}': invalid search box: {err}")))?;
                BoxSpec::Explicit { center, size }
            }
            _ => {
                return Err(usage_err(format!(
                    "task '{id}': provide exactly one of box_json or box"
                )))
            }
        };
        dock.out_dir = Path::new(&cfg.out_dir)
            .join("tasks")
            .join(&id)
            .to_string_lossy()
            .into_owned();
        let check_steps = match dock.mc_steps {
            BudgetValue::Explicit(n) => n,
            BudgetValue::Auto if cfg.preset == Some(RESIDENT_WIDE_PRESET_ID) => {
                crate::dock::resolve_resident_mc_auto_steps(13)
            }
            BudgetValue::Auto if cfg.preset == Some(RESIDENT_DOF_V2_PRESET_ID) => {
                crate::dock::resolve_resident_dof_v2_auto_steps(40)
            }
            BudgetValue::Auto => 32,
        };
        let check_evals = match dock.local_evals {
            BudgetValue::Explicit(n) => n,
            BudgetValue::Auto if cfg.preset == Some(RESIDENT_DOF_V2_PRESET_ID) => {
                crate::dock::resolve_resident_dof_v2_auto_local_evals(40)
            }
            BudgetValue::Auto => 128,
        };
        validate_resident_budget_value(
            dock.resident_mc,
            BudgetValue::Explicit(check_steps),
            BudgetValue::Explicit(check_evals),
            cfg.init_sampler == InitSamplerKind::Halton,
        )
        .map_err(|(code, message)| (code, format!("task '{id}': {message}")))?;
        checked_effort_for_backend(dock.backend, dock.exhaustiveness, check_steps, check_evals)
            .map_err(|(code, message)| (code, format!("task '{id}': {message}")))?;
        Ok(TaskDef {
            packed,
            id,
            dock,
            ordinal: index,
            journal_attempt: 0,
            input_identity: None,
            pins: None,
            receptor_companion: None,
        })
    }
}

// ------------------------------------------------------------------ driver

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cache {
    None,
    Hit,
    Miss,
}

impl Cache {
    fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Hit => "hit",
            Self::Miss => "miss",
        }
    }
}

fn atom_bucket_label(atoms: usize) -> &'static str {
    match atoms {
        0..=16 => "le16",
        17..=32 => "17-32",
        33..=64 => "33-64",
        _ => "65+",
    }
}

fn torsion_bucket_label(torsions: usize) -> &'static str {
    match torsions {
        0..=2 => "t0-2",
        3..=7 => "t3-7",
        8..=15 => "t8-15",
        _ => "t16+",
    }
}

fn ligand_bucket_name(atoms: usize, torsions: usize) -> String {
    format!(
        "{}_{}",
        atom_bucket_label(atoms),
        torsion_bucket_label(torsions)
    )
}

#[derive(Clone, Copy, Default)]
struct CudaTaskTimings {
    kernel_ms: f64,
    htod_ms: f64,
    dtoh_ms: f64,
    grid_kernel_ms: f64,
}

fn read_task_cuda_timings(prepared: &PreparedDock) -> Option<CudaTaskTimings> {
    let text = if let Some(capture) = &prepared.db_capture {
        capture.files.lock().ok()?.get("manifest.json")?.clone()
    } else {
        fs::read_to_string(Path::new(&prepared.cfg.out_dir).join("manifest.json")).ok()?
    };
    let Json::Object(root) = parse_json(&text).ok()? else {
        return None;
    };
    let cuda_obj = root.iter().find_map(|(k, v)| match (k.as_str(), v) {
        ("cuda_execution", Json::Object(fields)) => Some(fields),
        _ => None,
    })?;
    let get = |key: &str| {
        cuda_obj
            .iter()
            .find(|(k, _)| k == key)
            .and_then(|(_, v)| json_f64(v))
            .filter(|v| v.is_finite())
    };
    Some(CudaTaskTimings {
        kernel_ms: get("kernel_ms")?,
        htod_ms: get("htod_ms")?,
        dtoh_ms: get("dtoh_ms")?,
        grid_kernel_ms: get("grid_kernel_ms")?,
    })
}

struct TaskRecord {
    id: String,
    status: &'static str,
    failure_kind: &'static str,
    message: String,
    best_score: Option<f64>,
    modes_written: usize,
    /// Search evaluations only; direct-refinement evaluations are separate.
    total_evaluations: usize,
    evaluations_complete: bool,
    /// CPU direct-pair evaluations spent by `--refine-direct` (0 when off).
    direct_refine_evaluations: usize,
    /// Empirical rerank/refine/polish scorer calls (0 without empirical
    /// ranking). Never part of `total_evaluations` or the direct count.
    empirical_evaluations: usize,
    cache: Cache,
    ligand_atoms: Option<usize>,
    torsions: Option<usize>,
    ligand_bucket: String,
    prepare_ms: f64,
    grid_build_ms: f64,
    search_ms: f64,
    /// Serialization and file writing only; excludes `refine_direct_ms` and
    /// `empirical_ms`.
    write_ms: f64,
    /// Wall time of the `--refine-direct` stage (0.0 when off).
    refine_direct_ms: f64,
    /// Wall time of the empirical rerank/refine stage (0.0 when off); runs
    /// after direct refinement and does not overlap it.
    empirical_ms: f64,
    cuda_timings: Option<CudaTaskTimings>,
    total_ms: f64,
    attempts: usize,
}

impl TaskRecord {
    /// A completed task, or a `no_valid_pose` run that still wrote `scores.tsv`
    /// and `manifest.json`.
    fn has_artifacts(&self) -> bool {
        self.status == "completed" || self.failure_kind == "no_valid_pose"
    }

    fn failed(id: &str, kind: &'static str, message: impl Into<String>, cache: Cache) -> Self {
        Self {
            id: id.to_owned(),
            status: "failed",
            failure_kind: kind,
            message: message.into(),
            best_score: None,
            modes_written: 0,
            total_evaluations: 0,
            evaluations_complete: true,
            direct_refine_evaluations: 0,
            empirical_evaluations: 0,
            cache,
            ligand_atoms: None,
            torsions: None,
            ligand_bucket: "unprepared".to_owned(),
            prepare_ms: 0.0,
            grid_build_ms: 0.0,
            search_ms: 0.0,
            write_ms: 0.0,
            refine_direct_ms: 0.0,
            empirical_ms: 0.0,
            cuda_timings: None,
            total_ms: 0.0,
            attempts: 0,
        }
    }
}

struct Live {
    prepared: PreparedDock,
    key: String,
    grid_bytes: u64,
    ligand_atoms: usize,
    torsions: usize,
    ligand_bucket: String,
}

const WAVE_INTERVAL: usize = 256;
// Covers a complete 100k single-owner run, without unbounded history.
const WAVE_HISTORY_LIMIT: usize = 512;

#[derive(Clone, Copy)]
struct WaveSample {
    device: Option<i32>,
    terminal: usize,
    exit: bool,
    scheduler: SchedulerUsage,
    ready: usize,
    grid_bytes: u128,
    idle_bytes: u128,
    elapsed: Duration,
    credits: ResourceUsage,
    ready_wait: Option<(u64, Duration)>,
}

#[derive(Default)]
struct WaveHistory {
    start: Option<Instant>,
    live_samples: usize,
    recent: VecDeque<WaveSample>,
}

impl WaveHistory {
    // A burst crossing multiple thresholds yields one observation at the
    // actual ledger count. The final threshold is covered by the exit sample.
    fn observe(
        &mut self,
        cfg: &ScreenArgs,
        pipeline: &StreamingPipeline,
        pool: &crate::dock::ResidentPool,
        exit: bool,
    ) {
        if !cfg.profile_stages {
            return;
        }
        let start = *self.start.get_or_insert_with(Instant::now);
        let terminal = pipeline.ledger().terminal_count();
        if !exit {
            let previous = self.recent.back().map_or(0, |s| s.terminal);
            if terminal / WAVE_INTERVAL == previous / WAVE_INTERVAL {
                return;
            }
        }
        let (scheduler, ready, grid_bytes) = pipeline.wave_usage();
        if !exit && scheduler.unfinished == 0 {
            return;
        }
        if !exit {
            self.live_samples += 1;
        }
        self.push(WaveSample {
            device: (cfg.backend == BackendKind::Cuda).then_some(cfg.device_ordinal),
            terminal,
            exit,
            scheduler,
            ready,
            grid_bytes,
            idle_bytes: pool.idle.iter().map(|entry| u128::from(entry.bytes)).sum(),
            elapsed: start.elapsed(),
            credits: pipeline.resources(),
            ready_wait: pipeline.ready_wait(),
        });
    }

    fn push(&mut self, sample: WaveSample) {
        if self.recent.len() == WAVE_HISTORY_LIMIT {
            self.recent.pop_front();
        }
        self.recent.push_back(sample);
    }
}

#[derive(Default)]
struct Stats {
    workspace_profile: crate::dock::WorkspaceProfile,
    grid_cache_hits: usize,
    grid_cache_misses: usize,
    grid_evictions: usize,
    grid_build_failures: usize,
    grid_oom_exact_retries: usize,
    grid_build_ms: f64,
    grid_build_failed_ms: f64,
    batches: usize,
    max_batch_tasks: usize,
    packed_launches: usize,
    workspace_reuses: usize,
    workspace_oom_splits: usize,
    workspace_oom_exact_retries: usize,
    slot_refills: usize,
    ready_bypasses: usize,
    drain_samples: usize,
    drain_max: SchedulerUsage,
    waves: WaveHistory,
    ready_wait_attempts: u64,
    max_ready_wait: Duration,
    peak_pending: usize,
    peak_workspace_bytes: u64,
    packed_tasks: usize,
    ragged_launches: usize,
    prep_backpressure_deferrals: usize,
    stage_profile: BTreeMap<&'static str, Duration>,
    managed_host_charge_peak_bytes: u64,
}

struct Outcome {
    records: Vec<TaskRecord>,
    assigned_devices: Vec<Option<i32>>,
    stats: Stats,
    credits_released: bool,
    drained: bool,
}

fn placeholder_spec(index: usize) -> TaskSpec {
    TaskSpec {
        id: TaskId(index as u64),
        key: BatchCompatibilityKey {
            scorer_id: "unprepared".to_owned(),
            grid_key: format!("unprepared/{index}"),
            precision: "none".to_owned(),
            atom_typing_policy: "none".to_owned(),
        },
        shape: ShapeClass {
            atoms: 0,
            torsions: 0,
            chains: 0,
        },
        budget: ScientificBudget {
            chains: 0,
            search_steps: 0,
            max_evaluations: 0,
            retained_candidates: 0,
        },
        work: WorkEstimate {
            host_bytes: 1,
            staging_bytes: 1,
            device_bytes: 1,
            output_bytes: 1,
        },
    }
}

/// Device bytes reserved for one task's CUDA local-optimizer workspace plus
/// fixed ligand/scratch overhead (grid bytes are accounted separately).
const DEVICE_TASK_OVERHEAD_BYTES: u64 = 1 << 20;

fn ragged_descriptor_bytes(chains: usize) -> Option<u64> {
    (chains as u64)
        .checked_mul(std::mem::size_of::<fd_cuda::heterogeneous::FdRaggedLocalOptPoseU32>() as u64)?
        .checked_add(std::mem::size_of::<fd_cuda::FdLocalOptConfigF32>() as u64)
}

/// Packed bytes of one task, or `None` when it cannot join a ragged launch.
fn ragged_task_bytes(task: &PreparedDock, launch_profile: DeviceLaunchProfile) -> Option<u64> {
    if !task.supports_ragged_host_mc(launch_profile) {
        return None;
    }
    task.cuda_workspace_device_bytes()?
        .checked_add(ragged_descriptor_bytes(task.cfg.exhaustiveness)?)
}

/// All packed offsets address arrays of elements at least four bytes wide.
const RAGGED_PACK_BYTE_CAP: u64 = (u32::MAX as u64) * 4;

/// The existing reservation must already cover the extra packed descriptors.
/// A task that fits solo remains admissible even at a tight device budget.
fn can_pack_ragged<'a>(
    tasks: impl Iterator<Item = &'a PreparedDock>,
    launch_profile: Option<DeviceLaunchProfile>,
    reserved_bytes: u64,
) -> bool {
    let Some(launch_profile) = launch_profile else {
        return false;
    };
    let mut bytes = 0_u64;
    for task in tasks {
        let Some(required) =
            ragged_task_bytes(task, launch_profile).and_then(|b| b.checked_add(bytes))
        else {
            return false;
        };
        bytes = required;
    }
    bytes <= reserved_bytes && bytes <= RAGGED_PACK_BYTE_CAP
}

/// Group attempts by homogeneous key, preserving first-occurrence order.
fn homogeneous_groups<'a>(
    attempts: impl Iterator<Item = &'a TaskAttempt>,
    live: &BTreeMap<usize, Live>,
) -> Vec<(bool, Vec<&'a TaskAttempt>)> {
    let mut indices = BTreeMap::new();
    let mut groups: Vec<(bool, Vec<_>)> = Vec::new();
    for attempt in attempts {
        let key = live[&(attempt.id.0 as usize)]
            .prepared
            .homogeneous_batch_key();
        let &mut index = indices.entry(key).or_insert_with(|| {
            groups.push((false, Vec::new()));
            groups.len() - 1
        });
        groups[index].1.push(attempt);
    }
    groups
}

/// Pick, in input order, the eligible tasks whose summed packed bytes fit the
/// existing reservation and the u32 offset ceiling. Ineligible or oversize
/// tasks are skipped, not fatal.
fn ragged_subset<'a>(
    attempts: &'a [TaskAttempt],
    live: &BTreeMap<usize, Live>,
    launch_profile: DeviceLaunchProfile,
    reserved_bytes: u64,
) -> Vec<&'a TaskAttempt> {
    let limit = reserved_bytes.min(RAGGED_PACK_BYTE_CAP);
    let mut bytes = 0_u64;
    let mut subset = Vec::new();
    for attempt in attempts {
        let Some(required) =
            ragged_task_bytes(&live[&(attempt.id.0 as usize)].prepared, launch_profile)
                .and_then(|b| b.checked_add(bytes))
                .filter(|&b| b <= limit)
        else {
            continue;
        };
        bytes = required;
        subset.push(attempt);
    }
    subset
}

fn cuda_batch_groups<'a>(
    cfg: &ScreenArgs,
    attempts: &'a [TaskAttempt],
    live: &BTreeMap<usize, Live>,
    launch_profile: Option<DeviceLaunchProfile>,
    reserved_bytes: u64,
) -> Vec<(bool, Vec<&'a TaskAttempt>)> {
    if cfg.ragged_mc {
        return vec![(true, attempts.iter().collect())];
    }
    let groups = homogeneous_groups(attempts.iter(), live);
    if !cfg.auto_ragged || groups.len() <= 1 {
        return groups;
    }
    let Some(launch_profile) = launch_profile else {
        return groups;
    };
    if can_pack_ragged(
        attempts.iter().map(|a| &live[&(a.id.0 as usize)].prepared),
        Some(launch_profile),
        reserved_bytes,
    ) {
        return vec![(true, attempts.iter().collect())];
    }
    // One mixed subset, kept only when it plans fewer launches than the
    // homogeneous grouping; the remainder keeps legacy homogeneous groups.
    let subset = ragged_subset(attempts, live, launch_profile, reserved_bytes);
    if subset.len() < 2 {
        return groups;
    }
    // `subset` is a subsequence of `attempts` in input order, so one cursor
    // identifies membership in a single pass.
    let mut chosen = subset.iter().peekable();
    let remainder = homogeneous_groups(
        attempts.iter().filter(|a| {
            if chosen.peek().is_some_and(|s| std::ptr::eq(**s, *a)) {
                chosen.next();
                false
            } else {
                true
            }
        }),
        live,
    );
    if 1 + remainder.len() >= groups.len() {
        return groups;
    }
    let mut planned = vec![(true, subset)];
    planned.extend(remainder);
    planned
}

const TASK_HOST_OVERHEAD_BYTES: u64 = 65_536;
const TASK_STAGING_BYTES: u64 = 65_536;

/// Output bytes one task reserves; never decreases as either argument grows.
fn task_output_bytes(num_modes: usize, atoms: usize) -> Option<u64> {
    (num_modes as u64)
        .checked_mul((atoms as u64).checked_mul(160)?)?
        .checked_add(65_536)
}

// Reserve the complete pre-clustering diagnostic, independent of --store-modes.
// Include room for the captured text and a checkpoint copy during publication.
fn screen_output_bytes(cfg: &DockArgs, atoms: usize) -> Option<u64> {
    let base = task_output_bytes(cfg.num_modes, atoms)?;
    if !cfg.opt_ins.dump_empirical_pool {
        return Some(base);
    }
    let rows = cfg.opt_ins.effective_search_modes(cfg.num_modes) as u64;
    let per_row = (atoms as u64).checked_mul(160)?.checked_add(16_384)?;
    base.checked_add(rows.checked_mul(per_row)?.checked_mul(2)?)
}

pub(super) fn task_spec(
    index: usize,
    prepared: &PreparedDock,
    key: &str,
    ragged: bool,
) -> Result<TaskSpec, (u8, String)> {
    let cfg = &prepared.cfg;
    let (proposals, max_evaluations) = checked_effort_for_backend(
        cfg.backend,
        cfg.exhaustiveness,
        prepared.resolved_mc_steps(),
        prepared.resolved_local_evals(),
    )?;
    let overflow = |what: &str| usage_err(format!("{what} overflows the 64-bit work estimate"));
    let device_bytes = match cfg.backend {
        BackendKind::Cpu => 0,
        BackendKind::Cuda => prepared
            .cuda_workspace_device_bytes()
            .and_then(|base| {
                // A packed shape adds one descriptor per chain and resident MC
                // also keeps the BFGS config used when preparing the shared layout.
                let metadata = if ragged {
                    ragged_descriptor_bytes(cfg.exhaustiveness)?
                } else {
                    0
                };
                base.checked_add(metadata)?
                    .checked_add(DEVICE_TASK_OVERHEAD_BYTES)
            })
            .ok_or_else(|| overflow("CUDA workspace size"))?,
    };
    let host_bytes = prepared
        .prepared_host_payload_bytes()
        .and_then(|n| n.checked_add(prepared.population_host_bytes()?))
        .and_then(|n| n.checked_add(TASK_HOST_OVERHEAD_BYTES))
        .ok_or_else(|| overflow("host workspace size"))?;
    let output_bytes = screen_output_bytes(cfg, prepared.ligand_atom_count())
        .ok_or_else(|| overflow("output size"))?;
    Ok(TaskSpec {
        id: TaskId(index as u64),
        key: BatchCompatibilityKey {
            scorer_id: cfg.scoring.as_str().to_owned(),
            grid_key: key.to_owned(),
            precision: match cfg.backend {
                BackendKind::Cpu => "f64",
                BackendKind::Cuda => "f32",
            }
            .to_owned(),
            atom_typing_policy: "prepared-fdmol".to_owned(),
        },
        shape: ShapeClass {
            atoms: prepared.ligand_atom_count() as u32,
            torsions: prepared.torsion_count() as u32,
            chains: cfg.exhaustiveness as u32,
        },
        budget: ScientificBudget {
            chains: cfg.exhaustiveness as u32,
            search_steps: proposals,
            max_evaluations,
            retained_candidates: cfg.opt_ins.effective_search_modes(cfg.num_modes) as u32,
        },
        work: WorkEstimate {
            host_bytes,
            staging_bytes: TASK_STAGING_BYTES,
            device_bytes,
            output_bytes,
        },
    })
}

fn failure_for(status: TerminalStatus) -> (&'static str, &'static str) {
    match status {
        TerminalStatus::Completed => ("completed", ""),
        TerminalStatus::Cancelled => ("cancelled", "cancelled"),
        TerminalStatus::Failed(Failure::Capacity) => ("failed", "capacity"),
        TerminalStatus::Failed(Failure::Toolkit) => ("failed", "toolkit"),
        TerminalStatus::Failed(Failure::Chemistry) => ("failed", "chemistry"),
        TerminalStatus::Failed(Failure::Receptor) => ("failed", "receptor-grid"),
        TerminalStatus::Failed(Failure::Device) => ("failed", "device"),
        TerminalStatus::Failed(Failure::Writer) => ("failed", "writer"),
        TerminalStatus::Failed(Failure::Unadmitted) => ("failed", "unadmitted"),
    }
}

type PreparedParts = (PreparedDock, String, u64, TaskSpec);
/// Preparation result plus its wall time, so a failed preparation still
/// reports `prepare_ms` whether it ran inline or on the prefetch producer.
type PreparedInput = (Result<PreparedParts, (u8, String)>, f64);

/// Borrowed, ordered subset of the immutable task definitions. A static device
/// shard views the original rows by index instead of cloning them.
#[derive(Clone, Copy)]
struct TaskView<'a> {
    tasks: &'a [TaskDef],
    shard: Option<&'a [usize]>,
}

impl<'a> TaskView<'a> {
    fn whole(tasks: &'a [TaskDef]) -> Self {
        Self { tasks, shard: None }
    }

    fn len(&self) -> usize {
        self.shard.map_or(self.tasks.len(), <[usize]>::len)
    }

    fn iter(self) -> impl Iterator<Item = &'a TaskDef> {
        let tasks = self.tasks;
        let shard = self.shard;
        (0..self.len()).map(move |position| &tasks[shard.map_or(position, |s| s[position])])
    }
}

impl std::ops::Index<usize> for TaskView<'_> {
    type Output = TaskDef;

    fn index(&self, position: usize) -> &TaskDef {
        &self.tasks[self.shard.map_or(position, |shard| shard[position])]
    }
}

/// `device_ordinal` is the executing worker's device. Only the prepared copy
/// carries it, so the shared definition stays untouched.
fn prepare_one(
    index: usize,
    def: &TaskDef,
    ragged: bool,
    device_ordinal: i32,
    reuse: &mut screen_journal::InputReuse,
) -> Result<PreparedInput, (u8, String)> {
    let start = Instant::now();
    // Pack corruption is fatal, not a terminal ligand preparation result.
    let packed = def
        .packed
        .as_ref()
        .map(|r| {
            if def.dock.opt_ins.keep_ligand_pdbqt {
                r.load_with_pdbqt().map(|(m, f, p)| (m, f, Some(p)))
            } else {
                r.load().map(|(m, f)| (m, f, None))
            }
        })
        .transpose()
        .map_err(exec_err)?;
    let prepared = PreparedDock::prepare_reusing(
        &def.dock,
        Some(&mut reuse.receptor),
        packed,
        def.pins.as_ref(),
    );
    // A pin mismatch aborts the run; it is never recorded as a task result.
    let result = match prepared {
        Ok(prepared) => Ok(prepared),
        Err(PreparationFailure::Rejected(error)) => Err(error),
        Err(PreparationFailure::Fatal((code, message))) => {
            return Err((code, format!("task {}: {message}", def.id)));
        }
    }
    .and_then(|mut p| {
        p.cfg.device_ordinal = device_ordinal;
        if p.cfg.opt_ins.pose_ranking.is_empirical() {
            p.share_empirical_receptor(&mut reuse.empirical)?;
        }
        let key = p.grid_identity()?;
        let grid_bytes = p.grid_bytes()?;
        let spec = task_spec(index, &p, &key, ragged)?;
        Ok((p, key, grid_bytes, spec))
    });
    Ok((result, start.elapsed().as_secs_f64() * 1000.0))
}

fn prepare_checked(
    index: usize,
    def: &TaskDef,
    ragged: bool,
    device_ordinal: i32,
    reuse: &mut screen_journal::InputReuse,
) -> Result<PreparedInput, (u8, String)> {
    screen_journal::verify_inputs(def, reuse)?;
    let prepared = prepare_one(index, def, ragged, device_ordinal, reuse)?;
    screen_journal::verify_inputs(def, reuse)?;
    Ok(prepared)
}

fn drive(
    cfg: &ScreenArgs,
    tasks: &[TaskDef],
    session: Option<&CudaSession>,
) -> Result<Outcome, (u8, String)> {
    drive_cached(
        cfg,
        TaskView::whole(tasks),
        session,
        &mut WorkerGrids::default(),
    )
}

/// Device-local grid allocations outlive a claimed work window. No grid or
/// context crosses workers. The corresponding bytes are registered with each
/// next window's pipeline before it can admit or launch any work.
#[derive(Default)]
struct WorkerGrids {
    grids: BTreeMap<String, Rc<DockGrid>>,
    resident_grid_bytes: BTreeMap<String, u64>,
    fresh: BTreeSet<String>,
}

fn drive_cached(
    cfg: &ScreenArgs,
    tasks: TaskView<'_>,
    session: Option<&CudaSession>,
    cache: &mut WorkerGrids,
) -> Result<Outcome, (u8, String)> {
    let mut reuse = screen_journal::InputReuse::default();
    reuse.profile = cfg.recovery_profile.clone();
    if let Some(limit) = cfg.verify_overlap {
        return screen_overlap::drive(cfg, tasks, session, cache, reuse, limit);
    }
    if !cfg.prep_prefetch {
        return drive_with_preparer(cfg, tasks, session, cache, None, |index, _| {
            prepare_checked(
                index,
                &tasks[index],
                cfg.ragged_mc,
                cfg.device_ordinal,
                &mut reuse,
            )
            .map(Some)
        });
    }

    // A rendezvous channel bounds the extra producer payload to one task.
    // The producer never owns a CUDA context or a device buffer. Drop the
    // receiver before joining so an early runtime error cannot strand send().
    std::thread::scope(|scope| {
        let (sender, receiver) = sync_channel::<(usize, Result<PreparedInput, (u8, String)>)>(0);
        let worker = scope.spawn(move || {
            for (index, task) in tasks.iter().enumerate() {
                if sender
                    .send((
                        index,
                        prepare_checked(index, task, cfg.ragged_mc, cfg.device_ordinal, &mut reuse),
                    ))
                    .is_err()
                {
                    return;
                }
            }
        });
        let result = drive_with_preparer(cfg, tasks, session, cache, None, |index, block| {
            let next = if block {
                receiver
                    .recv()
                    .map_err(|_| exec_err("preparation worker disconnected"))?
            } else {
                match receiver.try_recv() {
                    Ok(next) => next,
                    Err(TryRecvError::Empty) => return Ok(None),
                    Err(TryRecvError::Disconnected) => {
                        return Err(exec_err("preparation worker disconnected"));
                    }
                }
            };
            if next.0 != index {
                return Err(exec_err(
                    "preparation worker returned an unexpected task ID",
                ));
            }
            next.1.map(Some)
        });
        drop(receiver);
        worker
            .join()
            .map_err(|_| exec_err("preparation worker panicked"))?;
        result
    })
}

enum WriteDb {
    Text(result_db::Shared),
    Dof(result_db::DofShared),
}

struct WriteJob {
    database: Option<(WriteDb, usize, Option<f64>)>,
    parquet: Option<(parquet::Shared, usize, Vec<Option<u64>>)>,
    attempt: TaskAttempt,
    id: String,
    prepared: PreparedDock,
    run: SearchRun,
    cache: Cache,
    grid_nodes: [usize; 3],
    backend: BackendKind,
    ligand_atoms: usize,
    torsions: usize,
    ligand_bucket: String,
    refine_direct: RefineDirectMode,
    refine_selection: Option<RefinementSelection>,
    profile_submitted: Option<Instant>,
    claim_output_dir: bool,
}

struct WriteAck {
    attempt: TaskAttempt,
    record: TaskRecord,
    status: Result<(), Failure>,
    profile: Option<FinishStageTimings>,
    profile_queue: Option<Duration>,
    profile_finished: Option<Instant>,
    profile_output_claim: Option<Duration>,
    profile_db_append: Option<Duration>,
}

fn finish_job(job: WriteJob) -> WorkerReply {
    let WriteJob {
        database,
        parquet,
        attempt,
        id,
        mut prepared,
        run,
        cache,
        grid_nodes,
        backend,
        ligand_atoms,
        torsions,
        ligand_bucket,
        refine_direct,
        refine_selection,
        profile_submitted,
        claim_output_dir,
    } = job;
    if let Some((db, limit, window)) = &database {
        prepared.db_capture = Some(Box::new(crate::dock::DbCapture {
            limit: *limit,
            energy_window: *window,
            pose_store: match db {
                WriteDb::Text(_) => PoseStoreMode::Text,
                WriteDb::Dof(_) => PoseStoreMode::Dof,
            },
            files: Default::default(),
            dof: Default::default(),
        }));
    }
    let profile_queue = profile_submitted.map(|submitted| submitted.elapsed());
    let evals_spent = run.total_evaluations();
    let prepare_ms = prepared.prepare_ms();
    let grid_build_ms = run.charge_build_ms();
    let search_ms = run.search_ms();
    let phase_ms = prepare_ms + grid_build_ms + search_ms;
    let finish_start = Instant::now();
    let mut spend = RefinementSpend {
        profile: profile_submitted.map(|_| FinishStageTimings::default()),
        ..RefinementSpend::default()
    };
    let mut claim_elapsed = None;
    let claim = if claim_output_dir {
        let claim_start = Instant::now();
        let result = fs::create_dir(&prepared.cfg.out_dir)
            .map_err(|error| exec_err(format!("cannot claim task output directory: {error}")));
        claim_elapsed = Some(claim_start.elapsed());
        result
    } else {
        Ok(())
    };
    let finish = || {
        prepared.finish_nodes_with_refinement_spend(
            grid_nodes,
            run,
            cache.as_str(),
            TotalClock::Phases,
            refine_direct,
            refine_selection,
            EnsemblePoses::Omit,
            &mut spend,
        )
    };
    let outcome = claim.and_then(|()| match &parquet {
        Some((preview, ordinal, prior)) => {
            parquet::with_task(preview, &id, *ordinal, prior, finish)
        }
        None => finish(),
    });
    let (record, status) = match outcome {
        Ok(summary) => {
            let refine_direct_ms = summary.refine_direct_ms;
            let total_ms =
                summary.total_ms + claim_elapsed.unwrap_or_default().as_secs_f64() * 1000.0;
            let empirical_ms = summary.empirical_ms;
            let write_ms = (total_ms - phase_ms - refine_direct_ms - empirical_ms).max(0.0);
            let cuda_timings = if backend == BackendKind::Cuda {
                summary.cuda_summary().map(|c| CudaTaskTimings {
                    kernel_ms: c.kernel_ms,
                    htod_ms: c.htod_ms,
                    dtoh_ms: c.dtoh_ms,
                    grid_kernel_ms: c.grid_kernel_ms,
                })
            } else {
                None
            };
            (
                TaskRecord {
                    id,
                    status: "completed",
                    failure_kind: "",
                    message: String::new(),
                    best_score: Some(summary.best_reported_score),
                    modes_written: summary.modes_written,
                    total_evaluations: summary.total_evaluations,
                    evaluations_complete: true,
                    direct_refine_evaluations: summary.direct_refine_evaluations,
                    empirical_evaluations: summary.empirical_evaluations,
                    cache,
                    ligand_atoms: Some(ligand_atoms),
                    torsions: Some(torsions),
                    ligand_bucket,
                    prepare_ms,
                    grid_build_ms,
                    search_ms,
                    write_ms,
                    refine_direct_ms,
                    empirical_ms,
                    cuda_timings,
                    total_ms,
                    attempts: 1,
                },
                Ok(()),
            )
        }
        Err((_, message)) => {
            // Refinement that ran before the failure stays in its own columns;
            // `write_ms` is only the remaining finish time.
            let refine_direct_ms = spend.ms;
            let empirical_ms = spend.empirical_ms;
            let write_ms =
                (finish_start.elapsed().as_secs_f64() * 1000.0 - refine_direct_ms - empirical_ms)
                    .max(0.0);
            let no_pose = message.starts_with("no_valid_pose");
            let cuda_timings = if no_pose && backend == BackendKind::Cuda {
                read_task_cuda_timings(&prepared)
            } else {
                None
            };
            let mut record = TaskRecord::failed(
                &id,
                if no_pose { "no_valid_pose" } else { "write" },
                message,
                cache,
            );
            record.attempts = 1;
            record.total_evaluations = evals_spent;
            record.ligand_atoms = Some(ligand_atoms);
            record.torsions = Some(torsions);
            record.ligand_bucket = ligand_bucket;
            record.prepare_ms = prepare_ms;
            record.grid_build_ms = grid_build_ms;
            record.search_ms = search_ms;
            record.write_ms = write_ms;
            record.direct_refine_evaluations = spend.direct_evaluations;
            record.refine_direct_ms = refine_direct_ms;
            record.empirical_evaluations = spend.empirical_evaluations;
            record.empirical_ms = empirical_ms;
            record.cuda_timings = cuda_timings;
            record.total_ms = phase_ms + refine_direct_ms + empirical_ms + write_ms;
            (
                record,
                Err(if no_pose {
                    Failure::Chemistry
                } else {
                    Failure::Writer
                }),
            )
        }
    };
    // Formatting/refinement failures have no complete artifact set. Like
    // preparation failures they are appended as terminal rows after drain.
    let mut profile_db_append = None;
    if let Some((db, _, _)) = database {
        match db {
            WriteDb::Text(db) if record.has_artifacts() => {
                let files = prepared
                    .db_capture
                    .take()
                    .expect("configured result capture")
                    .files
                    .into_inner()
                    .map_err(|_| exec_err("result capture poisoned"))?;
                let start = profile_submitted.map(|_| Instant::now());
                result_db::append(&db, &record, &files).map_err(exec_err)?;
                profile_db_append = start.map(|t| t.elapsed());
            }
            WriteDb::Dof(db) if record.status == "completed" => {
                let payload = prepared
                    .db_capture
                    .take()
                    .expect("configured result capture")
                    .dof
                    .into_inner()
                    .map_err(|_| exec_err("result capture poisoned"))?;
                let start = profile_submitted.map(|_| Instant::now());
                result_db::append_dof(
                    &db,
                    &record,
                    payload.as_ref(),
                    prepared.cfg.seed,
                    prepared.cfg.backend.as_str(),
                    prepared.cfg.optimizer.as_str(),
                )
                .map_err(exec_err)?;
                profile_db_append = start.map(|t| t.elapsed());
            }
            _ => {}
        }
    }
    Ok(WriteAck {
        attempt,
        record,
        status,
        profile: spend.profile,
        profile_queue,
        profile_finished: profile_submitted.map(|_| Instant::now()),
        profile_output_claim: profile_submitted.and(claim_elapsed),
        profile_db_append,
    })
}

type WorkerReply = Result<WriteAck, (u8, String)>;

/// Keeps the first fatal error and its exit code, and appends a later, distinct
/// diagnostic instead of dropping it.
fn also_failed((code, message): (u8, String), what: &str, later: &str) -> (u8, String) {
    if message.contains(later) {
        (code, message)
    } else {
        (code, format!("{message}; {what} also failed: {later}"))
    }
}

/// Owner-thread helper for sending a job to the bounded output worker.
/// When profiling stages, probes non-blockingly first and measures only the
/// blocking `send` fallback separately from the enclosing `threaded_submit_call`.
fn send_output_job_with<T>(
    job: T,
    submitted: Option<Instant>,
    stage_profile: &mut BTreeMap<&'static str, Duration>,
    try_send: impl FnOnce(T) -> Result<(), TrySendError<T>>,
    send: impl FnOnce(T) -> Result<(), SendError<T>>,
) -> Result<(), SendError<T>> {
    let Some(submitted) = submitted else {
        return send(job);
    };
    let blocked = match try_send(job) {
        Ok(()) => None,
        Err(TrySendError::Full(job)) => {
            let start = Instant::now();
            send(job)?;
            Some(start.elapsed())
        }
        Err(TrySendError::Disconnected(job)) => return Err(SendError(job)),
    };
    if let Some(elapsed) = blocked {
        *stage_profile.entry("threaded_submit_blocked").or_default() += elapsed;
    }
    *stage_profile.entry("threaded_submit_call").or_default() += submitted.elapsed();
    Ok(())
}

fn send_output_job<T>(
    sender: &SyncSender<T>,
    job: T,
    submitted: Option<Instant>,
    stage_profile: &mut BTreeMap<&'static str, Duration>,
) -> Result<(), SendError<T>> {
    send_output_job_with(
        job,
        submitted,
        stage_profile,
        |job| sender.try_send(job),
        |job| sender.send(job),
    )
}

/// Jobs carry only owned CPU data. The one-slot queue bounds waiting output;
/// acknowledgements are bounded by the scheduler's admitted item credits.
struct OutputQueue {
    worker: Option<(SyncSender<WriteJob>, Receiver<WorkerReply>)>,
    outstanding: BTreeMap<TaskId, fd_optim::streaming::AttemptId>,
    inline: VecDeque<WriteAck>,
    stage_profile: BTreeMap<&'static str, Duration>,
}

impl OutputQueue {
    fn new(worker: Option<(SyncSender<WriteJob>, Receiver<WorkerReply>)>) -> Self {
        Self {
            worker,
            outstanding: BTreeMap::new(),
            inline: VecDeque::new(),
            stage_profile: BTreeMap::new(),
        }
    }

    fn len(&self) -> usize {
        self.outstanding.len()
    }

    fn submit(
        &mut self,
        job: WriteJob,
        pipeline: &mut StreamingPipeline,
        records: &mut [Option<TaskRecord>],
        context: (&ScreenArgs, TaskView<'_>),
    ) -> Result<(), (u8, String)> {
        let id = job.attempt.id;
        if self.outstanding.insert(id, job.attempt.attempt).is_some() {
            return Err(exec_err("duplicate output ticket"));
        }
        if let Some((sender, _)) = &self.worker {
            let submitted = job.profile_submitted;
            if send_output_job(sender, job, submitted, &mut self.stage_profile).is_err() {
                // Never handed over, so it must never be acknowledged.
                self.outstanding.remove(&id);
                return Err(self.send_failed(pipeline, records, context));
            }
        } else {
            self.accept_inline(id, finish_job(job), pipeline, records, context)?;
        }
        Ok(())
    }

    fn accept_inline(
        &mut self,
        id: TaskId,
        reply: WorkerReply,
        pipeline: &mut StreamingPipeline,
        records: &mut [Option<TaskRecord>],
        context: (&ScreenArgs, TaskView<'_>),
    ) -> Result<(), (u8, String)> {
        match reply {
            Ok(ack) => {
                self.inline.push_back(ack);
                Ok(())
            }
            Err(error) => {
                self.outstanding.remove(&id);
                // Drain only the completed inline prefix. A poisoned DB must
                // still fail sealing; never acknowledge the failed ticket.
                match self.drain(pipeline, records, context, false) {
                    Ok(_) => Err(error),
                    Err(prefix) => Err(also_failed(error, "prefix commit", &prefix.1)),
                }
            }
        }
    }

    /// A job send fails only once no writer can receive, and a writer queues its
    /// reply before it lets go of the job channel. Commit the queued prefix
    /// without waiting and return the writer's own error.
    fn send_failed(
        &mut self,
        pipeline: &mut StreamingPipeline,
        records: &mut [Option<TaskRecord>],
        context: (&ScreenArgs, TaskView<'_>),
    ) -> (u8, String) {
        let Err(error) = self.drain(pipeline, records, context, false) else {
            return exec_err("output worker disconnected");
        };
        // A failed prefix commit can return before the writer's error is read.
        let unread = self
            .worker
            .as_ref()
            .and_then(|(_, replies)| replies.try_iter().find_map(Result::err));
        match unread {
            Some((_, cause)) => also_failed(error, "output writer", &cause),
            None => error,
        }
    }

    fn drain(
        &mut self,
        pipeline: &mut StreamingPipeline,
        records: &mut [Option<TaskRecord>],
        context: (&ScreenArgs, TaskView<'_>),
        wait: bool,
    ) -> Result<bool, (u8, String)> {
        let mut progressed = false;
        let (cfg, tasks) = context;
        let mut ready = Vec::new();
        while !self.outstanding.is_empty() {
            let ack = if let Some((_, receiver)) = &self.worker {
                if wait && !progressed {
                    context
                        .0
                        .recovery_profile
                        .measure("writer_recv", || receiver.recv())
                        .map_err(|_| exec_err("output worker disconnected"))??
                } else {
                    match receiver.try_recv() {
                        Ok(ack) => ack?,
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => {
                            return Err(exec_err("output worker disconnected"));
                        }
                    }
                }
            } else {
                self.inline
                    .pop_front()
                    .ok_or_else(|| exec_err("missing inline output acknowledgement"))?
            };
            // A later error must not discard the already-ready valid prefix.
            // Never wait for more replies, nor release credits before sync.
            let limit = if cfg.db_requested && cfg.journal.is_some() {
                32
            } else {
                1
            };
            let mut failure = None;
            let more = std::iter::from_fn(|| match &self.worker {
                Some((_, receiver)) => receiver.try_recv().ok(),
                None => self.inline.pop_front().map(Ok),
            });
            for reply in std::iter::once(Ok(ack)).chain(more).take(limit) {
                let ack = match reply {
                    Ok(ack) => ack,
                    Err(err) => {
                        failure = Some(err);
                        break;
                    }
                };
                let index = ack.attempt.id.0 as usize;
                if index >= records.len()
                    || records[index].is_some()
                    || ack.record.id != tasks[index].id
                    || self.outstanding.get(&ack.attempt.id) != Some(&ack.attempt.attempt)
                {
                    failure = Some(exec_err("stale or duplicate output acknowledgement"));
                    break;
                }
                self.outstanding.remove(&ack.attempt.id);
                ready.push(ack);
            }
            if ready.is_empty() {
                return Err(failure.expect("first reply was invalid"));
            }
            let ack_started = ready[0].profile_finished.map(|_| Instant::now());
            let grouped = ready.len() > 1;
            let commit_failed = |error: (u8, String)| match &failure {
                Some(first) => also_failed(first.clone(), "journal commit", &error.1),
                None => error,
            };
            if grouped {
                screen_journal::commit_ready_db(cfg, tasks, &mut ready).map_err(commit_failed)?;
            }
            for ack in ready.drain(..) {
                let index = ack.attempt.id.0 as usize;
                let record = if grouped {
                    ack.record
                } else {
                    screen_journal::commit(cfg, &tasks[index], ack.record, journal_device(cfg))
                        .map_err(commit_failed)?
                };
                pipeline
                    .finish_write(ack.attempt.id, ack.attempt.attempt, ack.status)
                    .map_err(|e| exec_err(format!("streaming pipeline finish_write: {e}")))?;
                if let Some(profile) = ack.profile {
                    for (stage, elapsed) in [
                        ("grid_pose_records", profile.grid_pose_records),
                        ("artifact_format", profile.artifact_format),
                        ("artifact_publish_hash", profile.artifact_publish_hash),
                        ("run_manifest", profile.run_manifest),
                        ("task_output_claim", ack.profile_output_claim),
                        ("result_db_append", ack.profile_db_append),
                        ("output_submit_to_writer_start", ack.profile_queue),
                        (
                            "writer_finish_to_ack",
                            ack.profile_finished
                                .zip(ack_started)
                                .map(|(finish, start)| start.duration_since(finish)),
                        ),
                    ] {
                        if let Some(elapsed) = elapsed {
                            *self.stage_profile.entry(stage).or_default() += elapsed;
                        }
                    }
                }
                records[index] = Some(record);
                progressed = true;
            }
            if let Some(start) = ack_started {
                *self.stage_profile.entry("writer_commit_ack").or_default() += start.elapsed();
            }
            if let Some(err) = failure {
                return Err(err);
            }
        }
        Ok(progressed)
    }
}

fn drive_with_preparer(
    cfg: &ScreenArgs,
    tasks: TaskView<'_>,
    session: Option<&CudaSession>,
    cache: &mut WorkerGrids,
    overlap: Option<screen_overlap::Overlap<'_>>,
    prepare_next: impl FnMut(usize, bool) -> Result<Option<PreparedInput>, (u8, String)>,
) -> Result<Outcome, (u8, String)> {
    if !cfg.output_worker {
        return drive_loop(
            cfg,
            tasks,
            session,
            cache,
            prepare_next,
            &mut OutputQueue::new(None),
            overlap,
        );
    }
    std::thread::scope(|scope| {
        let (jobs_tx, jobs_rx) = sync_channel::<WriteJob>(1);
        let (acks_tx, acks_rx) = channel::<WorkerReply>();
        let jobs_rx = Arc::new(Mutex::new(jobs_rx));
        let workers: Vec<_> = (0..cfg.output_worker_count())
            .map(|_| {
                let jobs_rx = Arc::clone(&jobs_rx);
                let acks_tx = acks_tx.clone();
                scope.spawn(move || loop {
                    // Never hold this lock while finishing a job.
                    let job = jobs_rx.lock().expect("output receiver mutex").recv();
                    let Ok(job) = job else { break };
                    // With two senders, a surviving writer keeps the ACK channel
                    // open even if a sibling panics before acknowledging a job.
                    let reply =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| finish_job(job)))
                            .unwrap_or_else(|_| Err(exec_err("output worker panicked")));
                    let failed = reply.is_err();
                    if acks_tx.send(reply).is_err() || failed {
                        break;
                    }
                })
            })
            .collect();
        drop(jobs_rx);
        drop(acks_tx);
        let mut queue = OutputQueue::new(Some((jobs_tx, acks_rx)));
        let result = drive_loop(
            cfg,
            tasks,
            session,
            cache,
            prepare_next,
            &mut queue,
            overlap,
        );
        // Fatal runtime errors withhold the batch completion marker. Closing
        // endpoints and joining prevents a writer surviving the command.
        drop(queue);
        let mut panicked = false;
        for worker in workers {
            panicked |= worker.join().is_err();
        }
        if panicked {
            return Err(exec_err("output worker panicked"));
        }
        result
    })
}

fn journal_device(cfg: &ScreenArgs) -> Option<i32> {
    (cfg.backend == BackendKind::Cuda).then_some(cfg.device_ordinal)
}

fn commit_record(
    cfg: &ScreenArgs,
    task: &TaskDef,
    slot: &mut Option<TaskRecord>,
    record: TaskRecord,
) -> Result<(), (u8, String)> {
    let device = journal_device(cfg);
    *slot = Some(screen_journal::commit(cfg, task, record, device)?);
    Ok(())
}

/// Count one grid-cache access; only a miss is charged for the grid build.
fn grid_access(stats: &mut Stats, miss: bool, grid: &DockGrid) -> (Cache, GridCharge) {
    if miss {
        stats.grid_cache_misses += 1;
        (Cache::Miss, grid.charge)
    } else {
        stats.grid_cache_hits += 1;
        (Cache::Hit, GridCharge::default())
    }
}

type TicketAck = (TaskId, fd_optim::streaming::AttemptId, Result<(), Failure>);

/// Search results of the dispatched tickets, indexed by ticket position.
/// Failures are committed at once; successes are held for the writer.
struct SearchSink<'a> {
    cfg: &'a ScreenArgs,
    tasks: TaskView<'a>,
    records: &'a mut [Option<TaskRecord>],
    runs: Vec<BTreeMap<usize, (SearchRun, Cache)>>,
    acks: Vec<Vec<TicketAck>>,
}

impl SearchSink<'_> {
    /// `wall_ms` is this task's share of measured wall time, used when it
    /// exceeds the search time the failure reports.
    fn settle(
        &mut self,
        ticket_pos: usize,
        attempt: &TaskAttempt,
        entry: &Live,
        outcome: Result<SearchRun, SearchFailure>,
        (cache, charge): (Cache, GridCharge),
        wall_ms: f64,
    ) -> Result<(), (u8, String)> {
        let index = attempt.id.0 as usize;
        let ack = match outcome {
            Ok(run) => {
                self.runs[ticket_pos].insert(index, (run, cache));
                Ok(())
            }
            Err(failure) => {
                let task = &self.tasks[index];
                let search_ms = failure.search_ms.max(wall_ms);
                let mut record =
                    TaskRecord::failed(&task.id, "search", failure.message.clone(), cache);
                record.attempts = 1;
                record.total_evaluations = failure.total_evaluations;
                record.evaluations_complete = failure.evaluations_complete;
                if !record.evaluations_complete {
                    record
                        .message
                        .push_str(" (reported evaluation count is a lower bound)");
                }
                record.ligand_atoms = Some(entry.ligand_atoms);
                record.torsions = Some(entry.torsions);
                record.ligand_bucket = entry.ligand_bucket.clone();
                record.prepare_ms = entry.prepared.prepare_ms();
                record.grid_build_ms = charge.build_ms;
                record.search_ms = search_ms;
                record.cuda_timings =
                    (self.cfg.backend == BackendKind::Cuda).then_some(CudaTaskTimings {
                        kernel_ms: failure.cuda_kernel_ms,
                        htod_ms: failure.cuda_htod_ms,
                        dtoh_ms: failure.cuda_dtoh_ms,
                        grid_kernel_ms: charge.kernel_ms,
                    });
                record.total_ms =
                    failed_search_total_ms(record.prepare_ms, charge.build_ms, search_ms);
                commit_record(self.cfg, task, &mut self.records[index], record)?;
                Err(Failure::Toolkit)
            }
        };
        self.acks[ticket_pos].push((attempt.id, attempt.attempt, ack));
        Ok(())
    }

    /// Search one task at a time, each with its own workspace reservation.
    #[allow(clippy::too_many_arguments)]
    fn solo<'t>(
        &mut self,
        ticket_pos: usize,
        attempts: impl IntoIterator<Item = &'t TaskAttempt>,
        mut first_of_miss: bool,
        live: &BTreeMap<usize, Live>,
        grid: &DockGrid,
        session: Option<&CudaSession>,
        stats: &mut Stats,
    ) -> Result<(), (u8, String)> {
        for attempt in attempts {
            let entry = &live[&(attempt.id.0 as usize)];
            let (cache, charge) = grid_access(stats, std::mem::take(&mut first_of_miss), grid);
            let budget = self.cfg.device_budget_bytes;
            let ws_budget_bytes = budget.saturating_sub(entry.grid_bytes);
            let search_start = Instant::now();
            let prepared = &entry.prepared;
            let outcome =
                prepared.search_with_device_budget(grid, session, charge, ws_budget_bytes);
            let wall_ms = search_start.elapsed().as_secs_f64() * 1000.0;
            self.settle(
                ticket_pos,
                attempt,
                entry,
                outcome,
                (cache, charge),
                wall_ms,
            )?;
        }
        Ok(())
    }
}

// A reservation only changes scheduler bookkeeping. Release workspace
// leases on success, before the caller removes grids or builds a replacement.
fn reserve_grid_load(
    pipeline: &mut StreamingPipeline,
    device: u32,
    key: &str,
    bytes: u64,
    release_workspaces: impl FnOnce(),
) -> Result<fd_optim::streaming::GridLoad, fd_optim::streaming::PipelineError> {
    let load = pipeline.start_grid_load(device, key, bytes)?;
    release_workspaces();
    Ok(load)
}

fn retry_grid_build(error: &fd_cli::cuda_runtime::GridBuildError, retried: bool) -> bool {
    !retried
        && matches!(error, fd_cli::cuda_runtime::GridBuildError::Device(e)
        if crate::dock::device_allocation_oom(e))
}

// Only for the exact retry of a held load, after active CUDA work drains.
// Release at most the largest idle grid that no prepared task requests and
// only this cache owns. Any ledger disagreement declines the release.
fn release_retry_grid<G>(
    pipeline: &mut StreamingPipeline,
    device: u32,
    grids: &mut BTreeMap<String, Rc<G>>,
    resident: &mut BTreeMap<String, u64>,
    requested: &BTreeSet<&str>,
    (target, target_bytes): (&str, u64),
) -> bool {
    let (usage, _, charged) = pipeline.wave_usage();
    let ledger: u128 = resident.values().map(|&bytes| u128::from(bytes)).sum();
    if usage.pending_loads != 1
        || charged != ledger + u128::from(target_bytes)
        || !grids.keys().eq(resident.keys())
    {
        return false;
    }
    let Some(victim) = grids
        .iter()
        .filter(|(key, grid)| {
            key.as_str() != target
                && !requested.contains(key.as_str())
                && Rc::strong_count(grid) == 1
        })
        .max_by_key(|(key, _)| resident[*key])
        .map(|(key, _)| key.clone())
    else {
        return false;
    };
    if pipeline.invalidate_grid(device, &victim).is_err() {
        return false;
    }
    grids.remove(&victim);
    resident.remove(&victim);
    true
}

fn release_dispatch_grids(
    resident: &mut BTreeMap<String, u64>,
    evicted: &[String],
    budget: u64,
) -> u64 {
    for key in evicted {
        resident.remove(key);
    }
    budget.saturating_sub(resident.values().sum())
}

type DeferredGrid = (usize, (usize, fd_optim::streaming::GridLoad));

fn retire_before_dispatch(
    pipeline: &StreamingPipeline,
    index: usize,
    retry: &Option<DeferredGrid>,
) -> bool {
    // Declaring the grid size may settle the representative for capacity
    // while smaller tasks still need the load. Keep its prepared receptor
    // until the token is resolved, even if the task itself is terminal.
    pipeline.ledger().terminal(TaskId(index as u64)).is_some()
        && retry.as_ref().is_none_or(|(_, (held, _))| *held != index)
}

// Continuous tickets contain one task each. Completed observations stay in
// `live` until the writer takes ownership, but are not future admissions.
fn resident_queue_drained(live: usize, active: usize, observed: usize) -> bool {
    live.checked_sub(active) == Some(observed)
}

fn can_dispatch_resident(active: usize, deferred: bool, limit: usize) -> bool {
    !deferred && active < limit
}

// A completed chunk need not release a workspace. Only retry after a slot
// retires, preserving the original executing ticket, grid and output credit.
fn take_oom_retry<T>(deferred: &mut Option<(usize, T)>, active: usize) -> Option<T> {
    if active < deferred.as_ref()?.0 {
        deferred.take().map(|(_, ticket)| ticket)
    } else {
        None
    }
}

// A settled search still holds its pipeline slot, grid and output credit until
// durable observe. Only the active CUDA slot is free. Extra admissions must fit
// the staging slots and leave room for verification after writer backpressure.
fn refill_window(wave: usize, slots: usize, limit: usize, settled: usize, writing: usize) -> usize {
    let spare = slots.saturating_sub(wave);
    let available = limit.saturating_sub(writing).saturating_sub(wave + 1);
    wave + settled.min(spare).min(available)
}

fn wait_for_resident_chunk(
    has_pending: bool,
    at_capacity: bool,
    can_admit_more: bool,
    deferred_launch: bool,
    progress: bool,
) -> bool {
    // An available slot is not proof that the non-blocking preparer
    // delivered anything. Block on one GPU completion rather than spin.
    has_pending && (!progress || at_capacity || !can_admit_more || deferred_launch)
}

fn drive_loop(
    cfg: &ScreenArgs,
    tasks: TaskView<'_>,
    session: Option<&CudaSession>,
    cache: &mut WorkerGrids,
    mut prepare_next: impl FnMut(usize, bool) -> Result<Option<PreparedInput>, (u8, String)>,
    writer: &mut OutputQueue,
    overlap: Option<screen_overlap::Overlap<'_>>,
) -> Result<Outcome, (u8, String)> {
    let count = tasks.len();
    // Overlapped permits and the search wave share `max_inflight`.
    let wave_items = cfg.max_inflight - overlap.as_ref().map_or(0, |o| o.limit());
    // Without overlap, outputs keep their own budget beside the host's. With
    // it, one budget covers both pools and the worker's scratch.
    let (host_bytes, output_bytes) = match &overlap {
        Some(_) => {
            let split = screen_overlap::partition(cfg, tasks.iter())?;
            (split.host_bytes, split.output_bytes)
        }
        None => (cfg.host_budget_bytes, cfg.host_budget_bytes),
    };
    let device = u32::try_from(cfg.device_ordinal).unwrap_or(0);
    let observe_host_peak = |stats: &mut Stats, pipeline: &StreamingPipeline| {
        if cfg.profile_stages {
            stats.managed_host_charge_peak_bytes = stats
                .managed_host_charge_peak_bytes
                .max(pipeline.resources().host_bytes);
        }
    };
    let continuous_mode = cfg.backend == BackendKind::Cuda
        && cfg.resident_mc
        && !cfg.ragged_mc
        && !matches!(cfg.trial, crate::dock::ResidentTrial::Standard);
    let config = PipelineConfig {
        target_batch: if continuous_mode { 1 } else { cfg.max_inflight },
        max_wait: 0,
        host_items: cfg.max_inflight,
        host_bytes,
        staging_bytes: cfg.host_budget_bytes / 4,
        output_items: cfg.max_inflight,
        output_bytes,
        alignment: 64,
        seed: cfg.seed,
    };
    let mut resident_pool = crate::dock::ResidentPool {
        profile: cfg.profile_stages,
        enabled: cfg.reuse_workspaces,
        dynamic: cfg.dynamic_slots,
        stream_limit: cfg.resident_streams,
        trial: cfg.trial,
        ..Default::default()
    };
    let max_active_slots = wave_items.clamp(1, resident_pool.stream_width());
    let device_slots = if cfg.backend == BackendKind::Cuda && cfg.resident_mc && !cfg.ragged_mc {
        cfg.max_inflight.clamp(1, resident_pool.staging_limit())
    } else {
        1
    };
    let mut pipeline = StreamingPipeline::new(
        config,
        vec![DeviceCapacity {
            ordinal: device,
            slots: device_slots,
            bytes: cfg.device_budget_bytes,
            grid_entries: cfg.grid_cache_entries,
        }],
        (0..count as u64).map(TaskId),
    )
    .map_err(|e| exec_err(format!("cannot start the streaming pipeline: {e}")))?;

    let pipe_err = |what: &str, e: fd_optim::streaming::PipelineError| {
        exec_err(format!("streaming pipeline {what}: {e}"))
    };
    if cfg.profile_stages {
        pipeline
            .enable_ready_wait()
            .map_err(|e| pipe_err("profile ready wait", e))?;
    }
    let mut pending: VecDeque<usize> = (0..count).collect();
    let mut deferred: Option<PreparedInput> = None;
    let mut live: BTreeMap<usize, Live> = BTreeMap::new();
    let WorkerGrids {
        grids,
        resident_grid_bytes,
        fresh,
    } = cache;
    for (key, &bytes) in resident_grid_bytes.iter() {
        let load = pipeline
            .start_grid_load(device, key, bytes)
            .map_err(|e| pipe_err("reserve cached grid", e))?;
        if !load.evicted_grids().is_empty() {
            return Err(exec_err("retained worker grids exceed the device budget"));
        }
        pipeline
            .finish_grid_load(load, Ok(()), 0)
            .map_err(|e| pipe_err("restore cached grid", e))?;
    }
    let mut grid_errors: BTreeMap<String, String> = BTreeMap::new();
    let mut records: Vec<Option<TaskRecord>> = (0..count).map(|_| None).collect();
    let mut stats = Stats::default();
    let mut now = 0_u64;
    let mut closed = false;
    let mut idle_rounds = 0;
    struct ActiveContinuousTicket {
        ticket: fd_optim::streaming::BatchTicket,
        grid: Rc<DockGrid>,
        miss: bool,
    }
    struct CompletedContinuous {
        ticket: fd_optim::streaming::BatchTicket,
        grid: Rc<DockGrid>,
        attempt: TaskAttempt,
        run: SearchRun,
        cache: Cache,
    }
    let mut continuous_tickets: BTreeMap<usize, ActiveContinuousTicket> = BTreeMap::new();
    let mut deferred_launch: Option<(usize, ActiveContinuousTicket)> = None;
    // Keep the scheduler's load token until all active workspaces retire.
    let mut deferred_grid: Option<DeferredGrid> = None;
    let mut completed_observe: Vec<CompletedContinuous> = Vec::new();
    // Declared before `overlap` so `overlap` stops first, then `continuous`
    // drains every active CUDA stream before `continuous_tickets`, `grids` and
    // `session` are dropped.
    let mut continuous =
        continuous_mode.then(|| crate::dock::ContinuousResident::new(max_active_slots));
    let db_wave = cfg.db_requested && cfg.journal.is_some();
    let refill = cfg.refill_before_observe && continuous_mode && db_wave && overlap.is_some();
    let admission_window = |settled, writing| {
        if refill {
            refill_window(wave_items, device_slots, cfg.max_inflight, settled, writing)
        } else {
            wave_items
        }
    };
    // Declared last so it drops first: any error return stops the worker before
    // the pipeline and workspaces are torn down.
    let mut overlap = overlap;

    loop {
        let mut progress = writer.drain(&mut pipeline, &mut records, (cfg, tasks), false)?;
        stats.waves.observe(cfg, &pipeline, &resident_pool, false);

        // A. Admit and prepare tasks while credits remain. At most
        // `max_inflight` prepared payloads are ever held.
        while let Some(&index) = pending.front() {
            let credit = live.len() + writer.len() < cfg.max_inflight;
            if let Some(overlap) = overlap.as_mut() {
                // A permitted task already holds its credit.
                let permitted = overlap.issued() > index;
                if live.len() >= admission_window(completed_observe.len(), writer.len())
                    || !(permitted || credit)
                {
                    break;
                }
                if !permitted {
                    overlap.permit();
                }
            } else {
                if !credit {
                    break;
                }
                // Do not wait for the next preparation when admitted work can
                // already make progress. Keep the same manifest/task order.
                cfg.recovery_profile.measure("admission_intent", || {
                    screen_journal::intent(cfg, &tasks[index])
                })?;
            }
            let prepared = match deferred.take() {
                Some(prepared) => prepared,
                None => {
                    let next = match overlap.as_mut() {
                        Some(overlap) => cfg
                            .recovery_profile
                            .measure("verify_overlap_wait", || overlap.verified(index))
                            .and_then(|()| prepare_next(index, live.is_empty())),
                        None => prepare_next(index, live.is_empty()),
                    };
                    match next {
                        Ok(Some(prepared)) => prepared,
                        Ok(None) => break,
                        Err(error) => {
                            if let Some(overlap) = overlap.as_mut() {
                                overlap.stop();
                                // Searched tasks may still await their commit.
                                while writer.len() > 0 {
                                    if let Err(later) = writer.drain(
                                        &mut pipeline,
                                        &mut records,
                                        (cfg, tasks),
                                        true,
                                    ) {
                                        return Err(also_failed(error, "output writer", &later.1));
                                    }
                                }
                            }
                            return Err(error);
                        }
                    }
                }
            };
            pending.pop_front();
            let progress_before = progress;
            progress = true;
            let def = &tasks[index];
            let (prepared, prep_elapsed_ms) = prepared;
            match prepared {
                Err((code, message)) => {
                    if let Err(error) = pipeline.admit(placeholder_spec(index)) {
                        if pipeline.ledger().terminal(TaskId(index as u64)).is_none() {
                            // Host-credit backpressure: retry once the writer
                            // releases credits instead of aborting the batch.
                            stats.prep_backpressure_deferrals += 1;
                            deferred = Some((Err((code, message)), prep_elapsed_ms));
                            pending.push_front(index);
                            progress = progress_before;
                            break;
                        }
                        return Err(pipe_err("admit", error));
                    }
                    observe_host_peak(&mut stats, &pipeline);
                    pipeline
                        .finish_preparation(TaskId(index as u64), Err(Failure::Chemistry), now)
                        .map_err(|e| pipe_err("finish_preparation", e))?;
                    let mut record =
                        TaskRecord::failed(&def.id, "preparation", message, Cache::None);
                    record.prepare_ms = prep_elapsed_ms;
                    record.total_ms = prep_elapsed_ms;
                    commit_record(cfg, &tasks[index], &mut records[index], record)?;
                }
                Ok((mut prepared, key, grid_bytes, spec)) => {
                    let ligand_atoms = prepared.ligand_atom_count();
                    let torsions = prepared.torsion_count();
                    let ligand_bucket = ligand_bucket_name(ligand_atoms, torsions);
                    let prepare_ms = prepared.prepare_ms();
                    let mut pending_spec = Some(spec);
                    match pipeline.admit_pending(&mut pending_spec) {
                        Ok(()) => {
                            observe_host_peak(&mut stats, &pipeline);
                            if cfg.profile_stages {
                                prepared.enable_stage_profile();
                            }
                            pipeline
                                .finish_preparation(TaskId(index as u64), Ok(()), now)
                                .map_err(|e| pipe_err("finish_preparation", e))?;
                            live.insert(
                                index,
                                Live {
                                    prepared,
                                    key,
                                    grid_bytes,
                                    ligand_atoms,
                                    torsions,
                                    ligand_bucket,
                                },
                            );
                        }
                        Err(error) => {
                            if pipeline.ledger().terminal(TaskId(index as u64)).is_some() {
                                let message = grid_errors
                                    .get(&key)
                                    .cloned()
                                    .unwrap_or_else(|| format!("rejected at admission: {error}"));
                                let mut record =
                                    TaskRecord::failed(&def.id, "admission", message, Cache::None);
                                record.ligand_atoms = Some(ligand_atoms);
                                record.torsions = Some(torsions);
                                record.ligand_bucket = ligand_bucket;
                                record.prepare_ms = prepare_ms;
                                record.total_ms = prepare_ms;
                                commit_record(cfg, &tasks[index], &mut records[index], record)?;
                            } else {
                                let spec = pending_spec.expect("failed admission retains task");
                                deferred =
                                    Some((Ok((prepared, key, grid_bytes, spec)), prep_elapsed_ms));
                                pending.push_front(index);
                                progress = progress_before;
                                break;
                            }
                        }
                    }
                }
            }
            stats.waves.observe(cfg, &pipeline, &resident_pool, false);
            // In continuous resident mode, dispatch and launch each admitted
            // task immediately so the GPU executes task 0 while task 1 prepares.
            if continuous_mode && progress {
                break;
            }
        }

        // Issue permits before the search, so verification overlaps it.
        if let Some(overlap) = overlap.as_mut() {
            while deferred.is_none() && overlap.issued() < count {
                // `pending` is the in-order suffix of the tasks.
                let held = overlap.issued().saturating_sub(count - pending.len());
                if held >= overlap.limit() {
                    break;
                }
                if live.len() + writer.len() + held < cfg.max_inflight {
                    overlap.permit();
                } else if writer.len() > 0 && continuous.as_ref().is_none_or(|c| c.is_empty()) {
                    // No permit can be issued during the search, so wait for
                    // pending outputs to sync and return their credits.
                    progress |= writer.drain(&mut pipeline, &mut records, (cfg, tasks), true)?;
                } else {
                    break;
                }
            }
        }

        // B. Retire tasks the pipeline settled on its own (grid failures, capacity).
        let settled: Vec<usize> = live
            .keys()
            .copied()
            .filter(|&i| retire_before_dispatch(&pipeline, i, &deferred_grid))
            .collect();
        for index in settled {
            let entry = live.remove(&index).expect("live task");
            progress = true;
            if records[index].is_none() {
                let status = pipeline.ledger().terminal(TaskId(index as u64));
                let (_, kind) = status.map_or(("failed", "unknown"), failure_for);
                let message = grid_errors
                    .get(&entry.key)
                    .cloned()
                    .unwrap_or_else(|| format!("settled by the pipeline as {kind}"));
                let mut record =
                    TaskRecord::failed(&tasks[index].id, "receptor-grid", message, Cache::None);
                record.ligand_atoms = Some(entry.ligand_atoms);
                record.torsions = Some(entry.torsions);
                record.ligand_bucket = entry.ligand_bucket;
                record.prepare_ms = entry.prepared.prepare_ms();
                record.total_ms = record.prepare_ms;
                if matches!(status, Some(TerminalStatus::Cancelled)) {
                    record.status = "cancelled";
                    record.failure_kind = "cancelled";
                }
                commit_record(cfg, &tasks[index], &mut records[index], record)?;
            }
        }

        // C. Continuous resident slot refill or legacy batch-wave dispatch.
        if let Some(cont) = continuous.as_mut() {
            let mut total_ws_budget_bytes =
                release_dispatch_grids(resident_grid_bytes, &[], cfg.device_budget_bytes);

            let settle_continuous = |res: crate::dock::ContinuousTaskResult,
                                     continuous_tickets: &mut BTreeMap<
                usize,
                ActiveContinuousTicket,
            >,
                                     completed_observe: &mut Vec<CompletedContinuous>,
                                     live: &mut BTreeMap<usize, Live>,
                                     pipeline: &mut StreamingPipeline,
                                     records: &mut [Option<TaskRecord>],
                                     stats: &mut Stats|
             -> Result<(), (u8, String)> {
                let active_ticket =
                    continuous_tickets.remove(&res.task_index).ok_or_else(|| {
                        exec_err("missing active ticket for continuous resident task")
                    })?;
                let attempt = active_ticket.ticket.tasks[0];
                let (cache, charge) = grid_access(stats, active_ticket.miss, &active_ticket.grid);
                match res.outcome {
                    Ok(run) => {
                        stats.packed_tasks += 1;
                        completed_observe.push(CompletedContinuous {
                            ticket: active_ticket.ticket,
                            grid: active_ticket.grid,
                            attempt,
                            run,
                            cache,
                        });
                    }
                    Err(failure) => {
                        let task = &tasks[res.task_index];
                        let entry = live.remove(&res.task_index).ok_or_else(|| {
                            exec_err("missing live payload for failed continuous task")
                        })?;
                        let search_ms = failure.search_ms;
                        let mut record =
                            TaskRecord::failed(&task.id, "search", failure.message.clone(), cache);
                        record.attempts = 1;
                        record.total_evaluations = failure.total_evaluations;
                        record.evaluations_complete = failure.evaluations_complete;
                        if !record.evaluations_complete {
                            record
                                .message
                                .push_str(" (reported evaluation count is a lower bound)");
                        }
                        record.ligand_atoms = Some(entry.ligand_atoms);
                        record.torsions = Some(entry.torsions);
                        record.ligand_bucket = entry.ligand_bucket;
                        record.prepare_ms = entry.prepared.prepare_ms();
                        record.grid_build_ms = charge.build_ms;
                        record.search_ms = search_ms;
                        record.cuda_timings =
                            (cfg.backend == BackendKind::Cuda).then_some(CudaTaskTimings {
                                kernel_ms: failure.cuda_kernel_ms,
                                htod_ms: failure.cuda_htod_ms,
                                dtoh_ms: failure.cuda_dtoh_ms,
                                grid_kernel_ms: charge.kernel_ms,
                            });
                        record.total_ms =
                            failed_search_total_ms(record.prepare_ms, charge.build_ms, search_ms);
                        commit_record(cfg, task, &mut records[res.task_index], record)?;
                        let _ = pipeline
                            .complete_batch(
                                active_ticket.ticket.id,
                                BatchOutcome::Finished(vec![(
                                    attempt.id,
                                    attempt.attempt,
                                    Err(Failure::Toolkit),
                                )]),
                            )
                            .map_err(|e| pipe_err("complete_batch", e))?;
                    }
                }
                Ok(())
            };

            let flush_completed = |completed_observe: &mut Vec<CompletedContinuous>,
                                   live: &mut BTreeMap<usize, Live>,
                                   pipeline: &mut StreamingPipeline,
                                   writer: &mut OutputQueue,
                                   records: &mut [Option<TaskRecord>],
                                   stats: &mut Stats|
             -> Result<bool, (u8, String)> {
                if completed_observe.is_empty() {
                    return Ok(false);
                }
                if db_wave {
                    screen_journal::observe(
                        cfg,
                        completed_observe.iter().map(|item| {
                            (
                                &tasks[item.attempt.id.0 as usize],
                                item.run.total_evaluations(),
                            )
                        }),
                    )?;
                }
                for item in completed_observe.drain(..) {
                    let index = item.attempt.id.0 as usize;
                    if cfg.profile_stages {
                        if let Some(elapsed) = live[&index].prepared.resident_candidate_time() {
                            *stats
                                .stage_profile
                                .entry("resident_candidate_selection")
                                .or_default() += elapsed;
                        }
                    }
                    let writes = pipeline
                        .complete_batch(
                            item.ticket.id,
                            BatchOutcome::Finished(vec![(
                                item.attempt.id,
                                item.attempt.attempt,
                                Ok(()),
                            )]),
                        )
                        .map_err(|e| pipe_err("complete_batch", e))?;
                    if let Some(attempt) = writes.into_iter().next() {
                        let idx = attempt.id.0 as usize;
                        let entry = live.remove(&idx).ok_or_else(|| {
                            exec_err("missing prepared payload for continuous output ticket")
                        })?;
                        if !db_wave {
                            screen_journal::observe(
                                cfg,
                                std::iter::once((&tasks[idx], item.run.total_evaluations())),
                            )?;
                        }
                        let prior = screen_journal::prior_attempts(cfg, &tasks[idx])?;
                        let job = WriteJob {
                            database: if let Some(db) = cfg.result_db.as_ref() {
                                Some((
                                    WriteDb::Text(Arc::clone(db)),
                                    cfg.store_modes.unwrap_or(usize::MAX),
                                    cfg.store_energy_window,
                                ))
                            } else {
                                cfg.result_db_dof.as_ref().map(|db| {
                                    (
                                        WriteDb::Dof(Arc::clone(db)),
                                        cfg.store_modes.unwrap_or(usize::MAX),
                                        cfg.store_energy_window,
                                    )
                                })
                            },
                            parquet: cfg
                                .parquet_preview
                                .as_ref()
                                .map(|preview| (Arc::clone(preview), tasks[idx].ordinal, prior)),
                            attempt,
                            id: tasks[idx].id.clone(),
                            prepared: entry.prepared,
                            run: item.run,
                            cache: item.cache,
                            grid_nodes: item.grid.nodes(),
                            backend: cfg.backend,
                            ligand_atoms: entry.ligand_atoms,
                            torsions: entry.torsions,
                            ligand_bucket: entry.ligand_bucket,
                            refine_direct: cfg.refine_direct,
                            refine_selection: cfg.refine_selection,
                            profile_submitted: cfg.profile_stages.then(Instant::now),
                            claim_output_dir: cfg.parallel_output,
                        };
                        writer.submit(job, pipeline, records, (cfg, tasks))?;
                    }
                }
                writer.drain(pipeline, records, (cfg, tasks), false)
            };

            let try_admit = |item: ActiveContinuousTicket,
                             total_ws_budget_bytes: u64,
                             cont: &mut crate::dock::ContinuousResident,
                             continuous_tickets: &mut BTreeMap<usize, ActiveContinuousTicket>,
                             deferred_launch: &mut Option<(usize, ActiveContinuousTicket)>,
                             completed_observe: &mut Vec<CompletedContinuous>,
                             live: &mut BTreeMap<usize, Live>,
                             pipeline: &mut StreamingPipeline,
                             records: &mut [Option<TaskRecord>],
                             stats: &mut Stats,
                             resident_pool: &mut crate::dock::ResidentPool|
             -> Result<(), (u8, String)> {
                let attempt = item.ticket.tasks[0];
                let index = attempt.id.0 as usize;
                let entry = &live[&index];
                let gpu_grid = item.grid.gpu_grid().expect("cuda screen has gpu grid");
                let first_charge = if item.miss {
                    item.grid.charge
                } else {
                    GridCharge::default()
                };
                let group_budget_bytes = cfg.device_budget_bytes.saturating_sub(entry.grid_bytes);
                match cont.admit_task(
                    index,
                    &entry.prepared,
                    gpu_grid,
                    first_charge,
                    group_budget_bytes,
                    total_ws_budget_bytes,
                    resident_pool,
                ) {
                    crate::dock::ContinuousAdmit::Launched => {
                        stats.packed_launches += 1;
                        stats.workspace_reuses += std::mem::take(&mut resident_pool.hits);
                        stats.workspace_oom_splits +=
                            std::mem::take(&mut resident_pool.workspace_oom_splits);
                        stats.peak_pending = stats.peak_pending.max(resident_pool.peak_pending);
                        stats.peak_workspace_bytes = stats
                            .peak_workspace_bytes
                            .max(resident_pool.peak_workspace_bytes);
                        stats.ready_bypasses += std::mem::take(&mut resident_pool.bypasses);
                        continuous_tickets.insert(index, item);
                    }
                    crate::dock::ContinuousAdmit::DeferredOom => {
                        stats.workspace_oom_splits +=
                            std::mem::take(&mut resident_pool.workspace_oom_splits);
                        debug_assert!(deferred_launch.is_none() && cont.active_len() > 0);
                        *deferred_launch = Some((cont.active_len(), item));
                    }
                    crate::dock::ContinuousAdmit::Failed(failure) => {
                        continuous_tickets.insert(index, item);
                        settle_continuous(
                            crate::dock::ContinuousTaskResult {
                                task_index: index,
                                outcome: Err(failure),
                            },
                            continuous_tickets,
                            completed_observe,
                            live,
                            pipeline,
                            records,
                            stats,
                        )?;
                    }
                }
                Ok(())
            };

            // No new dispatch while a ticket waits for memory.
            if let Some(item) = take_oom_retry(&mut deferred_launch, cont.active_len()) {
                try_admit(
                    item,
                    total_ws_budget_bytes,
                    cont,
                    &mut continuous_tickets,
                    &mut deferred_launch,
                    &mut completed_observe,
                    &mut live,
                    &mut pipeline,
                    &mut records,
                    &mut stats,
                    &mut resident_pool,
                )?;
                progress = true;
            }

            // Dispatch any ready 1-task tickets and launch Round 0 immediately.
            while can_dispatch_resident(
                cont.active_len(),
                deferred_launch.is_some() || deferred_grid.is_some(),
                max_active_slots,
            ) {
                let Some(ticket) = pipeline
                    .dispatch(now)
                    .map_err(|e| pipe_err("dispatch", e))?
                else {
                    break;
                };
                observe_host_peak(&mut stats, &pipeline);
                progress = true;
                now += 1;
                stats.batches += 1;
                stats.max_batch_tasks = stats.max_batch_tasks.max(ticket.tasks.len());
                stats.grid_evictions += ticket.evicted_grids.len();
                if !ticket.evicted_grids.is_empty() {
                    cont.flush_pending_drop(&mut resident_pool);
                    resident_pool.clear_idle("resident_drop_eviction");
                    for key in &ticket.evicted_grids {
                        grids.remove(key);
                        fresh.remove(key);
                    }
                    // Dispatch can make room for this very ticket by evicting grids.
                    total_ws_budget_bytes = release_dispatch_grids(
                        resident_grid_bytes,
                        &ticket.evicted_grids,
                        cfg.device_budget_bytes,
                    );
                }
                let grid = grids.get(&ticket.grid_key).cloned().ok_or_else(|| {
                    exec_err("pipeline dispatched a batch whose grid is not resident")
                })?;
                let miss = fresh.remove(&ticket.grid_key);
                let item = ActiveContinuousTicket { ticket, grid, miss };
                try_admit(
                    item,
                    total_ws_budget_bytes,
                    cont,
                    &mut continuous_tickets,
                    &mut deferred_launch,
                    &mut completed_observe,
                    &mut live,
                    &mut pipeline,
                    &mut records,
                    &mut stats,
                    &mut resident_pool,
                )?;
            }

            let no_more_refill = pending.is_empty()
                && deferred.is_none()
                && deferred_launch.is_none()
                && resident_queue_drained(
                    live.len(),
                    continuous_tickets.len(),
                    completed_observe.len(),
                );
            // Non-blocking advance of any chunks already finished on the GPU.
            let done_ready = cont.poll_ready(
                |idx| &live[&idx].prepared,
                |idx| {
                    continuous_tickets[&idx]
                        .grid
                        .gpu_grid()
                        .expect("cuda screen has gpu grid")
                },
                total_ws_budget_bytes,
                no_more_refill,
                &mut resident_pool,
            );
            for done in done_ready {
                progress = true;
                settle_continuous(
                    done,
                    &mut continuous_tickets,
                    &mut completed_observe,
                    &mut live,
                    &mut pipeline,
                    &mut records,
                    &mut stats,
                )?;
            }
            stats.peak_pending = stats.peak_pending.max(resident_pool.peak_pending);
            stats.peak_workspace_bytes = stats
                .peak_workspace_bytes
                .max(resident_pool.peak_workspace_bytes);
            stats.ready_bypasses += std::mem::take(&mut resident_pool.bypasses);

            let observe_batch = 8.min(wave_items.max(1));
            let should_flush = !completed_observe.is_empty()
                && (!db_wave
                    || completed_observe.len() >= observe_batch
                    || no_more_refill
                    || cont.is_empty());
            if should_flush {
                progress |= flush_completed(
                    &mut completed_observe,
                    &mut live,
                    &mut pipeline,
                    writer,
                    &mut records,
                    &mut stats,
                )?;
            }

            let can_admit_more = !pending.is_empty()
                && deferred.is_none()
                && live.len() < admission_window(completed_observe.len(), writer.len())
                && (live.len() + writer.len() < cfg.max_inflight
                    || overlap
                        .as_ref()
                        .is_some_and(|o| pending.front().is_some_and(|&idx| o.issued() > idx)));
            let retry_ready = deferred_launch
                .as_ref()
                .is_some_and(|(watermark, _)| cont.active_len() < *watermark);
            let need_wait = !retry_ready
                && wait_for_resident_chunk(
                    cont.has_pending(),
                    cont.active_len() >= max_active_slots,
                    can_admit_more,
                    deferred_launch.is_some() || deferred_grid.is_some(),
                    progress,
                );
            if need_wait {
                progress = true;
                if let Some(done) = cont.wait_one(
                    |idx| &live[&idx].prepared,
                    |idx| {
                        continuous_tickets[&idx]
                            .grid
                            .gpu_grid()
                            .expect("cuda screen has gpu grid")
                    },
                    total_ws_budget_bytes,
                    no_more_refill,
                    &mut resident_pool,
                ) {
                    settle_continuous(
                        done,
                        &mut continuous_tickets,
                        &mut completed_observe,
                        &mut live,
                        &mut pipeline,
                        &mut records,
                        &mut stats,
                    )?;
                }
                stats.peak_pending = stats.peak_pending.max(resident_pool.peak_pending);
                stats.peak_workspace_bytes = stats
                    .peak_workspace_bytes
                    .max(resident_pool.peak_workspace_bytes);
                stats.ready_bypasses += std::mem::take(&mut resident_pool.bypasses);
                let flush_after = !completed_observe.is_empty()
                    && (!db_wave
                        || completed_observe.len() >= observe_batch
                        || no_more_refill
                        || cont.is_empty());
                if flush_after {
                    progress |= flush_completed(
                        &mut completed_observe,
                        &mut live,
                        &mut pipeline,
                        writer,
                        &mut records,
                        &mut stats,
                    )?;
                }
            }
            stats.waves.observe(cfg, &pipeline, &resident_pool, false);
        } else {
            // Drain all ready batches before any grid is loaded, so a load
            // never evicts a grid that a ready task is about to use. Loop until no
            // dispatchable batch remains (serial slots=1 paths also drain all
            // remaining ready batches on a resident grid before Step D).
            loop {
                let mut ready_tickets = Vec::new();
                while let Some(ticket) = (if cfg.ragged_mc || cfg.auto_ragged {
                    pipeline.dispatch_mixed_shapes(now)
                } else {
                    pipeline.dispatch(now)
                })
                .map_err(|e| pipe_err("dispatch", e))?
                {
                    observe_host_peak(&mut stats, &pipeline);
                    progress = true;
                    now += 1;
                    stats.batches += 1;
                    stats.max_batch_tasks = stats.max_batch_tasks.max(ticket.tasks.len());
                    stats.grid_evictions += ticket.evicted_grids.len();
                    if !ticket.evicted_grids.is_empty() {
                        resident_pool.clear_idle("resident_drop_eviction");
                    }
                    for key in &ticket.evicted_grids {
                        grids.remove(key);
                        resident_grid_bytes.remove(key);
                        fresh.remove(key);
                    }
                    ready_tickets.push(ticket);
                }

                stats.waves.observe(cfg, &pipeline, &resident_pool, false);
                if ready_tickets.is_empty() {
                    break;
                }
                let mut ticket_grids: Vec<Rc<DockGrid>> = Vec::with_capacity(ready_tickets.len());
                let mut ticket_misses: Vec<bool> = Vec::with_capacity(ready_tickets.len());
                for ticket in &ready_tickets {
                    let grid = grids.get(&ticket.grid_key).cloned().ok_or_else(|| {
                        exec_err("pipeline dispatched a batch whose grid is not resident")
                    })?;
                    ticket_grids.push(grid);
                    ticket_misses.push(fresh.remove(&ticket.grid_key));
                }

                let mut sink = SearchSink {
                    cfg,
                    tasks,
                    records: &mut records,
                    runs: ready_tickets.iter().map(|_| BTreeMap::new()).collect(),
                    acks: ready_tickets
                        .iter()
                        .map(|t| Vec::with_capacity(t.tasks.len()))
                        .collect(),
                };

                if cfg.backend == BackendKind::Cuda && cfg.resident_mc && !cfg.ragged_mc {
                    struct TicketGroupMeta<'a> {
                        ticket_pos: usize,
                        attempts: Vec<&'a TaskAttempt>,
                        first_miss: bool,
                    }
                    let mut group_metas: Vec<TicketGroupMeta<'_>> = Vec::new();
                    for (ticket_pos, ticket) in ready_tickets.iter().enumerate() {
                        let mut first_of_miss = ticket_misses[ticket_pos];
                        let mut grouped_order: Vec<HomogeneousBatchKey> = Vec::new();
                        let mut groups: BTreeMap<HomogeneousBatchKey, Vec<&TaskAttempt>> =
                            BTreeMap::new();
                        for attempt in &ticket.tasks {
                            let index = attempt.id.0 as usize;
                            let key = live[&index].prepared.homogeneous_batch_key();
                            if !groups.contains_key(&key) {
                                grouped_order.push(key.clone());
                            }
                            groups.entry(key).or_default().push(attempt);
                        }
                        for key in grouped_order {
                            let attempts = groups.remove(&key).expect("group key present");
                            let first_miss = std::mem::take(&mut first_of_miss);
                            group_metas.push(TicketGroupMeta {
                                ticket_pos,
                                attempts,
                                first_miss,
                            });
                        }
                    }

                    let use_concurrent_wave =
                        !matches!(cfg.trial, crate::dock::ResidentTrial::Standard)
                            || group_metas.len() >= 2
                            || group_metas.iter().any(|g| g.attempts.len() >= 2);
                    if use_concurrent_wave {
                        let total_resident_grid_bytes: u64 =
                            resident_grid_bytes.values().copied().sum();
                        let total_ws_budget_bytes = cfg
                            .device_budget_bytes
                            .saturating_sub(total_resident_grid_bytes);
                        let group_inputs: Vec<ResidentGroupInput<'_>> = group_metas
                            .iter()
                            .map(|g| {
                                let grid = &ticket_grids[g.ticket_pos];
                                let gpu_grid = grid.gpu_grid().expect("cuda screen has gpu grid");
                                let first_charge = if g.first_miss {
                                    grid.charge
                                } else {
                                    GridCharge::default()
                                };
                                let first_idx = g.attempts[0].id.0 as usize;
                                let group_budget_bytes = cfg
                                    .device_budget_bytes
                                    .saturating_sub(live[&first_idx].grid_bytes);
                                let prep_refs = g
                                    .attempts
                                    .iter()
                                    .map(|a| (&live[&(a.id.0 as usize)].prepared).into())
                                    .collect();
                                ResidentGroupInput {
                                    tasks: prep_refs,
                                    gpu_grid,
                                    first_charge,
                                    group_budget_bytes,
                                }
                            })
                            .collect();

                        let wave_start = Instant::now();
                        if let Some(last) = resident_pool.last_return {
                            *resident_pool
                                .stages
                                .entry("resident_between_calls")
                                .or_default() += wave_start.duration_since(last);
                        }
                        let (group_outcomes, launches) =
                            PreparedDock::search_pooled_resident_groups(
                                &group_inputs,
                                total_ws_budget_bytes,
                                &mut resident_pool,
                            );
                        resident_pool.last_return = cfg.profile_stages.then(Instant::now);
                        stats.workspace_reuses += std::mem::take(&mut resident_pool.hits);
                        stats.workspace_oom_splits +=
                            std::mem::take(&mut resident_pool.workspace_oom_splits);
                        stats.peak_pending = stats.peak_pending.max(resident_pool.peak_pending);
                        stats.peak_workspace_bytes = stats
                            .peak_workspace_bytes
                            .max(resident_pool.peak_workspace_bytes);
                        stats.slot_refills += std::mem::take(&mut resident_pool.refills);
                        stats.ready_bypasses += std::mem::take(&mut resident_pool.bypasses);
                        let wave_elapsed_ms = wave_start.elapsed().as_secs_f64() * 1000.0;
                        let total_wave_tasks: usize =
                            group_metas.iter().map(|g| g.attempts.len()).sum();
                        let wave_inv = 1.0 / (total_wave_tasks.max(1) as f64);
                        stats.packed_launches += launches;

                        for (g, outcomes) in group_metas.into_iter().zip(group_outcomes) {
                            let grid = &ticket_grids[g.ticket_pos];
                            for (pos, (attempt, outcome)) in
                                g.attempts.iter().zip(outcomes).enumerate()
                            {
                                let index = attempt.id.0 as usize;
                                let (cache, charge) =
                                    grid_access(&mut stats, g.first_miss && pos == 0, grid);
                                if outcome.is_ok() {
                                    stats.packed_tasks += 1;
                                }
                                sink.settle(
                                    g.ticket_pos,
                                    attempt,
                                    &live[&index],
                                    outcome,
                                    (cache, charge),
                                    wave_elapsed_ms * wave_inv,
                                )?;
                            }
                        }
                    } else {
                        // The solo path has its own workspace reservation.
                        resident_pool.clear_idle("resident_drop_solo");
                        for g in group_metas {
                            sink.solo(
                                g.ticket_pos,
                                g.attempts,
                                g.first_miss,
                                &live,
                                &ticket_grids[g.ticket_pos],
                                session,
                                &mut stats,
                            )?;
                        }
                    }
                } else {
                    for (ticket_pos, ticket) in ready_tickets.iter().enumerate() {
                        let grid = &ticket_grids[ticket_pos];
                        let mut first_of_miss = ticket_misses[ticket_pos];
                        let mut single_attempts: Vec<&TaskAttempt> = Vec::new();
                        if cfg.backend == BackendKind::Cuda
                            && (ticket.tasks.len() >= 2 || cfg.ragged_mc)
                        {
                            let launch_profile = session.map(CudaSession::launch_profile);
                            for (ragged, attempts) in cuda_batch_groups(
                                cfg,
                                &ticket.tasks,
                                &live,
                                launch_profile,
                                ticket.reserved_device_bytes,
                            ) {
                                if attempts.len() == 1 && !ragged {
                                    single_attempts.push(attempts[0]);
                                    continue;
                                }
                                let first_miss = std::mem::take(&mut first_of_miss);
                                let first_charge = if first_miss {
                                    grid.charge
                                } else {
                                    GridCharge::default()
                                };
                                let prep_refs: Vec<&PreparedDock> = attempts
                                    .iter()
                                    .map(|a| &live[&(a.id.0 as usize)].prepared)
                                    .collect();
                                let gpu_grid = grid.gpu_grid().expect("cuda screen has gpu grid");
                                let cuda_session =
                                    session.expect("cuda screen has owning cuda session");
                                let ws_budget_bytes = if ragged {
                                    ticket.reserved_device_bytes
                                } else {
                                    cfg.device_budget_bytes.saturating_sub(
                                        live[&(attempts[0].id.0 as usize)].grid_bytes,
                                    )
                                };
                                let search_start = Instant::now();
                                let search_batch = if ragged {
                                    PreparedDock::search_ragged_mc
                                } else {
                                    PreparedDock::search_homogeneous_batch_cuda
                                };
                                let (batch_outcomes, launches) = search_batch(
                                    &prep_refs,
                                    gpu_grid,
                                    cuda_session,
                                    first_charge,
                                    ws_budget_bytes,
                                );
                                let search_ms = search_start.elapsed().as_secs_f64() * 1000.0;
                                let inv = 1.0 / (attempts.len() as f64);
                                stats.packed_launches += launches;
                                if ragged {
                                    stats.ragged_launches += launches;
                                }
                                for (pos, (attempt, outcome)) in
                                    attempts.iter().zip(batch_outcomes).enumerate()
                                {
                                    let index = attempt.id.0 as usize;
                                    let (cache, charge) =
                                        grid_access(&mut stats, first_miss && pos == 0, grid);
                                    if outcome.is_ok() {
                                        if ragged && cfg.auto_ragged {
                                            live.get_mut(&index)
                                                .expect("dispatched task")
                                                .prepared
                                                .automatic_ragged_packing = true;
                                        }
                                        if launches > 0 {
                                            stats.packed_tasks += 1;
                                        }
                                    }
                                    sink.settle(
                                        ticket_pos,
                                        attempt,
                                        &live[&index],
                                        outcome,
                                        (cache, charge),
                                        search_ms * inv,
                                    )?;
                                }
                            }
                        } else {
                            single_attempts.extend(ticket.tasks.iter());
                        }

                        sink.solo(
                            ticket_pos,
                            single_attempts,
                            first_of_miss,
                            &live,
                            grid,
                            session,
                            &mut stats,
                        )?;
                    }
                }

                let SearchSink { runs, acks, .. } = sink;
                // Every successful search in this wave has settled. Durably log
                // the entire wave before submitting even the first output job.
                let db_wave = cfg.db_requested && cfg.journal.is_some();
                if db_wave {
                    screen_journal::observe(
                        cfg,
                        runs.iter()
                            .flatten()
                            .map(|(&i, (run, _))| (&tasks[i], run.total_evaluations())),
                    )?;
                }
                for (((ticket, grid), mut runs), acks) in ready_tickets
                    .into_iter()
                    .zip(ticket_grids)
                    .zip(runs)
                    .zip(acks)
                {
                    for attempt in ticket.tasks.iter().filter(|_| cfg.profile_stages) {
                        if let Some(elapsed) = live[&(attempt.id.0 as usize)]
                            .prepared
                            .resident_candidate_time()
                        {
                            *stats
                                .stage_profile
                                .entry("resident_candidate_selection")
                                .or_default() += elapsed;
                        }
                    }
                    let writes = pipeline
                        .complete_batch(ticket.id, BatchOutcome::Finished(acks))
                        .map_err(|e| pipe_err("complete_batch", e))?;
                    for attempt in writes {
                        let index = attempt.id.0 as usize;
                        let (run, cache) = runs.remove(&index).expect("successful search");
                        let entry = live.remove(&index).ok_or_else(|| {
                            exec_err("missing prepared payload for output ticket")
                        })?;
                        if !db_wave {
                            screen_journal::observe(
                                cfg,
                                std::iter::once((&tasks[index], run.total_evaluations())),
                            )?;
                        }
                        let prior = screen_journal::prior_attempts(cfg, &tasks[index])?;
                        let job = WriteJob {
                            database: if let Some(db) = cfg.result_db.as_ref() {
                                Some((
                                    WriteDb::Text(Arc::clone(db)),
                                    cfg.store_modes.unwrap_or(usize::MAX),
                                    cfg.store_energy_window,
                                ))
                            } else {
                                cfg.result_db_dof.as_ref().map(|db| {
                                    (
                                        WriteDb::Dof(Arc::clone(db)),
                                        cfg.store_modes.unwrap_or(usize::MAX),
                                        cfg.store_energy_window,
                                    )
                                })
                            },
                            parquet: cfg
                                .parquet_preview
                                .as_ref()
                                .map(|preview| (Arc::clone(preview), tasks[index].ordinal, prior)),
                            attempt,
                            id: tasks[index].id.clone(),
                            prepared: entry.prepared,
                            run,
                            cache,
                            grid_nodes: grid.nodes(),
                            backend: cfg.backend,
                            ligand_atoms: entry.ligand_atoms,
                            torsions: entry.torsions,
                            ligand_bucket: entry.ligand_bucket,
                            refine_direct: cfg.refine_direct,
                            refine_selection: cfg.refine_selection,
                            profile_submitted: cfg.profile_stages.then(Instant::now),
                            claim_output_dir: cfg.parallel_output,
                        };
                        writer.submit(job, &mut pipeline, &mut records, (cfg, tasks))?;
                    }
                    if !db_wave {
                        progress |=
                            writer.drain(&mut pipeline, &mut records, (cfg, tasks), false)?;
                    }
                    let done: Vec<usize> = live
                        .keys()
                        .copied()
                        .filter(|i| pipeline.ledger().terminal(TaskId(*i as u64)).is_some())
                        .collect();
                    for index in done {
                        live.remove(&index);
                    }
                }
                if db_wave {
                    progress |= writer.drain(&mut pipeline, &mut records, (cfg, tasks), false)?;
                }
            }
        }

        // D. Load missing receptor grids (for `--resident-mc`, prefill additional
        // grids only while cache entries and device bytes have room without evicting).
        let load_limit = if cfg.backend == BackendKind::Cuda && cfg.resident_mc && !cfg.ragged_mc {
            cfg.grid_cache_entries
        } else {
            1
        };
        let mut loads_started = 0usize;
        // The deferred ticket already owns its grid. Do not allocate a new
        // grid ahead of the pending workspace retry, even for the first load.
        while deferred_launch.is_none() && (deferred_grid.is_some() || loads_started < load_limit) {
            let (index, entry, held) = if deferred_grid.is_some() {
                let active = continuous.as_ref().map_or(0, |c| c.active_len());
                let Some((index, load)) = take_oom_retry(&mut deferred_grid, active) else {
                    break;
                };
                let entry = live
                    .get(&index)
                    .ok_or_else(|| exec_err("deferred grid load lost its prepared receptor"))?;
                (index, entry, Some(load))
            } else {
                let Some((&index, entry)) = live.iter().find(|(_, l)| {
                    !grids.contains_key(&l.key) && !grid_errors.contains_key(&l.key)
                }) else {
                    break;
                };
                (index, entry, None)
            };
            let key = entry.key.clone();
            let bytes = entry.grid_bytes;
            let retried = held.is_some();
            if !retried && loads_started >= 1 {
                let resident_bytes: u64 = resident_grid_bytes.values().copied().sum();
                let live_ws_bytes: u64 = live
                    .values()
                    .map(|l| {
                        l.prepared
                            .cuda_workspace_device_bytes()
                            .unwrap_or(0)
                            .saturating_add(DEVICE_TASK_OVERHEAD_BYTES)
                    })
                    .sum();
                if grids.len() >= cfg.grid_cache_entries
                    || resident_bytes
                        .saturating_add(bytes)
                        .saturating_add(live_ws_bytes)
                        > cfg.device_budget_bytes
                {
                    break;
                }
            }
            let progress_before_load = progress;
            progress = true;
            let mut release = || {
                if let Some(cont) = continuous.as_mut() {
                    cont.flush_pending_drop(&mut resident_pool);
                }
                resident_pool.clear_idle("resident_drop_grid_load");
            };
            let reservation = if let Some(load) = held {
                // Draining can repopulate the idle and retired lists. Don't
                // re-reserve bytes or replay evictions on the held load.
                release();
                let requested: BTreeSet<&str> = live
                    .values()
                    .map(|l| l.key.as_str())
                    .chain(
                        deferred
                            .iter()
                            .filter_map(|(p, _)| p.as_ref().ok().map(|p| p.1.as_str())),
                    )
                    .collect();
                if release_retry_grid(
                    &mut pipeline,
                    device,
                    grids,
                    resident_grid_bytes,
                    &requested,
                    (&key, bytes),
                ) {
                    fresh.retain(|k| grids.contains_key(k));
                    stats.grid_evictions += 1;
                }
                stats.grid_oom_exact_retries += 1;
                Ok(load)
            } else {
                loads_started += 1;
                reserve_grid_load(&mut pipeline, device, &key, bytes, release)
            };
            match reservation {
                Ok(load) => {
                    let evicted_any = !load.evicted_grids().is_empty();
                    if !retried {
                        stats.grid_evictions += load.evicted_grids().len();
                        for evicted in load.evicted_grids() {
                            grids.remove(evicted);
                            resident_grid_bytes.remove(evicted);
                            fresh.remove(evicted);
                        }
                    }
                    let grid_start = Instant::now();
                    match DockGrid::build_for_screen(&entry.prepared, session) {
                        Ok(grid) => {
                            stats.grid_build_ms += grid.charge.build_ms;
                            pipeline
                                .finish_grid_load(load, Ok(()), now)
                                .map_err(|e| pipe_err("finish_grid_load", e))?;
                            resident_grid_bytes.insert(key.clone(), bytes);
                            grids.insert(key.clone(), Rc::new(grid));
                            fresh.insert(key);
                            if evicted_any || retried {
                                break;
                            }
                        }
                        Err(error) => {
                            stats.grid_build_failed_ms +=
                                grid_start.elapsed().as_secs_f64() * 1000.0;
                            if retry_grid_build(&error, retried) {
                                // Admission may already have a durable intent. Retain
                                // the load and retry without a new task attempt.
                                deferred_grid = Some((1, (index, load)));
                                continue;
                            }
                            stats.grid_build_failures += 1;
                            let (_, message) = error.into_cli();
                            grid_errors
                                .insert(key, format!("receptor grid build failed: {message}"));
                            pipeline
                                .finish_grid_load(load, Err(Failure::Receptor), now)
                                .map_err(|e| pipe_err("finish_grid_load", e))?;
                            break;
                        }
                    }
                }
                Err(fd_optim::streaming::PipelineError::Oversize) => {
                    grid_errors.insert(
                        key,
                        format!("receptor grid of {bytes} bytes exceeds the device grid budget"),
                    );
                    break;
                }
                Err(fd_optim::streaming::PipelineError::Backpressure) => {
                    progress = progress_before_load;
                    break;
                }
                Err(error) => return Err(pipe_err("start_grid_load", error)),
            }
        }

        stats.waves.observe(cfg, &pipeline, &resident_pool, false);
        // E. Termination and stall protection.
        if pending.is_empty() && !closed {
            pipeline.close();
            closed = true;
            progress = true;
        }
        if live.is_empty()
            && pending.is_empty()
            && writer.len() == 0
            && continuous.as_ref().is_none_or(|c| c.is_empty())
            && completed_observe.is_empty()
            && deferred_launch.is_none()
            && deferred_grid.is_none()
        {
            break;
        }
        // A slow writer is backpressure, not a scheduler stall.
        if !progress && writer.len() > 0 && continuous.as_ref().is_none_or(|c| c.is_empty()) {
            progress |= writer.drain(&mut pipeline, &mut records, (cfg, tasks), true)?;
        }
        if progress {
            idle_rounds = 0;
        } else {
            idle_rounds += 1;
            if idle_rounds >= 3 {
                // No worker intent may race or follow a cancellation commit.
                if let Some(overlap) = overlap.as_mut() {
                    overlap.halt()?;
                }
                if let Some(cont) = continuous.as_mut() {
                    cont.drain_all();
                }
                if !continuous_tickets.is_empty()
                    || deferred_launch.is_some()
                    || deferred_grid.is_some()
                    || !completed_observe.is_empty()
                {
                    // cancel() cannot settle Executing tickets. Keep durable
                    // intents open for replay, never publish fake cancellations.
                    return Err(exec_err(
                        "scheduler stalled with unsettled resident tickets",
                    ));
                }
                pipeline.cancel();
                for (index, record) in records.iter_mut().enumerate() {
                    if record.is_none() {
                        let cancelled = TaskRecord {
                            status: "cancelled",
                            failure_kind: "cancelled",
                            message: "scheduler made no progress and cancelled the batch"
                                .to_owned(),
                            ..TaskRecord::failed(&tasks[index].id, "cancelled", "", Cache::None)
                        };
                        commit_record(cfg, &tasks[index], record, cancelled)?;
                    }
                }
                live.clear();
                pending.clear();
                break;
            }
        }
    }

    // Exact terminal accounting: every task has one immutable ledger status.
    let mut ledger_completed = 0;
    for (index, record) in records.iter().enumerate() {
        let status = pipeline.ledger().terminal(TaskId(index as u64));
        let record = record.as_ref().ok_or_else(|| {
            exec_err(format!("task '{}' ended without a record", tasks[index].id))
        })?;
        match (status, record.status) {
            (Some(TerminalStatus::Completed), "completed") => ledger_completed += 1,
            (Some(TerminalStatus::Failed(_)), "failed")
            | (Some(TerminalStatus::Cancelled), "cancelled") => {}
            (other, shown) => {
                return Err(exec_err(format!(
                    "terminal accounting mismatch for task '{}': ledger {other:?}, record {shown}",
                    tasks[index].id
                )))
            }
        }
    }
    let completed = records
        .iter()
        .flatten()
        .filter(|r| r.status == "completed")
        .count();
    if completed != ledger_completed {
        return Err(exec_err("completed-task count disagrees with the ledger"));
    }
    let usage = pipeline.resources();
    let credits_released = usage.host_items == 0
        && usage.host_bytes == 0
        && usage.staging_bytes == 0
        && usage.output_items == 0
        && usage.output_bytes == 0;
    stats.workspace_oom_exact_retries = resident_pool.workspace_oom_exact_retries;
    if let Some((attempts, max)) = pipeline.ready_wait() {
        if let Some(cont) = continuous.as_mut() {
            cont.flush_pending_drop(&mut resident_pool);
        }
        resident_pool.clear_idle("resident_drop_window_end");
        stats.workspace_profile = resident_pool.workspace_profile;
        stats.drain_samples = 1;
        stats.drain_max = pipeline.scheduler_usage();
        stats.waves.observe(cfg, &pipeline, &resident_pool, true);
        stats.ready_wait_attempts = attempts;
        stats.max_ready_wait = max;
    }
    for (&stage, &elapsed) in writer.stage_profile.iter().chain(&resident_pool.stages) {
        *stats.stage_profile.entry(stage).or_default() += elapsed;
    }
    Ok(Outcome {
        records: records.into_iter().flatten().collect(),
        assigned_devices: vec![
            (cfg.backend == BackendKind::Cuda).then_some(cfg.device_ordinal);
            count
        ],
        stats,
        credits_released,
        drained: pipeline.is_drained(),
    })
}

// -------------------------------------------------------- device ownership

/// Deterministic static longest-work-first assignment. The estimate is a
/// scheduling hint, never a scientific budget. Preserve input order per shard.
fn partition_indices(tasks: &[TaskDef], devices: usize) -> Vec<Vec<usize>> {
    let mut ordered: Vec<usize> = (0..tasks.len()).collect();
    let cost = |index: usize| {
        let dock = &tasks[index].dock;
        let est_steps = match dock.mc_steps {
            BudgetValue::Explicit(n) => n,
            BudgetValue::Auto => 64,
        };
        let est_evals = match dock.local_evals {
            BudgetValue::Explicit(n) => n,
            BudgetValue::Auto => 192,
        };
        (dock.exhaustiveness as u128)
            .saturating_mul((est_steps as u128).saturating_add(1))
            .saturating_mul(est_evals as u128)
    };
    ordered.sort_by_key(|&index| (std::cmp::Reverse(cost(index)), index));
    let mut shards = vec![Vec::new(); devices];
    let mut loads = vec![0_u128; devices];
    for index in ordered {
        let worker = (0..devices)
            .min_by_key(|&worker| (loads[worker], worker))
            .expect("nonempty device list");
        loads[worker] = loads[worker].saturating_add(cost(index));
        shards[worker].push(index);
    }
    for shard in &mut shards {
        shard.sort_unstable();
    }
    shards
}

fn add_stats(total: &mut Stats, source: &Stats) {
    total.workspace_profile.merge(source.workspace_profile);
    total.grid_cache_hits += source.grid_cache_hits;
    total.grid_cache_misses += source.grid_cache_misses;
    total.grid_evictions += source.grid_evictions;
    total.grid_build_failures += source.grid_build_failures;
    total.grid_oom_exact_retries += source.grid_oom_exact_retries;
    total.grid_build_ms += source.grid_build_ms;
    total.grid_build_failed_ms += source.grid_build_failed_ms;
    total.batches += source.batches;
    total.max_batch_tasks = total.max_batch_tasks.max(source.max_batch_tasks);
    total.packed_launches += source.packed_launches;
    total.workspace_reuses += source.workspace_reuses;
    total.workspace_oom_splits += source.workspace_oom_splits;
    total.workspace_oom_exact_retries += source.workspace_oom_exact_retries;
    total.peak_pending = total.peak_pending.max(source.peak_pending);
    total.peak_workspace_bytes = total.peak_workspace_bytes.max(source.peak_workspace_bytes);
    total.slot_refills += source.slot_refills;
    total.ready_bypasses += source.ready_bypasses;
    total.drain_samples += source.drain_samples;
    // Merge in shard/window order, not wall-clock order across workers.
    total.waves.live_samples += source.waves.live_samples;
    for &sample in &source.waves.recent {
        total.waves.push(sample);
    }
    let dst = &mut total.drain_max;
    let src = source.drain_max;
    dst.unfinished = dst.unfinished.max(src.unfinished);
    dst.running_batches = dst.running_batches.max(src.running_batches);
    dst.occupied_slots = dst.occupied_slots.max(src.occupied_slots);
    dst.grid_pins = dst.grid_pins.max(src.grid_pins);
    dst.pending_loads = dst.pending_loads.max(src.pending_loads);
    dst.work_bytes = dst.work_bytes.max(src.work_bytes);
    total.ready_wait_attempts += source.ready_wait_attempts;
    total.max_ready_wait = total.max_ready_wait.max(source.max_ready_wait);
    total.packed_tasks += source.packed_tasks;
    total.ragged_launches += source.ragged_launches;
    total.prep_backpressure_deferrals += source.prep_backpressure_deferrals;
    for (&stage, &elapsed) in &source.stage_profile {
        *total.stage_profile.entry(stage).or_default() += elapsed;
    }
}

fn config_for_device(cfg: &ScreenArgs, ordinal: i32) -> ScreenArgs {
    let mut local = cfg.clone();
    local.device_ordinal = ordinal;
    local.devices = vec![ordinal];
    local.host_budget_bytes /= cfg.devices.len() as u64;
    local
}

struct ScreenWindowWorker {
    cfg: ScreenArgs,
    // Drop device allocations before their owning CUDA session.
    cache: WorkerGrids,
    session: Option<CudaSession>,
}

impl DeviceExecutor<&[TaskDef], Outcome> for ScreenWindowWorker {
    fn execute(&mut self, _: usize, tasks: &&[TaskDef]) -> Result<Outcome, TaskError> {
        drive_cached(
            &self.cfg,
            TaskView::whole(tasks),
            self.session.as_ref(),
            &mut self.cache,
        )
        .map_err(|(_, message)| TaskError::fatal(message))
    }
}

fn drive_dynamic(
    cfg: &ScreenArgs,
    tasks: &[TaskDef],
    open_session: impl Fn(i32) -> Result<Option<CudaSession>, String> + Sync,
) -> Result<Outcome, (u8, String)> {
    let mut config = MultiGpuConfig::new(cfg.devices.clone(), cfg.device_budget_bytes);
    config.partition = PartitionMode::WorkQueue;
    // run() has validated these ordinals against the driver before overwriting
    // artifacts. Construct the same pool without a second discovery pass.
    let pool = MultiGpuPool::with_available_ordinals(config, &cfg.devices)
        .map_err(|e| exec_err(e.to_string()))?;
    let width = cfg
        .max_inflight
        .min((tasks.len() / cfg.devices.len()).max(1));
    let windows: Vec<_> = tasks.chunks(width).collect();
    let report = pool.run(&windows, |slot| {
        Ok(ScreenWindowWorker {
            cfg: config_for_device(cfg, slot.ordinal),
            cache: WorkerGrids::default(),
            session: open_session(slot.ordinal)?,
        })
    });

    let mut unavailable = Vec::new();
    for device in &report.devices {
        match &device.status {
            DeviceStatus::Healthy => {}
            DeviceStatus::InitFailed(reason) => {
                unavailable.push(format!("device {}: {reason}", device.ordinal));
            }
            DeviceStatus::Retired(reason) => {
                return Err(exec_err(format!(
                    "device {} worker failed: {reason}",
                    device.ordinal
                )));
            }
            DeviceStatus::Panicked => {
                return Err(exec_err(format!(
                    "device {} worker panicked",
                    device.ordinal
                )));
            }
        }
    }
    let mut total = Outcome {
        records: Vec::with_capacity(tasks.len()),
        assigned_devices: Vec::with_capacity(tasks.len()),
        stats: Stats::default(),
        credits_released: true,
        drained: true,
    };
    // Pool results are indexed by the original window, independent of when a
    // worker finished. TaskDef carries the original, already-resolved seed.
    for (window, entry) in windows.into_iter().zip(report.records) {
        match entry.result {
            Ok(mut outcome) => {
                if outcome.records.len() != window.len()
                    || !outcome
                        .records
                        .iter()
                        .zip(window)
                        .all(|(row, def)| row.id == def.id)
                {
                    return Err(exec_err("dynamic worker task identity mismatch"));
                }
                total.records.append(&mut outcome.records);
                total
                    .assigned_devices
                    .extend(std::iter::repeat_n(entry.device, window.len()));
                add_stats(&mut total.stats, &outcome.stats);
                total.credits_released &= outcome.credits_released;
                total.drained &= outcome.drained;
            }
            Err(error) if error.kind == FailureKind::NoHealthyDevice => {
                let message = format!("{} ({})", error.message, unavailable.join(", "));
                // No worker claimed this window. A terminal row would prevent
                // resume from ever dispatching its tasks.
                if cfg.resume {
                    return Err(exec_err(message));
                }
                for task in window {
                    total.records.push(TaskRecord::failed(
                        &task.id,
                        "device",
                        &message,
                        Cache::None,
                    ));
                    total.assigned_devices.push(None);
                }
            }
            Err(error) => return Err(exec_err(error.message)),
        }
    }
    if total.records.len() != tasks.len() {
        return Err(exec_err(
            "dynamic device workers did not account for every task",
        ));
    }
    Ok(total)
}

fn drive_multi(
    cfg: &ScreenArgs,
    tasks: &[TaskDef],
    open_session: impl Fn(i32) -> Result<Option<CudaSession>, String> + Sync,
) -> Result<Outcome, (u8, String)> {
    let shards = partition_indices(tasks, cfg.devices.len());
    let mut records: Vec<Option<TaskRecord>> = (0..tasks.len()).map(|_| None).collect();
    let mut assigned_devices = vec![None; tasks.len()];
    let mut stats = Stats::default();
    let mut credits_released = true;
    let mut drained = true;
    // A CudaSession and every grid/workspace it owns stay on the creating
    // thread. No unsafe Send/Sync wrappers or global CUDA context sharing.
    std::thread::scope(|scope| -> Result<(), (u8, String)> {
        let mut workers = Vec::new();
        for (&ordinal, indices) in cfg.devices.iter().zip(&shards) {
            if indices.is_empty() {
                continue;
            }
            let local_cfg = config_for_device(cfg, ordinal);
            let local_tasks = TaskView {
                tasks,
                shard: Some(indices),
            };
            let open_session = &open_session;
            let handle = scope.spawn(move || {
                let session = match open_session(ordinal) {
                    Ok(session) => session,
                    Err(error) => {
                        let message =
                            format!("CUDA device {ordinal} initialization failed: {error}");
                        if local_cfg.resume {
                            return Err(exec_err(message));
                        }
                        return Ok(Outcome {
                            records: local_tasks
                                .iter()
                                .map(|task| {
                                    TaskRecord::failed(&task.id, "device", &message, Cache::None)
                                })
                                .collect(),
                            assigned_devices: vec![Some(ordinal); local_tasks.len()],
                            stats: Stats::default(),
                            credits_released: true,
                            drained: true,
                        });
                    }
                };
                drive_cached(
                    &local_cfg,
                    local_tasks,
                    session.as_ref(),
                    &mut WorkerGrids::default(),
                )
            });
            workers.push((ordinal, indices, handle));
        }
        let mut fatal = None;
        for (ordinal, indices, handle) in workers {
            let outcome = match handle.join() {
                Ok(Ok(outcome)) => outcome,
                Ok(Err(error)) => {
                    fatal.get_or_insert(error);
                    continue;
                }
                Err(_) => {
                    fatal.get_or_insert_with(|| {
                        exec_err(format!("device {ordinal} worker panicked"))
                    });
                    continue;
                }
            };
            if outcome.records.len() != indices.len() {
                fatal.get_or_insert_with(|| {
                    exec_err("device worker returned inconsistent task count")
                });
                continue;
            }
            add_stats(&mut stats, &outcome.stats);
            credits_released &= outcome.credits_released;
            drained &= outcome.drained;
            for (&index, record) in indices.iter().zip(outcome.records) {
                if record.id != tasks[index].id || records[index].is_some() {
                    fatal.get_or_insert_with(|| exec_err("device worker task identity mismatch"));
                    continue;
                }
                records[index] = Some(record);
                assigned_devices[index] = Some(ordinal);
            }
        }
        if let Some(error) = fatal {
            // Do not manufacture terminal rows after an invariant violation.
            // Per-task artifacts already published remain available, but the
            // global batch completion manifest must not be written.
            return Err(error);
        }
        Ok(())
    })?;
    let records = records
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| exec_err("device workers did not account for every requested task"))?;
    Ok(Outcome {
        records,
        assigned_devices,
        stats,
        credits_released,
        drained,
    })
}

// ------------------------------------------------------------------ output

fn finite(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

#[cfg(test)]
fn format_summary_tsv(tasks: &[TaskDef], records: &[TaskRecord]) -> String {
    let mut out = String::new();
    let _ = write_summary_tsv(&mut out, tasks, records, false);
    out
}

fn write_summary_tsv(
    out: &mut dyn std::fmt::Write,
    tasks: &[TaskDef],
    records: &[TaskRecord],
    db: bool,
) -> std::fmt::Result {
    out.write_str(
        "task_id\tstatus\tfailure_kind\tbest_reported_score\tmodes_written\ttotal_evaluations\t\
         grid_cache\ttotal_ms\tout_dir\tmessage\n",
    )?;
    for (def, record) in tasks.iter().zip(records) {
        let score = record
            .best_score
            .map_or_else(|| "NA".to_owned(), |s| format!("{:.6}", finite(s)));
        let message: String = record
            .message
            .chars()
            .map(|c| if c.is_control() { ' ' } else { c })
            .collect();
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}\t{}",
            record.id,
            record.status,
            record.failure_kind,
            score,
            record.modes_written,
            record.total_evaluations,
            record.cache.as_str(),
            finite(record.total_ms),
            if record.has_artifacts() && !db {
                format!("tasks/{}", def.id)
            } else {
                String::new()
            },
            message,
        )?;
    }
    Ok(())
}

struct BucketSummary {
    bucket: String,
    tasks_total: usize,
    completed: usize,
    failed: usize,
    cancelled: usize,
    grid_cache_hits: usize,
    grid_cache_misses: usize,
    atoms_min: Option<usize>,
    atoms_max: Option<usize>,
    torsions_min: Option<usize>,
    torsions_max: Option<usize>,
    total_evaluations: usize,
    direct_refine_evaluations: usize,
    prepare_ms_total: f64,
    grid_build_ms_total: f64,
    search_ms_total: f64,
    refine_direct_ms_total: f64,
    write_ms_total: f64,
    total_ms_total: f64,
    cuda_kernel_ms_total: f64,
    mean_task_ms: f64,
    p95_task_ms: f64,
    max_task_ms: f64,
    tasks_per_sec: f64,
    evaluations_per_sec: f64,
}

struct BatchTelemetry {
    prepare_ms_total: f64,
    grid_build_ms_total: f64,
    search_ms_total: f64,
    refine_direct_ms_total: f64,
    empirical_ms_total: f64,
    write_ms_total: f64,
    task_phases_ms_total: f64,
    pipeline_overhead_ms: f64,
    cuda_kernel_ms_total: f64,
    cuda_htod_ms_total: f64,
    cuda_dtoh_ms_total: f64,
    cuda_grid_kernel_ms_total: f64,
    total_evaluations: usize,
    direct_refine_evaluations: usize,
    empirical_evaluations: usize,
    throughput_tasks_per_sec: f64,
    throughput_evaluations_per_sec: f64,
    buckets: Vec<BucketSummary>,
}

impl BatchTelemetry {
    /// True when any task ran the empirical stage.
    fn has_empirical(&self) -> bool {
        self.empirical_evaluations > 0 || self.empirical_ms_total > 0.0
    }
}

/// Nearest-rank p95 by `f64::total_cmp`; reorders `items` in place.
fn nearest_rank_p95<T>(items: &mut [T], key: impl Fn(&T) -> f64) -> f64 {
    let n = items.len();
    if n == 0 {
        return 0.0;
    }
    let p95_idx = ((n as f64) * 0.95).ceil() as usize;
    let (_, nth, _) = items.select_nth_unstable_by(p95_idx.saturating_sub(1).min(n - 1), |a, b| {
        key(a).total_cmp(&key(b))
    });
    key(nth)
}

fn summarize_telemetry(outcome: &Outcome, total_ms: f64) -> BatchTelemetry {
    let mut prepare_ms_total = 0.0;
    let mut grid_build_ms_total = 0.0;
    let mut search_ms_total = 0.0;
    let mut refine_direct_ms_total = 0.0;
    let mut empirical_ms_total = 0.0;
    let mut write_ms_total = 0.0;
    let mut task_phases_ms_total = 0.0;
    let mut cuda_kernel_ms_total = 0.0;
    let mut cuda_htod_ms_total = 0.0;
    let mut cuda_dtoh_ms_total = 0.0;
    let mut cuda_grid_kernel_ms_total = 0.0;
    let mut total_evaluations = 0usize;
    let mut direct_refine_evaluations = 0usize;
    let mut empirical_evaluations = 0usize;
    let mut completed_total = 0usize;

    let mut by_bucket: BTreeMap<&str, Vec<&TaskRecord>> = BTreeMap::new();
    for r in &outcome.records {
        prepare_ms_total += finite(r.prepare_ms);
        grid_build_ms_total += finite(r.grid_build_ms);
        search_ms_total += finite(r.search_ms);
        refine_direct_ms_total += finite(r.refine_direct_ms);
        empirical_ms_total += finite(r.empirical_ms);
        write_ms_total += finite(r.write_ms);
        task_phases_ms_total += finite(r.total_ms);
        total_evaluations += r.total_evaluations;
        direct_refine_evaluations += r.direct_refine_evaluations;
        empirical_evaluations += r.empirical_evaluations;
        if r.status == "completed" {
            completed_total += 1;
        }
        if let Some(c) = r.cuda_timings {
            cuda_kernel_ms_total += finite(c.kernel_ms);
            cuda_htod_ms_total += finite(c.htod_ms);
            cuda_dtoh_ms_total += finite(c.dtoh_ms);
            cuda_grid_kernel_ms_total += finite(c.grid_kernel_ms);
        }
        by_bucket.entry(&r.ligand_bucket).or_default().push(r);
    }

    let mut buckets = Vec::with_capacity(by_bucket.len());
    for (name, mut recs) in by_bucket {
        let mut completed = 0usize;
        let mut failed = 0usize;
        let mut cancelled = 0usize;
        let mut hits = 0usize;
        let mut misses = 0usize;
        let mut atoms_min: Option<usize> = None;
        let mut atoms_max: Option<usize> = None;
        let mut torsions_min: Option<usize> = None;
        let mut torsions_max: Option<usize> = None;
        let mut evals = 0usize;
        let mut b_direct_evals = 0usize;
        let mut b_refine = 0.0;
        let mut b_prep = 0.0;
        let mut b_grid = 0.0;
        let mut b_search = 0.0;
        let mut b_write = 0.0;
        let mut b_total = 0.0;
        let mut b_cuda_kernel = 0.0;
        let mut max_task_ms: Option<f64> = None;

        for r in &recs {
            match r.status {
                "completed" => completed += 1,
                "cancelled" => cancelled += 1,
                _ => failed += 1,
            }
            match r.cache {
                Cache::Hit => hits += 1,
                Cache::Miss => misses += 1,
                Cache::None => {}
            }
            if let Some(a) = r.ligand_atoms {
                atoms_min = Some(atoms_min.map_or(a, |prev| prev.min(a)));
                atoms_max = Some(atoms_max.map_or(a, |prev| prev.max(a)));
            }
            if let Some(t) = r.torsions {
                torsions_min = Some(torsions_min.map_or(t, |prev| prev.min(t)));
                torsions_max = Some(torsions_max.map_or(t, |prev| prev.max(t)));
            }
            evals += r.total_evaluations;
            b_direct_evals += r.direct_refine_evaluations;
            b_refine += finite(r.refine_direct_ms);
            b_prep += finite(r.prepare_ms);
            b_grid += finite(r.grid_build_ms);
            b_search += finite(r.search_ms);
            b_write += finite(r.write_ms);
            let tms = finite(r.total_ms);
            b_total += tms;
            max_task_ms =
                Some(max_task_ms.map_or(tms, |m| if tms.total_cmp(&m).is_gt() { tms } else { m }));
            if let Some(c) = r.cuda_timings {
                b_cuda_kernel += finite(c.kernel_ms);
            }
        }
        let max_task_ms = max_task_ms.unwrap_or(0.0);
        let n = recs.len();
        let mean_task_ms = if n > 0 { b_total / n as f64 } else { 0.0 };
        let p95_task_ms = nearest_rank_p95(&mut recs, |r| finite(r.total_ms));
        let tasks_per_sec = if b_total > 0.0 {
            (completed as f64) / (b_total / 1000.0)
        } else {
            0.0
        };
        let evaluations_per_sec = if b_search > 0.0 {
            (evals as f64) / (b_search / 1000.0)
        } else {
            0.0
        };
        buckets.push(BucketSummary {
            bucket: name.to_owned(),
            tasks_total: recs.len(),
            completed,
            failed,
            cancelled,
            grid_cache_hits: hits,
            grid_cache_misses: misses,
            atoms_min,
            atoms_max,
            torsions_min,
            torsions_max,
            total_evaluations: evals,
            direct_refine_evaluations: b_direct_evals,
            prepare_ms_total: b_prep,
            grid_build_ms_total: b_grid,
            search_ms_total: b_search,
            refine_direct_ms_total: b_refine,
            write_ms_total: b_write,
            total_ms_total: b_total,
            cuda_kernel_ms_total: b_cuda_kernel,
            mean_task_ms,
            p95_task_ms,
            max_task_ms,
            tasks_per_sec,
            evaluations_per_sec,
        });
    }

    let accounted_ms = task_phases_ms_total + finite(outcome.stats.grid_build_failed_ms);
    let pipeline_overhead_ms = (finite(total_ms) - accounted_ms).max(0.0);
    let total_sec = finite(total_ms) / 1000.0;
    let throughput_tasks_per_sec = if total_sec > 0.0 {
        (completed_total as f64) / total_sec
    } else {
        0.0
    };
    let throughput_evaluations_per_sec = if total_sec > 0.0 {
        (total_evaluations as f64) / total_sec
    } else {
        0.0
    };

    BatchTelemetry {
        prepare_ms_total,
        grid_build_ms_total,
        search_ms_total,
        refine_direct_ms_total,
        empirical_ms_total,
        write_ms_total,
        task_phases_ms_total,
        pipeline_overhead_ms,
        cuda_kernel_ms_total,
        cuda_htod_ms_total,
        cuda_dtoh_ms_total,
        cuda_grid_kernel_ms_total,
        total_evaluations,
        direct_refine_evaluations,
        empirical_evaluations,
        throughput_tasks_per_sec,
        throughput_evaluations_per_sec,
        buckets,
    }
}

fn opt_json_usize(v: Option<usize>) -> String {
    v.map_or_else(|| "null".to_owned(), |x| x.to_string())
}

fn opt_json_ms(v: Option<f64>) -> String {
    v.map_or_else(|| "null".to_owned(), |x| format!("{:.3}", finite(x)))
}

fn write_wave_history(out: &mut dyn std::fmt::Write, history: &WaveHistory) {
    out.json_field(2, "scheduler_wave_interval_tasks", WAVE_INTERVAL);
    out.json_field(2, "scheduler_wave_samples", history.live_samples);
    let _ = writeln!(out, "  \"scheduler_wave_history\": [");
    for (index, sample) in history.recent.iter().enumerate() {
        let d = sample.scheduler;
        let c = sample.credits;
        let phase = if sample.exit { "exit" } else { "live" };
        let device = sample
            .device
            .map_or_else(|| "null".to_owned(), |n| n.to_string());
        let wait = sample.ready_wait.filter(|(attempts, _)| *attempts > 0);
        let wait_ms = opt_json_ms(wait.map(|(_, max)| max.as_secs_f64() * 1000.0));
        let attempts = sample
            .ready_wait
            .map_or_else(|| "null".to_owned(), |(n, _)| n.to_string());
        let comma = if index + 1 < history.recent.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(out, concat!(
            "    {{\"phase\": \"{}\", \"device_ordinal\": {}, \"terminal\": {}, \"unfinished\": {}, ",
            "\"owner_elapsed_ms\": {:.3}, \"ready\": {}, \"grid_charge_bytes\": {}, \"idle_workspace_charge_bytes\": {}, ",
            "\"running_batches\": {}, \"occupied_slots\": {}, \"grid_pins\": {}, \"pending_loads\": {}, ",
            "\"work_bytes\": {}, \"host_items\": {}, \"host_bytes\": {}, \"staging_bytes\": {}, ",
            "\"output_items\": {}, \"output_bytes\": {}, \"ready_wait_attempts\": {}, ",
            "\"max_ready_wait_ms_so_far\": {}}}{}"),
            phase, device, sample.terminal, d.unfinished, sample.elapsed.as_secs_f64()*1000.,
            sample.ready, sample.grid_bytes, sample.idle_bytes, d.running_batches, d.occupied_slots,
            d.grid_pins, d.pending_loads, d.work_bytes, c.host_items, c.host_bytes,
            c.staging_bytes, c.output_items, c.output_bytes, attempts, wait_ms, comma);
    }
    let _ = writeln!(out, "  ],");
}

fn format_batch_json(
    cfg: &ScreenArgs,
    tasks: &[TaskDef],
    outcome: &Outcome,
    telemetry: &BatchTelemetry,
    total_ms: f64,
) -> String {
    let mut out = String::new();
    write_batch_json(&mut out, cfg, tasks, outcome, telemetry, total_ms);
    out
}

/// Emits the manifest through `out`. Write failures are the sink's to record
/// (`stream_atomic_artifact`); a `String` sink cannot fail.
fn write_batch_json(
    out: &mut dyn std::fmt::Write,
    cfg: &ScreenArgs,
    tasks: &[TaskDef],
    outcome: &Outcome,
    telemetry: &BatchTelemetry,
    total_ms: f64,
) {
    let completed = outcome
        .records
        .iter()
        .filter(|r| r.status == "completed")
        .count();
    let cancelled = outcome
        .records
        .iter()
        .filter(|r| r.status == "cancelled")
        .count();
    let failed = outcome.records.len() - completed - cancelled;
    let s = &outcome.stats;
    let _ = writeln!(out, "{{");
    out.json_field(2, "schema_version", json_escape(BATCH_SCHEMA));
    if let Some(digest) = cfg.db_digest {
        out.json_field(2, "result_db_sha256", json_escape(&digest.to_string()));
        if cfg.dump_empirical_pool {
            out.json_field(2, "result_db_format", json_escape(result_db::POOL_FORMAT));
        }
    }
    if let Some(d) = cfg.dof_digests {
        out.json_field(2, "result_db_format", json_escape(result_db::DOF_FORMAT));
        out.json_field(
            2,
            "result_db_tasks_sha256",
            json_escape(&d.tasks.to_string()),
        );
        out.json_field(
            2,
            "result_db_molecules_sha256",
            json_escape(&d.molecules.to_string()),
        );
        out.json_field(
            2,
            "result_db_poses_sha256",
            json_escape(&d.poses.to_string()),
        );
    }
    let _ = writeln!(
        out,
        "  \"code_build\": {{ \"package_version\": {}, \"profile\": {} }},",
        json_escape(env!("CARGO_PKG_VERSION")),
        json_escape(if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        })
    );
    let _ = writeln!(out, "  \"configuration\": {{");
    out.json_field(4, "manifest", json_escape(&cfg.manifest));
    if !cfg.pose_selection.is_default() {
        out.json_field(4, "pose_selection", cfg.pose_selection.metadata_json());
    }
    if let Some(head) = cfg.retry_head {
        out.json_field(
            4,
            "retry_parent_journal_head",
            json_escape(&head.to_string()),
        );
    }
    if cfg.db_requested {
        if cfg.pose_store == PoseStoreMode::Dof {
            out.json_field(4, "result_db", json_escape("poses.parquet"));
            out.json_field(4, "pose_store", json_escape(cfg.pose_store.as_str()));
        } else {
            out.json_field(4, "result_db", json_escape("results.parquet"));
        }
        if let Some(n) = cfg.store_modes {
            out.json_field(4, "store_modes", n);
        }
        if let Some(w) = cfg.store_energy_window {
            let _ = writeln!(out, "    \"store_energy_window_kcal\": {:.6},", finite(w));
        }
    }
    if let Some(preset) = cfg.preset {
        out.json_field(4, "preset", json_escape(preset));
    }
    out.json_field(4, "backend", json_escape(cfg.backend.as_str()));
    out.json_field(4, "resident_mc", cfg.resident_mc);
    out.json_field(4, "ragged_mc", cfg.ragged_mc);
    out.json_field(4, "reuse_workspaces", cfg.reuse_workspaces);
    if cfg.refill_before_observe {
        out.json_field(4, "refill_before_observe", true);
    }
    out.json_field(4, "dynamic_slots", cfg.dynamic_slots);
    if cfg.backend == BackendKind::Cuda && cfg.resident_mc && !cfg.ragged_mc {
        out.json_field(
            4,
            "resident_stream_limit",
            cfg.resident_streams
                .unwrap_or(crate::dock::DEFAULT_RESIDENT_STREAMS),
        );
    }
    out.json_field(4, "ordered_pair_gradients", cfg.trial.is_ordered());
    if cfg.trial.is_staged_opt00() {
        out.json_field(4, "staged_opt00_workspace", true);
    }
    if let crate::dock::ResidentTrial::Opt01 { history, policy } = cfg.trial {
        out.json_field(4, "opt01_history", history);
        out.json_field(4, "opt01_normalized_first_trial", policy.normalize_first);
        out.json_field(4, "opt01_rechart", policy.rechart);
    }
    out.json_field(4, "auto_ragged_mc", cfg.auto_ragged);
    out.json_field(
        4,
        "search_strategy",
        json_escape(cfg.search_strategy.strategy_id_str()),
    );
    out.json_field(4, "rmsd_metric", json_escape(cfg.rmsd_metric.as_str()));
    let cuda_kernels = if cfg.backend == BackendKind::Cuda {
        CUDA_KERNELS
    } else {
        "none"
    };
    out.json_field(4, "cuda_kernels", json_escape(cuda_kernels));
    if cfg.backend == BackendKind::Cuda {
        out.json_field(4, "ptx_source", json_escape(CUDA_PTX_SOURCE));
    }
    let trial_mapping;
    let cuda_mapping = if cfg.backend != BackendKind::Cuda {
        "none"
    } else if cfg.ragged_mc && matches!(cfg.trial, crate::dock::ResidentTrial::Ordered) {
        crate::dock::RAGGED_ORDERED_MAPPING
    } else if !matches!(cfg.trial, crate::dock::ResidentTrial::Standard) {
        trial_mapping = cfg.trial.mapping();
        &trial_mapping
    } else if cfg.ragged_mc && cfg.resident_mc {
        "ragged-warp-per-chain"
    } else if cfg.ragged_mc {
        "ragged-thread-per-pose"
    } else if cfg.resident_mc {
        "warp-per-chain"
    } else {
        cfg.cuda_mapping.as_str()
    };
    out.json_field(4, "cuda_mapping", json_escape(cuda_mapping));
    out.json_field(4, "optimizer", json_escape(cfg.requested_optimizer()));
    out.json_field(4, "scoring_profile", json_escape(cfg.scoring.as_str()));
    out.json_field(4, "default_seed", cfg.seed);
    write_cpu_thread_budget(out, "    ", cfg.cpu_budget);
    let _ = writeln!(out, "    \"spacing_angstrom\": {:.6},", finite(cfg.spacing));
    out.json_field(4, "max_inflight", cfg.max_inflight);
    out.json_field(4, "grid_cache_entries", cfg.grid_cache_entries);
    out.json_field(4, "prep_prefetch", cfg.prep_prefetch);
    if let Some(limit) = cfg.verify_overlap {
        out.json_field(4, "verify_overlap", limit);
        if cfg.overlap_receptor_limit > 1 {
            out.json_field(4, "verify_overlap_receptors", cfg.overlap_receptor_limit);
        }
    }
    out.json_field(4, "output_worker", cfg.output_worker);
    if cfg.parallel_output {
        out.json_field(4, "output_worker_count", cfg.output_worker_count());
    }
    if cfg.device_diversity {
        let _ = writeln!(out, "    \"population_diversity\": \"cuda-direct-f64\",");
    }
    if cfg.init_sampler != InitSamplerKind::Random {
        out.json_field(4, "init_sampler", json_escape(cfg.init_sampler.as_str()));
    }
    if cfg.pose_ranking.is_empirical() {
        out.json_field(4, "pose_ranking", json_escape(cfg.pose_ranking.as_str()));
        out.json_field(
            4,
            "empirical_reporting",
            json_escape(crate::dock::EMPIRICAL_REPORT_POLICY),
        );
        if let Some(pool) = cfg.pose_ranking_pool {
            out.json_field(4, "pose_ranking_pool", pool);
        }
        if let Some(pre_rmsd) = cfg.pose_ranking_pre_rmsd {
            out.json_field(4, "pose_ranking_pre_rmsd", pre_rmsd);
        }
        if cfg.pb_clash_polish {
            out.json_field(4, "pb_clash_polish", true);
        }
        if cfg.dump_empirical_pool {
            out.json_field(4, "dump_empirical_pool", true);
        }
        if let Some(top_k) = cfg.empirical_refine_top_k {
            out.json_field(4, "empirical_refine_top_k", top_k);
        }
        if let Some(evals) = cfg.empirical_refine_evals {
            out.json_field(4, "empirical_refine_evals", evals);
        }
    }
    out.json_field(4, "refine_direct", json_escape(cfg.refine_direct.as_str()));
    match cfg.refine_selection {
        Some(selection) => {
            out.json_field(4, "refine_top_k", selection.top_k);
        }
        None => {
            let _ = writeln!(out, "    \"refine_top_k\": null,");
        }
    }
    out.json_field(4, "host_budget_bytes", cfg.host_budget_bytes);
    out.json_field(4, "device_budget_bytes", cfg.device_budget_bytes);
    let cuda_devices: &[i32] = if cfg.backend == BackendKind::Cuda {
        &cfg.devices
    } else {
        &[]
    };
    out.json_field(4, "devices", cuda_devices.len());
    let _ = writeln!(out, "    \"device_ordinals\": {:?},", cuda_devices);
    out.json_field(4, "max_inflight_per_device", cfg.max_inflight);
    let _ = writeln!(
        out,
        "    \"routing\": {}",
        json_escape(if cfg.backend != BackendKind::Cuda {
            "cpu"
        } else if cfg.devices.len() > 1 {
            match cfg.partition {
                PartitionMode::Static => "static-estimated-work-shards",
                PartitionMode::WorkQueue => "dynamic-work-queue",
            }
        } else {
            "single-device"
        })
    );
    let _ = writeln!(out, "  }},");
    let _ = writeln!(out, "  \"accounting\": {{");
    out.json_field(4, "tasks_total", outcome.records.len());
    let _ = writeln!(out, "    \"completed\": {completed},");
    let _ = writeln!(out, "    \"failed\": {failed},");
    let _ = writeln!(out, "    \"cancelled\": {cancelled},");
    out.json_field(4, "pipeline_drained", outcome.drained);
    let _ = writeln!(
        out,
        "    \"credits_released\": {}",
        outcome.credits_released
    );
    let _ = writeln!(out, "  }},");
    let _ = writeln!(out, "  \"grid_cache\": {{");
    out.json_field(4, "hits", s.grid_cache_hits);
    out.json_field(4, "misses", s.grid_cache_misses);
    out.json_field(4, "evictions", s.grid_evictions);
    out.json_field(4, "build_failures", s.grid_build_failures);
    let _ = writeln!(
        out,
        "    \"grid_build_ms_total\": {:.3}",
        finite(s.grid_build_ms)
    );
    let _ = writeln!(out, "  }},");
    let mut retries = if s.workspace_oom_exact_retries == 0 {
        String::new()
    } else {
        format!(
            "\"workspace_oom_exact_retries\": {}, ",
            s.workspace_oom_exact_retries
        )
    };
    if s.grid_oom_exact_retries != 0 {
        use std::fmt::Write as _;
        let _ = write!(
            retries,
            "\"grid_oom_exact_retries\": {}, ",
            s.grid_oom_exact_retries
        );
    }
    let _ = writeln!(
        out,
        "  \"batches\": {{ \"dispatched\": {}, \"max_tasks\": {}, \"packed_launches\": {}, \"packed_tasks\": {}, \"ragged_packed_launches\": {}, \"workspace_reuses\": {}, \"workspace_oom_splits\": {}, {retries}\"slot_refills\": {}, \"ready_bypasses\": {}, \"peak_pending_chunks\": {}, \"peak_estimated_workspace_bytes\": {} }},",
        s.batches, s.max_batch_tasks, s.packed_launches, s.packed_tasks, s.ragged_launches, s.workspace_reuses, s.workspace_oom_splits, s.slot_refills, s.ready_bypasses, s.peak_pending, s.peak_workspace_bytes
    );
    let _ = writeln!(out, "  \"total_ms\": {:.3},", finite(total_ms));
    if cfg.profile_stages {
        let wp = s.workspace_profile;
        if wp.fresh_attempts > 0 || wp.rebind_attempts > 0 {
            let _ = writeln!(out, concat!(
                "  \"resident_workspace_profile\": {{\"fresh_attempts\": {}, \"fresh_failures\": {}, ",
                "\"rebind_attempts\": {}, \"rebind_failures\": {}, \"idle_discards\": {}, \"peak_idle_estimated_bytes\": {}, ",
                "\"peak_retired_count\": {}, \"peak_retired_estimated_bytes\": {}, \"retired_flushes\": {}}},"),
                wp.fresh_attempts, wp.fresh_failures, wp.rebind_attempts, wp.rebind_failures,
                wp.idle_discards, wp.peak_idle_bytes, wp.peak_retired_count, wp.peak_retired_bytes, wp.retired_flushes);
        }
        write_wave_history(out, &s.waves);
        out.json_field(2, "scheduler_drain_samples", s.drain_samples);
        if s.drain_samples > 0 {
            let d = s.drain_max;
            let _ = writeln!(out, concat!(
                "  \"scheduler_drain_max\": {{\"unfinished\": {}, \"running_batches\": {}, ",
                "\"occupied_slots\": {}, \"grid_pins\": {}, \"pending_loads\": {}, \"work_bytes\": {}}},"),
                d.unfinished, d.running_batches, d.occupied_slots, d.grid_pins, d.pending_loads, d.work_bytes);
        } else {
            out.json_field(2, "scheduler_drain_max", "null");
            out.json_field(2, "scheduler_drain_reason", "\"no-scheduler-samples\"");
        }
        out.json_field(2, "ready_wait_attempts", s.ready_wait_attempts);
        if s.ready_wait_attempts > 0 {
            out.json_field(
                2,
                "max_ready_wait_ms",
                s.max_ready_wait.as_secs_f64() * 1000.0,
            );
        } else {
            out.json_field(2, "max_ready_wait_ms", "null");
            out.json_field(2, "ready_wait_reason", "\"no-dispatched-attempts\"");
        }
        if cfg.devices.len() <= 1 {
            out.json_field(
                2,
                "managed_host_charge_peak_bytes",
                s.managed_host_charge_peak_bytes,
            );
        }
        if let Some(samples) = &cfg.recovery_profile.0 {
            let _ = write!(out, "  \"recovery_profile\": {{");
            if let Ok(map) = samples.lock() {
                for (i, (name, sample)) in map.iter().enumerate() {
                    let sep = if i == 0 { "\n" } else { ",\n" };
                    let _ = write!(
                        out,
                        "{sep}    \"{name}\": {{\"count\": {}, \"ms\": {:.6}}}",
                        sample.count,
                        sample.elapsed.as_secs_f64() * 1000.0
                    );
                }
            }
            let _ = writeln!(out, "\n  }},");
        }
        let _ = write!(out, "  \"stage_profile_ms\": {{");
        for (index, (stage, elapsed)) in s.stage_profile.iter().enumerate() {
            let separator = if index == 0 { "\n" } else { ",\n" };
            let _ = write!(
                out,
                "{separator}    \"{stage}\": {:.6}",
                elapsed.as_secs_f64() * 1000.0
            );
        }
        let _ = writeln!(out, "\n  }},");
    }
    let _ = writeln!(out, "  \"stage_timing_ms\": {{");
    let _ = writeln!(
        out,
        "    \"prepare_ms_total\": {:.3},",
        finite(telemetry.prepare_ms_total)
    );
    let _ = writeln!(
        out,
        "    \"grid_build_ms_total\": {:.3},",
        finite(telemetry.grid_build_ms_total)
    );
    let _ = writeln!(
        out,
        "    \"grid_build_failed_ms_total\": {:.3},",
        finite(s.grid_build_failed_ms)
    );
    let _ = writeln!(
        out,
        "    \"search_ms_total\": {:.3},",
        finite(telemetry.search_ms_total)
    );
    let _ = writeln!(
        out,
        "    \"refine_direct_ms_total\": {:.3},",
        finite(telemetry.refine_direct_ms_total)
    );
    // Additive: present only when the empirical stage ran, so default batch
    // manifests keep their exact shape.
    if telemetry.has_empirical() {
        let _ = writeln!(
            out,
            "    \"empirical_ms_total\": {:.3},",
            finite(telemetry.empirical_ms_total)
        );
    }
    let _ = writeln!(
        out,
        "    \"write_ms_total\": {:.3},",
        finite(telemetry.write_ms_total)
    );
    let _ = writeln!(
        out,
        "    \"task_phases_ms_total\": {:.3},",
        finite(telemetry.task_phases_ms_total)
    );
    let _ = writeln!(
        out,
        "    \"pipeline_overhead_ms\": {:.3},",
        finite(telemetry.pipeline_overhead_ms)
    );
    let _ = writeln!(
        out,
        "    \"cuda_kernel_ms_total\": {:.3},",
        finite(telemetry.cuda_kernel_ms_total)
    );
    let _ = writeln!(
        out,
        "    \"cuda_htod_ms_total\": {:.3},",
        finite(telemetry.cuda_htod_ms_total)
    );
    let _ = writeln!(
        out,
        "    \"cuda_dtoh_ms_total\": {:.3},",
        finite(telemetry.cuda_dtoh_ms_total)
    );
    let _ = writeln!(
        out,
        "    \"cuda_grid_kernel_ms_total\": {:.3},",
        finite(telemetry.cuda_grid_kernel_ms_total)
    );
    out.json_field(4, "total_evaluations", telemetry.total_evaluations);
    let _ = writeln!(
        out,
        "    \"tasks_with_unknown_evaluations\": {},",
        outcome
            .records
            .iter()
            .filter(|r| !r.evaluations_complete)
            .count()
    );
    out.json_field(
        4,
        "direct_refine_evaluations",
        telemetry.direct_refine_evaluations,
    );
    if telemetry.has_empirical() {
        out.json_field(4, "empirical_evaluations", telemetry.empirical_evaluations);
    }
    let _ = writeln!(
        out,
        "    \"throughput_tasks_per_sec\": {:.3},",
        finite(telemetry.throughput_tasks_per_sec)
    );
    let _ = writeln!(
        out,
        "    \"throughput_evaluations_per_sec\": {:.3}",
        finite(telemetry.throughput_evaluations_per_sec)
    );
    let _ = writeln!(out, "  }},");
    let _ = writeln!(out, "  \"ligand_buckets\": [");
    for (idx, b) in telemetry.buckets.iter().enumerate() {
        let trailing = if idx + 1 < telemetry.buckets.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "    {{ \"bucket\": {}, \"tasks_total\": {}, \"completed\": {}, \"failed\": {}, \
             \"cancelled\": {}, \"grid_cache_hits\": {}, \"grid_cache_misses\": {}, \
             \"atoms_min\": {}, \"atoms_max\": {}, \"torsions_min\": {}, \"torsions_max\": {}, \
             \"total_evaluations\": {}, \"direct_refine_evaluations\": {}, \"prepare_ms_total\": {:.3}, \"grid_build_ms_total\": {:.3}, \
             \"search_ms_total\": {:.3}, \"refine_direct_ms_total\": {:.3}, \"write_ms_total\": {:.3}, \"total_ms_total\": {:.3}, \
             \"cuda_kernel_ms_total\": {:.3}, \"mean_task_ms\": {:.3}, \"p95_task_ms\": {:.3}, \
             \"max_task_ms\": {:.3}, \"tasks_per_sec\": {:.3}, \"evaluations_per_sec\": {:.3} }}{trailing}",
            json_escape(&b.bucket),
            b.tasks_total,
            b.completed,
            b.failed,
            b.cancelled,
            b.grid_cache_hits,
            b.grid_cache_misses,
            opt_json_usize(b.atoms_min),
            opt_json_usize(b.atoms_max),
            opt_json_usize(b.torsions_min),
            opt_json_usize(b.torsions_max),
            b.total_evaluations,
            b.direct_refine_evaluations,
            finite(b.prepare_ms_total),
            finite(b.grid_build_ms_total),
            finite(b.search_ms_total),
            finite(b.refine_direct_ms_total),
            finite(b.write_ms_total),
            finite(b.total_ms_total),
            finite(b.cuda_kernel_ms_total),
            finite(b.mean_task_ms),
            finite(b.p95_task_ms),
            finite(b.max_task_ms),
            finite(b.tasks_per_sec),
            finite(b.evaluations_per_sec),
        );
    }
    let _ = writeln!(out, "  ],");
    let _ = writeln!(out, "  \"tasks\": [");
    for (index, (def, record)) in tasks.iter().zip(&outcome.records).enumerate() {
        let trailing = if index + 1 < tasks.len() { "," } else { "" };
        let score = record
            .best_score
            .map_or_else(|| "null".to_owned(), |v| format!("{:.6}", finite(v)));
        let _ = writeln!(
            out,
            "    {{ \"task_id\": {}, \"status\": {}, \"failure_kind\": {}, \"message\": {}, \
             \"best_reported_score\": {}, \"modes_written\": {}, \"total_evaluations\": {}, \"direct_refine_evaluations\": {}, \
             \"grid_cache\": {}, \"attempts\": {}, \"ligand_atoms\": {}, \"torsions\": {}, \
             \"ligand_bucket\": {}, \"prepare_ms\": {:.3}, \"grid_build_ms\": {:.3}, \
             \"search_ms\": {:.3}, \"refine_direct_ms\": {:.3}, \"write_ms\": {:.3}, {}\"cuda_kernel_ms\": {}, \
             \"cuda_htod_ms\": {}, \"cuda_dtoh_ms\": {}, \"cuda_grid_kernel_ms\": {}, \
             \"total_ms\": {:.3}, \"seed\": {}, \"receptor\": {}, \"ligand\": {}, \"device_ordinal\": {}, \
             \"evaluations_complete\": {}, \"artifact_dir\": {} }}{trailing}",
            json_escape(&record.id),
            json_escape(record.status),
            json_escape(record.failure_kind),
            json_escape(&record.message),
            score,
            record.modes_written,
            record.total_evaluations,
            record.direct_refine_evaluations,
            json_escape(record.cache.as_str()),
            record.attempts,
            opt_json_usize(record.ligand_atoms),
            opt_json_usize(record.torsions),
            json_escape(&record.ligand_bucket),
            finite(record.prepare_ms),
            finite(record.grid_build_ms),
            finite(record.search_ms),
            finite(record.refine_direct_ms),
            finite(record.write_ms),
            if record.empirical_evaluations > 0 || record.empirical_ms > 0.0 {
                format!(
                    "\"empirical_evaluations\": {}, \"empirical_ms\": {:.3}, ",
                    record.empirical_evaluations,
                    finite(record.empirical_ms)
                )
            } else {
                String::new()
            },
            opt_json_ms(record.cuda_timings.map(|c| c.kernel_ms)),
            opt_json_ms(record.cuda_timings.map(|c| c.htod_ms)),
            opt_json_ms(record.cuda_timings.map(|c| c.dtoh_ms)),
            opt_json_ms(record.cuda_timings.map(|c| c.grid_kernel_ms)),
            finite(record.total_ms),
            def.dock.seed,
            json_escape(&def.dock.receptor_path),
            json_escape(&def.dock.ligand_path),
            outcome.assigned_devices[index].map_or_else(|| "null".to_owned(), |n| n.to_string()),
            record.evaluations_complete,
            if record.has_artifacts() && !cfg.db_requested {
                json_escape(&format!("tasks/{}", def.id))
            } else {
                "null".to_owned()
            },
        );
    }
    let _ = writeln!(out, "  ]");
    let _ = writeln!(out, "}}");
}

fn publish_streamed(
    out_dir: &Path,
    name: &str,
    emit: impl FnOnce(&mut dyn std::fmt::Write) -> std::fmt::Result,
) -> Result<(), ManifestWriteError> {
    stream_atomic_artifact(
        out_dir,
        name,
        |file| file,
        |from, to| fs::rename(from, to),
        emit,
    )
}

/// Read at most `cap` bytes (one extra byte detects overflow), so streams and
/// growing files cannot bypass the size limit.
fn read_manifest_bounded<R: std::io::Read>(
    reader: R,
    cap: u64,
    label: &str,
) -> Result<String, (u8, String)> {
    use std::io::Read;
    let mut bytes = Vec::new();
    reader
        .take(cap.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| exec_err(format!("cannot read {label}: {e}")))?;
    if bytes.len() as u64 > cap {
        return Err(usage_err(format!("{label}: manifest exceeds {cap} bytes")));
    }
    String::from_utf8(bytes)
        .map_err(|e| usage_err(format!("cannot read {label} as UTF-8 text: {e}")))
}

fn check_legacy_output(
    cfg: &ScreenArgs,
    root: &Path,
    tasks: &[TaskDef],
) -> Result<(), (u8, String)> {
    if journal::is_journal_root(root).map_err(exec_err)? {
        return Err(usage_err(
            "screen journal root requires --resume and cannot be overwritten",
        ));
    }
    check_output_dir_writable(
        root,
        &["batch_summary.tsv", "batch_manifest.json"],
        cfg.overwrite,
    )
    .map_err(|e| usage_err(e.to_string()))?;
    if root.join("results.parquet").symlink_metadata().is_ok() {
        return Err(usage_err(
            "existing results.parquet requires a new output directory",
        ));
    }
    if cfg.db_requested {
        if root.join("tasks").symlink_metadata().is_ok() {
            return Err(usage_err(
                "--result-db requires a fresh directory without tasks/",
            ));
        }
        return Ok(());
    }
    for task in tasks {
        check_output_dir_writable(
            Path::new(&task.dock.out_dir),
            &SCREEN_OUTPUT_FILES,
            cfg.overwrite,
        )
        .map_err(|e| usage_err(e.to_string()))?;
    }
    Ok(())
}

fn recovered_result(failed: usize, total: usize) -> Result<(), (u8, String)> {
    println!("Verified finalized screen journal for {total} tasks");
    if failed > 0 {
        return Err(exec_err(format!(
            "{failed} of {total} tasks did not complete; see batch_summary.tsv"
        )));
    }
    Ok(())
}

/// Admit the batch against the shared Parquet caps. Canonical runs also record
/// each JSON box identity, using `None` when a box cannot load so the task
/// terminates through normal preparation.
fn parquet_preflight(
    tasks: &[TaskDef],
    canonical: bool,
) -> Result<result_dataset::screen::Admitted, (u8, String)> {
    if tasks.len() > parquet::MAX_TASKS {
        return Err(usage_err(format!(
            "screen --parquet-dir supports at most {} tasks",
            parquet::MAX_TASKS
        )));
    }

    let mut inputs: BTreeMap<&String, Option<parquet::InputSize>> = BTreeMap::new();
    let mut capacity = parquet::Capacity::default();
    let mut boxes: BTreeMap<String, Option<String>> = BTreeMap::new();
    for task in tasks {
        let dock = &task.dock;
        if canonical {
            if let BoxSpec::JsonFile(path) = &dock.box_spec {
                boxes
                    .entry(path.clone())
                    .or_insert_with(|| result_dataset::screen::json_box_identity(path));
            }
        }
        for path in [&dock.receptor_path, &dock.ligand_path] {
            inputs.entry(path).or_insert_with(|| {
                // The usual screen preparation reports unreadable or invalid
                // inputs as terminal task failures.
                fd_chem::molecule::load_prepared_files(Path::new(path))
                    .ok()
                    .as_ref()
                    .map(parquet::InputSize::from_snapshot)
            });
        }
        if let (Some(receptor), Some(ligand)) =
            (&inputs[&dock.receptor_path], &inputs[&dock.ligand_path])
        {
            capacity
                .add_pair(receptor, ligand, dock.num_modes)
                .map_err(|err| usage_err(format!("task '{}': {err}", task.id)))?;
        }
    }
    Ok(result_dataset::screen::Admitted {
        prepared: inputs
            .into_iter()
            .map(|(path, size)| (path.clone(), size))
            .collect(),
        boxes,
    })
}

/// Terminal facts of one task for the canonical writer.
fn canonical_terminal<'a>(
    cfg: &ScreenArgs,
    task: &'a TaskDef,
    record: &'a TaskRecord,
    prior_attempts: Vec<Option<u64>>,
) -> Result<result_dataset::screen::Terminal<'a>, Box<dyn std::error::Error>> {
    check_terminal_id(task, record)?;
    Ok(terminal_facts(cfg, task, record, prior_attempts))
}

fn check_terminal_id(task: &TaskDef, record: &TaskRecord) -> Result<(), &'static str> {
    if task.id != record.id {
        return Err("screen terminal record does not match its manifest task");
    }
    Ok(())
}

/// `canonical_terminal` for a pair that already passed `check_terminal_id`.
fn terminal_facts<'a>(
    cfg: &ScreenArgs,
    task: &'a TaskDef,
    record: &'a TaskRecord,
    prior_attempts: Vec<Option<u64>>,
) -> result_dataset::screen::Terminal<'a> {
    let budget = |value: BudgetValue| match value {
        BudgetValue::Auto => "auto".to_owned(),
        BudgetValue::Explicit(n) => n.to_string(),
    };
    {
        let dock = &task.dock;
        let mut policy = BTreeMap::new();
        for (key, value) in [
            ("backend", dock.backend.as_str().to_owned()),
            ("scoring_profile", dock.scoring.as_str().to_owned()),
            ("optimizer", cfg.requested_optimizer().to_owned()),
            (
                "search_strategy",
                dock.search_strategy.strategy_id_str().to_owned(),
            ),
            ("refine_direct", cfg.refine_direct.as_str().to_owned()),
            ("rmsd_metric", dock.rmsd_metric.as_str().to_owned()),
            ("spacing_angstrom", dock.spacing.to_string()),
            ("num_modes", dock.num_modes.to_string()),
            ("chains_requested", dock.exhaustiveness.to_string()),
            ("mc_steps", budget(dock.mc_steps)),
            ("local_evals", budget(dock.local_evals)),
        ] {
            policy.insert(key.to_owned(), value);
        }
        result_dataset::screen::Terminal {
            id: &task.id,
            ordinal: task.ordinal,
            completed: record.status == "completed",
            cancelled: record.status == "cancelled",
            kind: record.failure_kind,
            search_evaluations: record.total_evaluations,
            direct_evaluations: record.direct_refine_evaluations,
            evaluations_complete: record.evaluations_complete,
            prior_attempts,
            receptor_path: &dock.receptor_path,
            ligand_path: &dock.ligand_path,
            requested_box: match &dock.box_spec {
                BoxSpec::JsonFile(path) => result_dataset::screen::RequestedBox::Json(path),
                BoxSpec::Explicit { center, size } => {
                    result_dataset::screen::RequestedBox::Explicit([
                        center.x, center.y, center.z, size.x, size.y, size.z,
                    ])
                }
            },
            seed: dock.seed,
            requested_modes: dock.num_modes,
            policy,
        }
    }
}

fn publish_parquet(
    preview: parquet::Shared,
    cfg: &ScreenArgs,
    tasks: &[TaskDef],
    records: &[TaskRecord],
    all_completed: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut preview = Arc::into_inner(preview)
        .ok_or("screen Parquet collector still has active writers")?
        .into_inner()
        .map_err(|_| "screen Parquet collector failed")?;
    if preview.is_canonical() {
        // Every pair is checked before the writer consumes any of them.
        if tasks.len() != records.len() {
            return Err("screen terminal records do not cover the manifest".into());
        }
        for (task, record) in tasks.iter().zip(records) {
            check_terminal_id(task, record)?;
        }
        // Completed tasks and `no_valid_pose` runs are matched with the run
        // record captured at their finalization. One descriptor lives at a time.
        return preview.publish_canonical(
            tasks
                .iter()
                .zip(records)
                .map(|(task, record)| terminal_facts(cfg, task, record, Vec::new())),
        );
    }
    for (task, record) in tasks.iter().zip(records) {
        if task.id != record.id {
            return Err("screen terminal record does not match its manifest task".into());
        }
        if record.has_artifacts() {
            continue;
        }
        let dock = &task.dock;
        parquet::FailedTask {
            id: &task.id,
            ordinal: task.ordinal,
            status: record.status,
            scoring: dock.scoring.as_str(),
            optimizer: cfg.requested_optimizer(),
            strategy: dock.search_strategy.strategy_id_str(),
            refine_direct: cfg.refine_direct.as_str(),
            rmsd_metric: dock.rmsd_metric.as_str(),
            seed: dock.seed,
            spacing: dock.spacing,
            modes: dock.num_modes,
            chains: dock.exhaustiveness,
            search_evaluations: record.total_evaluations,
            evaluations_complete: record.evaluations_complete,
            refine_evaluations: record.direct_refine_evaluations,
            grid_ms: record.grid_build_ms,
            search_ms: record.search_ms,
            refine_ms: record.refine_direct_ms,
            kind: record.failure_kind,
            message: &record.message,
        }
        .record(&mut preview)?;
    }
    preview.publish(tasks.len(), all_completed)
}

/// Moves the items `pending` accepts to the front, in their original order, and
/// returns how many there are. The order of the remaining items is unspecified.
fn lead_pending<T, E>(
    items: &mut [T],
    mut pending: impl FnMut(&mut T) -> Result<bool, E>,
) -> Result<usize, E> {
    let mut lead = 0;
    for index in 0..items.len() {
        if pending(&mut items[index])? {
            items.swap(lead, index);
            lead += 1;
        }
    }
    Ok(lead)
}

pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    let started = Instant::now();
    if args.iter().any(|arg| arg == "--merge-shards") {
        return screen_journal::merge_args(args);
    }
    let mut cfg = parse_args(args)?;
    let manifest_path = PathBuf::from(&cfg.manifest);
    let file = fs::File::open(&manifest_path)
        .map_err(|e| exec_err(format!("cannot read {}: {e}", cfg.manifest)))?;
    if let Ok(meta) = file.metadata() {
        if meta.len() > MAX_MANIFEST_BYTES {
            return Err(usage_err(format!(
                "{}: manifest exceeds {MAX_MANIFEST_BYTES} bytes",
                cfg.manifest
            )));
        }
    }
    let text = read_manifest_bounded(file, MAX_MANIFEST_BYTES, &cfg.manifest)?;
    let base = manifest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    // A shard validates and counts the whole manifest, then keeps only its own
    // tasks while the journal plan covers every row (see `plan_shard`).
    let sharded = cfg.shard_count > 1;
    let (mut tasks, total) = if sharded {
        (Vec::new(), count_manifest(&text, &base, &cfg)?)
    } else {
        let tasks = parse_manifest(&text, &base, &cfg)?;
        let total = tasks.len();
        (tasks, total)
    };
    // Refuse outside the overlap scope before creating any output.
    if cfg.verify_overlap.is_some() {
        screen_overlap::check_scope(tasks.iter(), cfg.overlap_receptor_limit)?;
        screen_overlap::partition(&cfg, tasks.iter())?;
    }
    // Only a shard needs the manifest text again, for the plan pass.
    let text = sharded.then_some(text);
    if let Some(path) = &cfg.parquet_dir {
        let admitted = parquet_preflight(&tasks, cfg.canonical_results)?;
        cfg.parquet_preview = Some(
            if cfg.canonical_results {
                parquet::Preview::new_canonical(path.clone(), admitted)
            } else {
                parquet::Preview::new(path.clone())
            }
            .map_err(exec_err)?,
        );
    }
    let available_cores = std::thread::available_parallelism().map_or(1, usize::from);
    cfg.configure_output_worker(total, available_cores);

    if cfg.devices.len() > 1 && cfg.host_budget_bytes / (cfg.devices.len() as u64) < 1024 * 1024 {
        return Err(usage_err(
            "host budget must provide at least one MiB per selected device",
        ));
    }

    let out_dir = PathBuf::from(&cfg.out_dir);
    if cfg.resume
        && (!cfg.db_requested || !journal::has_journal_log(&out_dir).map_err(exec_err)?)
        && out_dir.join("results.parquet").symlink_metadata().is_ok()
    {
        return Err(usage_err("cannot resume a result database directory"));
    }
    let mut restored = BTreeMap::new();
    let pending = if cfg.resume {
        let plan = if sharded {
            let manifest = text.as_deref().unwrap_or_default();
            let (plan, own) = screen_journal::plan_shard(&cfg, manifest, &base, total)?;
            tasks = own;
            plan
        } else {
            let mut plan = screen_journal::plan(&cfg, &mut tasks)?;
            if cfg.use_pinned_inputs() && tasks.iter().any(|t| t.pins.is_none()) {
                return Err(exec_err(
                    "--verify-overlap requires pinned receptor and box inputs",
                ));
            }
            if let Some(root) = &cfg.retry_source {
                result_dataset::check_destination_separate(root, &out_dir)
                    .map_err(|e| usage_err(e.replace("--parquet-dir", "--retry-failed")))?;
                let source = journal::Journal::retry_source(root, &plan).map_err(exec_err)?;
                let mut retry = Vec::new();
                for mut task in tasks {
                    let row = source
                        .terminal(task.ordinal)
                        .filter(|r| r.id == task.id)
                        .ok_or_else(|| exec_err("retry source task mismatch"))?;
                    if row
                        .record()
                        .map_err(exec_err)?
                        .string("status")
                        .map_err(exec_err)?
                        == "failed"
                    {
                        task.ordinal = retry.len();
                        retry.push(task);
                    }
                }
                if retry.is_empty() {
                    return Err(usage_err("no failed tasks to retry"));
                }
                tasks = retry;
                plan.total = tasks.len();
                let head = source.retry_head();
                cfg.retry_head = Some(head);
                plan.digest =
                    fd_optim::cache::CacheKeyBuilder::new(fd_optim::cache::CacheLevel::Input)
                        .bytes("retry_parent", head.as_bytes())
                        .bytes("parent_request", plan.digest.as_bytes())
                        .finish();
            }
            plan
        };
        if let Some(path) = cfg.parquet_dir.as_deref().filter(|_| cfg.canonical_results) {
            // A new journal never adopts an existing dataset: refuse before
            // creating any output. A root without a journal log (even with a
            // private directory left by an interrupted header) starts a new
            // journal; an existing journal decides below.
            if !journal::has_journal_log(&out_dir).map_err(exec_err)? {
                result_dataset::check_destination(path, &out_dir).map_err(usage_err)?;
            }
        }
        let mut journal = {
            let expected: Vec<_> = tasks
                .iter()
                .map(|task| (task.ordinal, task.id.as_str()))
                .collect();
            journal::Journal::open(&out_dir, &plan, &expected).map_err(exec_err)?
        };
        journal.profile = cfg.recovery_profile.clone();
        if let Some(preview) = &cfg.parquet_preview {
            if journal.is_canonical() {
                parquet::Preview::bind_journal(preview, journal.run_id()).map_err(|e| {
                    exec_err(format!("cannot bind the canonical result collector ({e})"))
                })?;
            }
        }
        if let Some(failed) = screen_journal::recover(&cfg, &journal, &tasks).map_err(exec_err)? {
            if cfg.progress.is_some() {
                Progress::new(tasks.len(), tasks.len(), tasks.len() - failed).report(true);
            }
            return recovered_result(failed, tasks.len());
        }
        if let Some(path) = cfg
            .parquet_dir
            .as_deref()
            .filter(|_| journal.is_canonical())
        {
            // Not yet finalized: a dataset already at the destination has no
            // durable commitment and is never adopted or replaced.
            result_dataset::check_destination(path, &out_dir).map_err(usage_err)?;
        }
        let pending = lead_pending(&mut tasks, |task| {
            if let Some(terminal) = journal.terminal(task.ordinal) {
                restored.insert(
                    task.ordinal,
                    screen_journal::decode(terminal).map_err(exec_err)?,
                );
                return Ok(false);
            }
            task.journal_attempt = journal.next_attempt(task.ordinal);
            task.dock.out_dir = journal
                .stage_path(task.ordinal, task.journal_attempt)
                .to_string_lossy()
                .into_owned();
            Ok::<_, (u8, String)>(true)
        })?;
        if cfg.db_requested {
            cfg.result_db = Some(result_db::resume(&journal, &restored).map_err(exec_err)?);
        }
        cfg.journal = Some(std::sync::Arc::new(std::sync::Mutex::new(journal)));
        pending
    } else {
        check_legacy_output(&cfg, &out_dir, &tasks)?;
        tasks.len()
    };
    if let Some(progress) = &cfg.progress {
        let completed = restored
            .values()
            .filter(|(r, _)| r.status == "completed")
            .count();
        let mut p = progress.lock().expect("progress before workers");
        *p = Progress::new(tasks.len(), restored.len(), completed);
        if pending > 0 {
            p.report(false);
        }
    }
    let pending = &tasks[..pending];

    if !pending.is_empty() && cfg.backend == BackendKind::Cuda && cfg.devices.len() > 1 {
        let visible = probe_cuda_devices()
            .map_err(|error| exec_err(format!("CUDA device discovery failed: {error}")))?;
        for &ordinal in &cfg.devices {
            if !visible.iter().any(|device| device.ordinal == ordinal) {
                return Err(exec_err(format!("CUDA ordinal {ordinal} is not visible")));
            }
        }
    }
    let session = match cfg.backend {
        _ if pending.is_empty() => None,
        BackendKind::Cpu => None,
        BackendKind::Cuda if cfg.devices.len() > 1 => None,
        BackendKind::Cuda => Some(CudaSession::new(cfg.device_ordinal).map_err(|err| {
            exec_err(format!(
                "CUDA backend initialization failed on device {}: {err} (CPU fallback is disabled)",
                cfg.device_ordinal
            ))
        })?),
    };

    // A legacy run shares the same root exclusion as a journaled run. The
    // first check above preserves usage-error precedence over CUDA discovery.
    let _legacy_run = if cfg.resume {
        None
    } else {
        let guard = journal::lock_legacy(&out_dir).map_err(exec_err)?;
        check_legacy_output(&cfg, &out_dir, &tasks)?;
        guard
    };

    // A failed or no-pose task must never leave a stale completion.
    if cfg.overwrite {
        remove_stale_artifacts(&out_dir, &["batch_manifest.json", "batch_summary.tsv"])?;
        for def in &tasks {
            remove_stale_artifacts(Path::new(&def.dock.out_dir), &SCREEN_OUTPUT_FILES)?;
        }
    }

    if cfg.db_requested && !cfg.resume {
        match cfg.pose_store {
            PoseStoreMode::Text => {
                cfg.result_db = Some(
                    result_db::open_text(&out_dir, cfg.dump_empirical_pool).map_err(exec_err)?,
                );
            }
            PoseStoreMode::Dof => {
                cfg.result_db_dof = Some(result_db::open_dof(&out_dir).map_err(exec_err)?);
            }
        }
    }
    cfg.configure_parallel_output(pending.len(), available_cores);
    let mut outcome = if pending.is_empty() {
        Outcome {
            records: Vec::new(),
            assigned_devices: Vec::new(),
            stats: Stats::default(),
            credits_released: true,
            drained: true,
        }
    } else if cfg.devices.len() > 1 {
        let open_session = |ordinal| {
            CudaSession::new(ordinal)
                .map(Some)
                .map_err(|e| e.to_string())
        };
        match cfg.partition {
            PartitionMode::Static => drive_multi(&cfg, pending, open_session)?,
            PartitionMode::WorkQueue => drive_dynamic(&cfg, pending, open_session)?,
        }
    } else {
        drive(&cfg, pending, session.as_ref())?
    };
    if let Some(db) = &cfg.result_db {
        for record in outcome.records.iter().filter(|r| !r.has_artifacts()) {
            result_db::append(db, record, &BTreeMap::new()).map_err(exec_err)?;
        }
        for (record, _) in restored.values().filter(|(r, _)| !r.has_artifacts()) {
            result_db::append(db, record, &BTreeMap::new()).map_err(exec_err)?;
        }
        cfg.db_digest = Some(result_db::publish(db, tasks.len()).map_err(exec_err)?);
    }
    if let Some(db) = &cfg.result_db_dof {
        for record in outcome.records.iter().filter(|r| r.status != "completed") {
            result_db::append_dof(
                db,
                record,
                None,
                cfg.seed,
                cfg.backend.as_str(),
                cfg.optimizer.as_str(),
            )
            .map_err(exec_err)?;
        }
        cfg.dof_digests = Some(result_db::publish_dof(db, tasks.len()).map_err(exec_err)?);
    }
    // Final reconciliation revisits journal commits. Count the final outcome
    // directly after publication, including workers unavailable before launch.
    let progress = cfg.progress.take().is_some();
    let reused = restored.len();
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let invocation_rates = (reused > 0).then(|| {
        let completed = outcome
            .records
            .iter()
            .filter(|r| r.status == "completed")
            .count();
        let evaluations = outcome
            .records
            .iter()
            .map(|r| r.total_evaluations)
            .sum::<usize>();
        let accounted_ms = outcome
            .records
            .iter()
            .map(|r| finite(r.total_ms))
            .sum::<f64>()
            + finite(outcome.stats.grid_build_failed_ms);
        (completed, evaluations, accounted_ms)
    });
    if cfg.resume {
        for ((def, record), device) in pending
            .iter()
            .zip(outcome.records.drain(..))
            .zip(outcome.assigned_devices.drain(..))
        {
            let record = screen_journal::commit(&cfg, def, record, device)?;
            restored.insert(def.ordinal, (record, device));
        }
        if restored.len() != tasks.len() {
            return Err(exec_err(
                "journal outcome does not cover the expected task plan",
            ));
        }
        (outcome.records, outcome.assigned_devices) = restored.into_values().unzip();
        // Records are in ordinal order again; every later consumer pairs them
        // with tasks by position.
        tasks.sort_unstable_by_key(|task| task.ordinal);
    }
    let mut telemetry = summarize_telemetry(&outcome, total_ms);
    if let Some((completed, evaluations, accounted_ms)) = invocation_rates {
        let elapsed_seconds = total_ms / 1000.0;
        telemetry.throughput_tasks_per_sec = completed as f64 / elapsed_seconds;
        telemetry.throughput_evaluations_per_sec = evaluations as f64 / elapsed_seconds;
        telemetry.pipeline_overhead_ms = (total_ms - accounted_ms).max(0.0);
    }
    if let Some(shared) = &cfg.journal {
        let mut summary = String::new();
        write_summary_tsv(&mut summary, &tasks, &outcome.records, cfg.db_requested)
            .expect("writing to String");
        let mut batch = format_batch_json(&cfg, &tasks, &outcome, &telemetry, total_ms);
        let mut journal = shared
            .lock()
            .map_err(|_| exec_err("screen journal coordinator failed"))?;
        let failed = outcome
            .records
            .iter()
            .filter(|r| r.status != "completed")
            .count();
        batch.insert_str(
            2,
            &format!(
                "  \"journal\": {},\n  \"verified_tasks_reused\": {reused},\n",
                journal.batch_binding()
            ),
        );
        if let Some(digest) = cfg.db_digest {
            let publish = journal.db_publisher();
            journal
                .finish_with(&summary, &batch, failed, Some(digest), publish)
                .map_err(exec_err)?;
            journal.db_cleanup().map_err(exec_err)?;
        } else if journal.is_canonical() {
            let destination = cfg
                .parquet_dir
                .as_deref()
                .ok_or_else(|| exec_err("canonical journal requires --parquet-dir"))?;
            let run_id = journal.run_id().to_owned();
            let preflight = screen_journal::measured_preflight(&cfg, &tasks).map_err(exec_err)?;
            let digest =
                screen_journal::stage_dataset(destination, &journal, tasks.len(), &preflight)
                    .map_err(exec_err)?;
            journal
                .finish_with(&summary, &batch, failed, Some(digest), |digest| {
                    screen_journal::adopt_dataset(destination, &run_id, digest, None)
                })
                .map_err(exec_err)?;
        } else {
            journal.finish(&summary, &batch, failed).map_err(exec_err)?;
        }
    } else {
        publish_streamed(&out_dir, "batch_summary.tsv", |out| {
            write_summary_tsv(out, &tasks, &outcome.records, cfg.db_requested)
        })
        .map_err(exec_err)?;
        publish_streamed(&out_dir, "batch_manifest.json", |out| {
            write_batch_json(out, &cfg, &tasks, &outcome, &telemetry, total_ms);
            Ok(())
        })
        .map_err(exec_err)?;
    }

    let completed = outcome
        .records
        .iter()
        .filter(|r| r.status == "completed")
        .count();
    let not_completed = outcome.records.len() - completed;
    // A journaled canonical run already published its dataset ahead of the
    // batch completion marker.
    let journaled_dataset = cfg.journal.is_some() && cfg.canonical_results;
    if let Some(preview) = cfg.parquet_preview.take().filter(|_| !journaled_dataset) {
        publish_parquet(preview, &cfg, &tasks, &outcome.records, not_completed == 0)
            .map_err(|error| exec_err(format!(
                "native screen batch manifest published at {}. Could not complete Parquet dataset publication at {} ({error})",
                out_dir.join("batch_manifest.json").display(),
                cfg.parquet_dir.as_deref().expect("preview destination").display(),
            )))?;
    }
    if progress {
        let mut final_counts = Progress::new(tasks.len(), reused, completed);
        final_counts.done = tasks.len();
        final_counts.report(true);
    }
    let s = &outcome.stats;
    println!(
        "FerrumDock {} screening finished (experimental device-local screening; analytic {} pair terms)",
        cfg.backend.as_str().to_uppercase(),
        cfg.scoring.as_str()
    );
    println!("out_dir = {}", cfg.out_dir);
    println!("backend = {}", cfg.backend.as_str());
    println!(
        "search_strategy = {}",
        cfg.search_strategy.strategy_id_str()
    );
    println!("rmsd_metric = {}", cfg.rmsd_metric.as_str());
    println!("optimizer = {}", cfg.requested_optimizer());
    println!("scoring = {}", cfg.scoring.as_str());
    println!("tasks_total = {}", outcome.records.len());
    println!("tasks_completed = {completed}");
    println!("tasks_failed = {not_completed}");
    println!("grid_cache_hits = {}", s.grid_cache_hits);
    println!("grid_cache_misses = {}", s.grid_cache_misses);
    println!("grid_evictions = {}", s.grid_evictions);
    println!("batches_dispatched = {}", s.batches);
    println!("packed_launches = {}", s.packed_launches);
    println!("packed_tasks = {}", s.packed_tasks);
    println!("total_ms = {total_ms:.3}");
    println!(
        "prepare_ms_total = {:.3}",
        finite(telemetry.prepare_ms_total)
    );
    println!(
        "grid_build_ms_total = {:.3}",
        finite(telemetry.grid_build_ms_total)
    );
    println!("search_ms_total = {:.3}", finite(telemetry.search_ms_total));
    println!(
        "refine_direct_ms_total = {:.3}",
        finite(telemetry.refine_direct_ms_total)
    );
    println!(
        "direct_refine_evaluations = {}",
        telemetry.direct_refine_evaluations
    );
    if telemetry.has_empirical() {
        println!(
            "empirical_ms_total = {:.3}",
            finite(telemetry.empirical_ms_total)
        );
        println!(
            "empirical_evaluations = {}",
            telemetry.empirical_evaluations
        );
    }
    println!("write_ms_total = {:.3}", finite(telemetry.write_ms_total));
    if cfg.backend == BackendKind::Cuda {
        println!(
            "cuda_kernel_ms_total = {:.3}",
            finite(telemetry.cuda_kernel_ms_total)
        );
    }
    println!(
        "throughput_tasks_per_sec = {:.3}",
        finite(telemetry.throughput_tasks_per_sec)
    );
    println!(
        "throughput_evaluations_per_sec = {:.3}",
        finite(telemetry.throughput_evaluations_per_sec)
    );
    let bucket_summary = telemetry
        .buckets
        .iter()
        .map(|b| {
            format!(
                "{}:{}({}/{} ok,mean={:.1}ms,p95={:.1}ms)",
                b.bucket,
                b.tasks_total,
                b.completed,
                b.tasks_total,
                finite(b.mean_task_ms),
                finite(b.p95_task_ms)
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    println!("ligand_buckets = {bucket_summary}");
    for record in outcome.records.iter().filter(|r| r.status != "completed") {
        eprintln!(
            "task {}: {} ({}): {}",
            record.id, record.status, record.failure_kind, record.message
        );
    }
    if not_completed > 0 {
        return Err(exec_err(format!(
            "{not_completed} of {} tasks did not complete; see batch_summary.tsv",
            outcome.records.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
