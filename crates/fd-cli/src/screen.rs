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
#[path = "screen_journal.rs"]
mod screen_journal;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;
use std::sync::mpsc::{channel, sync_channel, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use fd_core::Vec3;
use fd_cuda::coop_dispatch::DeviceLaunchProfile;
use fd_cuda::multi_gpu::{
    DeviceExecutor, DeviceStatus, FailureKind, MultiGpuConfig, MultiGpuPool, PartitionMode,
    TaskError,
};
use fd_cuda::{probe_cuda_devices, CudaSession};
use fd_optim::mc_search::OptimizerVariant;
use fd_optim::streaming::{
    BatchCompatibilityKey, BatchOutcome, DeviceCapacity, Failure, PipelineConfig, ScientificBudget,
    ShapeClass, StreamingPipeline, TaskAttempt, TaskId, TaskSpec, TerminalStatus, WorkEstimate,
};

use fd_scoring::CpuThreadBudget;

use crate::dock::{
    checked_effort_for_backend, exec_err, failed_search_total_ms, parse_cpu_thread_budget,
    parse_pos_usize, remove_stale_artifacts, usage_err, validate_cuda_execution_options,
    validate_search_strategy_options, BackendKind, BoxSpec, BudgetValue, CudaMappingKind, DockArgs,
    DockGrid, EnsemblePoses, FinishStageTimings, GridCharge, HomogeneousBatchKey, PreparedDock,
    RefineDirectMode, RefinementSpend, ResidentGroupInput, RmsdMetricKind, ScoringKind,
    SearchFailure, SearchOptIns, SearchRun, SearchStrategyKind, TotalClock, CUDA_KERNELS,
    CUDA_PTX_SOURCE, MAX_CONCURRENT_RESIDENT_STREAMS, REFINE_RMSD_CUTOFF_ANGSTROM,
};
use crate::manifest::{
    check_output_dir_writable, json_escape, stream_atomic_artifact, write_cpu_thread_budget,
    ManifestWriteError, RefinementSelection,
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
const BATCH_SCHEMA: &str = "fd-screen-batch-v1";
const MANIFEST_SCHEMA: &str = "fd-screen-manifest-v1";

// ------------------------------------------------------------------- JSON

#[derive(Clone, Debug)]
pub(crate) enum Json {
    Null,
    /// Accepted by the parser; no manifest field takes a boolean.
    Bool(bool),
    /// Integer token that fits `u64`, kept exact (no `f64` rounding).
    Uint(u64),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl JsonParser<'_> {
    fn err<T>(&self, message: &str) -> Result<T, String> {
        Err(format!("byte {}: {message}", self.pos))
    }

    fn skip_ws(&mut self) {
        while matches!(self.bytes.get(self.pos), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn eat(&mut self, byte: u8) -> bool {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&byte) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn literal(&mut self, word: &str, value: Json) -> Result<Json, String> {
        if self.bytes[self.pos..].starts_with(word.as_bytes()) {
            self.pos += word.len();
            Ok(value)
        } else {
            self.err("invalid literal")
        }
    }

    /// Walk an object whose `{` was just consumed, keeping each key beside what
    /// `field` returns after consuming its value.
    fn fields<T>(
        &mut self,
        mut field: impl FnMut(&mut Self, &str) -> Result<T, String>,
    ) -> Result<Vec<(String, T)>, String> {
        let mut items: Vec<(String, T)> = Vec::new();
        if self.eat(b'}') {
            return Ok(items);
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            if items.iter().any(|(k, _)| *k == key) {
                return self.err(&format!("duplicate key '{key}'"));
            }
            if !self.eat(b':') {
                return self.err("expected ':'");
            }
            let value = field(self, &key)?;
            items.push((key, value));
            if self.eat(b',') {
                continue;
            }
            if self.eat(b'}') {
                return Ok(items);
            }
            return self.err("expected ',' or '}'");
        }
    }

    /// Walk an array whose `[` was just consumed; `element` consumes each item.
    fn elements(
        &mut self,
        mut element: impl FnMut(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.eat(b']') {
            return Ok(());
        }
        loop {
            element(self)?;
            if self.eat(b',') {
                continue;
            }
            if self.eat(b']') {
                return Ok(());
            }
            return self.err("expected ',' or ']'");
        }
    }

    fn end(&mut self) -> Result<(), String> {
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return self.err("trailing content after the JSON value");
        }
        Ok(())
    }

    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > 32 {
            return self.err("nesting too deep");
        }
        self.skip_ws();
        match self.bytes.get(self.pos) {
            None => self.err("unexpected end of input"),
            Some(b'{') => {
                self.pos += 1;
                Ok(Json::Obj(self.fields(|parser, _| parser.value(depth + 1))?))
            }
            Some(b'[') => {
                self.pos += 1;
                let mut items = Vec::new();
                self.elements(|parser| {
                    items.push(parser.value(depth + 1)?);
                    Ok(())
                })?;
                Ok(Json::Arr(items))
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal("true", Json::Bool(true)),
            Some(b'f') => self.literal("false", Json::Bool(false)),
            Some(b'n') => self.literal("null", Json::Null),
            Some(b'-' | b'0'..=b'9') => {
                let start = self.pos;
                self.eat_number_grammar()?;
                let text = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or("");
                if !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(exact) = text.parse::<u64>() {
                        return Ok(Json::Uint(exact));
                    }
                }
                match text.parse::<f64>() {
                    Ok(number) if number.is_finite() => Ok(Json::Num(number)),
                    _ => self.err("invalid number"),
                }
            }
            Some(_) => self.err("unexpected character"),
        }
    }

    /// Consume exactly one RFC 8259 number: `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`.
    fn eat_number_grammar(&mut self) -> Result<(), String> {
        let digits = |p: &mut Self| {
            let begin = p.pos;
            while matches!(p.bytes.get(p.pos), Some(b'0'..=b'9')) {
                p.pos += 1;
            }
            p.pos - begin
        };
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    return self.err("invalid number: leading zero");
                }
            }
            Some(b'1'..=b'9') => {
                digits(self);
            }
            _ => return self.err("invalid number: missing integer digits"),
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if digits(self) == 0 {
                return self.err("invalid number: missing fraction digits");
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if digits(self) == 0 {
                return self.err("invalid number: missing exponent digits");
            }
        }
        Ok(())
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let digits = self
            .bytes
            .get(self.pos..self.pos + 4)
            .filter(|b| b.iter().all(u8::is_ascii_hexdigit))
            .and_then(|b| std::str::from_utf8(b).ok())
            .and_then(|t| u32::from_str_radix(t, 16).ok());
        match digits {
            Some(value) => {
                self.pos += 4;
                Ok(value)
            }
            None => self.err("invalid \\u escape"),
        }
    }

    fn string(&mut self) -> Result<String, String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return self.err("expected string");
        }
        self.pos += 1;
        let mut out = String::new();
        loop {
            let Some(&byte) = self.bytes.get(self.pos) else {
                return self.err("unterminated string");
            };
            self.pos += 1;
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(&escape) = self.bytes.get(self.pos) else {
                        return self.err("unterminated escape");
                    };
                    self.pos += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut code = self.hex4()?;
                            if (0xD800..0xDC00).contains(&code) {
                                if !self.bytes[self.pos..].starts_with(b"\\u") {
                                    return self.err("unpaired surrogate");
                                }
                                self.pos += 2;
                                let low = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&low) {
                                    return self.err("unpaired surrogate");
                                }
                                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                            }
                            match char::from_u32(code) {
                                Some(c) => out.push(c),
                                None => return self.err("invalid \\u escape"),
                            }
                        }
                        _ => return self.err("invalid escape"),
                    }
                }
                0..=0x1f => return self.err("control character in string"),
                _ => {
                    // Copy the full UTF-8 sequence starting at this byte.
                    let start = self.pos - 1;
                    let mut end = self.pos;
                    while self.bytes.get(end).is_some_and(|b| (b & 0xC0) == 0x80) {
                        end += 1;
                    }
                    match std::str::from_utf8(&self.bytes[start..end]) {
                        Ok(text) => out.push_str(text),
                        Err(_) => return self.err("invalid UTF-8"),
                    }
                    self.pos = end;
                }
            }
        }
    }
}

pub(crate) fn parse_json(text: &str) -> Result<Json, String> {
    let mut parser = JsonParser {
        bytes: text.as_bytes(),
        pos: 0,
    };
    let value = parser.value(0)?;
    parser.end()?;
    Ok(value)
}

// --------------------------------------------------------------- arguments

const LEGACY_PRESET_ID: &str = "legacy@1";
const RESIDENT_WIDE_PRESET_ID: &str = "resident-wide@1";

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

#[derive(Clone)]
struct ScreenArgs {
    manifest: String,
    out_dir: String,
    parquet_dir: Option<PathBuf>,
    parquet_preview: Option<parquet::Shared>,
    /// `--result-schema v1`: canonical `fd-result-v1` instead of the preview.
    canonical_results: bool,
    preset: Option<&'static str>,
    preset_auto_exhaustiveness: bool,
    backend: BackendKind,
    cuda_mapping: CudaMappingKind,
    resident_mc: bool,
    ragged_mc: bool,
    auto_ragged: bool,
    auto_optimizer: bool,
    search_strategy: SearchStrategyKind,
    rmsd_metric: RmsdMetricKind,
    device_ordinal: i32,
    devices: Vec<i32>,
    partition: PartitionMode,
    device_diversity: bool,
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
    output_worker: bool,
    parallel_output: bool,
    profile_stages: bool,
    refine_direct: RefineDirectMode,
    refine_selection: Option<RefinementSelection>,
    host_budget_bytes: u64,
    device_budget_bytes: u64,
    overwrite: bool,
    resume: bool,
    shard_index: usize,
    shard_count: usize,
    journal: Option<screen_journal::Shared>,
}

impl ScreenArgs {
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
            && cores.min(self.cpu_budget.threads) > 1 + usize::from(self.prep_prefetch);
    }

    fn configure_parallel_output(&mut self, tasks: usize, cores: usize) {
        // The root lock excludes other screen runs. Only a newly created task
        // parent and exclusive task mkdirs allow concurrent per-file writes.
        // Budget a host thread for the CUDA owner and one for each writer.
        self.parallel_output = cfg!(target_os = "linux")
            && self.output_worker
            && self.backend == BackendKind::Cuda
            && self.devices.len() == 1
            && !self.resume
            && !self.overwrite
            && !self.prep_prefetch
            && self.refine_direct == RefineDirectMode::None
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
        "--shard-index",
        "--shard-count",
        "--out-dir",
        "--parquet-dir",
        "--result-schema",
        "--preset",
        "--policy-preset",
        "--backend",
        "--cuda-mapping",
        "--search-strategy",
        "--rmsd-metric",
        "--optimizer",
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
        "--max-inflight",
        "--grid-cache-entries",
        "--refine-direct",
        "--refine-top-k",
        "--host-budget-mib",
        "--device-budget-mib",
    ];
    let mut values: BTreeMap<String, String> = BTreeMap::new();
    let mut device_diversity = false;
    let mut resident_mc = false;
    let mut ragged_mc = false;
    let mut overwrite = false;
    let mut resume = false;
    let mut prep_prefetch = false;
    let mut output_worker = false;
    let mut profile_stages = false;
    let mut items = args.iter();
    while let Some(key) = items.next() {
        if (key == "--device-diversity" && device_diversity)
            || (key == "--resident-mc" && resident_mc)
            || (key == "--ragged-mc" && ragged_mc)
            || values.contains_key(key)
            || (key == "--overwrite" && overwrite)
            || (key == "--resume" && resume)
            || (key == "--prep-prefetch" && prep_prefetch)
            || (key == "--output-worker" && output_worker)
            || (key == "--profile-stages" && profile_stages)
        {
            return Err(usage_err(format!("duplicate option '{key}'")));
        }
        if key == "--device-diversity" {
            device_diversity = true;
        } else if key == "--resident-mc" {
            resident_mc = true;
        } else if key == "--ragged-mc" {
            ragged_mc = true;
        } else if key == "--overwrite" {
            overwrite = true;
        } else if key == "--resume" {
            resume = true;
        } else if key == "--prep-prefetch" {
            prep_prefetch = true;
        } else if key == "--output-worker" {
            output_worker = true;
        } else if key == "--profile-stages" {
            profile_stages = true;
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
    // Keep defaults separate from flags so optimizer and CUDA mapping
    // selection can distinguish omitted options from explicit overrides.
    if values.contains_key("--preset") && values.contains_key("--policy-preset") {
        return Err(usage_err(
            "--preset and --policy-preset are aliases; pass one",
        ));
    }
    let preset_raw = values.get("--preset").or(values.get("--policy-preset"));
    let (preset, defaults) = match preset_raw.map(String::as_str) {
        None => (None, DEFAULT_SCREEN_SCIENCE),
        Some(LEGACY_PRESET_ID) => (Some(LEGACY_PRESET_ID), &LEGACY_V1_SCIENCE),
        Some(RESIDENT_WIDE_PRESET_ID) => (Some(RESIDENT_WIDE_PRESET_ID), &LEGACY_V1_SCIENCE),
        Some(other) => {
            let message =
                format!("unsupported --preset '{other}'; choose legacy@1, resident-wide@1");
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
    if resident_wide {
        if backend != BackendKind::Cuda {
            return Err(usage_err("resident-wide@1 requires --backend cuda"));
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
    let cuda_mapping = validate_cuda_execution_options(
        backend,
        resident_mc,
        values.get("--cuda-mapping").map(String::as_str),
        optimizer,
    )?;
    let search_strategy = SearchStrategyKind::parse(
        values
            .get("--search-strategy")
            .map(String::as_str)
            .unwrap_or(defaults.search_strategy.as_str()),
    )?;
    validate_search_strategy_options(search_strategy, resident_mc)?;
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
    validate_resident_budget_value(
        resident_mc,
        if resident_wide && mc_steps == BudgetValue::Auto {
            BudgetValue::Explicit(crate::dock::resolve_resident_mc_auto_steps(13))
        } else {
            mc_steps
        },
        local_evals,
    )?;
    let scoring = ScoringKind::parse(
        values
            .get("--scoring")
            .map(String::as_str)
            .unwrap_or(defaults.scoring.as_str()),
        fd_cli::capability::Operation::Screen,
        backend,
    )?;
    if resident_wide {
        fd_cli::scientific_policy::PolicyPreset::ResidentWideV1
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
                    || refine_selection.is_some())
            {
                return Err(usage_err(
                    "screen --result-schema v1 supports only independent MC search (--search-strategy mc) with --refine-direct rescore and no --refine-top-k",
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
    Ok(ScreenArgs {
        manifest: values
            .get("--manifest")
            .cloned()
            .ok_or_else(|| usage_err("screen requires --manifest PATH"))?,
        out_dir,
        parquet_dir,
        parquet_preview: None,
        canonical_results,
        preset,
        preset_auto_exhaustiveness: resident_wide && !values.contains_key("--exhaustiveness"),
        backend,
        cuda_mapping,
        resident_mc,
        ragged_mc,
        auto_ragged: backend == BackendKind::Cuda
            && devices.len() == 1
            && search_strategy == SearchStrategyKind::Mc
            && optimizer == OptimizerVariant::Opt00Bfgs
            && !resident_mc
            && !ragged_mc
            && !values.contains_key("--cuda-mapping"),
        // The explicit host-ragged kernel requires full BFGS.
        auto_optimizer: !resident_wide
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
            if resident_wide {
                crate::dock::DEFAULT_RESIDENT_MC_EXHAUSTIVENESS
            } else {
                defaults.exhaustiveness
            },
        )?,
        num_modes: parse_pos_usize(values.get("--num-modes"), "--num-modes", defaults.num_modes)?,
        mc_steps,
        local_evals,
        cpu_budget,
        spacing,
        max_inflight: parse_pos_usize(
            values.get("--max-inflight"),
            "--max-inflight",
            DEFAULT_MAX_INFLIGHT,
        )?,
        grid_cache_entries: parse_pos_usize(
            values.get("--grid-cache-entries"),
            "--grid-cache-entries",
            DEFAULT_GRID_CACHE_ENTRIES,
        )?,
        prep_prefetch,
        output_worker,
        parallel_output: false,
        profile_stages,
        refine_direct,
        refine_selection,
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
    ordinal: usize,
    journal_attempt: usize,
    input_identity: Option<fd_optim::cache::Digest256>,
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
        Json::Num(v) => Some(*v),
        _ => None,
    }
}

fn json_vec3(value: &Json, field: &str, task: usize) -> Result<Vec3, (u8, String)> {
    if let Json::Arr(items) = value {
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
        crate::dock::validate_resident_budget(check_steps, check_evals, false)?;
    }
    Ok(())
}

fn parse_budget_json(value: &Json, field: &str, task: usize) -> Result<BudgetValue, (u8, String)> {
    match value {
        Json::Str(s) if s == "auto" => Ok(BudgetValue::Auto),
        Json::Str(_) => Err(usage_err(format!(
            "task #{task}: {field} requires a positive integer or \"auto\""
        ))),
        other => Ok(BudgetValue::Explicit(get_usize(other, field, task, false)?)),
    }
}

/// Parse the manifest, handing each entry of the task array to `task` as soon
/// as it is parsed, so only one entry tree exists beside the validated tasks.
/// Errors keep whole-document precedence: JSON syntax, root keys, task count,
/// then the first task `task` rejects.
fn stream_tasks<T>(
    text: &str,
    label: &str,
    mut task: impl FnMut(usize, Json) -> Result<T, (u8, String)>,
) -> Result<Vec<T>, (u8, String)> {
    let mut parser = JsonParser {
        bytes: text.as_bytes(),
        pos: 0,
    };
    let (mut tasks, mut count, mut task_error) = (Vec::new(), 0, None);
    let (mut has_tasks, mut root_error) = (false, None);
    let mut entry = |parser: &mut JsonParser, depth| {
        let value = parser.value(depth)?;
        count += 1;
        if count > MAX_TASKS {
            tasks = Vec::new();
        } else if task_error.is_none() {
            match task(count - 1, value) {
                Ok(valid) => tasks.push(valid),
                Err(error) => {
                    task_error = Some(error);
                    tasks = Vec::new();
                }
            }
        }
        Ok(())
    };
    let mut document = || -> Result<(), String> {
        if parser.eat(b'[') {
            has_tasks = true;
            parser.elements(|parser| entry(parser, 1))?;
        } else if parser.eat(b'{') {
            parser.fields(|parser, key| {
                if key == "tasks" && parser.eat(b'[') {
                    has_tasks = true;
                    return parser.elements(|parser| entry(parser, 2));
                }
                let error = match (key, parser.value(1)?) {
                    ("schema_version", Json::Str(s)) if s == MANIFEST_SCHEMA => return Ok(()),
                    ("schema_version", _) => {
                        format!("{label}: schema_version must be \"{MANIFEST_SCHEMA}\"")
                    }
                    (other, _) => format!("{label}: unknown manifest key '{other}'"),
                };
                root_error.get_or_insert(error);
                Ok(())
            })?;
        } else {
            parser.value(0)?;
            root_error = Some(format!(
                "{label}: manifest must be an object with 'tasks' or an array of tasks"
            ));
        }
        parser.end()
    };
    document().map_err(|e| usage_err(format!("{label}: invalid JSON: {e}")))?;
    if let Some(error) = root_error {
        return Err(usage_err(error));
    }
    if !has_tasks {
        return Err(usage_err(format!("{label}: missing 'tasks' array")));
    }
    if count == 0 {
        return Err(usage_err(format!("{label}: manifest has no tasks")));
    }
    if count > MAX_TASKS {
        return Err(usage_err(format!("{label}: more than {MAX_TASKS} tasks")));
    }
    if let Some(error) = task_error {
        return Err(error);
    }
    tasks.shrink_to_fit();
    Ok(tasks)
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
        let Json::Obj(fields) = entry else {
            return Err(usage_err(format!("task #{index}: must be an object")));
        };
        let mut id = None;
        let mut receptor = None;
        let mut ligand = None;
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
                device_diversity: cfg.device_diversity,
                parquet_dir: cfg.parquet_dir.clone(),
                canonical_results: cfg.canonical_results,
                auto_budget: if cfg.preset == Some(RESIDENT_WIDE_PRESET_ID) {
                    crate::dock::AutoBudgetPolicy::CudaResidentWideV1 {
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
                Json::Str(s) => Ok(s.clone()),
                _ => Err(usage_err(format!("task #{index}: {key} requires a string"))),
            };
            match key.as_str() {
                "task_id" => id = Some(text_field(&value)?),
                "receptor" => receptor = Some(text_field(&value)?),
                "ligand" => ligand = Some(text_field(&value)?),
                "box_json" => box_json = Some(text_field(&value)?),
                "box" => {
                    let Json::Obj(parts) = &value else {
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
                        Json::Str(s) => s.parse::<u64>().map_err(|_| {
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
        let ligand = ligand.ok_or_else(|| usage_err(format!("task '{id}': missing ligand")))?;
        dock.receptor_path = resolve_path(base, &receptor, "receptor", index)?;
        dock.ligand_path = resolve_path(base, &ligand, "ligand", index)?;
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
            BudgetValue::Auto => 32,
        };
        validate_resident_budget_value(
            dock.resident_mc,
            BudgetValue::Explicit(check_steps),
            dock.local_evals,
        )
        .map_err(|(code, message)| (code, format!("task '{id}': {message}")))?;
        let check_evals = match dock.local_evals {
            BudgetValue::Explicit(n) => n,
            BudgetValue::Auto => 128,
        };
        checked_effort_for_backend(dock.backend, dock.exhaustiveness, check_steps, check_evals)
            .map_err(|(code, message)| (code, format!("task '{id}': {message}")))?;
        Ok(TaskDef {
            id,
            dock,
            ordinal: index,
            journal_attempt: 0,
            input_identity: None,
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

fn read_task_cuda_timings(task_out_dir: &str) -> Option<CudaTaskTimings> {
    let text = fs::read_to_string(Path::new(task_out_dir).join("manifest.json")).ok()?;
    let Json::Obj(root) = parse_json(&text).ok()? else {
        return None;
    };
    let cuda_obj = root.iter().find_map(|(k, v)| match (k.as_str(), v) {
        ("cuda_execution", Json::Obj(fields)) => Some(fields),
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
    cache: Cache,
    ligand_atoms: Option<usize>,
    torsions: Option<usize>,
    ligand_bucket: String,
    prepare_ms: f64,
    grid_build_ms: f64,
    search_ms: f64,
    /// Serialization and file writing only; excludes `refine_direct_ms`.
    write_ms: f64,
    /// Wall time of the `--refine-direct` stage (0.0 when off).
    refine_direct_ms: f64,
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
            cache,
            ligand_atoms: None,
            torsions: None,
            ligand_bucket: "unprepared".to_owned(),
            prepare_ms: 0.0,
            grid_build_ms: 0.0,
            search_ms: 0.0,
            write_ms: 0.0,
            refine_direct_ms: 0.0,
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

#[derive(Default)]
struct Stats {
    grid_cache_hits: usize,
    grid_cache_misses: usize,
    grid_evictions: usize,
    grid_build_failures: usize,
    grid_build_ms: f64,
    grid_build_failed_ms: f64,
    batches: usize,
    max_batch_tasks: usize,
    packed_launches: usize,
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

pub(super) fn task_spec(
    index: usize,
    prepared: &PreparedDock,
    key: &str,
    ragged: bool,
) -> Result<TaskSpec, (u8, String)> {
    let cfg = &prepared.cfg;
    let atoms = prepared.ligand_atom_count() as u64;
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
        .and_then(|n| n.checked_add(65_536))
        .ok_or_else(|| overflow("host workspace size"))?;
    let output_bytes = (cfg.num_modes as u64)
        .checked_mul(atoms * 160)
        .and_then(|b| b.checked_add(65_536))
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
            retained_candidates: cfg.num_modes as u32,
        },
        work: WorkEstimate {
            host_bytes,
            staging_bytes: 65_536,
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
fn prepare_one(index: usize, def: &TaskDef, ragged: bool, device_ordinal: i32) -> PreparedInput {
    let start = Instant::now();
    let result = PreparedDock::prepare(&def.dock).and_then(|mut p| {
        p.cfg.device_ordinal = device_ordinal;
        let key = p.grid_identity()?;
        let grid_bytes = p.grid_bytes()?;
        let spec = task_spec(index, &p, &key, ragged)?;
        Ok((p, key, grid_bytes, spec))
    });
    (result, start.elapsed().as_secs_f64() * 1000.0)
}

fn prepare_checked(
    index: usize,
    def: &TaskDef,
    ragged: bool,
    device_ordinal: i32,
) -> Result<PreparedInput, (u8, String)> {
    screen_journal::verify_inputs(def)?;
    let prepared = prepare_one(index, def, ragged, device_ordinal);
    screen_journal::verify_inputs(def)?;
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
    if !cfg.prep_prefetch {
        return drive_with_preparer(cfg, tasks, session, cache, |index, _| {
            prepare_checked(index, &tasks[index], cfg.ragged_mc, cfg.device_ordinal).map(Some)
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
                        prepare_checked(index, task, cfg.ragged_mc, cfg.device_ordinal),
                    ))
                    .is_err()
                {
                    return;
                }
            }
        });
        let result = drive_with_preparer(cfg, tasks, session, cache, |index, block| {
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

struct WriteJob {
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
}

fn finish_job(job: WriteJob) -> WriteAck {
    let WriteJob {
        parquet,
        attempt,
        id,
        prepared,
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
            let write_ms = (total_ms - phase_ms - refine_direct_ms).max(0.0);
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
                    cache,
                    ligand_atoms: Some(ligand_atoms),
                    torsions: Some(torsions),
                    ligand_bucket,
                    prepare_ms,
                    grid_build_ms,
                    search_ms,
                    write_ms,
                    refine_direct_ms,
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
            let write_ms =
                (finish_start.elapsed().as_secs_f64() * 1000.0 - refine_direct_ms).max(0.0);
            let no_pose = message.starts_with("no_valid_pose");
            let cuda_timings = if no_pose && backend == BackendKind::Cuda {
                read_task_cuda_timings(&prepared.cfg.out_dir)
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
            record.cuda_timings = cuda_timings;
            record.total_ms = phase_ms + refine_direct_ms + write_ms;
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
    WriteAck {
        attempt,
        record,
        status,
        profile: spend.profile,
        profile_queue,
        profile_finished: profile_submitted.map(|_| Instant::now()),
        profile_output_claim: profile_submitted.and(claim_elapsed),
    }
}

type WorkerReply = Result<WriteAck, (u8, String)>;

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

    fn submit(&mut self, job: WriteJob) -> Result<(), (u8, String)> {
        if self
            .outstanding
            .insert(job.attempt.id, job.attempt.attempt)
            .is_some()
        {
            return Err(exec_err("duplicate output ticket"));
        }
        if let Some((sender, _)) = &self.worker {
            let submitted = job.profile_submitted;
            sender
                .send(job)
                .map_err(|_| exec_err("output worker disconnected"))?;
            if let Some(submitted) = submitted {
                *self
                    .stage_profile
                    .entry("threaded_submit_call")
                    .or_default() += submitted.elapsed();
            }
        } else {
            self.inline.push_back(finish_job(job));
        }
        Ok(())
    }

    fn drain(
        &mut self,
        pipeline: &mut StreamingPipeline,
        records: &mut [Option<TaskRecord>],
        context: (&ScreenArgs, TaskView<'_>),
        wait: bool,
    ) -> Result<bool, (u8, String)> {
        let mut progressed = false;
        while !self.outstanding.is_empty() {
            let ack = if let Some((_, receiver)) = &self.worker {
                if wait && !progressed {
                    receiver
                        .recv()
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
            let index = ack.attempt.id.0 as usize;
            if self.outstanding.remove(&ack.attempt.id) != Some(ack.attempt.attempt)
                || index >= records.len()
                || records[index].is_some()
            {
                return Err(exec_err("stale or duplicate output acknowledgement"));
            }
            let (cfg, tasks) = context;
            let ack_started = ack.profile_finished.map(|_| Instant::now());
            let record =
                screen_journal::commit(cfg, &tasks[index], ack.record, journal_device(cfg))?;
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
                    ("output_submit_to_writer_start", ack.profile_queue),
                    (
                        "writer_finish_to_ack",
                        ack.profile_finished
                            .zip(ack_started)
                            .map(|(finish, start)| start.duration_since(finish)),
                    ),
                    (
                        "writer_commit_ack",
                        ack_started.map(|start| start.elapsed()),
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
        Ok(progressed)
    }
}

fn drive_with_preparer(
    cfg: &ScreenArgs,
    tasks: TaskView<'_>,
    session: Option<&CudaSession>,
    cache: &mut WorkerGrids,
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
                            .map_err(|_| exec_err("output worker panicked"));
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
        let result = drive_loop(cfg, tasks, session, cache, prepare_next, &mut queue);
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

fn drive_loop(
    cfg: &ScreenArgs,
    tasks: TaskView<'_>,
    session: Option<&CudaSession>,
    cache: &mut WorkerGrids,
    mut prepare_next: impl FnMut(usize, bool) -> Result<Option<PreparedInput>, (u8, String)>,
    writer: &mut OutputQueue,
) -> Result<Outcome, (u8, String)> {
    let count = tasks.len();
    let device = u32::try_from(cfg.device_ordinal).unwrap_or(0);
    let observe_host_peak = |stats: &mut Stats, pipeline: &StreamingPipeline| {
        if cfg.profile_stages {
            stats.managed_host_charge_peak_bytes = stats
                .managed_host_charge_peak_bytes
                .max(pipeline.resources().host_bytes);
        }
    };
    let config = PipelineConfig {
        target_batch: cfg.max_inflight,
        max_wait: 0,
        host_items: cfg.max_inflight,
        host_bytes: cfg.host_budget_bytes,
        staging_bytes: cfg.host_budget_bytes / 4,
        output_items: cfg.max_inflight,
        output_bytes: cfg.host_budget_bytes,
        alignment: 64,
        seed: cfg.seed,
    };
    let device_slots = if cfg.backend == BackendKind::Cuda && cfg.resident_mc && !cfg.ragged_mc {
        cfg.max_inflight.clamp(1, MAX_CONCURRENT_RESIDENT_STREAMS)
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

    loop {
        let mut progress = writer.drain(&mut pipeline, &mut records, (cfg, tasks), false)?;

        // A. Admit and prepare tasks while credits remain. At most
        // `max_inflight` prepared payloads are ever held.
        while live.len() + writer.len() < cfg.max_inflight {
            let Some(&index) = pending.front() else {
                break;
            };
            // Do not wait for the next preparation when admitted work can
            // already make progress. Keep the same manifest/task order.
            screen_journal::intent(cfg, &tasks[index])?;
            let prepared = match deferred.take() {
                Some(prepared) => prepared,
                None => match prepare_next(index, live.is_empty())? {
                    Some(prepared) => prepared,
                    None => break,
                },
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
                    records[index] = Some(screen_journal::commit(
                        cfg,
                        &tasks[index],
                        record,
                        journal_device(cfg),
                    )?);
                }
                Ok((mut prepared, key, grid_bytes, spec)) => {
                    let ligand_atoms = prepared.ligand_atom_count();
                    let torsions = prepared.torsion_count();
                    let ligand_bucket = ligand_bucket_name(ligand_atoms, torsions);
                    let prepare_ms = prepared.prepare_ms();
                    match pipeline.admit(spec.clone()) {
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
                                records[index] = Some(screen_journal::commit(
                                    cfg,
                                    &tasks[index],
                                    record,
                                    journal_device(cfg),
                                )?);
                            } else {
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
        }

        // B. Retire tasks the pipeline settled on its own (grid failures, capacity).
        let settled: Vec<usize> = live
            .keys()
            .copied()
            .filter(|i| pipeline.ledger().terminal(TaskId(*i as u64)).is_some())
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
                records[index] = Some(screen_journal::commit(
                    cfg,
                    &tasks[index],
                    record,
                    journal_device(cfg),
                )?);
            }
        }

        // C. Drain all ready batches before any grid is loaded, so a load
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
                for key in &ticket.evicted_grids {
                    grids.remove(key);
                    resident_grid_bytes.remove(key);
                    fresh.remove(key);
                }
                ready_tickets.push(ticket);
            }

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

            let make_failed_record =
                |task_id: &str,
                 entry_atoms: usize,
                 entry_torsions: usize,
                 entry_bucket: &str,
                 prepare_ms: f64,
                 cache: Cache,
                 task_charge: GridCharge,
                 search_ms: f64,
                 failure: &SearchFailure| {
                    let mut record =
                        TaskRecord::failed(task_id, "search", failure.message.clone(), cache);
                    record.attempts = 1;
                    record.total_evaluations = failure.total_evaluations;
                    record.evaluations_complete = failure.evaluations_complete;
                    if !record.evaluations_complete {
                        record
                            .message
                            .push_str(" (reported evaluation count is a lower bound)");
                    }
                    record.ligand_atoms = Some(entry_atoms);
                    record.torsions = Some(entry_torsions);
                    record.ligand_bucket = entry_bucket.to_owned();
                    record.prepare_ms = prepare_ms;
                    record.grid_build_ms = task_charge.build_ms;
                    record.search_ms = search_ms;
                    record.cuda_timings =
                        (cfg.backend == BackendKind::Cuda).then_some(CudaTaskTimings {
                            kernel_ms: failure.cuda_kernel_ms,
                            htod_ms: failure.cuda_htod_ms,
                            dtoh_ms: failure.cuda_dtoh_ms,
                            grid_kernel_ms: task_charge.kernel_ms,
                        });
                    record.total_ms =
                        failed_search_total_ms(record.prepare_ms, task_charge.build_ms, search_ms);
                    record
                };

            let mut per_ticket_runs: Vec<BTreeMap<usize, (SearchRun, Cache)>> =
                (0..ready_tickets.len()).map(|_| BTreeMap::new()).collect();
            type TicketAck = (TaskId, fd_optim::streaming::AttemptId, Result<(), Failure>);
            let mut per_ticket_acks: Vec<Vec<TicketAck>> = ready_tickets
                .iter()
                .map(|t| Vec::with_capacity(t.tasks.len()))
                .collect();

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
                    group_metas.len() >= 2 || group_metas.iter().any(|g| g.attempts.len() >= 2);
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
                    let (group_outcomes, launches) =
                        PreparedDock::search_concurrent_resident_groups_cuda(
                            &group_inputs,
                            total_ws_budget_bytes,
                        );
                    let wave_elapsed_ms = wave_start.elapsed().as_secs_f64() * 1000.0;
                    let total_wave_tasks: usize =
                        group_metas.iter().map(|g| g.attempts.len()).sum();
                    let wave_inv = 1.0 / (total_wave_tasks.max(1) as f64);
                    stats.packed_launches += launches;

                    for (g, outcomes) in group_metas.into_iter().zip(group_outcomes) {
                        let grid = &ticket_grids[g.ticket_pos];
                        for (pos, (attempt, outcome)) in g.attempts.iter().zip(outcomes).enumerate()
                        {
                            let index = attempt.id.0 as usize;
                            let (cache, task_charge) = if g.first_miss && pos == 0 {
                                stats.grid_cache_misses += 1;
                                (Cache::Miss, grid.charge)
                            } else {
                                stats.grid_cache_hits += 1;
                                (Cache::Hit, GridCharge::default())
                            };
                            match outcome {
                                Ok(run) => {
                                    stats.packed_tasks += 1;
                                    per_ticket_runs[g.ticket_pos].insert(index, (run, cache));
                                    per_ticket_acks[g.ticket_pos].push((
                                        attempt.id,
                                        attempt.attempt,
                                        Ok(()),
                                    ));
                                }
                                Err(failure) => {
                                    let entry = &live[&index];
                                    let search_ms =
                                        failure.search_ms.max(wave_elapsed_ms * wave_inv);
                                    records[index] = Some(screen_journal::commit(
                                        cfg,
                                        &tasks[index],
                                        make_failed_record(
                                            &tasks[index].id,
                                            entry.ligand_atoms,
                                            entry.torsions,
                                            &entry.ligand_bucket,
                                            entry.prepared.prepare_ms(),
                                            cache,
                                            task_charge,
                                            search_ms,
                                            &failure,
                                        ),
                                        journal_device(cfg),
                                    )?);
                                    per_ticket_acks[g.ticket_pos].push((
                                        attempt.id,
                                        attempt.attempt,
                                        Err(Failure::Toolkit),
                                    ));
                                }
                            }
                        }
                    }
                } else {
                    for g in group_metas {
                        let grid = &ticket_grids[g.ticket_pos];
                        let mut first_of_miss = g.first_miss;
                        for attempt in g.attempts {
                            let index = attempt.id.0 as usize;
                            let entry = &live[&index];
                            let (cache, charge) = if std::mem::take(&mut first_of_miss) {
                                stats.grid_cache_misses += 1;
                                (Cache::Miss, grid.charge)
                            } else {
                                stats.grid_cache_hits += 1;
                                (Cache::Hit, GridCharge::default())
                            };
                            let ws_budget_bytes =
                                cfg.device_budget_bytes.saturating_sub(entry.grid_bytes);
                            let search_start = Instant::now();
                            match entry.prepared.search_with_device_budget(
                                grid,
                                session,
                                charge,
                                ws_budget_bytes,
                            ) {
                                Ok(run) => {
                                    per_ticket_runs[g.ticket_pos].insert(index, (run, cache));
                                    per_ticket_acks[g.ticket_pos].push((
                                        attempt.id,
                                        attempt.attempt,
                                        Ok(()),
                                    ));
                                }
                                Err(failure) => {
                                    let search_ms = failure
                                        .search_ms
                                        .max(search_start.elapsed().as_secs_f64() * 1000.0);
                                    records[index] = Some(screen_journal::commit(
                                        cfg,
                                        &tasks[index],
                                        make_failed_record(
                                            &tasks[index].id,
                                            entry.ligand_atoms,
                                            entry.torsions,
                                            &entry.ligand_bucket,
                                            entry.prepared.prepare_ms(),
                                            cache,
                                            charge,
                                            search_ms,
                                            &failure,
                                        ),
                                        journal_device(cfg),
                                    )?);
                                    per_ticket_acks[g.ticket_pos].push((
                                        attempt.id,
                                        attempt.attempt,
                                        Err(Failure::Toolkit),
                                    ));
                                }
                            }
                        }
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
                                cfg.device_budget_bytes
                                    .saturating_sub(live[&(attempts[0].id.0 as usize)].grid_bytes)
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
                                let (cache, task_charge) = if first_miss && pos == 0 {
                                    stats.grid_cache_misses += 1;
                                    (Cache::Miss, grid.charge)
                                } else {
                                    stats.grid_cache_hits += 1;
                                    (Cache::Hit, GridCharge::default())
                                };
                                match outcome {
                                    Ok(run) => {
                                        if ragged && cfg.auto_ragged {
                                            live.get_mut(&index)
                                                .expect("dispatched task")
                                                .prepared
                                                .automatic_ragged_packing = true;
                                        }
                                        if launches > 0 {
                                            stats.packed_tasks += 1;
                                        }
                                        per_ticket_runs[ticket_pos].insert(index, (run, cache));
                                        per_ticket_acks[ticket_pos].push((
                                            attempt.id,
                                            attempt.attempt,
                                            Ok(()),
                                        ));
                                    }
                                    Err(failure) => {
                                        let entry = &live[&index];
                                        records[index] = Some(screen_journal::commit(
                                            cfg,
                                            &tasks[index],
                                            make_failed_record(
                                                &tasks[index].id,
                                                entry.ligand_atoms,
                                                entry.torsions,
                                                &entry.ligand_bucket,
                                                entry.prepared.prepare_ms(),
                                                cache,
                                                task_charge,
                                                failure.search_ms.max(search_ms * inv),
                                                &failure,
                                            ),
                                            journal_device(cfg),
                                        )?);
                                        per_ticket_acks[ticket_pos].push((
                                            attempt.id,
                                            attempt.attempt,
                                            Err(Failure::Toolkit),
                                        ));
                                    }
                                }
                            }
                        }
                    } else {
                        single_attempts.extend(ticket.tasks.iter());
                    }

                    for attempt in single_attempts {
                        let index = attempt.id.0 as usize;
                        let entry = &live[&index];
                        let (cache, charge) = if std::mem::take(&mut first_of_miss) {
                            stats.grid_cache_misses += 1;
                            (Cache::Miss, grid.charge)
                        } else {
                            stats.grid_cache_hits += 1;
                            (Cache::Hit, GridCharge::default())
                        };
                        let ws_budget_bytes =
                            cfg.device_budget_bytes.saturating_sub(entry.grid_bytes);
                        let search_start = Instant::now();
                        match entry.prepared.search_with_device_budget(
                            grid,
                            session,
                            charge,
                            ws_budget_bytes,
                        ) {
                            Ok(run) => {
                                per_ticket_runs[ticket_pos].insert(index, (run, cache));
                                per_ticket_acks[ticket_pos].push((
                                    attempt.id,
                                    attempt.attempt,
                                    Ok(()),
                                ));
                            }
                            Err(failure) => {
                                let search_ms = failure
                                    .search_ms
                                    .max(search_start.elapsed().as_secs_f64() * 1000.0);
                                records[index] = Some(screen_journal::commit(
                                    cfg,
                                    &tasks[index],
                                    make_failed_record(
                                        &tasks[index].id,
                                        entry.ligand_atoms,
                                        entry.torsions,
                                        &entry.ligand_bucket,
                                        entry.prepared.prepare_ms(),
                                        cache,
                                        charge,
                                        search_ms,
                                        &failure,
                                    ),
                                    journal_device(cfg),
                                )?);
                                per_ticket_acks[ticket_pos].push((
                                    attempt.id,
                                    attempt.attempt,
                                    Err(Failure::Toolkit),
                                ));
                            }
                        }
                    }
                }
            }

            for (((ticket, grid), mut runs), acks) in ready_tickets
                .into_iter()
                .zip(ticket_grids)
                .zip(per_ticket_runs)
                .zip(per_ticket_acks)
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
                    let entry = live
                        .remove(&index)
                        .ok_or_else(|| exec_err("missing prepared payload for output ticket"))?;
                    screen_journal::observe(cfg, &tasks[index], run.total_evaluations())?;
                    let prior = screen_journal::prior_attempts(cfg, &tasks[index])?;
                    writer.submit(WriteJob {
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
                    })?;
                }
                progress |= writer.drain(&mut pipeline, &mut records, (cfg, tasks), false)?;
                let done: Vec<usize> = live
                    .keys()
                    .copied()
                    .filter(|i| pipeline.ledger().terminal(TaskId(*i as u64)).is_some())
                    .collect();
                for index in done {
                    live.remove(&index);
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
        while loads_started < load_limit {
            let head = live
                .iter()
                .find(|(_, l)| !grids.contains_key(&l.key) && !grid_errors.contains_key(&l.key))
                .map(|(i, l)| (*i, l.key.clone(), l.grid_bytes));
            let Some((index, key, bytes)) = head else {
                break;
            };
            if loads_started >= 1 {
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
            progress = true;
            loads_started += 1;
            match pipeline.start_grid_load(device, &key, bytes) {
                Ok(load) => {
                    let evicted_any = !load.evicted_grids().is_empty();
                    stats.grid_evictions += load.evicted_grids().len();
                    for evicted in load.evicted_grids() {
                        grids.remove(evicted);
                        resident_grid_bytes.remove(evicted);
                        fresh.remove(evicted);
                    }
                    let grid_start = Instant::now();
                    match DockGrid::build(&live[&index].prepared, session) {
                        Ok(grid) => {
                            stats.grid_build_ms += grid.charge.build_ms;
                            pipeline
                                .finish_grid_load(load, Ok(()), now)
                                .map_err(|e| pipe_err("finish_grid_load", e))?;
                            resident_grid_bytes.insert(key.clone(), bytes);
                            grids.insert(key.clone(), Rc::new(grid));
                            fresh.insert(key);
                            if evicted_any {
                                break;
                            }
                        }
                        Err((_, message)) => {
                            stats.grid_build_failures += 1;
                            stats.grid_build_failed_ms +=
                                grid_start.elapsed().as_secs_f64() * 1000.0;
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
                    if loads_started == 1 {
                        progress = false;
                    }
                    break;
                }
                Err(error) => return Err(pipe_err("start_grid_load", error)),
            }
        }

        // E. Termination and stall protection.
        if pending.is_empty() && !closed {
            pipeline.close();
            closed = true;
            progress = true;
        }
        if live.is_empty() && pending.is_empty() && writer.len() == 0 {
            break;
        }
        // A slow writer is backpressure, not a scheduler stall.
        if !progress && writer.len() > 0 {
            progress |= writer.drain(&mut pipeline, &mut records, (cfg, tasks), true)?;
        }
        if progress {
            idle_rounds = 0;
        } else {
            idle_rounds += 1;
            if idle_rounds >= 3 {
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
                        *record = Some(screen_journal::commit(
                            cfg,
                            &tasks[index],
                            cancelled,
                            journal_device(cfg),
                        )?);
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
    for (&stage, &elapsed) in &writer.stage_profile {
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
    total.grid_cache_hits += source.grid_cache_hits;
    total.grid_cache_misses += source.grid_cache_misses;
    total.grid_evictions += source.grid_evictions;
    total.grid_build_failures += source.grid_build_failures;
    total.grid_build_ms += source.grid_build_ms;
    total.grid_build_failed_ms += source.grid_build_failed_ms;
    total.batches += source.batches;
    total.max_batch_tasks = total.max_batch_tasks.max(source.max_batch_tasks);
    total.packed_launches += source.packed_launches;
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

fn drive_multi(cfg: &ScreenArgs, tasks: &[TaskDef]) -> Result<Outcome, (u8, String)> {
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
            let handle = scope.spawn(move || {
                let session = match CudaSession::new(ordinal) {
                    Ok(session) => session,
                    Err(error) => {
                        return Ok(Outcome {
                            records: local_tasks
                                .iter()
                                .map(|task| {
                                    TaskRecord::failed(
                                        &task.id,
                                        "device",
                                        format!(
                                            "CUDA device {ordinal} initialization failed: {error}"
                                        ),
                                        Cache::None,
                                    )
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
                    Some(&session),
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

fn format_summary_tsv(tasks: &[TaskDef], records: &[TaskRecord]) -> String {
    let mut out = String::new();
    let _ = write_summary_tsv(&mut out, tasks, records);
    out
}

fn write_summary_tsv(
    out: &mut dyn std::fmt::Write,
    tasks: &[TaskDef],
    records: &[TaskRecord],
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
            if record.has_artifacts() {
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
    write_ms_total: f64,
    task_phases_ms_total: f64,
    pipeline_overhead_ms: f64,
    cuda_kernel_ms_total: f64,
    cuda_htod_ms_total: f64,
    cuda_dtoh_ms_total: f64,
    cuda_grid_kernel_ms_total: f64,
    total_evaluations: usize,
    direct_refine_evaluations: usize,
    throughput_tasks_per_sec: f64,
    throughput_evaluations_per_sec: f64,
    buckets: Vec<BucketSummary>,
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
    let mut write_ms_total = 0.0;
    let mut task_phases_ms_total = 0.0;
    let mut cuda_kernel_ms_total = 0.0;
    let mut cuda_htod_ms_total = 0.0;
    let mut cuda_dtoh_ms_total = 0.0;
    let mut cuda_grid_kernel_ms_total = 0.0;
    let mut total_evaluations = 0usize;
    let mut direct_refine_evaluations = 0usize;
    let mut completed_total = 0usize;

    let mut by_bucket: BTreeMap<&str, Vec<&TaskRecord>> = BTreeMap::new();
    for r in &outcome.records {
        prepare_ms_total += finite(r.prepare_ms);
        grid_build_ms_total += finite(r.grid_build_ms);
        search_ms_total += finite(r.search_ms);
        refine_direct_ms_total += finite(r.refine_direct_ms);
        write_ms_total += finite(r.write_ms);
        task_phases_ms_total += finite(r.total_ms);
        total_evaluations += r.total_evaluations;
        direct_refine_evaluations += r.direct_refine_evaluations;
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
        write_ms_total,
        task_phases_ms_total,
        pipeline_overhead_ms,
        cuda_kernel_ms_total,
        cuda_htod_ms_total,
        cuda_dtoh_ms_total,
        cuda_grid_kernel_ms_total,
        total_evaluations,
        direct_refine_evaluations,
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
    let _ = writeln!(out, "  \"schema_version\": {},", json_escape(BATCH_SCHEMA));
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
    let _ = writeln!(out, "    \"manifest\": {},", json_escape(&cfg.manifest));
    if let Some(preset) = cfg.preset {
        let _ = writeln!(out, "    \"preset\": {},", json_escape(preset));
    }
    let _ = writeln!(
        out,
        "    \"backend\": {},",
        json_escape(cfg.backend.as_str())
    );
    let _ = writeln!(out, "    \"resident_mc\": {},", cfg.resident_mc);
    let _ = writeln!(out, "    \"ragged_mc\": {},", cfg.ragged_mc);
    let _ = writeln!(out, "    \"auto_ragged_mc\": {},", cfg.auto_ragged);
    let _ = writeln!(
        out,
        "    \"search_strategy\": {},",
        json_escape(cfg.search_strategy.strategy_id_str())
    );
    let _ = writeln!(
        out,
        "    \"rmsd_metric\": {},",
        json_escape(cfg.rmsd_metric.as_str())
    );
    let cuda_kernels = if cfg.backend == BackendKind::Cuda {
        CUDA_KERNELS
    } else {
        "none"
    };
    let _ = writeln!(out, "    \"cuda_kernels\": {},", json_escape(cuda_kernels));
    if cfg.backend == BackendKind::Cuda {
        let _ = writeln!(out, "    \"ptx_source\": {},", json_escape(CUDA_PTX_SOURCE));
    }
    let cuda_mapping = if cfg.backend != BackendKind::Cuda {
        "none"
    } else if cfg.ragged_mc && cfg.resident_mc {
        "ragged-warp-per-chain"
    } else if cfg.ragged_mc {
        "ragged-thread-per-pose"
    } else if cfg.resident_mc {
        "warp-per-chain"
    } else {
        cfg.cuda_mapping.as_str()
    };
    let _ = writeln!(out, "    \"cuda_mapping\": {},", json_escape(cuda_mapping));
    let _ = writeln!(
        out,
        "    \"optimizer\": {},",
        json_escape(cfg.requested_optimizer())
    );
    let _ = writeln!(
        out,
        "    \"scoring_profile\": {},",
        json_escape(cfg.scoring.as_str())
    );
    let _ = writeln!(out, "    \"default_seed\": {},", cfg.seed);
    write_cpu_thread_budget(out, "    ", cfg.cpu_budget);
    let _ = writeln!(out, "    \"spacing_angstrom\": {:.6},", finite(cfg.spacing));
    let _ = writeln!(out, "    \"max_inflight\": {},", cfg.max_inflight);
    let _ = writeln!(
        out,
        "    \"grid_cache_entries\": {},",
        cfg.grid_cache_entries
    );
    let _ = writeln!(out, "    \"prep_prefetch\": {},", cfg.prep_prefetch);
    let _ = writeln!(out, "    \"output_worker\": {},", cfg.output_worker);
    if cfg.parallel_output {
        let _ = writeln!(
            out,
            "    \"output_worker_count\": {},",
            cfg.output_worker_count()
        );
    }
    if cfg.device_diversity {
        let _ = writeln!(out, "    \"population_diversity\": \"cuda-direct-f64\",");
    }
    let _ = writeln!(
        out,
        "    \"refine_direct\": {},",
        json_escape(cfg.refine_direct.as_str())
    );
    match cfg.refine_selection {
        Some(selection) => {
            let _ = writeln!(out, "    \"refine_top_k\": {},", selection.top_k);
        }
        None => {
            let _ = writeln!(out, "    \"refine_top_k\": null,");
        }
    }
    let _ = writeln!(out, "    \"host_budget_bytes\": {},", cfg.host_budget_bytes);
    let _ = writeln!(
        out,
        "    \"device_budget_bytes\": {},",
        cfg.device_budget_bytes
    );
    let cuda_devices: &[i32] = if cfg.backend == BackendKind::Cuda {
        &cfg.devices
    } else {
        &[]
    };
    let _ = writeln!(out, "    \"devices\": {},", cuda_devices.len());
    let _ = writeln!(out, "    \"device_ordinals\": {:?},", cuda_devices);
    let _ = writeln!(
        out,
        "    \"max_inflight_per_device\": {},",
        cfg.max_inflight
    );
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
    let _ = writeln!(out, "    \"tasks_total\": {},", outcome.records.len());
    let _ = writeln!(out, "    \"completed\": {completed},");
    let _ = writeln!(out, "    \"failed\": {failed},");
    let _ = writeln!(out, "    \"cancelled\": {cancelled},");
    let _ = writeln!(out, "    \"pipeline_drained\": {},", outcome.drained);
    let _ = writeln!(
        out,
        "    \"credits_released\": {}",
        outcome.credits_released
    );
    let _ = writeln!(out, "  }},");
    let _ = writeln!(out, "  \"grid_cache\": {{");
    let _ = writeln!(out, "    \"hits\": {},", s.grid_cache_hits);
    let _ = writeln!(out, "    \"misses\": {},", s.grid_cache_misses);
    let _ = writeln!(out, "    \"evictions\": {},", s.grid_evictions);
    let _ = writeln!(out, "    \"build_failures\": {},", s.grid_build_failures);
    let _ = writeln!(
        out,
        "    \"grid_build_ms_total\": {:.3}",
        finite(s.grid_build_ms)
    );
    let _ = writeln!(out, "  }},");
    let _ = writeln!(
        out,
        "  \"batches\": {{ \"dispatched\": {}, \"max_tasks\": {}, \"packed_launches\": {}, \"packed_tasks\": {}, \"ragged_packed_launches\": {} }},",
        s.batches, s.max_batch_tasks, s.packed_launches, s.packed_tasks, s.ragged_launches
    );
    let _ = writeln!(out, "  \"total_ms\": {:.3},", finite(total_ms));
    if cfg.profile_stages {
        if cfg.devices.len() <= 1 {
            let _ = writeln!(
                out,
                "  \"managed_host_charge_peak_bytes\": {},",
                s.managed_host_charge_peak_bytes
            );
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
    let _ = writeln!(
        out,
        "    \"total_evaluations\": {},",
        telemetry.total_evaluations
    );
    let _ = writeln!(
        out,
        "    \"tasks_with_unknown_evaluations\": {},",
        outcome
            .records
            .iter()
            .filter(|r| !r.evaluations_complete)
            .count()
    );
    let _ = writeln!(
        out,
        "    \"direct_refine_evaluations\": {},",
        telemetry.direct_refine_evaluations
    );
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
             \"search_ms\": {:.3}, \"refine_direct_ms\": {:.3}, \"write_ms\": {:.3}, \"cuda_kernel_ms\": {}, \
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
            if record.has_artifacts() {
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
    for task in tasks {
        check_output_dir_writable(
            Path::new(&task.dock.out_dir),
            &TASK_ARTIFACTS,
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
    let mut restored = BTreeMap::new();
    let pending = if cfg.resume {
        let plan = if sharded {
            let manifest = text.as_deref().unwrap_or_default();
            let (plan, own) = screen_journal::plan_shard(&cfg, manifest, &base, total)?;
            tasks = own;
            plan
        } else {
            let plan = screen_journal::plan(&cfg, &mut tasks)?;
            let mut indices =
                fd_optim::slurm_shard::shard_indices(total, cfg.shard_count, cfg.shard_index)
                    .map_err(|e| usage_err(e.to_string()))?
                    .peekable();
            tasks.retain(|task| {
                if indices.peek() != Some(&task.ordinal) {
                    return false;
                }
                indices.next();
                true
            });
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
        let journal = {
            let expected: Vec<_> = tasks
                .iter()
                .map(|task| (task.ordinal, task.id.as_str()))
                .collect();
            journal::Journal::open(&out_dir, &plan, &expected).map_err(exec_err)?
        };
        if let Some(preview) = &cfg.parquet_preview {
            if journal.is_canonical() {
                parquet::Preview::bind_journal(preview, journal.run_id()).map_err(|e| {
                    exec_err(format!("cannot bind the canonical result collector ({e})"))
                })?;
            }
        }
        if let Some(failed) = screen_journal::recover(&cfg, &journal, &tasks).map_err(exec_err)? {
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
        cfg.journal = Some(std::sync::Arc::new(std::sync::Mutex::new(journal)));
        pending
    } else {
        check_legacy_output(&cfg, &out_dir, &tasks)?;
        tasks.len()
    };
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
            remove_stale_artifacts(Path::new(&def.dock.out_dir), &TASK_ARTIFACTS)?;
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
        match cfg.partition {
            PartitionMode::Static => drive_multi(&cfg, pending)?,
            PartitionMode::WorkQueue => drive_dynamic(&cfg, pending, |ordinal| {
                CudaSession::new(ordinal)
                    .map(Some)
                    .map_err(|e| e.to_string())
            })?,
        }
    } else {
        drive(&cfg, pending, session.as_ref())?
    };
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
        let summary = format_summary_tsv(&tasks, &outcome.records);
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
        if journal.is_canonical() {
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
            write_summary_tsv(out, &tasks, &outcome.records)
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
mod tests {
    use super::*;
    use crate::dock::checked_effort;
    use crate::scratch::Scratch;

    #[test]
    fn profile_stages_is_opt_in_and_rejects_duplicates() {
        let args = ["--manifest", "unused", "--out-dir", "unused"].map(str::to_owned);
        assert!(!parse_args(&args).unwrap().profile_stages);
        let mut args = args.to_vec();
        args.push("--profile-stages".to_owned());
        assert!(parse_args(&args).unwrap().profile_stages);
        args.push("--profile-stages".to_owned());
        assert!(parse_args(&args)
            .err()
            .unwrap()
            .1
            .contains("duplicate option"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn interrupted_screen_reuses_a_durable_commit_and_retries_an_uncommitted_task() {
        let _guard = journal::JOURNAL_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let scratch = Scratch::new("fd-screen-journal-replay");
        let dir = &scratch.0;
        let fixture = format!(
            "{}/../../fixtures/pdb_complexes/3ptb",
            env!("CARGO_MANIFEST_DIR")
        );
        let manifest = dir.join("request.json");
        let entries = ["first", "second"].map(|id| format!(
            r#"{{"task_id":"{id}","receptor":"{fixture}/receptor.fdmol","ligand":"{fixture}/ligand.fdmol","box_json":"{fixture}/box.json"}}"#
        ));
        fs::write(&manifest, format!("[{}]", entries.join(","))).unwrap();
        let output = dir.join("out");
        let args = [
            "--manifest",
            manifest.to_str().unwrap(),
            "--out-dir",
            output.to_str().unwrap(),
            "--resume",
            "--output-worker",
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "3",
            "--local-evals",
            "32",
            "--spacing",
            "1",
            "--cpu-threads",
            "1",
            "--num-modes",
            "1",
        ]
        .map(str::to_owned);
        journal::FAIL_AT.with(|point| point.set(Some("after_commit")));
        let failure = run(&args).unwrap_err();
        assert!(failure.1.contains("after_commit"), "{failure:?}");
        assert!(!output.join("batch_manifest.json").exists());
        let committed_poses = fs::read(output.join("tasks/first/poses.pdbqt")).unwrap();
        let prefix = fs::read(output.join("journal.jsonl")).unwrap();
        run(&args).unwrap();
        let ledger = fs::read(output.join("journal.jsonl")).unwrap();
        assert!(ledger.starts_with(&prefix));
        assert_eq!(
            fs::read(output.join("tasks/first/poses.pdbqt")).unwrap(),
            committed_poses
        );
        let summary = fs::read_to_string(output.join("batch_summary.tsv")).unwrap();
        let ids: Vec<_> = summary
            .lines()
            .skip(1)
            .map(|line| line.split('\t').next().unwrap())
            .collect();
        assert_eq!(ids, ["first", "second"]);
        let events = String::from_utf8(ledger).unwrap();
        assert_eq!(events.matches(r#""kind":"committed""#).count(), 2);
        let report = fs::read_to_string(output.join("batch_manifest.json")).unwrap();
        assert!(report.contains(r#""verified_tasks_reused": 1"#));
    }

    #[test]
    fn lead_pending_keeps_pending_order_for_every_done_set() {
        for count in 0..=5usize {
            for done in 0..1u32 << count {
                let original: Vec<_> = (0..count).collect();
                let mut items = original.clone();
                let lead = lead_pending(&mut items, |item| Ok::<_, ()>(done & (1 << *item) == 0));
                let expected: Vec<_> = original
                    .iter()
                    .copied()
                    .filter(|item| done & (1 << item) == 0)
                    .collect();
                assert_eq!(items[..lead.unwrap()], expected, "{count} {done:b}");
                items.sort_unstable();
                assert_eq!(items, original, "{count} {done:b}");
            }
        }
    }

    /// Resume with arbitrary tasks already committed but no finalized batch.
    #[cfg(target_os = "linux")]
    #[test]
    fn resume_with_interleaved_commits_matches_a_fresh_screen_in_manifest_order() {
        let _guard = journal::JOURNAL_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let scratch = Scratch::new("fd-screen-journal-interleaved");
        let dir = &scratch.0;
        let fixture = format!(
            "{}/../../fixtures/pdb_complexes/3ptb",
            env!("CARGO_MANIFEST_DIR")
        );
        // Distinct seeds and two preparation failures expose any mispairing of
        // a task with another task's record.
        let ids = ["a", "b", "c", "d", "e"];
        let entries = ids.iter().zip(3..).map(|(id, seed)| {
            let entry = seeded_3ptb_entry(&fixture, id, seed);
            if matches!(*id, "c" | "d") {
                entry.replace("ligand.fdmol", "absent.fdmol")
            } else {
                entry
            }
        });
        let manifest_text = format!("[{}]", entries.collect::<Vec<_>>().join(","));
        let manifest = dir.join("request.json");
        fs::write(&manifest, &manifest_text).unwrap();
        let args = |out: &Path| {
            [
                "--manifest",
                manifest.to_str().unwrap(),
                "--out-dir",
                out.to_str().unwrap(),
                "--resume",
                "--exhaustiveness",
                "1",
                "--mc-steps",
                "2",
                "--local-evals",
                "16",
                "--spacing",
                "1",
                "--cpu-threads",
                "1",
                "--num-modes",
                "1",
            ]
            .map(str::to_owned)
        };
        // Everything but timing and grid-cache reuse, which depend on the run.
        let rows = |out: &Path| -> Vec<Vec<String>> {
            fs::read_to_string(out.join("batch_summary.tsv"))
                .unwrap()
                .lines()
                .map(|line| {
                    let cells: Vec<_> = line.split('\t').map(str::to_owned).collect();
                    [&cells[..6], &cells[8..]].concat()
                })
                .collect()
        };
        let task_lines = |out: &Path| -> Vec<String> {
            fs::read_to_string(out.join("batch_manifest.json"))
                .unwrap()
                .lines()
                .filter_map(|line| line.split_once("\"seed\":"))
                .map(|(_, tail)| tail.split(',').next().unwrap().trim().to_owned())
                .collect()
        };

        let fresh = dir.join("fresh");
        let failed = run(&args(&fresh)).unwrap_err();
        let expected = rows(&fresh);
        assert_eq!(expected.len(), ids.len() + 1);
        let seeds = task_lines(&fresh);
        assert_eq!(seeds.len(), ids.len());
        // Terminal evaluation totals, which a resume must reproduce exactly.
        let totals = |out: &Path| -> Vec<(String, u64)> {
            let text = fs::read_to_string(out.join("batch_manifest.json")).unwrap();
            let Json::Obj(top) = parse_json(&text).unwrap() else {
                panic!("manifest is not an object");
            };
            let Some((_, Json::Obj(stage))) = top.into_iter().find(|(k, _)| k == "stage_timing_ms")
            else {
                panic!("no stage_timing_ms object");
            };
            [
                "total_evaluations",
                "direct_refine_evaluations",
                "tasks_with_unknown_evaluations",
            ]
            .map(|key| match stage.iter().find(|(k, _)| k == key) {
                Some((_, Json::Uint(n))) => (key.to_owned(), *n),
                other => panic!("{key}: {other:?}"),
            })
            .to_vec()
        };
        let fresh_totals = totals(&fresh);
        assert!(fresh_totals[0].1 > 0, "{fresh_totals:?}");
        let fresh_b = journal_attempt_spent(
            &fs::read_to_string(fresh.join("journal.jsonl")).unwrap(),
            "b",
        );
        assert!(
            matches!(fresh_b[..], [Some(spent)] if spent > 0),
            "{fresh_b:?}"
        );

        for (case, committed) in [&[][..], &[1, 3], &[0, 4], &[0, 1, 2, 3, 4]]
            .into_iter()
            .enumerate()
        {
            let out = dir.join(format!("case-{case}"));
            {
                let mut cfg = parse_args(&args(&out)).unwrap();
                let mut tasks = parse_manifest(&manifest_text, dir, &cfg).unwrap();
                let plan = screen_journal::plan(&cfg, &mut tasks).unwrap();
                let listed: Vec<_> = tasks
                    .iter()
                    .map(|task| (task.ordinal, task.id.as_str()))
                    .collect();
                let journal = journal::Journal::open(&out, &plan, &listed).unwrap();
                let mut done = Vec::new();
                for &ordinal in committed {
                    let mut def = tasks[ordinal].clone();
                    def.journal_attempt = 1;
                    def.dock.out_dir = journal
                        .stage_path(ordinal, 1)
                        .to_string_lossy()
                        .into_owned();
                    done.push(def);
                }
                cfg.journal = Some(std::sync::Arc::new(std::sync::Mutex::new(journal)));
                if !done.is_empty() {
                    let outcome = drive(&cfg, &done, None).unwrap();
                    for (def, record) in done.iter().zip(outcome.records) {
                        screen_journal::commit(&cfg, def, record, None).unwrap();
                    }
                }
                // An interrupted attempt of a pending task is retried.
                if case == 1 {
                    let mut def = tasks[2].clone();
                    def.journal_attempt = 1;
                    screen_journal::intent(&cfg, &def).unwrap();
                }
                // An interrupted attempt that observed search work but never
                // sealed refinement: its effort is recorded yet unknown in sum.
                if case == 2 {
                    let mut def = tasks[1].clone();
                    def.journal_attempt = 1;
                    screen_journal::intent(&cfg, &def).unwrap();
                    screen_journal::observe(&cfg, &def, 7).unwrap();
                }
            }
            assert!(!out.join("batch_manifest.json").exists());

            assert_eq!(run(&args(&out)).unwrap_err(), failed, "case {case}");
            assert_eq!(rows(&out), expected, "case {case}");
            assert_eq!(task_lines(&out), seeds, "case {case}");
            for id in ["a", "b", "e"] {
                let poses = Path::new("tasks").join(id).join("poses.pdbqt");
                assert_eq!(
                    fs::read(out.join(&poses)).unwrap(),
                    fs::read(fresh.join(&poses)).unwrap(),
                    "case {case}: {id}"
                );
            }
            let report = fs::read_to_string(out.join("batch_manifest.json")).unwrap();
            assert!(report.contains(&format!(r#""verified_tasks_reused": {}"#, committed.len())));
            let events = fs::read_to_string(out.join("journal.jsonl")).unwrap();
            assert_eq!(events.matches(r#""kind":"committed""#).count(), ids.len());
            assert_eq!(
                journal_attempt_spent(&events, "c").len(),
                if case == 1 { 2 } else { 1 }
            );
            // The prior observation stays in the ledger, apart from the
            // terminal totals, which equal a fresh screen's.
            let prior = r#""search_evaluations":7,"search_complete":true,"refinement_evaluations":0,"refinement_complete":false"#;
            assert_eq!(events.matches(prior).count(), usize::from(case == 2));
            let expected_b: Vec<_> = if case == 2 { vec![None] } else { vec![] }
                .into_iter()
                .chain(fresh_b.iter().copied())
                .collect();
            assert_eq!(
                journal_attempt_spent(&events, "b"),
                expected_b,
                "case {case}"
            );
            assert_eq!(totals(&out), fresh_totals, "case {case}");
        }

        // A shard that owns no task still finalizes an empty batch.
        fs::write(
            &manifest,
            format!("[{}]", seeded_3ptb_entry(&fixture, "a", 3)),
        )
        .unwrap();
        let empty = dir.join("empty");
        let mut shard = args(&empty).to_vec();
        shard.extend(["--shard-index", "1", "--shard-count", "2"].map(str::to_owned));
        run(&shard).unwrap();
        assert_eq!(rows(&empty).len(), 1);
        assert!(task_lines(&empty).is_empty());
    }

    /// Cells of every canonical row by table, ignoring the columns derived
    /// from the run id, and the attempt history and work that legitimately
    /// differ for a task whose earlier attempt was interrupted, so two runs of
    /// one request compare equal.
    #[cfg(target_os = "linux")]
    fn canonical_projection(dataset: &Path) -> Vec<(&'static str, Vec<String>)> {
        use ::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use arrow_array::Array;
        let mut rows = Vec::new();
        for table in ["molecules", "conformers", "tasks", "poses"] {
            let file =
                fs::File::open(dataset.join(format!("chunks/000000/{table}.parquet"))).unwrap();
            for batch in ParquetRecordBatchReaderBuilder::try_new(file)
                .unwrap()
                .build()
                .unwrap()
            {
                let batch = batch.unwrap();
                for row in 0..batch.num_rows() {
                    let cells: Vec<_> = batch
                        .schema()
                        .fields()
                        .iter()
                        .zip(batch.columns())
                        .filter(|(field, _)| {
                            !matches!(
                                field.name().as_str(),
                                "run_id"
                                    | "pose_id"
                                    | "parent_pose_id"
                                    | "evaluations"
                                    | "work_evaluations"
                                    | "attempts"
                                    | "attempt_id"
                            )
                        })
                        .map(|(field, column)| {
                            format!("{}={:?}", field.name(), column.slice(row, 1))
                        })
                        .collect();
                    rows.push((table, cells));
                }
            }
        }
        rows
    }

    /// Effort of each attempt of `id` as the journal recorded it: known only
    /// when both the search and refinement counters were complete.
    #[cfg(target_os = "linux")]
    fn journal_attempt_spent(ledger: &str, id: &str) -> Vec<Option<u64>> {
        fn number(line: &str, key: &str) -> u64 {
            let at = line.find(key).unwrap() + key.len();
            line[at..]
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .unwrap()
                .parse()
                .unwrap()
        }
        let mut attempts: Vec<Option<u64>> = Vec::new();
        for line in ledger
            .lines()
            .filter(|l| l.contains(&format!(r#""task_id":"{id}""#)) && l.contains(r#""kind":""#))
        {
            let attempt = number(line, r#""attempt":"#) as usize;
            if line.contains(r#""kind":"intent""#) {
                attempts.push(None);
            } else if line.contains(r#""work":{"#) {
                let done = line.contains(r#""search_complete":true"#)
                    && line.contains(r#""refinement_complete":true"#);
                attempts[attempt - 1] = done.then(|| {
                    number(line, r#""search_evaluations":"#)
                        + number(line, r#""refinement_evaluations":"#)
                });
            }
        }
        attempts
    }

    #[cfg(target_os = "linux")]
    fn seeded_3ptb_entry(fixture: &str, id: &str, seed: u32) -> String {
        format!(
            r#"{{"task_id":"{id}","seed":{seed},"receptor":"{fixture}/receptor.fdmol","ligand":"{fixture}/ligand.fdmol","box_json":"{fixture}/box.json"}}"#
        )
    }

    #[cfg(target_os = "linux")]
    fn canonical_resume_args(dir: &Path, name: &str) -> Vec<String> {
        let manifest = dir.join("request.json");
        if !manifest.exists() {
            let fixture = format!(
                "{}/../../fixtures/pdb_complexes/3ptb",
                env!("CARGO_MANIFEST_DIR")
            );
            let tiny = format!(
                r#"{{"task_id":"tiny","receptor":"{fixture}/receptor.fdmol","ligand":"{fixture}/ligand.fdmol","box":{{"center":[-1.8555,14.366,16.748],"size":[0.5,0.5,0.5]}}}}"#
            );
            let missing = format!(
                r#"{{"task_id":"missing","receptor":"{fixture}/absent.fdmol","ligand":"{fixture}/ligand.fdmol","box_json":"{fixture}/box.json"}}"#
            );
            fs::write(
                &manifest,
                format!(
                    "[{},{tiny},{missing},{}]",
                    seeded_3ptb_entry(&fixture, "good-1", 3),
                    seeded_3ptb_entry(&fixture, "good-2", 9)
                ),
            )
            .unwrap();
        }
        canonical_cli_args(
            &manifest,
            &dir.join(format!("{name}-out")),
            &dir.join(format!("{name}-ds")),
        )
    }

    #[cfg(target_os = "linux")]
    fn canonical_cli_args(manifest: &Path, out: &Path, dataset: &Path) -> Vec<String> {
        [
            "--manifest",
            manifest.to_str().unwrap(),
            "--out-dir",
            out.to_str().unwrap(),
            "--parquet-dir",
            dataset.to_str().unwrap(),
            "--result-schema",
            "v1",
            "--refine-direct",
            "rescore",
            "--resume",
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "2",
            "--local-evals",
            "48",
            "--num-modes",
            "2",
            "--spacing",
            "1",
            "--cpu-threads",
            "1",
        ]
        .map(str::to_owned)
        .to_vec()
    }

    /// Entry of the interrupted process: runs the screen until the journal
    /// boundary named by the environment exits it.
    #[cfg(target_os = "linux")]
    #[test]
    fn canonical_resume_child() {
        if let Some(args) = std::env::var_os("FD_TEST_SCREEN_ARGS") {
            let args: Vec<String> = args
                .to_str()
                .unwrap()
                .split('\n')
                .map(str::to_owned)
                .collect();
            let _ = run(&args);
        }
    }

    #[cfg(target_os = "linux")]
    fn assert_receipt_counts<'a>(
        out: &Path,
        ledger: &str,
        statuses: impl Iterator<Item = &'a String>,
        expected_total: usize,
        expected_not_completed: usize,
        context: &str,
    ) {
        let summary = fs::read_to_string(out.join("batch_summary.tsv")).unwrap();
        let mut summary_lines = summary.lines();
        let header = summary_lines.next().unwrap();
        assert!(
            header.starts_with("task_id\tstatus\t"),
            "{context}: {header}"
        );
        let mut summary_total = 0usize;
        let mut summary_not_completed = 0usize;
        for row in summary_lines {
            let mut cols = row.split('\t');
            let _id = cols.next().unwrap();
            let status = cols.next().unwrap();
            summary_total += 1;
            if status != "completed" {
                summary_not_completed += 1;
            }
        }
        assert_eq!(
            (summary_total, summary_not_completed),
            (expected_total, expected_not_completed),
            "{context}: batch_summary.tsv"
        );

        let object = |json: Json| journal::Object::from_json(json).unwrap();
        let child = |parent: &journal::Object, key| object(parent.get(key).unwrap().clone());
        let batch_raw = fs::read_to_string(out.join("batch_manifest.json")).unwrap();
        let accounting = child(&object(parse_json(&batch_raw).unwrap()), "accounting");
        let manifest_total = accounting.usize("tasks_total").unwrap();
        let manifest_completed = accounting.usize("completed").unwrap();
        let manifest_failed = accounting.usize("failed").unwrap();
        let manifest_cancelled = accounting.usize("cancelled").unwrap();
        assert_eq!(
            manifest_completed + manifest_failed + manifest_cancelled,
            manifest_total,
            "{context}: batch_manifest.json accounting"
        );
        assert_eq!(
            (manifest_total, manifest_failed + manifest_cancelled),
            (expected_total, expected_not_completed),
            "{context}: batch_manifest.json"
        );

        let mut sealed_not_completed = BTreeMap::new();
        let mut committed_not_completed = 0usize;
        let mut committed_total = 0usize;
        let mut finalized_failed = None;
        for line in ledger.lines() {
            let event = child(&object(parse_json(line).unwrap()), "event");
            match event.string("kind").unwrap() {
                "sealed" => {
                    let ord = event.usize("ordinal").unwrap();
                    let att = event.usize("attempt").unwrap();
                    let rec = child(&event, "record");
                    sealed_not_completed
                        .insert((ord, att), rec.string("status").unwrap() != "completed");
                }
                "committed" => {
                    let ord = event.usize("ordinal").unwrap();
                    let att = event.usize("attempt").unwrap();
                    committed_total += 1;
                    if *sealed_not_completed
                        .get(&(ord, att))
                        .expect("committed seal")
                    {
                        committed_not_completed += 1;
                    }
                }
                "finalized" => {
                    finalized_failed = Some(event.usize("failed").unwrap());
                }
                _ => {}
            }
        }
        assert_eq!(
            (committed_total, committed_not_completed, finalized_failed),
            (
                expected_total,
                expected_not_completed,
                Some(expected_not_completed)
            ),
            "{context}: journal.jsonl"
        );

        let (ds_total, ds_not_completed) = statuses.fold((0, 0), |(n, failed), status| {
            (n + 1, failed + usize::from(status != "Completed"))
        });
        assert_eq!(
            (ds_total, ds_not_completed),
            (expected_total, expected_not_completed),
            "{context}: canonical dataset"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn canonical_resume_survives_exit_at_every_journal_boundary() {
        let _guard = journal::JOURNAL_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let scratch = Scratch::new("fd-screen-canonical-boundaries");
        let dir = &scratch.0;
        let pid = std::process::id();
        let candidate = |n: u32| dir.join(format!("collide-{pid}-{n}"));
        let existing = candidate(0);
        fs::create_dir(&existing).unwrap();
        let sentinel = existing.join("keep.txt");
        fs::write(&sentinel, b"intact").unwrap();
        let owned_inner = {
            use std::os::unix::fs::PermissionsExt;
            let inner = Scratch::new_in(dir, "collide");
            assert_eq!(inner.0, candidate(1));
            assert!(inner.0.is_dir());
            let mode = fs::metadata(&inner.0).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700);
            inner.0.clone()
        };
        assert!(!owned_inner.exists());
        assert_eq!(fs::read(&sentinel).unwrap(), b"intact");
        fs::remove_file(&sentinel).unwrap();
        fs::remove_dir(&existing).unwrap();

        let reference = canonical_resume_args(dir, "reference");
        let failed = run(&reference).unwrap_err();
        let reference_ds = dir.join("reference-ds");
        let baseline = parquet::read_histories(&reference_ds);
        let expected_total = baseline.len();
        let expected_not_completed = baseline.iter().filter(|t| t.status != "Completed").count();
        assert_eq!((expected_total, expected_not_completed), (4, 2));
        let expected_err = format!(
            "{expected_not_completed} of {expected_total} tasks did not complete; see batch_summary.tsv"
        );
        assert_eq!(failed, (1, expected_err.clone()));
        let events = fs::read_to_string(dir.join("reference-out/journal.jsonl")).unwrap();
        assert_receipt_counts(
            &dir.join("reference-out"),
            &events,
            baseline.iter().map(|h| &h.status),
            expected_total,
            expected_not_completed,
            "reference",
        );
        let expected = canonical_projection(&reference_ds);
        assert!(!expected.is_empty());
        assert_eq!(events.matches(r#""kind":"committed""#).count(), 4);

        let crash = |args: &[String], point: &str| {
            std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "screen::tests::canonical_resume_child",
                    "--nocapture",
                ])
                .env("FD_TEST_SCREEN_ARGS", args.join("\n"))
                .env("FD_TEST_SCREEN_JOURNAL_CRASH", point)
                .output()
                .unwrap()
        };
        // Journal-wide windows before the first task result are covered by the
        // journal's own boundary test; these are the windows that involve a
        // sealed canonical record, the final dataset or the batch marker.
        let points = [
            "after_observed",
            "before_seal",
            "after_seal",
            "after_task_publication",
            "before_finalized",
            "after_finalized",
            "after_dataset",
            "after_manifest",
        ];
        for point in points {
            let args = canonical_resume_args(dir, point);
            let output = crash(&args, point);
            assert_eq!(output.status.code(), Some(91), "{point}: {output:?}");
            let out = dir.join(format!("{point}-out"));
            let dataset = dir.join(format!("{point}-ds"));
            // The batch completion marker never precedes a finished dataset.
            if out.join("batch_manifest.json").exists() {
                assert!(dataset.join("manifest.json").exists(), "{point}");
            }
            if matches!(point, "before_finalized" | "after_finalized") {
                assert!(!dataset.exists(), "{point}: published before commitment");
                // The staged copy survives the crash and is reused or replaced.
                assert!(
                    fs::read_dir(dir).unwrap().any(|entry| entry
                        .unwrap()
                        .file_name()
                        .to_string_lossy()
                        .starts_with(".fd-stage-")),
                    "{point}: no staged dataset"
                );
            }
            let prefix = fs::read(out.join("journal.jsonl")).unwrap_or_default();
            let failed = run(&args).unwrap_err();
            assert_eq!(failed, (1, expected_err.clone()), "{point}");
            let events = fs::read_to_string(out.join("journal.jsonl")).unwrap();
            assert!(events.as_bytes().starts_with(&prefix), "{point}");
            let resumed = parquet::read_histories(&dataset);
            assert_receipt_counts(
                &out,
                &events,
                resumed.iter().map(|h| &h.status),
                expected_total,
                expected_not_completed,
                point,
            );
            // One terminal per task, whatever was interrupted.
            for id in ["good-1", "tiny", "missing", "good-2"] {
                let committed = r#""kind":"committed","ordinal":"#;
                let count = events
                    .lines()
                    .filter(|line| {
                        line.contains(committed) && line.contains(&format!(r#""task_id":"{id}""#))
                    })
                    .count();
                assert_eq!(count, 1, "{point}: {id}");
            }
            let actual = canonical_projection(&dataset);
            assert_eq!(actual.len(), expected.len(), "{point}");
            // Attempt history and work are checked below.
            assert_eq!(actual, expected, "{point}");
            let mut interrupted = 0;
            for (got, want) in resumed.iter().zip(&baseline) {
                assert_eq!((&got.task_id, &got.status), (&want.task_id, &want.status));
                let journal = journal_attempt_spent(&events, &got.task_id);
                // A preparation rejection records no attempt for the journal's
                // last one; every other task records one per journal attempt.
                let recorded = journal.len() - usize::from(got.status == "Rejected");
                assert_eq!(got.attempts.len(), recorded, "{point}: {got:?}");
                for (i, (id, ordinal, status, spent)) in got.attempts.iter().enumerate() {
                    assert_eq!(id, &format!("{}#attempt-{i}", got.task_id), "{point}");
                    assert_eq!(*ordinal, i as u64, "{point}");
                    if i + 1 < journal.len() {
                        assert_eq!(status, "Failed", "{point}");
                        assert_eq!(*spent, journal[i], "{point}: {got:?}");
                    }
                }
                // Task effort is the checked sum, unknown if any part is.
                let sum = got
                    .attempts
                    .iter()
                    .try_fold(0u64, |sum, a| a.3.and_then(|n| sum.checked_add(n)));
                if !got.attempts.is_empty() {
                    assert_eq!(got.work, sum, "{point}: {got:?}");
                }
                // Poses belong to the final attempt of their task.
                let last = format!("{}#attempt-{}", got.task_id, journal.len() - 1);
                assert!(got.poses.iter().all(|(_, attempt)| *attempt == last));
                assert_eq!(got.poses.len(), want.poses.len(), "{point}");
                if journal.len() > 1 {
                    interrupted += 1;
                    if got.status == "Completed" {
                        // The same seed repeats the same final work.
                        assert_eq!(
                            got.attempts.last().map(|a| a.3),
                            want.attempts.last().map(|a| a.3),
                            "{point}"
                        );
                    }
                }
            }
            // Tasks in flight at the crash resume as a later attempt; tasks
            // committed before it are never re-run.
            let in_flight = !matches!(
                point,
                "before_finalized" | "after_finalized" | "after_dataset" | "after_manifest"
            );
            assert_eq!(interrupted > 0, in_flight, "{point}");
            if matches!(point, "after_observed" | "before_seal") {
                // Observed search work without refinement is unknown, not zero.
                for task in resumed.iter().filter(|t| t.attempts.len() > 1) {
                    assert_eq!(task.attempts[0].3, None, "{point}");
                    assert_eq!(task.work, None, "{point}");
                }
            }
            assert!(out.join("batch_manifest.json").exists(), "{point}");
            let stale: Vec<_> = fs::read_dir(dir)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                .filter(|name| name.starts_with(".fd-stage-"))
                .collect();
            assert!(stale.is_empty(), "{point}: {stale:?}");
        }
        // A lone completed task sealed but not committed: the interrupted
        // attempt is fully observed, so its effort is known and repeats.
        let single = dir.join("single.json");
        let request = fs::read_to_string(dir.join("request.json")).unwrap();
        let first = &request[1..request.find(r#"},{"task_id":"tiny""#).unwrap() + 1];
        fs::write(&single, format!("[{first}]")).unwrap();
        let mut args = canonical_resume_args(dir, "known");
        let at = args.iter().position(|a| a == "--manifest").unwrap() + 1;
        args[at] = single.to_str().unwrap().to_owned();
        let output = crash(&args, "after_task_publication");
        assert_eq!(output.status.code(), Some(91), "{output:?}");
        run(&args).unwrap();
        let known = &parquet::read_histories(&dir.join("known-ds"))[0];
        assert_eq!(known.attempts.len(), 2, "{known:?}");
        let (_, _, status, spent) = &known.attempts[0];
        assert_eq!((status.as_str(), spent.is_some()), ("Failed", true));
        assert_eq!(known.attempts[1].3, *spent, "{known:?}");
        assert_eq!(known.work, spent.map(|n| 2 * n));
        assert!(known
            .poses
            .iter()
            .all(|(_, a)| a == &format!("{}#attempt-1", known.task_id)));
        // No resumed run altered the shared reference dataset.
        assert_eq!(parquet::read_histories(&reference_ds), baseline);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn canonical_resume_without_journal_log_refuses_existing_dataset_before_any_output() {
        let _guard = journal::JOURNAL_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let scratch = Scratch::new("fd-screen-canonical-headerless");
        let dir = &scratch.0;
        let out = dir.join("headerless-out");
        let dataset = dir.join("headerless-ds");
        // An interrupted header publication leaves only the private directory.
        let private = out.join(".screen-journal");
        fs::create_dir_all(&private).unwrap();
        fs::write(private.join("header-stale"), b"partial").unwrap();
        fs::create_dir(&dataset).unwrap();
        fs::write(dataset.join("keep.txt"), b"prior").unwrap();
        let names = |path: &Path| {
            let mut names: Vec<String> = fs::read_dir(path)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        };
        let args = canonical_resume_args(dir, "headerless");
        let (code, message) = run(&args).unwrap_err();
        assert_eq!(code, 2, "{message}");
        assert!(
            message.contains("--parquet-dir must name a new directory"),
            "{message}"
        );
        assert_eq!(names(&out), [".screen-journal"]);
        assert_eq!(names(&private), ["header-stale"]);
        assert_eq!(fs::read(private.join("header-stale")).unwrap(), b"partial");
        assert_eq!(names(&dataset), ["keep.txt"]);
        assert_eq!(fs::read(dataset.join("keep.txt")).unwrap(), b"prior");

        // The same root with an unused destination starts a new journal.
        let mut args = args;
        let at = args.iter().position(|a| a == "--parquet-dir").unwrap() + 1;
        let fresh = dir.join("headerless-fresh-ds");
        args[at] = fresh.to_str().unwrap().to_owned();
        let (code, message) = run(&args).unwrap_err();
        assert_eq!(code, 1, "{message}");
        assert!(out.join("journal.jsonl").is_file());
        assert!(fresh.join("manifest.json").is_file());
        assert_eq!(parquet::read_histories(&fresh).len(), 4);
        assert_eq!(fs::read(dataset.join("keep.txt")).unwrap(), b"prior");
        assert_eq!(names(&dataset), ["keep.txt"]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn canonical_resume_rejects_inconsistent_staged_terminal_before_journal_commit() {
        use crate::dock::{DockGrid, EnsemblePoses, PreparedDock, RefinementSpend, TotalClock};

        let _guard = journal::JOURNAL_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let scratch = Scratch::new("fd-screen-canonical-precommit-seal");
        let dir = &scratch.0;
        let fixture = format!(
            "{}/../../fixtures/pdb_complexes/3ptb",
            env!("CARGO_MANIFEST_DIR")
        );
        let manifest_path = dir.join("two.json");
        let manifest_text = format!(
            "[{},{}]",
            seeded_3ptb_entry(&fixture, "t0", 3),
            seeded_3ptb_entry(&fixture, "t1", 9)
        );
        fs::write(&manifest_path, &manifest_text).unwrap();

        let out_dir = dir.join("out");
        let dataset = dir.join("ds");
        let cli_args = canonical_cli_args(&manifest_path, &out_dir, &dataset);

        {
            let mut cfg = parse_args(&cli_args).unwrap();
            let mut tasks = parse_manifest(&manifest_text, dir, &cfg).unwrap();
            let admitted = parquet_preflight(&tasks, true).unwrap();
            let preview = parquet::Preview::new_canonical(dataset.clone(), admitted).unwrap();
            let plan = screen_journal::plan(&cfg, &mut tasks).unwrap();
            let expected: Vec<_> = tasks
                .iter()
                .map(|task| (task.ordinal, task.id.as_str()))
                .collect();
            let journal = journal::Journal::open(&out_dir, &plan, &expected).unwrap();
            parquet::Preview::bind_journal(&preview, journal.run_id()).unwrap();
            cfg.parquet_preview = Some(preview.clone());
            cfg.journal = Some(std::sync::Arc::new(std::sync::Mutex::new(journal)));

            let stage_and_capture = |cfg: &ScreenArgs,
                                     base_def: &TaskDef,
                                     attempt: usize,
                                     capture_id: &str|
             -> (TaskDef, TaskRecord) {
                let mut def = base_def.clone();
                def.journal_attempt = attempt;
                let stage = cfg
                    .journal
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap()
                    .stage_path(def.ordinal, attempt);
                def.dock.out_dir = stage.to_string_lossy().into_owned();
                screen_journal::intent(cfg, &def).unwrap();
                let prep = PreparedDock::prepare(&def.dock).unwrap();
                let grid = DockGrid::build_for_dock(&prep, None).unwrap();
                let search_run = prep.search(&grid, None, grid.charge).unwrap();
                let search_evals = search_run.total_evaluations();
                screen_journal::observe(cfg, &def, search_evals).unwrap();
                let prior = screen_journal::prior_attempts(cfg, &def).unwrap();
                let mut spend = RefinementSpend::default();
                let summary = parquet::with_task(&preview, capture_id, def.ordinal, &prior, || {
                    prep.finish_nodes_with_refinement_spend(
                        grid.nodes(),
                        search_run,
                        "miss",
                        TotalClock::Phases,
                        RefineDirectMode::Rescore,
                        None,
                        EnsemblePoses::Omit,
                        &mut spend,
                    )
                })
                .unwrap();
                let row = TaskRecord {
                    id: def.id.clone(),
                    status: "completed",
                    failure_kind: "",
                    message: String::new(),
                    best_score: Some(summary.best_reported_score),
                    modes_written: summary.modes_written,
                    total_evaluations: summary.total_evaluations,
                    evaluations_complete: true,
                    direct_refine_evaluations: summary.direct_refine_evaluations,
                    cache: Cache::Miss,
                    ligand_atoms: Some(prep.ligand_atom_count()),
                    torsions: Some(prep.torsion_count()),
                    ligand_bucket: ligand_bucket_name(
                        prep.ligand_atom_count(),
                        prep.torsion_count(),
                    ),
                    prepare_ms: 1.0,
                    grid_build_ms: 1.0,
                    search_ms: 1.0,
                    write_ms: 1.0,
                    refine_direct_ms: spend.ms,
                    cuda_timings: None,
                    total_ms: 4.0 + spend.ms,
                    attempts: attempt,
                };
                (def, row)
            };

            let (t0_def, t0_row) = stage_and_capture(&cfg, &tasks[0], 1, "t0");
            screen_journal::commit(&cfg, &t0_def, t0_row, None).unwrap();
            assert!(out_dir.join("tasks/t0/canonical/manifest.json").exists());

            // Attempt 1 has modes_written disagreeing with the staged canonical pose rows.
            let (t1_a1, mut bad_modes) = stage_and_capture(&cfg, &tasks[1], 1, "t1");
            bad_modes.modes_written += 1;
            let err = screen_journal::commit(&cfg, &t1_a1, bad_modes, None)
                .err()
                .expect("inconsistent modes_written must fail before journal commit");
            assert_eq!(err.0, 1);
            assert!(
                err.1
                    .contains("staged canonical result disagrees with journal terminal"),
                "{err:?}"
            );

            // Attempt 2 has incomplete effort accounting disagreeing with the staged attempt row.
            let (t1_a2, mut bad_spent) = stage_and_capture(&cfg, &tasks[1], 2, "t1");
            bad_spent.evaluations_complete = false;
            let err = screen_journal::commit(&cfg, &t1_a2, bad_spent, None)
                .err()
                .expect("inconsistent spent work must fail before journal commit");
            assert_eq!(err.0, 1);
            assert!(
                err.1
                    .contains("staged canonical result disagrees with journal terminal"),
                "{err:?}"
            );

            // Attempt 3 captured rows under another task id at the same ordinal.
            let (t1_a3, honest_row) = stage_and_capture(&cfg, &tasks[1], 3, "t0");
            let err = screen_journal::commit(&cfg, &t1_a3, honest_row, None)
                .err()
                .expect("mismatched captured task_id must fail before journal commit");
            assert_eq!(err.0, 1);
            assert!(
                err.1
                    .contains("staged canonical result disagrees with journal terminal"),
                "{err:?}"
            );

            assert!(!out_dir.join("tasks/t1").exists());
            let locked = cfg.journal.as_ref().unwrap().lock().unwrap();
            assert!(locked.terminal(0).is_some());
            assert!(locked.terminal(1).is_none());
            let raw = fs::read_to_string(out_dir.join("journal.jsonl")).unwrap();
            assert_eq!(
                raw.lines()
                    .filter(|l| {
                        l.contains(r#""task_id":"t1""#)
                            && (l.contains(r#""kind":"sealed""#)
                                || l.contains(r#""kind":"committed""#))
                    })
                    .count(),
                0
            );
        }

        // Resuming recovers committed t0 without rerunning it and completes t1 on attempt 4.
        run(&cli_args).unwrap();
        assert_eq!(result_dataset::validate(&dataset).unwrap(), 4);
        let histories = parquet::read_histories(&dataset);
        assert_eq!(histories.len(), 2);
        assert_eq!(histories[0].task_id, "t0");
        assert_eq!(histories[0].attempts.len(), 1);
        assert_eq!(histories[0].attempts[0].2, "Succeeded");
        assert_eq!(histories[1].task_id, "t1");
        assert_eq!(histories[1].attempts.len(), 4);
        for (retry, attempt) in histories[1].attempts.iter().take(3).enumerate() {
            assert_eq!(
                *attempt,
                (
                    format!("t1#attempt-{retry}"),
                    retry as u64,
                    "Failed".into(),
                    None
                )
            );
        }
        assert_eq!(histories[1].attempts[3].0, "t1#attempt-3");
        assert_eq!(histories[1].attempts[3].1, 3);
        assert_eq!(histories[1].attempts[3].2, "Succeeded");
        assert!(histories[1].attempts[3].3.is_some_and(|n| n > 0));
        assert_eq!(histories[1].work, None);
        assert!(histories[1]
            .poses
            .iter()
            .all(|(_, attempt)| attempt == "t1#attempt-3"));
    }

    #[test]
    fn dynamic_windows_keep_manifest_identity_and_worker_cache_after_device_init_failure() {
        let scratch = Scratch::new("fd-window-cache");
        let dir = scratch.0.join("out");
        let fixture = format!(
            "{}/../../fixtures/pdb_complexes/3ptb",
            env!("CARGO_MANIFEST_DIR")
        );
        let options = [
            "--manifest",
            "unused",
            "--out-dir",
            dir.to_str().unwrap(),
            "--mc-steps",
            "3",
            "--local-evals",
            "32",
            "--exhaustiveness",
            "2",
            "--spacing",
            "1.0",
            "--max-inflight",
            "1",
            "--prep-prefetch",
            "--output-worker",
        ];
        let mut cfg = parse_args(&options.map(str::to_owned)).unwrap();
        // Exercise the actual window driver on the CPU evaluator in this test.
        // CLI device-list validation only permits CUDA.
        cfg.devices = vec![0, 1];
        let defs = ["a", "b", "c", "d"].iter().enumerate().map(|(i, id)| format!(
            r#"{{"task_id":"{id}","seed":{i},"receptor":"{fixture}/receptor.fdmol","ligand":"{fixture}/ligand.fdmol","box_json":"{fixture}/box.json"}}"#
        )).collect::<Vec<_>>();
        let manifest = format!(r#"{{"tasks":[{}]}}"#, defs.join(","));
        let mut tasks = parse_manifest(&manifest, Path::new("."), &cfg).unwrap();
        tasks[1].dock.ligand_path = "missing-window-ligand".into();

        let result = drive_dynamic(&cfg, &tasks, |ordinal| match ordinal {
            0 => Err("simulated initialization failure".into()),
            _ => Ok(None),
        })
        .unwrap();
        assert_eq!(result.assigned_devices, vec![Some(1); 4]);
        assert!(result.credits_released && result.drained);
        assert_eq!(result.stats.grid_cache_misses, 1);
        assert_eq!(result.stats.grid_cache_hits, 2);
        for (index, (row, def)) in result.records.iter().zip(&tasks).enumerate() {
            assert_eq!(row.id, def.id);
            assert_eq!(row.status, if index == 1 { "failed" } else { "completed" });
        }

        let outage = drive_dynamic(&cfg, &tasks, |ordinal| {
            Err(format!("unavailable-{ordinal}"))
        })
        .unwrap();
        assert_eq!(outage.assigned_devices, vec![None; 4]);
        assert!(outage.records.iter().all(|row| row.failure_kind == "device"
            && row.message.contains("unavailable-0")
            && row.message.contains("unavailable-1")));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn device_schedule_parses_and_rejects_invalid_modes_before_dispatch() {
        let base = ["--manifest", "m", "--out-dir", "o"].map(str::to_owned);
        for (backend, schedule, expected) in [
            ("cuda", "dynamic", Some(PartitionMode::WorkQueue)),
            ("cuda", "static", Some(PartitionMode::Static)),
            ("cuda", "invalid", None),
            ("cpu", "dynamic", None),
        ] {
            let mut options = base.to_vec();
            options
                .extend(["--backend", backend, "--device-schedule", schedule].map(str::to_owned));
            assert_eq!(parse_args(&options).ok().map(|cfg| cfg.partition), expected);
        }
        assert_eq!(parse_args(&base).unwrap().partition, PartitionMode::Static);
    }

    #[test]
    fn grid_identity_includes_cuda_ptx_digest_only_for_cuda() {
        let fixture = format!(
            "{}/../../fixtures/pdb_complexes/3ptb",
            env!("CARGO_MANIFEST_DIR")
        );
        let argv = [
            "--manifest",
            "unused",
            "--out-dir",
            "unused",
            "--backend",
            "cuda",
        ]
        .map(str::to_owned);
        let cfg = parse_args(&argv).unwrap();
        let text = format!(
            r#"{{"tasks":[{{"task_id":"a","receptor":"{fixture}/receptor.fdmol","ligand":"{fixture}/ligand.fdmol","box_json":"{fixture}/box.json"}}]}}"#
        );
        let mut dock = parse_manifest(&text, Path::new("."), &cfg)
            .unwrap()
            .remove(0)
            .dock;
        let cuda = PreparedDock::prepare(&dock)
            .unwrap()
            .grid_identity()
            .unwrap();
        let digest = fd_cuda::grid_ptx_sha256();
        assert_eq!(digest.len(), 64);
        assert!(cuda.ends_with(&format!(
            "|backend=cuda-f32|kernels=rust|ptx_sha256={digest}"
        )));

        dock.backend = BackendKind::Cpu;
        let cpu = PreparedDock::prepare(&dock)
            .unwrap()
            .grid_identity()
            .unwrap();
        assert!(cpu.ends_with("|backend=cpu-f64"));
    }

    #[test]
    fn failed_preparation_defers_while_write_holds_credits_then_completes() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        use std::sync::Arc;
        use std::time::Duration;

        const BUDGET: u64 = 64 << 20;
        let fixtures = format!(
            "{}/../../fixtures/pdb_complexes/3ptb",
            env!("CARGO_MANIFEST_DIR")
        );
        let scratch = Scratch::new("fd-screen-bp");
        let out = &scratch.0;
        let task = |id: &str| {
            format!(
                r#"{{"task_id": "{id}", "receptor": "{fixtures}/receptor.fdmol", "ligand": "{fixtures}/ligand.fdmol", "box_json": "{fixtures}/box.json"}}"#
            )
        };
        let argv: Vec<String> = [
            "--manifest",
            "unused.json",
            "--out-dir",
            out.to_str().unwrap(),
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "3",
            "--local-evals",
            "32",
            "--num-modes",
            "3",
            "--spacing",
            "1.0",
            "--max-inflight",
            "2",
            "--host-budget-mib",
            "64",
            "--output-worker",
            "--profile-stages",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let cfg = parse_args(&argv).unwrap();
        let text = format!("{{\"tasks\": [{}, {}]}}", task("good"), task("bad"));
        let tasks = parse_manifest(&text, Path::new("."), &cfg).unwrap();

        // The writer withholds its acknowledgement until the failed
        // preparation has been handed to admission. Credits are released only
        // by the main thread's `drain`, which runs before admission, so the
        // placeholder admission must meet `Backpressure`.
        let write_started = Arc::new(AtomicBool::new(false));
        let prep_delivered = Arc::new(AtomicBool::new(false));
        let wait_for = |flag: &AtomicBool| {
            for _ in 0..3000 {
                if flag.load(SeqCst) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("timed out waiting for the admission handshake");
        };
        let outcome = std::thread::scope(|scope| {
            let (jobs_tx, jobs_rx) = sync_channel::<WriteJob>(1);
            let (acks_tx, acks_rx) = channel::<WorkerReply>();
            let (started, delivered) = (write_started.clone(), prep_delivered.clone());
            let worker = scope.spawn(move || {
                while let Ok(job) = jobs_rx.recv() {
                    started.store(true, SeqCst);
                    wait_for(&delivered);
                    if acks_tx.send(Ok(finish_job(job))).is_err() {
                        break;
                    }
                }
            });
            let mut queue = OutputQueue::new(Some((jobs_tx, acks_rx)));
            let (started, delivered) = (write_started.clone(), prep_delivered.clone());
            let outcome = drive_loop(
                &cfg,
                TaskView::whole(&tasks),
                None,
                &mut WorkerGrids::default(),
                |index, may_block| {
                    if index == 0 {
                        let (result, ms) = prepare_one(0, &tasks[0], false, 0);
                        // The in-flight write owns the whole output byte budget.
                        let result = result.map(|(p, key, grid_bytes, mut spec)| {
                            spec.work.output_bytes = BUDGET;
                            (p, key, grid_bytes, spec)
                        });
                        return Ok(Some((result, ms)));
                    }
                    if !may_block && !started.load(SeqCst) {
                        return Ok(None);
                    }
                    wait_for(&started);
                    delivered.store(true, SeqCst);
                    Ok(Some((Err((1, "missing receptor".to_owned())), 0.0)))
                },
                &mut queue,
            );
            drop(queue);
            worker.join().unwrap();
            outcome
        })
        .unwrap();
        drop(scratch);

        assert!(outcome.stats.prep_backpressure_deferrals >= 1);
        assert!(outcome.credits_released && outcome.drained);
        assert_eq!(outcome.records.len(), 2);
        assert_eq!(outcome.records[0].status, "completed");
        assert_eq!(outcome.records[1].failure_kind, "preparation");
        let profile = &outcome.stats.stage_profile;
        for stage in [
            "grid_pose_records",
            "artifact_format",
            "artifact_publish_hash",
            "run_manifest",
            "output_submit_to_writer_start",
            "threaded_submit_call",
            "writer_finish_to_ack",
            "writer_commit_ack",
        ] {
            assert!(profile.contains_key(stage), "missing {stage}");
        }
        assert!(!profile.contains_key("resident_candidate_selection"));
    }

    #[test]
    fn failed_search_timing_and_artifact_order_are_preserved() {
        assert_eq!(TASK_ARTIFACTS[0], "manifest.json");
        assert_eq!(failed_search_total_ms(1.5, 2.0, 0.25), 3.75);
        assert!(failed_search_total_ms(1.0, 1.0, 0.0) > 0.0);
        assert!(checked_effort_for_backend(BackendKind::Cuda, 1, 1, 4_294_967_296).is_err());
        assert!(checked_effort_for_backend(BackendKind::Cpu, 1, 1, 4_294_967_296).is_ok());
    }

    #[test]
    fn large_cuda_workspace_exceeds_device_budget_and_budget_overflow_is_rejected() {
        let bytes = fd_cuda::GpuLocalOptWorkspace::estimate_workspace_device_bytes(
            16384, 300, 250, 300, 1000,
        )
        .unwrap();
        assert!(bytes + DEVICE_TASK_OVERHEAD_BYTES > DEVICE_BUDGET_BYTES);
        let err = checked_effort(2, 9_007_199_254_740_992, 9_007_199_254_740_992).unwrap_err();
        assert_eq!(err.0, 2);
        // 2 chains * (3 proposals + 5 init attempts) * 32 evals.
        assert_eq!(checked_effort(2, 3, 32).unwrap(), (6, 512));
        // FD-009 3ptb/opt01 regression: observed 17,601 > 8 * 17 * 128.
        let (_, evals) = checked_effort(8, 16, 128).unwrap();
        assert!(evals >= 17_601, "{evals}");
    }

    #[test]
    fn manifest_reader_stops_at_cap_plus_one() {
        let endless = std::io::repeat(b' ');
        let err = read_manifest_bounded(endless, 16, "m").unwrap_err();
        assert_eq!(err.0, 2);
        let mut taken = 0u64;
        struct Counting<'a>(&'a mut u64);
        impl std::io::Read for Counting<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                buf.fill(b' ');
                *self.0 += buf.len() as u64;
                Ok(buf.len())
            }
        }
        let _ = read_manifest_bounded(Counting(&mut taken), 16, "m");
        assert!(taken <= 16 + 1 + 8192, "read {taken} bytes past the cap");
        assert_eq!(read_manifest_bounded(&b"{}"[..], 2, "m").unwrap(), "{}");
    }

    #[test]
    fn integer_tokens_stay_exact_and_floats_are_rejected() {
        let exact = parse_json("9007199254740993").unwrap();
        assert_eq!(
            get_u64(&exact, "seed", 0, true).unwrap(),
            9_007_199_254_740_993
        );
        for bad in ["1.5", "1e5", "-1", "18446744073709551616"] {
            let v = parse_json(bad).unwrap();
            assert!(get_u64(&v, "seed", 0, true).is_err(), "{bad}");
            assert!(get_usize(&v, "mc_steps", 0, false).is_err(), "{bad}");
        }
        let v = parse_json("[1, 2.5, -3]").unwrap();
        assert!(json_vec3(&v, "center", 0).is_ok());
    }

    #[test]
    fn json_numbers_follow_strict_grammar() {
        for bad in [
            "01", "-01", "1.", "1e", "1e+", "-", "- 1", "+1", ".5", "--1", "1.e3",
        ] {
            assert!(parse_json(bad).is_err(), "{bad}");
        }
        for good in [
            "0",
            "-0.5",
            "12",
            "9007199254740993",
            "1e-3",
            "1E+2",
            "0.25e1",
        ] {
            assert!(parse_json(good).is_ok(), "{good}");
        }
    }

    #[test]
    fn json_parser_accepts_manifest_shapes_and_rejects_malformed_input() {
        let value =
            parse_json(r#"{"a": [1, -2.5e1, "xé\n"], "b": {"c": null}, "d": true}"#).unwrap();
        assert!(matches!(value, Json::Obj(ref f) if f.len() == 3));
        for bad in [
            "",
            "{",
            r#"{"a": 1,}"#,
            r#"{"a": 1, "a": 2}"#,
            "[1 2]",
            r#"{"a": "\x"}"#,
            "[1] trailing",
            "[NaN]",
            r#""\ud800""#,
            r#""\u+061""#,
        ] {
            assert!(parse_json(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn task_ids_and_paths_cannot_escape() {
        for good in ["a", "t-1", "3ptb.run_2"] {
            assert!(valid_task_id(good), "{good}");
        }
        for bad in ["", ".", "..", "a/b", "a b", "../x", &"x".repeat(65)] {
            assert!(!valid_task_id(bad), "{bad}");
        }
        let base = Path::new("/work/m");
        assert!(resolve_path(base, "rec/a.fdmol", "receptor", 0).is_ok());
        assert!(resolve_path(base, "../a.fdmol", "receptor", 0).is_err());
        assert!(resolve_path(base, "a/../../b", "receptor", 0).is_err());
        assert!(resolve_path(base, "", "receptor", 0).is_err());
        assert_eq!(
            resolve_path(base, "/abs/a.fdmol", "receptor", 0).unwrap(),
            "/abs/a.fdmol"
        );
    }

    #[test]
    fn manifest_validation_rejects_duplicates_unknown_keys_and_bad_boxes() {
        let args = parse_args(&[
            "--manifest".into(),
            "m.json".into(),
            "--out-dir".into(),
            "out".into(),
        ])
        .unwrap();
        let base = Path::new(".");
        let task = |extra: &str| {
            format!(
                r#"{{"task_id": "t", "receptor": "r", "ligand": "l", "box": {{"center": [0,0,0], "size": [9,9,9]}}{extra}}}"#
            )
        };
        let ok = format!(
            r#"{{"tasks": [{}]}}"#,
            task(r#", "seed": 7, "mc_steps": "auto", "local_evals": "auto""#)
        );
        let tasks = parse_manifest(&ok, base, &args).unwrap();
        assert_eq!(tasks[0].dock.seed, 7);
        assert_eq!(tasks[0].dock.mc_steps, BudgetValue::Auto);
        assert_eq!(tasks[0].dock.local_evals, BudgetValue::Auto);
        assert!(tasks[0].dock.out_dir.ends_with("tasks/t"));
        let dup = format!(r#"{{"tasks": [{}, {}]}}"#, task(""), task(""));
        assert!(parse_manifest(&dup, base, &args)
            .err()
            .unwrap()
            .1
            .contains("duplicate"));
        for bad in [
            format!(r#"{{"tasks": [{}]}}"#, task(r#", "color": 1"#)),
            format!(r#"{{"tasks": [{}]}}"#, task(r#", "box_json": "b.json""#)),
            format!(r#"{{"tasks": [{}]}}"#, task(r#", "mc_steps": 0"#)),
            format!(r#"{{"tasks": [{}]}}"#, task(r#", "mc_steps": "5""#)),
            r#"{"tasks": []}"#.to_owned(),
            r#"{"tasks": [{"task_id": "t", "ligand": "l", "box_json": "b"}]}"#.to_owned(),
            r#"{"tasks": [{"task_id": "../t", "receptor": "r", "ligand": "l", "box_json": "b"}]}"#
                .to_owned(),
        ] {
            assert_eq!(
                parse_manifest(&bad, base, &args).err().unwrap().0,
                2,
                "{bad}"
            );
        }
    }

    fn manifest_args() -> ScreenArgs {
        parse_args(&["--manifest", "m.json", "--out-dir", "out"].map(String::from)).unwrap()
    }

    fn synthetic_task(id: &str, extra: &str) -> String {
        format!(r#"{{"task_id": "{id}", "receptor": "r", "ligand": "l", "box_json": "b"{extra}}}"#)
    }

    #[test]
    fn sharded_plan_matches_full_materialization() {
        let scratch = Scratch::new("fd-screen-shard-plan");
        let dir = scratch.0.as_path();
        let args = |count: &str, index: &str| {
            let mut cfg = parse_args(
                &[
                    "--manifest",
                    "m.json",
                    "--out-dir",
                    "out",
                    "--shard-count",
                    count,
                    "--shard-index",
                    index,
                ]
                .map(String::from),
            )
            .unwrap();
            cfg.backend = BackendKind::Cpu;
            cfg
        };
        let rows = |seeds: [u64; 5], ligand: &str| {
            let rows: Vec<_> = seeds
                .iter()
                .enumerate()
                .map(|(i, seed)| {
                    let ligand = if i == 1 { ligand } else { "l" };
                    format!(
                        r#"{{"task_id": "t{i}", "receptor": "r", "ligand": "{ligand}", "box_json": "b", "seed": {seed}}}"#
                    )
                })
                .collect();
            format!("[{}]", rows.join(","))
        };
        fs::write(dir.join("off"), b"one").unwrap();
        let select = |text: &str, count: &str, index: &str| {
            let cfg = args(count, index);
            let total = count_manifest(text, dir, &cfg).unwrap();
            let (plan, own) = screen_journal::plan_shard(&cfg, text, dir, total).unwrap();
            let mut all = parse_manifest(text, dir, &cfg).unwrap();
            let full = screen_journal::plan(&cfg, &mut all).unwrap();
            assert_eq!((total, plan.total), (all.len(), full.total));
            assert_eq!(plan.digest, full.digest);
            let expected: Vec<_> =
                fd_optim::slurm_shard::shard_indices(total, cfg.shard_count, cfg.shard_index)
                    .unwrap()
                    .map(|i| &all[i])
                    .collect();
            assert_eq!(own.len(), expected.len());
            for (a, b) in own.iter().zip(expected) {
                assert_eq!(
                    (&a.id, a.ordinal, a.dock.seed),
                    (&b.id, b.ordinal, b.dock.seed)
                );
                assert_eq!(a.dock.out_dir, b.dock.out_dir);
                assert!(a.input_identity.is_some());
                assert_eq!(a.input_identity, b.input_identity);
            }
            (
                plan.digest,
                own.iter().map(|t| t.ordinal).collect::<Vec<_>>(),
            )
        };
        let base = rows([1, 2, 3, 4, 5], "l");
        // Shard 0 of 2 owns rows 0, 2, 4; shard 6 of 7 owns none of five rows.
        assert_eq!(select(&base, "2", "0").1, [0, 2, 4]);
        assert_eq!(select(&base, "2", "1").1, [1, 3]);
        assert!(select(&base, "7", "6").1.is_empty());
        // Off-shard changes (seed or input bytes of row 1) move the global digest only.
        let (digest, _) = select(&base, "2", "0");
        let seeded = rows([1, 9, 3, 4, 5], "l");
        assert_ne!(select(&seeded, "2", "0").0, digest);
        let off = dir.join("off").to_string_lossy().into_owned();
        let on_disk = rows([1, 2, 3, 4, 5], &off);
        let (before, _) = select(&on_disk, "2", "0");
        fs::write(dir.join("off"), b"two").unwrap();
        assert_ne!(select(&on_disk, "2", "0").0, before);
    }

    #[test]
    fn canonical_screen_late_manifest_mismatch_fails_before_publication() {
        let scratch = Scratch::new("fd-screen-late-mismatch");
        let dataset = scratch.0.join("dataset");
        let cfg = manifest_args();
        let rows = format!("[{}, {}]", synthetic_task("a", ""), synthetic_task("b", ""));
        let tasks = parse_manifest(&rows, Path::new("."), &cfg).unwrap();
        // Processing the first record would fail on its missing captured run.
        let mut first = TaskRecord::failed("a", "search", "", Cache::None);
        first.status = "completed";
        let mut records = [
            first,
            TaskRecord::failed("other", "search", "", Cache::None),
        ];
        let publish = |records: &[TaskRecord]| {
            let preview = parquet::Preview::new_canonical(dataset.clone(), Default::default());
            publish_parquet(preview.unwrap(), &cfg, &tasks, records, false)
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            publish(&records),
            "screen terminal record does not match its manifest task"
        );
        assert_eq!(
            publish(&records[..1]),
            "screen terminal records do not cover the manifest"
        );
        records[1].id = "b".to_owned();
        assert_eq!(
            publish(&records),
            "task 'a': canonical publication invariant violated: no captured run record"
        );
        assert!(!dataset.exists());
    }

    #[test]
    fn manifest_forms_keep_identity_order_and_exact_values() {
        let cfg = manifest_args();
        // A JSON-escaped accent and surrogate pair beside raw UTF-8.
        let ligand = format!(r#""{b}u00e9-{b}ud83d{b}ude00-리""#, b = '\\');
        let rows = format!(
            "[{}, {}]",
            synthetic_task("a", r#", "seed": 9007199254740993"#),
            synthetic_task("b", r#", "seed": 18446744073709551615"#).replace(r#""l""#, &ligand),
        );
        let schema = format!(r#""schema_version": "{MANIFEST_SCHEMA}""#);
        for text in [
            rows.clone(),
            format!(r#"{{"tasks": {rows}}}"#),
            format!(r#"{{{schema}, "tasks": {rows}}}"#),
            format!(r#" {{"tasks": {rows}, {schema}}} "#),
        ] {
            let tasks = parse_manifest(&text, Path::new("."), &cfg).unwrap();
            let seen: Vec<_> = tasks
                .iter()
                .map(|t| (t.id.as_str(), t.ordinal, t.dock.seed))
                .collect();
            assert_eq!(seen, [("a", 0, 9_007_199_254_740_993), ("b", 1, u64::MAX)]);
            assert!(tasks[1].dock.ligand_path.ends_with("é-😀-리"));
        }
    }

    #[test]
    fn manifest_syntax_errors_cover_the_whole_document_first() {
        let cfg = manifest_args();
        let good = synthetic_task("a", "");
        let valid = format!(r#"{{"tasks": [{good}], "schema_version": "{MANIFEST_SCHEMA}"}}"#);
        let mut documents: Vec<String> = (0..valid.len()).map(|n| valid[..n].to_owned()).collect();
        // An invalid first task or root key never hides later invalid syntax.
        for head in ["[0", r#"{"tasks": [0"#, r#"{"x": 0, "tasks": [0"#] {
            for tail in [
                "",
                ",",
                ",]",
                ", 01]",
                "] x",
                "]} x",
                r#", {"k": 1, "k": 2}]"#,
                r#"], "tasks": []}"#,
                r#"], "x": 1, "x": 2}"#,
            ] {
                documents.push(format!("{head}{tail}"));
            }
        }
        // Nesting limits, one level deeper under the object form.
        for levels in 28..36 {
            let nest = format!("{}{}", "[".repeat(levels), "]".repeat(levels));
            documents.push(format!("[{nest}]"));
            documents.push(format!(r#"{{"tasks": [{nest}]}}"#));
            documents.push(format!(r#"{{"x": {nest}}}"#));
            documents.push(nest);
        }
        for text in documents {
            let (code, message) = parse_manifest(&text, Path::new("."), &cfg).err().unwrap();
            assert_eq!(code, 2, "{text}");
            match parse_json(&text) {
                Err(e) => assert_eq!(message, format!("m.json: invalid JSON: {e}"), "{text}"),
                Ok(_) => assert!(!message.contains("invalid JSON"), "{text}: {message}"),
            }
        }
    }

    #[test]
    fn manifest_shape_and_count_errors_precede_task_errors() {
        let cfg = manifest_args();
        let error = |text: &str| parse_manifest(text, Path::new("."), &cfg).err().unwrap().1;
        let late = format!("[{}, 0]", synthetic_task("a", ""));
        assert_eq!(error(&late), "task #1: must be an object");
        let repeated = synthetic_task("a", "");
        assert_eq!(
            error(&format!("[{repeated}, {repeated}, 0]")),
            "duplicate task_id 'a'"
        );
        for (text, expected) in [
            (
                r#"{"tasks": [0], "x": 1, "schema_version": 1}"#,
                "unknown manifest key 'x'",
            ),
            (r#"{"schema_version": 1, "x": 1}"#, "schema_version must be"),
            (r#"{"tasks": 5}"#, "unknown manifest key 'tasks'"),
            (r#"{"tasks": [0], "x": 1}"#, "unknown manifest key 'x'"),
            (r#"{}"#, "missing 'tasks' array"),
            (r#"5"#, "manifest must be an object"),
            (r#""[]""#, "manifest must be an object"),
            (r#"[]"#, "manifest has no tasks"),
            (r#"{"tasks": []}"#, "manifest has no tasks"),
        ] {
            assert!(error(text).contains(expected), "{text}: {}", error(text));
        }
        let rows = |n: usize| format!("[{}0]", "0,".repeat(n - 1));
        assert_eq!(error(&rows(MAX_TASKS)), "task #0: must be an object");
        let excess = rows(MAX_TASKS + 1);
        let expected = format!("m.json: more than {MAX_TASKS} tasks");
        assert_eq!(error(&excess), expected);
        assert_eq!(error(&format!(r#"{{"tasks": {excess}}}"#)), expected);
    }

    #[test]
    fn ligand_bucket_classification_and_telemetry_accounting() {
        assert_eq!(ligand_bucket_name(12, 1), "le16_t0-2");
        assert_eq!(ligand_bucket_name(19, 6), "17-32_t3-7");
        assert_eq!(ligand_bucket_name(49, 14), "33-64_t8-15");
        assert_eq!(ligand_bucket_name(39, 16), "33-64_t16+");
        assert_eq!(ligand_bucket_name(70, 20), "65+_t16+");

        let records = vec![
            TaskRecord {
                id: "t1".to_owned(),
                status: "completed",
                failure_kind: "",
                message: String::new(),
                best_score: Some(-6.0),
                modes_written: 3,
                total_evaluations: 1000,
                evaluations_complete: true,
                direct_refine_evaluations: 30,
                cache: Cache::Miss,
                ligand_atoms: Some(12),
                torsions: Some(1),
                ligand_bucket: ligand_bucket_name(12, 1),
                prepare_ms: 2.0,
                grid_build_ms: 50.0,
                search_ms: 40.0,
                write_ms: 8.0,
                refine_direct_ms: 6.0,
                cuda_timings: Some(CudaTaskTimings {
                    kernel_ms: 35.0,
                    htod_ms: 0.5,
                    dtoh_ms: 0.5,
                    grid_kernel_ms: 48.0,
                }),
                total_ms: 100.0,
                attempts: 1,
            },
            TaskRecord {
                id: "t2".to_owned(),
                status: "completed",
                failure_kind: "",
                message: String::new(),
                best_score: Some(-6.1),
                modes_written: 3,
                total_evaluations: 1000,
                evaluations_complete: true,
                direct_refine_evaluations: 0,
                cache: Cache::Hit,
                ligand_atoms: Some(12),
                torsions: Some(1),
                ligand_bucket: ligand_bucket_name(12, 1),
                prepare_ms: 2.0,
                grid_build_ms: 0.0,
                search_ms: 40.0,
                write_ms: 8.0,
                refine_direct_ms: 0.0,
                cuda_timings: Some(CudaTaskTimings {
                    kernel_ms: 35.0,
                    htod_ms: 0.5,
                    dtoh_ms: 0.5,
                    grid_kernel_ms: 0.0,
                }),
                total_ms: 50.0,
                attempts: 1,
            },
        ];
        let assigned_devices = vec![None; records.len()];
        let outcome = Outcome {
            records,
            assigned_devices,
            stats: Stats {
                grid_cache_hits: 1,
                grid_cache_misses: 1,
                grid_build_ms: 50.0,
                batches: 1,
                max_batch_tasks: 2,
                ..Stats::default()
            },
            credits_released: true,
            drained: true,
        };
        let t = summarize_telemetry(&outcome, 160.0);
        assert!((t.prepare_ms_total - 4.0).abs() < 1e-9);
        assert!((t.grid_build_ms_total - 50.0).abs() < 1e-9);
        assert!((t.search_ms_total - 80.0).abs() < 1e-9);
        assert!((t.write_ms_total - 16.0).abs() < 1e-9);
        assert!((t.task_phases_ms_total - 150.0).abs() < 1e-9);
        assert!((t.pipeline_overhead_ms - 10.0).abs() < 1e-9);
        assert!((t.cuda_kernel_ms_total - 70.0).abs() < 1e-9);
        assert!((t.cuda_grid_kernel_ms_total - 48.0).abs() < 1e-9);
        assert_eq!(t.total_evaluations, 2000);
        assert_eq!(t.direct_refine_evaluations, 30);
        assert!((t.refine_direct_ms_total - 6.0).abs() < 1e-9);
        assert_eq!(t.buckets.len(), 1);
        assert_eq!(t.buckets[0].direct_refine_evaluations, 30);
        assert!((t.buckets[0].refine_direct_ms_total - 6.0).abs() < 1e-9);
        let b = &t.buckets[0];
        assert_eq!(b.bucket, "le16_t0-2");
        assert_eq!(b.grid_cache_hits, 1);
        assert_eq!(b.grid_cache_misses, 1);
        assert!((b.mean_task_ms - 75.0).abs() < 1e-9);
        assert!((b.max_task_ms - 100.0).abs() < 1e-9);
    }

    struct ThreeBytes(fs::File);

    impl std::io::Write for ThreeBytes {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.write(&buf[..buf.len().min(3)])
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.0.flush()
        }
    }

    #[test]
    fn streamed_screen_reports_match_the_formatted_strings_byte_for_byte() {
        let scratch = Scratch::new("fd-screen-stream-parity");
        let dir = &scratch.0;
        let cfg = parse_args(
            &["--manifest", "m", "--out-dir", "o", "--profile-stages"].map(str::to_owned),
        )
        .unwrap();
        let input = r#"{"tasks":[
            {"task_id":"ok","receptor":"r","ligand":"l","box":{"center":[0,0,0],"size":[9,9,9]}},
            {"task_id":"bad","receptor":"r\"x","ligand":"l","box":{"center":[0,0,0],"size":[9,9,9]}}]}"#;
        let tasks = parse_manifest(input, Path::new("."), &cfg).unwrap();
        let mut done = TaskRecord::failed("ok", "none", "", Cache::Hit);
        done.status = "completed";
        done.best_score = Some(f64::NAN);
        done.modes_written = 2;
        done.total_ms = 1.0005;
        done.cuda_timings = Some(CudaTaskTimings {
            kernel_ms: 1.5,
            htod_ms: 0.25,
            dtoh_ms: 0.125,
            grid_kernel_ms: f64::INFINITY,
        });
        let mut bad = TaskRecord::failed("bad", "search", "tab\there\nnew\u{7f}é 한", Cache::Miss);
        bad.best_score = Some(-7.25);
        bad.total_ms = f64::NAN;
        let outcome = Outcome {
            records: vec![done, bad],
            assigned_devices: vec![Some(1), None],
            stats: Stats {
                stage_profile: [("search", Duration::from_micros(1234))].into(),
                ..Stats::default()
            },
            credits_released: true,
            drained: false,
        };
        let telemetry = summarize_telemetry(&outcome, 30.0);
        let summary = format_summary_tsv(&tasks, &outcome.records);
        let manifest = format_batch_json(&cfg, &tasks, &outcome, &telemetry, 30.0);
        assert!(summary.contains("\tNA\t") || summary.contains("0.000000"));
        assert!(summary.contains("tab here new\u{20}é 한"));
        publish_streamed(dir, "batch_summary.tsv", |out| {
            write_summary_tsv(out, &tasks, &outcome.records)
        })
        .unwrap();
        publish_streamed(dir, "batch_manifest.json", |out| {
            write_batch_json(out, &cfg, &tasks, &outcome, &telemetry, 30.0);
            Ok(())
        })
        .unwrap();
        assert_eq!(
            fs::read(dir.join("batch_summary.tsv")).unwrap(),
            summary.as_bytes()
        );
        assert_eq!(
            fs::read(dir.join("batch_manifest.json")).unwrap(),
            manifest.as_bytes()
        );
        for (name, expected) in [("short.tsv", &summary), ("short.json", &manifest)] {
            stream_atomic_artifact(
                dir,
                name,
                ThreeBytes,
                |from, to| fs::rename(from, to),
                |out| out.write_str(expected),
            )
            .unwrap();
            assert_eq!(fs::read(dir.join(name)).unwrap(), expected.as_bytes());
        }
        assert!(fs::read_dir(dir).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".tmp.")));
    }

    #[test]
    fn nearest_rank_p95_matches_sorted_reference_bit_exactly() {
        let pool = [
            0.0,
            -0.0,
            1.5,
            1.5,
            -2.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            7.25,
            1e-300,
            -1e-300,
            3.0,
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        for n in [0usize, 1, 2, 19, 20, 21, 39, 40, 41, 100, 257] {
            for _ in 0..8 {
                let mut values: Vec<f64> = (0..n).map(|_| pool[next() % pool.len()]).collect();
                let mut reference: Vec<f64> = values.iter().copied().map(finite).collect();
                reference.sort_by(f64::total_cmp);
                let expected = if n == 0 {
                    0.0
                } else {
                    reference[(((n as f64) * 0.95).ceil() as usize - 1).min(n - 1)]
                };
                let got = nearest_rank_p95(&mut values, |v| finite(*v));
                assert_eq!(got.to_bits(), expected.to_bits(), "n={n}");
            }
        }
    }

    #[test]
    fn summarize_telemetry_bucket_p95_and_max_follow_total_cmp() {
        let totals = [
            f64::NAN,
            -0.0,
            0.0,
            5.0,
            2.0,
            f64::INFINITY,
            9.0,
            1.0,
            -3.0,
            4.0,
            9.0,
            7.0,
            6.0,
            8.0,
            3.0,
            0.5,
            2.5,
            3.5,
            1.5,
            4.5,
            -1.0,
        ];
        let records: Vec<TaskRecord> = totals
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let mut r = TaskRecord::failed(&format!("t{i}"), "search", "x", Cache::None);
                r.ligand_bucket = ligand_bucket_name(12, 1);
                r.total_ms = *t;
                r
            })
            .collect();
        let outcome = Outcome {
            assigned_devices: vec![None; records.len()],
            records,
            stats: Stats::default(),
            credits_released: true,
            drained: true,
        };
        let b = &summarize_telemetry(&outcome, 1.0).buckets[0];
        // n = 21: p95 is rank ceil(19.95) = 20 of the sorted finite-normalised values.
        assert_eq!(b.p95_task_ms.to_bits(), 9.0f64.to_bits());
        assert_eq!(b.max_task_ms.to_bits(), 9.0f64.to_bits());
    }

    #[test]
    fn summarize_telemetry_retains_cuda_timings_from_failed_search_tasks() {
        let mut rec = TaskRecord::failed("f1", "search", "mid-chunk failure", Cache::Miss);
        rec.ligand_atoms = Some(12);
        rec.torsions = Some(1);
        rec.ligand_bucket = ligand_bucket_name(12, 1);
        rec.prepare_ms = 2.0;
        rec.grid_build_ms = 10.0;
        rec.search_ms = 15.0;
        rec.total_ms = 27.0;
        rec.total_evaluations = 42;
        rec.evaluations_complete = false;
        rec.cuda_timings = Some(CudaTaskTimings {
            kernel_ms: 9.5,
            htod_ms: 1.25,
            dtoh_ms: 0.75,
            grid_kernel_ms: 8.0,
        });
        let outcome = Outcome {
            records: vec![rec],
            assigned_devices: vec![Some(0)],
            stats: Stats::default(),
            credits_released: true,
            drained: true,
        };
        let t = summarize_telemetry(&outcome, 30.0);
        assert!((t.cuda_kernel_ms_total - 9.5).abs() < 1e-9);
        assert!((t.cuda_htod_ms_total - 1.25).abs() < 1e-9);
        assert!((t.cuda_dtoh_ms_total - 0.75).abs() < 1e-9);
        assert!((t.cuda_grid_kernel_ms_total - 8.0).abs() < 1e-9);
        assert_eq!(t.total_evaluations, 42);
        let cfg = parse_args(
            &["--manifest", "m", "--out-dir", "o", "--backend", "cuda"].map(str::to_owned),
        )
        .unwrap();
        let input = r#"{"tasks":[{"task_id":"f1","receptor":"r","ligand":"l","box":{"center":[0,0,0],"size":[9,9,9]}}]}"#;
        let tasks = parse_manifest(input, Path::new("."), &cfg).unwrap();
        let json = format_batch_json(&cfg, &tasks, &outcome, &t, 30.0);
        assert!(json.contains(r#""tasks_with_unknown_evaluations": 1"#));
        assert!(json.contains(r#""evaluations_complete": false"#));
    }

    #[test]
    fn auto_output_worker_respects_available_cores_and_admission() {
        let base = ["--manifest", "m", "--out-dir", "o"];
        for (options, tasks, cores, expected) in [
            (&["--backend", "cuda", "--cpu-threads", "2"][..], 2, 2, true),
            (&["--backend", "cuda", "--cpu-threads", "1"], 2, 8, false),
            (&["--backend", "cuda", "--cpu-threads", "2"], 2, 1, false),
            (&["--backend", "cuda"], 1, 8, false),
            (&["--backend", "cuda", "--max-inflight", "1"], 2, 8, false),
            (&["--backend", "cuda", "--devices", "0,1"], 2, 8, false),
            (
                &["--backend", "cuda", "--cpu-threads", "2", "--prep-prefetch"],
                2,
                8,
                false,
            ),
            (&["--backend", "cpu", "--cpu-threads", "1"], 2, 8, false),
            (&["--output-worker"], 1, 1, true),
        ] {
            let args = base
                .iter()
                .chain(options)
                .map(|s| s.to_string())
                .collect::<Vec<_>>();
            let mut cfg = parse_args(&args).unwrap();
            cfg.configure_output_worker(tasks, cores);
            assert_eq!(cfg.output_worker, expected, "{options:?}");
        }
    }

    #[test]
    fn two_output_workers_drain_with_identical_scientific_outputs() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let scratch = Scratch::new("fd-screen-parallel-writers");
        let root = &scratch.0;
        let rows = ["a", "b", "raced", "c"].map(|id| {
            format!(r#"{{"task_id":"{id}","ligand":"rigid_ligand.fdmol","receptor":"mini_receptor.fdmol","box":{{"center":[0,0,0],"size":[24,24,24]}}}}"#)
        }).join(",");
        let manifest = format!(r#"{{"tasks":[{rows}]}}"#);
        let runs = [("serial", false), ("parallel", true)].map(|(label, parallel)| {
            let out = root.join(label);
            fs::create_dir_all(out.join("tasks")).unwrap();
            let args = [
                "--manifest",
                "unused",
                "--out-dir",
                out.to_str().unwrap(),
                "--backend",
                "cpu",
                "--cpu-threads",
                "1",
                "--output-worker",
                "--max-inflight",
                "3",
                "--exhaustiveness",
                "2",
                "--mc-steps",
                "2",
                "--local-evals",
                "32",
                "--spacing",
                "1.0",
            ]
            .map(str::to_owned);
            let mut cfg = parse_args(&args).unwrap();
            cfg.parallel_output = parallel;
            let tasks = parse_manifest(&manifest, &fixtures, &cfg).unwrap();
            if parallel {
                fs::create_dir(out.join("tasks/raced")).unwrap();
                fs::write(out.join("tasks/raced/keep"), b"unrelated").unwrap();
            }
            let outcome = drive(&cfg, &tasks, None).unwrap();
            assert!(outcome.drained && outcome.credits_released);
            assert_eq!(
                outcome
                    .records
                    .iter()
                    .map(|row| row.id.as_str())
                    .collect::<Vec<_>>(),
                ["a", "b", "raced", "c"]
            );
            if parallel {
                assert_eq!(outcome.records[2].failure_kind, "write");
                assert_eq!(
                    fs::read(out.join("tasks/raced/keep")).unwrap(),
                    b"unrelated"
                );
                assert!(!out.join("tasks/raced/manifest.json").exists());
            }
            (out, outcome)
        });
        for index in [0, 1, 3] {
            let [(a_path, a_outcome), (b_path, b_outcome)] = &runs;
            let left = &a_outcome.records[index];
            let right = &b_outcome.records[index];
            assert_eq!(left.status, "completed", "{}", left.message);
            assert_eq!(right.status, "completed", "{}", right.message);
            assert_eq!(left.total_evaluations, right.total_evaluations);
            assert_eq!(left.best_score, right.best_score);
            let left_dir = a_path.join("tasks").join(&left.id);
            let right_dir = b_path.join("tasks").join(&right.id);
            let left_manifest = fs::read_to_string(left_dir.join("manifest.json")).unwrap();
            let right_manifest = fs::read_to_string(right_dir.join("manifest.json")).unwrap();
            for name in ["poses.pdbqt", "poses.sdf", "scores.tsv"] {
                let artifact = fs::read(left_dir.join(name)).unwrap();
                assert_eq!(artifact, fs::read(right_dir.join(name)).unwrap());
                let hash = fd_chem::sha256_hex(&artifact);
                assert!(left_manifest.contains(&hash));
                assert!(right_manifest.contains(&hash));
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn two_output_workers_require_a_fresh_legacy_cuda_task_root() {
        let scratch = Scratch::new("fd-screen-fresh-writers");
        let root = &scratch.0;
        let base = [
            "--manifest",
            "m",
            "--out-dir",
            root.to_str().unwrap(),
            "--backend",
            "cuda",
            "--cpu-threads",
            "3",
            "--output-worker",
        ];
        for options in [
            &["--resume"][..],
            &["--overwrite"],
            &["--device-ordinal", "0", "--prep-prefetch"],
            &["--refine-direct", "rescore"],
            &["--devices", "0,1"],
            &["--max-inflight", "1"],
        ] {
            let args = base
                .iter()
                .chain(options)
                .map(|value| value.to_string())
                .collect::<Vec<_>>();
            let mut cfg = parse_args(&args).unwrap();
            cfg.configure_parallel_output(3, 3);
            assert_eq!(cfg.output_worker_count(), 1, "{options:?}");
            assert!(!root.join("tasks").exists());
        }
        let mut cfg = parse_args(&base.map(str::to_owned)).unwrap();
        for cores in [1, 2] {
            cfg.configure_parallel_output(3, cores);
            assert_eq!(cfg.output_worker_count(), 1);
            assert!(!root.join("tasks").exists());
        }
        let mut two_thread_args = base.map(str::to_owned);
        two_thread_args[7] = "2".to_owned();
        let mut two_thread_cfg = parse_args(&two_thread_args).unwrap();
        two_thread_cfg.configure_parallel_output(3, 3);
        assert_eq!(two_thread_cfg.output_worker_count(), 1);
        assert!(!root.join("tasks").exists());
        cfg.configure_parallel_output(3, 3);
        assert_eq!(cfg.output_worker_count(), 2);
        fs::write(root.join("tasks/unrelated"), b"keep").unwrap();
        cfg.configure_parallel_output(3, 3);
        assert_eq!(cfg.output_worker_count(), 1);
        assert_eq!(fs::read(root.join("tasks/unrelated")).unwrap(), b"keep");
    }

    const PACKING_ARGS: [&str; 8] = [
        "--manifest",
        "m",
        "--out-dir",
        "o",
        "--backend",
        "cuda",
        "--exhaustiveness",
        "72",
    ];

    /// The `u64` is the summed device bytes the prepared specs reserve.
    fn packing_attempts(
        cfg: &ScreenArgs,
        names: &[&str],
    ) -> (BTreeMap<usize, Live>, Vec<TaskAttempt>, u64) {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let rows = names.iter().enumerate().map(|(i, name)| {
            format!(r#"{{"task_id":"t{i}","seed":{i},"ligand":"{name}_ligand.fdmol","receptor":"mini_receptor.fdmol","box":{{"center":[0,0,0],"size":[24,24,24]}}}}"#)
        }).collect::<Vec<_>>().join(",");
        let tasks = parse_manifest(&format!("[{rows}]"), &fixtures, cfg).unwrap();
        let mut live = BTreeMap::new();
        let mut attempts = Vec::new();
        let mut reserved = 0;
        for (index, task) in tasks.iter().enumerate() {
            let (prepared, key, grid_bytes, spec) = prepare_one(index, task, false, 0).0.unwrap();
            reserved += spec.work.device_bytes;
            live.insert(
                index,
                Live {
                    ligand_atoms: prepared.ligand_atom_count(),
                    torsions: prepared.torsion_count(),
                    ligand_bucket: String::new(),
                    prepared,
                    key,
                    grid_bytes,
                },
            );
            attempts.push(TaskAttempt {
                id: spec.id,
                attempt: fd_optim::streaming::AttemptId(0),
                rng_key: index as u64,
                budget: spec.budget,
            });
        }
        (live, attempts, reserved)
    }

    #[test]
    fn auto_packing_dispatch_uses_real_batch_mapping_budget_and_shape() {
        let base = PACKING_ARGS.map(str::to_owned);
        let cfg = parse_args(&base).unwrap();
        let (mut live, attempts, reserved) =
            packing_attempts(&cfg, &["rigid", "one_torsion", "rigid"]);
        let group = |cfg: &ScreenArgs, attempts: &[TaskAttempt], budget| {
            cuda_batch_groups(
                cfg,
                attempts,
                &live,
                Some(DeviceLaunchProfile::default()),
                budget,
            )
            .into_iter()
            .map(|(ragged, rows)| (ragged, rows.len()))
            .collect::<Vec<_>>()
        };
        assert_eq!(group(&cfg, &attempts, reserved), [(true, 3)]);
        assert_eq!(group(&cfg, &attempts, 1), [(false, 2), (false, 1)]);
        assert_eq!(
            group(&cfg, &[attempts[0], attempts[2]], reserved),
            [(false, 2)]
        );
        assert_eq!(group(&cfg, &attempts[..1], reserved), [(false, 1)]);
        for options in [
            &["--cuda-mapping", "thread"][..],
            &["--cuda-mapping", "auto"],
            &["--optimizer", "opt01"],
            &["--resident-mc"],
            &["--devices", "0,1"],
        ] {
            let args = [
                base.to_vec(),
                options.iter().map(|s| s.to_string()).collect(),
            ]
            .concat();
            let explicit = parse_args(&args).unwrap();
            assert_eq!(
                group(&explicit, &attempts, reserved),
                [(false, 2), (false, 1)]
            );
        }
        // One member resolves to warp under its own small per-task chain count.
        live.get_mut(&1).unwrap().prepared.cfg.exhaustiveness = 1;
        assert!(cuda_batch_groups(
            &cfg,
            &attempts,
            &live,
            Some(DeviceLaunchProfile::default()),
            reserved
        )
        .iter()
        .all(|(ragged, _)| !ragged));
    }

    #[test]
    fn auto_packing_keeps_one_mixed_subset_only_when_it_reduces_launches() {
        let cfg = parse_args(&PACKING_ARGS.map(str::to_owned)).unwrap();
        let profile = DeviceLaunchProfile::default();
        let plan = |live: &BTreeMap<usize, Live>, attempts: &[TaskAttempt], reserved| {
            let groups = cuda_batch_groups(&cfg, attempts, live, Some(profile), reserved);
            // Every attempt is dispatched exactly once.
            let mut ids: Vec<u64> = groups
                .iter()
                .flat_map(|(_, rows)| rows.iter().map(|a| a.id.0))
                .collect();
            ids.sort_unstable();
            assert_eq!(ids, (0..attempts.len() as u64).collect::<Vec<_>>());
            groups
                .into_iter()
                .map(|(ragged, rows)| (ragged, rows.iter().map(|a| a.id.0).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
        };
        let bytes = |live: &BTreeMap<usize, Live>, i: usize| {
            ragged_task_bytes(&live[&i].prepared, profile).unwrap()
        };

        // Mixed: the middle task is ineligible (warp mapping), the rest pack.
        let (mut live, attempts, _) =
            packing_attempts(&cfg, &["rigid", "one_torsion", "two_torsion"]);
        live.get_mut(&1).unwrap().prepared.cfg.exhaustiveness = 1;
        let eligible = bytes(&live, 0) + bytes(&live, 2);
        assert_eq!(
            plan(&live, &attempts, eligible),
            [(true, vec![0, 2]), (false, vec![1])]
        );
        // Tight: the reservation fits only the first eligible task, so no
        // mixed subset forms and the legacy homogeneous groups remain.
        assert_eq!(
            plan(&live, &attempts, bytes(&live, 0)),
            [(false, vec![0]), (false, vec![1]), (false, vec![2])]
        );
        // Zero cap behaves like the legacy path.
        assert_eq!(
            plan(&live, &attempts, 0),
            [(false, vec![0]), (false, vec![1]), (false, vec![2])]
        );
        // Tail: input order wins and an oversize third task is skipped.
        let (live, attempts, _) = packing_attempts(&cfg, &["rigid", "one_torsion", "two_torsion"]);
        let two = bytes(&live, 0) + bytes(&live, 1);
        assert_eq!(
            plan(&live, &attempts, two),
            [(true, vec![0, 1]), (false, vec![2])]
        );
        // All compatible and everything fits: the existing single pack.
        let all = two + bytes(&live, 2);
        assert_eq!(plan(&live, &attempts, all), [(true, vec![0, 1, 2])]);
        // No launch reduction (two groups, subset leaves one): legacy groups.
        let (mut live, attempts, _) = packing_attempts(&cfg, &["rigid", "rigid", "one_torsion"]);
        live.get_mut(&2).unwrap().prepared.cfg.exhaustiveness = 1;
        assert_eq!(
            plan(&live, &attempts, bytes(&live, 0) * 2),
            [(false, vec![0, 1]), (false, vec![2])]
        );
    }

    #[test]
    fn ragged_search_modes_preserve_the_requested_global_controller() {
        let args = [
            "--manifest",
            "m.json",
            "--out-dir",
            "out",
            "--backend",
            "cuda",
            "--ragged-mc",
        ];
        for (extra, resident) in [
            (
                &["--optimizer", "opt00", "--cuda-mapping", "thread"][..],
                false,
            ),
            (&["--resident-mc", "--optimizer", "opt00"], true),
            (
                &[
                    "--resident-mc",
                    "--optimizer",
                    "opt01",
                    "--cuda-mapping",
                    "warp",
                ],
                true,
            ),
        ] {
            let values = args
                .iter()
                .chain(extra)
                .map(|s| s.to_string())
                .collect::<Vec<_>>();
            let parsed = parse_args(&values).unwrap();
            assert!(parsed.ragged_mc);
            assert_eq!(parsed.resident_mc, resident);
        }
    }

    #[test]
    fn screen_wide_preset_is_opt_in_and_preserves_task_overrides() {
        let base = [
            "--manifest",
            "m.json",
            "--out-dir",
            "out",
            "--backend",
            "cuda",
        ];
        let parse = |extra: &[&str]| {
            parse_args(
                &base
                    .iter()
                    .chain(extra)
                    .map(|s| (*s).to_owned())
                    .collect::<Vec<_>>(),
            )
        };
        let legacy = parse(&["--resident-mc"]).unwrap();
        assert_eq!(legacy.exhaustiveness, 8);
        assert_eq!(legacy.preset, None);

        let wide = parse(&["--policy-preset", "resident-wide@1"]).unwrap();
        assert!(wide.resident_mc);
        assert_eq!(wide.exhaustiveness, 256);
        assert!(!wide.auto_optimizer);
        assert!(wide.preset_auto_exhaustiveness);
        assert_eq!(wide.mc_steps, BudgetValue::Auto);
        assert_eq!(wide.local_evals, BudgetValue::Auto);

        let text = r#"{"tasks":[
            {"task_id":"a","receptor":"r","ligand":"l","box":{"center":[0,0,0],"size":[9,9,9]}},
            {"task_id":"b","receptor":"r","ligand":"l","box":{"center":[0,0,0],"size":[9,9,9]},"exhaustiveness":11,"mc_steps":7,"local_evals":40}
        ]}"#;
        let tasks = parse_manifest(text, Path::new("."), &wide).unwrap();
        assert_eq!(
            tasks[0].dock.opt_ins.auto_budget,
            crate::dock::AutoBudgetPolicy::CudaResidentWideV1 {
                auto_exhaustiveness: true,
            }
        );
        assert_eq!(tasks[1].dock.exhaustiveness, 11);
        assert_eq!(tasks[1].dock.mc_steps, BudgetValue::Explicit(7));
        assert_eq!(tasks[1].dock.local_evals, BudgetValue::Explicit(40));
        assert_eq!(
            tasks[1].dock.opt_ins.auto_budget,
            crate::dock::AutoBudgetPolicy::CudaResidentWideV1 {
                auto_exhaustiveness: false,
            }
        );
        assert!(parse(&[
            "--policy-preset",
            "resident-wide@1",
            "--search-strategy",
            "csa"
        ])
        .is_err());
        let cpu = [
            "--manifest",
            "m.json",
            "--out-dir",
            "out",
            "--policy-preset",
            "resident-wide@1",
        ];
        assert!(parse_args(&cpu.map(str::to_owned)).is_err());
    }

    #[test]
    fn static_shards_borrow_tasks_and_apply_the_worker_device_at_preparation() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let args = [
            "--manifest",
            "m.json",
            "--out-dir",
            "out",
            "--backend",
            "cuda",
        ]
        .into_iter()
        .chain(["--devices", "7,3"])
        .map(str::to_owned)
        .collect::<Vec<_>>();
        let cfg = parse_args(&args).unwrap();
        // Equal-cost pairs make the longest-work-first shards [0, 2] and [1, 3].
        let rows = [(0, 64), (1, 64), (2, 1), (3, 1)].map(|(i, exhaustiveness)| {
            format!(r#"{{"task_id":"t{i}","seed":{},"exhaustiveness":{exhaustiveness},"ligand":"rigid_ligand.fdmol","receptor":"mini_receptor.fdmol","box":{{"center":[0,0,0],"size":[24,24,24]}}}}"#, 100 + i)
        });
        let tasks = parse_manifest(&format!("[{}]", rows.join(",")), &fixtures, &cfg).unwrap();
        let shards = partition_indices(&tasks, cfg.devices.len());
        assert_eq!(shards, vec![vec![0, 2], vec![1, 3]]);
        let source = tasks[0].dock.device_ordinal;
        for (&ordinal, indices) in cfg.devices.iter().zip(&shards) {
            let view = TaskView {
                tasks: &tasks,
                shard: Some(indices),
            };
            assert!(std::ptr::eq(&view[1], &tasks[indices[1]]));
            let rows: Vec<_> = view.iter().map(|t| (t.id.as_str(), t.dock.seed)).collect();
            let expected: Vec<_> = indices
                .iter()
                .map(|&i| (tasks[i].id.as_str(), 100 + i as u64))
                .collect();
            assert_eq!(rows, expected);
            for (position, &index) in indices.iter().enumerate() {
                let (prepared, ..) = prepare_checked(position, &view[position], false, ordinal)
                    .unwrap()
                    .0
                    .unwrap();
                assert_eq!(prepared.cfg.device_ordinal, ordinal);
                assert_eq!(prepared.cfg.seed, 100 + index as u64);
            }
        }
        assert!(tasks.iter().all(|t| t.dock.device_ordinal == source));
    }

    fn prepared_wide_tasks(extra: &[&str], overrides: &str) -> (ScreenArgs, Vec<TaskDef>) {
        let args = [
            "--manifest",
            "m.json",
            "--out-dir",
            "out",
            "--backend",
            "cuda",
        ];
        let cfg = parse_args(
            &args
                .iter()
                .chain(extra)
                .map(|s| (*s).to_owned())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let text = format!(
            r#"{{"tasks":[{{"task_id":"a","receptor":"receptor.fdmol","ligand":"ligand.fdmol","box":{{"center":[0,0,0],"size":[9,9,9]}}{overrides}}}]}}"#
        );
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let tasks = parse_manifest(&text, &base, &cfg).unwrap();
        (cfg, tasks)
    }

    #[test]
    fn resident_wide_opt00_boundary() {
        // 250 torsions are 256 DOF, the dense BFGS limit.
        let resolve = |extra: &[&str], torsions| {
            let (_, tasks) = prepared_wide_tasks(extra, "");
            tasks[0].dock.optimizer_for_ligand(torsions)
        };
        const WIDE: [&str; 2] = ["--policy-preset", "resident-wide@1"];
        let with = |optimizer| [WIDE[0], WIDE[1], "--optimizer", optimizer];

        assert_eq!(resolve(&WIDE, 250).unwrap(), OptimizerVariant::Opt00Bfgs);
        let (code, message) = resolve(&WIDE, 251).unwrap_err();
        assert_eq!(code, 2);
        assert!(message.contains("ligand DOF 257"), "{message}");
        assert!(message.contains("--optimizer opt01"), "{message}");
        assert!(!message.contains("opt02"), "{message}");
        assert!(!message.contains("opt03"), "{message}");

        for torsions in [250, 251] {
            assert_eq!(
                resolve(&with("opt01"), torsions).unwrap(),
                OptimizerVariant::Opt01Lbfgs
            );
        }
        assert_eq!(
            resolve(&with("opt00"), 250).unwrap(),
            OptimizerVariant::Opt00Bfgs
        );
        assert!(resolve(&with("opt00"), 251).is_err());
        let (_, message) = resolve(&with("opt00"), 251).unwrap_err();
        assert!(!message.contains("opt02"), "{message}");
        assert!(!message.contains("opt03"), "{message}");

        for control in [
            &[][..],
            &["--resident-mc"],
            &["--policy-preset", "legacy@1"],
        ] {
            assert_eq!(
                resolve(control, 250).unwrap(),
                OptimizerVariant::Opt00Bfgs,
                "{control:?}"
            );
            assert_eq!(
                resolve(control, 251).unwrap(),
                OptimizerVariant::Opt01Lbfgs,
                "{control:?}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn resident_wide_replay_identity() {
        let digest = |global: &[&str], overrides: &str| {
            let mut extra = vec!["--policy-preset", "resident-wide@1"];
            extra.extend_from_slice(global);
            let (cfg, mut tasks) = prepared_wide_tasks(&extra, overrides);
            screen_journal::plan(&cfg, &mut tasks).unwrap().digest
        };
        let global = ["--exhaustiveness", "256"];
        let task = r#","exhaustiveness":256"#;
        let auto = digest(&[], "");
        let explicit_global = digest(&global, "");
        let explicit_task = digest(&[], task);

        assert_ne!(auto, explicit_global);
        assert_ne!(auto, explicit_task);
        // Same effective task policy, whichever level spelled it.
        assert_eq!(explicit_global, explicit_task);
        assert_eq!(auto, digest(&[], ""));
        assert_eq!(explicit_global, digest(&global, ""));
    }

    #[test]
    fn screen_parses_and_propagates_cuda_mapping() {
        let args = parse_args(&[
            "--manifest".into(),
            "m.json".into(),
            "--out-dir".into(),
            "out".into(),
            "--backend".into(),
            "cuda".into(),
            "--cuda-mapping".into(),
            "warp".into(),
        ])
        .unwrap();
        assert_eq!(args.cuda_mapping, CudaMappingKind::Warp);
        let text = r#"{"tasks":[{"task_id":"a","receptor":"r","ligand":"l","box":{"center":[0,0,0],"size":[9,9,9]}}]}"#;
        let tasks = parse_manifest(text, Path::new("."), &args).unwrap();
        assert_eq!(tasks[0].dock.cuda_mapping, CudaMappingKind::Warp);

        let base = ["--manifest", "m.json", "--out-dir", "out"];
        for mapping in ["auto", "thread", "warp", "block"] {
            let cpu = [base.as_slice(), &["--cuda-mapping", mapping]].concat();
            let args = cpu.into_iter().map(str::to_owned).collect::<Vec<_>>();
            assert_eq!(
                parse_args(&args).err().unwrap(),
                usage_err("--cuda-mapping applies only to --backend cuda")
            );
        }

        for bad in [
            vec![
                "--backend",
                "cuda",
                "--optimizer",
                "opt03",
                "--cuda-mapping",
                "warp",
            ],
            vec!["--backend", "cuda", "--cuda-mapping", "unknown"],
            vec![
                "--backend",
                "cuda",
                "--resident-mc",
                "--cuda-mapping",
                "thread",
            ],
            vec![
                "--backend",
                "cuda",
                "--resident-mc",
                "--search-strategy",
                "lga",
            ],
            vec![
                "--backend",
                "cuda",
                "--resident-mc",
                "--search-strategy",
                "csa",
            ],
            vec!["--search-strategy", "bad"],
            vec!["--rmsd-metric", "bad"],
        ] {
            let mut full = base.map(str::to_owned).to_vec();
            full.extend(bad.into_iter().map(str::to_owned));
            assert_eq!(parse_args(&full).err().map(|e| e.0), Some(2));
        }

        let strat_args = parse_args(&[
            "--manifest".into(),
            "m.json".into(),
            "--out-dir".into(),
            "out".into(),
            "--search-strategy".into(),
            "lga".into(),
            "--rmsd-metric".into(),
            "symmetry".into(),
        ])
        .unwrap();
        assert_eq!(strat_args.search_strategy, SearchStrategyKind::Lga);
        assert_eq!(strat_args.rmsd_metric, RmsdMetricKind::Symmetry);
    }

    /// Direct refinement runs, then publication fails: the task record keeps
    /// the refinement work in its own columns and `write_ms` excludes it.
    #[test]
    fn publication_failure_after_refinement_keeps_refinement_accounting() {
        use crate::dock::{BudgetValue, CudaMappingKind, RmsdMetricKind};
        use crate::dock::{ScoringKind, SearchStrategyKind};
        use fd_optim::streaming::{AttemptId, ScientificBudget, TaskAttempt};

        let root = format!(
            "{}/../../fixtures/pdb_complexes/1stp",
            env!("CARGO_MANIFEST_DIR")
        );
        let scratch = Scratch::new("fd-screen-refine-fail");
        let scratch = &scratch.0;
        // A file where the task directory's parent should be makes every
        // artifact write fail, after the refinement stage has already run.
        let blocker = scratch.join("blocker");
        fs::write(&blocker, b"not a directory").unwrap();
        let cfg = DockArgs {
            receptor_path: format!("{root}/receptor.fdmol"),
            ligand_path: format!("{root}/ligand.fdmol"),
            out_dir: blocker.join("task").to_string_lossy().into_owned(),
            box_spec: BoxSpec::JsonFile(format!("{root}/box.json")),
            backend: BackendKind::Cpu,
            cuda_mapping: CudaMappingKind::Auto,
            resident_mc: false,
            search_strategy: SearchStrategyKind::Mc,
            rmsd_metric: RmsdMetricKind::Direct,
            device_ordinal: 0,
            seed: 5,
            exhaustiveness: 2,
            num_modes: 3,
            mc_steps: BudgetValue::Explicit(3),
            local_evals: BudgetValue::Explicit(32),
            cpu_budget: CpuThreadBudget {
                threads: 1,
                source: fd_scoring::CpuThreadSource::Explicit,
            },
            optimizer: OptimizerVariant::Opt00Bfgs,
            auto_optimizer: false,
            scoring: ScoringKind::Vina,
            spacing: 1.0,
            overwrite: true,
            opt_ins: SearchOptIns::default(),
        };
        let prepared = PreparedDock::prepare(&cfg).unwrap();
        let grid = DockGrid::build_for_dock(&prepared, None).unwrap();
        let run = prepared.search(&grid, None, grid.charge).unwrap();
        let job = WriteJob {
            parquet: None,
            attempt: TaskAttempt {
                id: TaskId(0),
                attempt: AttemptId(0),
                rng_key: 0,
                budget: ScientificBudget {
                    chains: 2,
                    search_steps: 3,
                    max_evaluations: 32,
                    retained_candidates: 3,
                },
            },
            id: "a".to_owned(),
            prepared,
            run,
            cache: Cache::None,
            grid_nodes: grid.nodes(),
            backend: BackendKind::Cpu,
            ligand_atoms: 19,
            torsions: 6,
            ligand_bucket: ligand_bucket_name(19, 6),
            refine_direct: RefineDirectMode::Rescore,
            refine_selection: None,
            profile_submitted: Some(Instant::now()),
            claim_output_dir: false,
        };
        let ack = finish_job(job);
        let profile = ack.profile.unwrap();
        assert!(profile.grid_pose_records.is_none());
        assert!(profile.artifact_format.is_some());
        assert!(profile.artifact_publish_hash.is_some());
        assert!(profile.run_manifest.is_none());
        assert!(ack.profile_queue.is_some());
        assert!(ack.profile_finished.is_some());
        assert_eq!(ack.record.status, "failed");
        assert_eq!(ack.record.failure_kind, "write");
        assert!(ack.record.direct_refine_evaluations > 0);
        assert!(ack.record.refine_direct_ms > 0.0);
        let phases = ack.record.prepare_ms + ack.record.grid_build_ms + ack.record.search_ms;
        let expected_total = phases + ack.record.refine_direct_ms + ack.record.write_ms;
        assert!((ack.record.total_ms - expected_total).abs() < 1e-6);
        // `write_ms` is the finish time left after refinement, never negative.
        assert!(ack.record.write_ms >= 0.0);
    }

    #[test]
    fn preview_preflight_skips_box_identity() {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let rec = fixture
            .join("receptor.fdmol")
            .to_string_lossy()
            .into_owned();
        let lig = fixture.join("ligand.fdmol").to_string_lossy().into_owned();
        let valid_box = fixture.join("box.json").to_string_lossy().into_owned();
        let missing_box = fixture
            .join("missing-box-for-preflight-test.json")
            .to_string_lossy()
            .into_owned();
        assert!(!Path::new(&missing_box).exists());

        let cfg = parse_args(
            &[
                "--manifest",
                "unused",
                "--out-dir",
                "unused",
                "--refine-direct",
                "rescore",
            ]
            .map(str::to_owned),
        )
        .unwrap();
        let manifest = format!(
            r#"{{"tasks":[
                {{"task_id":"ok","receptor":"{rec}","ligand":"{lig}","box_json":"{valid_box}"}},
                {{"task_id":"missing","receptor":"{rec}","ligand":"{lig}","box_json":"{missing_box}"}}
            ]}}"#
        );
        let tasks = parse_manifest(&manifest, Path::new("."), &cfg).unwrap();

        let preview = parquet_preflight(&tasks, false).unwrap();
        assert!(preview.boxes.is_empty());

        let canonical = parquet_preflight(&tasks, true).unwrap();
        assert_eq!(preview.prepared, canonical.prepared);
        assert_eq!(canonical.boxes.len(), 2);
        let expected_box = result_dataset::screen::json_box_identity(&valid_box);
        assert!(expected_box.is_some());
        assert_eq!(canonical.boxes.get(&valid_box), Some(&expected_box));
        assert_eq!(canonical.boxes.get(&missing_box), Some(&None));

        let over_max = vec![tasks[0].clone(); parquet::MAX_TASKS + 1];
        assert!(parquet_preflight(&over_max, false).is_err());

        let mut missing_only = tasks[1].clone();
        missing_only.ordinal = 0;
        let outcome = drive(&cfg, &[missing_only], None).unwrap();
        assert_eq!(outcome.records.len(), 1);
        assert_eq!(outcome.records[0].status, "failed");
        assert_eq!(outcome.records[0].failure_kind, "preparation");
    }
}
