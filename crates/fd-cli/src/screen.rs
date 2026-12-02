//! `ferrumdock screen`: prepared-input batch docking with device-local workers.
//!
//! A [`StreamingPipeline`] owns admission credits, microbatching, the
//! immutable receptor-grid cache lifecycle and exact terminal accounting; this
//! module is its worker. Each CUDA device has an independent owner thread and
//! scheduler shard. Within each shard tasks run one at a time; cross-ligand
//! kernel batching and dynamic work stealing are not implemented.
//!
//! Exit behavior: usage and manifest errors exit 2 before any task runs.
//! Otherwise every task runs in isolation and `batch_summary.tsv` and
//! `batch_manifest.json` are written even when tasks fail; the exit code is 0
//! only if every task completed, else 1.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;
use std::sync::mpsc::{channel, sync_channel, Receiver, SyncSender, TryRecvError};
use std::time::Instant;

use fd_core::Vec3;
use fd_cuda::{probe_cuda_devices, CudaSession};
use fd_optim::mc_search::OptimizerVariant;
use fd_optim::streaming::{
    BatchCompatibilityKey, BatchOutcome, DeviceCapacity, Failure, PipelineConfig, ScientificBudget,
    ShapeClass, StreamingPipeline, TaskAttempt, TaskId, TaskSpec, TerminalStatus, WorkEstimate,
};

use crate::dock::{
    checked_effort_for_backend, exec_err, failed_search_total_ms, parse_pos_usize,
    remove_stale_artifacts, usage_err, BackendKind, BoxSpec, DockArgs, DockGrid, GridCharge,
    PreparedDock, ScoringKind, SearchRun, TotalClock, DEFAULT_EXHAUSTIVENESS, DEFAULT_LOCAL_EVALS,
    DEFAULT_MC_STEPS, DEFAULT_NUM_MODES, DEFAULT_SEED, DEFAULT_SPACING,
};
use crate::manifest::{check_output_dir_writable, json_escape, write_atomic_artifact};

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
enum Json {
    Null,
    /// Accepted by the parser; no manifest field takes a boolean.
    Bool,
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

    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > 32 {
            return self.err("nesting too deep");
        }
        self.skip_ws();
        match self.bytes.get(self.pos) {
            None => self.err("unexpected end of input"),
            Some(b'{') => {
                self.pos += 1;
                let mut items: Vec<(String, Json)> = Vec::new();
                if self.eat(b'}') {
                    return Ok(Json::Obj(items));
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
                    items.push((key, self.value(depth + 1)?));
                    if self.eat(b',') {
                        continue;
                    }
                    if self.eat(b'}') {
                        return Ok(Json::Obj(items));
                    }
                    return self.err("expected ',' or '}'");
                }
            }
            Some(b'[') => {
                self.pos += 1;
                let mut items = Vec::new();
                if self.eat(b']') {
                    return Ok(Json::Arr(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    if self.eat(b',') {
                        continue;
                    }
                    if self.eat(b']') {
                        return Ok(Json::Arr(items));
                    }
                    return self.err("expected ',' or ']'");
                }
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal("true", Json::Bool),
            Some(b'f') => self.literal("false", Json::Bool),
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

fn parse_json(text: &str) -> Result<Json, String> {
    let mut parser = JsonParser {
        bytes: text.as_bytes(),
        pos: 0,
    };
    let value = parser.value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return parser.err("trailing content after the JSON value");
    }
    Ok(value)
}

// --------------------------------------------------------------- arguments

#[derive(Clone)]
struct ScreenArgs {
    manifest: String,
    out_dir: String,
    backend: BackendKind,
    device_ordinal: i32,
    devices: Vec<i32>,
    optimizer: OptimizerVariant,
    scoring: ScoringKind,
    seed: u64,
    exhaustiveness: usize,
    num_modes: usize,
    mc_steps: usize,
    local_evals: usize,
    spacing: f64,
    max_inflight: usize,
    grid_cache_entries: usize,
    prep_prefetch: bool,
    output_worker: bool,
    host_budget_bytes: u64,
    device_budget_bytes: u64,
    overwrite: bool,
}

fn parse_device_ordinals(raw: &str) -> Result<Vec<i32>, (u8, String)> {
    let mut seen = BTreeSet::new();
    let mut devices = Vec::new();
    for token in raw.split(',') {
        let ordinal = token
            .parse::<i32>()
            .ok()
            .filter(|n| *n >= 0)
            .ok_or_else(|| usage_err("devices must be comma-separated non-negative integers"))?;
        if !seen.insert(ordinal) {
            return Err(usage_err("duplicate device ordinal"));
        }
        devices.push(ordinal);
    }
    Ok(devices)
}

fn parse_args(args: &[String]) -> Result<ScreenArgs, (u8, String)> {
    let valued = [
        "--manifest",
        "--out-dir",
        "--backend",
        "--optimizer",
        "--scoring",
        "--seed",
        "--exhaustiveness",
        "--num-modes",
        "--mc-steps",
        "--local-evals",
        "--spacing",
        "--device-ordinal",
        "--devices",
        "--max-inflight",
        "--grid-cache-entries",
        "--host-budget-mib",
        "--device-budget-mib",
    ];
    let mut values: BTreeMap<String, String> = BTreeMap::new();
    let mut overwrite = false;
    let mut prep_prefetch = false;
    let mut output_worker = false;
    let mut items = args.iter();
    while let Some(key) = items.next() {
        if values.contains_key(key)
            || (key == "--overwrite" && overwrite)
            || (key == "--prep-prefetch" && prep_prefetch)
            || (key == "--output-worker" && output_worker)
        {
            return Err(usage_err(format!("duplicate option '{key}'")));
        }
        if key == "--overwrite" {
            overwrite = true;
        } else if key == "--prep-prefetch" {
            prep_prefetch = true;
        } else if key == "--output-worker" {
            output_worker = true;
        } else if valued.contains(&key.as_str()) {
            let value = items
                .next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| usage_err(format!("missing value for '{key}'")))?;
            values.insert(key.clone(), value.clone());
        } else {
            return Err(usage_err(format!("unknown option '{key}'; use --help")));
        }
    }
    let backend = match values.get("--backend").map(String::as_str).unwrap_or("cpu") {
        "cpu" => BackendKind::Cpu,
        "cuda" => BackendKind::Cuda,
        other => {
            return Err(usage_err(format!(
                "unsupported --backend '{other}'; choose cpu, cuda"
            )))
        }
    };
    if values.contains_key("--device-ordinal") && values.contains_key("--devices") {
        return Err(usage_err(
            "--devices and --device-ordinal are mutually exclusive",
        ));
    }
    if backend != BackendKind::Cuda
        && (values.contains_key("--devices") || values.contains_key("--device-ordinal"))
    {
        return Err(usage_err("device selection applies only to --backend cuda"));
    }
    let devices = match values
        .get("--devices")
        .or_else(|| values.get("--device-ordinal"))
    {
        Some(raw) => parse_device_ordinals(raw)?,
        None => vec![0],
    };
    if values.contains_key("--device-ordinal") && devices.len() != 1 {
        return Err(usage_err("--device-ordinal selects exactly one device"));
    }
    let device_ordinal = devices[0];
    let optimizer = match values
        .get("--optimizer")
        .map(String::as_str)
        .unwrap_or("opt00")
    {
        "opt00" => OptimizerVariant::Opt00Bfgs,
        "opt01" => OptimizerVariant::Opt01Lbfgs,
        "opt02" => OptimizerVariant::Opt02CautiousLbfgs,
        "opt03" => OptimizerVariant::Opt03Adadelta,
        other => {
            return Err(usage_err(format!(
                "unsupported --optimizer '{other}'; choose opt00, opt01, opt02, opt03"
            )))
        }
    };
    let scoring = ScoringKind::parse(
        values
            .get("--scoring")
            .map(String::as_str)
            .unwrap_or("vina"),
    )?;
    let seed = match values.get("--seed") {
        Some(raw) => raw
            .parse::<u64>()
            .map_err(|_| usage_err("--seed requires an unsigned integer"))?,
        None => DEFAULT_SEED,
    };
    let spacing = match values.get("--spacing") {
        Some(raw) => raw
            .parse::<f64>()
            .ok()
            .filter(|s| s.is_finite() && *s > 0.0)
            .ok_or_else(|| usage_err("--spacing must be finite and positive"))?,
        None => DEFAULT_SPACING,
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
    Ok(ScreenArgs {
        manifest: values
            .get("--manifest")
            .cloned()
            .ok_or_else(|| usage_err("screen requires --manifest PATH"))?,
        out_dir: values
            .get("--out-dir")
            .cloned()
            .ok_or_else(|| usage_err("screen requires --out-dir DIR"))?,
        backend,
        device_ordinal,
        devices,
        optimizer,
        scoring,
        seed,
        exhaustiveness: parse_pos_usize(
            values.get("--exhaustiveness"),
            "--exhaustiveness",
            DEFAULT_EXHAUSTIVENESS,
        )?,
        num_modes: parse_pos_usize(values.get("--num-modes"), "--num-modes", DEFAULT_NUM_MODES)?,
        mc_steps: parse_pos_usize(values.get("--mc-steps"), "--mc-steps", DEFAULT_MC_STEPS)?,
        local_evals: parse_pos_usize(
            values.get("--local-evals"),
            "--local-evals",
            DEFAULT_LOCAL_EVALS,
        )?,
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
        host_budget_bytes: budget("--host-budget-mib", HOST_BUDGET_BYTES)?,
        device_budget_bytes: budget("--device-budget-mib", DEVICE_BUDGET_BYTES)?,
        overwrite,
    })
}

// ---------------------------------------------------------------- manifest

#[derive(Clone)]
struct TaskDef {
    id: String,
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

fn parse_manifest(text: &str, base: &Path, cfg: &ScreenArgs) -> Result<Vec<TaskDef>, (u8, String)> {
    let root =
        parse_json(text).map_err(|e| usage_err(format!("{}: invalid JSON: {e}", cfg.manifest)))?;
    let list = match root {
        Json::Arr(items) => items,
        Json::Obj(fields) => {
            let mut tasks = None;
            for (key, value) in fields {
                match (key.as_str(), value) {
                    ("tasks", Json::Arr(items)) => tasks = Some(items),
                    ("schema_version", Json::Str(s)) if s == MANIFEST_SCHEMA => {}
                    ("schema_version", _) => {
                        return Err(usage_err(format!(
                            "{}: schema_version must be \"{MANIFEST_SCHEMA}\"",
                            cfg.manifest
                        )))
                    }
                    (other, _) => {
                        return Err(usage_err(format!(
                            "{}: unknown manifest key '{other}'",
                            cfg.manifest
                        )))
                    }
                }
            }
            tasks.ok_or_else(|| usage_err(format!("{}: missing 'tasks' array", cfg.manifest)))?
        }
        _ => {
            return Err(usage_err(format!(
                "{}: manifest must be an object with 'tasks' or an array of tasks",
                cfg.manifest
            )))
        }
    };
    if list.is_empty() {
        return Err(usage_err(format!(
            "{}: manifest has no tasks",
            cfg.manifest
        )));
    }
    if list.len() > MAX_TASKS {
        return Err(usage_err(format!(
            "{}: more than {MAX_TASKS} tasks",
            cfg.manifest
        )));
    }

    let mut seen = BTreeSet::new();
    let mut tasks = Vec::with_capacity(list.len());
    for (index, entry) in list.into_iter().enumerate() {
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
            device_ordinal: cfg.device_ordinal,
            seed: cfg.seed,
            exhaustiveness: cfg.exhaustiveness,
            num_modes: cfg.num_modes,
            mc_steps: cfg.mc_steps,
            local_evals: cfg.local_evals,
            optimizer: cfg.optimizer,
            scoring: cfg.scoring,
            spacing: cfg.spacing,
            overwrite: cfg.overwrite,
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
                "exhaustiveness" => dock.exhaustiveness = get_usize(&value, &key, index, false)?,
                "mc_steps" => dock.mc_steps = get_usize(&value, &key, index, false)?,
                "local_evals" => dock.local_evals = get_usize(&value, &key, index, false)?,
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
        checked_effort_for_backend(
            dock.backend,
            dock.exhaustiveness,
            dock.mc_steps,
            dock.local_evals,
        )
        .map_err(|(code, message)| (code, format!("task '{id}': {message}")))?;
        tasks.push(TaskDef { id, dock });
    }
    Ok(tasks)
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

struct TaskRecord {
    id: String,
    status: &'static str,
    failure_kind: &'static str,
    message: String,
    best_score: Option<f64>,
    modes_written: usize,
    total_evaluations: usize,
    cache: Cache,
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
            cache,
            total_ms: 0.0,
            attempts: 0,
        }
    }
}

struct Live {
    prepared: PreparedDock,
    key: String,
    grid_bytes: u64,
}

#[derive(Default)]
struct Stats {
    grid_cache_hits: usize,
    grid_cache_misses: usize,
    grid_evictions: usize,
    grid_build_failures: usize,
    grid_build_ms: f64,
    batches: usize,
    max_batch_tasks: usize,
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

fn task_spec(index: usize, prepared: &PreparedDock, key: &str) -> Result<TaskSpec, (u8, String)> {
    let cfg = &prepared.cfg;
    let atoms = prepared.ligand_atom_count() as u64;
    let (proposals, max_evaluations) = checked_effort_for_backend(
        cfg.backend,
        cfg.exhaustiveness,
        cfg.mc_steps,
        cfg.local_evals,
    )?;
    let overflow = |what: &str| usage_err(format!("{what} overflows the 64-bit work estimate"));
    let device_bytes = match cfg.backend {
        BackendKind::Cpu => 0,
        BackendKind::Cuda => prepared
            .cuda_workspace_device_bytes()
            .and_then(|b| b.checked_add(DEVICE_TASK_OVERHEAD_BYTES))
            .ok_or_else(|| overflow("CUDA workspace size"))?,
    };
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
            host_bytes: (prepared.receptor_input_bytes() + prepared.ligand_input_bytes()) as u64
                + 65_536,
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

type PreparedInput = Result<(PreparedDock, String, u64, TaskSpec), (u8, String)>;

fn prepare_one(index: usize, def: &TaskDef) -> PreparedInput {
    PreparedDock::prepare(&def.dock).and_then(|p| {
        let key = p.grid_identity()?;
        let grid_bytes = p.grid_bytes()?;
        let spec = task_spec(index, &p, &key)?;
        Ok((p, key, grid_bytes, spec))
    })
}

fn drive(
    cfg: &ScreenArgs,
    tasks: &[TaskDef],
    session: Option<&CudaSession>,
) -> Result<Outcome, (u8, String)> {
    if !cfg.prep_prefetch {
        return drive_with_preparer(cfg, tasks, session, |index, _| {
            Ok(Some(prepare_one(index, &tasks[index])))
        });
    }

    // A rendezvous channel bounds the extra producer payload to one task.
    // The producer never owns a CUDA context or a device buffer. Drop the
    // receiver before joining so an early runtime error cannot strand send().
    std::thread::scope(|scope| {
        let (sender, receiver) = sync_channel::<(usize, PreparedInput)>(0);
        let worker = scope.spawn(move || {
            for (index, task) in tasks.iter().enumerate() {
                if sender.send((index, prepare_one(index, task))).is_err() {
                    return;
                }
            }
        });
        let result = drive_with_preparer(cfg, tasks, session, |index, block| {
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
            Ok(Some(next.1))
        });
        drop(receiver);
        worker
            .join()
            .map_err(|_| exec_err("preparation worker panicked"))?;
        result
    })
}

struct WriteJob {
    attempt: TaskAttempt,
    id: String,
    prepared: PreparedDock,
    run: SearchRun,
    cache: Cache,
    grid_nodes: [usize; 3],
}

struct WriteAck {
    attempt: TaskAttempt,
    record: TaskRecord,
    status: Result<(), Failure>,
}

fn finish_job(job: WriteJob) -> WriteAck {
    let WriteJob {
        attempt,
        id,
        prepared,
        run,
        cache,
        grid_nodes,
    } = job;
    let evals_spent = run.total_evaluations();
    let phase_ms = prepared.prepare_ms() + run.charge_build_ms() + run.search_ms();
    let finish_start = Instant::now();
    let outcome = prepared.finish_nodes(grid_nodes, run, cache.as_str(), TotalClock::Phases);
    let (record, status) = match outcome {
        Ok(summary) => (
            TaskRecord {
                id,
                status: "completed",
                failure_kind: "",
                message: String::new(),
                best_score: Some(summary.best_reported_score),
                modes_written: summary.modes_written,
                total_evaluations: summary.total_evaluations,
                cache,
                total_ms: summary.total_ms,
                attempts: 1,
            },
            Ok(()),
        ),
        Err((_, message)) => {
            let no_pose = message.starts_with("no_valid_pose");
            let mut record = TaskRecord::failed(
                &id,
                if no_pose { "no_valid_pose" } else { "write" },
                message,
                cache,
            );
            record.attempts = 1;
            record.total_evaluations = evals_spent;
            record.total_ms = phase_ms + finish_start.elapsed().as_secs_f64() * 1000.0;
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
    }
}

/// Jobs carry only owned CPU data. The one-slot queue bounds waiting output;
/// acknowledgements are bounded by the scheduler's admitted item credits.
struct OutputQueue {
    worker: Option<(SyncSender<WriteJob>, Receiver<WriteAck>)>,
    outstanding: BTreeMap<TaskId, fd_optim::streaming::AttemptId>,
    inline: VecDeque<WriteAck>,
}

impl OutputQueue {
    fn new(worker: Option<(SyncSender<WriteJob>, Receiver<WriteAck>)>) -> Self {
        Self {
            worker,
            outstanding: BTreeMap::new(),
            inline: VecDeque::new(),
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
            sender
                .send(job)
                .map_err(|_| exec_err("output worker disconnected"))?;
        } else {
            self.inline.push_back(finish_job(job));
        }
        Ok(())
    }

    fn drain(
        &mut self,
        pipeline: &mut StreamingPipeline,
        records: &mut [Option<TaskRecord>],
        wait: bool,
    ) -> Result<bool, (u8, String)> {
        let mut progressed = false;
        while !self.outstanding.is_empty() {
            let ack = if let Some((_, receiver)) = &self.worker {
                if wait && !progressed {
                    receiver
                        .recv()
                        .map_err(|_| exec_err("output worker disconnected"))?
                } else {
                    match receiver.try_recv() {
                        Ok(ack) => ack,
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
            pipeline
                .finish_write(ack.attempt.id, ack.attempt.attempt, ack.status)
                .map_err(|e| exec_err(format!("streaming pipeline finish_write: {e}")))?;
            records[index] = Some(ack.record);
            progressed = true;
        }
        Ok(progressed)
    }
}

fn drive_with_preparer(
    cfg: &ScreenArgs,
    tasks: &[TaskDef],
    session: Option<&CudaSession>,
    prepare_next: impl FnMut(usize, bool) -> Result<Option<PreparedInput>, (u8, String)>,
) -> Result<Outcome, (u8, String)> {
    if !cfg.output_worker {
        return drive_loop(
            cfg,
            tasks,
            session,
            prepare_next,
            &mut OutputQueue::new(None),
        );
    }
    std::thread::scope(|scope| {
        let (jobs_tx, jobs_rx) = sync_channel::<WriteJob>(1);
        let (acks_tx, acks_rx) = channel::<WriteAck>();
        let worker = scope.spawn(move || {
            while let Ok(job) = jobs_rx.recv() {
                if acks_tx.send(finish_job(job)).is_err() {
                    break;
                }
            }
        });
        let mut queue = OutputQueue::new(Some((jobs_tx, acks_rx)));
        let result = drive_loop(cfg, tasks, session, prepare_next, &mut queue);
        // Fatal runtime errors withhold the batch completion marker. Closing
        // endpoints and joining prevents a writer surviving the command.
        drop(queue);
        worker
            .join()
            .map_err(|_| exec_err("output worker panicked"))?;
        result
    })
}

fn drive_loop(
    cfg: &ScreenArgs,
    tasks: &[TaskDef],
    session: Option<&CudaSession>,
    mut prepare_next: impl FnMut(usize, bool) -> Result<Option<PreparedInput>, (u8, String)>,
    writer: &mut OutputQueue,
) -> Result<Outcome, (u8, String)> {
    let count = tasks.len();
    let device = u32::try_from(cfg.device_ordinal).unwrap_or(0);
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
    let mut pipeline = StreamingPipeline::new(
        config,
        vec![DeviceCapacity {
            ordinal: device,
            slots: 1,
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
    let mut grids: BTreeMap<String, Rc<DockGrid>> = BTreeMap::new();
    let mut fresh: BTreeSet<String> = BTreeSet::new();
    let mut grid_errors: BTreeMap<String, String> = BTreeMap::new();
    let mut records: Vec<Option<TaskRecord>> = (0..count).map(|_| None).collect();
    let mut stats = Stats::default();
    let mut now = 0_u64;
    let mut closed = false;
    let mut idle_rounds = 0;

    loop {
        let mut progress = writer.drain(&mut pipeline, &mut records, false)?;

        // A. Admit and prepare tasks while credits remain. At most
        // `max_inflight` prepared payloads are ever held.
        while live.len() + writer.len() < cfg.max_inflight {
            let Some(&index) = pending.front() else {
                break;
            };
            // Do not wait for the next preparation when admitted work can
            // already make progress. Keep the same manifest/task order.
            let prepared = match deferred.take() {
                Some(prepared) => prepared,
                None => match prepare_next(index, live.is_empty())? {
                    Some(prepared) => prepared,
                    None => break,
                },
            };
            pending.pop_front();
            progress = true;
            let def = &tasks[index];
            match prepared {
                Err((_, message)) => {
                    pipeline
                        .admit(placeholder_spec(index))
                        .map_err(|e| pipe_err("admit", e))?;
                    pipeline
                        .finish_preparation(TaskId(index as u64), Err(Failure::Chemistry), now)
                        .map_err(|e| pipe_err("finish_preparation", e))?;
                    records[index] = Some(TaskRecord::failed(
                        &def.id,
                        "preparation",
                        message,
                        Cache::None,
                    ));
                }
                Ok((prepared, key, grid_bytes, spec)) => match pipeline.admit(spec.clone()) {
                    Ok(()) => {
                        pipeline
                            .finish_preparation(TaskId(index as u64), Ok(()), now)
                            .map_err(|e| pipe_err("finish_preparation", e))?;
                        live.insert(
                            index,
                            Live {
                                prepared,
                                key,
                                grid_bytes,
                            },
                        );
                    }
                    Err(error) => {
                        if pipeline.ledger().terminal(TaskId(index as u64)).is_some() {
                            let message = grid_errors
                                .get(&key)
                                .cloned()
                                .unwrap_or_else(|| format!("rejected at admission: {error}"));
                            records[index] = Some(TaskRecord::failed(
                                &def.id,
                                "admission",
                                message,
                                Cache::None,
                            ));
                        } else {
                            deferred = Some(Ok((prepared, key, grid_bytes, spec)));
                            pending.push_front(index);
                            break;
                        }
                    }
                },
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
                if matches!(status, Some(TerminalStatus::Cancelled)) {
                    record.status = "cancelled";
                    record.failure_kind = "cancelled";
                }
                records[index] = Some(record);
            }
        }

        // C. Execute every ready batch before any grid is loaded, so a load
        // never evicts a grid that a ready task is about to use.
        while let Some(ticket) = pipeline
            .dispatch(now)
            .map_err(|e| pipe_err("dispatch", e))?
        {
            progress = true;
            now += 1;
            stats.batches += 1;
            stats.max_batch_tasks = stats.max_batch_tasks.max(ticket.tasks.len());
            stats.grid_evictions += ticket.evicted_grids.len();
            for key in &ticket.evicted_grids {
                grids.remove(key);
                fresh.remove(key);
            }
            let grid = grids.get(&ticket.grid_key).cloned().ok_or_else(|| {
                exec_err("pipeline dispatched a batch whose grid is not resident")
            })?;
            let miss_key = fresh.remove(&ticket.grid_key);
            let mut first_of_miss = miss_key;
            let mut acks = Vec::with_capacity(ticket.tasks.len());
            let mut runs: BTreeMap<usize, (SearchRun, Cache)> = BTreeMap::new();
            for attempt in &ticket.tasks {
                let index = attempt.id.0 as usize;
                let entry = &live[&index];
                let (cache, charge) = if first_of_miss {
                    first_of_miss = false;
                    (Cache::Miss, grid.charge)
                } else {
                    (Cache::Hit, GridCharge::default())
                };
                match cache {
                    Cache::Hit => stats.grid_cache_hits += 1,
                    _ => stats.grid_cache_misses += 1,
                }
                let search_start = Instant::now();
                match entry.prepared.search(&grid, session, charge) {
                    Ok(run) => {
                        runs.insert(index, (run, cache));
                        acks.push((attempt.id, attempt.attempt, Ok(())));
                    }
                    Err(failure) => {
                        let total_evaluations = failure.total_evaluations;
                        let mut record =
                            TaskRecord::failed(&tasks[index].id, "search", failure.message, cache);
                        record.attempts = 1;
                        record.total_evaluations = total_evaluations;
                        record.total_ms = failed_search_total_ms(
                            entry.prepared.prepare_ms(),
                            charge.build_ms,
                            search_start.elapsed().as_secs_f64() * 1000.0,
                        );
                        records[index] = Some(record);
                        acks.push((attempt.id, attempt.attempt, Err(Failure::Toolkit)));
                    }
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
                writer.submit(WriteJob {
                    attempt,
                    id: tasks[index].id.clone(),
                    prepared: entry.prepared,
                    run,
                    cache,
                    grid_nodes: grid.nodes(),
                })?;
            }
            progress |= writer.drain(&mut pipeline, &mut records, false)?;
            // Release payloads of everything this batch settled.
            let done: Vec<usize> = live
                .keys()
                .copied()
                .filter(|i| pipeline.ledger().terminal(TaskId(*i as u64)).is_some())
                .collect();
            for index in done {
                live.remove(&index);
            }
        }

        // D. Load the grid of the oldest prepared task that lacks one.
        let head = live
            .iter()
            .find(|(_, l)| !grids.contains_key(&l.key) && !grid_errors.contains_key(&l.key))
            .map(|(i, l)| (*i, l.key.clone(), l.grid_bytes));
        if let Some((index, key, bytes)) = head {
            progress = true;
            match pipeline.start_grid_load(device, &key, bytes) {
                Ok(load) => {
                    stats.grid_evictions += load.evicted_grids().len();
                    for evicted in load.evicted_grids() {
                        grids.remove(evicted);
                        fresh.remove(evicted);
                    }
                    match DockGrid::build(&live[&index].prepared, session) {
                        Ok(grid) => {
                            stats.grid_build_ms += grid.charge.build_ms;
                            pipeline
                                .finish_grid_load(load, Ok(()), now)
                                .map_err(|e| pipe_err("finish_grid_load", e))?;
                            grids.insert(key.clone(), Rc::new(grid));
                            fresh.insert(key);
                        }
                        Err((_, message)) => {
                            stats.grid_build_failures += 1;
                            grid_errors
                                .insert(key, format!("receptor grid build failed: {message}"));
                            pipeline
                                .finish_grid_load(load, Err(Failure::Receptor), now)
                                .map_err(|e| pipe_err("finish_grid_load", e))?;
                        }
                    }
                }
                Err(fd_optim::streaming::PipelineError::Oversize) => {
                    grid_errors.insert(
                        key,
                        format!("receptor grid of {bytes} bytes exceeds the device grid budget"),
                    );
                }
                Err(fd_optim::streaming::PipelineError::Backpressure) => {
                    // Nothing evictable yet; retry after in-flight work retires.
                    progress = false;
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
            progress |= writer.drain(&mut pipeline, &mut records, true)?;
        }
        if progress {
            idle_rounds = 0;
        } else {
            idle_rounds += 1;
            if idle_rounds >= 3 {
                pipeline.cancel();
                for (index, record) in records.iter_mut().enumerate() {
                    if record.is_none() {
                        *record = Some(TaskRecord {
                            status: "cancelled",
                            failure_kind: "cancelled",
                            message: "scheduler made no progress and cancelled the batch"
                                .to_owned(),
                            ..TaskRecord::failed(&tasks[index].id, "cancelled", "", Cache::None)
                        });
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
        (dock.exhaustiveness as u128)
            .saturating_mul((dock.mc_steps as u128).saturating_add(1))
            .saturating_mul(dock.local_evals as u128)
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
    total.batches += source.batches;
    total.max_batch_tasks = total.max_batch_tasks.max(source.max_batch_tasks);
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
        for (&ordinal, indices) in cfg.devices.iter().zip(shards) {
            if indices.is_empty() {
                continue;
            }
            let mut local_cfg = cfg.clone();
            local_cfg.device_ordinal = ordinal;
            local_cfg.devices = vec![ordinal];
            local_cfg.host_budget_bytes /= cfg.devices.len() as u64;
            let local_tasks: Vec<TaskDef> = indices
                .iter()
                .map(|&index| {
                    let mut task = tasks[index].clone();
                    task.dock.device_ordinal = ordinal;
                    task
                })
                .collect();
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
                drive(&local_cfg, &local_tasks, Some(&session))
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
            for (index, record) in indices.into_iter().zip(outcome.records) {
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
    let mut out = String::from(
        "task_id\tstatus\tfailure_kind\tbest_reported_score\tmodes_written\ttotal_evaluations\t\
         grid_cache\ttotal_ms\tout_dir\tmessage\n",
    );
    for (def, record) in tasks.iter().zip(records) {
        let score = record
            .best_score
            .map_or_else(|| "NA".to_owned(), |s| format!("{:.6}", finite(s)));
        let message: String = record
            .message
            .chars()
            .map(|c| if c.is_control() { ' ' } else { c })
            .collect();
        let _ = writeln!(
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
        );
    }
    out
}

fn format_batch_json(
    cfg: &ScreenArgs,
    tasks: &[TaskDef],
    outcome: &Outcome,
    total_ms: f64,
) -> String {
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
    let mut out = String::new();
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
    let _ = writeln!(
        out,
        "    \"backend\": {},",
        json_escape(cfg.backend.as_str())
    );
    let _ = writeln!(
        out,
        "    \"optimizer\": {},",
        json_escape(cfg.optimizer.as_str())
    );
    let _ = writeln!(
        out,
        "    \"scoring_profile\": {},",
        json_escape(cfg.scoring.as_str())
    );
    let _ = writeln!(out, "    \"default_seed\": {},", cfg.seed);
    let _ = writeln!(out, "    \"spacing_angstrom\": {:.6},", finite(cfg.spacing));
    let _ = writeln!(out, "    \"max_inflight\": {},", cfg.max_inflight);
    let _ = writeln!(
        out,
        "    \"grid_cache_entries\": {},",
        cfg.grid_cache_entries
    );
    let _ = writeln!(out, "    \"prep_prefetch\": {},", cfg.prep_prefetch);
    let _ = writeln!(out, "    \"output_worker\": {},", cfg.output_worker);
    let _ = writeln!(out, "    \"host_budget_bytes\": {},", cfg.host_budget_bytes);
    let _ = writeln!(
        out,
        "    \"device_budget_bytes\": {},",
        cfg.device_budget_bytes
    );
    let _ = writeln!(out, "    \"devices\": {},", cfg.devices.len());
    let _ = writeln!(out, "    \"device_ordinals\": {:?},", cfg.devices);
    let _ = writeln!(
        out,
        "    \"max_inflight_per_device\": {},",
        cfg.max_inflight
    );
    let _ = writeln!(
        out,
        "    \"routing\": {}",
        json_escape(if cfg.devices.len() > 1 {
            "static-estimated-work-shards"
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
        "  \"batches\": {{ \"dispatched\": {}, \"max_tasks\": {} }},",
        s.batches, s.max_batch_tasks
    );
    let _ = writeln!(out, "  \"total_ms\": {:.3},", finite(total_ms));
    let _ = writeln!(out, "  \"tasks\": [");
    for (index, (def, record)) in tasks.iter().zip(&outcome.records).enumerate() {
        let trailing = if index + 1 < tasks.len() { "," } else { "" };
        let score = record
            .best_score
            .map_or_else(|| "null".to_owned(), |v| format!("{:.6}", finite(v)));
        let _ = writeln!(
            out,
            "    {{ \"task_id\": {}, \"status\": {}, \"failure_kind\": {}, \"message\": {}, \
             \"best_reported_score\": {}, \"modes_written\": {}, \"total_evaluations\": {}, \
             \"grid_cache\": {}, \"attempts\": {}, \"total_ms\": {:.3}, \"seed\": {}, \
             \"receptor\": {}, \"ligand\": {}, \"device_ordinal\": {}, \"artifact_dir\": {} }}{trailing}",
            json_escape(&record.id),
            json_escape(record.status),
            json_escape(record.failure_kind),
            json_escape(&record.message),
            score,
            record.modes_written,
            record.total_evaluations,
            json_escape(record.cache.as_str()),
            record.attempts,
            finite(record.total_ms),
            def.dock.seed,
            json_escape(&def.dock.receptor_path),
            json_escape(&def.dock.ligand_path),
            outcome.assigned_devices[index].map_or_else(|| "null".to_owned(), |n| n.to_string()),
            if record.has_artifacts() {
                json_escape(&format!("tasks/{}", def.id))
            } else {
                "null".to_owned()
            },
        );
    }
    let _ = writeln!(out, "  ]");
    let _ = writeln!(out, "}}");
    out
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

pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    let started = Instant::now();
    let cfg = parse_args(args)?;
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
    let tasks = parse_manifest(&text, &base, &cfg)?;

    // Overwrite protection for every artifact before any task runs.
    let out_dir = Path::new(&cfg.out_dir);
    check_output_dir_writable(
        out_dir,
        &["batch_summary.tsv", "batch_manifest.json"],
        cfg.overwrite,
    )
    .map_err(|e| usage_err(e.to_string()))?;
    for def in &tasks {
        check_output_dir_writable(Path::new(&def.dock.out_dir), &TASK_ARTIFACTS, cfg.overwrite)
            .map_err(|e| usage_err(e.to_string()))?;
    }

    if cfg.backend == BackendKind::Cuda && cfg.devices.len() > 1 {
        let visible = probe_cuda_devices()
            .map_err(|error| exec_err(format!("CUDA device discovery failed: {error}")))?;
        for &ordinal in &cfg.devices {
            if !visible.iter().any(|device| device.ordinal == ordinal) {
                return Err(exec_err(format!("CUDA ordinal {ordinal} is not visible")));
            }
        }
        if cfg.host_budget_bytes / (cfg.devices.len() as u64) < 1024 * 1024 {
            return Err(usage_err(
                "host budget must provide at least one MiB per selected device",
            ));
        }
    }
    let session = match cfg.backend {
        BackendKind::Cpu => None,
        BackendKind::Cuda if cfg.devices.len() > 1 => None,
        BackendKind::Cuda => Some(CudaSession::new(cfg.device_ordinal).map_err(|err| {
            exec_err(format!(
                "CUDA backend initialization failed on device {}: {err} (CPU fallback is disabled)",
                cfg.device_ordinal
            ))
        })?),
    };

    // Only now (writable checks and CUDA init passed) invalidate prior-run
    // artifacts, so a failed or no-pose task cannot leave a stale completion.
    if cfg.overwrite {
        remove_stale_artifacts(out_dir, &["batch_manifest.json", "batch_summary.tsv"])?;
        for def in &tasks {
            remove_stale_artifacts(Path::new(&def.dock.out_dir), &TASK_ARTIFACTS)?;
        }
    }

    let outcome = if cfg.devices.len() > 1 {
        drive_multi(&cfg, &tasks)?
    } else {
        drive(&cfg, &tasks, session.as_ref())?
    };
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let summary = format_summary_tsv(&tasks, &outcome.records);
    let batch = format_batch_json(&cfg, &tasks, &outcome, total_ms);
    write_atomic_artifact(out_dir, "batch_summary.tsv", "tsv", summary.as_bytes())
        .map_err(exec_err)?;
    write_atomic_artifact(out_dir, "batch_manifest.json", "json", batch.as_bytes())
        .map_err(exec_err)?;

    let completed = outcome
        .records
        .iter()
        .filter(|r| r.status == "completed")
        .count();
    let not_completed = outcome.records.len() - completed;
    let s = &outcome.stats;
    println!(
        "FerrumDock {} screening finished (experimental device-local screening; analytic {} pair terms)",
        cfg.backend.as_str().to_uppercase(),
        cfg.scoring.as_str()
    );
    println!("out_dir = {}", cfg.out_dir);
    println!("backend = {}", cfg.backend.as_str());
    println!("optimizer = {}", cfg.optimizer.as_str());
    println!("scoring = {}", cfg.scoring.as_str());
    println!("tasks_total = {}", outcome.records.len());
    println!("tasks_completed = {completed}");
    println!("tasks_failed = {not_completed}");
    println!("grid_cache_hits = {}", s.grid_cache_hits);
    println!("grid_cache_misses = {}", s.grid_cache_misses);
    println!("grid_evictions = {}", s.grid_evictions);
    println!("batches_dispatched = {}", s.batches);
    println!("total_ms = {total_ms:.3}");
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
        let ok = format!(r#"{{"tasks": [{}]}}"#, task(r#", "seed": 7"#));
        let tasks = parse_manifest(&ok, base, &args).unwrap();
        assert_eq!(tasks[0].dock.seed, 7);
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
}
