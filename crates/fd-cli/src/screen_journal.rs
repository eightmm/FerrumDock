//! Screen request identity and its integration with the task commit journal.

use std::fs::File;
use std::sync::{Arc, Mutex, MutexGuard};

use fd_optim::cache::{sha256, sha256_reader, CacheKeyBuilder, CacheLevel, Digest256};

use super::*;

pub(super) type Shared = Arc<Mutex<journal::Journal>>;

fn lock(shared: &Shared) -> Result<MutexGuard<'_, journal::Journal>, (u8, String)> {
    shared
        .lock()
        .map_err(|_| exec_err("screen journal coordinator failed"))
}

fn optional_digest(path: &Path) -> Result<Option<Digest256>, String> {
    match fs::canonicalize(path) {
        Ok(path) => journal::regular_digest(&path).map(Some),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn prepared_digest(path: &str) -> Result<Digest256, String> {
    let mut key = CacheKeyBuilder::new(CacheLevel::Input).str("fdmol_path", path);
    let name = Path::new(path);
    let resolved = match fs::canonicalize(name) {
        Ok(path) => path,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(key.str("fdmol", "missing").finish());
        }
        Err(e) => return Err(format!("{path}: {e}")),
    };
    let Some(bytes) = journal::read_input(&resolved, MAX_MANIFEST_BYTES)? else {
        return Ok(key.str("fdmol", "missing").finish());
    };
    key = key.parent(&sha256(&bytes));
    if let Some(companion) = std::str::from_utf8(&bytes)
        .ok()
        .and_then(|text| fd_chem::parse_manifest(text).ok())
        .and_then(|parsed| parsed.pdbqt_path)
    {
        let relative = Path::new(&companion);
        if relative
            .components()
            .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
        {
            let path = name
                .parent()
                .unwrap_or_else(|| Path::new(""))
                .join(relative);
            key = match optional_digest(&path)? {
                Some(digest) => key.bytes("pdbqt_sha256", digest.as_bytes()),
                None => key.str("pdbqt", "missing"),
            };
        }
    }
    Ok(key.finish())
}

fn inputs(
    dock: &DockArgs,
    mut prepared: impl FnMut(&str) -> Result<Digest256, String>,
) -> Result<Digest256, String> {
    let mut key = CacheKeyBuilder::new(CacheLevel::Input)
        .bytes("receptor", prepared(&dock.receptor_path)?.as_bytes())
        .bytes("ligand", prepared(&dock.ligand_path)?.as_bytes());
    key = match &dock.box_spec {
        BoxSpec::JsonFile(path) => {
            let key = key.str("box_file", path);
            match optional_digest(Path::new(path))? {
                Some(digest) => key.bytes("box_sha256", digest.as_bytes()),
                None => key.str("box", "missing"),
            }
        }
        BoxSpec::Explicit { center, size } => {
            let mut key = key.str("box", "explicit");
            for value in [center.x, center.y, center.z, size.x, size.y, size.z] {
                key = key.u64("coordinate", value.to_bits());
            }
            key
        }
    };
    Ok(key.finish())
}

fn cached_prepared(
    cache: &mut BTreeMap<String, Digest256>,
    path: &str,
) -> Result<Digest256, String> {
    if let Some(digest) = cache.get(path) {
        return Ok(*digest);
    }
    let digest = prepared_digest(path)?;
    cache.insert(path.to_owned(), digest);
    Ok(digest)
}

pub(super) fn verify_inputs(task: &TaskDef) -> Result<(), (u8, String)> {
    if let Some(expected) = task.input_identity {
        if inputs(&task.dock, prepared_digest).map_err(exec_err)? != expected {
            return Err(exec_err(format!(
                "task {} input changed after journal request verification",
                task.id
            )));
        }
    }
    Ok(())
}

/// Request header shared by the full and the sharded plan.
fn request_header(
    cfg: &ScreenArgs,
    total: usize,
) -> Result<(CacheKeyBuilder, Digest256, Option<Digest256>), (u8, String)> {
    let executable = File::open("/proc/self/exe")
        .and_then(sha256_reader)
        .map_err(|e| {
            exec_err(format!(
                "cannot fingerprint the running FerrumDock build: {e}"
            ))
        })?;
    let mut key = CacheKeyBuilder::new(CacheLevel::Input)
        .str("schema", "fd-screen-effective-request-v1")
        .bytes("build", executable.as_bytes())
        .str("backend", cfg.backend.as_str())
        .str("mapping", cfg.cuda_mapping.as_str())
        .u64("resident", cfg.resident_mc.into())
        .str("policy_preset", cfg.preset.unwrap_or("none"))
        .u64("ragged", cfg.ragged_mc.into())
        .u64("automatic_ragged", cfg.auto_ragged.into())
        .str("strategy", cfg.search_strategy.as_str())
        .str("rmsd", cfg.rmsd_metric.as_str())
        .str("scoring", cfg.scoring.as_str())
        .str("optimizer", cfg.requested_optimizer())
        .str("refine", cfg.refine_direct.as_str())
        .u64("spacing", cfg.spacing.to_bits())
        .u64("device_diversity", cfg.device_diversity.into())
        .str(
            "schedule",
            match cfg.partition {
                PartitionMode::Static => "static",
                PartitionMode::WorkQueue => "dynamic",
            },
        )
        .u64("cpu_threads", cfg.cpu_budget.threads as u64)
        .u64("host_budget", cfg.host_budget_bytes)
        .u64("device_budget", cfg.device_budget_bytes)
        .u64("inflight", cfg.max_inflight as u64)
        .u64("grid_cache", cfg.grid_cache_entries as u64)
        .u64("prepare_prefetch", cfg.prep_prefetch.into())
        .u64("output_worker", cfg.output_worker.into())
        .u64("pipeline_seed", cfg.seed)
        .u64("task_count", total as u64);
    if cfg.canonical_results {
        key = key.str("result_schema", journal::CANONICAL_SCHEMA);
    }
    if let Some(selection) = cfg.refine_selection {
        key = key.u64("refine_top_k", selection.top_k as u64).u64(
            "refine_rmsd_cutoff",
            selection.rmsd_cutoff_angstrom.to_bits(),
        );
    }
    let kernel = if cfg.backend == BackendKind::Cuda {
        let digest = Digest256::from_hex(&fd_cuda::grid_ptx_sha256())
            .ok_or_else(|| exec_err("bundled PTX SHA-256 fingerprint is invalid"))?;
        key = key.bytes("ptx", digest.as_bytes());
        for &ordinal in &cfg.devices {
            key = key.u64("device", ordinal as u64);
        }
        if let Some(value) = std::env::var_os("FD_CUDA_MC_WARPS_PER_BLOCK") {
            key = key.bytes("mc_warps_per_block", value.as_encoded_bytes());
        }
        Some(digest)
    } else {
        None
    };
    Ok((key, executable, kernel))
}

/// Resolves the task's input identity and folds the row into the request key.
fn fold_task(
    mut key: CacheKeyBuilder,
    cache: &mut BTreeMap<String, Digest256>,
    task: &mut TaskDef,
) -> Result<CacheKeyBuilder, (u8, String)> {
    let identity = inputs(&task.dock, |path| cached_prepared(cache, path)).map_err(exec_err)?;
    task.input_identity = Some(identity);
    key = key
        .u64("ordinal", task.ordinal as u64)
        .str("task_id", &task.id)
        .bytes("input", identity.as_bytes())
        .u64("task_seed", task.dock.seed)
        .u64("task_starts", task.dock.exhaustiveness as u64)
        .u64("task_modes", task.dock.num_modes as u64);
    // Auto and explicit chain counts resolve to different budget policies.
    if let crate::dock::AutoBudgetPolicy::CudaResidentWideV1 {
        auto_exhaustiveness,
    } = task.dock.opt_ins.auto_budget
    {
        key = key.u64("task_auto_exhaustiveness", auto_exhaustiveness.into());
    }
    for budget in [task.dock.mc_steps, task.dock.local_evals] {
        key = match budget {
            BudgetValue::Auto => key.str("task_budget", "auto"),
            BudgetValue::Explicit(n) => key.u64("task_budget", n as u64),
        };
    }
    Ok(key)
}

fn finish_plan(
    cfg: &ScreenArgs,
    key: CacheKeyBuilder,
    build: Digest256,
    kernel: Option<Digest256>,
    total: usize,
) -> journal::Plan {
    journal::Plan {
        digest: key.finish(),
        build,
        kernel,
        total,
        index: cfg.shard_index,
        count: cfg.shard_count,
        canonical: cfg.canonical_results,
    }
}

pub(super) fn plan(cfg: &ScreenArgs, tasks: &mut [TaskDef]) -> Result<journal::Plan, (u8, String)> {
    let (mut key, build, kernel) = request_header(cfg, tasks.len())?;
    let mut cache = BTreeMap::new();
    for task in tasks.iter_mut() {
        key = fold_task(key, &mut cache, task)?;
    }
    Ok(finish_plan(cfg, key, build, kernel, tasks.len()))
}

/// The same plan as [`plan`] over a validated manifest of `total` tasks, but
/// only this shard's tasks (with their input identity) outlive their fold.
pub(super) fn plan_shard(
    cfg: &ScreenArgs,
    text: &str,
    base: &Path,
    total: usize,
) -> Result<(journal::Plan, Vec<TaskDef>), (u8, String)> {
    let (key, build, kernel) = request_header(cfg, total)?;
    let mut owned = fd_optim::slurm_shard::shard_indices(total, cfg.shard_count, cfg.shard_index)
        .map_err(|e| usage_err(e.to_string()))?
        .peekable();
    let (mut key, mut cache, mut kept) = (Some(key), BTreeMap::new(), Vec::new());
    let mut parse = task_parser(base, cfg);
    stream_tasks(text, &cfg.manifest, |index, entry| {
        let mut task = parse(index, entry)?;
        let folded = fold_task(key.take().expect("key"), &mut cache, &mut task)?;
        key = Some(folded);
        if owned.peek() == Some(&task.ordinal) {
            owned.next();
            kept.push(task);
        }
        Ok(())
    })?;
    kept.shrink_to_fit();
    let key = key.expect("key");
    Ok((finish_plan(cfg, key, build, kernel, total), kept))
}

pub(super) fn intent(cfg: &ScreenArgs, def: &TaskDef) -> Result<(), (u8, String)> {
    if let Some(shared) = &cfg.journal {
        lock(shared)?
            .intent(def.ordinal, &def.id, def.journal_attempt)
            .map_err(exec_err)?;
    }
    Ok(())
}

/// Effort of the attempts before the current one, for the canonical rows of a
/// task finishing now. Empty outside a canonical journal.
pub(super) fn prior_attempts(
    cfg: &ScreenArgs,
    def: &TaskDef,
) -> Result<Vec<Option<u64>>, (u8, String)> {
    match &cfg.journal {
        Some(shared) => {
            let journal = lock(shared)?;
            prior_of(&journal, def)
        }
        None => Ok(Vec::new()),
    }
}

fn prior_of(journal: &journal::Journal, def: &TaskDef) -> Result<Vec<Option<u64>>, (u8, String)> {
    if !journal.is_canonical() {
        return Ok(Vec::new());
    }
    Ok(journal
        .prior_work(def.ordinal, def.journal_attempt)
        .map_err(exec_err)?
        .into_iter()
        .map(|work| work.and_then(journal::Work::spent))
        .collect())
}

pub(super) fn observe(
    cfg: &ScreenArgs,
    def: &TaskDef,
    evaluations: usize,
) -> Result<(), (u8, String)> {
    if let Some(shared) = &cfg.journal {
        let work = journal::Work {
            search_evaluations: evaluations,
            search_complete: true,
            refinement_evaluations: 0,
            refinement_complete: false,
        };
        lock(shared)?
            .observe(def.ordinal, &def.id, def.journal_attempt, work)
            .map_err(exec_err)?;
    }
    Ok(())
}

pub(super) fn commit(
    cfg: &ScreenArgs,
    def: &TaskDef,
    mut row: TaskRecord,
    device: Option<i32>,
) -> Result<TaskRecord, (u8, String)> {
    if let Some(shared) = &cfg.journal {
        let mut journal = lock(shared)?;
        if journal.terminal(def.ordinal).is_none() {
            journal
                .intent(def.ordinal, &def.id, def.journal_attempt)
                .map_err(exec_err)?;
            row.attempts = def.journal_attempt;
            let work = journal::Work {
                search_evaluations: row.total_evaluations,
                search_complete: row.evaluations_complete,
                refinement_evaluations: row.direct_refine_evaluations,
                refinement_complete: true,
            };
            // The single-task dataset is complete and valid on disk before the
            // journal seals it, so a terminal never commits without its rows.
            let sizes = if journal.is_canonical() {
                seal_canonical(cfg, &journal, def, &row, work)?
            } else {
                None
            };
            journal
                .commit(
                    def.ordinal,
                    &def.id,
                    def.journal_attempt,
                    &encode(&row, device, sizes.as_ref()),
                    work,
                )
                .map_err(exec_err)?;
        }
    }
    Ok(row)
}

type Sizes = (parquet::InputSize, parquet::InputSize);

/// Receptor and ligand of one manifest task as measured at preflight.
pub(super) type Measured = (Option<parquet::InputSize>, Option<parquet::InputSize>);

fn seal_canonical(
    cfg: &ScreenArgs,
    journal: &journal::Journal,
    def: &TaskDef,
    row: &TaskRecord,
    work: journal::Work,
) -> Result<Option<Sizes>, (u8, String)> {
    let valid_terminal = matches!(
        (row.status, row.failure_kind),
        ("completed", "") | ("cancelled", "cancelled")
    ) || (row.status == "failed" && !row.failure_kind.is_empty());
    if !valid_terminal {
        return Err(exec_err(format!(
            "task {}: invalid journal terminal task status",
            def.id
        )));
    }
    let preview = cfg
        .parquet_preview
        .as_ref()
        .ok_or_else(|| exec_err("canonical journal has no result collector"))?;
    let stage = journal
        .ensure_stage(def.ordinal, def.journal_attempt)
        .map_err(exec_err)?;
    if row.status != "completed" && row.failure_kind != "no_valid_pose" {
        journal.discard_unsealed_files(&stage).map_err(exec_err)?;
    }
    let prior = prior_of(journal, def)?;
    let mut attempts = prior.clone();
    attempts.push(work.spent());
    let terminal = canonical_terminal(cfg, def, row, prior)
        .map_err(|e| exec_err(format!("task {}: {e}", def.id)))?;
    let sizes = parquet::Preview::seal_task(preview, &stage, &terminal).map_err(|e| {
        exec_err(format!(
            "task {}: cannot seal canonical result ({e})",
            def.id
        ))
    })?;
    let preflight = parquet::Preview::preflight(
        preview,
        std::iter::once((
            def.dock.receptor_path.as_str(),
            def.dock.ligand_path.as_str(),
        )),
    )
    .map_err(|e| exec_err(format!("task {}: {e}", def.id)))?
    .pop()
    .ok_or_else(|| exec_err(format!("task {}: missing preflight measurement", def.id)))?;
    // Verify the staged single-task dataset against the pending journal terminal before commit.
    parquet::read_task(
        &stage,
        journal.run_id(),
        &parquet::Expected {
            id: &row.id,
            ordinal: def.ordinal,
            completed: row.status == "completed",
            cancelled: row.status == "cancelled",
            kind: row.failure_kind,
            modes_written: row.modes_written,
            attempts,
            preflight,
        },
        sizes.clone(),
    )
    .map_err(|e| {
        exec_err(format!(
            "task {}: staged canonical result disagrees with journal terminal ({e})",
            def.id
        ))
    })?;
    Ok(sizes)
}

fn encode_sizes(sizes: &Sizes) -> String {
    let one = |size: &parquet::InputSize| {
        let (prepared, frame, [bytes, atoms, bonds, exclusions, subtree]) = size.parts();
        format!(
            "{{\"prepared\":{},\"frame\":{},\"bytes\":{bytes},\"atoms\":{atoms},\"bonds\":{bonds},\"exclusions\":{exclusions},\"subtree_members\":{subtree}}}",
            json_escape(prepared),
            json_escape(frame)
        )
    };
    format!("[{},{}]", one(&sizes.0), one(&sizes.1))
}

fn decode_sizes(record: &journal::Object) -> Result<Option<Sizes>, String> {
    let Some(value) = record.optional("canonical_inputs") else {
        return Ok(None);
    };
    let Json::Arr(items) = value else {
        return Err("invalid canonical input evidence in journal".into());
    };
    let one = |item: &Json| {
        let obj = journal::Object::from_json(item.clone())?;
        Ok::<_, String>(parquet::InputSize::from_parts(
            obj.string("prepared")?.to_owned(),
            obj.string("frame")?.to_owned(),
            [
                obj.usize("bytes")?,
                obj.usize("atoms")?,
                obj.usize("bonds")?,
                obj.usize("exclusions")?,
                obj.usize("subtree_members")?,
            ],
        ))
    };
    match items.as_slice() {
        [receptor, ligand] => Ok(Some((one(receptor)?, one(ligand)?))),
        _ => Err("invalid canonical input evidence in journal".into()),
    }
}

/// Read one committed task's sealed dataset after re-verifying its digests.
fn sealed_task(
    journal: &journal::Journal,
    ordinal: usize,
    preflight: Measured,
) -> Result<parquet::Adopted, Box<dyn std::error::Error>> {
    let terminal = journal
        .terminal(ordinal)
        .ok_or("sealed canonical task has no committed terminal")?;
    let dir = journal.verified_task_dir(terminal)?;
    let record = &terminal.record;
    let status = record.string("status")?;
    parquet::read_task(
        &dir,
        journal.run_id(),
        &parquet::Expected {
            id: &terminal.id,
            ordinal,
            completed: status == "completed",
            cancelled: status == "cancelled",
            kind: record.string("failure_kind")?,
            modes_written: record.usize("modes_written")?,
            attempts: journal
                .attempt_work(ordinal)
                .into_iter()
                .map(|work| work.and_then(journal::Work::spent))
                .collect(),
            preflight,
        },
        decode_sizes(record)?,
    )
}

/// Stage the final dataset from the sealed tasks, in manifest order. Returns
/// the digest to commit durably before publication.
pub(super) fn stage_dataset(
    destination: &Path,
    journal: &journal::Journal,
    tasks: usize,
    preflight: &[Measured],
) -> Result<Digest256, String> {
    let chunk = assemble(journal, tasks, preflight)
        .map_err(|e| format!("cannot assemble the sealed canonical results: {e}"))?;
    let digest = parquet::stage_final(destination, journal.run_id(), &chunk)
        .map_err(|e| format!("cannot stage the canonical dataset: {e}"))?;
    Digest256::from_hex(&digest).ok_or_else(|| "invalid staged dataset digest".to_owned())
}

/// Assemble the dataset from the sealed tasks. The preflight measurement must
/// cover every task: a missing entry is never read as "unmeasured".
fn assemble(
    journal: &journal::Journal,
    tasks: usize,
    preflight: &[Measured],
) -> Result<parquet::Chunk, Box<dyn std::error::Error>> {
    if preflight.len() != tasks {
        return Err("preflight measurements do not cover every manifest task".into());
    }
    parquet::assemble_sealed(tasks, |ordinal| {
        sealed_task(journal, ordinal, preflight[ordinal].clone())
    })
}

/// Publish or adopt the dataset committed by the journal's finalization.
/// `rebuild` allows reproducing it from the sealed tasks, re-verified against
/// the preflight measurement, when the staged copy is gone; the digest still
/// has to match the commitment exactly.
pub(super) fn adopt_dataset(
    destination: &Path,
    run_id: &str,
    commitment: Digest256,
    rebuild: Option<(&journal::Journal, usize, &[Measured])>,
) -> Result<(), String> {
    parquet::adopt_final(destination, run_id, &commitment.to_string(), || {
        let (journal, tasks, preflight) =
            rebuild.ok_or("the staged dataset vanished before publication")?;
        assemble(journal, tasks, preflight)
    })
    .map_err(|e| format!("{}: {e}", destination.display()))
}

/// Complete an interrupted finalization of a finalized journal, if any.
pub(super) fn recover(
    cfg: &ScreenArgs,
    journal: &journal::Journal,
    tasks: &[TaskDef],
) -> Result<Option<usize>, String> {
    if !journal.is_canonical() {
        return journal.recover_batch();
    }
    let preflight = measured_preflight(cfg, tasks)?;
    let destination = cfg
        .parquet_dir
        .as_deref()
        .ok_or("canonical journal requires --parquet-dir")?;
    journal.recover_with(|digest| {
        adopt_dataset(
            destination,
            journal.run_id(),
            digest,
            Some((journal, tasks.len(), &preflight)),
        )
    })
}

/// The preflight measurement of every manifest task, from the collector that
/// verified the inputs of this very process.
pub(super) fn measured_preflight(
    cfg: &ScreenArgs,
    tasks: &[TaskDef],
) -> Result<Vec<Measured>, String> {
    let preview = cfg
        .parquet_preview
        .as_ref()
        .ok_or("canonical journal has no result collector")?;
    parquet::Preview::preflight(
        preview,
        tasks
            .iter()
            .map(|t| (t.dock.receptor_path.as_str(), t.dock.ligand_path.as_str())),
    )
    .map_err(|e| e.to_string())
}

fn encode(row: &TaskRecord, device: Option<i32>, sizes: Option<&Sizes>) -> String {
    let opt_float =
        |value: Option<f64>| value.map_or_else(|| "null".to_owned(), |n| finite(n).to_string());
    let cuda = row.cuda_timings.unwrap_or_default();
    let mut record = format!(
        concat!(
            "{{\"task_id\":{},\"status\":{},\"failure_kind\":{},\"message\":{},\"best_score\":{},",
            "\"modes_written\":{},\"total_evaluations\":{},\"evaluations_complete\":{},",
            "\"direct_refine_evaluations\":{},\"cache\":{},\"ligand_atoms\":{},\"torsions\":{},",
            "\"ligand_bucket\":{},\"prepare_ms\":{},\"grid_build_ms\":{},\"search_ms\":{},\"write_ms\":{},",
            "\"refine_direct_ms\":{},\"cuda\":{},\"kernel_ms\":{},\"htod_ms\":{},\"dtoh_ms\":{},\"grid_kernel_ms\":{},",
            "\"total_ms\":{},\"attempts\":{},\"device_ordinal\":{}}}"
        ),
        json_escape(&row.id), json_escape(row.status), json_escape(row.failure_kind), json_escape(&row.message), opt_float(row.best_score),
        row.modes_written, row.total_evaluations, row.evaluations_complete,
        row.direct_refine_evaluations, json_escape(row.cache.as_str()), opt_json_usize(row.ligand_atoms), opt_json_usize(row.torsions),
        json_escape(&row.ligand_bucket), finite(row.prepare_ms), finite(row.grid_build_ms), finite(row.search_ms), finite(row.write_ms),
        finite(row.refine_direct_ms), row.cuda_timings.is_some(),
        finite(cuda.kernel_ms), finite(cuda.htod_ms), finite(cuda.dtoh_ms), finite(cuda.grid_kernel_ms),
        finite(row.total_ms), row.attempts, device.map_or_else(|| "null".to_owned(), |n| n.to_string())
    );
    if let Some(sizes) = sizes {
        record.pop();
        record.push_str(&format!(",\"canonical_inputs\":{}}}", encode_sizes(sizes)));
    }
    record
}

pub(super) fn decode(terminal: &journal::Terminal) -> Result<(TaskRecord, Option<i32>), String> {
    let obj = &terminal.record;
    let float =
        |key| json_f64(obj.get(key)?).ok_or_else(|| format!("invalid journal number {key}"));
    let opt_usize = |key| match obj.get(key)? {
        Json::Null => Ok(None),
        _ => obj.usize(key).map(Some),
    };
    let status = match obj.string("status")? {
        "completed" => "completed",
        "failed" => "failed",
        "cancelled" => "cancelled",
        _ => return Err("invalid task status in journal".into()),
    };
    let kind = match obj.string("failure_kind")? {
        "" => "",
        "preparation" => "preparation",
        "admission" => "admission",
        "receptor-grid" => "receptor-grid",
        "cancelled" => "cancelled",
        "search" => "search",
        "device" => "device",
        "write" => "write",
        "no_valid_pose" => "no_valid_pose",
        _ => return Err("invalid task failure kind in journal".into()),
    };
    let cache = match obj.string("cache")? {
        "hit" => Cache::Hit,
        "miss" => Cache::Miss,
        "none" => Cache::None,
        _ => return Err("invalid grid cache status in journal".into()),
    };
    let cuda_timings = if obj.boolean("cuda")? {
        Some(CudaTaskTimings {
            kernel_ms: float("kernel_ms")?,
            htod_ms: float("htod_ms")?,
            dtoh_ms: float("dtoh_ms")?,
            grid_kernel_ms: float("grid_kernel_ms")?,
        })
    } else {
        None
    };
    let device = opt_usize("device_ordinal")?
        .map(i32::try_from)
        .transpose()
        .map_err(|e| e.to_string())?;
    if obj.usize("attempts")? != terminal.attempt {
        return Err("terminal row attempt does not match journal".into());
    }
    Ok((
        TaskRecord {
            id: terminal.id.clone(),
            status,
            failure_kind: kind,
            message: obj.string("message")?.to_owned(),
            best_score: match obj.get("best_score")? {
                Json::Null => None,
                _ => Some(float("best_score")?),
            },
            modes_written: obj.usize("modes_written")?,
            total_evaluations: obj.usize("total_evaluations")?,
            evaluations_complete: obj.boolean("evaluations_complete")?,
            direct_refine_evaluations: obj.usize("direct_refine_evaluations")?,
            cache,
            ligand_atoms: opt_usize("ligand_atoms")?,
            torsions: opt_usize("torsions")?,
            ligand_bucket: obj.string("ligand_bucket")?.to_owned(),
            prepare_ms: float("prepare_ms")?,
            grid_build_ms: float("grid_build_ms")?,
            search_ms: float("search_ms")?,
            write_ms: float("write_ms")?,
            refine_direct_ms: float("refine_direct_ms")?,
            cuda_timings,
            total_ms: float("total_ms")?,
            attempts: terminal.attempt,
        },
        device,
    ))
}

pub(super) fn merge_args(args: &[String]) -> Result<(), (u8, String)> {
    let mut roots = None;
    let mut out = None;
    for pair in args.chunks(2) {
        let [flag, value] = pair else {
            return Err(usage_err(
                "screen --merge-shards ROOT[,ROOT...] --out-dir DIR",
            ));
        };
        let slot = match flag.as_str() {
            "--merge-shards" => &mut roots,
            "--out-dir" => &mut out,
            _ => return Err(usage_err(format!("unexpected shard merge option '{flag}'"))),
        };
        if slot.replace(value).is_some() || value.is_empty() || value.starts_with("--") {
            return Err(usage_err(format!("invalid shard merge option '{flag}'")));
        }
    }
    let paths =
        roots.ok_or_else(|| usage_err("screen merge requires --merge-shards ROOT[,ROOT...]"))?;
    let output = out.ok_or_else(|| usage_err("screen merge requires --out-dir DIR"))?;
    let paths: Vec<_> = paths.split(',').map(PathBuf::from).collect();
    if paths.iter().any(|path| path.as_os_str().is_empty()) {
        return Err(usage_err("screen --merge-shards requires nonempty paths"));
    }
    let failed = journal::merge(&paths, Path::new(output)).map_err(exec_err)?;
    if failed != 0 {
        return Err(exec_err(format!(
            "{failed} reconciled tasks did not complete; see task_ledger.jsonl"
        )));
    }
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn prepared_identity_covers_companion_bytes_even_with_unchanged_fdmol() {
        let root =
            std::env::temp_dir().join(format!("fd-screen-input-digest-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let manifest = root.join("ligand.fdmol");
        let companion = root.join("ligand.pdbqt");
        fs::copy(fixture.join("ligand.fdmol"), &manifest).unwrap();
        fs::copy(fixture.join("ligand.pdbqt"), &companion).unwrap();
        let path = manifest.to_str().unwrap();
        let original = prepared_digest(path).unwrap();
        let mut changed = fs::read(&companion).unwrap();
        changed.extend_from_slice(b"REMARK changed input bytes\n");
        fs::write(&companion, changed).unwrap();
        assert_ne!(original, prepared_digest(path).unwrap());
        fs::remove_file(companion).unwrap();
        assert_ne!(original, prepared_digest(path).unwrap());
        fs::remove_dir_all(root).unwrap();
    }
}
