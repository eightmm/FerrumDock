//! Screen request identity and its integration with the task commit journal.

use std::fs::File;
use std::sync::{Arc, Mutex, MutexGuard};

use fd_chem::molecule::{PinnedFile, PinnedPreparedFiles};
use fd_optim::cache::{sha256, sha256_reader, CacheKeyBuilder, CacheLevel, Digest256};

use super::*;

pub(super) type Shared = Arc<Mutex<journal::Journal>>;

fn lock(shared: &Shared) -> Result<MutexGuard<'_, journal::Journal>, (u8, String)> {
    shared
        .lock()
        .map_err(|_| exec_err("screen journal coordinator failed"))
}

/// Digest and length from one read bounded by `cap`; `None` if absent.
fn optional_identity(path: &Path, cap: u64) -> Result<Option<(Digest256, u64)>, String> {
    match fs::canonicalize(path) {
        Ok(path) => journal::regular_identity(&path, cap).map(Some),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Worker-local reuse of the parsed companion name, never file contents or
/// their checksums. Resolve against the current manifest's parent each time.
#[derive(Default)]
pub(super) struct InputReuse {
    pub(super) profile: super::RecoveryProfile,
    pub(super) receptor: fd_chem::molecule::PreparedFileReuse,
    pub(super) empirical: crate::dock::EmpiricalReuse,
    companion: Option<(Digest256, String)>,
}

/// Where [`prepared_identity`] takes the companion name from.
enum Companion<'a> {
    /// Parsed from the manifest bytes, and reused while their digest holds.
    Parsed(&'a mut Option<(Digest256, String)>),
    /// Parsed by the planning pass from the bytes the pins name. The manifest
    /// is hashed through a fixed buffer, never parsed or held whole.
    Pinned(&'a str),
}

/// Identity digest of a `.fdmol` and its companion, plus the pins of exactly
/// the bytes that digest covers (`None` unless both files were read). `bound`
/// limits both reads to the previously pinned lengths.
fn prepared_identity(
    path: &str,
    companion: Companion<'_>,
    bound: Option<&PinnedPreparedFiles>,
    companion_cap: u64,
) -> Result<(Digest256, Option<PinnedPreparedFiles>), String> {
    let mut key = CacheKeyBuilder::new(CacheLevel::Input).str("fdmol_path", path);
    let name = Path::new(path);
    let resolved = match fs::canonicalize(name) {
        Ok(path) => path,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok((key.str("fdmol", "missing").finish(), None));
        }
        Err(e) => return Err(format!("{path}: {e}")),
    };
    let cap = bound.map_or(MAX_MANIFEST_BYTES, |pins| pins.manifest.len);
    let (read, bytes) = match &companion {
        Companion::Parsed(_) => match journal::read_input(&resolved, cap)? {
            Some(bytes) => (Some((sha256(&bytes), bytes.len() as u64)), bytes),
            None => (None, Vec::new()),
        },
        Companion::Pinned(_) => (optional_identity(&resolved, cap)?, Vec::new()),
    };
    let Some((hash, manifest_len)) = read else {
        return Ok((key.str("fdmol", "missing").finish(), None));
    };
    if bound
        .is_some_and(|p| p.manifest.len != manifest_len || p.manifest.sha256 != *hash.as_bytes())
    {
        return Err(format!("{path}: pinned manifest changed before parsing"));
    }
    key = key.parent(&hash);
    let companion = match companion {
        Companion::Parsed(cached) => {
            if cached
                .as_ref()
                .is_none_or(|(previous, _)| *previous != hash)
            {
                *cached = std::str::from_utf8(&bytes)
                    .ok()
                    .and_then(|text| fd_chem::parse_manifest(text).ok())
                    .and_then(|parsed| parsed.pdbqt_path)
                    .map(|name| (hash, name));
            }
            cached.as_ref().map(|(_, name)| name.as_str())
        }
        Companion::Pinned(name) => Some(name),
    };
    let mut pins = None;
    if let Some(companion) = companion {
        let relative = Path::new(companion);
        if relative
            .components()
            .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
        {
            let path = name
                .parent()
                .unwrap_or_else(|| Path::new(""))
                .join(relative);
            let cap = bound.map_or(companion_cap, |pins| pins.pdbqt.len);
            key = match optional_identity(&path, cap)? {
                Some((digest, len)) => {
                    pins = Some(PinnedPreparedFiles {
                        manifest: PinnedFile {
                            len: manifest_len,
                            sha256: *hash.as_bytes(),
                        },
                        pdbqt: PinnedFile {
                            len,
                            sha256: *digest.as_bytes(),
                        },
                    });
                    key.bytes("pdbqt_sha256", digest.as_bytes())
                }
                None => key.str("pdbqt", "missing"),
            };
        }
    }
    Ok((key.finish(), pins))
}

/// The task's input identity and, for a readable box file, its pin.
fn inputs(
    task: &TaskDef,
    box_cap: u64,
    mut prepared: impl FnMut(&str) -> Result<Digest256, String>,
) -> Result<(Digest256, Option<PinnedFile>), String> {
    let dock = &task.dock;
    let mut key = CacheKeyBuilder::new(CacheLevel::Input)
        .bytes("receptor", prepared(&dock.receptor_path)?.as_bytes());
    key = match &task.packed {
        Some(row) => key.str("packed_ligand_v2", &row.verified_identity()?),
        None => key.bytes("ligand", prepared(&dock.ligand_path)?.as_bytes()),
    };
    let mut box_file = None;
    key = match &dock.box_spec {
        BoxSpec::JsonFile(path) => {
            let key = key.str("box_file", path);
            match optional_identity(Path::new(path), box_cap)? {
                Some((digest, len)) => {
                    box_file = Some(PinnedFile {
                        len,
                        sha256: *digest.as_bytes(),
                    });
                    key.bytes("box_sha256", digest.as_bytes())
                }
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
    Ok((key.finish(), box_file))
}

/// Per-path identity of the planning pass. Pins and the companion name stay
/// with the digest of the read that produced them; a cache hit never captures
/// them again.
type PreparedCache = BTreeMap<String, PlannedInput>;

#[derive(Clone)]
struct PlannedInput {
    digest: Digest256,
    pins: Option<PinnedPreparedFiles>,
    companion: Option<Arc<str>>,
}

fn cached_prepared(
    cache: &mut PreparedCache,
    path: &str,
    cap: u64,
) -> Result<PlannedInput, String> {
    if let Some(input) = cache.get(path) {
        return Ok(input.clone());
    }
    let mut parsed = None;
    let (digest, pins) = prepared_identity(path, Companion::Parsed(&mut parsed), None, cap)?;
    let input = PlannedInput {
        digest,
        pins,
        companion: parsed.map(|(_, name)| name.into()),
    };
    cache.insert(path.to_owned(), input.clone());
    Ok(input)
}

pub(super) fn verify_inputs(task: &TaskDef, reuse: &mut InputReuse) -> Result<(), (u8, String)> {
    if task.input_identity.is_some() {
        let bound = task.pins.as_ref().map(|pins| &pins.receptor);
        check_identity(task, &reuse.profile, |path| {
            let identity = if path == task.dock.receptor_path {
                let companion = Companion::Parsed(&mut reuse.companion);
                prepared_identity(path, companion, bound, u64::MAX)
            } else {
                prepared_identity(path, Companion::Parsed(&mut None), None, u64::MAX)
            };
            identity.map(|(digest, _)| digest)
        })?;
    }
    Ok(())
}

/// [`verify_inputs`] for the overlap worker. Every byte is read and hashed
/// again, but nothing is parsed and only the packed row is held whole. Fails
/// closed unless the planning pass pinned the receptor and its companion name.
pub(super) fn verify_pinned_inputs(
    task: &TaskDef,
    profile: &super::RecoveryProfile,
) -> Result<(), (u8, String)> {
    let (Some(_), Some(pins), Some(companion), Some(_)) = (
        task.input_identity,
        task.pins.as_ref(),
        task.receptor_companion.as_deref(),
        task.packed.as_ref(),
    ) else {
        return Err(exec_err(format!(
            "task {} has no pinned inputs to verify",
            task.id
        )));
    };
    // A packed task asks for one prepared identity: its receptor's.
    check_identity(task, profile, |path| {
        let companion = Companion::Pinned(companion);
        prepared_identity(path, companion, Some(&pins.receptor), u64::MAX).map(|(digest, _)| digest)
    })
}

/// Recompute the task's input identity and require the planned one.
fn check_identity(
    task: &TaskDef,
    profile: &super::RecoveryProfile,
    prepared: impl FnMut(&str) -> Result<Digest256, String>,
) -> Result<(), (u8, String)> {
    let pins = task.pins.as_ref();
    let box_cap = pins
        .and_then(|pins| pins.box_file)
        .map_or(u64::MAX, |pin| pin.len);
    let (actual, _) = profile
        .measure("verify_inputs", || inputs(task, box_cap, prepared))
        .map_err(|e| match pins {
            Some(_) => exec_err(format!("task {} pinned input verification: {e}", task.id)),
            None => exec_err(e),
        })?;
    if Some(actual) != task.input_identity {
        return Err(exec_err(format!(
            "task {} input changed after journal request verification",
            task.id
        )));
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
    // New scheduling controls must not silently join an older FIFO run.
    // Keep the original key layout when neither option was requested.
    match cfg.trial {
        crate::dock::ResidentTrial::Standard => (),
        crate::dock::ResidentTrial::Ordered if cfg.ragged_mc => {
            key = key.str("pair_gradient_policy", crate::dock::RAGGED_ORDERED_MAPPING)
        }
        crate::dock::ResidentTrial::Ordered | crate::dock::ResidentTrial::StagedOpt00 => {
            key = key.str("pair_gradient_policy", &cfg.trial.mapping())
        }
        crate::dock::ResidentTrial::Opt01 { .. } => {
            key = key.str("opt01_trial", &cfg.trial.mapping())
        }
    }
    if let Some(limit) = cfg.resident_streams {
        key = key.u64("resident_streams", limit as u64);
    }
    if let Some(limit) = cfg.verify_overlap {
        key = key.u64("verify_overlap", limit as u64);
        if cfg.overlap_receptor_limit > 1 {
            key = key.u64(
                "verify_overlap_receptors",
                cfg.overlap_receptor_limit as u64,
            );
        }
    }
    if cfg.refill_before_observe {
        key = key.u64("refill_before_observe", 1);
    }
    if cfg.dynamic_slots || cfg.reuse_workspaces {
        key = key
            .u64("dynamic_slots", cfg.dynamic_slots.into())
            .u64("reuse_workspaces", cfg.reuse_workspaces.into());
    }
    if cfg.db_requested {
        key = key
            .str("result_schema", "screen-db-v1")
            .u64("store_modes", cfg.store_modes.unwrap_or(0) as u64);
        if let Some(window) = cfg.store_energy_window {
            key = key.u64("store_energy_window", window.to_bits());
        }
    }
    if cfg.canonical_results {
        key = key.str("result_schema", journal::CANONICAL_SCHEMA);
    }
    if let Some(selection) = cfg.refine_selection {
        key = key.u64("refine_top_k", selection.top_k as u64).u64(
            "refine_rmsd_cutoff",
            selection.rmsd_cutoff_angstrom.to_bits(),
        );
    }
    if cfg.init_sampler != crate::dock::InitSamplerKind::Random {
        key = key.str("init_sampler", cfg.init_sampler.as_str());
    }
    if cfg.pose_ranking.is_empirical() {
        key = key
            .str("pose_ranking", cfg.pose_ranking.as_str())
            .str("empirical_reporting", crate::dock::EMPIRICAL_REPORT_POLICY)
            .str(
                "empirical_selection",
                cfg.pose_ranking
                    .selection_policy(cfg.pose_ranking_pre_rmsd, cfg.pb_clash_polish),
            );
        if let Some(pool) = cfg.pose_ranking_pool {
            key = key.u64("pose_ranking_pool", pool as u64);
        }
        if let Some(pre_rmsd) = cfg.pose_ranking_pre_rmsd {
            key = key.u64("pose_ranking_pre_rmsd", pre_rmsd.to_bits());
        }
        if cfg.pb_clash_polish {
            key = key.u64("pb_clash_polish", 1);
        }
        if cfg.dump_empirical_pool {
            key = key.u64("dump_empirical_pool", 1);
        }
        if let Some(top_k) = cfg.empirical_refine_top_k {
            key = key.u64("empirical_refine_top_k", top_k as u64);
        }
        if let Some(evals) = cfg.empirical_refine_evals {
            key = key.u64("empirical_refine_evals", evals as u64);
        }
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
/// With `pin`, a packed task also keeps the identities of the receptor and box
/// bytes read here. Pins never enter the key.
fn fold_task(
    mut key: CacheKeyBuilder,
    cache: &mut PreparedCache,
    task: &mut TaskDef,
    pin: bool,
) -> Result<CacheKeyBuilder, (u8, String)> {
    let mut receptor = None;
    let cap = if pin { MAX_MANIFEST_BYTES } else { u64::MAX };
    let mut companion = None;
    let (identity, box_file) = inputs(task, cap, |path| {
        let input = cached_prepared(cache, path, cap)?;
        if path == task.dock.receptor_path {
            receptor = input.pins;
            companion = input.companion;
        }
        Ok(input.digest)
    })
    .map_err(exec_err)?;
    task.input_identity = Some(identity);
    // A file that could not be read leaves the whole task unpinned.
    task.pins = receptor
        .filter(|_| pin && task.packed.is_some())
        .and_then(|receptor| match task.dock.box_spec {
            BoxSpec::JsonFile(_) => box_file.map(|pin| InputPins {
                receptor,
                box_file: Some(pin),
            }),
            BoxSpec::Explicit { .. } => Some(InputPins {
                receptor,
                box_file: None,
            }),
        });
    task.receptor_companion = companion.filter(|_| task.pins.is_some());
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
    }
    | crate::dock::AutoBudgetPolicy::CudaResidentDofV2 {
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
        database: cfg.db_requested,
        empirical_pool: cfg.dump_empirical_pool,
    }
}

/// For an all-packed library the prepared paths are exclusively receptors.
/// Only an explicit overlap request can raise the default one-path bound.
fn restrict_pins(tasks: &mut [TaskDef], all_packed: bool, cache: &PreparedCache, limit: usize) {
    if !all_packed || !(1..=limit).contains(&cache.len()) {
        for task in tasks {
            task.pins = None;
            task.receptor_companion = None;
        }
    }
}

pub(super) fn plan(cfg: &ScreenArgs, tasks: &mut [TaskDef]) -> Result<journal::Plan, (u8, String)> {
    plan_with(cfg, tasks, cfg.use_pinned_inputs())
}

pub(super) fn plan_with(
    cfg: &ScreenArgs,
    tasks: &mut [TaskDef],
    pin: bool,
) -> Result<journal::Plan, (u8, String)> {
    let (mut key, build, kernel) = request_header(cfg, tasks.len())?;
    let mut cache = BTreeMap::new();
    for task in tasks.iter_mut() {
        key = fold_task(key, &mut cache, task, pin)?;
    }
    let all_packed = tasks.iter().all(|task| task.packed.is_some());
    restrict_pins(tasks, all_packed, &cache, cfg.overlap_receptor_limit);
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
    plan_shard_with(cfg, text, base, total, cfg.use_pinned_inputs())
}

pub(super) fn plan_shard_with(
    cfg: &ScreenArgs,
    text: &str,
    base: &Path,
    total: usize,
    pin: bool,
) -> Result<(journal::Plan, Vec<TaskDef>), (u8, String)> {
    let (key, build, kernel) = request_header(cfg, total)?;
    let mut owned = fd_optim::slurm_shard::shard_indices(total, cfg.shard_count, cfg.shard_index)
        .map_err(|e| usage_err(e.to_string()))?
        .peekable();
    let (mut key, mut cache, mut kept) = (Some(key), BTreeMap::new(), Vec::new());
    let mut parse = task_parser(base, cfg);
    let mut all_packed = true;
    stream_tasks(text, &cfg.manifest, |index, entry| {
        let mut task = parse(index, entry)?;
        let folded = fold_task(key.take().expect("key"), &mut cache, &mut task, pin)?;
        all_packed &= task.packed.is_some();
        key = Some(folded);
        if owned.peek() == Some(&task.ordinal) {
            owned.next();
            kept.push(task);
        }
        Ok(())
    })?;
    // Overlap is not available to shard plans.
    restrict_pins(&mut kept, all_packed, &cache, 1);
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
    // Only canonical rows need history. Avoid contending with publication
    // for an empty result; actual journal operations still take the lock.
    if !cfg.canonical_results {
        return Ok(Vec::new());
    }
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

pub(super) fn observe<'a>(
    cfg: &ScreenArgs,
    rows: impl Iterator<Item = (&'a TaskDef, usize)>,
) -> Result<(), (u8, String)> {
    let Some(shared) = &cfg.journal else {
        return Ok(());
    };
    let mut journal = lock(shared)?;
    let rows = rows.map(|(def, evaluations)| {
        (
            def.ordinal,
            def.id.as_str(),
            def.journal_attempt,
            journal::Work {
                search_evaluations: evaluations,
                search_complete: true,
                refinement_evaluations: 0,
                refinement_complete: false,
            },
        )
    });
    if cfg.db_requested {
        return cfg
            .recovery_profile
            .measure("db_observe_group", || journal.observe_group(rows))
            .map_err(exec_err);
    }
    for (ordinal, id, attempt, work) in rows {
        journal
            .observe(ordinal, id, attempt, work)
            .map_err(exec_err)?;
    }
    Ok(())
}

fn terminal_record(
    cfg: &ScreenArgs,
    journal: &journal::Journal,
    def: &TaskDef,
    row: &mut TaskRecord,
    device: Option<i32>,
) -> Result<(String, journal::Work), (u8, String)> {
    row.attempts = def.journal_attempt;
    let work = journal::Work {
        search_evaluations: row.total_evaluations,
        search_complete: row.evaluations_complete,
        refinement_evaluations: row.direct_refine_evaluations,
        refinement_complete: true,
    };
    let sizes = if journal.is_canonical() {
        seal_canonical(cfg, journal, def, row, work)?
    } else {
        None
    };
    Ok((encode(row, device, sizes.as_ref()), work))
}

fn seal_db<'a>(
    cfg: &ScreenArgs,
    rows: impl Iterator<Item = (&'a str, &'a mut String)>,
) -> Result<(), (u8, String)> {
    result_db::seal_group(
        cfg.result_db
            .as_ref()
            .ok_or_else(|| exec_err("missing result database"))?,
        rows,
        &cfg.recovery_profile,
    )
    .map_err(exec_err)
}

pub(super) fn commit_ready_db(
    cfg: &ScreenArgs,
    tasks: TaskView<'_>,
    ready: &mut [WriteAck],
) -> Result<(), (u8, String)> {
    let mut journal = lock(
        cfg.journal
            .as_ref()
            .ok_or_else(|| exec_err("missing database journal"))?,
    )?;
    let mut frames = Vec::with_capacity(ready.len());
    for ack in ready.iter_mut() {
        let def = &tasks[ack.attempt.id.0 as usize];
        if journal.terminal(def.ordinal).is_some() || ack.record.id != def.id {
            return Err(exec_err("unexpected database output acknowledgement"));
        }
        let (record, work) =
            terminal_record(cfg, &journal, def, &mut ack.record, journal_device(cfg))?;
        frames.push((def, record, work));
    }
    seal_db(
        cfg,
        frames
            .iter_mut()
            .zip(ready.iter())
            .filter_map(|((def, record, _), ack)| {
                ack.record
                    .has_artifacts()
                    .then_some((def.id.as_str(), record))
            }),
    )?;
    journal
        .commit_db_group(frames.iter().map(|(def, record, work)| {
            (
                def.ordinal,
                def.id.as_str(),
                def.journal_attempt,
                record.as_str(),
                *work,
            )
        }))
        .map_err(exec_err)?;
    drop(journal);
    for ack in ready {
        record_progress(cfg, &ack.record);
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
            let (mut record, work) = terminal_record(cfg, &journal, def, &mut row, device)?;
            if cfg.db_requested && row.has_artifacts() {
                seal_db(cfg, std::iter::once((row.id.as_str(), &mut record)))?;
            }
            journal
                .commit(def.ordinal, &def.id, def.journal_attempt, &record, work)
                .map_err(exec_err)?;
        }
    }
    record_progress(cfg, &row);
    Ok(row)
}

fn record_progress(cfg: &ScreenArgs, row: &TaskRecord) {
    if let Some(progress) = &cfg.progress {
        if let Ok(mut p) = progress.lock() {
            p.record(row);
        }
    }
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
    let Json::Array(items) = value else {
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
    let record = terminal.record()?;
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
        decode_sizes(&record)?,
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
    if cfg.db_requested {
        let result = journal.recover_with(journal.db_publisher())?;
        if result.is_some() {
            journal.db_cleanup()?;
        }
        return Ok(result);
    }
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
    // Additive: written only when the empirical stage ran.
    if row.empirical_evaluations > 0 || row.empirical_ms > 0.0 {
        record.pop();
        record.push_str(&format!(
            ",\"empirical_evaluations\":{},\"empirical_ms\":{}}}",
            row.empirical_evaluations,
            finite(row.empirical_ms)
        ));
    }
    if let Some(sizes) = sizes {
        record.pop();
        record.push_str(&format!(",\"canonical_inputs\":{}}}", encode_sizes(sizes)));
    }
    record
}

pub(super) fn decode(terminal: &journal::Terminal) -> Result<(TaskRecord, Option<i32>), String> {
    let obj = terminal.record()?;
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
            empirical_evaluations: match obj.get("empirical_evaluations") {
                Ok(_) => obj.usize("empirical_evaluations")?,
                Err(_) => 0,
            },
            cache,
            ligand_atoms: opt_usize("ligand_atoms")?,
            torsions: opt_usize("torsions")?,
            ligand_bucket: obj.string("ligand_bucket")?.to_owned(),
            prepare_ms: float("prepare_ms")?,
            grid_build_ms: float("grid_build_ms")?,
            search_ms: float("search_ms")?,
            write_ms: float("write_ms")?,
            refine_direct_ms: float("refine_direct_ms")?,
            empirical_ms: match obj.get("empirical_ms") {
                Ok(_) => float("empirical_ms")?,
                Err(_) => 0.0,
            },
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

    fn prepared_digest(
        path: &str,
        cached: &mut Option<(Digest256, String)>,
    ) -> Result<Digest256, String> {
        let companion = Companion::Parsed(cached);
        prepared_identity(path, companion, None, u64::MAX).map(|(digest, _)| digest)
    }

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
        let mut cached = None;
        let original = prepared_digest(path, &mut cached).unwrap();
        assert!(cached.is_some());
        assert_eq!(original, prepared_digest(path, &mut cached).unwrap());
        let mut changed = fs::read(&companion).unwrap();
        changed.extend_from_slice(b"REMARK changed input bytes\n");
        fs::write(&companion, changed).unwrap();
        assert_ne!(original, prepared_digest(path, &mut cached).unwrap());
        // Same manifest bytes, different parent: a cached relative companion
        // name must still resolve against the current manifest's directory.
        let other = fixture.join("ligand.fdmol");
        let other = other.to_str().unwrap();
        let uncached = prepared_digest(other, &mut None).unwrap();
        assert_ne!(original, uncached);
        assert_eq!(uncached, prepared_digest(other, &mut cached).unwrap());
        fs::remove_file(companion).unwrap();
        assert_ne!(original, prepared_digest(path, &mut cached).unwrap());
        fs::write(&manifest, "invalid").unwrap();
        assert_eq!(
            prepared_digest(path, &mut cached).unwrap(),
            prepared_digest(path, &mut None).unwrap()
        );
        assert!(cached.is_none());
        fs::remove_dir_all(root).unwrap();
    }
}
