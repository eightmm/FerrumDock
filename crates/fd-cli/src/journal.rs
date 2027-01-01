//! Coordinator for task commits and recoverable batch publication.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use fd_optim::cache::{sha256, sha256_reader, Digest256};
use fd_optim::slurm_shard::{merge_shards, ShardOutput, ShardRow};

use super::{json_escape, parse_json, valid_task_id, Json, MAX_TASKS, TASK_ARTIFACTS};

const JOURNAL: &str = "journal.jsonl";
const PRIVATE: &str = ".screen-journal";
const SCHEMA: &str = "fd-screen-journal-v1";
const ZERO: Digest256 = Digest256::from_bytes([0; 32]);
const LIMIT: u64 = 1024 * 1024;
const BATCH_FILES: [&str; 2] = ["batch_summary.tsv", "batch_manifest.json"];
/// Header marker of a journal whose terminal tasks also seal one single-task
/// `fd-result-v1` dataset. Legacy headers omit it, so their bytes are unchanged.
pub(super) const CANONICAL_SCHEMA: &str = "fd-result-v1";
/// Fixed relative layout of that dataset inside a task directory
/// (`result_dataset::screen::TASK_DATASET_DIR`).
const CANONICAL_FILES: [&str; 5] = [
    "canonical/manifest.json",
    "canonical/chunks/000000/molecules.parquet",
    "canonical/chunks/000000/conformers.parquet",
    "canonical/chunks/000000/tasks.parquet",
    "canonical/chunks/000000/poses.parquet",
];
const CANONICAL_DIRS: [&str; 3] = ["canonical", "canonical/chunks", "canonical/chunks/000000"];
const COMPLETED_CANONICAL: [&str; 9] = [
    "manifest.json",
    "poses.pdbqt",
    "poses.sdf",
    "scores.tsv",
    CANONICAL_FILES[0],
    CANONICAL_FILES[1],
    CANONICAL_FILES[2],
    CANONICAL_FILES[3],
    CANONICAL_FILES[4],
];
const NO_POSE_CANONICAL: [&str; 7] = [
    "manifest.json",
    "scores.tsv",
    CANONICAL_FILES[0],
    CANONICAL_FILES[1],
    CANONICAL_FILES[2],
    CANONICAL_FILES[3],
    CANONICAL_FILES[4],
];

type Result<T> = std::result::Result<T, String>;

// A spawned child can retain another test's flock until exec closes inherited descriptors.
#[cfg(all(test, target_os = "linux"))]
pub(super) static JOURNAL_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
thread_local! {
    pub(super) static FAIL_AT: std::cell::Cell<Option<&'static str>> = const {
        std::cell::Cell::new(None)
    };
}

pub(super) fn boundary(_name: &str) -> Result<()> {
    #[cfg(all(test, target_os = "linux"))]
    if std::env::var_os("FD_TEST_SCREEN_JOURNAL_CRASH").is_some_and(|point| point == _name) {
        std::process::exit(91);
    }
    #[cfg(test)]
    if FAIL_AT.with(|point| point.get() == Some(_name)) {
        FAIL_AT.with(|point| point.set(None));
        return Err(format!("interrupted at {_name}"));
    }
    Ok(())
}

fn fs_error(path: &Path, e: impl std::fmt::Display) -> String {
    format!("{}: {e}", path.display())
}

#[cfg(target_os = "linux")]
fn open_regular(path: &Path, options: &mut OpenOptions) -> io::Result<File> {
    use rustix::fs::OFlags;
    use std::os::unix::fs::OpenOptionsExt;
    let file = options
        .custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected a regular file",
        ));
    }
    Ok(file)
}

#[cfg(not(target_os = "linux"))]
fn open_regular(path: &Path, options: &mut OpenOptions) -> io::Result<File> {
    options.open(path)
}

pub(super) fn exists(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(fs_error(path, e)),
    }
}

pub(super) fn is_journal_root(root: &Path) -> Result<bool> {
    Ok(exists(&root.join(JOURNAL))? || exists(&root.join(PRIVATE))?)
}

/// Whether `root` holds a journal log. A private directory alone (an
/// interrupted header publication) carries no committed run.
pub(super) fn has_journal_log(root: &Path) -> Result<bool> {
    exists(&root.join(JOURNAL))
}

pub(super) fn read_input(path: &Path, cap: u64) -> Result<Option<Vec<u8>>> {
    let file = match open_regular(path, OpenOptions::new().read(true)) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(fs_error(path, e)),
    };
    let mut bytes = Vec::new();
    file.take(cap + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| fs_error(path, e))?;
    if bytes.len() as u64 > cap {
        return Err(fs_error(path, format!("exceeds the {cap}-byte limit")));
    }
    Ok(Some(bytes))
}

pub(super) fn regular_digest(path: &Path) -> Result<Digest256> {
    hash_file(path, false)
}

/// Digest and length of one regular file, both from the same single read, which
/// requests at most `cap + 1` bytes and fails if the file is longer than `cap`.
pub(super) fn regular_identity(path: &Path, cap: u64) -> Result<(Digest256, u64)> {
    let file = open_regular(path, OpenOptions::new().read(true)).map_err(|e| fs_error(path, e))?;
    let mut counted = CountingReader {
        inner: file.take(cap.saturating_add(1)),
        len: 0,
    };
    let digest = sha256_reader(&mut counted).map_err(|e| fs_error(path, e))?;
    if counted.len > cap {
        return Err(fs_error(path, format!("exceeds the {cap}-byte limit")));
    }
    Ok((digest, counted.len))
}

struct CountingReader<R> {
    inner: R,
    len: u64,
}

impl<R: Read> Read for CountingReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let count = self.inner.read(buffer)?;
        self.len += count as u64;
        Ok(count)
    }
}

fn hash_file(path: &Path, sync: bool) -> Result<Digest256> {
    let file = open_regular(path, OpenOptions::new().read(true)).map_err(|e| fs_error(path, e))?;
    if sync {
        file.sync_all().map_err(|e| fs_error(path, e))?;
    }
    sha256_reader(file).map_err(|e| fs_error(path, e))
}

fn require_dir(path: &Path) -> Result<()> {
    let meta = fs::symlink_metadata(path).map_err(|e| fs_error(path, e))?;
    if !meta.is_dir() {
        return Err(fs_error(path, "expected a real directory"));
    }
    Ok(())
}

fn sync_dir(path: &Path) -> Result<()> {
    File::open(path)
        .and_then(|file| file.sync_all())
        .map_err(|e| fs_error(path, e))
}

fn ensure_dir(path: &Path) -> Result<()> {
    match fs::create_dir(path) {
        Ok(()) => sync_dir(path.parent().expect("journal child directory")),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => require_dir(path),
        Err(e) => Err(fs_error(path, e)),
    }
}

fn write_new(path: &Path, content: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| fs_error(path, e))?;
    file.write_all(content)
        .and_then(|()| file.sync_all())
        .map_err(|e| fs_error(path, e))
}

fn nonce() -> String {
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{}-{time}", std::process::id())
}

fn rename_new(from: &Path, to: &Path) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        use rustix::fs::{renameat_with, RenameFlags, CWD};
        renameat_with(CWD, from, CWD, to, RenameFlags::NOREPLACE).map_err(|e| fs_error(to, e))?;
        sync_dir(to.parent().expect("publication destination"))?;
        sync_dir(from.parent().expect("publication source"))
    }
    #[cfg(not(target_os = "linux"))]
    Err(format!(
        "journal directory publication requires Linux: {} -> {}",
        from.display(),
        to.display()
    ))
}

fn lock(root: &Path, exclusive: bool) -> Result<File> {
    #[cfg(target_os = "linux")]
    {
        use rustix::fs::{flock, FlockOperation};
        require_dir(root)?;
        let file = File::open(root).map_err(|e| fs_error(root, e))?;
        let mode = if exclusive {
            FlockOperation::NonBlockingLockExclusive
        } else {
            FlockOperation::NonBlockingLockShared
        };
        flock(&file, mode).map_err(|e| fs_error(root, format!("cannot lock journal root: {e}")))?;
        Ok(file)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = exclusive;
        Err(fs_error(root, "screen journal requires Linux"))
    }
}

pub(super) fn lock_legacy(root: &Path) -> Result<Option<File>> {
    #[cfg(target_os = "linux")]
    {
        fs::create_dir_all(root).map_err(|e| fs_error(root, e))?;
        let canonical = fs::canonicalize(root).map_err(|e| fs_error(root, e))?;
        lock(&canonical, true).map(Some)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = root;
        Ok(None)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Plan {
    pub digest: Digest256,
    pub build: Digest256,
    pub kernel: Option<Digest256>,
    pub total: usize,
    pub index: usize,
    pub count: usize,
    pub canonical: bool,
    pub database: bool,
    pub empirical_pool: bool,
}

impl Plan {
    fn owns(&self, ordinal: usize) -> bool {
        ordinal < self.total && ordinal % self.count == self.index
    }

    fn len(&self) -> usize {
        (self.index..self.total).step_by(self.count).len()
    }

    fn encode(&self) -> String {
        format!(
            r#"{{"kind":"header","schema":"{SCHEMA}","run_id":"{}","request_sha256":"{}","build_sha256":"{}","kernel_sha256":{},"tasks":{},"shard_index":{},"shard_count":{}{}{}}}"#,
            nonce(),
            self.digest,
            self.build,
            self.kernel
                .map_or_else(|| "null".into(), |digest| json_escape(&digest.to_string())),
            self.total,
            self.index,
            self.count,
            if self.empirical_pool {
                r#","empirical_pool":true"#
            } else {
                ""
            },
            if self.database {
                r#","result_schema":"screen-db-v1""#.to_owned()
            } else if self.canonical {
                format!(r#","result_schema":"{CANONICAL_SCHEMA}""#)
            } else {
                String::new()
            }
        )
    }

    fn decode(event: &Object) -> Result<Self> {
        if event.string("schema")? != SCHEMA || event.string("kind")? != "header" {
            return Err("invalid screen journal header".into());
        }
        let plan = Self {
            digest: event.digest("request_sha256")?,
            build: event.digest("build_sha256")?,
            kernel: match event.get("kernel_sha256")? {
                Json::Null => None,
                _ => Some(event.digest("kernel_sha256")?),
            },
            total: event.usize("tasks")?,
            index: event.usize("shard_index")?,
            count: event.usize("shard_count")?,
            empirical_pool: match event.optional("empirical_pool") {
                None => false,
                Some(Json::Bool(true)) => true,
                Some(_) => return Err("invalid journal empirical pool flag".into()),
            },
            database: matches!(event.optional("result_schema"),Some(Json::String(schema)) if schema=="screen-db-v1"),
            canonical: match event.optional("result_schema") {
                Some(Json::String(schema)) if schema == "screen-db-v1" => false,
                None => false,
                Some(Json::String(schema)) if schema == CANONICAL_SCHEMA => true,
                Some(_) => return Err("unsupported journal result schema".into()),
            },
        };
        if plan.total == 0
            || plan.total > MAX_TASKS
            || plan.count == 0
            || plan.count > MAX_TASKS
            || plan.index >= plan.count
        {
            return Err("invalid journal shard plan".into());
        }
        Ok(plan)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Work {
    pub search_evaluations: usize,
    pub search_complete: bool,
    pub refinement_evaluations: usize,
    pub refinement_complete: bool,
}

impl Work {
    fn encode(self) -> String {
        format!(
            r#"{{"search_evaluations":{},"search_complete":{},"refinement_evaluations":{},"refinement_complete":{}}}"#,
            self.search_evaluations,
            self.search_complete,
            self.refinement_evaluations,
            self.refinement_complete
        )
    }

    fn decode(obj: &Object) -> Result<Self> {
        Ok(Self {
            search_evaluations: obj.usize("search_evaluations")?,
            search_complete: obj.boolean("search_complete")?,
            refinement_evaluations: obj.usize("refinement_evaluations")?,
            refinement_complete: obj.boolean("refinement_complete")?,
        })
    }

    /// Evaluations the attempt is known to have spent: only when both the
    /// search and refinement counters are complete. Anything else is unknown,
    /// never zero.
    pub(super) fn spent(self) -> Option<u64> {
        (self.search_complete && self.refinement_complete)
            .then(|| {
                (self.search_evaluations as u64).checked_add(self.refinement_evaluations as u64)
            })
            .flatten()
    }

    fn follows(self, previous: Self) -> bool {
        self.search_evaluations >= previous.search_evaluations
            && (!previous.search_complete
                || (self.search_complete && self.search_evaluations == previous.search_evaluations))
            && self.refinement_evaluations >= previous.refinement_evaluations
            && (!previous.refinement_complete
                || (self.refinement_complete
                    && self.refinement_evaluations == previous.refinement_evaluations))
    }
}

#[derive(Clone)]
struct Artifact {
    name: String,
    digest: Digest256,
}

impl Artifact {
    fn encode(&self) -> String {
        format!(
            r#"{{"name":{},"sha256":"{}"}}"#,
            json_escape(&self.name),
            self.digest
        )
    }

    /// Every directory above a nested artifact must be a real directory; the
    /// leaf's no-follow open does not cover them.
    fn require_parents(dir: &Path, name: &str) -> Result<()> {
        let mut parent = dir.to_path_buf();
        let mut parts = name.split('/').peekable();
        while let Some(part) = parts.next() {
            if parts.peek().is_none() {
                break;
            }
            parent.push(part);
            require_dir(&parent)?;
        }
        Ok(())
    }

    fn collect(dir: &Path, names: &[&str], sync: bool) -> Result<Vec<Self>> {
        require_dir(dir)?;
        let files = names
            .iter()
            .map(|name| {
                Self::require_parents(dir, name)?;
                let digest = hash_file(&dir.join(name), sync)?;
                Ok(Self {
                    name: (*name).to_owned(),
                    digest,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if sync {
            for sub in CANONICAL_DIRS.iter().rev() {
                if names
                    .iter()
                    .any(|name| name.starts_with(&format!("{sub}/")))
                {
                    sync_dir(&dir.join(sub))?;
                }
            }
            sync_dir(dir)?;
        }
        Ok(files)
    }

    fn verify(&self, dir: &Path) -> Result<()> {
        Self::require_parents(dir, &self.name)?;
        let path = dir.join(&self.name);
        if hash_file(&path, false)? != self.digest {
            return Err(fs_error(&path, "artifact SHA-256 mismatch"));
        }
        Ok(())
    }

    fn encode_list(files: &[Self]) -> String {
        files.iter().map(Self::encode).collect::<Vec<_>>().join(",")
    }

    fn decode_list(event: &Object, names: &[&str]) -> Result<Vec<Self>> {
        let array = event.array("artifacts")?;
        if array.len() != names.len() {
            return Err("wrong number of journal artifacts".into());
        }
        names
            .iter()
            .zip(array)
            .map(|(name, item)| {
                let obj = Object::from_json(item.clone())?;
                if obj.string("name")? != *name {
                    return Err("unexpected journal artifact name".into());
                }
                Ok(Self {
                    name: (*name).to_owned(),
                    digest: obj.digest("sha256")?,
                })
            })
            .collect()
    }
}

#[derive(Clone)]
pub(super) struct Terminal {
    pub ordinal: usize,
    pub id: String,
    pub attempt: usize,
    record: TerminalRecord,
    completed: bool,
    seal_digest: Digest256,
    artifacts: Vec<Artifact>,
}

#[derive(Clone)]
enum TerminalRecord {
    Parsed(Object),
    // Recovery needs the exact event bytes, not a reserialization.
    Database(Box<str>),
    // The live invocation already owns its task record; the journal owns
    // the durable copy. Do not retain a second in-memory copy of the JSON.
    AppendedDatabase,
}

#[derive(Clone, Copy)]
enum Origin {
    Replay,
    Append,
}

impl Terminal {
    pub(super) fn record(&self) -> Result<Cow<'_, Object>> {
        match &self.record {
            TerminalRecord::Parsed(record) => Ok(Cow::Borrowed(record)),
            TerminalRecord::Database(raw) => {
                Ok(Cow::Owned(Object::parse(raw)?.take_object("record")?))
            }
            TerminalRecord::AppendedDatabase => {
                Err("live database terminal record is only readable after journal replay".into())
            }
        }
    }

    fn names(record: &Object, plan: &Plan) -> Result<Cow<'static, [&'static str]>> {
        let names: &'static [&str] =
            match (record.string("status")?, record.string("failure_kind")?) {
                ("completed", "") if plan.canonical => &COMPLETED_CANONICAL,
                ("completed", "") => &TASK_ARTIFACTS,
                ("failed", "no_valid_pose") if plan.canonical => &NO_POSE_CANONICAL,
                ("failed", "no_valid_pose") => &["manifest.json", "scores.tsv"],
                ("failed", kind) | ("cancelled", kind @ "cancelled") if !kind.is_empty() => {
                    if plan.canonical {
                        &CANONICAL_FILES
                    } else {
                        &[]
                    }
                }
                _ => return Err("invalid journal terminal task status".into()),
            };
        if plan.database && !names.is_empty() {
            record.usize("db_offset")?;
            record.usize("db_length")?;
            record.digest("db_sha256")?;
            return Ok(Cow::Borrowed(&[]));
        }
        // A failed/no-pose terminal has no completed empirical ranking.
        let mut artifacts = Cow::Borrowed(names);
        if plan.empirical_pool && record.string("status")? == "completed" {
            artifacts.to_mut().push("empirical_pool.json");
        }
        Ok(artifacts)
    }

    fn verify(&self, path: &Path) -> Result<()> {
        if self.artifacts.is_empty() {
            if exists(path)? {
                return Err(fs_error(
                    path,
                    "unexpected artifact directory for terminal failure",
                ));
            }
        } else {
            require_dir(path)?;
            for file in &self.artifacts {
                file.verify(path)?;
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Entry {
    id: String,
    attempts: Vec<Option<Work>>,
    sealed: Option<Terminal>,
    committed: bool,
}

struct Finalized {
    stage: String,
    artifacts: Vec<Artifact>,
    failed: usize,
    /// SHA-256 of the staged canonical dataset's `manifest.json`, committed
    /// before the dataset is renamed into place.
    dataset: Option<Digest256>,
}

struct State {
    plan: Plan,
    run_id: String,
    entries: BTreeMap<usize, Entry>,
    finalized: Option<Finalized>,
}

impl State {
    fn new(header: &Object) -> Result<Self> {
        let run_id = header.string("run_id")?.to_owned();
        if !valid_task_id(&run_id) {
            return Err("invalid journal run_id".into());
        }
        Ok(Self {
            plan: Plan::decode(header)?,
            run_id,
            entries: BTreeMap::new(),
            finalized: None,
        })
    }

    fn apply(&mut self, raw: &str, event_digest: Digest256, origin: Origin) -> Result<()> {
        let mut event = Object::parse(raw)?;
        if self.finalized.is_some() {
            return Err("event follows finalized journal".into());
        }
        let kind = event.string("kind")?;
        if kind == "finalized" {
            let stage = event.string("stage")?.to_owned();
            if !stage.starts_with("batch-") || !valid_task_id(&stage) {
                return Err("invalid journal batch staging path".into());
            }
            let failed = event.usize("failed")?;
            let mut expected_failed = 0;
            for entry in self.entries.values() {
                let terminal = entry
                    .sealed
                    .as_ref()
                    .filter(|_| entry.committed)
                    .ok_or_else(|| "finalized journal has uncommitted tasks".to_owned())?;
                expected_failed += usize::from(!terminal.completed);
            }
            if self.entries.len() != self.plan.len() || expected_failed != failed {
                return Err("finalized journal task totals disagree with the shard plan".into());
            }
            let dataset = match event.optional("dataset_sha256") {
                None => None,
                Some(_) => Some(event.digest("dataset_sha256")?),
            };
            if dataset.is_some() != (self.plan.canonical || self.plan.database) {
                return Err(
                    "finalized journal dataset commitment disagrees with its schema".into(),
                );
            }
            self.finalized = Some(Finalized {
                stage,
                failed,
                artifacts: Artifact::decode_list(&event, &BATCH_FILES)?,
                dataset,
            });
            return Ok(());
        }
        let ordinal = event.usize("ordinal")?;
        let attempt = event.usize("attempt")?;
        let id = event.string("task_id")?;
        if !self.plan.owns(ordinal) || !valid_task_id(id) {
            return Err("journal task lies outside its shard plan or has an invalid ID".into());
        }
        let entry = self.entries.entry(ordinal).or_insert_with(|| Entry {
            id: id.to_owned(),
            ..Entry::default()
        });
        if entry.id != id || attempt == 0 || entry.committed {
            return Err("journal task ID or terminal transition mismatch".into());
        }
        if kind == "intent" {
            if attempt != entry.attempts.len() + 1 {
                return Err("journal attempt sequence mismatch".into());
            }
            entry.attempts.push(None);
            entry.sealed = None;
            return Ok(());
        }
        if attempt != entry.attempts.len() {
            return Err("journal event has no matching attempt intent".into());
        }
        let observed = &mut entry.attempts[attempt - 1];
        let db_commit = self.plan.database && kind == "db_commit";
        match kind {
            _ if entry.sealed.is_none() && (db_commit || matches!(kind, "observed" | "sealed")) => {
                let terminal = kind != "observed";
                let work = Work::decode(&event.take_object("work")?)?;
                if observed.is_some_and(|previous| !work.follows(previous)) {
                    return Err("journal attempt work regressed".into());
                }
                *observed = Some(work);
                if terminal {
                    entry.committed = db_commit;
                    let record = event.take_object("record")?;
                    if record.string("task_id")? != entry.id {
                        return Err("journal terminal task ID disagrees with the attempt".into());
                    }
                    let names = Terminal::names(&record, &self.plan)?;
                    entry.sealed = Some(Terminal {
                        ordinal,
                        id: entry.id.clone(),
                        attempt,
                        completed: record.string("status")? == "completed",
                        record: match (db_commit, origin) {
                            (true, Origin::Replay) => TerminalRecord::Database(raw.into()),
                            (true, Origin::Append) => TerminalRecord::AppendedDatabase,
                            (false, _) => TerminalRecord::Parsed(record),
                        },
                        seal_digest: event_digest,
                        artifacts: Artifact::decode_list(&event, &names)?,
                    });
                }
            }
            "committed" => {
                let sealed = entry
                    .sealed
                    .as_ref()
                    .ok_or_else(|| "task commit has no seal".to_owned())?;
                if event.digest("seal_sha256")? != sealed.seal_digest {
                    return Err("task commit references the wrong seal digest".into());
                }
                entry.committed = true;
            }
            _ => return Err("invalid journal attempt transition".into()),
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(super) struct Object(Vec<(String, Json)>);

impl Object {
    pub(super) fn from_json(value: Json) -> Result<Self> {
        match value {
            Json::Object(fields) => Ok(Self(fields)),
            _ => Err("expected a journal JSON object".into()),
        }
    }

    fn parse(raw: &str) -> Result<Self> {
        Self::from_json(parse_json(raw)?)
    }

    pub(super) fn get(&self, key: &str) -> Result<&Json> {
        self.0
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, value)| value)
            .ok_or_else(|| format!("missing journal field {key}"))
    }

    pub(super) fn optional(&self, key: &str) -> Option<&Json> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub(super) fn string(&self, key: &str) -> Result<&str> {
        match self.get(key)? {
            Json::String(value) => Ok(value),
            _ => Err(format!("invalid journal string {key}")),
        }
    }

    pub(super) fn usize(&self, key: &str) -> Result<usize> {
        match self.get(key)? {
            Json::Uint(n) => usize::try_from(*n).map_err(|e| e.to_string()),
            _ => Err(format!("invalid journal integer {key}")),
        }
    }

    pub(super) fn boolean(&self, key: &str) -> Result<bool> {
        match self.get(key)? {
            Json::Bool(value) => Ok(*value),
            _ => Err(format!("invalid journal boolean {key}")),
        }
    }

    fn digest(&self, key: &str) -> Result<Digest256> {
        Digest256::from_hex(self.string(key)?)
            .ok_or_else(|| format!("invalid journal digest {key}"))
    }

    fn take_object(&mut self, key: &str) -> Result<Self> {
        let index = self
            .0
            .iter()
            .position(|(k, _)| k == key)
            .ok_or_else(|| format!("missing journal field {key}"))?;
        Self::from_json(self.0.remove(index).1)
    }

    fn array(&self, key: &str) -> Result<&[Json]> {
        match self.get(key)? {
            Json::Array(items) => Ok(items),
            _ => Err(format!("invalid journal array {key}")),
        }
    }
}

fn parse_event(line: &str, sequence: u64, previous: Digest256) -> Result<(&str, Digest256)> {
    let (_, raw) = line
        .split_once(",\"event\":")
        .ok_or_else(|| "malformed screen journal line".to_owned())?;
    let raw = raw
        .strip_suffix("}\n")
        .ok_or_else(|| "malformed screen journal terminator".to_owned())?;
    let (expected, digest) = frame(raw, sequence, previous);
    if line != expected {
        return Err(format!(
            "journal digest or sequence mismatch at event {sequence}"
        ));
    }
    Ok((raw, digest))
}

fn frame(event: &str, sequence: u64, previous: Digest256) -> (String, Digest256) {
    let digest = sha256(format!("{previous}:{sequence}:{event}").as_bytes());
    (
        format!(
            "{{\"previous_sha256\":\"{previous}\",\"sequence\":{sequence},\"sha256\":\"{digest}\",\"event\":{event}}}\n"
        ),
        digest,
    )
}

pub(super) struct Journal {
    pub(super) profile: super::RecoveryProfile,
    root: PathBuf,
    _lock: File,
    file: File,
    head: Digest256,
    sequence: u64,
    bytes: u64,
    state: State,
    broken: bool,
    /// The append or sync failure that set `broken`.
    cause: Option<String>,
    torn_tail: Option<Vec<u8>>,
}

impl Journal {
    fn load(root: &Path, lock: File, writable: bool) -> Result<Self> {
        let path = root.join(JOURNAL);
        let file =
            open_regular(&path, OpenOptions::new().read(true)).map_err(|e| fs_error(&path, e))?;
        let mut reader = BufReader::new(&file);
        let mut raw = Vec::new();
        let mut state = None::<State>;
        let mut sequence = 0;
        let mut head = ZERO;
        let mut bytes = 0_u64;
        let torn_tail = loop {
            raw.clear();
            let len = reader
                .by_ref()
                .take(LIMIT + 1)
                .read_until(b'\n', &mut raw)
                .map_err(|e| fs_error(&path, e))? as u64;
            if len == 0 {
                break None;
            }
            if len > LIMIT {
                return Err(fs_error(&path, "journal event exceeds size limit"));
            }
            if !raw.ends_with(b"\n") {
                if !writable || state.as_ref().is_some_and(|s| s.finalized.is_some()) {
                    return Err(fs_error(&path, "unexpected incomplete journal tail"));
                }
                break Some(raw);
            }
            let text = std::str::from_utf8(&raw).map_err(|e| fs_error(&path, e))?;
            let (event, digest) =
                parse_event(text, sequence, head).map_err(|e| fs_error(&path, e))?;
            if let Some(state) = &mut state {
                state
                    .apply(event, digest, Origin::Replay)
                    .map_err(|e| fs_error(&path, e))?;
            } else {
                let header = Object::parse(event).map_err(|e| fs_error(&path, e))?;
                state = Some(State::new(&header).map_err(|e| fs_error(&path, e))?);
            }
            bytes += len;
            sequence += 1;
            head = digest;
        };
        Ok(Self {
            root: root.to_owned(),
            _lock: lock,
            file,
            head,
            sequence,
            bytes,
            state: state.ok_or_else(|| fs_error(&path, "missing journal header"))?,
            broken: false,
            cause: None,
            profile: Default::default(),
            torn_tail,
        })
    }

    /// Read-only parent: never adopt files, recover a torn tail or publish.
    /// Stand in for a failed event sync.
    #[cfg(all(test, target_os = "linux"))]
    pub(super) fn poison(&mut self) {
        self.broken = true;
    }

    // Test only: read the committed payload back without releasing the
    // existing exclusion or giving the replay a writable handle.
    #[cfg(all(test, target_os = "linux"))]
    pub(super) fn replay_for_test(&self) -> Result<Self> {
        let lock = self._lock.try_clone().map_err(|e| e.to_string())?;
        let disk = Self::load(&self.root, lock, false)?;
        if (disk.head, disk.sequence, disk.bytes) != (self.head, self.sequence, self.bytes) {
            return Err("journal replay differs from the live prefix".into());
        }
        Ok(disk)
    }

    pub(super) fn retry_source(root: &Path, plan: &Plan) -> Result<Self> {
        let source = Self::load(root, lock(root, false)?, false)?;
        if !plan.database || plan.count != 1 || &source.state.plan != plan {
            return Err(fs_error(
                root,
                "retry requires the original executable, inputs and effective screen settings",
            ));
        }
        let digest = source
            .state
            .finalized
            .as_ref()
            .and_then(|f| f.dataset)
            .ok_or_else(|| fs_error(root, "retry requires a finalized result database"))?;
        source.verify_batch(true)?;
        if regular_digest(&root.join("results.parquet"))? != digest {
            return Err(fs_error(root, "retry database digest mismatch"));
        }
        Ok(source)
    }

    pub(super) fn retry_head(&self) -> Digest256 {
        self.head
    }

    pub(super) fn open(root: &Path, plan: &Plan, tasks: &[(usize, &str)]) -> Result<Self> {
        fs::create_dir_all(root).map_err(|e| fs_error(root, e))?;
        if let Some(parent) = root.parent().filter(|path| !path.as_os_str().is_empty()) {
            sync_dir(parent)?;
        }
        let lock = lock(root, true)?;
        let path = root.join(JOURNAL);
        let private = root.join(PRIVATE);
        if !exists(&path)? {
            for name in BATCH_FILES {
                if exists(&root.join(name))? {
                    return Err(fs_error(
                        &root.join(name),
                        "existing batch artifact has no journal",
                    ));
                }
            }
            for &(_, id) in tasks {
                if exists(&root.join("tasks").join(id))? {
                    return Err(fs_error(
                        &root.join("tasks").join(id),
                        "existing task directory has no journal",
                    ));
                }
            }
            ensure_dir(&private)?;
            let (line, _) = frame(&plan.encode(), 0, ZERO);
            let staged = private.join(format!("header-{}", nonce()));
            write_new(&staged, line.as_bytes())?;
            boundary("before_header")?;
            rename_new(&staged, &path)?;
            boundary("after_header")?;
        }
        let mut journal = Self::load(root, lock, true)?;
        if &journal.state.plan != plan {
            return Err(fs_error(
                &path,
                "screen resume request or shard digest mismatch",
            ));
        }
        require_dir(&private)?;
        if plan.database {
            if exists(&root.join("tasks"))? {
                return Err("database journal conflicts with tasks directory".into());
            }
        } else if journal.state.finalized.is_some() {
            require_dir(&root.join("tasks"))?;
        } else {
            ensure_dir(&root.join("tasks"))?;
        }
        for &(ordinal, id) in tasks {
            let entry = journal.state.entries.get(&ordinal);
            if entry.is_some_and(|entry| entry.id != id) {
                return Err(format!(
                    "journal ordinal {ordinal} does not match task {id}"
                ));
            }
            journal.verify_task(ordinal, id)?;
        }
        journal.verify_batch(false)?;
        if journal.state.finalized.is_some() {
            return Ok(journal);
        }
        journal.file = open_regular(&path, OpenOptions::new().read(true).write(true))
            .map_err(|e| fs_error(&path, e))?;
        if let Some(tail) = journal.torn_tail.take() {
            let archive = private.join(format!("torn-tail-{}", nonce()));
            write_new(&archive, &tail)?;
            sync_dir(&private)?;
            journal
                .file
                .set_len(journal.bytes)
                .and_then(|()| journal.file.sync_all())
                .map_err(|e| fs_error(&path, e))?;
        }
        journal
            .file
            .seek(SeekFrom::Start(journal.bytes))
            .map_err(|e| fs_error(&path, e))?;
        Ok(journal)
    }

    fn verify_task(&self, ordinal: usize, id: &str) -> Result<()> {
        let task_dir = self.task_dir(id);
        let public_exists = exists(&task_dir)?;
        let Some(entry) = self.state.entries.get(&ordinal) else {
            return if public_exists {
                Err(fs_error(
                    &task_dir,
                    "task artifact has no matching journal intent",
                ))
            } else {
                Ok(())
            };
        };
        let Some(sealed) = &entry.sealed else {
            return if public_exists {
                Err(fs_error(
                    &task_dir,
                    "task artifact has no matching journal seal",
                ))
            } else {
                Ok(())
            };
        };
        if entry.committed || sealed.artifacts.is_empty() {
            return sealed.verify(&task_dir);
        }
        let stage = self.stage_path(ordinal, sealed.attempt);
        let orphan = self.orphan_path(ordinal, sealed.attempt);
        let mut copies = Vec::new();
        for path in [&task_dir, &stage, &orphan] {
            if exists(path)? {
                copies.push(path);
            }
        }
        let [path] = copies.as_slice() else {
            return Err(fs_error(
                &task_dir,
                "uncommitted journal seal has missing or conflicting copies",
            ));
        };
        sealed.verify(path)
    }

    fn orphan_path(&self, ordinal: usize, attempt: usize) -> PathBuf {
        self.root
            .join(PRIVATE)
            .join(format!("orphan-{ordinal}-{attempt}"))
    }

    pub(super) fn terminal(&self, ordinal: usize) -> Option<&Terminal> {
        self.state
            .entries
            .get(&ordinal)
            .and_then(|entry| entry.sealed.as_ref().filter(|_| entry.committed))
    }

    /// Work of every journal attempt of a task, in attempt order; `None` where
    /// the attempt never observed any.
    pub(super) fn attempt_work(&self, ordinal: usize) -> Vec<Option<Work>> {
        self.state
            .entries
            .get(&ordinal)
            .map_or_else(Vec::new, |entry| entry.attempts.clone())
    }

    /// Work of the attempts that precede `attempt` (1-based).
    pub(super) fn prior_work(&self, ordinal: usize, attempt: usize) -> Result<Vec<Option<Work>>> {
        let all = self.attempt_work(ordinal);
        let prior = attempt
            .checked_sub(1)
            .filter(|n| *n <= all.len())
            .ok_or("journal has no record of the attempts before this one")?;
        Ok(all[..prior].to_vec())
    }

    pub(super) fn next_attempt(&self, ordinal: usize) -> usize {
        self.state
            .entries
            .get(&ordinal)
            .map_or(1, |entry| entry.attempts.len() + 1)
    }

    pub(super) fn stage_path(&self, ordinal: usize, attempt: usize) -> PathBuf {
        self.root
            .join(PRIVATE)
            .join(format!("task-{ordinal}-{attempt}"))
    }

    fn task_dir(&self, id: &str) -> PathBuf {
        self.root.join("tasks").join(id)
    }

    fn event(&mut self, kind: &str, raw: String) -> Result<()> {
        self.events(kind, std::iter::once(raw))
    }

    // The caller holds the journal lock for the entire group. Frames remain
    // individually replayable; no acknowledgement precedes the sync barrier.
    fn events(&mut self, kind: &str, frames: impl Iterator<Item = String>) -> Result<()> {
        if self.broken {
            return Err(self.poisoned());
        }
        self.broken = true;
        if let Err(error) = self.append_synced(kind, frames) {
            self.cause = Some(error.clone());
            return Err(error);
        }
        self.broken = false;
        Ok(())
    }

    /// Any later use of a broken journal repeats why it broke, so the root
    /// cause survives even when another caller reports first.
    fn poisoned(&self) -> String {
        let message = "screen journal failed before acknowledgement";
        match &self.cause {
            Some(cause) => format!("{message}: {cause}"),
            None => message.into(),
        }
    }

    fn append_synced(&mut self, kind: &str, frames: impl Iterator<Item = String>) -> Result<()> {
        for raw in frames {
            let (line, digest) = frame(&raw, self.sequence, self.head);
            if line.len() as u64 > LIMIT {
                return Err("screen journal event exceeds size limit".into());
            }
            self.state.apply(&raw, digest, Origin::Append)?;
            self.file
                .write_all(line.as_bytes())
                .map_err(|e| fs_error(&self.root.join(JOURNAL), e))?;
            self.bytes += line.len() as u64;
            self.sequence += 1;
            self.head = digest;
        }
        #[cfg(test)]
        if kind == "db_commit" {
            boundary("before_db_commit_sync")?;
        }
        #[cfg(test)]
        if kind == "intent" {
            boundary("before_intent_sync")?;
        }
        let stage = match kind {
            "intent" => "journal_intent_sync",
            "observed" => "journal_observe_sync",
            "db_commit" | "committed" => "journal_commit_sync",
            "sealed" => "journal_seal_sync",
            _ => "journal_other_sync",
        };
        self.profile
            .measure(stage, || self.file.sync_all())
            .map_err(|e| fs_error(&self.root.join(JOURNAL), e))
    }

    fn task_event(
        &mut self,
        kind: &str,
        ordinal: usize,
        id: &str,
        attempt: usize,
        fields: &str,
    ) -> Result<()> {
        self.event(kind, Self::task_frame(kind, ordinal, id, attempt, fields))
    }

    fn task_frame(kind: &str, ordinal: usize, id: &str, attempt: usize, fields: &str) -> String {
        format!(
            "{{\"kind\":\"{kind}\",\"ordinal\":{ordinal},\"task_id\":{},\"attempt\":{attempt}{fields}}}",
            json_escape(id)
        )
    }

    pub(super) fn intent(&mut self, ordinal: usize, id: &str, attempt: usize) -> Result<()> {
        if self.broken {
            return Err(self.poisoned());
        }
        if let Some(entry) = self.state.entries.get(&ordinal) {
            if entry.attempts.len() == attempt && !entry.committed {
                return Ok(());
            }
        }
        let public = self.task_dir(id);
        if exists(&public)? {
            self.verify_task(ordinal, id)?;
            let orphan = self.orphan_path(ordinal, attempt - 1);
            rename_new(&public, &orphan)?;
            boundary("after_quarantine")?;
        }
        boundary("before_intent")?;
        self.task_event("intent", ordinal, id, attempt, "")?;
        boundary("after_intent")
    }

    pub(super) fn observe_group<'a>(
        &mut self,
        rows: impl Iterator<Item = (usize, &'a str, usize, Work)>,
    ) -> Result<()> {
        let mut rows = rows.peekable();
        if rows.peek().is_none() {
            return Ok(());
        }
        boundary("before_observed")?;
        self.events("observed", rows.map(|(ordinal,id,attempt,work)|format!("{{\"kind\":\"observed\",\"ordinal\":{ordinal},\"task_id\":{},\"attempt\":{attempt},\"work\":{}}}",json_escape(id),work.encode())))?;
        boundary("after_observed")
    }

    pub(super) fn observe(
        &mut self,
        ordinal: usize,
        id: &str,
        attempt: usize,
        work: Work,
    ) -> Result<()> {
        self.observe_group(std::iter::once((ordinal, id, attempt, work)))?;
        if self.state.plan.database {
            // The single checkpoint file owns all DB payloads, including diagnostics.
            return Ok(());
        }
        // The writer gets a fresh attempt directory. Tasks retired before
        // output need no on-disk staging directory.
        let stage = self.stage_path(ordinal, attempt);
        fs::create_dir(&stage).map_err(|e| fs_error(&stage, e))?;
        sync_dir(&self.root.join(PRIVATE))
    }

    // Each frame can be recovered independently, even if the last frame is
    // torn. The caller must have synced every referenced checkpoint span.
    pub(super) fn commit_db_group<'a>(
        &mut self,
        rows: impl Iterator<Item = (usize, &'a str, usize, &'a str, Work)>,
    ) -> Result<()> {
        if !self.state.plan.database {
            return Err("expected database journal".into());
        }
        boundary("before_seal")?;
        self.events(
            "db_commit",
            rows.map(|(ordinal, id, attempt, record, work)| {
                Self::task_frame(
                    "db_commit",
                    ordinal,
                    id,
                    attempt,
                    &format!(
                        ",\"work\":{},\"record\":{record},\"artifacts\":[]",
                        work.encode()
                    ),
                )
            }),
        )?;
        boundary("after_commit")
    }

    pub(super) fn commit(
        &mut self,
        ordinal: usize,
        id: &str,
        attempt: usize,
        record: &str,
        work: Work,
    ) -> Result<()> {
        if self.state.plan.database {
            return self.commit_db_group(std::iter::once((ordinal, id, attempt, record, work)));
        }
        boundary("before_seal")?;
        let stage = self.stage_path(ordinal, attempt);
        let names = Terminal::names(&Object::parse(record)?, &self.state.plan)?;
        let artifacts = if names.is_empty() {
            Vec::new()
        } else {
            Artifact::collect(&stage, &names, true)?
        };
        let files = Artifact::encode_list(&artifacts);
        self.task_event(
            "sealed",
            ordinal,
            id,
            attempt,
            &format!(
                ",\"work\":{},\"record\":{record},\"artifacts\":[{files}]",
                work.encode()
            ),
        )?;
        let seal = self.head;
        boundary("after_seal")?;
        if !artifacts.is_empty() {
            rename_new(&stage, &self.task_dir(id))?;
        }
        boundary("after_task_publication")?;
        self.task_event(
            "committed",
            ordinal,
            id,
            attempt,
            &format!(",\"seal_sha256\":\"{seal}\""),
        )?;
        boundary("after_commit")
    }

    pub(super) fn batch_binding(&self) -> String {
        format!(
            r#"{{"schema":"{SCHEMA}","run_id":"{}","request_sha256":"{}","prefix_bytes":{},"prefix_head_sha256":"{}","shard_index":{},"shard_count":{},"parent_tasks":{}}}"#,
            self.state.run_id,
            self.state.plan.digest,
            self.bytes,
            self.head,
            self.state.plan.index,
            self.state.plan.count,
            self.state.plan.total
        )
    }

    fn verify_batch(&self, complete: bool) -> Result<()> {
        if let Some(finalized) = &self.state.finalized {
            let stage = self.root.join(PRIVATE).join(&finalized.stage);
            for artifact in &finalized.artifacts {
                let public = self.root.join(&artifact.name);
                if complete || exists(&public)? {
                    artifact.verify(&self.root)?;
                } else {
                    require_dir(&stage)?;
                    artifact.verify(&stage)?;
                }
            }
        } else {
            for name in BATCH_FILES {
                if exists(&self.root.join(name))? {
                    return Err(fs_error(
                        &self.root.join(name),
                        "batch artifact has no final journal record",
                    ));
                }
            }
        }
        Ok(())
    }

    fn publish_batch(&self) -> Result<()> {
        let finalized = self.state.finalized.as_ref().expect("final journal record");
        let stage = self.root.join(PRIVATE).join(&finalized.stage);
        for artifact in &finalized.artifacts {
            let destination = self.root.join(&artifact.name);
            if !exists(&destination)? {
                rename_new(&stage.join(&artifact.name), &destination)?;
                boundary(if artifact.name == BATCH_FILES[0] {
                    "after_summary"
                } else {
                    "after_manifest"
                })?;
            }
        }
        self.verify_batch(true)?;
        // Only the finalized DB stage is ours. Never recurse into unexpected
        // files or touch archived torn tails. Replay may already be clean.
        if self.state.plan.database && exists(&stage)? {
            fs::remove_dir(&stage).map_err(|e| fs_error(&stage, e))?;
            sync_dir(&self.root.join(PRIVATE))?;
        }
        Ok(())
    }

    pub(super) fn recover_batch(&self) -> Result<Option<usize>> {
        self.recover_with(|_| Err("legacy journal carries a dataset commitment".into()))
    }

    /// Complete an interrupted finalization. A canonical dataset is adopted
    /// by `adopt` against its committed digest before the batch marker.
    pub(super) fn recover_with(
        &self,
        adopt: impl FnOnce(Digest256) -> Result<()>,
    ) -> Result<Option<usize>> {
        let Some(finalized) = &self.state.finalized else {
            return Ok(None);
        };
        if let Some(digest) = finalized.dataset {
            adopt(digest)?;
            boundary("after_dataset")?;
        }
        self.publish_batch()?;
        Ok(Some(finalized.failed))
    }

    pub(super) fn run_id(&self) -> &str {
        &self.state.run_id
    }

    fn db_path(&self, name: &str) -> PathBuf {
        self.root
            .join(PRIVATE)
            .join(format!("{}-{name}", self.run_id()))
    }

    pub(super) fn db_has_pool(&self) -> bool {
        self.state.plan.empirical_pool
    }

    /// One append-only checkpoint for all tasks. Only sealed spans are read;
    /// interrupted writes leave unreachable bytes, never trusted task data.
    pub(super) fn db_checkpoint(&self) -> Result<(File, PathBuf)> {
        let path = self.db_path("rows");
        let stage = self.db_path("staged.parquet");
        if self.state.finalized.is_some() || exists(&self.root.join("results.parquet"))? {
            return Err("unexpected published result database".into());
        }
        if exists(&stage)? {
            fs::remove_file(&stage).map_err(|e| fs_error(&stage, e))?;
        }
        let file = open_regular(
            &path,
            OpenOptions::new().create(true).append(true).read(true),
        )
        .map_err(|e| fs_error(&path, e))?;
        sync_dir(&self.root.join(PRIVATE))?;
        Ok((file, stage))
    }

    pub(super) fn db_publisher(&self) -> impl FnOnce(Digest256) -> Result<()> + use<> {
        let staged = self.db_path("staged.parquet");
        let dest = self.root.join("results.parquet");
        move |digest| {
            if exists(&dest)? {
                if exists(&staged)? || regular_digest(&dest)? != digest {
                    return Err("published result database digest mismatch".into());
                }
            } else {
                if regular_digest(&staged)? != digest {
                    return Err("staged result database digest mismatch".into());
                }
                rename_new(&staged, &dest)?;
            }
            Ok(())
        }
    }
    pub(super) fn db_cleanup(&self) -> Result<()> {
        let path = self.db_path("rows");
        if exists(&path)? {
            fs::remove_file(&path).map_err(|e| fs_error(&path, e))?;
            sync_dir(&self.root.join(PRIVATE))?;
        }
        Ok(())
    }

    pub(super) fn is_canonical(&self) -> bool {
        self.state.plan.canonical
    }

    /// Attempt staging directory, created on first use for terminals that
    /// never reached `observe`.
    pub(super) fn ensure_stage(&self, ordinal: usize, attempt: usize) -> Result<PathBuf> {
        let stage = self.stage_path(ordinal, attempt);
        match fs::create_dir(&stage) {
            Ok(()) => sync_dir(&self.root.join(PRIVATE))?,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => require_dir(&stage)?,
            Err(e) => return Err(fs_error(&stage, e)),
        }
        Ok(stage)
    }

    /// A failed attempt seals only its canonical record; any legacy file it
    /// left half-written in its private stage is discarded, never published.
    pub(super) fn discard_unsealed_files(&self, stage: &Path) -> Result<()> {
        require_dir(stage)?;
        for entry in fs::read_dir(stage).map_err(|e| fs_error(stage, e))? {
            let path = entry.map_err(|e| fs_error(stage, e))?.path();
            if path.file_name().is_some_and(|name| name == "canonical") {
                continue;
            }
            let meta = fs::symlink_metadata(&path).map_err(|e| fs_error(&path, e))?;
            if meta.is_dir() {
                fs::remove_dir_all(&path)
            } else {
                fs::remove_file(&path)
            }
            .map_err(|e| fs_error(&path, e))?;
        }
        Ok(())
    }

    /// Public task directory of a committed terminal, with every sealed
    /// artifact digest checked again immediately before the caller reads it.
    pub(super) fn verified_task_dir(&self, terminal: &Terminal) -> Result<PathBuf> {
        let dir = self.task_dir(&terminal.id);
        terminal.verify(&dir)?;
        Ok(dir)
    }

    pub(super) fn finish(&mut self, summary: &str, manifest: &str, failed: usize) -> Result<()> {
        self.finish_with(summary, manifest, failed, None, |_| Ok(()))
    }

    /// Commit the batch completion and, for a canonical journal, the staged
    /// dataset digest. `publish` renames the dataset into place after the
    /// commitment is durable and before the batch marker is published.
    pub(super) fn finish_with(
        &mut self,
        summary: &str,
        manifest: &str,
        failed: usize,
        dataset: Option<Digest256>,
        publish: impl FnOnce(Digest256) -> Result<()>,
    ) -> Result<()> {
        if dataset.is_some() != (self.state.plan.canonical || self.state.plan.database) {
            return Err("canonical journals must commit exactly one dataset digest".into());
        }
        let stage_name = format!("batch-{}", nonce());
        let stage = self.root.join(PRIVATE).join(&stage_name);
        fs::create_dir(&stage).map_err(|e| fs_error(&stage, e))?;
        for (name, content) in BATCH_FILES.into_iter().zip([summary, manifest]) {
            write_new(&stage.join(name), content.as_bytes())?;
        }
        let artifacts = Artifact::collect(&stage, &BATCH_FILES, false)?;
        sync_dir(&stage)?;
        sync_dir(&self.root.join(PRIVATE))?;
        boundary("before_finalized")?;
        self.event("finalized", format!(
            "{{\"kind\":\"finalized\",\"stage\":\"{stage_name}\",\"failed\":{failed}{},\"artifacts\":[{}]}}",
            dataset.map_or_else(String::new, |digest| format!(",\"dataset_sha256\":\"{digest}\"")),
            Artifact::encode_list(&artifacts)
        ))?;
        boundary("after_finalized")?;
        if let Some(digest) = dataset {
            publish(digest)?;
            boundary("after_dataset")?;
        }
        self.publish_batch()
    }
}

fn write_object(out: &mut String, fields: &[(String, Json)]) {
    out.push('{');
    for (index, (key, value)) in fields.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&json_escape(key));
        out.push(':');
        write_json(out, value);
    }
    out.push('}');
}

fn write_json(out: &mut String, value: &Json) {
    use std::fmt::Write as _;
    match value {
        Json::Object(fields) => write_object(out, fields),
        Json::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_json(out, item);
            }
            out.push(']');
        }
        Json::String(value) => out.push_str(&json_escape(value)),
        Json::Uint(n) => {
            let _ = write!(out, "{n}");
        }
        Json::Number(n) => {
            let _ = write!(out, "{n}");
        }
        Json::Null => out.push_str("null"),
        Json::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
    }
}

pub(super) fn merge(roots: &[PathBuf], destination: &Path) -> Result<usize> {
    let mut sources = Vec::with_capacity(roots.len());
    for root in roots {
        let source = Journal::load(root, lock(root, false)?, false)?;
        if source.state.finalized.is_none() {
            return Err(fs_error(root, "shard journal is not finalized"));
        }
        source.verify_batch(true)?;
        sources.push(source);
    }
    let first = sources
        .first()
        .ok_or_else(|| "no shard roots supplied".to_owned())?;
    let plan = &first.state.plan;
    if sources
        .iter()
        .any(|source| source.state.plan.canonical || source.state.plan.database)
    {
        return Err("canonical result journals do not support shard merge".into());
    }
    if sources.len() != plan.count {
        return Err(format!(
            "expected {} shard roots, received {}",
            plan.count,
            sources.len()
        ));
    }
    let mut outputs = Vec::with_capacity(sources.len());
    for (source_index, source) in sources.iter().enumerate() {
        let local = &source.state.plan;
        if local.empirical_pool != plan.empirical_pool {
            return Err(fs_error(&source.root, "foreign empirical pool policy"));
        }
        if local.total != plan.total || local.build != plan.build || local.kernel != plan.kernel {
            return Err(fs_error(
                &source.root,
                "foreign parent task count, build or kernel",
            ));
        }
        let mut rows = Vec::with_capacity(source.state.entries.len());
        for (&ordinal, entry) in &source.state.entries {
            let terminal = source
                .terminal(ordinal)
                .expect("verified finalized coverage");
            terminal.verify(&source.task_dir(&terminal.id))?;
            rows.push(ShardRow {
                manifest_index: ordinal,
                task_id: entry.id.clone(),
                payload: source_index,
            });
        }
        outputs.push(ShardOutput {
            shard_index: local.index,
            num_shards: local.count,
            manifest_sha256: *local.digest.as_bytes(),
            rows,
        });
    }
    let rows = merge_shards(plan.digest.as_bytes(), plan.total, plan.count, outputs)
        .map_err(|e| format!("shard reconciliation failed: {e}"))?;
    let mut existing = destination;
    while !exists(existing)? {
        existing = existing
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
    }
    let existing = fs::canonicalize(existing).map_err(|e| fs_error(existing, e))?;
    for source in &sources {
        let source_root = fs::canonicalize(&source.root).map_err(|e| fs_error(&source.root, e))?;
        if existing.starts_with(&source_root) {
            return Err(fs_error(
                destination,
                "shard merge destination lies inside an input root",
            ));
        }
    }
    fs::create_dir_all(destination).map_err(|e| fs_error(destination, e))?;
    let _lock = lock(destination, true)?;
    if fs::read_dir(destination)
        .map_err(|e| fs_error(destination, e))?
        .next()
        .is_some()
    {
        return Err(fs_error(
            destination,
            "shard merge destination must be empty",
        ));
    }
    let staged = destination.join(format!(".ledger-{}", nonce()));
    let outfile = destination.join("task_ledger.jsonl");
    let outcome = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staged)
            .map_err(|e| fs_error(&staged, e))?;
        writeln!(
            file, "{{\"schema\":\"fd-screen-shard-ledger-v1\",\"request_sha256\":\"{}\",\"tasks\":{},\"shards\":{}}}",
            plan.digest, plan.total, plan.count
        ).map_err(|e| fs_error(&staged, e))?;
        let mut failed = 0;
        let mut record = String::new();
        for row in rows {
            let source = &sources[row.payload];
            let entry = &source.state.entries[&row.manifest_index];
            let terminal = entry.sealed.as_ref().expect("verified terminal row");
            failed += usize::from(!terminal.completed);
            let work = entry
                .attempts
                .iter()
                .map(|work| work.map_or_else(|| "null".to_owned(), Work::encode))
                .collect::<Vec<_>>()
                .join(",");
            record.clear();
            write_object(&mut record, &terminal.record()?.0);
            writeln!(
                file, "{{\"ordinal\":{},\"task_id\":{},\"attempt\":{},\"origin_run_id\":{},\"origin_shard_index\":{},\"origin_journal_head_sha256\":\"{}\",\"attempt_work\":[{work}],\"record\":{},\"artifacts\":[{}]}}",
                terminal.ordinal, json_escape(&terminal.id), terminal.attempt,
                json_escape(&source.state.run_id), source.state.plan.index, source.head,
                record, Artifact::encode_list(&terminal.artifacts)
            ).map_err(|e| fs_error(&staged, e))?;
        }
        file.sync_all().map_err(|e| fs_error(&staged, e))?;
        rename_new(&staged, &outfile)?;
        Ok(failed)
    })();
    if outcome.is_err() {
        let _ = fs::remove_file(staged);
    }
    outcome
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::scratch::Scratch;

    const TASKS: [(usize, &str); 2] = [(0, "a"), (1, "b")];
    const CRASH_CODE: i32 = 91;

    fn plan() -> Plan {
        Plan {
            digest: sha256(b"exact request"),
            build: sha256(b"test executable"),
            kernel: None,
            total: TASKS.len(),
            index: 0,
            count: 1,
            canonical: false,
            database: false,
            empirical_pool: false,
        }
    }

    fn fixture(root: &Path) -> Result<()> {
        fixture_with(root, &plan(), &TASKS)
    }

    fn fixture_with(root: &Path, plan: &Plan, tasks: &[(usize, &str)]) -> Result<()> {
        let mut journal = Journal::open(root, plan, tasks)?;
        if journal.recover_batch()?.is_some() {
            return Ok(());
        }
        for &(ordinal, id) in tasks {
            if journal.terminal(ordinal).is_some() {
                continue;
            }
            let attempt = journal.next_attempt(ordinal);
            journal.intent(ordinal, id, attempt)?;
            let search = Work {
                search_evaluations: 4,
                search_complete: true,
                refinement_evaluations: 0,
                refinement_complete: false,
            };
            journal.observe(ordinal, id, attempt, search)?;
            let stage = journal.stage_path(ordinal, attempt);
            for name in TASK_ARTIFACTS {
                write_new(
                    &stage.join(name),
                    format!("{id}, attempt {attempt}, {name}").as_bytes(),
                )?;
                boundary("during_task_staging")?;
            }
            let record =
                format!("{{\"task_id\":\"{id}\",\"status\":\"completed\",\"failure_kind\":\"\"}}");
            journal.commit(
                ordinal,
                id,
                attempt,
                &record,
                Work {
                    refinement_evaluations: 2,
                    refinement_complete: true,
                    ..search
                },
            )?;
        }
        let binding = journal.batch_binding();
        journal.finish("a\nb\n", &binding, 0)
    }

    #[test]
    fn database_group_sync_and_replay_prefix() {
        let _guard = JOURNAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let plan = Plan {
            database: true,
            ..plan()
        };
        let work = Work {
            search_evaluations: 5,
            search_complete: true,
            refinement_evaluations: 0,
            refinement_complete: true,
        };
        let records = TASKS.map(|(_, id)| {
            format!(r#"{{"task_id":"{id}","status":"failed","failure_kind":"test","message":"x\n\"quoted\"","exact":9007199254740993,"score":-0.0}}"#)
        });
        for point in [None, Some("before_db_commit_sync"), Some("after_commit")] {
            let tmp = Scratch::new("fd-db-group");
            let mut j = Journal::open(&tmp.0, &plan, &TASKS).unwrap();
            j.profile = super::super::RecoveryProfile(Some(Default::default()));
            for (i, id) in TASKS {
                j.intent(i, id, 1).unwrap();
            }
            j.observe_group(TASKS.iter().map(|&(i, id)| (i, id, 1, work)))
                .unwrap();
            FAIL_AT.with(|cell| cell.set(point));
            let result = j.commit_db_group(
                TASKS
                    .iter()
                    .map(|&(i, id)| (i, id, 1, records[i].as_str(), work)),
            );
            if let Some(name) = point {
                assert!(result.unwrap_err().contains(name));
            } else {
                result.unwrap();
            }
            let before = point == Some("before_db_commit_sync");
            assert_eq!(j.broken, before);
            assert_eq!(
                j.profile
                    .0
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap()
                    .get("journal_commit_sync")
                    .map(|s| s.count),
                (!before).then_some(1)
            );
            let terminal = j.terminal(0).unwrap();
            assert!(matches!(terminal.record, TerminalRecord::AppendedDatabase));
            assert!(!terminal.completed);
            assert!(terminal.record().is_err());
            let seal = terminal.seal_digest;
            let file = tmp.0.join(JOURNAL);
            let text = fs::read_to_string(&file).unwrap();
            assert_eq!(text.matches(r#""kind":"db_commit""#).count(), 2);
            if before {
                let error = j
                    .commit_db_group(std::iter::once((1, "b", 1, records[1].as_str(), work)))
                    .unwrap_err();
                assert!(error.contains("before_db_commit_sync"));
                assert_eq!(fs::read_to_string(&file).unwrap(), text);
            }
            drop(j);
            if point.is_none() {
                let changed = text.replacen("9007199254740993", "9007199254740992", 1);
                assert_ne!(changed, text);
                fs::write(&file, changed).unwrap();
                let err = Journal::open(&tmp.0, &plan, &TASKS).err().unwrap();
                assert!(err.contains("journal digest or sequence mismatch"), "{err}");
                fs::write(&file, &text).unwrap();
            }
            if before {
                let tail = text.lines().last().unwrap();
                fs::write(&file, &text[..text.len() - 1 - tail.len() / 2]).unwrap();
            }
            let replay = Journal::open(&tmp.0, &plan, &TASKS).unwrap();
            let first = replay.terminal(0).unwrap();
            let TerminalRecord::Database(raw) = &first.record else {
                panic!("replay did not retain the terminal event bytes");
            };
            assert!(text
                .lines()
                .any(|line| line.ends_with(&format!(",\"event\":{raw}}}"))));
            assert_eq!(first.seal_digest, seal);
            assert!(!first.completed);
            let decoded = first.record().unwrap();
            assert_eq!(decoded.string("status").unwrap(), "failed");
            assert_eq!(decoded.string("message").unwrap(), "x\n\"quoted\"");
            assert!(matches!(
                decoded.get("exact"),
                Ok(Json::Uint(9007199254740993))
            ));
            assert!(
                matches!(decoded.get("score"), Ok(Json::Number(n)) if n.to_bits() == (-0.0_f64).to_bits())
            );
            assert_eq!(replay.terminal(1).is_some(), !before);
            if before {
                assert_eq!(replay.next_attempt(1), 2);
            }
        }
    }

    #[test]
    fn record_serializer_preserves_order_types_and_escapes() {
        let raw = "{\"b\":[1,[true,false,null],{\"k\":\"q\\\"\\\\\\n\\t\\u0001é\"}],\"a\":18446744073709551615,\"f\":1.5,\"g\":-0.25,\"n\":null,\"t\":true}";
        let object = Object::parse(raw).unwrap();
        let mut out = String::new();
        write_object(&mut out, &object.0);
        assert_eq!(
            out,
            "{\"b\":[1,[true,false,null],{\"k\":\"q\\\"\\\\\\n\\t\\u0001é\"}],\"a\":18446744073709551615,\"f\":1.5,\"g\":-0.25,\"n\":null,\"t\":true}"
        );
    }

    #[test]
    fn canonical_journal_seals_nested_artifacts_and_commits_one_dataset_digest() {
        let _guard = JOURNAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = Scratch::new("fd-task-journal");
        let root = scratch.0.join("canonical");
        let canonical = Plan {
            canonical: true,
            total: 1,
            ..plan()
        };
        let mut journal = Journal::open(&root, &canonical, &TASKS[..1]).unwrap();
        journal.intent(0, "a", 1).unwrap();
        let work = Work {
            search_evaluations: 1,
            search_complete: true,
            refinement_evaluations: 0,
            refinement_complete: true,
        };
        let stage = journal.ensure_stage(0, 1).unwrap();
        // The legacy files alone do not seal a canonical terminal.
        for name in TASK_ARTIFACTS {
            write_new(&stage.join(name), name.as_bytes()).unwrap();
        }
        let record = r#"{"task_id":"a","status":"completed","failure_kind":""}"#;
        assert!(journal.commit(0, "a", 1, record, work).is_err());
        for dir in CANONICAL_DIRS {
            fs::create_dir_all(stage.join(dir)).unwrap();
        }
        for name in CANONICAL_FILES {
            write_new(&stage.join(name), name.as_bytes()).unwrap();
        }
        let digest = sha256(b"dataset");
        // One dataset digest per canonical journal; none for a legacy one.
        assert!(journal.finish("", "", 0).is_err());
        journal.commit(0, "a", 1, record, work).unwrap();
        let terminal = journal.terminal(0).unwrap().clone();
        assert_eq!(terminal.artifacts.len(), COMPLETED_CANONICAL.len());
        let dir = journal.verified_task_dir(&terminal).unwrap();
        fs::write(dir.join(CANONICAL_FILES[3]), b"changed").unwrap();
        assert!(journal.verified_task_dir(&terminal).is_err());
        fs::write(dir.join(CANONICAL_FILES[3]), CANONICAL_FILES[3]).unwrap();
        drop(journal);
        let mut journal = Journal::open(&root, &canonical, &TASKS[..1]).unwrap();
        assert_eq!(journal.run_id(), journal.state.run_id);
        let mut published = None;
        journal
            .finish_with("a\n", "b\n", 0, Some(digest), |d| {
                published = Some(d);
                Ok(())
            })
            .unwrap();
        assert_eq!(published, Some(digest));
        // Reopening recovers the same commitment, and a legacy plan is refused.
        drop(journal);
        let journal = Journal::open(&root, &canonical, &TASKS[..1]).unwrap();
        let mut adopted = None;
        assert_eq!(
            journal
                .recover_with(|d| {
                    adopted = Some(d);
                    Ok(())
                })
                .unwrap(),
            Some(0)
        );
        assert_eq!(adopted, Some(digest));
        assert!(journal.recover_batch().is_err());
        drop(journal);
        assert!(Journal::open(&root, &plan(), &TASKS[..1]).is_err());
        let header = fs::read_to_string(root.join(JOURNAL)).unwrap();
        assert!(header.lines().next().unwrap().contains("fd-result-v1"));
    }

    #[test]
    fn journal_crash_subprocess() {
        if let Some(path) = std::env::var_os("FD_TEST_SCREEN_JOURNAL_ROOT") {
            fixture(Path::new(&path)).unwrap();
        }
    }

    fn crash_at(root: &Path, point: &str) {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "screen::journal::tests::journal_crash_subprocess",
            ])
            .env("FD_TEST_SCREEN_JOURNAL_ROOT", root)
            .env("FD_TEST_SCREEN_JOURNAL_CRASH", point)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(CRASH_CODE),
            "{point}: {output:?}"
        );
    }

    #[test]
    fn journal_survives_process_exit_at_each_commit_boundary() {
        let _guard = JOURNAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = Scratch::new("fd-task-journal");
        let points = [
            ("before_header", 1, None),
            ("after_header", 1, None),
            ("before_intent", 1, None),
            ("after_intent", 2, None),
            ("before_observed", 2, None),
            ("after_observed", 2, Some(false)),
            ("during_task_staging", 2, Some(false)),
            ("before_seal", 2, Some(false)),
            ("after_seal", 2, Some(true)),
            ("after_task_publication", 2, Some(true)),
            ("after_commit", 1, None),
            ("before_finalized", 1, None),
            ("after_finalized", 1, None),
            ("after_summary", 1, None),
            ("after_manifest", 1, None),
        ];
        for (point, attempts, refinement_known) in points {
            let root = scratch.0.join(point);
            crash_at(&root, point);
            if point == "after_task_publication" {
                crash_at(&root, "after_quarantine");
            }
            fixture(&root).unwrap_or_else(|e| panic!("{point}: {e}"));
            let before = fs::read(root.join(JOURNAL)).unwrap();
            let journal = Journal::open(&root, &plan(), &TASKS).unwrap();
            assert_eq!(journal.recover_batch().unwrap(), Some(0), "{point}");
            assert_eq!(journal.state.entries.len(), 2, "{point}");
            let entry = &journal.state.entries[&0];
            assert!(entry.committed, "{point}");
            assert_eq!(entry.attempts.len(), attempts, "{point}");
            if attempts == 2 {
                assert_eq!(
                    entry.attempts[0].map(|work| work.refinement_complete),
                    refinement_known,
                    "{point}"
                );
                if let Some(work) = entry.attempts[0] {
                    assert_eq!(work.search_evaluations, 4, "{point}");
                }
            }
            assert_eq!(journal.state.entries[&1].attempts.len(), 1, "{point}");
            assert_eq!(before, fs::read(root.join(JOURNAL)).unwrap(), "{point}");
        }
    }

    #[test]
    fn journal_rejects_complete_corruption_and_repairs_only_an_unterminated_tail() {
        let _guard = JOURNAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = Scratch::new("fd-task-journal");
        let root = scratch.0.join("tail");
        crash_at(&root, "after_intent");
        OpenOptions::new()
            .append(true)
            .open(root.join(JOURNAL))
            .unwrap()
            .write_all(&[b'{', b'"', 0xe2, 0x82])
            .unwrap();
        let foreign = Plan {
            digest: sha256(b"changed request"),
            ..plan()
        };
        let saved = fs::read(root.join(JOURNAL)).unwrap();
        assert!(Journal::open(&root, &foreign, &TASKS)
            .err()
            .unwrap()
            .contains("digest mismatch"));
        assert_eq!(saved, fs::read(root.join(JOURNAL)).unwrap());
        let archives = || -> BTreeMap<PathBuf, Vec<u8>> {
            fs::read_dir(root.join(PRIVATE))
                .unwrap()
                .map(|entry| entry.unwrap())
                .filter(|entry| {
                    entry
                        .file_name()
                        .to_string_lossy()
                        .starts_with("torn-tail-")
                })
                .map(|entry| (entry.path(), fs::read(entry.path()).unwrap()))
                .collect()
        };
        let merged = scratch.0.join("merged");
        assert!(merge(std::slice::from_ref(&root), &merged)
            .err()
            .unwrap()
            .contains("unexpected incomplete journal tail"));
        assert_eq!(saved, fs::read(root.join(JOURNAL)).unwrap());
        assert!(archives().is_empty());
        assert!(!merged.exists());
        fixture(&root).unwrap();
        let finalized = fs::read(root.join(JOURNAL)).unwrap();
        assert!(!finalized.windows(2).any(|window| window == [0xe2, 0x82]));
        OpenOptions::new()
            .append(true)
            .open(root.join(JOURNAL))
            .unwrap()
            .write_all(b"{\"extra\":1}\n")
            .unwrap();
        assert!(Journal::open(&root, &plan(), &TASKS)
            .err()
            .unwrap()
            .contains("journal"));
        let torn = [finalized.as_slice(), b"{\"extra\":1}"].concat();
        fs::write(root.join(JOURNAL), &torn).unwrap();
        let archived = archives();
        assert!(archived.values().eq([&[b'{', b'"', 0xe2, 0x82]]));
        assert!(Journal::open(&root, &plan(), &TASKS)
            .err()
            .unwrap()
            .contains("unexpected incomplete journal tail"));
        assert_eq!(torn, fs::read(root.join(JOURNAL)).unwrap());
        assert_eq!(archived, archives());
        fs::write(root.join(JOURNAL), &finalized).unwrap();
        fs::write(root.join("tasks/a/scores.tsv"), b"corrupt").unwrap();
        assert!(Journal::open(&root, &plan(), &TASKS)
            .err()
            .unwrap()
            .contains("SHA-256 mismatch"));
    }

    fn snapshot(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
        let mut files = BTreeMap::new();
        let mut pending = vec![root.to_owned()];
        while let Some(dir) = pending.pop() {
            for entry in fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path);
                } else {
                    files.insert(path.clone(), fs::read(path).unwrap());
                }
            }
        }
        files
    }

    #[test]
    fn journal_isolates_build_and_kernel_drift_in_resume_and_merge() {
        let _guard = JOURNAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = Scratch::new("fd-task-journal");
        let (k1, k2) = (Some(sha256(b"ptx one")), Some(sha256(b"ptx two")));
        let base = Plan {
            kernel: k1,
            ..plan()
        };
        let drifts = [
            Plan {
                build: sha256(b"other executable"),
                ..base.clone()
            },
            Plan {
                kernel: k2,
                ..base.clone()
            },
            Plan {
                kernel: None,
                ..base.clone()
            },
        ];

        // Resume: a valid header with the same request digest but a different
        // build or kernel is rejected before the torn tail is archived or cut.
        let root = scratch.0.join("resume");
        let mut journal = Journal::open(&root, &base, &TASKS).unwrap();
        journal.intent(0, "a", 1).unwrap();
        drop(journal);
        OpenOptions::new()
            .append(true)
            .open(root.join(JOURNAL))
            .unwrap()
            .write_all(b"{\"")
            .unwrap();
        let saved = snapshot(&root);
        for drift in &drifts {
            assert_eq!(drift.digest, base.digest);
            let error = Journal::open(&root, drift, &TASKS).err().unwrap();
            assert!(error.contains("digest mismatch"), "{error}");
            assert_eq!(saved, snapshot(&root));
        }
        drop(Journal::open(&root, &base, &TASKS).unwrap());
        assert_eq!(snapshot(&root).len(), saved.len() + 1);

        // Merge: complementary finalized shards combine; drift in either
        // identity of one shard leaves both inputs and the destination intact.
        let shard = |index, plan: &Plan| Plan {
            index,
            count: 2,
            ..plan.clone()
        };
        let first = scratch.0.join("shard0");
        fixture_with(&first, &shard(0, &base), &TASKS[..1]).unwrap();
        let joined = scratch.0.join("joined");
        let second = scratch.0.join("shard1");
        fixture_with(&second, &shard(1, &base), &TASKS[1..]).unwrap();
        assert_eq!(merge(&[first.clone(), second.clone()], &joined).unwrap(), 0);
        for (n, drift) in drifts.iter().enumerate() {
            let drifted = scratch.0.join(format!("drift{n}"));
            fixture_with(&drifted, &shard(1, drift), &TASKS[1..]).unwrap();
            let (before_first, before_drifted) = (snapshot(&first), snapshot(&drifted));
            let merged = scratch.0.join(format!("rejected{n}"));
            let error = merge(&[first.clone(), drifted.clone()], &merged)
                .err()
                .unwrap();
            assert!(error.contains("build or kernel"), "{n}: {error}");
            assert!(!merged.exists(), "{n}");
            assert_eq!(before_first, snapshot(&first), "{n}");
            assert_eq!(before_drifted, snapshot(&drifted), "{n}");
        }
    }

    #[test]
    fn journal_publication_preserves_existing_destinations_and_rejects_missing_final_artifacts() {
        let _guard = JOURNAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = Scratch::new("fd-task-journal");
        let root = scratch.0.join("clobber");
        crash_at(&root, "after_seal");
        fs::create_dir(root.join("tasks/a")).unwrap();
        fs::write(
            root.join("tasks/a/manifest.json"),
            b"other owner's artifact",
        )
        .unwrap();
        let journal = fs::read(root.join(JOURNAL)).unwrap();
        assert!(fixture(&root).is_err());
        assert_eq!(fs::read(root.join(JOURNAL)).unwrap(), journal);
        assert_eq!(
            fs::read(root.join("tasks/a/manifest.json")).unwrap(),
            b"other owner's artifact"
        );

        let root = scratch.0.join("batch");
        fixture(&root).unwrap();
        fs::remove_file(root.join("batch_manifest.json")).unwrap();
        assert!(fixture(&root).is_err());
        assert!(!root.join("batch_manifest.json").exists());
    }

    #[test]
    fn journal_excludes_a_concurrent_coordinator() {
        let _guard = JOURNAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = Scratch::new("fd-task-journal");
        let root = scratch.0.join("locked");
        let journal = Journal::open(&root, &plan(), &TASKS).unwrap();
        assert!(Journal::open(&root, &plan(), &TASKS)
            .err()
            .unwrap()
            .contains("cannot lock"));
        drop(journal);
        assert!(Journal::open(&root, &plan(), &TASKS).is_ok());
    }
}
