//! No-gradient final rescoring over one UTF-8 JSON request on stdin and one
//! UTF-8 JSON response on stdout. The host copies coordinates in angstroms in
//! the target frame. The adapter resolves the receptor via the target ID and
//! owns any preprocessing, device buffers and synchronization. A successful
//! process exit completes the batch.
//!
//! Pose IDs are strings and atom IDs are unsigned 64-bit JSON integers.
//! Each prediction may echo its full ordered `atom_ids` array. A batch with
//! an invalid prediction fails as a whole. Unknown or duplicate response
//! fields are rejected under this schema version.

pub use fd_core::ScoreDirection;
use fd_core::Vec3;
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fmt::{self, Write as _};
use std::fs::{File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const SCHEMA_VERSION: &str = "fd-rescore-batch-v1";
/// Default wall-clock limit for one adapter run.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(300);
/// Default cap on adapter stdout bytes.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 16 * 1024 * 1024;
/// Stderr bytes kept in an error message.
const MAX_STDERR_BYTES: usize = 64 * 1024;
/// Stderr size at which the adapter is killed.
const MAX_STDERR_FILE_BYTES: u64 = 4 * 1024 * 1024;
const POLL_INTERVAL: Duration = Duration::from_millis(20);

#[derive(Clone, Debug, PartialEq)]
pub struct RescorePose {
    pub pose_id: String,
    pub atom_ids: Vec<u64>,
    /// Coordinates and optional label columns are positionally aligned to atom_ids.
    pub coords: Vec<Vec3>,
    pub element_labels: Option<Vec<String>>,
    pub xs_labels: Option<Vec<String>>,
    pub ad4_labels: Option<Vec<String>>,
    pub empirical_reported_score: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RescoreRequest {
    pub schema_version: String,
    pub model_name: String,
    pub target_id: String,
    pub poses: Vec<RescorePose>,
}

impl RescoreRequest {
    pub fn new(
        model_name: impl Into<String>,
        target_id: impl Into<String>,
        poses: Vec<RescorePose>,
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION.into(),
            model_name: model_name.into(),
            target_id: target_id.into(),
            poses,
        }
    }

    fn validate(&self) -> Result<(), RescoreError> {
        let invalid = RescoreError::InvalidRequest;
        if self.schema_version != SCHEMA_VERSION {
            return Err(invalid("unsupported schema_version".into()));
        }
        if self.model_name.trim().is_empty() || self.target_id.trim().is_empty() {
            return Err(invalid("model_name and target_id are required".into()));
        }
        let mut pose_ids = HashSet::new();
        for pose in &self.poses {
            if pose.pose_id.trim().is_empty() || !pose_ids.insert(pose.pose_id.as_str()) {
                return Err(invalid(format!(
                    "empty or duplicate pose_id {:?}",
                    pose.pose_id
                )));
            }
            if pose.atom_ids.is_empty() || pose.atom_ids.len() != pose.coords.len() {
                return Err(invalid(format!(
                    "atom_ids and coords shape mismatch for {:?}",
                    pose.pose_id
                )));
            }
            let unique_atoms: HashSet<_> = pose.atom_ids.iter().collect();
            if unique_atoms.len() != pose.atom_ids.len() {
                return Err(invalid(format!("duplicate atom_id for {:?}", pose.pose_id)));
            }
            if !pose.empirical_reported_score.is_finite()
                || pose.coords.iter().any(|p| !p.is_finite())
            {
                return Err(invalid(format!(
                    "non-finite score or coordinates for {:?}",
                    pose.pose_id
                )));
            }
            for (name, labels) in pose.label_columns() {
                if let Some(labels) = labels {
                    if labels.len() != pose.atom_ids.len()
                        || labels.iter().any(|label| label.trim().is_empty())
                    {
                        return Err(invalid(format!(
                            "invalid {name} column for {:?}",
                            pose.pose_id
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Encode one validated batch. Coordinates are arrays of three numbers
    /// and each optional label column is omitted when absent.
    pub fn to_json(&self) -> Result<String, RescoreError> {
        self.validate()?;
        let mut json = String::from("{\"schema_version\":");
        write_string(&mut json, &self.schema_version);
        json.push_str(",\"model_name\":");
        write_string(&mut json, &self.model_name);
        json.push_str(",\"target_id\":");
        write_string(&mut json, &self.target_id);
        json.push_str(",\"poses\":");
        write_array(&mut json, &self.poses, |json, pose| {
            json.push_str("{\"pose_id\":");
            write_string(json, &pose.pose_id);
            json.push_str(",\"atom_ids\":");
            write_array(json, &pose.atom_ids, |json, id| {
                write!(json, "{id}").unwrap()
            });
            json.push_str(",\"coords\":");
            write_array(json, &pose.coords, |json, p| {
                write!(json, "[{},{},{}]", p.x, p.y, p.z).unwrap()
            });
            for (name, labels) in pose.label_columns() {
                if let Some(labels) = labels {
                    write!(json, ",\"{name}\":").unwrap();
                    write_array(json, labels, |json, label| write_string(json, label));
                }
            }
            write!(
                json,
                ",\"empirical_reported_score\":{}}}",
                pose.empirical_reported_score
            )
            .unwrap();
        });
        json.push_str("}\n");
        Ok(json)
    }
}

impl RescorePose {
    fn label_columns(&self) -> [(&'static str, Option<&[String]>); 3] {
        [
            ("element_labels", self.element_labels.as_deref()),
            ("xs_labels", self.xs_labels.as_deref()),
            ("ad4_labels", self.ad4_labels.as_deref()),
        ]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RescoredPose {
    pub pose_id: String,
    pub empirical_score: f64,
    pub external_score: f64,
    pub confidence: Option<f64>,
    /// Ascending keys rank best first. Equal scores have equal keys.
    pub rank_key: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RescoredBatch {
    pub score_direction: ScoreDirection,
    /// Adapter-declared unit or scale, shared by all external scores.
    pub unit: String,
    /// Predictions joined by pose ID and returned in request order.
    pub poses: Vec<RescoredPose>,
}

#[derive(Debug)]
pub enum RescoreError {
    InvalidRequest(String),
    InvalidResponse(String),
    MissingExecutable(PathBuf),
    AdapterIo(io::Error),
    AdapterFailed {
        status: std::process::ExitStatus,
        stderr: String,
    },
    /// The host selected a timeout. Before each `try_wait()` it records
    /// `elapsed_before_poll`; a first `try_wait()` returning `Ok(Some(status))`
    /// is accepted whatever the elapsed time, because `ExitStatus` carries no
    /// kernel exit timestamp. On `Ok(None)` the stdout/stderr size caps are
    /// checked first (overflow takes precedence and yields `OutputTooLarge`).
    /// Otherwise, if `elapsed_before_poll >= limit`, `Timeout` is selected even
    /// when a second `try_wait()` observes an exit before `kill()` runs, so
    /// `Timeout` can occur without a kill; `kill()` + `wait()` run only if the
    /// child is still alive. Observation latency has no fixed upper bound: the
    /// host requests at most [`POLL_INTERVAL`] (20 ms) of sleep, clamped to the
    /// remaining budget, but OS scheduling can delay it further.
    Timeout {
        limit: Duration,
        stderr: String,
    },
    /// The adapter wrote more stdout or stderr than the limit allows. `killed`
    /// is false when the overflow was only found after a clean exit.
    OutputTooLarge {
        stream: &'static str,
        limit: usize,
        killed: bool,
        stderr: String,
    },
}

impl fmt::Display for RescoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(message) => write!(f, "invalid rescoring request: {message}"),
            Self::InvalidResponse(message) => write!(f, "invalid rescoring response: {message}"),
            Self::MissingExecutable(path) => write!(
                f,
                "adapter executable or its interpreter was not found: {}",
                path.display()
            ),
            Self::AdapterIo(error) => write!(f, "adapter I/O failed: {error}"),
            Self::AdapterFailed { status, stderr } => {
                write!(f, "adapter exited with {status}: {stderr}")
            }
            Self::Timeout { limit, stderr } => {
                write!(f, "adapter exceeded the {limit:?} timeout: {stderr}")
            }
            Self::OutputTooLarge {
                stream,
                limit,
                killed: true,
                stderr,
            } => write!(
                f,
                "adapter killed: {stream} exceeded {limit} bytes: {stderr}"
            ),
            Self::OutputTooLarge {
                stream,
                limit,
                killed: false,
                stderr,
            } => write!(
                f,
                "adapter output rejected: {stream} exceeded {limit} bytes: {stderr}"
            ),
        }
    }
}

impl std::error::Error for RescoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::AdapterIo(error) => Some(error),
            _ => None,
        }
    }
}

/// Runs a caller-selected executable directly, passing arguments verbatim.
/// The run is bounded by `timeout`, whose clock starts right after the child
/// is spawned. Between polls the host requests at most [`POLL_INTERVAL`]
/// (20 ms) of sleep, clamped to the remaining budget; actual observation
/// latency can exceed that under OS scheduling. Before each `try_wait()` the
/// host records `elapsed_before_poll`. If `try_wait()` returns `Ok(Some(status))`
/// that completed exit is accepted regardless of elapsed time (`ExitStatus` has
/// no kernel exit timestamp). On `Ok(None)` the stdout/stderr size caps are
/// checked first (`overflow` takes precedence over `Timeout` and maps to
/// `OutputTooLarge`). Otherwise, if `elapsed_before_poll >= timeout`,
/// `RescoreError::Timeout` is selected even if a second `try_wait()` observes an
/// exit before `kill()` runs (so `Timeout` can occur without `kill`); `kill()` +
/// `wait()` run when the child is still alive. Stdout over `max_output_bytes`
/// fails the batch instead of being buffered.
///
/// Request, stdout and stderr are private (`0o600`) files in a private (`0o700`)
/// scratch directory that is never passed to the adapter; the adapter's stdin,
/// stdout and stderr are descriptors of those files. No pipes and no reader
/// threads exist, so a descendant that inherits stdio can neither block the host
/// nor keep a host thread alive. Output is read back through the host's own
/// open descriptors, never by path. Under `#![forbid(unsafe_code)]`,
/// `Child::kill` terminates only the direct child.
#[derive(Clone, Debug)]
pub struct ExternalRescorer {
    executable: PathBuf,
    args: Vec<OsString>,
    timeout: Duration,
    max_output_bytes: usize,
}

/// Private scratch directory, removed with its contents on drop.
struct ScratchDir(PathBuf);

impl ScratchDir {
    fn create() -> Result<Self, RescoreError> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "fd-rescore-{}-{nanos}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&path).map_err(RescoreError::AdapterIo)?;
        Ok(Self(path))
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Private file created by this run; removed on drop. The guard is armed as
/// soon as `create_new` succeeds, before any later fallible step.
struct TempFile {
    path: PathBuf,
    file: File,
}

impl TempFile {
    fn create(dir: &Path, name: &str) -> Result<Self, RescoreError> {
        let path = dir.join(name);
        let mut options = OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options.open(&path).map_err(RescoreError::AdapterIo)?;
        Ok(Self { path, file })
    }

    /// Duplicate descriptor for the child; shares the file offset.
    fn clone_handle(&self) -> Result<File, RescoreError> {
        self.file.try_clone().map_err(RescoreError::AdapterIo)
    }

    fn len(&self) -> io::Result<u64> {
        self.file.metadata().map(|meta| meta.len())
    }

    /// Reads at most `keep` bytes from offset 0; Unix `read_at` neither uses nor moves the shared file offset.
    fn read_head(&mut self, keep: usize) -> io::Result<Vec<u8>> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut chunk = [0u8; 8192];
            let mut bytes = Vec::new();
            while bytes.len() < keep {
                let offset = bytes.len();
                let want = (keep - offset).min(chunk.len());
                match self.file.read_at(&mut chunk[..want], offset as u64) {
                    Ok(0) => break,
                    Ok(n) => bytes.extend_from_slice(&chunk[..n]),
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => return Err(e),
                }
            }
            Ok(bytes)
        }
        #[cfg(not(unix))]
        {
            use std::io::Read;
            self.file.seek(SeekFrom::Start(0))?;
            let mut bytes = Vec::new();
            (&mut self.file).take(keep as u64).read_to_end(&mut bytes)?;
            Ok(bytes)
        }
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

impl ExternalRescorer {
    pub fn new(executable: impl Into<PathBuf>) -> Self {
        Self {
            executable: executable.into(),
            args: Vec::new(),
            timeout: DEFAULT_TIMEOUT,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        }
    }

    pub fn with_args(mut self, args: impl IntoIterator<Item = impl Into<OsString>>) -> Self {
        self.args.extend(args.into_iter().map(Into::into));
        self
    }

    /// Wall-clock limit for one run (default [`DEFAULT_TIMEOUT`]); the clock
    /// starts right after spawn. Between polls the host requests at most
    /// [`POLL_INTERVAL`] (20 ms) of sleep clamped to the remaining budget
    /// (actual latency can be longer under OS scheduling). A first
    /// `try_wait()` returning `Ok(Some(status))` is accepted regardless of
    /// elapsed time. On `Ok(None)`, output caps are checked first
    /// (`OutputTooLarge` wins over `Timeout`); otherwise
    /// `elapsed_before_poll >= timeout` selects `Timeout` even if a second
    /// `try_wait()` sees the exit before `kill()` (so no kill may occur);
    /// `kill()` + `wait()` run when the child is still alive.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Largest accepted adapter stdout (default [`DEFAULT_MAX_OUTPUT_BYTES`]).
    pub fn with_max_output_bytes(mut self, max_output_bytes: usize) -> Self {
        self.max_output_bytes = max_output_bytes;
        self
    }

    pub fn run(&self, request: &RescoreRequest) -> Result<RescoredBatch, RescoreError> {
        let json = request.to_json()?;
        let scratch = ScratchDir::create()?;
        let mut request_file = TempFile::create(&scratch.0, "req.json")?;
        request_file
            .file
            .write_all(json.as_bytes())
            .and_then(|()| request_file.file.flush())
            .and_then(|()| request_file.file.seek(SeekFrom::Start(0)).map(drop))
            .map_err(RescoreError::AdapterIo)?;
        let mut stdout_file = TempFile::create(&scratch.0, "stdout")?;
        let mut stderr_file = TempFile::create(&scratch.0, "stderr")?;
        let (limit, timeout) = (self.max_output_bytes, self.timeout);
        let mut child = Command::new(&self.executable)
            .args(&self.args)
            .stdin(Stdio::from(request_file.clone_handle()?))
            .stdout(Stdio::from(stdout_file.clone_handle()?))
            .stderr(Stdio::from(stderr_file.clone_handle()?))
            .spawn()
            .map_err(|err| {
                if err.kind() == io::ErrorKind::NotFound {
                    RescoreError::MissingExecutable(self.executable.clone())
                } else {
                    RescoreError::AdapterIo(err)
                }
            })?;

        // Overflow observations are monotonic: a stream that grew past its cap
        // stays an overflow even if the adapter truncates it before exit.
        let mut saw_stdout_overflow = false;
        let mut saw_stderr_overflow = false;
        let started = Instant::now();
        let mut killed_by_us = false;
        let mut timed_out = false;
        let waited: Result<std::process::ExitStatus, io::Error> = loop {
            // Sampled before the poll: an `Ok(None)` below proves the child was
            // still alive at or past the deadline, while an exit is never rejected.
            let elapsed_before_poll = started.elapsed();
            match child.try_wait() {
                Ok(Some(status)) => break Ok(status),
                Ok(None) => {}
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err(error);
                }
            }
            saw_stdout_overflow |= stdout_file.len().is_ok_and(|len| len > limit as u64);
            saw_stderr_overflow |= stderr_file
                .len()
                .is_ok_and(|len| len > MAX_STDERR_FILE_BYTES);
            let overflow = saw_stdout_overflow || saw_stderr_overflow;
            if overflow || elapsed_before_poll >= timeout {
                // Seen running past the deadline: a timeout even if it exits
                // before the kill lands.
                timed_out = !overflow;
                match child.try_wait() {
                    Ok(Some(status)) => break Ok(status),
                    Ok(None) => {}
                    Err(error) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        break Err(error);
                    }
                }
                let kill_sent = child.kill().is_ok();
                let status = child.wait().map_err(RescoreError::AdapterIo)?;
                killed_by_us = kill_sent && was_sigkilled(&status);
                break Ok(status);
            }
            let remaining = timeout.saturating_sub(started.elapsed());
            if remaining > Duration::ZERO {
                thread::sleep(POLL_INTERVAL.min(remaining));
            }
        };
        let stderr_text =
            String::from_utf8_lossy(&stderr_file.read_head(MAX_STDERR_BYTES).unwrap_or_default())
                .into_owned();
        let status = waited.map_err(RescoreError::AdapterIo)?;
        // A deadline hit is always a timeout, decided before post-exit overflow sampling.
        if timed_out {
            return Err(RescoreError::Timeout {
                limit: timeout,
                stderr: stderr_text,
            });
        }
        // Re-sample after exit: an adapter can overflow between the last poll and exit.
        saw_stdout_overflow |= stdout_file.len().map_err(RescoreError::AdapterIo)? > limit as u64;
        saw_stderr_overflow |=
            stderr_file.len().map_err(RescoreError::AdapterIo)? > MAX_STDERR_FILE_BYTES;
        if saw_stdout_overflow || saw_stderr_overflow {
            return Err(RescoreError::OutputTooLarge {
                stream: if saw_stdout_overflow {
                    "stdout"
                } else {
                    "stderr"
                },
                limit: if saw_stdout_overflow {
                    limit
                } else {
                    MAX_STDERR_FILE_BYTES as usize
                },
                killed: killed_by_us,
                stderr: stderr_text,
            });
        }
        if !status.success() {
            return Err(RescoreError::AdapterFailed {
                status,
                stderr: stderr_text,
            });
        }
        let out = stdout_file
            .read_head(limit.saturating_add(1))
            .map_err(RescoreError::AdapterIo)?;
        if out.len() > limit || stdout_file.len().map_err(RescoreError::AdapterIo)? > limit as u64 {
            return Err(RescoreError::OutputTooLarge {
                stream: "stdout",
                limit,
                killed: false,
                stderr: stderr_text,
            });
        }
        let response = std::str::from_utf8(&out)
            .map_err(|_| RescoreError::InvalidResponse("stdout must be UTF-8".into()))?;
        parse_response(response, request)
    }
}

#[cfg(unix)]
fn was_sigkilled(status: &std::process::ExitStatus) -> bool {
    use std::os::unix::process::ExitStatusExt;
    status.signal() == Some(9)
}

#[cfg(not(unix))]
fn was_sigkilled(status: &std::process::ExitStatus) -> bool {
    status.code().is_none()
}

struct Prediction {
    pose_id: String,
    raw_score: f64,
    confidence: Option<f64>,
    atom_ids: Option<Vec<u64>>,
}

impl Prediction {
    fn read(json: &mut JsonReader<'_>) -> Result<Self, RescoreError> {
        let (mut pose_id, mut raw_score, mut confidence, mut atom_ids) = (None, None, None, None);
        json.object(|json, key| {
            match key {
                "pose_id" => pose_id = Some(json.string()?),
                "raw_score" => raw_score = Some(json.finite_number()?),
                "confidence" => {
                    if !json.eat("null") {
                        confidence = Some(json.finite_number()?);
                    }
                }
                "atom_ids" => atom_ids = Some(json.array(JsonReader::atom_id)?),
                _ => return Err(invalid_field("unknown", key)),
            }
            Ok(())
        })?;
        Ok(Self {
            pose_id: required(pose_id, "pose_id")?,
            raw_score: required(raw_score, "raw_score")?,
            confidence,
            atom_ids,
        })
    }
}

fn parse_response(response: &str, request: &RescoreRequest) -> Result<RescoredBatch, RescoreError> {
    let mut json = JsonReader { rest: response };
    let (mut schema, mut score_direction, mut unit, mut predictions) = (None, None, None, None);
    json.object(|json, key| {
        match key {
            "schema_version" => schema = Some(json.string()?),
            "score_direction" => {
                score_direction = Some(match json.string()?.as_str() {
                    "LowerIsBetter" => ScoreDirection::LowerIsBetter,
                    "HigherIsBetter" => ScoreDirection::HigherIsBetter,
                    _ => return json.error("invalid score_direction"),
                });
            }
            "unit" => unit = Some(json.string()?),
            "predictions" => predictions = Some(json.array(Prediction::read)?),
            _ => return Err(invalid_field("unknown", key)),
        }
        Ok(())
    })?;
    if !json.skip_whitespace().is_empty() {
        return json.error("unexpected content after response");
    }
    if required(schema, "schema_version")? != SCHEMA_VERSION {
        return json.error("unsupported schema_version");
    }
    let score_direction = required(score_direction, "score_direction")?;
    let unit = required(unit, "unit")?;
    if unit.trim().is_empty() {
        return json.error("unit must be non-empty");
    }

    let predictions = required(predictions, "predictions")?;
    let mut by_id = HashMap::with_capacity(predictions.len());
    for prediction in &predictions {
        let id = prediction.pose_id.as_str();
        if by_id.insert(id, prediction).is_some() {
            return Err(RescoreError::InvalidResponse(format!(
                "duplicate pose_id {id:?}"
            )));
        }
    }
    let mut poses = Vec::with_capacity(request.poses.len());
    for pose in &request.poses {
        let prediction = by_id.remove(pose.pose_id.as_str()).ok_or_else(|| {
            RescoreError::InvalidResponse(format!("missing pose_id {:?}", pose.pose_id))
        })?;
        if prediction
            .atom_ids
            .as_ref()
            .is_some_and(|ids| ids != &pose.atom_ids)
        {
            return Err(RescoreError::InvalidResponse(format!(
                "atom_ids mismatch for {:?}",
                pose.pose_id
            )));
        }
        let rank_key = match score_direction {
            _ if prediction.raw_score == 0.0 => 0.0,
            ScoreDirection::LowerIsBetter => prediction.raw_score,
            ScoreDirection::HigherIsBetter => -prediction.raw_score,
        };
        poses.push(RescoredPose {
            pose_id: pose.pose_id.clone(),
            empirical_score: pose.empirical_reported_score,
            external_score: prediction.raw_score,
            confidence: prediction.confidence,
            rank_key,
        });
    }
    if let Some(id) = by_id.keys().min() {
        return Err(RescoreError::InvalidResponse(format!(
            "unexpected pose_id {id:?}"
        )));
    }
    Ok(RescoredBatch {
        score_direction,
        unit,
        poses,
    })
}

fn required<T>(value: Option<T>, field: &str) -> Result<T, RescoreError> {
    value.ok_or_else(|| invalid_field("missing", field))
}

fn invalid_field(reason: &str, field: &str) -> RescoreError {
    RescoreError::InvalidResponse(format!("{reason} field {field:?}"))
}

fn write_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0}'..='\u{1f}' => write!(out, "\\u{:04x}", u32::from(ch)).unwrap(),
            _ => out.push(ch),
        }
    }
    out.push('"');
}

fn write_array<T>(out: &mut String, values: &[T], mut write_item: impl FnMut(&mut String, &T)) {
    out.push('[');
    for (index, item) in values.iter().enumerate() {
        if index != 0 {
            out.push(',');
        }
        write_item(out, item);
    }
    out.push(']');
}

/// Reads the response schema directly, so arbitrary JSON trees are never
/// constructed and nesting is limited to the protocol's fields.
struct JsonReader<'a> {
    rest: &'a str,
}

impl<'a> JsonReader<'a> {
    fn error<T>(&self, message: &str) -> Result<T, RescoreError> {
        Err(RescoreError::InvalidResponse(message.into()))
    }

    fn skip_whitespace(&mut self) -> &'a str {
        self.rest = self.rest.trim_start_matches([' ', '\t', '\n', '\r']);
        self.rest
    }

    fn eat(&mut self, token: &str) -> bool {
        if let Some(rest) = self.skip_whitespace().strip_prefix(token) {
            self.rest = rest;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, token: &str) -> Result<(), RescoreError> {
        if self.eat(token) {
            Ok(())
        } else {
            Err(RescoreError::InvalidResponse(format!("expected {token:?}")))
        }
    }

    fn object(
        &mut self,
        mut member: impl FnMut(&mut Self, &str) -> Result<(), RescoreError>,
    ) -> Result<(), RescoreError> {
        self.expect("{")?;
        if self.eat("}") {
            return Ok(());
        }
        let mut keys = HashSet::new();
        loop {
            let name = self.string()?;
            if keys.contains(&name) {
                return Err(invalid_field("duplicate", &name));
            }
            self.expect(":")?;
            member(self, &name)?;
            keys.insert(name);
            if self.eat("}") {
                return Ok(());
            }
            self.expect(",")?;
        }
    }

    fn array<T>(
        &mut self,
        mut item: impl FnMut(&mut Self) -> Result<T, RescoreError>,
    ) -> Result<Vec<T>, RescoreError> {
        self.expect("[")?;
        let mut values = Vec::new();
        if self.eat("]") {
            return Ok(values);
        }
        loop {
            values.push(item(self)?);
            if self.eat("]") {
                return Ok(values);
            }
            self.expect(",")?;
        }
    }

    fn next_char(&mut self) -> Option<char> {
        let ch = self.rest.chars().next()?;
        self.rest = &self.rest[ch.len_utf8()..];
        Some(ch)
    }

    fn string(&mut self) -> Result<String, RescoreError> {
        self.expect("\"")?;
        let mut value = String::new();
        loop {
            match self.next_char() {
                Some('"') => return Ok(value),
                Some('\\') => value.push(self.escape()?),
                Some('\u{0}'..='\u{1f}') => return self.error("unescaped control character"),
                Some(ch) => value.push(ch),
                None => return self.error("unterminated string"),
            }
        }
    }

    fn escape(&mut self) -> Result<char, RescoreError> {
        Ok(match self.next_char() {
            Some(ch @ ('"' | '\\' | '/')) => ch,
            Some('b') => '\u{8}',
            Some('f') => '\u{c}',
            Some('n') => '\n',
            Some('r') => '\r',
            Some('t') => '\t',
            Some('u') => {
                let mut code = self.hex_escape()?;
                if (0xd800..=0xdbff).contains(&code) {
                    self.rest = self.rest.strip_prefix("\\u").ok_or_else(|| {
                        RescoreError::InvalidResponse("missing low surrogate".into())
                    })?;
                    let low = self.hex_escape()?;
                    if !(0xdc00..=0xdfff).contains(&low) {
                        return self.error("invalid low surrogate");
                    }
                    code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                }
                char::from_u32(code)
                    .ok_or_else(|| RescoreError::InvalidResponse("invalid Unicode scalar".into()))?
            }
            _ => return self.error("invalid string escape"),
        })
    }

    fn hex_escape(&mut self) -> Result<u32, RescoreError> {
        let digits = self
            .rest
            .get(..4)
            .filter(|text| text.bytes().all(|byte| byte.is_ascii_hexdigit()));
        let Some(code) = digits.and_then(|text| u32::from_str_radix(text, 16).ok()) else {
            return self.error("invalid Unicode escape");
        };
        self.rest = &self.rest[4..];
        Ok(code)
    }

    fn number_token(&mut self) -> Result<&'a str, RescoreError> {
        let start = self.skip_whitespace();
        self.rest = self.rest.strip_prefix('-').unwrap_or(self.rest);
        if let Some(rest) = self.rest.strip_prefix('0') {
            self.rest = rest;
        } else {
            self.digits()?;
        }
        if let Some(rest) = self.rest.strip_prefix('.') {
            self.rest = rest;
            self.digits()?;
        }
        if let Some(rest) = self.rest.strip_prefix(['e', 'E']) {
            self.rest = rest.strip_prefix(['-', '+']).unwrap_or(rest);
            self.digits()?;
        }
        Ok(&start[..start.len() - self.rest.len()])
    }

    fn digits(&mut self) -> Result<(), RescoreError> {
        let rest = self.rest.trim_start_matches(|c: char| c.is_ascii_digit());
        if rest.len() == self.rest.len() {
            return self.error("expected JSON number digits");
        }
        self.rest = rest;
        Ok(())
    }

    fn finite_number(&mut self) -> Result<f64, RescoreError> {
        match self.number_token()?.parse::<f64>() {
            Ok(value) if value.is_finite() => Ok(value),
            _ => self.error("non-finite or invalid prediction number"),
        }
    }

    fn atom_id(&mut self) -> Result<u64, RescoreError> {
        self.number_token()?.parse().map_err(|_| {
            RescoreError::InvalidResponse("atom_id must be an unsigned 64-bit integer".into())
        })
    }
}
