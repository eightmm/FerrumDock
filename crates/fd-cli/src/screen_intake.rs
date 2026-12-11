//! Bounded streaming intake for screening: JSONL task lists and multi-record
//! SDF ligand files (P1 #17).
//!
//! Design rules:
//! * **Bounded memory.** Lines are read through `fill_buf` with a hard cap, so
//!   a source without newlines cannot grow a buffer past `max_line_bytes`.
//!   Record, record-count and total-byte limits stop reading at the first
//!   violation, not after the source is exhausted.
//! * **Fail closed.** The first malformed record aborts the stream with its
//!   line number; there is no skip-and-continue mode, and an iterator that has
//!   failed yields nothing further.
//! * **Preflight.** [`preflight_jsonl`] / [`preflight_sdf`] validate a whole
//!   source (including duplicate task ids) before any work is scheduled. A
//!   later streaming pass can be bound to that report and fails with
//!   [`IntakeErrorKind::SourceChanged`] if the bytes differ.
//! * **Backpressure.** [`BoundedIntake`] reads from the source only when it
//!   has credit; it never reads ahead more than one held record. Credit is
//!   returned by releasing the batch ticket.
//!
//! [`SmilesRows`] reads `.smi` libraries with an explicit convention: one
//! physical line per row, `SMILES` or `SMILES<TAB>label`. Syntactic and UTF-8
//! row errors are yielded as rejected rows and reading continues; hard
//! byte/count/line/I/O failures end the stream with a terminal boundary.
//!
//! Task ids must be 1..=64 of `[A-Za-z0-9._-]`, not `.` or `..`, and are
//! compared ASCII-case-insensitively because they become directory names that
//! collide on case-insensitive filesystems.
//!
//! The JSONL task schema matches `ferrumdock screen`'s manifest entries
//! (`task_id`, `receptor`, `ligand`, one of `box_json` / `box`, optional
//! `seed`, `exhaustiveness`, `mc_steps`, `local_evals`, `num_modes`); this
//! module only parses and validates it and does not run anything. The
//! fingerprint is FNV-1a: it detects accidental change, not tampering.

use std::collections::HashMap;
use std::fmt;
use std::io::{self, BufRead};
use std::path::{Component, Path, PathBuf};

const MAX_JSON_DEPTH: usize = 8;

// ------------------------------------------------------------------ errors

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntakeErrorKind {
    Io(String),
    LineTooLong {
        limit: usize,
    },
    TotalBytesExceeded {
        limit: u64,
    },
    TooManyRecords {
        limit: u64,
    },
    RecordTooLarge {
        limit: usize,
    },
    InvalidUtf8,
    BlankLine,
    InvalidJson(&'static str),
    JsonTooDeep,
    NotAnObject,
    UnknownKey(String),
    DuplicateKey(String),
    MissingField(&'static str),
    WrongType(&'static str),
    InvalidValue(&'static str),
    InvalidTaskId(String),
    InvalidBox(String),
    InvalidPath {
        field: &'static str,
    },
    DuplicateTaskId {
        id: String,
        first_line: u64,
    },
    /// The source differs from the preflight report it was bound to.
    SourceChanged,
    MalformedSdf(&'static str),
    UnterminatedSdfRecord,
    InvalidLimits(&'static str),
    /// One record can never fit the in-flight byte limit.
    RecordExceedsInflightLimit {
        bytes: usize,
        limit: usize,
    },
    ForeignTicket,
    UnreleasedBatches {
        items: usize,
        bytes: usize,
    },
    /// `finish` was called before the source was fully delivered.
    SourceNotExhausted,
    /// The intake already failed; it yields no further batches.
    Aborted,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntakeError {
    pub kind: IntakeErrorKind,
    /// 1-based line of the offending record, when known.
    pub line: Option<u64>,
}

impl IntakeError {
    fn at(kind: IntakeErrorKind, line: u64) -> Self {
        Self {
            kind,
            line: Some(line),
        }
    }
    fn bare(kind: IntakeErrorKind) -> Self {
        Self { kind, line: None }
    }
}

impl fmt::Display for IntakeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.line {
            Some(l) => write!(f, "intake error at line {l}: {:?}", self.kind),
            None => write!(f, "intake error: {:?}", self.kind),
        }
    }
}

impl std::error::Error for IntakeError {}

// ------------------------------------------------------------------ limits

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntakeLimits {
    /// Longest accepted line, excluding the newline.
    pub max_line_bytes: usize,
    /// Largest accepted SDF record (all its lines).
    pub max_record_bytes: usize,
    pub max_records: u64,
    pub max_total_bytes: u64,
}

impl Default for IntakeLimits {
    fn default() -> Self {
        Self {
            max_line_bytes: 64 * 1024,
            max_record_bytes: 16 * 1024 * 1024,
            max_records: 1_000_000,
            max_total_bytes: 1 << 30,
        }
    }
}

impl IntakeLimits {
    pub fn validate(&self) -> Result<(), IntakeError> {
        let ok = self.max_line_bytes > 0
            && self.max_record_bytes >= self.max_line_bytes
            && self.max_records > 0
            && self.max_total_bytes > 0;
        if ok {
            Ok(())
        } else {
            Err(IntakeError::bare(IntakeErrorKind::InvalidLimits(
                "limits must be positive and max_record_bytes >= max_line_bytes",
            )))
        }
    }
}

// ----------------------------------------------------------- line reading

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

struct LineSource<R: BufRead> {
    reader: R,
    limits: IntakeLimits,
    buf: Vec<u8>,
    line_no: u64,
    bytes: u64,
    fingerprint: u64,
    /// Whether the last line ended in `\n`, and whether a `\r` was stripped.
    terminated: bool,
    cr_stripped: bool,
}

impl<R: BufRead> LineSource<R> {
    fn new(reader: R, limits: IntakeLimits) -> Result<Self, IntakeError> {
        limits.validate()?;
        Ok(Self {
            reader,
            limits,
            buf: Vec::new(),
            line_no: 0,
            bytes: 0,
            fingerprint: FNV_OFFSET,
            terminated: false,
            cr_stripped: false,
        })
    }

    /// Read the next line into `self.buf` without its `\n` and one trailing
    /// `\r`. `Ok(false)` is end of input. Never buffers more than
    /// `max_line_bytes` of line content.
    fn advance(&mut self) -> Result<bool, IntakeError> {
        self.buf.clear();
        self.terminated = false;
        self.cr_stripped = false;
        let next_line = self.line_no + 1;
        let mut saw_any = false;
        loop {
            let avail = match self.reader.fill_buf() {
                Ok(a) => a,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(IntakeError::at(
                        IntakeErrorKind::Io(e.to_string()),
                        next_line,
                    ))
                }
            };
            if avail.is_empty() {
                break;
            }
            saw_any = true;
            let newline = avail.iter().position(|&b| b == b'\n');
            let take = newline.unwrap_or(avail.len());
            if self.buf.len() + take > self.limits.max_line_bytes {
                return Err(IntakeError::at(
                    IntakeErrorKind::LineTooLong {
                        limit: self.limits.max_line_bytes,
                    },
                    next_line,
                ));
            }
            self.buf.extend_from_slice(&avail[..take]);
            let mut fp = self.fingerprint;
            for &b in &avail[..take] {
                fp = (fp ^ u64::from(b)).wrapping_mul(FNV_PRIME);
            }
            self.bytes += take as u64;
            let mut consume = take;
            if newline.is_some() {
                self.terminated = true;
                fp = (fp ^ u64::from(b'\n')).wrapping_mul(FNV_PRIME);
                self.bytes += 1;
                consume += 1;
            }
            self.fingerprint = fp;
            self.reader.consume(consume);
            if newline.is_some() {
                break;
            }
        }
        if !saw_any {
            return Ok(false);
        }
        if self.bytes > self.limits.max_total_bytes {
            return Err(IntakeError::at(
                IntakeErrorKind::TotalBytesExceeded {
                    limit: self.limits.max_total_bytes,
                },
                next_line,
            ));
        }
        self.line_no = next_line;
        if self.buf.last() == Some(&b'\r') {
            self.buf.pop();
            self.cr_stripped = true;
        }
        Ok(true)
    }
}

// ------------------------------------------------------------- id tracking

fn valid_task_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id != "."
        && id != ".."
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

#[derive(Default)]
struct IdSet {
    seen: HashMap<String, u64>,
}

impl IdSet {
    fn insert(&mut self, id: &str, line: u64) -> Result<(), IntakeError> {
        if !valid_task_id(id) {
            return Err(IntakeError::at(
                IntakeErrorKind::InvalidTaskId(id.to_string()),
                line,
            ));
        }
        match self.seen.entry(id.to_ascii_lowercase()) {
            std::collections::hash_map::Entry::Occupied(e) => Err(IntakeError::at(
                IntakeErrorKind::DuplicateTaskId {
                    id: id.to_string(),
                    first_line: *e.get(),
                },
                line,
            )),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(line);
                Ok(())
            }
        }
    }
}

/// Result of a full validation pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreflightReport {
    pub records: u64,
    pub lines: u64,
    pub bytes: u64,
    pub fingerprint: u64,
}

fn check_expected(
    expected: &Option<PreflightReport>,
    records: u64,
    src_lines: u64,
    src_bytes: u64,
    fingerprint: u64,
) -> Result<(), IntakeError> {
    match expected {
        Some(e)
            if e.records != records
                || e.lines != src_lines
                || e.bytes != src_bytes
                || e.fingerprint != fingerprint =>
        {
            Err(IntakeError::bare(IntakeErrorKind::SourceChanged))
        }
        _ => Ok(()),
    }
}

// -------------------------------------------------------------------- JSON

#[derive(Debug)]
enum Json {
    Null,
    Bool,
    Num(String),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn bad<T>(&self, why: &'static str) -> Result<T, IntakeErrorKind> {
        Err(IntakeErrorKind::InvalidJson(why))
    }

    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t') {
            self.i += 1;
        }
    }

    fn parse_document(text: &'a str) -> Result<Json, IntakeErrorKind> {
        let mut p = Self {
            b: text.as_bytes(),
            i: 0,
        };
        let v = p.value(0)?;
        p.ws();
        if p.i != p.b.len() {
            return p.bad("trailing characters after the JSON value");
        }
        Ok(v)
    }

    fn value(&mut self, depth: usize) -> Result<Json, IntakeErrorKind> {
        if depth > MAX_JSON_DEPTH {
            return Err(IntakeErrorKind::JsonTooDeep);
        }
        self.ws();
        let Some(&c) = self.b.get(self.i) else {
            return self.bad("unexpected end of line");
        };
        match c {
            b'{' => self.object(depth),
            b'[' => self.array(depth),
            b'"' => Ok(Json::Str(self.string()?)),
            b't' => self.literal("true", Json::Bool),
            b'f' => self.literal("false", Json::Bool),
            b'n' => self.literal("null", Json::Null),
            b'-' | b'0'..=b'9' => self.number(),
            _ => self.bad("unexpected character"),
        }
    }

    fn literal(&mut self, word: &str, v: Json) -> Result<Json, IntakeErrorKind> {
        if self.b[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            self.bad("invalid literal")
        }
    }

    fn number(&mut self) -> Result<Json, IntakeErrorKind> {
        let start = self.i;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        let digits = |p: &mut Self| {
            let s = p.i;
            while p.i < p.b.len() && p.b[p.i].is_ascii_digit() {
                p.i += 1;
            }
            p.i - s
        };
        match self.b.get(self.i) {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                digits(self);
            }
            _ => return self.bad("invalid number"),
        }
        if self.b.get(self.i) == Some(&b'.') {
            self.i += 1;
            if digits(self) == 0 {
                return self.bad("invalid number");
            }
        }
        if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if digits(self) == 0 {
                return self.bad("invalid number");
            }
        }
        Ok(Json::Num(
            String::from_utf8_lossy(&self.b[start..self.i]).into_owned(),
        ))
    }

    fn hex4(&mut self) -> Result<u32, IntakeErrorKind> {
        let Some(h) = self.b.get(self.i..self.i + 4) else {
            return self.bad("truncated \\u escape");
        };
        let mut v = 0u32;
        for &c in h {
            let d = (c as char)
                .to_digit(16)
                .ok_or(IntakeErrorKind::InvalidJson("invalid \\u escape"))?;
            v = v * 16 + d;
        }
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, IntakeErrorKind> {
        self.i += 1;
        let mut out = String::new();
        loop {
            let Some(&c) = self.b.get(self.i) else {
                return self.bad("unterminated string");
            };
            match c {
                b'"' => {
                    self.i += 1;
                    return Ok(out);
                }
                0..=0x1f => return self.bad("raw control character in string"),
                b'\\' => {
                    self.i += 1;
                    let Some(&e) = self.b.get(self.i) else {
                        return self.bad("unterminated escape");
                    };
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            let cp = if (0xD800..0xDC00).contains(&hi) {
                                if self.b.get(self.i..self.i + 2) != Some(b"\\u") {
                                    return self.bad("lone high surrogate");
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return self.bad("invalid low surrogate");
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else if (0xDC00..0xE000).contains(&hi) {
                                return self.bad("lone low surrogate");
                            } else {
                                hi
                            };
                            out.push(
                                char::from_u32(cp)
                                    .ok_or(IntakeErrorKind::InvalidJson("invalid code point"))?,
                            );
                        }
                        _ => return self.bad("invalid escape"),
                    }
                }
                _ => {
                    // Input is valid UTF-8 (`&str`), so copy one char.
                    let rest = std::str::from_utf8(&self.b[self.i..])
                        .map_err(|_| IntakeErrorKind::InvalidUtf8)?;
                    let ch = rest.chars().next().expect("non-empty");
                    out.push(ch);
                    self.i += ch.len_utf8();
                }
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Json, IntakeErrorKind> {
        self.i += 1;
        let mut items = Vec::new();
        self.ws();
        if self.b.get(self.i) == Some(&b']') {
            self.i += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.ws();
            match self.b.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(Json::Arr(items));
                }
                _ => return self.bad("expected ',' or ']'"),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, IntakeErrorKind> {
        self.i += 1;
        let mut fields: Vec<(String, Json)> = Vec::new();
        self.ws();
        if self.b.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(Json::Obj(fields));
        }
        loop {
            self.ws();
            if self.b.get(self.i) != Some(&b'"') {
                return self.bad("expected a string key");
            }
            let key = self.string()?;
            if fields.iter().any(|(k, _)| *k == key) {
                return Err(IntakeErrorKind::DuplicateKey(key));
            }
            self.ws();
            if self.b.get(self.i) != Some(&b':') {
                return self.bad("expected ':'");
            }
            self.i += 1;
            let v = self.value(depth + 1)?;
            fields.push((key, v));
            self.ws();
            match self.b.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Json::Obj(fields));
                }
                _ => return self.bad("expected ',' or '}'"),
            }
        }
    }
}

// ------------------------------------------------------------- task records

#[derive(Clone, Debug, PartialEq)]
pub enum IntakeBox {
    JsonFile(PathBuf),
    Explicit { center: [f64; 3], size: [f64; 3] },
}

#[derive(Clone, Debug, PartialEq)]
pub struct TaskRecord {
    /// 0-based position among records.
    pub index: u64,
    /// 1-based source line.
    pub line: u64,
    pub task_id: String,
    pub receptor: PathBuf,
    pub ligand: PathBuf,
    pub search_box: IntakeBox,
    pub seed: Option<u64>,
    pub exhaustiveness: Option<usize>,
    pub mc_steps: Option<usize>,
    pub local_evals: Option<usize>,
    pub num_modes: Option<usize>,
    /// Raw line length, used for backpressure accounting.
    pub source_bytes: usize,
}

fn digits_u64(text: &str, what: &'static str) -> Result<u64, IntakeErrorKind> {
    let canonical = !text.is_empty()
        && text.bytes().all(|b| b.is_ascii_digit())
        && (text == "0" || !text.starts_with('0'));
    if !canonical {
        return Err(IntakeErrorKind::InvalidValue(what));
    }
    text.parse::<u64>()
        .map_err(|_| IntakeErrorKind::InvalidValue(what))
}

fn uint_field(v: &Json, what: &'static str, allow_zero: bool) -> Result<u64, IntakeErrorKind> {
    let n = match v {
        Json::Num(t) => digits_u64(t, what)?,
        Json::Str(t) if what == "seed" => digits_u64(t, what)?,
        _ => return Err(IntakeErrorKind::WrongType(what)),
    };
    if n == 0 && !allow_zero {
        return Err(IntakeErrorKind::InvalidValue(what));
    }
    Ok(n)
}

fn str_field<'a>(v: &'a Json, what: &'static str) -> Result<&'a str, IntakeErrorKind> {
    match v {
        Json::Str(s) => Ok(s),
        _ => Err(IntakeErrorKind::WrongType(what)),
    }
}

fn vec3_field(v: &Json, what: &'static str) -> Result<[f64; 3], IntakeErrorKind> {
    let Json::Arr(items) = v else {
        return Err(IntakeErrorKind::WrongType(what));
    };
    let [x, y, z] = items.as_slice() else {
        return Err(IntakeErrorKind::InvalidBox(format!(
            "{what} needs 3 numbers"
        )));
    };
    let mut out = [0.0; 3];
    for (slot, item) in out.iter_mut().zip([x, y, z]) {
        let Json::Num(t) = item else {
            return Err(IntakeErrorKind::InvalidBox(format!("{what} needs numbers")));
        };
        let f: f64 = t
            .parse()
            .map_err(|_| IntakeErrorKind::InvalidBox(format!("{what} number")))?;
        if !f.is_finite() {
            return Err(IntakeErrorKind::InvalidBox(format!(
                "{what} must be finite"
            )));
        }
        *slot = f;
    }
    Ok(out)
}

/// Relative paths may not leave the base directory; absolute paths are an
/// explicit declaration. Same rule as the screening manifest.
fn resolve_path(base: &Path, raw: &str, field: &'static str) -> Result<PathBuf, IntakeErrorKind> {
    if raw.is_empty() || raw.contains('\0') {
        return Err(IntakeErrorKind::InvalidPath { field });
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    if path
        .components()
        .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
    {
        return Err(IntakeErrorKind::InvalidPath { field });
    }
    Ok(base.join(path))
}

fn parse_task(
    text: &str,
    base: &Path,
    index: u64,
    line: u64,
    source_bytes: usize,
) -> Result<TaskRecord, IntakeErrorKind> {
    let Json::Obj(fields) = JsonParser::parse_document(text)? else {
        return Err(IntakeErrorKind::NotAnObject);
    };
    let (mut id, mut receptor, mut ligand) = (None, None, None);
    let (mut box_json, mut inline_box) = (None, None);
    let (mut seed, mut exh, mut mc, mut local, mut modes) = (None, None, None, None, None);
    let usize_of = |v: &Json, what| -> Result<usize, IntakeErrorKind> {
        usize::try_from(uint_field(v, what, false)?)
            .map_err(|_| IntakeErrorKind::InvalidValue(what))
    };
    for (key, value) in &fields {
        match key.as_str() {
            "task_id" => id = Some(str_field(value, "task_id")?.to_string()),
            "receptor" => {
                receptor = Some(resolve_path(
                    base,
                    str_field(value, "receptor")?,
                    "receptor",
                )?)
            }
            "ligand" => ligand = Some(resolve_path(base, str_field(value, "ligand")?, "ligand")?),
            "box_json" => {
                box_json = Some(resolve_path(
                    base,
                    str_field(value, "box_json")?,
                    "box_json",
                )?)
            }
            "box" => {
                let Json::Obj(parts) = value else {
                    return Err(IntakeErrorKind::WrongType("box"));
                };
                let (mut center, mut size) = (None, None);
                for (k, v) in parts {
                    match k.as_str() {
                        "center" => center = Some(vec3_field(v, "box.center")?),
                        "size" => size = Some(vec3_field(v, "box.size")?),
                        other => return Err(IntakeErrorKind::UnknownKey(format!("box.{other}"))),
                    }
                }
                let (Some(center), Some(size)) = (center, size) else {
                    return Err(IntakeErrorKind::InvalidBox(
                        "box needs both center and size".into(),
                    ));
                };
                fd_scoring::SearchBox::new(
                    fd_core::Vec3::new(center[0], center[1], center[2]),
                    fd_core::Vec3::new(size[0], size[1], size[2]),
                )
                .map_err(|e| IntakeErrorKind::InvalidBox(e.to_string()))?;
                inline_box = Some(IntakeBox::Explicit { center, size });
            }
            "seed" => seed = Some(uint_field(value, "seed", true)?),
            "exhaustiveness" => exh = Some(usize_of(value, "exhaustiveness")?),
            "mc_steps" => mc = Some(usize_of(value, "mc_steps")?),
            "local_evals" => local = Some(usize_of(value, "local_evals")?),
            "num_modes" => modes = Some(usize_of(value, "num_modes")?),
            other => return Err(IntakeErrorKind::UnknownKey(other.to_string())),
        }
    }
    let task_id = id.ok_or(IntakeErrorKind::MissingField("task_id"))?;
    let search_box = match (box_json, inline_box) {
        (Some(p), None) => IntakeBox::JsonFile(p),
        (None, Some(b)) => b,
        (None, None) => return Err(IntakeErrorKind::MissingField("box_json or box")),
        (Some(_), Some(_)) => {
            return Err(IntakeErrorKind::InvalidBox(
                "provide exactly one of box_json or box".into(),
            ))
        }
    };
    Ok(TaskRecord {
        index,
        line,
        task_id,
        receptor: receptor.ok_or(IntakeErrorKind::MissingField("receptor"))?,
        ligand: ligand.ok_or(IntakeErrorKind::MissingField("ligand"))?,
        search_box,
        seed,
        exhaustiveness: exh,
        mc_steps: mc,
        local_evals: local,
        num_modes: modes,
        source_bytes,
    })
}

/// Streaming JSONL task reader. One JSON object per line; CRLF accepted; a
/// blank line is an error; `\n` at the very end of the file is not a blank
/// line. After any error the iterator is finished.
pub struct JsonlTasks<R: BufRead> {
    src: LineSource<R>,
    base: PathBuf,
    ids: IdSet,
    records: u64,
    expected: Option<PreflightReport>,
    done: bool,
}

impl<R: BufRead> JsonlTasks<R> {
    pub fn new(reader: R, base_dir: &Path, limits: IntakeLimits) -> Result<Self, IntakeError> {
        Ok(Self {
            src: LineSource::new(reader, limits)?,
            base: base_dir.to_path_buf(),
            ids: IdSet::default(),
            records: 0,
            expected: None,
            done: false,
        })
    }

    /// Fail with `SourceChanged` at end of input if the bytes differ from a
    /// previous [`preflight_jsonl`] of the same source.
    pub fn bound_to(mut self, report: PreflightReport) -> Self {
        self.expected = Some(report);
        self
    }

    pub fn fingerprint(&self) -> u64 {
        self.src.fingerprint
    }

    fn step(&mut self) -> Result<Option<TaskRecord>, IntakeError> {
        if !self.src.advance()? {
            check_expected(
                &self.expected,
                self.records,
                self.src.line_no,
                self.src.bytes,
                self.src.fingerprint,
            )?;
            return Ok(None);
        }
        let line = self.src.line_no;
        if self.records >= self.src.limits.max_records {
            return Err(IntakeError::at(
                IntakeErrorKind::TooManyRecords {
                    limit: self.src.limits.max_records,
                },
                line,
            ));
        }
        if self.src.buf.iter().all(u8::is_ascii_whitespace) {
            return Err(IntakeError::at(IntakeErrorKind::BlankLine, line));
        }
        let text = std::str::from_utf8(&self.src.buf)
            .map_err(|_| IntakeError::at(IntakeErrorKind::InvalidUtf8, line))?
            .to_owned();
        let task = parse_task(&text, &self.base, self.records, line, text.len())
            .map_err(|k| IntakeError::at(k, line))?;
        self.ids.insert(&task.task_id, line)?;
        self.records += 1;
        Ok(Some(task))
    }
}

impl<R: BufRead> Iterator for JsonlTasks<R> {
    type Item = Result<TaskRecord, IntakeError>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        match self.step() {
            Ok(Some(t)) => Some(Ok(t)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(e) => {
                self.done = true;
                Some(Err(e))
            }
        }
    }
}

/// Validate an entire JSONL source (every record, every limit, duplicate ids)
/// without keeping the records.
pub fn preflight_jsonl<R: BufRead>(
    reader: R,
    base_dir: &Path,
    limits: IntakeLimits,
) -> Result<PreflightReport, IntakeError> {
    let mut it = JsonlTasks::new(reader, base_dir, limits)?;
    for item in it.by_ref() {
        item?;
    }
    Ok(PreflightReport {
        records: it.records,
        lines: it.src.line_no,
        bytes: it.src.bytes,
        fingerprint: it.src.fingerprint,
    })
}

// --------------------------------------------------------------------- SDF

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SdfIdPolicy {
    /// The molecule title (first line) is the task id and must be valid.
    Title,
    /// `{prefix}{index:08}`; the title is ignored. The prefix must be valid id
    /// characters and short enough.
    Indexed { prefix: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdfRecord {
    pub index: u64,
    /// 1-based line of the record's first line.
    pub line: u64,
    pub task_id: String,
    /// The record text, `\n`-normalized, ending with the line before `$$$$`.
    pub text: String,
}

/// Streaming multi-record SDF reader. A record ends at a line that is exactly
/// `$$$$`; it must contain `M  END`. Input must be UTF-8. A final record
/// without `$$$$` is an error, not silently accepted.
pub struct SdfRecords<R: BufRead> {
    src: LineSource<R>,
    policy: SdfIdPolicy,
    ids: IdSet,
    records: u64,
    expected: Option<PreflightReport>,
    done: bool,
}

impl<R: BufRead> SdfRecords<R> {
    pub fn new(reader: R, policy: SdfIdPolicy, limits: IntakeLimits) -> Result<Self, IntakeError> {
        if let SdfIdPolicy::Indexed { prefix } = &policy {
            let ok = prefix.len() <= 55
                && prefix
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
            if !ok {
                return Err(IntakeError::bare(IntakeErrorKind::InvalidLimits(
                    "indexed prefix must be at most 55 id characters",
                )));
            }
        }
        Ok(Self {
            src: LineSource::new(reader, limits)?,
            policy,
            ids: IdSet::default(),
            records: 0,
            expected: None,
            done: false,
        })
    }

    pub fn bound_to(mut self, report: PreflightReport) -> Self {
        self.expected = Some(report);
        self
    }

    fn step(&mut self) -> Result<Option<SdfRecord>, IntakeError> {
        let mut text = String::new();
        let mut first_line = 0;
        let mut has_end = false;
        loop {
            if !self.src.advance()? {
                if text.trim().is_empty() {
                    check_expected(
                        &self.expected,
                        self.records,
                        self.src.line_no,
                        self.src.bytes,
                        self.src.fingerprint,
                    )?;
                    return Ok(None);
                }
                return Err(IntakeError::at(
                    IntakeErrorKind::UnterminatedSdfRecord,
                    first_line,
                ));
            }
            let line_no = self.src.line_no;
            if text.is_empty() && first_line == 0 {
                first_line = line_no;
                if self.records >= self.src.limits.max_records {
                    return Err(IntakeError::at(
                        IntakeErrorKind::TooManyRecords {
                            limit: self.src.limits.max_records,
                        },
                        line_no,
                    ));
                }
            }
            let line = std::str::from_utf8(&self.src.buf)
                .map_err(|_| IntakeError::at(IntakeErrorKind::InvalidUtf8, line_no))?;
            if line == "$$$$" {
                if !has_end {
                    return Err(IntakeError::at(
                        IntakeErrorKind::MalformedSdf("record has no 'M  END' line"),
                        first_line,
                    ));
                }
                break;
            }
            if line.contains('\0') {
                return Err(IntakeError::at(
                    IntakeErrorKind::MalformedSdf("NUL byte in record"),
                    line_no,
                ));
            }
            if text.len() + line.len() + 1 > self.src.limits.max_record_bytes {
                return Err(IntakeError::at(
                    IntakeErrorKind::RecordTooLarge {
                        limit: self.src.limits.max_record_bytes,
                    },
                    first_line,
                ));
            }
            if line.trim_end() == "M  END" {
                has_end = true;
            }
            text.push_str(line);
            text.push('\n');
        }
        let index = self.records;
        let task_id = match &self.policy {
            SdfIdPolicy::Title => text.lines().next().unwrap_or("").trim().to_string(),
            SdfIdPolicy::Indexed { prefix } => format!("{prefix}{index:08}"),
        };
        if text.lines().count() < 4 {
            return Err(IntakeError::at(
                IntakeErrorKind::MalformedSdf("record has fewer than 4 header lines"),
                first_line,
            ));
        }
        self.ids.insert(&task_id, first_line)?;
        self.records += 1;
        Ok(Some(SdfRecord {
            index,
            line: first_line,
            task_id,
            text,
        }))
    }
}

impl<R: BufRead> Iterator for SdfRecords<R> {
    type Item = Result<SdfRecord, IntakeError>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        match self.step() {
            Ok(Some(r)) => Some(Ok(r)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(e) => {
                self.done = true;
                Some(Err(e))
            }
        }
    }
}

pub fn preflight_sdf<R: BufRead>(
    reader: R,
    policy: SdfIdPolicy,
    limits: IntakeLimits,
) -> Result<PreflightReport, IntakeError> {
    let mut it = SdfRecords::new(reader, policy, limits)?;
    for item in it.by_ref() {
        item?;
    }
    Ok(PreflightReport {
        records: it.records,
        lines: it.src.line_no,
        bytes: it.src.bytes,
        fingerprint: it.src.fingerprint,
    })
}

// ------------------------------------------------------------------ SMILES

/// Line terminator of a physical row exactly as it appeared in the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineEnd {
    Lf,
    CrLf,
    /// Final row without a terminator.
    Eof,
}

/// Why one row was rejected. The stream continues after any of these.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SmilesRejection {
    InvalidUtf8,
    BlankLine,
    EmptySmiles,
    /// SMILES field has a non-printable, whitespace or non-ASCII byte.
    InvalidSmilesByte,
    EmptyLabel,
    /// Label has a control character.
    InvalidLabel,
    /// More than one TAB separator.
    TooManyFields,
}

/// Syntactically accepted row content. Chemistry validity is not checked here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmilesRecord {
    pub smiles: String,
    /// Optional second TAB-separated field, kept verbatim as metadata. It is
    /// not required to be unique.
    pub label: Option<String>,
}

/// One physical input row with its exact source identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmilesRow {
    /// 1-based physical line number; blank and rejected rows count.
    pub ordinal: u64,
    /// Byte offset of the row's first byte in the source.
    pub byte_offset: u64,
    /// Length of the physical row including its terminator.
    pub source_bytes: usize,
    pub line_end: LineEnd,
    /// Lowercase SHA-256 of the exact physical row bytes, terminator included.
    pub source_sha256: String,
    pub record: Result<SmilesRecord, SmilesRejection>,
}

/// Position after the last fully read row; a resume can start here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SmilesBoundary {
    pub rows: u64,
    pub bytes: u64,
}

fn parse_smiles_line(buf: &[u8]) -> Result<SmilesRecord, SmilesRejection> {
    let line = std::str::from_utf8(buf).map_err(|_| SmilesRejection::InvalidUtf8)?;
    if line.trim().is_empty() {
        return Err(SmilesRejection::BlankLine);
    }
    let (smiles, label) = match line.split_once('\t') {
        Some((s, l)) => (s, Some(l)),
        None => (line, None),
    };
    if smiles.is_empty() {
        return Err(SmilesRejection::EmptySmiles);
    }
    if !smiles.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(SmilesRejection::InvalidSmilesByte);
    }
    if let Some(l) = label {
        if l.contains('\t') {
            return Err(SmilesRejection::TooManyFields);
        }
        if l.is_empty() {
            return Err(SmilesRejection::EmptyLabel);
        }
        if l.chars().any(char::is_control) {
            return Err(SmilesRejection::InvalidLabel);
        }
    }
    Ok(SmilesRecord {
        smiles: smiles.to_string(),
        label: label.map(str::to_string),
    })
}

/// Streaming `.smi` reader. Memory is bounded by `max_line_bytes`; there is
/// no id set, so duplicate SMILES/labels are separate rows. After an `Err`
/// (line/total-byte/row-count limit or I/O) the iterator yields nothing more
/// and [`SmilesRows::boundary`] reports the last complete row.
///
/// `boundary()` is only the *decoded* position: rows already returned by the
/// iterator. It is not a persisted or emitted checkpoint. Under
/// [`BoundedIntake`], rows buffered in an aborted partial batch (or held but
/// not yet delivered) are already counted in the boundary yet were never
/// handed to a consumer, so a resume must start from the consumer's durable
/// terminal-row record, not from this value.
pub struct SmilesRows<R: BufRead> {
    src: LineSource<R>,
    scratch: Vec<u8>,
    rows: u64,
    boundary: SmilesBoundary,
    done: bool,
}

impl<R: BufRead> SmilesRows<R> {
    pub fn new(reader: R, limits: IntakeLimits) -> Result<Self, IntakeError> {
        Ok(Self {
            src: LineSource::new(reader, limits)?,
            scratch: Vec::new(),
            rows: 0,
            boundary: SmilesBoundary::default(),
            done: false,
        })
    }

    pub fn boundary(&self) -> SmilesBoundary {
        self.boundary
    }

    fn step(&mut self) -> Result<Option<SmilesRow>, IntakeError> {
        let byte_offset = self.src.bytes;
        if !self.src.advance()? {
            return Ok(None);
        }
        let ordinal = self.src.line_no;
        if self.rows >= self.src.limits.max_records {
            return Err(IntakeError::at(
                IntakeErrorKind::TooManyRecords {
                    limit: self.src.limits.max_records,
                },
                ordinal,
            ));
        }
        self.scratch.clear();
        self.scratch.extend_from_slice(&self.src.buf);
        if self.src.cr_stripped {
            self.scratch.push(b'\r');
        }
        let line_end = match (self.src.terminated, self.src.cr_stripped) {
            (false, _) => LineEnd::Eof, // any stripped CR stays in `scratch`
            (true, false) => LineEnd::Lf,
            (true, true) => LineEnd::CrLf,
        };
        if self.src.terminated {
            self.scratch.push(b'\n');
        }
        let row = SmilesRow {
            ordinal,
            byte_offset,
            source_bytes: self.scratch.len(),
            line_end,
            source_sha256: fd_chem::sha256_hex(&self.scratch),
            // `LineSource` strips a CR even at an unterminated EOF; for SMILES
            // that CR is row content (a bare terminal CR is not a CRLF), so
            // parse the exact bytes in that case.
            record: parse_smiles_line(if self.src.terminated {
                &self.src.buf
            } else {
                &self.scratch
            }),
        };
        self.rows += 1;
        self.boundary = SmilesBoundary {
            rows: self.rows,
            bytes: self.src.bytes,
        };
        Ok(Some(row))
    }
}

impl<R: BufRead> Iterator for SmilesRows<R> {
    type Item = Result<SmilesRow, IntakeError>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        match self.step() {
            Ok(Some(r)) => Some(Ok(r)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(e) => {
                self.done = true;
                Some(Err(e))
            }
        }
    }
}

// ------------------------------------------------------------ backpressure

pub trait IntakeItem {
    /// Bytes this item holds while in flight.
    fn intake_bytes(&self) -> usize;
}

impl IntakeItem for TaskRecord {
    fn intake_bytes(&self) -> usize {
        self.source_bytes
    }
}

impl IntakeItem for SdfRecord {
    fn intake_bytes(&self) -> usize {
        self.text.len()
    }
}

/// Charges owned memory, not the source length: the fixed record, the digest
/// string and the retained SMILES/label heap. `source_bytes` stays the exact
/// source identity and is not used for credit.
impl IntakeItem for SmilesRow {
    fn intake_bytes(&self) -> usize {
        let record_heap = self.record.as_ref().map_or(0, |r| {
            r.smiles.capacity() + r.label.as_ref().map_or(0, String::capacity)
        });
        std::mem::size_of::<Self>() + self.source_sha256.capacity() + record_heap
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackpressureLimits {
    pub max_batch_items: usize,
    pub max_batch_bytes: usize,
    pub max_inflight_items: usize,
    pub max_inflight_bytes: usize,
}

impl BackpressureLimits {
    pub fn validate(&self) -> Result<(), IntakeError> {
        let ok = self.max_batch_items > 0
            && self.max_batch_bytes > 0
            && self.max_batch_items <= self.max_inflight_items
            && self.max_batch_bytes <= self.max_inflight_bytes;
        if ok {
            Ok(())
        } else {
            Err(IntakeError::bare(IntakeErrorKind::InvalidLimits(
                "batch limits must be positive and not exceed in-flight limits",
            )))
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntakeStats {
    pub items_emitted: u64,
    pub bytes_emitted: u64,
    pub batches_emitted: u64,
    /// Polls that returned `Saturated`.
    pub saturated_polls: u64,
    pub max_inflight_items: usize,
    pub max_inflight_bytes: usize,
}

/// Credit for one batch; return it with [`BoundedIntake::release`]. Not
/// `Clone`, so a batch cannot be released twice.
#[must_use = "an unreleased batch keeps its backpressure credit"]
#[derive(Debug)]
pub struct BatchTicket {
    intake_id: u64,
    items: usize,
    bytes: usize,
}

#[derive(Debug)]
pub struct Batch<T> {
    pub items: Vec<T>,
    pub ticket: BatchTicket,
}

#[derive(Debug)]
pub enum Poll<T> {
    Ready(Batch<T>),
    /// No credit: release outstanding batches, then poll again. Nothing was
    /// read from the source.
    Saturated {
        inflight_items: usize,
        inflight_bytes: usize,
    },
    /// The source is finished (outstanding batches may still be in flight).
    Exhausted,
}

static NEXT_INTAKE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Pulls batches from a record iterator under item and byte credit. The
/// source is read lazily, only while credit exists, and at most one record is
/// held back between polls.
pub struct BoundedIntake<I, T>
where
    I: Iterator<Item = Result<T, IntakeError>>,
    T: IntakeItem,
{
    source: I,
    limits: BackpressureLimits,
    id: u64,
    held: Option<T>,
    inflight_items: usize,
    inflight_bytes: usize,
    exhausted: bool,
    failed: bool,
    stats: IntakeStats,
}

impl<I, T> BoundedIntake<I, T>
where
    I: Iterator<Item = Result<T, IntakeError>>,
    T: IntakeItem,
{
    pub fn new(source: I, limits: BackpressureLimits) -> Result<Self, IntakeError> {
        limits.validate()?;
        Ok(Self {
            source,
            limits,
            id: NEXT_INTAKE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            held: None,
            inflight_items: 0,
            inflight_bytes: 0,
            exhausted: false,
            failed: false,
            stats: IntakeStats::default(),
        })
    }

    pub fn stats(&self) -> IntakeStats {
        self.stats
    }
    pub fn inflight(&self) -> (usize, usize) {
        (self.inflight_items, self.inflight_bytes)
    }

    fn fail<X>(&mut self, e: IntakeError) -> Result<X, IntakeError> {
        self.failed = true;
        Err(e)
    }

    pub fn poll_batch(&mut self) -> Result<Poll<T>, IntakeError> {
        if self.failed {
            return Err(IntakeError::bare(IntakeErrorKind::Aborted));
        }
        let avail_items = self.limits.max_inflight_items - self.inflight_items;
        let avail_bytes = self.limits.max_inflight_bytes - self.inflight_bytes;
        let item_cap = self.limits.max_batch_items.min(avail_items);
        let byte_cap = self.limits.max_batch_bytes.min(avail_bytes);

        if self.exhausted && self.held.is_none() {
            return Ok(Poll::Exhausted);
        }
        // No credit for even one more item: do not touch the source.
        let held_bytes = self.held.as_ref().map(IntakeItem::intake_bytes);
        let blocked = item_cap == 0 || byte_cap == 0 || held_bytes.is_some_and(|b| b > byte_cap);
        if blocked {
            self.stats.saturated_polls += 1;
            return Ok(Poll::Saturated {
                inflight_items: self.inflight_items,
                inflight_bytes: self.inflight_bytes,
            });
        }

        let mut items: Vec<T> = Vec::new();
        let mut bytes = 0usize;
        while items.len() < item_cap {
            let next = match self.held.take() {
                Some(h) => h,
                None => {
                    if self.exhausted {
                        break;
                    }
                    match self.source.next() {
                        None => {
                            self.exhausted = true;
                            break;
                        }
                        Some(Err(e)) => return self.fail(e),
                        Some(Ok(item)) => item,
                    }
                }
            };
            let b = next.intake_bytes();
            if b > self.limits.max_inflight_bytes {
                return self.fail(IntakeError::bare(
                    IntakeErrorKind::RecordExceedsInflightLimit {
                        bytes: b,
                        limit: self.limits.max_inflight_bytes,
                    },
                ));
            }
            if b > self.limits.max_batch_bytes {
                return self.fail(IntakeError::bare(
                    IntakeErrorKind::RecordExceedsInflightLimit {
                        bytes: b,
                        limit: self.limits.max_batch_bytes,
                    },
                ));
            }
            if bytes + b > byte_cap {
                self.held = Some(next);
                break;
            }
            bytes += b;
            items.push(next);
        }
        if items.is_empty() {
            return if self.exhausted && self.held.is_none() {
                Ok(Poll::Exhausted)
            } else {
                self.stats.saturated_polls += 1;
                Ok(Poll::Saturated {
                    inflight_items: self.inflight_items,
                    inflight_bytes: self.inflight_bytes,
                })
            };
        }
        self.inflight_items += items.len();
        self.inflight_bytes += bytes;
        self.stats.items_emitted += items.len() as u64;
        self.stats.bytes_emitted += bytes as u64;
        self.stats.batches_emitted += 1;
        self.stats.max_inflight_items = self.stats.max_inflight_items.max(self.inflight_items);
        self.stats.max_inflight_bytes = self.stats.max_inflight_bytes.max(self.inflight_bytes);
        let ticket = BatchTicket {
            intake_id: self.id,
            items: items.len(),
            bytes,
        };
        Ok(Poll::Ready(Batch { items, ticket }))
    }

    /// Return a batch's credit.
    pub fn release(&mut self, ticket: BatchTicket) -> Result<(), IntakeError> {
        if ticket.intake_id != self.id {
            return Err(IntakeError::bare(IntakeErrorKind::ForeignTicket));
        }
        self.inflight_items -= ticket.items;
        self.inflight_bytes -= ticket.bytes;
        Ok(())
    }

    /// End the intake. Fails if batches are still in flight or the source was
    /// not fully delivered.
    pub fn finish(self) -> Result<IntakeStats, IntakeError> {
        if self.inflight_items != 0 || self.inflight_bytes != 0 {
            return Err(IntakeError::bare(IntakeErrorKind::UnreleasedBatches {
                items: self.inflight_items,
                bytes: self.inflight_bytes,
            }));
        }
        if !self.exhausted || self.held.is_some() {
            return Err(IntakeError::bare(IntakeErrorKind::SourceNotExhausted));
        }
        Ok(self.stats)
    }
}
