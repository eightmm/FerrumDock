//! Persistent hierarchical cache primitives (P1 #13).
//!
//! Keys are parent-chained SHA-256 digests over length-prefixed, tagged fields,
//! so invalidating a parent invalidates every child. Entries are a versioned
//! little-endian container with a trailing SHA-256 over all preceding bytes.
//! There are three persistable levels. Device-resident (VRAM) state is rebuilt
//! per process and has no persisted level by design.
//!
//! A damaged, truncated, mismatched or wrong-schema file is reported as
//! [`CacheLookup::Corrupt`]; it is never returned as data and never silently
//! treated as absent. Callers choose to rebuild and overwrite it.
//!
//! The cache stores bytes and never changes what a computation returns. A
//! cache key authenticates inputs, not producers: it is not a defense against
//! an attacker who can write the cache directory.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Version of the key derivation and the entry container. Bump on any change
/// to either; old entries then fail as [`CacheError::SchemaMismatch`].
pub const CACHE_SCHEMA_VERSION: u32 = 1;
const ENTRY_MAGIC: &[u8; 8] = b"FDCACHE\x01";
/// Upper bound on a single payload accepted by decode and put.
pub const MAX_PAYLOAD_BYTES: u64 = 1 << 32;

// ---------------------------------------------------------------- SHA-256

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// A 32-byte SHA-256 digest with lowercase-hex `Display`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Digest256([u8; 32]);

impl Digest256 {
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
    /// Parse exactly 64 lowercase hex digits.
    pub fn from_hex(text: &str) -> Option<Self> {
        let b = text.as_bytes();
        if b.len() != 64 {
            return None;
        }
        let mut out = [0u8; 32];
        for (i, pair) in b.chunks_exact(2).enumerate() {
            let hi = hex_val(pair[0])?;
            let lo = hex_val(pair[1])?;
            out[i] = (hi << 4) | lo;
        }
        Some(Self(out))
    }
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    }
}

impl fmt::Display for Digest256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Digest256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest256({self})")
    }
}

/// Streaming SHA-256 (FIPS 180-4).
pub(crate) struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total: u64,
}

impl Sha256 {
    pub(crate) fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total: 0,
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len < 64 {
                return;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        let mut chunks = data.chunks_exact(64);
        for block in &mut chunks {
            let mut b = [0u8; 64];
            b.copy_from_slice(block);
            self.compress(&b);
        }
        let rest = chunks.remainder();
        self.buf[..rest.len()].copy_from_slice(rest);
        self.buf_len = rest.len();
    }

    pub(crate) fn finish(mut self) -> Digest256 {
        let bit_len = self.total.wrapping_mul(8);
        let mut pad = vec![0x80u8];
        let used = (self.buf_len + 1) % 64;
        let zeros = if used <= 56 { 56 - used } else { 120 - used };
        pad.extend(std::iter::repeat(0u8).take(zeros));
        pad.extend_from_slice(&bit_len.to_be_bytes());
        let total = self.total;
        self.update(&pad);
        self.total = total;
        debug_assert_eq!(self.buf_len, 0);
        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        Digest256(out)
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, v) in self.h.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(v);
        }
    }
}

/// SHA-256 of `data`.
pub fn sha256(data: &[u8]) -> Digest256 {
    let mut s = Sha256::new();
    s.update(data);
    s.finish()
}

/// SHA-256 of the bytes read to EOF, using fixed-size scratch.
pub fn sha256_reader(mut reader: impl Read) -> io::Result<Digest256> {
    let mut digest = Sha256::new();
    let mut bytes = [0; 64 * 1024];
    loop {
        match reader.read(&mut bytes) {
            Ok(0) => return Ok(digest.finish()),
            Ok(count) => digest.update(&bytes[..count]),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
}

// ------------------------------------------------------------------ errors

#[derive(Debug)]
pub enum CacheError {
    Io(io::Error),
    /// The key field is not usable (for example a non-finite float).
    InvalidKeyField(&'static str),
    SchemaMismatch {
        found: u32,
        expected: u32,
    },
    PayloadTooLarge {
        bytes: u64,
        limit: u64,
    },
    /// Eviction or lookup met a path that is not a regular cache file.
    UnexpectedPath(PathBuf),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "cache I/O error: {e}"),
            Self::InvalidKeyField(t) => write!(f, "invalid cache key field `{t}`"),
            Self::SchemaMismatch { found, expected } => {
                write!(f, "cache schema {found} != expected {expected}")
            }
            Self::PayloadTooLarge { bytes, limit } => {
                write!(f, "cache payload {bytes} bytes exceeds limit {limit}")
            }
            Self::UnexpectedPath(p) => write!(f, "unexpected cache path {}", p.display()),
        }
    }
}

impl std::error::Error for CacheError {}

impl From<io::Error> for CacheError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// Why a stored entry was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CorruptReason {
    BadMagic,
    Truncated,
    TrailingBytes,
    ChecksumMismatch,
    SchemaMismatch { found: u32, expected: u32 },
    KeyMismatch,
    LevelMismatch,
    InvalidField(&'static str),
}

/// Result of a lookup. `Corrupt` is distinct from `Miss` on purpose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheLookup {
    Hit(CacheEntry),
    Miss,
    Corrupt(CorruptReason),
}

/// What happened for one level of a build-or-load, for run manifests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheOutcome {
    Hit,
    Miss,
    /// A rejected entry was replaced with a freshly built one.
    Rebuilt,
}

// --------------------------------------------------------------- key chain

/// Persistable levels. Device state is intentionally absent: it lives in
/// VRAM for one process only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CacheLevel {
    /// Raw input bytes to a parsed/prepared representation.
    Input,
    /// Prepared and typed molecule.
    Chemistry,
    /// Receptor grid maps.
    Grid,
}

impl CacheLevel {
    const fn code(self) -> u8 {
        match self {
            Self::Input => 1,
            Self::Chemistry => 2,
            Self::Grid => 3,
        }
    }
    const fn dir(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Chemistry => "chemistry",
            Self::Grid => "grid",
        }
    }
    fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Input),
            2 => Some(Self::Chemistry),
            3 => Some(Self::Grid),
            _ => None,
        }
    }
}

/// Builds a domain-separated, unambiguous key. Every field is
/// `tag-len | tag | kind | value`, so no two field sequences share an encoding.
pub struct CacheKeyBuilder {
    hasher: Sha256,
}

impl CacheKeyBuilder {
    pub fn new(level: CacheLevel) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"fd-cache\0");
        hasher.update(&CACHE_SCHEMA_VERSION.to_le_bytes());
        hasher.update(&[level.code()]);
        Self { hasher }
    }

    fn field(&mut self, tag: &'static str, kind: u8, value: &[u8]) {
        self.hasher.update(&(tag.len() as u32).to_le_bytes());
        self.hasher.update(tag.as_bytes());
        self.hasher.update(&[kind]);
        self.hasher.update(&(value.len() as u64).to_le_bytes());
        self.hasher.update(value);
    }

    pub fn parent(mut self, parent: &Digest256) -> Self {
        self.field("parent", b'p', parent.as_bytes());
        self
    }
    pub fn bytes(mut self, tag: &'static str, value: &[u8]) -> Self {
        self.field(tag, b'b', value);
        self
    }
    pub fn str(mut self, tag: &'static str, value: &str) -> Self {
        self.field(tag, b's', value.as_bytes());
        self
    }
    pub fn u64(mut self, tag: &'static str, value: u64) -> Self {
        self.field(tag, b'u', &value.to_le_bytes());
        self
    }
    /// Finite floats only; `-0.0` and `0.0` give the same key.
    pub fn f64(mut self, tag: &'static str, value: f64) -> Result<Self, CacheError> {
        if !value.is_finite() {
            return Err(CacheError::InvalidKeyField(tag));
        }
        let canonical = if value == 0.0 { 0.0 } else { value };
        self.field(tag, b'f', &canonical.to_bits().to_le_bytes());
        Ok(self)
    }
    pub fn finish(self) -> Digest256 {
        self.hasher.finish()
    }
}

// ------------------------------------------------------------------ entries

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheEntry {
    pub level: CacheLevel,
    pub key: Digest256,
    pub parent: Option<Digest256>,
    pub payload: Vec<u8>,
}

impl CacheEntry {
    /// `magic | schema u32 | level u8 | key | has_parent u8 | parent? |
    /// payload_len u64 | payload | sha256(all preceding bytes)`, little endian.
    pub fn encode(&self) -> Result<Vec<u8>, CacheError> {
        let len = self.payload.len() as u64;
        if len > MAX_PAYLOAD_BYTES {
            return Err(CacheError::PayloadTooLarge {
                bytes: len,
                limit: MAX_PAYLOAD_BYTES,
            });
        }
        let mut out = Vec::with_capacity(self.payload.len() + 128);
        out.extend_from_slice(ENTRY_MAGIC);
        out.extend_from_slice(&CACHE_SCHEMA_VERSION.to_le_bytes());
        out.push(self.level.code());
        out.extend_from_slice(self.key.as_bytes());
        match &self.parent {
            Some(p) => {
                out.push(1);
                out.extend_from_slice(p.as_bytes());
            }
            None => out.push(0),
        }
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&self.payload);
        let digest = sha256(&out);
        out.extend_from_slice(digest.as_bytes());
        Ok(out)
    }

    /// Validate structure and checksum. Key/level binding to the request is
    /// checked by the caller ([`DiskCache::get`]).
    pub fn decode(bytes: &[u8]) -> Result<Self, CorruptReason> {
        if bytes.len() < ENTRY_MAGIC.len() || &bytes[..ENTRY_MAGIC.len()] != ENTRY_MAGIC {
            return Err(CorruptReason::BadMagic);
        }
        if bytes.len() < 8 + 4 + 1 + 32 + 1 + 8 + 32 {
            return Err(CorruptReason::Truncated);
        }
        let (body, sum) = bytes.split_at(bytes.len() - 32);
        if sha256(body).as_bytes() != sum {
            // A short file can fail the checksum before the length check
            // below; report the structural cause when it is evident.
            return Err(CorruptReason::ChecksumMismatch);
        }
        let mut r = Reader::new(body);
        r.take(8).map_err(|_| CorruptReason::Truncated)?;
        let schema = r.u32().map_err(|_| CorruptReason::Truncated)?;
        if schema != CACHE_SCHEMA_VERSION {
            return Err(CorruptReason::SchemaMismatch {
                found: schema,
                expected: CACHE_SCHEMA_VERSION,
            });
        }
        let level = r
            .u8()
            .ok()
            .and_then(CacheLevel::from_code)
            .ok_or(CorruptReason::InvalidField("level"))?;
        let key = r.digest().map_err(|_| CorruptReason::Truncated)?;
        let parent = match r.u8().map_err(|_| CorruptReason::Truncated)? {
            0 => None,
            1 => Some(r.digest().map_err(|_| CorruptReason::Truncated)?),
            _ => return Err(CorruptReason::InvalidField("has_parent")),
        };
        let len = r.u64().map_err(|_| CorruptReason::Truncated)?;
        if len > MAX_PAYLOAD_BYTES {
            return Err(CorruptReason::InvalidField("payload_len"));
        }
        let len = usize::try_from(len).map_err(|_| CorruptReason::InvalidField("payload_len"))?;
        let payload = r.take(len).map_err(|_| CorruptReason::Truncated)?.to_vec();
        if r.remaining() != 0 {
            return Err(CorruptReason::TrailingBytes);
        }
        Ok(Self {
            level,
            key,
            parent,
            payload,
        })
    }
}

// ------------------------------------------------------------------- store

pub trait CacheStore: Send + Sync {
    fn get(&self, level: CacheLevel, key: &Digest256) -> Result<CacheLookup, CacheError>;
    fn put(&self, entry: &CacheEntry) -> Result<(), CacheError>;
    fn evict(&self, policy: &EvictionPolicy) -> Result<EvictionReport, CacheError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvictionPolicy {
    pub max_bytes: u64,
    pub max_age: Option<Duration>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvictionReport {
    pub removed_files: usize,
    pub removed_bytes: u64,
    pub remaining_bytes: u64,
}

/// `root/<level>/<first-2-hex>/<64-hex>.fdc`. Writes are temp file, fsync,
/// rename, so a reader sees the old file or the complete new one.
#[derive(Clone, Debug)]
pub struct DiskCache {
    root: PathBuf,
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
const ENTRY_EXT: &str = "fdc";

impl DiskCache {
    pub fn open(root: impl Into<PathBuf>) -> Result<Self, CacheError> {
        let root = root.into();
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn entry_path(&self, level: CacheLevel, key: &Digest256) -> PathBuf {
        let hex = key.to_string();
        self.root
            .join(level.dir())
            .join(&hex[..2])
            .join(format!("{hex}.{ENTRY_EXT}"))
    }

    /// Return the cached payload or build, store and return it.
    /// A corrupt entry is replaced and reported as [`CacheOutcome::Rebuilt`].
    pub fn get_or_build<F>(
        &self,
        level: CacheLevel,
        key: &Digest256,
        parent: Option<Digest256>,
        build: F,
    ) -> Result<(Vec<u8>, CacheOutcome), CacheError>
    where
        F: FnOnce() -> Result<Vec<u8>, CacheError>,
    {
        let outcome = match self.get(level, key)? {
            CacheLookup::Hit(entry) => return Ok((entry.payload, CacheOutcome::Hit)),
            CacheLookup::Miss => CacheOutcome::Miss,
            CacheLookup::Corrupt(_) => CacheOutcome::Rebuilt,
        };
        let payload = build()?;
        self.put(&CacheEntry {
            level,
            key: *key,
            parent,
            payload: payload.clone(),
        })?;
        Ok((payload, outcome))
    }

    fn collect_files(&self) -> Result<Vec<(PathBuf, u64, SystemTime)>, CacheError> {
        let mut files = Vec::new();
        for level in [CacheLevel::Input, CacheLevel::Chemistry, CacheLevel::Grid] {
            let ldir = self.root.join(level.dir());
            let Ok(shards) = fs::read_dir(&ldir) else {
                continue;
            };
            for shard in shards {
                let shard = shard?.path();
                if !shard.is_dir() {
                    return Err(CacheError::UnexpectedPath(shard));
                }
                for f in fs::read_dir(&shard)? {
                    let f = f?;
                    let path = f.path();
                    let meta = f.metadata()?;
                    if !meta.is_file() {
                        return Err(CacheError::UnexpectedPath(path));
                    }
                    if path.extension().and_then(|e| e.to_str()) != Some(ENTRY_EXT) {
                        // Leftover temp files are excluded from eviction accounting.
                        continue;
                    }
                    files.push((path, meta.len(), meta.modified()?));
                }
            }
        }
        Ok(files)
    }
}

impl CacheStore for DiskCache {
    fn get(&self, level: CacheLevel, key: &Digest256) -> Result<CacheLookup, CacheError> {
        let path = self.entry_path(level, key);
        let mut file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(CacheLookup::Miss),
            Err(e) => return Err(e.into()),
        };
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(CacheError::UnexpectedPath(path));
        }
        if meta.len() > MAX_PAYLOAD_BYTES + 256 {
            return Ok(CacheLookup::Corrupt(CorruptReason::InvalidField(
                "file_len",
            )));
        }
        let mut bytes = Vec::with_capacity(meta.len() as usize);
        file.read_to_end(&mut bytes)?;
        drop(file);
        let entry = match CacheEntry::decode(&bytes) {
            Ok(e) => e,
            Err(reason) => return Ok(CacheLookup::Corrupt(reason)),
        };
        if entry.level != level {
            return Ok(CacheLookup::Corrupt(CorruptReason::LevelMismatch));
        }
        if &entry.key != key {
            return Ok(CacheLookup::Corrupt(CorruptReason::KeyMismatch));
        }
        // Record use for LRU eviction; a failure is an error, not ignored.
        OpenOptions::new()
            .write(true)
            .open(&path)?
            .set_modified(SystemTime::now())?;
        Ok(CacheLookup::Hit(entry))
    }

    fn put(&self, entry: &CacheEntry) -> Result<(), CacheError> {
        let bytes = entry.encode()?;
        let final_path = self.entry_path(entry.level, &entry.key);
        let dir = final_path
            .parent()
            .ok_or_else(|| CacheError::UnexpectedPath(final_path.clone()))?;
        fs::create_dir_all(dir)?;
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = dir.join(format!(".tmp-{}-{n}-{nanos}", std::process::id()));
        let result = (|| -> Result<(), CacheError> {
            let mut f = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
            fs::rename(&tmp, &final_path)?;
            File::open(dir)?.sync_all()?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
    }

    fn evict(&self, policy: &EvictionPolicy) -> Result<EvictionReport, CacheError> {
        let mut files = self.collect_files()?;
        // Oldest first; path breaks ties so the order is deterministic.
        files.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
        let now = SystemTime::now();
        let mut total: u64 = files.iter().map(|f| f.1).sum();
        let mut report = EvictionReport::default();
        for (path, len, modified) in files {
            let too_old = policy.max_age.is_some_and(|max| {
                now.duration_since(modified)
                    .map(|age| age > max)
                    .unwrap_or(false)
            });
            if total > policy.max_bytes || too_old {
                fs::remove_file(&path)?;
                total -= len;
                report.removed_files += 1;
                report.removed_bytes += len;
            }
        }
        report.remaining_bytes = total;
        Ok(report)
    }
}

// ------------------------------------------------------------ grid payload

/// Versioned little-endian grid maps for the `Grid` level:
/// `magic "FDGRID\0\x01" | dims 3×u32 | origin 3×f64 | spacing f64 |
/// map_count u32 | maps (dims product × f32 each)`. Values must be finite.
#[derive(Clone, Debug, PartialEq)]
pub struct GridPayloadV1 {
    pub dims: [u32; 3],
    pub origin: [f64; 3],
    pub spacing: f64,
    pub maps: Vec<Vec<f32>>,
}

const GRID_MAGIC: &[u8; 8] = b"FDGRID\0\x01";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GridPayloadError {
    BadMagic,
    Truncated,
    TrailingBytes,
    InvalidDims,
    NonFinite,
    MapLengthMismatch,
}

impl fmt::Display for GridPayloadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid grid payload: {self:?}")
    }
}

impl std::error::Error for GridPayloadError {}

impl GridPayloadV1 {
    fn node_count(dims: [u32; 3]) -> Result<usize, GridPayloadError> {
        if dims.contains(&0) {
            return Err(GridPayloadError::InvalidDims);
        }
        dims.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d as usize)
                .ok_or(GridPayloadError::InvalidDims)
        })
    }

    pub fn encode(&self) -> Result<Vec<u8>, GridPayloadError> {
        let nodes = Self::node_count(self.dims)?;
        if !self.spacing.is_finite() || self.spacing <= 0.0 {
            return Err(GridPayloadError::NonFinite);
        }
        if !self.origin.iter().all(|v| v.is_finite()) {
            return Err(GridPayloadError::NonFinite);
        }
        let map_count =
            u32::try_from(self.maps.len()).map_err(|_| GridPayloadError::MapLengthMismatch)?;
        let mut out = Vec::with_capacity(64 + self.maps.len() * nodes * 4);
        out.extend_from_slice(GRID_MAGIC);
        for d in self.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for o in self.origin {
            out.extend_from_slice(&o.to_le_bytes());
        }
        out.extend_from_slice(&self.spacing.to_le_bytes());
        out.extend_from_slice(&map_count.to_le_bytes());
        for map in &self.maps {
            if map.len() != nodes {
                return Err(GridPayloadError::MapLengthMismatch);
            }
            for v in map {
                if !v.is_finite() {
                    return Err(GridPayloadError::NonFinite);
                }
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, GridPayloadError> {
        let mut r = Reader::new(bytes);
        if r.take(8).map_err(|_| GridPayloadError::Truncated)? != GRID_MAGIC {
            return Err(GridPayloadError::BadMagic);
        }
        let t = |_| GridPayloadError::Truncated;
        let dims = [
            r.u32().map_err(t)?,
            r.u32().map_err(t)?,
            r.u32().map_err(t)?,
        ];
        let origin = [
            r.f64().map_err(t)?,
            r.f64().map_err(t)?,
            r.f64().map_err(t)?,
        ];
        let spacing = r.f64().map_err(t)?;
        let map_count = r.u32().map_err(t)? as usize;
        let nodes = Self::node_count(dims)?;
        if !spacing.is_finite() || spacing <= 0.0 || !origin.iter().all(|v| v.is_finite()) {
            return Err(GridPayloadError::NonFinite);
        }
        // Check claimed sizes against the bytes present before allocating.
        let need = nodes
            .checked_mul(4)
            .and_then(|b| b.checked_mul(map_count))
            .ok_or(GridPayloadError::InvalidDims)?;
        if need > r.remaining() {
            return Err(GridPayloadError::Truncated);
        }
        let mut maps = Vec::with_capacity(map_count);
        for _ in 0..map_count {
            let mut map = Vec::with_capacity(nodes);
            for _ in 0..nodes {
                let v = f32::from_le_bytes(r.take(4).map_err(t)?.try_into().unwrap());
                if !v.is_finite() {
                    return Err(GridPayloadError::NonFinite);
                }
                map.push(v);
            }
            maps.push(map);
        }
        if r.remaining() != 0 {
            return Err(GridPayloadError::TrailingBytes);
        }
        Ok(Self {
            dims,
            origin,
            spacing,
            maps,
        })
    }
}

// ------------------------------------------------------------ binary reader

/// Bounds-checked little-endian reader shared with the checkpoint codec.
pub(crate) struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

pub(crate) struct ShortRead;

impl<'a> Reader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    pub(crate) fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }
    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], ShortRead> {
        if n > self.remaining() {
            return Err(ShortRead);
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    pub(crate) fn u8(&mut self) -> Result<u8, ShortRead> {
        Ok(self.take(1)?[0])
    }
    pub(crate) fn u32(&mut self) -> Result<u32, ShortRead> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub(crate) fn u64(&mut self) -> Result<u64, ShortRead> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub(crate) fn f64(&mut self) -> Result<f64, ShortRead> {
        Ok(f64::from_bits(self.u64()?))
    }
    pub(crate) fn digest(&mut self) -> Result<Digest256, ShortRead> {
        Ok(Digest256(self.take(32)?.try_into().unwrap()))
    }
}
