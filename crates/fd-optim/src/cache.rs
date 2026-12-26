//! Domain-separated keys and byte-stream digests used by screen journals.
//! The original tags, lengths, levels and version are part of resume identity.

use fd_core::sha256::Sha256;
use std::fmt;
use std::io::{self, Read};

pub const CACHE_SCHEMA_VERSION: u32 = 1;

// ---------------------------------------------------------------- SHA-256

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
        for (i, pair) in b.as_chunks::<2>().0.iter().enumerate() {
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
        let hex = fd_core::sha256::lower_hex(&self.0);
        f.write_str(std::str::from_utf8(&hex).expect("ASCII hex"))
    }
}

#[test]
fn digest_display_matches_two_digit_hex_for_every_byte() {
    for start in (0..256).step_by(32) {
        let bytes = std::array::from_fn(|i| (start + i) as u8);
        let digest = Digest256::from_bytes(bytes);
        let expected: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(digest.to_string(), expected);
        assert_eq!(Digest256::from_hex(&expected), Some(digest));
    }
}

impl fmt::Debug for Digest256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest256({self})")
    }
}

/// SHA-256 of `data`.
pub fn sha256(data: &[u8]) -> Digest256 {
    Digest256(fd_core::sha256::sha256(data))
}

/// SHA-256 of the bytes read to EOF, using fixed-size scratch.
pub fn sha256_reader(mut reader: impl Read) -> io::Result<Digest256> {
    let mut digest = Sha256::new();
    let mut bytes = [0; 64 * 1024];
    loop {
        match reader.read(&mut bytes) {
            Ok(0) => return Ok(Digest256(digest.finish())),
            Ok(count) => digest.update(&bytes[..count]),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
}

#[derive(Debug)]
pub enum CacheError {
    InvalidKeyField(&'static str),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self::InvalidKeyField(tag) = self;
        write!(f, "invalid cache key field `{tag}`")
    }
}
impl std::error::Error for CacheError {}

/// Domain tags in the v1 key encoding, not on-disk cache stores.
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
        Digest256(self.hasher.finish())
    }
}
