//! Pin the key and digest contracts used by screen journals.
use fd_optim::cache::{
    sha256, sha256_reader, CacheKeyBuilder, CacheLevel, Digest256, CACHE_SCHEMA_VERSION,
};
use std::io::{self, Read};

fn hex(d: Digest256) -> String {
    d.to_string()
}

// ---------------------------------------------------------------- SHA-256

fn sha256_known_vectors() {
    assert_eq!(
        hex(sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex(sha256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex(sha256(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    // Crosses the 55/56/64-byte padding boundaries.
    assert_eq!(
        hex(sha256(&[b'a'; 55])),
        "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
    );
    assert_eq!(
        hex(sha256(&[b'a'; 56])),
        "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"
    );
    assert_eq!(
        hex(sha256(&[b'a'; 64])),
        "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
    );
    assert_eq!(
        hex(sha256(&vec![b'a'; 1_000_000])),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}

/// Serves `data` at most 5 bytes per read, each preceded by one `Interrupted`,
/// then reports EOF or the `end` error.
struct Choppy<'a> {
    data: &'a [u8],
    interrupts: usize,
    reads: usize,
    end: Option<io::ErrorKind>,
}

impl Read for Choppy<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.interrupts == self.reads {
            self.interrupts += 1;
            return Err(io::ErrorKind::Interrupted.into());
        }
        self.reads += 1;
        match (self.data.is_empty(), self.end) {
            (true, Some(kind)) => Err(kind.into()),
            _ => {
                let n = self.data.len().min(buf.len()).min(5);
                buf[..n].copy_from_slice(&self.data[..n]);
                self.data = &self.data[n..];
                Ok(n)
            }
        }
    }
}

#[test]
fn sha256_reader_retries_short_reads_and_propagates_errors() {
    let hex_of = |r: io::Result<Digest256>| hex(r.unwrap());
    // `printf '' | sha256sum` and `head -c N /dev/zero | tr '\0' a | sha256sum`.
    assert_eq!(
        hex_of(sha256_reader(io::empty())),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex_of(sha256_reader(io::repeat(b'a').take(65_536))),
        "bf718b6f653bebc184e1479f1935b8da974d701b893afcf49e701f3e2f9f9c5a"
    );
    assert_eq!(
        hex_of(sha256_reader(io::repeat(b'a').take(65_537))),
        "008ffc88d3c96a9f307524eb361e47c5222a887fc45fa0c1fb8d429c5c23b430"
    );
    // FIPS 180-2 two-block vector, delivered in 5-byte reads with retries.
    let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    let mut choppy = Choppy {
        data: msg,
        interrupts: 0,
        reads: 0,
        end: None,
    };
    assert_eq!(
        hex_of(sha256_reader(&mut choppy)),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert!(choppy.data.is_empty() && choppy.reads > msg.len() / 5);
    assert_eq!(choppy.interrupts, choppy.reads);
    let mut failing = Choppy {
        data: msg,
        interrupts: 0,
        reads: 0,
        end: Some(io::ErrorKind::InvalidData),
    };
    let error = sha256_reader(&mut failing).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(failing.data.is_empty() && failing.interrupts > 1);
}

fn digest_hex_roundtrip_and_rejection() {
    let d = sha256(b"x");
    assert_eq!(Digest256::from_hex(&d.to_string()), Some(d));
    assert_eq!(Digest256::from_hex(&d.to_string().to_uppercase()), None);
    assert_eq!(Digest256::from_hex("ab"), None);
}

// -------------------------------------------------------------------- keys

fn base(level: CacheLevel) -> CacheKeyBuilder {
    CacheKeyBuilder::new(level)
        .bytes("input", b"receptor")
        .str("typing", "xs-v1")
        .u64("precision_bits", 32)
        .f64("spacing", 0.375)
        .unwrap()
}

fn key_golden_pins_encoding() {
    // Changing this value requires bumping CACHE_SCHEMA_VERSION.
    assert_eq!(CACHE_SCHEMA_VERSION, 1);
    let k = base(CacheLevel::Grid).finish();
    assert_eq!(k, base(CacheLevel::Grid).finish());
    assert_eq!(
        hex(k),
        hex(base(CacheLevel::Grid).finish()),
        "deterministic"
    );
    assert_eq!(hex(k).len(), 64);
    // sha256sum of the 127-byte wire preimage of `base(CacheLevel::Grid)`.
    assert_eq!(
        hex(k),
        "1ae7f23bf30dee6376e0197cdd59d7d5d28f09f5347f0c8f1d5f4861d999adc1"
    );
}

fn key_changes_with_every_field_and_level() {
    let reference = base(CacheLevel::Grid).finish();
    let edits: Vec<Digest256> = vec![
        base(CacheLevel::Chemistry).finish(),
        CacheKeyBuilder::new(CacheLevel::Grid)
            .bytes("input", b"receptos")
            .str("typing", "xs-v1")
            .u64("precision_bits", 32)
            .f64("spacing", 0.375)
            .unwrap()
            .finish(),
        CacheKeyBuilder::new(CacheLevel::Grid)
            .bytes("input", b"receptor")
            .str("typing", "xs-v2")
            .u64("precision_bits", 32)
            .f64("spacing", 0.375)
            .unwrap()
            .finish(),
        CacheKeyBuilder::new(CacheLevel::Grid)
            .bytes("input", b"receptor")
            .str("typing", "xs-v1")
            .u64("precision_bits", 64)
            .f64("spacing", 0.375)
            .unwrap()
            .finish(),
        CacheKeyBuilder::new(CacheLevel::Grid)
            .bytes("input", b"receptor")
            .str("typing", "xs-v1")
            .u64("precision_bits", 32)
            .f64("spacing", 0.376)
            .unwrap()
            .finish(),
        base(CacheLevel::Grid).parent(&sha256(b"p")).finish(),
    ];
    for (i, e) in edits.iter().enumerate() {
        assert_ne!(*e, reference, "edit {i} did not change the key");
    }
    let mut all = edits.clone();
    all.push(reference);
    all.sort();
    all.dedup();
    assert_eq!(all.len(), edits.len() + 1, "edits collide with each other");
}

fn field_boundaries_do_not_collide() {
    let a = CacheKeyBuilder::new(CacheLevel::Input)
        .str("a", "ab")
        .str("b", "c")
        .finish();
    let b = CacheKeyBuilder::new(CacheLevel::Input)
        .str("a", "a")
        .str("b", "bc")
        .finish();
    assert_ne!(a, b);
    // Same bytes, different declared kind or tag.
    let s = CacheKeyBuilder::new(CacheLevel::Input)
        .str("t", "x")
        .finish();
    let by = CacheKeyBuilder::new(CacheLevel::Input)
        .bytes("t", b"x")
        .finish();
    let t = CacheKeyBuilder::new(CacheLevel::Input)
        .str("u", "x")
        .finish();
    assert_ne!(s, by);
    assert_ne!(s, t);
}

fn float_fields_canonical_zero_and_reject_non_finite() {
    let pos = CacheKeyBuilder::new(CacheLevel::Grid)
        .f64("x", 0.0)
        .unwrap()
        .finish();
    let neg = CacheKeyBuilder::new(CacheLevel::Grid)
        .f64("x", -0.0)
        .unwrap()
        .finish();
    assert_eq!(pos, neg);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(CacheKeyBuilder::new(CacheLevel::Grid)
            .f64("x", bad)
            .is_err());
    }
}

fn parent_change_propagates_to_descendants() {
    let chain = |input: &[u8]| {
        let l0 = CacheKeyBuilder::new(CacheLevel::Input)
            .bytes("raw", input)
            .finish();
        let l1 = CacheKeyBuilder::new(CacheLevel::Chemistry)
            .parent(&l0)
            .str("p", "x")
            .finish();
        let l2 = CacheKeyBuilder::new(CacheLevel::Grid)
            .parent(&l1)
            .f64("s", 0.4)
            .unwrap()
            .finish();
        (l0, l1, l2)
    };
    let (a0, a1, a2) = chain(b"one");
    let (b0, b1, b2) = chain(b"two");
    assert_ne!(a0, b0);
    assert_ne!(a1, b1);
    assert_ne!(a2, b2);
    assert_eq!(chain(b"one"), (a0, a1, a2));
}

#[test]
fn hashing_and_digest_contract() {
    sha256_known_vectors();
    digest_hex_roundtrip_and_rejection();
}

#[test]
fn key_encoding_contract() {
    key_golden_pins_encoding();
    key_changes_with_every_field_and_level();
    field_boundaries_do_not_collide();
    float_fields_canonical_zero_and_reject_non_finite();
    parent_change_propagates_to_descendants();
}
