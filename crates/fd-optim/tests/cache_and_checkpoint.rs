//! Cache keys/store (P1 #13) and checkpoint container (P1 #18).

use fd_core::{Pose, UnitQuaternion, Vec3};
use fd_optim::cache::{
    sha256, sha256_reader, CacheEntry, CacheKeyBuilder, CacheLevel, CacheLookup, CacheOutcome,
    CacheStore, CorruptReason, Digest256, DiskCache, EvictionPolicy, GridPayloadError,
    GridPayloadV1, CACHE_SCHEMA_VERSION,
};
use fd_optim::checkpoint::{
    read_checkpoint, write_checkpoint, ChainState, CheckpointError, SearchCheckpoint,
};
use fd_optim::mc_search::{CandidatePose, LocalTermination, PoseEnergy, SearchAccounting};
use std::io::{self, Read};
use std::path::PathBuf;
use std::time::Duration;

#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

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

// ------------------------------------------------------------------ entries

fn entry(level: CacheLevel, tag: &[u8], payload: Vec<u8>) -> CacheEntry {
    CacheEntry {
        level,
        key: CacheKeyBuilder::new(level).bytes("t", tag).finish(),
        parent: Some(sha256(b"parent")),
        payload,
    }
}

fn entry_roundtrip_and_tamper_detection() {
    let e = entry(CacheLevel::Grid, b"a", (0..=255u8).collect());
    let bytes = e.encode().unwrap();
    assert_eq!(CacheEntry::decode(&bytes).unwrap(), e);
    // Flip every byte once: nothing may decode to a different valid entry.
    for i in 0..bytes.len() {
        let mut bad = bytes.clone();
        bad[i] ^= 0x01;
        assert!(CacheEntry::decode(&bad).is_err(), "byte {i} flip accepted");
    }
    for cut in [0, 1, 8, 40, bytes.len() - 1] {
        assert!(CacheEntry::decode(&bytes[..cut]).is_err(), "cut {cut}");
    }
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(CacheEntry::decode(&extra).is_err());
}

fn entry_schema_mismatch_is_reported() {
    let e = entry(CacheLevel::Input, b"s", vec![1, 2, 3]);
    let mut bytes = e.encode().unwrap();
    bytes[8..12].copy_from_slice(&99u32.to_le_bytes());
    // Re-seal so only the schema differs.
    let body_len = bytes.len() - 32;
    let sum = sha256(&bytes[..body_len]);
    bytes[body_len..].copy_from_slice(sum.as_bytes());
    assert_eq!(
        CacheEntry::decode(&bytes).unwrap_err(),
        CorruptReason::SchemaMismatch {
            found: 99,
            expected: CACHE_SCHEMA_VERSION
        }
    );
}

// -------------------------------------------------------------------- disk

fn disk_put_get_miss_and_levels_are_separate() {
    let t = Scratch::new("fd-optim-cache-test");
    let c = DiskCache::open(&t.0).unwrap();
    let e = entry(CacheLevel::Chemistry, b"k", vec![7; 100]);
    assert_eq!(c.get(e.level, &e.key).unwrap(), CacheLookup::Miss);
    c.put(&e).unwrap();
    assert_eq!(c.get(e.level, &e.key).unwrap(), CacheLookup::Hit(e.clone()));
    assert_eq!(c.get(CacheLevel::Grid, &e.key).unwrap(), CacheLookup::Miss);
}

fn disk_corrupt_is_reported_not_miss_and_rebuilt() {
    let t = Scratch::new("fd-optim-cache-test");
    let c = DiskCache::open(&t.0).unwrap();
    let e = entry(CacheLevel::Grid, b"c", vec![9; 64]);
    c.put(&e).unwrap();
    let path = find_entry(&t.0);
    let mut bytes = std::fs::read(&path).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xff;
    std::fs::write(&path, &bytes).unwrap();
    assert!(matches!(
        c.get(e.level, &e.key).unwrap(),
        CacheLookup::Corrupt(_)
    ));
    let (payload, outcome) = c
        .get_or_build(e.level, &e.key, e.parent, || Ok(vec![9; 64]))
        .unwrap();
    assert_eq!((payload, outcome), (vec![9; 64], CacheOutcome::Rebuilt));
    assert!(matches!(
        c.get(e.level, &e.key).unwrap(),
        CacheLookup::Hit(_)
    ));
    // Truncated file.
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - 5]).unwrap();
    assert!(matches!(
        c.get(e.level, &e.key).unwrap(),
        CacheLookup::Corrupt(_)
    ));
}

fn find_entry(root: &std::path::Path) -> PathBuf {
    fn walk(p: &std::path::Path, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(p).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "fdc") {
                out.push(p);
            }
        }
    }
    let mut v = Vec::new();
    walk(root, &mut v);
    assert_eq!(v.len(), 1);
    v.pop().unwrap()
}

fn disk_wrong_key_content_is_key_mismatch() {
    let t = Scratch::new("fd-optim-cache-test");
    let c = DiskCache::open(&t.0).unwrap();
    let a = entry(CacheLevel::Grid, b"a", vec![1]);
    let b = entry(CacheLevel::Grid, b"b", vec![2]);
    c.put(&a).unwrap();
    // Plant a's valid bytes under b's file name.
    let a_path = find_entry(&t.0);
    let bytes = std::fs::read(&a_path).unwrap();
    let hexb = b.key.to_string();
    let dest = t.0.join("grid").join(&hexb[..2]);
    std::fs::create_dir_all(&dest).unwrap();
    std::fs::write(dest.join(format!("{hexb}.fdc")), bytes).unwrap();
    assert_eq!(
        c.get(CacheLevel::Grid, &b.key).unwrap(),
        CacheLookup::Corrupt(CorruptReason::KeyMismatch)
    );
}

fn get_or_build_hit_miss_and_build_error_leaves_no_entry() {
    let t = Scratch::new("fd-optim-cache-test");
    let c = DiskCache::open(&t.0).unwrap();
    let e = entry(CacheLevel::Input, b"gb", vec![]);
    let mut builds = 0;
    let (_, o1) = c
        .get_or_build(e.level, &e.key, None, || {
            builds += 1;
            Ok(vec![5])
        })
        .unwrap();
    let (p2, o2) = c
        .get_or_build(e.level, &e.key, None, || {
            builds += 1;
            Ok(vec![6])
        })
        .unwrap();
    assert_eq!(
        (o1, o2, p2, builds),
        (CacheOutcome::Miss, CacheOutcome::Hit, vec![5], 1)
    );
    let other = entry(CacheLevel::Input, b"err", vec![]);
    let r = c.get_or_build(other.level, &other.key, None, || {
        Err(fd_optim::cache::CacheError::InvalidKeyField("boom"))
    });
    assert!(r.is_err());
    assert_eq!(c.get(other.level, &other.key).unwrap(), CacheLookup::Miss);
}

fn stray_temp_file_is_ignored_by_get() {
    let t = Scratch::new("fd-optim-cache-test");
    let c = DiskCache::open(&t.0).unwrap();
    let e = entry(CacheLevel::Grid, b"tmp", vec![3; 10]);
    let hexk = e.key.to_string();
    let dir = t.0.join("grid").join(&hexk[..2]);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(".tmp-1-0-0"), b"half written").unwrap();
    assert_eq!(c.get(e.level, &e.key).unwrap(), CacheLookup::Miss);
    c.put(&e).unwrap();
    assert!(matches!(
        c.get(e.level, &e.key).unwrap(),
        CacheLookup::Hit(_)
    ));
}

#[test]
fn concurrent_put_get_same_key_never_torn() {
    let t = Scratch::new("fd-optim-cache-test");
    let c = DiskCache::open(&t.0).unwrap();
    let e = entry(CacheLevel::Grid, b"race", vec![0xAB; 200_000]);
    std::thread::scope(|s| {
        for i in 0..8 {
            let (c, e) = (&c, &e);
            s.spawn(move || {
                for _ in 0..20 {
                    if i % 2 == 0 {
                        c.put(e).unwrap();
                    } else {
                        match c.get(e.level, &e.key).unwrap() {
                            CacheLookup::Hit(got) => assert_eq!(got, *e),
                            CacheLookup::Miss => {}
                            CacheLookup::Corrupt(r) => panic!("torn read: {r:?}"),
                        }
                    }
                }
            });
        }
    });
    assert!(matches!(
        c.get(e.level, &e.key).unwrap(),
        CacheLookup::Hit(_)
    ));
}

fn eviction_oldest_first_and_respects_budget() {
    let t = Scratch::new("fd-optim-cache-test");
    let c = DiskCache::open(&t.0).unwrap();
    let mut keys = Vec::new();
    for i in 0..4u8 {
        let e = entry(CacheLevel::Grid, &[i], vec![i; 1000]);
        c.put(&e).unwrap();
        // Distinct, ordered mtimes.
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(
                t.0.join("grid")
                    .join(&e.key.to_string()[..2])
                    .join(format!("{}.fdc", e.key)),
            )
            .unwrap();
        f.set_modified(
            std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(1000 + u64::from(i) * 10),
        )
        .unwrap();
        keys.push(e.key);
    }
    let one = entry(CacheLevel::Grid, &[0], vec![0; 1000])
        .encode()
        .unwrap()
        .len() as u64;
    let report = c
        .evict(&EvictionPolicy {
            max_bytes: one * 2,
            max_age: None,
        })
        .unwrap();
    assert_eq!(report.removed_files, 2);
    assert_eq!(report.remaining_bytes, one * 2);
    assert_eq!(
        c.get(CacheLevel::Grid, &keys[0]).unwrap(),
        CacheLookup::Miss
    );
    assert_eq!(
        c.get(CacheLevel::Grid, &keys[1]).unwrap(),
        CacheLookup::Miss
    );
    assert!(matches!(
        c.get(CacheLevel::Grid, &keys[3]).unwrap(),
        CacheLookup::Hit(_)
    ));
    // Age policy removes everything older than the limit (all have 1970 mtimes
    // except the entries just touched by get).
    let report = c
        .evict(&EvictionPolicy {
            max_bytes: u64::MAX,
            max_age: Some(Duration::from_secs(3600)),
        })
        .unwrap();
    assert_eq!(
        report.removed_files, 1,
        "only the untouched 1970 entry is stale"
    );
}

fn hit_refreshes_recency_for_lru() {
    let t = Scratch::new("fd-optim-cache-test");
    let c = DiskCache::open(&t.0).unwrap();
    let old = entry(CacheLevel::Grid, b"old", vec![1; 500]);
    let new = entry(CacheLevel::Grid, b"new", vec![2; 500]);
    c.put(&old).unwrap();
    c.put(&new).unwrap();
    for (e, secs) in [(&old, 1000u64), (&new, 2000)] {
        let p =
            t.0.join("grid")
                .join(&e.key.to_string()[..2])
                .join(format!("{}.fdc", e.key));
        std::fs::OpenOptions::new()
            .write(true)
            .open(p)
            .unwrap()
            .set_modified(std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(secs))
            .unwrap();
    }
    assert!(matches!(
        c.get(old.level, &old.key).unwrap(),
        CacheLookup::Hit(_)
    ));
    let one = old.encode().unwrap().len() as u64;
    c.evict(&EvictionPolicy {
        max_bytes: one,
        max_age: None,
    })
    .unwrap();
    assert!(
        matches!(c.get(old.level, &old.key).unwrap(), CacheLookup::Hit(_)),
        "recently used survives"
    );
    assert_eq!(c.get(new.level, &new.key).unwrap(), CacheLookup::Miss);
}

#[test]
fn cached_payload_equals_uncached_payload() {
    let t = Scratch::new("fd-optim-cache-test");
    let c = DiskCache::open(&t.0).unwrap();
    let build = || {
        GridPayloadV1 {
            dims: [2, 2, 2],
            origin: [0.0, 1.0, -1.0],
            spacing: 0.375,
            maps: vec![(0..8).map(|i| i as f32 * 0.5).collect()],
        }
        .encode()
        .map_err(|_| fd_optim::cache::CacheError::InvalidKeyField("grid"))
    };
    let key = base(CacheLevel::Grid).finish();
    let (cold, o1) = c.get_or_build(CacheLevel::Grid, &key, None, build).unwrap();
    let (warm, o2) = c.get_or_build(CacheLevel::Grid, &key, None, build).unwrap();
    assert_eq!((o1, o2), (CacheOutcome::Miss, CacheOutcome::Hit));
    assert_eq!(cold, warm);
    assert_eq!(cold, build().unwrap());
}

// ------------------------------------------------------------ grid payload

fn payload() -> GridPayloadV1 {
    GridPayloadV1 {
        dims: [3, 2, 2],
        origin: [-1.5, 0.0, 2.25],
        spacing: 0.375,
        maps: vec![
            (0..12).map(|i| i as f32 * 0.25 - 1.0).collect(),
            (0..12).map(|i| (i * i) as f32).collect(),
        ],
    }
}

fn grid_payload_roundtrip_bit_exact() {
    let p = payload();
    let back = GridPayloadV1::decode(&p.encode().unwrap()).unwrap();
    assert_eq!(back, p);
    for (a, b) in back.maps.iter().flatten().zip(p.maps.iter().flatten()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

fn grid_payload_rejects_bad_input() {
    let good = payload().encode().unwrap();
    assert_eq!(
        GridPayloadV1::decode(&good[..good.len() - 1]),
        Err(GridPayloadError::Truncated)
    );
    let mut extra = good.clone();
    extra.push(0);
    assert_eq!(
        GridPayloadV1::decode(&extra),
        Err(GridPayloadError::TrailingBytes)
    );
    let mut bad_magic = good.clone();
    bad_magic[0] ^= 1;
    assert_eq!(
        GridPayloadV1::decode(&bad_magic),
        Err(GridPayloadError::BadMagic)
    );
    // Huge claimed dims must fail before allocating.
    let mut huge = good.clone();
    huge[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    huge[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    huge[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(GridPayloadV1::decode(&huge).is_err());
    // NaN node value.
    let mut nan = good.clone();
    let off = nan.len() - 4;
    nan[off..].copy_from_slice(&f32::NAN.to_le_bytes());
    assert_eq!(
        GridPayloadV1::decode(&nan),
        Err(GridPayloadError::NonFinite)
    );
    let mut p = payload();
    p.maps[0].pop();
    assert_eq!(p.encode(), Err(GridPayloadError::MapLengthMismatch));
    let mut p = payload();
    p.dims[1] = 0;
    assert_eq!(p.encode(), Err(GridPayloadError::InvalidDims));
    let mut p = payload();
    p.spacing = f64::NAN;
    assert_eq!(p.encode(), Err(GridPayloadError::NonFinite));
}

// -------------------------------------------------------------- checkpoint

fn pose(seed: f64) -> Pose {
    Pose {
        translation: Vec3::new(seed, -seed * 0.5, 1.0 / 3.0),
        orientation: UnitQuaternion::new_normalized(1.0 + seed, 0.2, -0.3, 0.1).unwrap(),
        torsions: vec![0.1 * seed, -2.5, 3.0],
    }
}

fn energy(x: f64) -> PoseEnergy {
    PoseEnergy {
        intermolecular: -7.25 + x,
        intramolecular: 0.5,
        box_penalty: 0.0,
        constraint_penalty: 0.0,
        search_objective: -6.75 + x,
    }
}

fn candidate(id: u64) -> CandidatePose {
    CandidatePose {
        candidate_id: id,
        chain_id: 1,
        proposal_index: id as usize,
        pose: pose(id as f64),
        energy: energy(id as f64),
        heavy_coords: vec![Vec3::new(1.0, 2.0, 3.0), Vec3::new(-0.1, 0.0, 1e-9)],
        atom_coords: vec![Vec3::new(1.0, 2.0, 3.0); 3],
        local_termination: LocalTermination::BestStateNotConverged,
        local_truncated: true,
        local_evaluations: 41,
        local_iterations: 17,
        max_box_violation_angstrom: 0.0,
        feasible: true,
    }
}

fn checkpoint() -> SearchCheckpoint {
    SearchCheckpoint {
        run_digest: sha256(b"run"),
        strategy_name: "mc-chains".into(),
        strategy_version: 1,
        seed: 0xDEAD_BEEF,
        accounting: SearchAccounting {
            chains_requested: 2,
            chains_initialized: 2,
            init_attempts: 3,
            proposals_attempted: 10,
            total_joint_evaluations: 123,
            cancelled: true,
            ..Default::default()
        },
        chains: vec![
            ChainState {
                chain_id: 0,
                next_proposal_index: 5,
                rng_state: [7; 32],
                current_pose: pose(0.0),
                current_energy: energy(0.0),
            },
            ChainState {
                chain_id: 1,
                next_proposal_index: 4,
                rng_state: [9; 32],
                current_pose: pose(1.0),
                current_energy: energy(1.0),
            },
        ],
        candidates: vec![candidate(0), candidate(1), candidate(2)],
    }
}

/// `fd-core` offers no exact quaternion constructor, so decode renormalizes
/// and orientations may differ by a few ulps. Check that bound, then compare
/// everything else exactly by substituting the original orientations.
fn assert_same_up_to_orientation_ulps(back: &SearchCheckpoint, orig: &SearchCheckpoint) {
    let close = |a: &UnitQuaternion, b: &UnitQuaternion| {
        a.as_array()
            .iter()
            .zip(b.as_array())
            .all(|(x, y)| (x - y).abs() <= 4.0 * f64::EPSILON)
    };
    let mut fixed = back.clone();
    assert_eq!(fixed.chains.len(), orig.chains.len());
    for (f, o) in fixed.chains.iter_mut().zip(&orig.chains) {
        assert!(close(
            &f.current_pose.orientation,
            &o.current_pose.orientation
        ));
        f.current_pose.orientation = o.current_pose.orientation;
    }
    assert_eq!(fixed.candidates.len(), orig.candidates.len());
    for (f, o) in fixed.candidates.iter_mut().zip(&orig.candidates) {
        assert!(close(&f.pose.orientation, &o.pose.orientation));
        f.pose.orientation = o.pose.orientation;
    }
    assert_eq!(&fixed, orig);
}

fn checkpoint_roundtrip_exact_except_orientation_ulps() {
    let cp = checkpoint();
    let bytes = cp.encode().unwrap();
    let back = SearchCheckpoint::decode(&bytes, &cp.run_digest).unwrap();
    assert_same_up_to_orientation_ulps(&back, &cp);
    // Decoded state is a fixed point: a second round trip changes nothing.
    let again = SearchCheckpoint::decode(&back.encode().unwrap(), &cp.run_digest).unwrap();
    assert_same_up_to_orientation_ulps(&again, &back);
}

fn checkpoint_empty_state_roundtrips() {
    let mut cp = checkpoint();
    cp.chains.clear();
    cp.candidates.clear();
    cp.accounting = SearchAccounting::default();
    let bytes = cp.encode().unwrap();
    assert_eq!(
        SearchCheckpoint::decode(&bytes, &cp.run_digest).unwrap(),
        cp
    );
}

fn checkpoint_every_byte_flip_and_truncation_rejected() {
    let cp = checkpoint();
    let bytes = cp.encode().unwrap();
    for i in 0..bytes.len() {
        let mut bad = bytes.clone();
        bad[i] ^= 0x10;
        assert!(
            SearchCheckpoint::decode(&bad, &cp.run_digest).is_err(),
            "flip {i}"
        );
    }
    for cut in (0..bytes.len()).step_by(7) {
        assert!(
            SearchCheckpoint::decode(&bytes[..cut], &cp.run_digest).is_err(),
            "cut {cut}"
        );
    }
}

fn checkpoint_wrong_run_digest_is_run_mismatch() {
    let cp = checkpoint();
    let bytes = cp.encode().unwrap();
    assert_eq!(
        SearchCheckpoint::decode(&bytes, &sha256(b"other run")),
        Err(CheckpointError::RunMismatch)
    );
}

fn reseal(mut bytes: Vec<u8>) -> Vec<u8> {
    let n = bytes.len() - 32;
    let sum = sha256(&bytes[..n]);
    bytes[n..].copy_from_slice(sum.as_bytes());
    bytes
}

fn checkpoint_schema_mismatch_and_bad_magic() {
    let cp = checkpoint();
    let bytes = cp.encode().unwrap();
    let mut s = bytes.clone();
    s[8..12].copy_from_slice(&7u32.to_le_bytes());
    assert_eq!(
        SearchCheckpoint::decode(&reseal(s), &cp.run_digest),
        Err(CheckpointError::SchemaMismatch {
            found: 7,
            expected: 1
        })
    );
    let mut m = bytes;
    m[0] ^= 1;
    assert_eq!(
        SearchCheckpoint::decode(&m, &cp.run_digest),
        Err(CheckpointError::BadMagic)
    );
}

fn checkpoint_resealed_forgeries_are_rejected_structurally() {
    let cp = checkpoint();
    let bytes = cp.encode().unwrap();
    // Valid checksum, absurd chain count: must fail without allocating.
    let name_end = 8 + 4 + 32 + 4 + cp.strategy_name.len() + 4 + 8 + 13 * 8 + 1;
    let mut forged = bytes.clone();
    forged[name_end..name_end + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        SearchCheckpoint::decode(&reseal(forged), &cp.run_digest),
        Err(CheckpointError::CountExceedsData("chains"))
    );
    // Trailing byte inside the sealed body.
    let mut trailing = bytes[..bytes.len() - 32].to_vec();
    trailing.push(0);
    trailing.extend_from_slice(&[0; 32]);
    assert_eq!(
        SearchCheckpoint::decode(&reseal(trailing), &cp.run_digest),
        Err(CheckpointError::TrailingBytes)
    );
}

fn checkpoint_rejects_non_finite_on_encode() {
    let mut cp = checkpoint();
    cp.candidates[0].energy.search_objective = f64::NAN;
    assert_eq!(
        cp.encode(),
        Err(CheckpointError::NonFinite("search_objective"))
    );
    let mut cp = checkpoint();
    cp.chains[0].current_pose.torsions[0] = f64::INFINITY;
    assert_eq!(cp.encode(), Err(CheckpointError::NonFinite("torsion")));
    let mut cp = checkpoint();
    cp.strategy_name.clear();
    assert!(cp.encode().is_err());
}

fn checkpoint_rejects_non_unit_quaternion_on_decode() {
    let cp = checkpoint();
    let bytes = cp.encode().unwrap();
    // First chain's orientation starts after: header + accounting + count + chain id/idx/rng + translation.
    let off = 8 + 4 + 32 + 4 + cp.strategy_name.len() + 4 + 8 + 13 * 8 + 1 + 4 + 8 + 8 + 32 + 24;
    let mut forged = bytes.clone();
    forged[off..off + 8].copy_from_slice(&5.0f64.to_bits().to_le_bytes());
    assert!(SearchCheckpoint::decode(&reseal(forged), &cp.run_digest).is_err());
}

#[test]
fn checkpoint_file_write_read_atomic_and_overwrite() {
    let t = Scratch::new("fd-optim-cache-test");
    let path = t.0.join("search.fdckpt");
    let cp = checkpoint();
    write_checkpoint(&path, &cp).unwrap();
    assert_same_up_to_orientation_ulps(&read_checkpoint(&path, &cp.run_digest).unwrap(), &cp);
    let mut cp2 = checkpoint();
    cp2.seed = 1;
    write_checkpoint(&path, &cp2).unwrap();
    assert_eq!(read_checkpoint(&path, &cp.run_digest).unwrap().seed, 1);
    let leftovers: Vec<_> = std::fs::read_dir(&t.0)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(leftovers.len(), 1, "no temp file left: {leftovers:?}");
    // Corrupt on disk -> error, previous file is not silently replaced.
    let mut raw = std::fs::read(&path).unwrap();
    raw[20] ^= 1;
    std::fs::write(&path, raw).unwrap();
    assert!(read_checkpoint(&path, &cp.run_digest).is_err());
    assert!(matches!(
        read_checkpoint(&t.0.join("missing"), &cp.run_digest),
        Err(CheckpointError::Io(_))
    ));
}

#[test]
fn concurrent_checkpoint_writers_never_collide_or_corrupt() {
    let t = Scratch::new("fd-optim-cache-test");
    let path = t.0.join("concurrent.fdckpt");
    let base = checkpoint();
    std::thread::scope(|s| {
        for tid in 0..6u64 {
            let (path, mut cp) = (&path, base.clone());
            s.spawn(move || {
                for step in 0..8u64 {
                    cp.seed = tid * 100 + step;
                    write_checkpoint(path, &cp).unwrap();
                }
            });
        }
    });
    let decoded = read_checkpoint(&path, &base.run_digest).unwrap();
    assert!(decoded.seed < 600);
    let entries: Vec<_> = std::fs::read_dir(&t.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["concurrent.fdckpt"]);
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

#[test]
fn entry_tamper_and_schema_detection() {
    entry_roundtrip_and_tamper_detection();
    entry_schema_mismatch_is_reported();
}

#[test]
fn disk_cache_levels_corruption_and_build() {
    disk_put_get_miss_and_levels_are_separate();
    disk_corrupt_is_reported_not_miss_and_rebuilt();
    disk_wrong_key_content_is_key_mismatch();
    get_or_build_hit_miss_and_build_error_leaves_no_entry();
    stray_temp_file_is_ignored_by_get();
}

#[test]
fn lru_eviction_under_byte_budget() {
    eviction_oldest_first_and_respects_budget();
    hit_refreshes_recency_for_lru();
}

#[test]
fn grid_payload_roundtrip_and_rejection() {
    grid_payload_roundtrip_bit_exact();
    grid_payload_rejects_bad_input();
}

#[test]
fn checkpoint_roundtrips() {
    checkpoint_roundtrip_exact_except_orientation_ulps();
    checkpoint_empty_state_roundtrips();
}

#[test]
fn checkpoint_tamper_and_forgery_rejection() {
    checkpoint_every_byte_flip_and_truncation_rejected();
    checkpoint_wrong_run_digest_is_run_mismatch();
    checkpoint_schema_mismatch_and_bad_magic();
    checkpoint_resealed_forgeries_are_rejected_structurally();
    checkpoint_rejects_non_finite_on_encode();
    checkpoint_rejects_non_unit_quaternion_on_decode();
}
