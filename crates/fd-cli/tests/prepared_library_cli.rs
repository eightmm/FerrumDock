//! `prepared-library` snapshot: mixed rows, shard tails, corruption, no-clobber
//! and framing failures through the real binary. Bit-exact reconstruction and
//! scoring equality are covered by the module's unit tests.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .env_clear()
        .arg("prepared-library")
        .args(args)
        .output()
        .unwrap()
}

fn text(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

struct Scratch(PathBuf);

const SCRATCH_ATTEMPTS: u32 = 16;

fn scratch_candidate(base: &Path, label: &str, attempt: u32) -> PathBuf {
    base.join(format!("fd-plib-{label}-{}-{attempt}", std::process::id()))
}

impl Scratch {
    fn new(label: &str) -> Self {
        Self::new_in(&std::env::temp_dir(), label)
    }
    /// Owns only a directory this call created; existing paths are left alone.
    fn new_in(base: &Path, label: &str) -> Self {
        for attempt in 0..SCRATCH_ATTEMPTS {
            let dir = scratch_candidate(base, label, attempt);
            match fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                Err(e) => panic!("cannot create test workspace {}: {e}", dir.display()),
            }
        }
        panic!(
            "all {SCRATCH_ATTEMPTS} test workspace names for {label} exist under {}",
            base.display()
        );
    }
    fn p(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_owned()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn build(s: &Scratch, smi: &[u8], out: &str, extra: &[&str]) -> Output {
    let input = s.p("in.smi");
    fs::write(&input, smi).unwrap();
    let mut args = vec!["build", "--smiles-file", &input, "--out", out];
    args.extend_from_slice(extra);
    bin(&args)
}

fn field(out: &str, key: &str) -> Option<String> {
    out.lines()
        .find_map(|l| l.strip_prefix(&format!("{key} = ")))
        .map(str::to_owned)
}

/// 1 ok, 2 duplicate, 3 blank, 4 unsupported, 5 invalid UTF-8, 6 bad byte,
/// 7 CRLF with label, 8 final row without terminator.
fn mixed() -> Vec<u8> {
    let mut v = b"CCO\nCCO\tdup\n\n[Xx]\n".to_vec();
    v.extend_from_slice(b"C\xffC\nC C\nOCC\tlbl\r\nNCC(=O)O");
    v
}

#[test]
fn scratch_skips_a_colliding_directory_and_never_removes_it() {
    let parent = Scratch::new("collide");
    let taken = scratch_candidate(&parent.0, "x", 0);
    fs::create_dir(&taken).unwrap();
    let sentinel = taken.join("sentinel");
    fs::write(&sentinel, b"keep").unwrap();

    let owned = Scratch::new_in(&parent.0, "x");
    let owned_path = owned.0.clone();
    assert_eq!(owned_path, scratch_candidate(&parent.0, "x", 1));
    assert!(owned_path.is_dir());
    drop(owned);

    assert!(!owned_path.exists());
    assert_eq!(fs::read(&sentinel).unwrap(), b"keep");
    assert_eq!(fs::read_dir(&taken).unwrap().count(), 1);
}

#[test]
fn mixed_rows_get_one_terminal_entry_each_across_a_short_tail_shard() {
    let s = Scratch::new("mixed");
    let out = s.p("lib");
    let b = build(
        &s,
        &mixed(),
        &out,
        &["--rows-per-shard", "3", "--seed", "5"],
    );
    assert!(b.status.success(), "{}", err(&b));
    let t = text(&b);
    assert_eq!(field(&t, "rows").as_deref(), Some("8"));
    assert_eq!(field(&t, "shards").as_deref(), Some("3"));
    assert_eq!(field(&t, "prepared").as_deref(), Some("4"));
    assert_eq!(field(&t, "blank_line").as_deref(), Some("1"));
    assert_eq!(field(&t, "invalid_utf8").as_deref(), Some("1"));
    assert_eq!(field(&t, "invalid_smiles_byte").as_deref(), Some("1"));
    assert_eq!(field(&t, "unsupported_smiles").as_deref(), Some("1"));
    let names: Vec<_> = {
        let mut n: Vec<_> = fs::read_dir(&out)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        n.sort();
        n
    };
    assert_eq!(
        names,
        [
            "prepared-library.manifest",
            "shard-000000.fdpl",
            "shard-000001.fdpl",
            "shard-000002.fdpl"
        ]
    );
    assert!(fs::read_dir(s.0.as_path()).unwrap().all(|e| !e
        .unwrap()
        .file_name()
        .to_str()
        .unwrap()
        .starts_with(".fd-stage-")));

    let v = bin(&["verify", &out]);
    assert!(v.status.success(), "{}", err(&v));
    assert_eq!(field(&text(&v), "verified_rows").as_deref(), Some("8"));

    // Duplicates are independent rows with their own ordinal and digest.
    let r1 = text(&bin(&["inspect", &out, "--row", "1"]));
    let r2 = text(&bin(&["inspect", &out, "--row", "2"]));
    assert_eq!(field(&r1, "status").as_deref(), Some("prepared"));
    assert_eq!(field(&r2, "label").as_deref(), Some("dup"));
    assert_ne!(field(&r1, "source_sha256"), field(&r2, "source_sha256"));
    assert_eq!(field(&r1, "xs_types"), field(&r2, "xs_types"));
    // CRLF row keeps its exact bytes; the unterminated final row is prepared.
    let r7 = text(&bin(&["inspect", &out, "--row", "7"]));
    assert_eq!(field(&r7, "label").as_deref(), Some("lbl"));
    assert_eq!(field(&r7, "source_bytes").as_deref(), Some("9"));
    let r8 = text(&bin(&["inspect", &out, "--row", "8"]));
    assert_eq!(field(&r8, "status").as_deref(), Some("prepared"));
    assert_eq!(field(&r8, "source_bytes").as_deref(), Some("8"));
    let r4 = text(&bin(&["inspect", &out, "--row", "4"]));
    assert_eq!(field(&r4, "status").as_deref(), Some("unsupported_smiles"));
    assert_eq!(field(&r4, "byte_offset").as_deref(), Some("13"));
}

#[test]
fn two_full_shards_and_a_tail_follow_the_row_cap() {
    let s = Scratch::new("tail");
    let out = s.p("lib");
    let b = build(
        &s,
        b"C\nCC\nCCC\nCCCC\nCCCCC\n",
        &out,
        &["--rows-per-shard", "2"],
    );
    assert!(b.status.success(), "{}", err(&b));
    assert_eq!(field(&text(&b), "shards").as_deref(), Some("3"));
    let r5 = bin(&["inspect", &out, "--row", "5"]);
    assert_eq!(field(&text(&r5), "row").as_deref(), Some("5"));
    let miss = bin(&["inspect", &out, "--row", "6"]);
    assert!(!miss.status.success());
}

#[test]
fn byte_cap_closes_shards_before_the_row_cap() {
    let s = Scratch::new("bytes");
    let out = s.p("lib");
    let b = build(
        &s,
        b"CCO\nCCN\nCCC\nCCCl\n",
        &out,
        &["--shard-bytes", "4096", "--rows-per-shard", "100"],
    );
    assert!(b.status.success(), "{}", err(&b));
    let shards: u64 = field(&text(&b), "shards").unwrap().parse().unwrap();
    assert!(shards > 1, "byte cap should split four prepared rows");
    assert!(bin(&["verify", &out]).status.success());
}

#[test]
fn corrupt_second_shard_fails_only_when_that_shard_is_read() {
    let s = Scratch::new("corrupt");
    let out = s.p("lib");
    assert!(build(
        &s,
        b"CCO\nCCN\nCCC\nCCCl\n",
        &out,
        &["--rows-per-shard", "2"]
    )
    .status
    .success());
    let shard = Path::new(&out).join("shard-000001.fdpl");
    let mut bytes = fs::read(&shard).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x01;
    fs::write(&shard, bytes).unwrap();

    assert!(
        bin(&["inspect", &out]).status.success(),
        "open reads the manifest only"
    );
    assert!(bin(&["inspect", &out, "--row", "1"]).status.success());
    let bad = bin(&["inspect", &out, "--row", "3"]);
    assert!(!bad.status.success());
    assert!(err(&bad).contains("shard-000001.fdpl"), "{}", err(&bad));
    assert!(!bin(&["verify", &out]).status.success());

    // Truncation is a size mismatch, also before any decode.
    fs::write(&shard, b"short").unwrap();
    assert!(err(&bin(&["inspect", &out, "--row", "4"])).contains("size"));
}

#[test]
fn root_without_a_valid_final_manifest_is_never_complete() {
    let s = Scratch::new("incomplete");
    let out = s.p("lib");
    assert!(build(&s, b"CCO\nCCN\n", &out, &[]).status.success());
    let manifest = Path::new(&out).join("prepared-library.manifest");
    let original = fs::read(&manifest).unwrap();

    fs::write(&manifest, &original[..original.len() - 10]).unwrap();
    assert!(!bin(&["inspect", &out]).status.success());
    let mut flipped = original.clone();
    flipped[40] ^= 0x01;
    fs::write(&manifest, flipped).unwrap();
    assert!(!bin(&["inspect", &out]).status.success());
    fs::remove_file(&manifest).unwrap();
    assert!(err(&bin(&["verify", &out])).contains("no committed manifest"));
    fs::write(&manifest, &original).unwrap();
    assert!(bin(&["verify", &out]).status.success());

    fs::write(Path::new(&out).join("stray"), b"x").unwrap();
    assert!(err(&bin(&["inspect", &out])).contains("unexpected entry"));
}

#[test]
fn existing_output_is_never_overwritten_and_paths_are_checked() {
    let s = Scratch::new("clobber");
    let out = s.p("lib");
    assert!(build(&s, b"CCO\n", &out, &[]).status.success());
    let before = fs::read(Path::new(&out).join("prepared-library.manifest")).unwrap();
    let again = build(&s, b"CCN\nCCC\n", &out, &[]);
    assert!(!again.status.success());
    assert!(err(&again).contains("never overwritten"), "{}", err(&again));
    assert_eq!(
        fs::read(Path::new(&out).join("prepared-library.manifest")).unwrap(),
        before
    );

    let empty = s.p("empty");
    fs::create_dir(&empty).unwrap();
    assert!(!build(&s, b"CCO\n", &empty, &[]).status.success());
    assert_eq!(fs::read_dir(&empty).unwrap().count(), 0);

    let dotdot = format!("{}/x/../lib2", s.0.display());
    assert!(!build(&s, b"CCO\n", &dotdot, &[]).status.success());
    assert!(!build(&s, b"CCO\n", &s.p("missing-parent/lib"), &[])
        .status
        .success());
    assert!(!build(&s, b"", &s.p("none"), &[]).status.success());
    assert!(!Path::new(&s.p("none")).exists());
}

#[cfg(unix)]
#[test]
fn symlinked_library_root_is_refused() {
    let s = Scratch::new("symlink");
    let out = s.p("lib");
    assert!(build(&s, b"CCO\n", &out, &[]).status.success());
    let link = s.p("link");
    std::os::unix::fs::symlink(&out, &link).unwrap();
    assert!(!bin(&["inspect", &link]).status.success());
    // A trailing slash must not make the symlinked root look like a directory.
    assert!(!bin(&["inspect", &format!("{link}/")]).status.success());
    // A shard entry that is a symlink to valid bytes is refused too.
    let shard = Path::new(&out).join("shard-000000.fdpl");
    let copy = s.p("copy.fdpl");
    fs::rename(&shard, &copy).unwrap();
    std::os::unix::fs::symlink(&copy, &shard).unwrap();
    assert!(!bin(&["verify", &out]).status.success());
    assert!(!bin(&["inspect", &out, "--row", "1"]).status.success());
}

#[test]
fn retry_attempt_member_is_persisted_and_reopens() {
    // Cyclooctane at seed 2 fails distance-geometry attempt 0 and succeeds on
    // a retry, so the persisted member id is not 0.
    let s = Scratch::new("seed2");
    let out = s.p("lib");
    let b = build(&s, b"C1CCCCCCC1\n", &out, &["--seed", "2"]);
    assert!(b.status.success(), "{}", err(&b));
    assert_eq!(field(&text(&b), "prepared").as_deref(), Some("1"));
    let v = bin(&["verify", &out]);
    assert!(v.status.success(), "{}", err(&v));
    let i = bin(&["inspect", &out, "--row", "1"]);
    assert!(i.status.success(), "{}", err(&i));
    let seed = field(&text(&i), "member_seed").unwrap();
    assert_ne!(seed.parse::<u64>().unwrap(), 0);
    assert_ne!(
        field(&text(&i), "member_id").and_then(|m| m.parse::<u64>().ok()),
        Some(0),
        "{}",
        text(&i)
    );
    // Expected identities come from fd-chem's parse of the same SMILES fixture,
    // not from the inspect output or the persisted bytes.
    let graph = fd_chem::native_embedding::parse_smiles("C1CCCCCCC1").unwrap();
    let graph_id = graph.chemical_graph_id().unwrap();
    assert_eq!(
        field(&text(&i), "chemical_graph_id").as_deref(),
        Some(graph_id.as_str()),
        "{}",
        text(&i)
    );
    assert_eq!(
        field(&text(&i), "source_state_id").as_deref(),
        Some(graph.source().state_id()),
        "{}",
        text(&i)
    );
}

#[test]
fn hard_framing_failure_aborts_without_publishing_anything() {
    let s = Scratch::new("framing");
    let out = s.p("lib");
    let mut smi = b"CCO\n".to_vec();
    smi.extend(std::iter::repeat_n(b'C', 70_000));
    smi.extend_from_slice(b"\nCCN\n");
    let b = build(&s, &smi, &out, &[]);
    assert!(!b.status.success());
    assert!(err(&b).contains("hard input failure"), "{}", err(&b));
    assert!(!Path::new(&out).exists());
    assert!(fs::read_dir(&s.0)
        .unwrap()
        .all(|e| e.unwrap().file_name() == "in.smi"));
}

#[test]
fn help_is_available_and_listed() {
    let h = bin(&["--help"]);
    assert!(h.status.success());
    assert!(text(&h).contains("prepared-library build"));
    let top = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .env_clear()
        .arg("--help")
        .output()
        .unwrap();
    assert!(text(&top).contains("prepared-library"));
    for help in [text(&h), text(&top)] {
        let build = help
            .lines()
            .find(|line| line.contains("prepared-library build"))
            .unwrap();
        assert!(build.contains("[--prepare-workers N]"), "{build}");
    }
}

/// Whole-root bytes keyed by file name.
fn snapshot(root: &str) -> std::collections::BTreeMap<String, Vec<u8>> {
    fs::read_dir(root)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            (
                e.file_name().to_string_lossy().into_owned(),
                fs::read(e.path()).unwrap(),
            )
        })
        .collect()
}

/// Accepted rows of unequal cost (a macrocycle retries embedding), rejected and
/// malformed rows, spanning several shards with a short tail.
fn unequal() -> Vec<u8> {
    let mut v = Vec::new();
    for i in 0..4 {
        v.extend_from_slice(b"C1CCCCCCC1\tring\n[Xx]\nCCO\n\nCC(=O)NCCN\n");
        v.extend_from_slice(format!("C{}\tlbl{i}\n", "C".repeat(i)).as_bytes());
        v.extend_from_slice(b"C\xffC\nOCC\r\n");
    }
    v.extend_from_slice(b"NCC(=O)O");
    v
}

#[test]
fn prepare_workers_build_byte_identical_roots() {
    let s = Scratch::new("workers");
    let serial = s.p("serial");
    let base = ["--rows-per-shard", "5", "--seed", "2"];
    let b = build(&s, &unequal(), &serial, &base);
    assert!(b.status.success(), "{}", err(&b));
    let want = snapshot(&serial);
    assert!(want.len() > 3, "expected several shards plus the manifest");
    for n in ["2", "3", "8"] {
        let out = s.p(&format!("w{n}"));
        let mut args = base.to_vec();
        args.extend(["--prepare-workers", n]);
        let p = build(&s, &unequal(), &out, &args);
        assert!(p.status.success(), "{}", err(&p));
        assert_eq!(text(&p).replace(&out, "R"), text(&b).replace(&serial, "R"));
        assert_eq!(snapshot(&out), want, "workers {n}");
        let v = bin(&["verify", &out]);
        assert!(v.status.success(), "{}", err(&v));
        assert_eq!(field(&text(&v), "verified_rows").as_deref(), Some("33"));
    }
    // Fewer rows than workers still publishes the same bytes.
    let tiny = s.p("tiny");
    assert!(build(&s, b"CCO\n", &tiny, &["--prepare-workers", "8"])
        .status
        .success());
    let one = s.p("one");
    assert!(build(&s, b"CCO\n", &one, &[]).status.success());
    assert_eq!(snapshot(&tiny), snapshot(&one));
}

#[test]
fn prepare_workers_validate_range_before_creating_output() {
    let s = Scratch::new("workers-range");
    for bad in ["0", "65", "-1", "x", "1e3"] {
        let out = s.p(&format!("o{bad}"));
        let b = build(&s, b"CCO\n", &out, &["--prepare-workers", bad]);
        assert!(!b.status.success(), "{bad}");
        assert!(!Path::new(&out).exists(), "{bad}");
        assert_eq!(fs::read_dir(&s.0).unwrap().count(), 1, "only in.smi: {bad}");
    }
    let out = s.p("lib");
    assert!(build(&s, b"CCO\n", &out, &[]).status.success());
    let again = build(&s, b"CCN\n", &out, &["--prepare-workers", "4"]);
    assert!(err(&again).contains("never overwritten"), "{}", err(&again));
}

#[test]
fn prepare_workers_keep_hard_input_failure_semantics() {
    let s = Scratch::new("workers-framing");
    let mut smi = unequal();
    smi.extend(std::iter::repeat_n(b'C', 70_000));
    smi.push(b'\n');
    smi.extend_from_slice(b"CCO\n");
    // Line 33 is the fixture's unterminated last row extended by the suffix past
    // the 64 KiB line cap. The reader may detect it before the 32 earlier rows
    // are drained; the failure is still returned after them and staging is
    // removed after the abort. Only the final directory state is observed.
    let only_input = |w: &str| {
        let mut names: Vec<_> = fs::read_dir(&s.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(names, ["in.smi"], "workers {w}: staging or output left");
    };
    let mut outcomes = Vec::new();
    for w in ["1", "4"] {
        let out = s.p(&format!("lib{w}"));
        let b = build(
            &s,
            &smi,
            &out,
            &["--prepare-workers", w, "--rows-per-shard", "5"],
        );
        assert!(!b.status.success());
        assert!(err(&b).contains("hard input failure"), "{}", err(&b));
        assert!(!Path::new(&out).exists());
        assert!(b.status.code().is_some(), "workers {w}: {:?}", b.status);
        only_input(w);
        outcomes.push((b.status.code(), text(&b), err(&b).replace(&out, "R")));
    }
    assert_eq!(outcomes[0], outcomes[1], "serial vs parallel hard failure");
    let b = build(
        &s,
        b"CCO\n",
        &s.p("missing/lib"),
        &["--prepare-workers", "4"],
    );
    assert!(!b.status.success());
}
