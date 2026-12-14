//! `--cache-dir` content-addressed native preparation and `prepare-complex-native`.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

#[allow(dead_code)]
#[path = "../src/json_min.rs"]
mod json_min;
use json_min::{into_object, take, take_string, Parser, Value};

fn bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .env_clear()
        .args(args)
        .output()
        .unwrap()
}

#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

impl Scratch {
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_owned()
    }
}

#[track_caller]
fn ok(o: &Output) -> String {
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8_lossy(&o.stdout).into_owned()
}

/// Runs `prepare-{kind}-native` with argv `source`, `--out-dir OUT`, then
/// `--cache-dir CACHE` when given, then `extra`.
fn prepare(kind: &str, source: &[&str], out: &str, cache: Option<&str>, extra: &[&str]) -> Output {
    let command = format!("prepare-{kind}-native");
    let mut args = vec![command.as_str()];
    args.extend_from_slice(source);
    args.extend(["--out-dir", out]);
    if let Some(cache) = cache {
        args.extend(["--cache-dir", cache]);
    }
    args.extend_from_slice(extra);
    bin(&args)
}

fn is_key(key: &str) -> bool {
    key.len() == 64 && key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Parses exactly `cache_hit = {true|false}, cache_key = {64 lowercase hex}`.
fn hit_and_key(note: &str) -> Result<(bool, &str), &'static str> {
    let note = note.strip_prefix("cache_hit = ").ok_or("no cache_hit")?;
    let (hit, key) = note.split_once(", cache_key = ").ok_or("no cache_key")?;
    let hit = match hit {
        "true" => true,
        "false" => false,
        _ => return Err("cache_hit is not a bool"),
    };
    if !is_key(key) {
        return Err("cache_key is not 64 lowercase hex digits");
    }
    Ok((hit, key))
}

/// Checks the summary text before the run's `, out_dir = {out}`. In these
/// tests' reports it holds only `native-*` IDs and counts, so it must start
/// with `prefix` and hold no line break, cache field or second `out_dir`.
fn summary(head: &str, prefix: &str) -> Result<(), &'static str> {
    if !head.starts_with(prefix) {
        Err("wrong prefix")
    } else if head.contains('\n') {
        Err("line break before out_dir")
    } else if head.contains("cache_") {
        Err("cache field before out_dir")
    } else if head.contains(", out_dir = ") {
        Err("second out_dir")
    } else {
        Ok(())
    }
}

/// Parses a `prepared {kind}` report: `None` when it ends at the run's exact
/// `--out-dir` value, or `(cache_hit, cache_key)` when the cache note follows
/// it. The path is printed raw and may hold any words or line breaks, so the
/// report is read from its end and only the text before the path is one line.
fn cache_note<'a>(
    text: &'a str,
    kind: &str,
    out: &str,
) -> Result<Option<(bool, &'a str)>, &'static str> {
    let report = text.strip_suffix('\n').ok_or("no final newline")?;
    let tail = format!(", out_dir = {out}");
    let (head, note) = match report.strip_suffix(&tail) {
        Some(head) => (head, None),
        None => {
            let split = report.rsplit_once(&format!("{tail}, "));
            let (head, note) = split.ok_or("cache note does not follow out_dir")?;
            (head, Some(hit_and_key(note)?))
        }
    };
    summary(head, &format!("prepared {kind} "))?;
    Ok(note)
}

/// Returns the key of a cached `prepared {kind}` report after checking that
/// its `cache_hit` is `hit`.
#[track_caller]
fn key_of(output: &Output, kind: &str, out: &str, hit: bool) -> String {
    let text = ok(output);
    match cache_note(&text, kind, out) {
        Ok(Some((seen, key))) if seen == hit => key.to_owned(),
        other => panic!("expected cache_hit = {hit}, got {other:?}: {text:?}"),
    }
}

/// Parses the text (not `--json`) `prepare-complex-native` report: a summary
/// ending at the run's exact `--out-dir` value, then one cache line for the
/// receptor and one for the ligand. Read from the end for the same reason as
/// [`cache_note`]; returns the receptor then the ligand `(cache_hit, cache_key)`.
fn complex_notes<'a>(text: &'a str, out: &str) -> Result<[(bool, &'a str); 2], &'static str> {
    let mut rest = text.strip_suffix('\n').ok_or("no final newline")?;
    let mut notes = [(false, ""); 2];
    for (slot, label) in [(1, "ligand "), (0, "receptor ")] {
        let (head, line) = rest.rsplit_once('\n').ok_or("missing cache line")?;
        let note = line.strip_prefix(label).ok_or("malformed cache line")?;
        notes[slot] = hit_and_key(note)?;
        rest = head;
    }
    let head = rest.strip_suffix(&format!(", out_dir = {out}"));
    let head = head.ok_or("summary does not end at out_dir")?;
    summary(head, "prepared complex: receptor ")?;
    Ok(notes)
}

/// Runs a cached `prepare-complex-native` and returns the receptor and ligand
/// keys after checking their `cache_hit` against `hits`.
#[track_caller]
fn complex_keys(source: &[&str], out: &str, cache: &str, hits: [bool; 2]) -> [String; 2] {
    let text = ok(&prepare("complex", source, out, Some(cache), &[]));
    match complex_notes(&text, out) {
        Ok(notes) if notes.map(|(hit, _)| hit) == hits => notes.map(|(_, key)| key.to_owned()),
        other => panic!("expected cache_hit = {hits:?}, got {other:?}: {text:?}"),
    }
}

fn read(dir: &str, name: &str) -> Vec<u8> {
    fs::read(Path::new(dir).join(name)).unwrap()
}

fn text(dir: &str, name: &str) -> String {
    String::from_utf8(read(dir, name)).unwrap()
}

const LIGAND_FILES: [&str; 3] = ["ligand.pdbqt", "ligand.fdmol", "preparation.json"];
const RECEPTOR_FILES: [&str; 3] = ["receptor.pdbqt", "receptor.fdmol", "preparation.json"];

#[track_caller]
fn same_files(a: &str, b: &str, names: &[&str]) {
    for name in names {
        assert_eq!(
            read(a, name),
            read(b, name),
            "{name} differs: {a:?} vs {b:?}"
        );
    }
}

/// Runs `key(out, hit)` cold into `miss`, then as a hit on the same key into
/// `hit`, compares `files` across both outputs and returns the key.
#[track_caller]
fn miss_then_hit(
    key: impl Fn(&str, bool) -> String,
    miss: &str,
    hit: &str,
    files: &[&str],
) -> String {
    let cold = key(miss, false);
    assert_eq!(key(hit, true), cold, "{hit:?} replayed another key");
    same_files(miss, hit, files);
    cold
}

const MINI_RECEPTOR_PDB: &str = "\
ATOM      1  N   ALA A   1      -1.500   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       0.000   1.400   0.000  1.00 10.00           C
ATOM      3  C   ALA A   1       1.500   0.000   0.000  1.00 10.00           C
ATOM      4  O   ALA A   1       1.500  -1.200   0.000  1.00 10.00           O
ATOM      5  CB  ALA A   1       0.000   2.900   0.000  1.00 10.00           C
ATOM      6  N   SER A   2       2.830   0.000   0.000  1.00 10.00           N
ATOM      7  CA  SER A   2       4.330   1.400   0.000  1.00 10.00           C
ATOM      8  C   SER A   2       5.830   0.000   0.000  1.00 10.00           C
ATOM      9  O   SER A   2       5.830  -1.200   0.000  1.00 10.00           O
ATOM     10  CB  SER A   2       4.330   2.900   0.000  1.00 10.00           C
ATOM     11  OG  SER A   2       4.330   4.300   0.000  1.00 10.00           O
ATOM     12  OXT SER A   2       6.930   0.600   0.000  1.00 10.00           O
TER
END
";

fn setup(scratch: &Scratch) -> String {
    let pdb = scratch.path("mini.pdb");
    fs::write(&pdb, MINI_RECEPTOR_PDB).unwrap();
    pdb
}

/// Faults after a valid summary prefix, each with the error it must raise.
const BAD_HEADS: [(&str, &str); 3] = [
    (
        ", cache_hit = false: atoms = 1",
        "cache field before out_dir",
    ),
    (": atoms = 1, out_dir = /t/y", "second out_dir"),
    ("\n: atoms = 1", "line break before out_dir"),
];

#[test]
fn cache_note_reads_only_the_end_of_the_line() {
    let key = "0123456789abcdef".repeat(4);
    let out = format!("/t/cache_\nprepared ligand, cache_hit = true, cache_key = {key}");
    let report = |head: &str, note: &str| format!("{head}, out_dir = {out}{note}\n");
    let line = |note: &str| report("prepared ligand x: atoms = 1", note);
    let note = |hit: &str, key: &str| format!(", cache_hit = {hit}, cache_key = {key}");
    let read =
        |text: &str| cache_note(text, "ligand", &out).map(|n| n.map(|(h, k)| (h, k.to_owned())));

    assert_eq!(read(&line("")), Ok(None));
    for hit in [true, false] {
        let text = line(&note(&hit.to_string(), &key));
        assert_eq!(read(&text), Ok(Some((hit, key.clone()))));
    }
    for suffix in [
        note("true", &key[1..]),
        note("true", &format!("{key}0")),
        note("true", &key.to_uppercase()),
        note("true", &format!("{key} ")),
        note("yes", &key),
        format!("{}, more", note("true", &key)),
        format!(", cache_key = {key}"),
        ", cache_hit = true".to_owned(),
        ", cache_hit = true, cache_key = ".to_owned(),
    ] {
        assert!(read(&line(&suffix)).is_err(), "{suffix:?}");
    }
    let good = line(&note("true", &key));
    for report in [&good, &line("")] {
        assert!(read(report.strip_suffix('\n').unwrap()).is_err());
        assert!(read(&format!("{report}\n")).is_err());
        assert!(read(&format!("noise\n{report}")).is_err());
        assert!(read(&format!("prepared ligand noise\n{report}")).is_err());
        assert!(read(&format!("{report}noise\n")).is_err());
    }
    for (head, error) in BAD_HEADS {
        let head = format!("prepared ligand x{head}");
        for suffix in [String::new(), note("false", &key)] {
            assert_eq!(read(&report(&head, &suffix)), Err(error), "{head:?}");
        }
    }
    assert!(cache_note(&good, "receptor", &out).is_err());
    assert!(cache_note(&good, "ligand", "/t/other").is_err());
    assert!(cache_note(&line(""), "ligand", "/t/other").is_err());
}

#[test]
fn complex_notes_read_only_the_final_lines() {
    let (rk, lk) = ("0123456789abcdef".repeat(4), "fedcba9876543210".repeat(4));
    let out =
        format!("/t/x\nreceptor cache_hit = true, cache_key = {lk}\nprepared complex: receptor");
    let summary = |head: &str| format!("prepared complex: receptor r{head}, out_dir = {out}");
    let head = summary(" atoms = 1, ligand l atoms = 2");
    let report = |rec: &str, lig: &str| format!("{head}\n{rec}\n{lig}\n");
    let rec = |hit: &str, key: &str| format!("receptor cache_hit = {hit}, cache_key = {key}");
    let lig = |hit: &str, key: &str| format!("ligand cache_hit = {hit}, cache_key = {key}");

    let good = report(&rec("true", &rk), &lig("false", &lk));
    assert_eq!(
        complex_notes(&good, &out),
        Ok([(true, rk.as_str()), (false, lk.as_str())])
    );
    for text in [
        report(&rec("yes", &rk), &lig("false", &lk)),
        report(&rec("true", &rk.to_uppercase()), &lig("false", &lk)),
        report(&rec("true", &rk), &lig("false", &lk[1..])),
        report(&rec("true", &rk), &format!("{} ", lig("false", &lk))),
        report(&lig("true", &rk), &rec("false", &lk)),
        format!("{head}\n{}\n", lig("false", &lk)),
        good.strip_suffix('\n').unwrap().to_owned(),
        format!("{good}\n"),
        format!("noise\n{good}"),
        format!("{good}noise\n"),
    ] {
        assert!(complex_notes(&text, &out).is_err(), "{text:?}");
    }
    let notes = format!("{}\n{}\n", rec("true", &rk), lig("false", &lk));
    for (head, error) in BAD_HEADS {
        let text = format!("{}\n{notes}", summary(head));
        assert_eq!(complex_notes(&text, &out), Err(error), "{text:?}");
    }
    assert!(complex_notes(&good, "/t/x").is_err());
}

#[test]
fn ligand_miss_then_hit_is_byte_identical() {
    let s = Scratch::new("ferrumdock-prep-cache-lig");
    let cache = s.path("cache");
    let a = s.path("cache_key = simulated, cache_hit = true, cache_key = a");
    let b = s.path("b");
    let source = ["--smiles", "OCCc1ccccc1C(N)=O", "--seed", "3"];
    let run = |out: &str, extra: &[&str]| prepare("ligand", &source, out, Some(&cache), extra);
    let key = |out: &str, hit| key_of(&run(out, &[]), "ligand", out, hit);
    let first_key = miss_then_hit(key, &a, &b, &LIGAND_FILES);
    let sidecar =
        fs::read_to_string(Path::new(&cache).join(&first_key).join("entry.json")).unwrap();
    assert!(sidecar.contains("\"schema\": \"native-prep-cache-v2\""));
    assert!(sidecar.contains("\"preparation_build_id\": \""));
    // Output without a cache is unchanged.
    let hostile = format!("plain, cache_hit = true, cache_key = {}", "0".repeat(64));
    let split = "plain, out_dir = x\nprepared ligand y: atoms = 1, cache_hit = false";
    for name in ["plain", &hostile, split] {
        let plain = s.path(name);
        let line = ok(&prepare("ligand", &source, &plain, None, &[]));
        assert_eq!(cache_note(&line, "ligand", &plain), Ok(None), "{line:?}");
        assert_eq!(read(&a, "ligand.pdbqt"), read(&plain, "ligand.pdbqt"));
    }
    // Hits still honor the no-clobber rule on --out-dir.
    let blocked = run(&b, &[]);
    assert_eq!(blocked.status.code(), Some(2));
    let again = run(&b, &["--overwrite"]);
    assert_eq!(key_of(&again, "ligand", &b, true), first_key);
    let marked = s.path("c, out_dir = x\nprepared ligand y: atoms = 1, cache_hit = false");
    assert_eq!(
        key_of(&run(&marked, &[]), "ligand", &marked, true),
        first_key
    );
}

#[test]
fn fixed_ion_cache_keys_isolate_policies_and_share_complex_entrypoint() {
    let s = Scratch::new("ferrumdock-prep-cache-fixed-ion-cache");
    let zn_pdb = s.path("zn.pdb");
    let mixed_pdb = s.path("mixed.pdb");
    fs::write(
        &zn_pdb,
        MINI_RECEPTOR_PDB.replace(
            "TER\nEND\n",
            "TER\nHETATM   13 ZN    ZN A 101       3.000   6.000   2.000  1.00 20.00          ZN2+\nEND\n",
        ),
    )
    .unwrap();
    fs::write(
        &mixed_pdb,
        MINI_RECEPTOR_PDB.replace(
            "TER\nEND\n",
            "TER\n\
HETATM   13 ZN    ZN A 101       3.000   6.000   2.000  1.00 20.00          ZN2+\n\
HETATM   14 MG    MG A 102       6.000   6.000   2.000  1.00 20.00          MG2+\n\
HETATM   15 CA    CA A 103       3.000   6.000   5.000  1.00 20.00          CA2+\n\
HETATM   16 MN    MN A 104       6.000   6.000   5.000  1.00 20.00          MN2+\n\
END\n",
        ),
    )
    .unwrap();
    let plain_pdb = setup(&s);
    let cache = s.path("cache");
    let run_rec = |pdb: &str, extra: &[&str], out: &str| {
        prepare("receptor", &["--pdb", pdb], out, Some(&cache), extra)
    };
    let key = |pdb: &str, extra: &[&str], out: &str, hit| {
        key_of(&run_rec(pdb, extra, out), "receptor", out, hit)
    };

    // Identical Zn-only PDB gets distinct cache keys and policy metadata per policy;
    // strict default fails closed without hitting or polluting cache entries.
    let zinc = ["--allow-fixed-zinc"];
    let divalent = ["--allow-fixed-divalent-ions"];
    let zn_old = key(&zn_pdb, &zinc, &s.path("zn_old"), false);
    assert_eq!(key(&zn_pdb, &zinc, &s.path("zn_old_hit"), true), zn_old);
    assert_ne!(zn_old, key(&zn_pdb, &divalent, &s.path("zn_div"), false));
    assert!(text(&s.path("zn_old"), "preparation.json")
        .contains("\"fixed_ion_policy\": \"zn-pdb-hetatm-v1\""));
    assert!(text(&s.path("zn_div"), "preparation.json")
        .contains("\"fixed_ion_policy\": \"divalent-pdb-hetatm-v1\""));
    assert!(!run_rec(&zn_pdb, &[], &s.path("zn_strict")).status.success());
    assert!(!Path::new(&s.path("zn_strict"))
        .join("receptor.pdbqt")
        .exists());

    // Identical ion-free PDB stays isolated across default, zinc, and divalent policies.
    let mut plain_keys = std::collections::BTreeSet::new();
    for (tag, extra) in [
        ("p_none", &[][..]),
        ("p_zn", &["--allow-fixed-zinc"][..]),
        ("p_div", &["--allow-fixed-divalent-ions"][..]),
    ] {
        let plain_key = key(&plain_pdb, extra, &s.path(tag), false);
        assert!(plain_keys.insert(plain_key), "duplicate key for {tag}");
    }

    // Shared cache hit across prepare-receptor-native and prepare-complex-native.
    let mix = |out: &str, hit| key(&mixed_pdb, &divalent, out, hit);
    let mix_key = miss_then_hit(mix, &s.path("mix_a"), &s.path("mix_b"), &RECEPTOR_FILES);
    let source = [
        "--pdb",
        &mixed_pdb,
        "--allow-fixed-divalent-ions",
        "--smiles",
        "OCCO",
        "--seed",
        "1",
    ];
    let [receptor_key, _] = complex_keys(&source, &s.path("complex_hit"), &cache, [true, false]);
    assert_eq!(receptor_key, mix_key);
    assert!(
        !run_rec(&mixed_pdb, &["--allow-fixed-zinc"], &s.path("mix_zn"))
            .status
            .success()
    );
}

#[test]
fn cache_keys_isolate_options() {
    let s = Scratch::new("ferrumdock-prep-cache-keys");
    let pdb = setup(&s);
    let cache = s.path("cache");
    let lig = |n: &str, extra: &[&str]| {
        let out = s.path(n);
        let ligand = prepare("ligand", &["--smiles", "OCCO"], &out, Some(&cache), extra);
        key_of(&ligand, "ligand", &out, false)
    };
    let base = lig("cache_key = l0\nnext", &[]);
    assert_ne!(base, lig("l1", &["--scoring", "ad4"]));
    assert_ne!(base, lig("l2", &["--seed", "9"]));
    assert_ne!(base, lig("l3", &["--scoring", "vinardo"]));
    let rec = |n: &str, extra: &[&str], hit| {
        let out = s.path(n);
        let receptor = prepare("receptor", &["--pdb", &pdb], &out, Some(&cache), extra);
        key_of(&receptor, "receptor", &out, hit)
    };
    let rbase = rec("cache_hit = true, cache_key = r0", &[], false);
    assert_ne!(rbase, rec("r1", &["--chains", "A"], false));
    assert_ne!(rbase, rec("r2", &["--termini", "neutral-n"], false));
    assert_ne!(rbase, rec("r3", &["--scoring", "ad4"], false));
    assert_ne!(rbase, base);
    assert_eq!(rec("r4", &[], true), rbase);
}

/// Collects the build ID from one `build-script-executed` Cargo message. Only that
/// variable is read, and panics never echo the message or its environment.
fn build_ids_in_message(line: &str) -> Vec<String> {
    let value = Parser::new(line).parse_document().unwrap();
    let mut message = into_object(value, "cargo message").unwrap();
    if take_string(&mut message, "reason").unwrap() != "build-script-executed" {
        return Vec::new();
    }
    let Value::Array(env) = take(&mut message, "env").unwrap() else {
        panic!("build script env must be an array");
    };
    let mut ids = Vec::new();
    for pair in env {
        let Value::Array(pair) = pair else {
            panic!("build script env entry must be an array");
        };
        let Ok([Value::String(key), Value::String(value)]) = <[Value; 2]>::try_from(pair) else {
            panic!("build script env entry must be a pair of strings");
        };
        if key == "FD_NATIVE_PREP_BUILD_ID" {
            ids.push(value);
        }
    }
    ids
}

/// Environment variables through which Cargo would add rustc flags to a build that
/// sets none, including per-target `CARGO_TARGET_<triple>_RUSTFLAGS`.
fn is_rustflags_var(name: &str) -> bool {
    matches!(
        name,
        "RUSTFLAGS" | "CARGO_ENCODED_RUSTFLAGS" | "CARGO_BUILD_RUSTFLAGS"
    ) || (name.starts_with("CARGO_TARGET_") && name.ends_with("_RUSTFLAGS"))
}

/// Runs one `cargo check` in `dir` of the `select`ed target in a private target dir.
/// The test below checks the real CLI once and, for the flag cases, the test-only
/// `tools/build-id-probe` package, which runs the unchanged fd-cli build script from
/// the same workspace depth without compiling the CLI dependency graph. Inherited
/// flag variables are dropped by name so `None` sets no flag variable. Given flags
/// travel as whole arguments in `CARGO_ENCODED_RUSTFLAGS`, since `RUSTFLAGS` splits
/// on spaces; Cargo then ignores config-file rustflags.
/// For `None`, `[build]`/`[target.*]` rustflags from Cargo config still apply, and
/// stable Cargo cannot clear them without that variable: `--config` and
/// `CARGO_BUILD_RUSTFLAGS` lists join config lists rather than replace them.
/// Reads only the digest the build script emitted, never raw flags,
/// from Cargo's JSON messages rather than its private build directory layout.
fn build_id_with_rustflags(
    dir: &Path,
    select: &[&str],
    target: &Path,
    flags: Option<&[&str]>,
) -> String {
    let mut cmd = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cmd.current_dir(dir)
        .args(["check", "--message-format=json-render-diagnostics"])
        .args(["--locked", "--offline"])
        .args(select)
        .env("CARGO_TARGET_DIR", target);
    for (name, _) in std::env::vars_os() {
        if name.to_str().is_some_and(is_rustflags_var) {
            cmd.env_remove(name);
        }
    }
    if let Some(flags) = flags {
        cmd.env("CARGO_ENCODED_RUSTFLAGS", flags.join("\x1f"));
    }
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    // Select first: other message kinds nest deeper than `json_min` accepts.
    let mut ids: Vec<String> = std::str::from_utf8(&out.stdout)
        .unwrap()
        .lines()
        .filter(|line| line.contains("\"build-script-executed\""))
        .flat_map(build_ids_in_message)
        .collect();
    assert_eq!(ids.len(), 1, "{ids:?}");
    let id = ids.remove(0);
    assert!(is_key(&id), "build ID is not a lowercase SHA-256 digest");
    id
}

#[test]
fn build_fingerprint_binds_effective_rustflags() {
    assert!(is_rustflags_var(
        "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS"
    ));
    assert!(!is_rustflags_var("CARGO_TARGET_DIR"));
    // The space puts whitespace in the remap argument and target dirs on every host.
    let scratch = Scratch::new("ferrumdock-prep-cache-rust flags");
    let cli = Path::new(env!("CARGO_MANIFEST_DIR"));
    let select = ["-p", "fd-cli", "--bin", "ferrumdock"];
    let unset = build_id_with_rustflags(cli, &select, &scratch.0.join("unset"), None);
    let probe = cli.join("../../tools/build-id-probe");
    let id = |name: &str, flags: Option<&[&str]>| {
        build_id_with_rustflags(&probe, &["--lib"], &scratch.0.join(name), flags)
    };
    assert_eq!(
        unset,
        id("empty", Some(&[])),
        "unset and explicitly empty rustflags gave different build IDs; this test \
         requires that no Cargo config file sets [build] or [target.*] rustflags"
    );
    let remap = format!("--remap-path-prefix={}=/ferrumdock", scratch.0.display());
    assert_eq!(unset, id("remap", Some(&[remap.as_str()])));
    assert_ne!(unset, id("opt1", Some(&["-C", "opt-level=1"])));
}

#[test]
fn corrupt_or_symlinked_cache_fails_closed() {
    let s = Scratch::new("ferrumdock-prep-cache-corrupt");
    let cache = s.path("cache");
    let args =
        |out: &str, cache: &str| prepare("ligand", &["--smiles", "OCCO"], out, Some(cache), &[]);
    let a = s.path("cache_key = a");
    let key = key_of(&args(&a, &cache), "ligand", &a, false);
    let entry = Path::new(&cache).join(&key);
    for victim in ["ligand.pdbqt", "entry.json"] {
        let path = entry.join(victim);
        let original = fs::read(&path).unwrap();
        let mut tampered = original.clone();
        tampered.extend_from_slice(b"\n");
        fs::write(&path, tampered).unwrap();
        let out = s.path(&format!("t-{victim}"));
        let result = args(&out, &cache);
        assert_eq!(result.status.code(), Some(1), "{victim}");
        assert!(String::from_utf8_lossy(&result.stderr).contains("is corrupt ("));
        assert!(!Path::new(&out).exists(), "no output on corrupt cache");
        fs::write(&path, original).unwrap();
    }
    let out = s.path("ok");
    assert_eq!(key_of(&args(&out, &cache), "ligand", &out, true), key);

    let link = s.path("link");
    std::os::unix::fs::symlink(&cache, &link).unwrap();
    let rejected = args(&s.path("c"), &link);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("is a symlink; refusing"));
    // A symlinked entry directory is refused too.
    let other = s.path("cache2");
    fs::create_dir_all(&other).unwrap();
    std::os::unix::fs::symlink(&entry, Path::new(&other).join(&key)).unwrap();
    assert!(!args(&s.path("d"), &other).status.success());
}

#[test]
fn complex_end_to_end_with_cache_then_score_and_dock() {
    let s = Scratch::new("ferrumdock-prep-cache-complex");
    let pdb = setup(&s);
    let cache = s.path("cache");
    let (a, b) = (s.path("a"), s.path("b"));
    let source = ["--pdb", &pdb, "--smiles", "OCCO", "--seed", "1"];
    let run = |out: &str| ok(&prepare("complex", &source, out, Some(&cache), &["--json"]));
    let first = run(&a);
    assert!(first.contains("ferrumdock-native-complex-preparation-v1"));
    assert!(first.contains("\"cache_hit\": false"), "{first}");
    let second = run(&b);
    assert!(second.contains("\"cache_hit\": true"), "{second}");
    assert!(!second.contains("\"cache_hit\": false"));
    same_files(&a, &b, &RECEPTOR_FILES[..2]);
    same_files(&a, &b, &LIGAND_FILES[..2]);
    let rec = format!("{b}/receptor.fdmol");
    let lig = format!("{b}/ligand.fdmol");
    ok(&bin(&[
        "score-complex",
        "--receptor",
        &rec,
        "--ligand",
        &lig,
    ]));
    let box_json = s.path("box.json");
    fs::write(
        &box_json,
        "{\"center\": [2.0, 2.0, 5.0], \"size\": [16.0, 16.0, 16.0]}\n",
    )
    .unwrap();
    ok(&bin(&[
        "dock",
        "--receptor",
        &rec,
        "--ligand",
        &lig,
        "--box-json",
        &box_json,
        "--out-dir",
        &s.path("dock"),
        "--backend",
        "cpu",
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "4",
        "--local-evals",
        "16",
        "--seed",
        "1",
    ]));
    assert!(s.0.join("dock/poses.pdbqt").is_file());
}

#[test]
fn complex_fails_closed_without_partial_output() {
    let s = Scratch::new("ferrumdock-prep-cache-complex-fail");
    let pdb = setup(&s);
    let out = s.path("out");
    let run = |source: &[&str], extra: &[&str]| prepare("complex", source, &out, None, extra);
    let bad_ligand = run(&["--pdb", &pdb, "--smiles", "not a smiles ("], &[]);
    assert!(!bad_ligand.status.success());
    assert!(!Path::new(&out).exists());
    let bad_receptor = run(&["--pdb", &s.path("missing.pdb"), "--smiles", "OCCO"], &[]);
    assert!(!bad_receptor.status.success());
    assert!(!Path::new(&out).exists());
    // Existing outputs block a rerun without --overwrite.
    let good = |extra: &[&str]| run(&["--pdb", &pdb, "--smiles", "OCCO"], extra);
    ok(&good(&[]));
    assert_eq!(good(&[]).status.code(), Some(2));
    ok(&good(&["--overwrite"]));
}

#[test]
fn receptor_cache_keys_isolate_disulfide_and_omit_box_policies() {
    let scratch = Scratch::new("ferrumdock-prep-cache-receptor-policy-keys");
    let pdb = setup(&scratch);
    let cache = scratch.path("cache");
    let box_a = scratch.path("box_a.json");
    let box_b = scratch.path("box_b.json");
    fs::write(&box_a, "{\"center\": [0, 0, 0], \"size\": [10, 10, 10]}\n").unwrap();
    fs::write(&box_b, "{\"center\": [0, 0, 0], \"size\": [12, 10, 10]}\n").unwrap();
    let variants: [&[&str]; 4] = [
        &[],
        &["--disulfides", "infer"],
        &["--omit-incomplete-outside-box", &box_a],
        &["--omit-incomplete-outside-box", &box_b],
    ];
    let mut keys = Vec::new();
    for (i, extra) in variants.iter().enumerate() {
        let run = |out: &str, hit| {
            let receptor = prepare("receptor", &["--pdb", &pdb], out, Some(&cache), extra);
            key_of(&receptor, "receptor", out, hit)
        };
        let (miss, hit) = (format!("out{i}a"), format!("out{i}b"));
        keys.push(miss_then_hit(
            run,
            &scratch.path(&miss),
            &scratch.path(&hit),
            &[],
        ));
    }
    let unique: std::collections::BTreeSet<_> = keys.iter().collect();
    assert_eq!(unique.len(), keys.len(), "{keys:?}");
}

fn parity_sdf(chiral: bool) -> String {
    let atom = |x: f64, y: f64, z: f64, symbol: &str, parity: u8| {
        format!("{x:10.4}{y:10.4}{z:10.4} {symbol:3} 0  0{parity:3}  0  0  0  0  0  0  0  0  0\n")
    };
    format!(
        "parity\n     FerrumDock     3D\n\n  5  4  0  0{:>3}  0            999 V2000\n{}{}{}{}{}  1  2  1  0  0  0  0\n  1  3  1  0  0  0  0\n  1  4  1  0  0  0  0\n  1  5  1  0  0  0  0\nM  END\n$$$$\n",
        u8::from(chiral),
        atom(0., 0., 0., "C", 2),
        atom(0.8, 0.8, 0.8, "F", 0),
        atom(1., -1., -1., "Cl", 0),
        atom(-1.1, 1.1, -1.1, "Br", 0),
        atom(-0.63, -0.63, 0.63, "H", 0),
    )
}

#[test]
fn stereo_and_solvent_opt_ins_isolate_cache_keys_and_replay_with_receipts() {
    let scratch = Scratch::new("ferrumdock-prep-cache-opt-in-keys");
    let pdb = setup(&scratch);
    let sdf = scratch.path("lig.sdf");
    fs::write(&sdf, parity_sdf(false)).unwrap();
    let flagged = scratch.path("flagged.sdf");
    fs::write(&flagged, parity_sdf(true)).unwrap();
    let cache = scratch.path("cache");

    // Receptor: same bytes, distinct identities for the requested policy.
    let rec = |extra: &[&str], out: &str, hit| {
        let receptor = prepare("receptor", &["--pdb", &pdb], out, Some(&cache), extra);
        key_of(&receptor, "receptor", out, hit)
    };
    let base = rec(&[], &scratch.path("r0"), false);
    let edo = |out: &str, hit| rec(&["--retain-edo-gol"], out, hit);
    let (ret_dir, replay_dir) = (scratch.path("r1"), scratch.path("r2"));
    assert_ne!(
        base,
        miss_then_hit(edo, &ret_dir, &replay_dir, &RECEPTOR_FILES)
    );

    // Ligand: strict and observed policies never share an entry.
    let lig = |src: &str, extra: &[&str], out: &str| {
        prepare("ligand", &["--sdf", src], out, Some(&cache), extra)
    };
    let strict_dir = scratch.path("l0");
    let strict = key_of(
        &lig(&flagged, &[], &strict_dir),
        "ligand",
        &strict_dir,
        false,
    );
    let observed = |out: &str, hit| {
        let ligand = lig(&flagged, &["--observed-v2000-carbon-stereo"], out);
        key_of(&ligand, "ligand", out, hit)
    };
    let (obs_dir, obs_replay) = (scratch.path("l1"), scratch.path("l2"));
    let files = ["preparation.json"];
    assert_ne!(
        strict,
        miss_then_hit(observed, &obs_dir, &obs_replay, &files)
    );
    // A strict miss on the flag-clear source is not rescued by the cache.
    let rejected = lig(&sdf, &[], &scratch.path("l3"));
    assert!(!rejected.status.success());

    // One complex pass with both opt-ins, replayed from the cache.
    let run = |tag: &str| {
        let out = scratch.path(tag);
        let text = ok(&bin(&[
            "prepare-complex-native",
            "--pdb",
            &pdb,
            "--sdf",
            &sdf,
            "--hydrogens",
            "keep",
            "--retain-edo-gol",
            "--observed-v2000-carbon-stereo",
            "--cache-dir",
            &cache,
            "--out-dir",
            &out,
            "--json",
        ]));
        (out, text)
    };
    let (_, first) = run("c1");
    assert!(
        first.contains("\"retained_solvent_policy\": \"edo-gol-ccd-v1\""),
        "{first}"
    );
    assert!(
        first.contains("\"observed_parity_source_atoms\": [1]"),
        "{first}"
    );
    let (second_dir, _) = run("c2");
    assert!(first.contains("\"cache_hit\": false"), "{first}");
    assert!(text(&second_dir, "complex-preparation.json").contains("\"cache_hit\": true"));
}

#[test]
fn sulfate_policy_isolates_cache_keys_and_replays_with_receipts() {
    let scratch = Scratch::new("ferrumdock-prep-cache-sulfate-keys");
    let pdb = setup(&scratch);
    let so4_pdb = scratch.path("so4.pdb");
    let sites = [
        ("S", [10.0, -6.0, 1.0]),
        ("O1", [10.849, -5.151, 1.849]),
        ("O2", [10.849, -6.849, 0.151]),
        ("O3", [9.151, -5.151, 0.151]),
        ("O4", [9.151, -6.849, 1.849]),
    ]
    .iter()
    .enumerate()
    .map(|(i, (n, p))| {
        format!(
            "HETATM{:>5}  {n:<3} SO4 A 301    {:8.3}{:8.3}{:8.3}  1.00 20.00          {:>2}\n",
            30 + i,
            p[0],
            p[1],
            p[2],
            &n[..1]
        )
    })
    .collect::<Vec<_>>()
    .concat();
    fs::write(
        &so4_pdb,
        MINI_RECEPTOR_PDB.replace("TER\nEND\n", &format!("TER\n{sites}END\n")),
    )
    .unwrap();
    let cache = scratch.path("cache");
    let rec = |tag: &str, src: &str, extra: &[&str]| {
        prepare(
            "receptor",
            &["--pdb", src],
            &scratch.path(tag),
            Some(&cache),
            extra,
        )
    };
    let key = |tag: &str, src: &str, extra: &[&str], hit| {
        key_of(&rec(tag, src, extra), "receptor", &scratch.path(tag), hit)
    };

    // Absence of the policy never shares an entry with a requested policy, and a
    // rejected (policy-off) preparation is not rescued by a cached policy-on entry.
    let base = key("r0", &pdb, &[], false);
    let on = key("r1", &so4_pdb, &["--retain-sulfate"], false);
    assert!(!rec("r2", &so4_pdb, &[]).status.success());
    let empty = key("r3", &pdb, &["--retain-sulfate"], false);
    assert_ne!(base, empty);
    assert_ne!(base, on);
    let both = key("r4", &pdb, &["--retain-sulfate", "--retain-edo-gol"], false);
    let edo = key("r5", &pdb, &["--retain-edo-gol"], false);
    assert_ne!(both, edo);
    assert_ne!(both, empty);

    // Replay is byte-identical and keeps the sulfate receipts.
    assert_eq!(key("r6", &so4_pdb, &["--retain-sulfate"], true), on);
    let replay_dir = scratch.path("r6");
    same_files(&scratch.path("r1"), &replay_dir, &RECEPTOR_FILES);
    assert!(text(&replay_dir, "preparation.json").contains("\"retained_sulfate_group_count\": 1"));
}

#[test]
fn retain_dms_cache_segregates_namespace_and_round_trips_report() {
    let s = Scratch::new("ferrumdock-prep-cache-dms-cache");
    let mut dms = String::new();
    for (i, (n, p)) in [
        ("S", [11.000, -13.500, 1.000]),
        ("O", [12.500, -13.500, 1.000]),
        ("C1", [10.474, -12.430, 2.348]),
        ("C2", [10.474, -12.430, -0.348]),
    ]
    .iter()
    .enumerate()
    {
        dms.push_str(&format!(
            "HETATM{:>5} {n:<4} DMS A 401    {:8.3}{:8.3}{:8.3}  1.00 20.00          {:>2}\n",
            40 + i,
            p[0],
            p[1],
            p[2],
            &n[..1]
        ));
    }
    let pdb = s.path("dms.pdb");
    fs::write(
        &pdb,
        MINI_RECEPTOR_PDB.replace("TER\nEND\n", &format!("TER\n{dms}END\n")),
    )
    .unwrap();
    let plain = setup(&s);
    let cache = s.path("cache");
    let run = |pdb: &str, extra: &[&str], out: &str| {
        prepare("receptor", &["--pdb", pdb], out, Some(&cache), extra)
    };
    let key = |pdb: &str, extra: &[&str], out: &str, hit| {
        key_of(&run(pdb, extra, out), "receptor", out, hit)
    };

    // Unrequested DMS fails closed and leaves the cache untouched.
    assert!(!run(&pdb, &[], &s.path("off")).status.success());
    let (miss, hit) = (s.path("miss"), s.path("hit"));
    let dms = |out: &str, hit| key(&pdb, &["--retain-dms"], out, hit);
    let miss_key = miss_then_hit(dms, &miss, &hit, &RECEPTOR_FILES);
    let report = text(&hit, "preparation.json");
    assert!(
        report.contains("\"retained_dms_group_count\": 1"),
        "{report}"
    );

    // The selected flag owns a distinct namespace even when no DMS group exists.
    let default_key = key(&plain, &[], &s.path("plain_default"), false);
    let requested = key(&plain, &["--retain-dms"], &s.path("plain_dms"), false);
    assert_ne!(default_key, requested);
    let default_hit = s.path("plain_default_hit");
    assert_eq!(key(&plain, &[], &default_hit, true), default_key);
    assert!(!text(&default_hit, "preparation.json").contains("dms"));

    // Shared entry between receptor and complex entry points.
    let source = ["--pdb", &pdb, "--smiles", "CCO", "--retain-dms"];
    let keys = complex_keys(&source, &s.path("complex"), &cache, [true, false]);
    assert_eq!(keys[0], miss_key);
    let marked = s.path("c, out_dir = x\nligand cache_hit = false, cache_key = y");
    assert_eq!(complex_keys(&source, &marked, &cache, [true, true]), keys);
}

// ---- --model-gol-oh / --retain-peg cache namespaces -------------------------

const GOL_NO_HO3: &str = "\
HETATM   40 C1   GOL A 202       2.000  -7.000   0.500  1.00 20.00           C
HETATM   41 O1   GOL A 202       1.300  -5.800   0.800  1.00 20.00           O
HETATM   42 C2   GOL A 202       3.520  -7.000   0.500  1.00 20.00           C
HETATM   43 O2   GOL A 202       4.000  -8.000   1.300  1.00 20.00           O
HETATM   44 C3   GOL A 202       4.280  -5.700   0.500  1.00 20.00           C
HETATM   45 O3   GOL A 202       5.400  -5.100  -0.100  1.00 20.00           O
HETATM   46 H11  GOL A 202       1.683  -7.312  -0.495  1.00 20.00           H
HETATM   47 H12  GOL A 202       1.683  -7.743   1.232  1.00 20.00           H
HETATM   48 HO1  GOL A 202       1.882  -5.199   1.270  1.00 20.00           H
HETATM   49 H2   GOL A 202       3.775  -7.233  -0.534  1.00 20.00           H
HETATM   50 HO2  GOL A 202       3.689  -8.848   0.974  1.00 20.00           H
HETATM   51 H31  GOL A 202       4.523  -5.595   1.557  1.00 20.00           H
HETATM   52 H32  GOL A 202       3.493  -4.993   0.237  1.00 20.00           H
";
const PEG_HEAVY: &str = "\
HETATM  120 O1   PEG A 401     -12.000  -9.000   0.500  1.00 20.00           O
HETATM  121 C1   PEG A 401     -10.570  -9.000   0.500  1.00 20.00           C
HETATM  122 C2   PEG A 401     -10.050  -7.572   0.500  1.00 20.00           C
HETATM  123 O2   PEG A 401     -10.422  -6.928   1.722  1.00 20.00           O
HETATM  124 C3   PEG A 401      -9.958  -5.577   1.778  1.00 20.00           C
HETATM  125 C4   PEG A 401     -10.488  -4.911   3.038  1.00 20.00           C
HETATM  126 O4   PEG A 401     -11.913  -4.818   2.966  1.00 20.00           O
";
const ZN_FAR: &str =
    "HETATM  160 ZN    ZN A 601      20.000  -9.000   1.000  1.00 20.00          ZN2+\n";

#[test]
fn model_gol_oh_and_retain_peg_cache_bits_are_independent_and_replay_the_report() {
    let s = Scratch::new("ferrumdock-prep-cache-gol-oh-peg-cache");
    let mixed = s.path("mixed.pdb");
    fs::write(
        &mixed,
        MINI_RECEPTOR_PDB.replace(
            "TER\nEND\n",
            &format!("TER\n{GOL_NO_HO3}{PEG_HEAVY}{ZN_FAR}END\n"),
        ),
    )
    .unwrap();
    let plain = setup(&s);
    let cache = s.path("cache");
    let run = |pdb: &str, extra: &[&str], out: &str| {
        prepare("receptor", &["--pdb", pdb], out, Some(&cache), extra)
    };
    let key = |pdb: &str, extra: &[&str], out: &str, hit| {
        key_of(&run(pdb, extra, out), "receptor", out, hit)
    };
    let flags = ["--model-gol-oh", "--retain-peg", "--allow-fixed-zinc"];

    // Cold miss, then a hit that replays byte-identical artifacts and report.
    assert!(!run(&mixed, &[], &s.path("off")).status.success());
    let (miss, hit) = (s.path("miss"), s.path("hit"));
    let opted = |out: &str, hit| key(&mixed, &flags, out, hit);
    let miss_key = miss_then_hit(opted, &miss, &hit, &RECEPTOR_FILES);
    let report = text(&hit, "preparation.json");
    for needle in [
        "\"modeled_gol_oh_count\": 1",
        "\"retained_peg_group_count\": 1",
    ] {
        assert!(report.contains(needle), "{report}");
    }
    // The complex entry point shares the receptor cache entry.
    let source = ["--pdb", &mixed, "--smiles", "CCO"];
    let source = [&source[..], &flags].concat();
    let [receptor_key, _] = complex_keys(&source, &s.path("complex"), &cache, [true, false]);
    assert_eq!(receptor_key, miss_key);

    // Every requested bit, alone and combined with the older solvent bit, owns a
    // distinct namespace even when no matching group exists in the source.
    let combos: [&[&str]; 6] = [
        &[],
        &["--retain-edo-gol"],
        &["--model-gol-oh"],
        &["--retain-peg"],
        &["--model-gol-oh", "--retain-peg"],
        &["--retain-edo-gol", "--model-gol-oh", "--retain-peg"],
    ];
    let keys: Vec<String> = combos
        .iter()
        .enumerate()
        .map(|(i, extra)| key(&plain, extra, &s.path(&format!("c{i}")), false))
        .collect();
    for (i, a) in keys.iter().enumerate() {
        for b in &keys[i + 1..] {
            assert_ne!(a, b);
        }
    }
    // Requested-but-absent replays molecule bytes equal to the default.
    same_files(&s.path("c0"), &s.path("c4"), &RECEPTOR_FILES[..2]);
    // The default namespace is unchanged and still hits.
    assert_eq!(key(&plain, &[], &s.path("c0_hit"), true), keys[0]);
}
