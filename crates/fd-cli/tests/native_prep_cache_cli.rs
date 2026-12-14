//! `--cache-dir` content-addressed native preparation and `prepare-complex-native`.

use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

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

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ferrumdock-prep-cache-{label}-{}-{nanos}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        // Non-recursive create fails on any existing path, so Drop only removes our own.
        fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_owned()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn ok(o: &Output) -> String {
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    stdout(o)
}

fn key_of(text: &str) -> String {
    text.split("cache_key = ")
        .nth(1)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .to_owned()
}

fn read(dir: &str, name: &str) -> Vec<u8> {
    fs::read(Path::new(dir).join(name)).unwrap()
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

#[test]
fn ligand_miss_then_hit_is_byte_identical() {
    let s = Scratch::new("lig");
    let cache = s.path("cache");
    let (a, b) = (s.path("a"), s.path("b"));
    let run = |out: &str| {
        bin(&[
            "prepare-ligand-native",
            "--smiles",
            "OCCc1ccccc1C(N)=O",
            "--seed",
            "3",
            "--out-dir",
            out,
            "--cache-dir",
            &cache,
        ])
    };
    let first = ok(&run(&a));
    assert!(first.contains("cache_hit = false"), "{first}");
    let second = ok(&run(&b));
    assert!(second.contains("cache_hit = true"), "{second}");
    assert_eq!(key_of(&first), key_of(&second));
    let sidecar =
        fs::read_to_string(Path::new(&cache).join(key_of(&first)).join("entry.json")).unwrap();
    assert!(sidecar.contains("\"schema\": \"native-prep-cache-v2\""));
    assert!(sidecar.contains("\"preparation_build_id\": \""));
    for name in ["ligand.pdbqt", "ligand.fdmol", "preparation.json"] {
        assert_eq!(read(&a, name), read(&b, name), "{name}");
    }
    // Output without a cache is unchanged.
    let plain = s.path("plain");
    let line = ok(&bin(&[
        "prepare-ligand-native",
        "--smiles",
        "OCCc1ccccc1C(N)=O",
        "--seed",
        "3",
        "--out-dir",
        &plain,
    ]));
    assert!(!line.contains("cache_"), "{line}");
    assert_eq!(read(&a, "ligand.pdbqt"), read(&plain, "ligand.pdbqt"));
    // Hits still honor the no-clobber rule on --out-dir.
    let blocked = run(&b);
    assert_eq!(blocked.status.code(), Some(2));
    let again = bin(&[
        "prepare-ligand-native",
        "--smiles",
        "OCCc1ccccc1C(N)=O",
        "--seed",
        "3",
        "--out-dir",
        &b,
        "--cache-dir",
        &cache,
        "--overwrite",
    ]);
    assert!(ok(&again).contains("cache_hit = true"));
}

#[test]
fn fixed_ion_cache_keys_isolate_policies_and_share_complex_entrypoint() {
    let s = Scratch::new("fixed-ion-cache");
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
        let mut args = vec![
            "prepare-receptor-native",
            "--pdb",
            pdb,
            "--out-dir",
            out,
            "--cache-dir",
            &cache,
        ];
        args.extend_from_slice(extra);
        bin(&args)
    };

    // Identical Zn-only PDB gets distinct cache keys and policy metadata per policy;
    // strict default fails closed without hitting or polluting cache entries.
    let zn_old = ok(&run_rec(
        &zn_pdb,
        &["--allow-fixed-zinc"],
        &s.path("zn_old"),
    ));
    let zn_hit = ok(&run_rec(
        &zn_pdb,
        &["--allow-fixed-zinc"],
        &s.path("zn_old_hit"),
    ));
    let zn_div = ok(&run_rec(
        &zn_pdb,
        &["--allow-fixed-divalent-ions"],
        &s.path("zn_div"),
    ));
    assert!(zn_old.contains("cache_hit = false") && zn_hit.contains("cache_hit = true"));
    assert!(zn_div.contains("cache_hit = false"));
    assert_eq!(key_of(&zn_old), key_of(&zn_hit));
    assert_ne!(key_of(&zn_old), key_of(&zn_div));
    assert!(
        String::from_utf8(read(&s.path("zn_old"), "preparation.json"))
            .unwrap()
            .contains("\"fixed_ion_policy\": \"zn-pdb-hetatm-v1\"")
    );
    assert!(
        String::from_utf8(read(&s.path("zn_div"), "preparation.json"))
            .unwrap()
            .contains("\"fixed_ion_policy\": \"divalent-pdb-hetatm-v1\"")
    );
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
        let out = ok(&run_rec(&plain_pdb, extra, &s.path(tag)));
        assert!(out.contains("cache_hit = false"), "{tag}: {out}");
        assert!(plain_keys.insert(key_of(&out)), "duplicate key for {tag}");
    }

    // Shared cache hit across prepare-receptor-native and prepare-complex-native.
    let (m_a, m_b) = (s.path("mix_a"), s.path("mix_b"));
    let mix_miss = ok(&run_rec(&mixed_pdb, &["--allow-fixed-divalent-ions"], &m_a));
    let mix_hit = ok(&run_rec(&mixed_pdb, &["--allow-fixed-divalent-ions"], &m_b));
    let mix_key = key_of(&mix_miss);
    assert!(mix_miss.contains("cache_hit = false") && mix_hit.contains("cache_hit = true"));
    assert_eq!(mix_key, key_of(&mix_hit));
    for name in ["receptor.pdbqt", "receptor.fdmol", "preparation.json"] {
        assert_eq!(read(&m_a, name), read(&m_b, name), "{name}");
    }
    let complex_out = s.path("complex_hit");
    let complex_stdout = ok(&bin(&[
        "prepare-complex-native",
        "--pdb",
        &mixed_pdb,
        "--allow-fixed-divalent-ions",
        "--smiles",
        "OCCO",
        "--seed",
        "1",
        "--out-dir",
        &complex_out,
        "--cache-dir",
        &cache,
    ]));
    assert!(
        complex_stdout.contains(&format!("receptor cache_hit = true, cache_key = {mix_key}")),
        "{complex_stdout}"
    );
    assert!(
        !run_rec(&mixed_pdb, &["--allow-fixed-zinc"], &s.path("mix_zn"))
            .status
            .success()
    );
}

#[test]
fn cache_keys_isolate_options() {
    let s = Scratch::new("keys");
    let pdb = setup(&s);
    let cache = s.path("cache");
    let lig = |n: &str, extra: &[&str]| {
        let out = s.path(n);
        let mut args = vec![
            "prepare-ligand-native",
            "--smiles",
            "OCCO",
            "--out-dir",
            &out,
            "--cache-dir",
            &cache,
        ];
        args.extend_from_slice(extra);
        key_of(&ok(&bin(&args)))
    };
    let base = lig("l0", &[]);
    assert_ne!(base, lig("l1", &["--scoring", "ad4"]));
    assert_ne!(base, lig("l2", &["--seed", "9"]));
    assert_ne!(base, lig("l3", &["--scoring", "vinardo"]));
    let rec = |n: &str, extra: &[&str]| {
        let out = s.path(n);
        let mut args = vec![
            "prepare-receptor-native",
            "--pdb",
            &pdb,
            "--out-dir",
            &out,
            "--cache-dir",
            &cache,
        ];
        args.extend_from_slice(extra);
        key_of(&ok(&bin(&args)))
    };
    let rbase = rec("r0", &[]);
    assert_ne!(rbase, rec("r1", &["--chains", "A"]));
    assert_ne!(rbase, rec("r2", &["--termini", "neutral-n"]));
    assert_ne!(rbase, rec("r3", &["--scoring", "ad4"]));
    assert_ne!(rbase, base);
    let hit = ok(&bin(&[
        "prepare-receptor-native",
        "--pdb",
        &pdb,
        "--out-dir",
        &s.path("r4"),
        "--cache-dir",
        &cache,
    ]));
    assert!(hit.contains("cache_hit = true"), "{hit}");
    assert_eq!(key_of(&hit), rbase);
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
    assert!(
        id.len() == 64 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "build ID is not a lowercase SHA-256 digest"
    );
    id
}

#[test]
fn build_fingerprint_binds_effective_rustflags() {
    assert!(is_rustflags_var(
        "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS"
    ));
    assert!(!is_rustflags_var("CARGO_TARGET_DIR"));
    // The space puts whitespace in the remap argument and target dirs on every host.
    let scratch = Scratch::new("rust flags");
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
    let s = Scratch::new("corrupt");
    let cache = s.path("cache");
    let args = |out: &str, cache: &str| {
        bin(&[
            "prepare-ligand-native",
            "--smiles",
            "OCCO",
            "--out-dir",
            out,
            "--cache-dir",
            cache,
        ])
    };
    let key = key_of(&ok(&args(&s.path("a"), &cache)));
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
        assert!(String::from_utf8_lossy(&result.stderr).contains("corrupt"));
        assert!(!Path::new(&out).exists(), "no output on corrupt cache");
        fs::write(&path, original).unwrap();
    }
    assert!(ok(&args(&s.path("ok"), &cache)).contains("cache_hit = true"));

    let link = s.path("link");
    std::os::unix::fs::symlink(&cache, &link).unwrap();
    let rejected = args(&s.path("c"), &link);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("symlink"));
    // A symlinked entry directory is refused too.
    let other = s.path("cache2");
    fs::create_dir_all(&other).unwrap();
    std::os::unix::fs::symlink(&entry, Path::new(&other).join(&key)).unwrap();
    assert!(!args(&s.path("d"), &other).status.success());
}

#[test]
fn complex_end_to_end_with_cache_then_score_and_dock() {
    let s = Scratch::new("complex");
    let pdb = setup(&s);
    let cache = s.path("cache");
    let (a, b) = (s.path("a"), s.path("b"));
    let run = |out: &str| {
        bin(&[
            "prepare-complex-native",
            "--pdb",
            &pdb,
            "--smiles",
            "OCCO",
            "--seed",
            "1",
            "--out-dir",
            out,
            "--cache-dir",
            &cache,
            "--json",
        ])
    };
    let first = ok(&run(&a));
    assert!(first.contains("ferrumdock-native-complex-preparation-v1"));
    assert!(first.contains("\"cache_hit\": false"), "{first}");
    let second = ok(&run(&b));
    assert!(second.contains("\"cache_hit\": true"), "{second}");
    assert!(!second.contains("\"cache_hit\": false"));
    for name in [
        "receptor.pdbqt",
        "receptor.fdmol",
        "ligand.pdbqt",
        "ligand.fdmol",
    ] {
        assert_eq!(read(&a, name), read(&b, name), "{name}");
    }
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
    let s = Scratch::new("complex-fail");
    let pdb = setup(&s);
    let out = s.path("out");
    let bad_ligand = bin(&[
        "prepare-complex-native",
        "--pdb",
        &pdb,
        "--smiles",
        "not a smiles (",
        "--out-dir",
        &out,
    ]);
    assert!(!bad_ligand.status.success());
    assert!(!Path::new(&out).exists());
    let bad_receptor = bin(&[
        "prepare-complex-native",
        "--pdb",
        &s.path("missing.pdb"),
        "--smiles",
        "OCCO",
        "--out-dir",
        &out,
    ]);
    assert!(!bad_receptor.status.success());
    assert!(!Path::new(&out).exists());
    // Existing outputs block a rerun without --overwrite.
    let good = |extra: &[&str]| {
        let mut args = vec![
            "prepare-complex-native",
            "--pdb",
            &pdb,
            "--smiles",
            "OCCO",
            "--out-dir",
            &out,
        ];
        args.extend_from_slice(extra);
        bin(&args)
    };
    ok(&good(&[]));
    assert_eq!(good(&[]).status.code(), Some(2));
    ok(&good(&["--overwrite"]));
}

#[test]
fn receptor_cache_keys_isolate_disulfide_and_omit_box_policies() {
    let scratch = Scratch::new("receptor-policy-keys");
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
        let run = |tag: &str| {
            let out = scratch.path(&format!("out{i}{tag}"));
            let mut args = vec![
                "prepare-receptor-native",
                "--pdb",
                &pdb,
                "--out-dir",
                &out,
                "--cache-dir",
                &cache,
            ];
            args.extend_from_slice(extra);
            ok(&bin(&args))
        };
        let miss = run("a");
        assert!(miss.contains("cache_hit = false"), "{miss}");
        let hit = run("b");
        assert!(hit.contains("cache_hit = true"), "{hit}");
        assert_eq!(key_of(&miss), key_of(&hit));
        keys.push(key_of(&miss));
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
    let scratch = Scratch::new("opt-in-keys");
    let pdb = setup(&scratch);
    let sdf = scratch.path("lig.sdf");
    fs::write(&sdf, parity_sdf(false)).unwrap();
    let flagged = scratch.path("flagged.sdf");
    fs::write(&flagged, parity_sdf(true)).unwrap();
    let cache = scratch.path("cache");

    // Receptor: same bytes, distinct identities for the requested policy.
    let rec = |tag: &str, extra: &[&str]| {
        let out = scratch.path(tag);
        let mut args = vec![
            "prepare-receptor-native",
            "--pdb",
            &pdb,
            "--out-dir",
            &out,
            "--cache-dir",
            &cache,
        ];
        args.extend_from_slice(extra);
        let text = ok(&bin(&args));
        (out, text)
    };
    let (_, base) = rec("r0", &[]);
    let (ret_dir, retained) = rec("r1", &["--retain-edo-gol"]);
    assert!(retained.contains("cache_hit = false"), "{retained}");
    assert_ne!(key_of(&base), key_of(&retained));
    let (replay_dir, replay) = rec("r2", &["--retain-edo-gol"]);
    assert!(replay.contains("cache_hit = true"), "{replay}");
    assert_eq!(key_of(&retained), key_of(&replay));
    for name in ["receptor.pdbqt", "receptor.fdmol", "preparation.json"] {
        assert_eq!(read(&ret_dir, name), read(&replay_dir, name), "{name}");
    }

    // Ligand: strict and observed policies never share an entry.
    let lig = |tag: &str, src: &str, extra: &[&str]| {
        let out = scratch.path(tag);
        let mut args = vec![
            "prepare-ligand-native",
            "--sdf",
            src,
            "--out-dir",
            &out,
            "--cache-dir",
            &cache,
        ];
        args.extend_from_slice(extra);
        let text = ok(&bin(&args));
        (out, text)
    };
    let (_, strict) = lig("l0", &flagged, &[]);
    let (obs_dir, observed) = lig("l1", &flagged, &["--observed-v2000-carbon-stereo"]);
    assert!(observed.contains("cache_hit = false"), "{observed}");
    assert_ne!(key_of(&strict), key_of(&observed));
    let (obs_replay, hit) = lig("l2", &flagged, &["--observed-v2000-carbon-stereo"]);
    assert!(hit.contains("cache_hit = true"), "{hit}");
    assert_eq!(key_of(&observed), key_of(&hit));
    assert_eq!(
        read(&obs_dir, "preparation.json"),
        read(&obs_replay, "preparation.json")
    );
    // A strict miss on the flag-clear source is not rescued by the cache.
    let bad = scratch.path("l3");
    let rejected = bin(&[
        "prepare-ligand-native",
        "--sdf",
        &sdf,
        "--out-dir",
        &bad,
        "--cache-dir",
        &cache,
    ]);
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
    assert!(
        String::from_utf8_lossy(&read(&second_dir, "complex-preparation.json"))
            .contains("\"cache_hit\": true")
    );
}

#[test]
fn sulfate_policy_isolates_cache_keys_and_replays_with_receipts() {
    let scratch = Scratch::new("sulfate-keys");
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
        let out = scratch.path(tag);
        let mut args = vec![
            "prepare-receptor-native",
            "--pdb",
            src,
            "--out-dir",
            &out,
            "--cache-dir",
            &cache,
        ];
        args.extend_from_slice(extra);
        let res = bin(&args);
        (out, res)
    };

    // Absence of the policy never shares an entry with a requested policy, and a
    // rejected (policy-off) preparation is not rescued by a cached policy-on entry.
    let (_, base) = rec("r0", &pdb, &[]);
    let base = ok(&base);
    let (on_dir, on) = rec("r1", &so4_pdb, &["--retain-sulfate"]);
    let on = ok(&on);
    assert!(on.contains("cache_hit = false"), "{on}");
    let (_, off) = rec("r2", &so4_pdb, &[]);
    assert!(!off.status.success());
    let (_, empty) = rec("r3", &pdb, &["--retain-sulfate"]);
    let empty = ok(&empty);
    assert_ne!(key_of(&base), key_of(&empty));
    assert_ne!(key_of(&base), key_of(&on));
    let (_, both) = rec("r4", &pdb, &["--retain-sulfate", "--retain-edo-gol"]);
    let both = ok(&both);
    let (_, edo) = rec("r5", &pdb, &["--retain-edo-gol"]);
    let edo = ok(&edo);
    assert_ne!(key_of(&both), key_of(&edo));
    assert_ne!(key_of(&both), key_of(&empty));

    // Replay is byte-identical and keeps the sulfate receipts.
    let (replay_dir, replay) = rec("r6", &so4_pdb, &["--retain-sulfate"]);
    let replay = ok(&replay);
    assert!(replay.contains("cache_hit = true"), "{replay}");
    assert_eq!(key_of(&on), key_of(&replay));
    for name in ["receptor.pdbqt", "receptor.fdmol", "preparation.json"] {
        assert_eq!(read(&on_dir, name), read(&replay_dir, name), "{name}");
    }
    assert!(
        String::from_utf8_lossy(&read(&replay_dir, "preparation.json"))
            .contains("\"retained_sulfate_group_count\": 1")
    );
}

#[test]
fn retain_dms_cache_segregates_namespace_and_round_trips_report() {
    let s = Scratch::new("dms-cache");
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
        let mut args = vec![
            "prepare-receptor-native",
            "--pdb",
            pdb,
            "--out-dir",
            out,
            "--cache-dir",
            &cache,
        ];
        args.extend_from_slice(extra);
        bin(&args)
    };

    // Unrequested DMS fails closed and leaves the cache untouched.
    assert!(!run(&pdb, &[], &s.path("off")).status.success());
    let miss = ok(&run(&pdb, &["--retain-dms"], &s.path("miss")));
    let hit = ok(&run(&pdb, &["--retain-dms"], &s.path("hit")));
    assert!(miss.contains("cache_hit = false"), "{miss}");
    assert!(hit.contains("cache_hit = true"), "{hit}");
    assert_eq!(key_of(&miss), key_of(&hit));
    for name in ["receptor.pdbqt", "receptor.fdmol", "preparation.json"] {
        assert_eq!(
            read(&s.path("miss"), name),
            read(&s.path("hit"), name),
            "{name}"
        );
    }
    let report = String::from_utf8(read(&s.path("hit"), "preparation.json")).unwrap();
    assert!(
        report.contains("\"retained_dms_group_count\": 1"),
        "{report}"
    );

    // The selected flag owns a distinct namespace even when no DMS group exists.
    let default_run = ok(&run(&plain, &[], &s.path("plain_default")));
    let requested = ok(&run(&plain, &["--retain-dms"], &s.path("plain_dms")));
    assert_ne!(key_of(&default_run), key_of(&requested));
    let default_hit = ok(&run(&plain, &[], &s.path("plain_default_hit")));
    assert!(default_hit.contains("cache_hit = true"), "{default_hit}");
    assert_eq!(key_of(&default_run), key_of(&default_hit));
    assert!(
        !String::from_utf8(read(&s.path("plain_default_hit"), "preparation.json"))
            .unwrap()
            .contains("dms")
    );

    // Shared entry between receptor and complex entry points.
    let complex = ok(&bin(&[
        "prepare-complex-native",
        "--pdb",
        &pdb,
        "--smiles",
        "CCO",
        "--retain-dms",
        "--out-dir",
        &s.path("complex"),
        "--cache-dir",
        &cache,
    ]));
    assert!(
        complex.contains(&format!(
            "receptor cache_hit = true, cache_key = {}",
            key_of(&miss)
        )),
        "{complex}"
    );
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
    let s = Scratch::new("gol-oh-peg-cache");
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
        let mut args = vec![
            "prepare-receptor-native",
            "--pdb",
            pdb,
            "--out-dir",
            out,
            "--cache-dir",
            &cache,
        ];
        args.extend_from_slice(extra);
        bin(&args)
    };
    let flags = ["--model-gol-oh", "--retain-peg", "--allow-fixed-zinc"];

    // Cold miss, then a hit that replays byte-identical artifacts and report.
    assert!(!run(&mixed, &[], &s.path("off")).status.success());
    let miss = ok(&run(&mixed, &flags, &s.path("miss")));
    let hit = ok(&run(&mixed, &flags, &s.path("hit")));
    assert!(miss.contains("cache_hit = false"), "{miss}");
    assert!(hit.contains("cache_hit = true"), "{hit}");
    assert_eq!(key_of(&miss), key_of(&hit));
    for name in ["receptor.pdbqt", "receptor.fdmol", "preparation.json"] {
        assert_eq!(
            read(&s.path("miss"), name),
            read(&s.path("hit"), name),
            "{name}"
        );
    }
    let report = String::from_utf8(read(&s.path("hit"), "preparation.json")).unwrap();
    for needle in [
        "\"modeled_gol_oh_count\": 1",
        "\"retained_peg_group_count\": 1",
    ] {
        assert!(report.contains(needle), "{report}");
    }
    // The complex entry point shares the receptor cache entry.
    let complex = ok(&bin(&[
        "prepare-complex-native",
        "--pdb",
        &mixed,
        "--smiles",
        "CCO",
        "--model-gol-oh",
        "--retain-peg",
        "--allow-fixed-zinc",
        "--out-dir",
        &s.path("complex"),
        "--cache-dir",
        &cache,
    ]));
    assert!(complex.contains(&key_of(&miss)), "{complex}");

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
        .map(|(i, extra)| key_of(&ok(&run(&plain, extra, &s.path(&format!("c{i}"))))))
        .collect();
    for (i, a) in keys.iter().enumerate() {
        for b in &keys[i + 1..] {
            assert_ne!(a, b);
        }
    }
    // Requested-but-absent replays molecule bytes equal to the default.
    for name in ["receptor.pdbqt", "receptor.fdmol"] {
        assert_eq!(
            read(&s.path("c0"), name),
            read(&s.path("c4"), name),
            "{name}"
        );
    }
    // The default namespace is unchanged and still hits.
    let again = ok(&run(&plain, &[], &s.path("c0_hit")));
    assert!(again.contains("cache_hit = true"), "{again}");
    assert_eq!(key_of(&again), keys[0]);
}
