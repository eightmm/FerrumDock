//! `--cache-dir` content-addressed native preparation and `prepare-complex-native`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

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
        let dir = std::env::temp_dir().join(format!(
            "ferrumdock-prep-cache-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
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
