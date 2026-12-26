//! Prepared-only `prepared-library` through the real binary.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

fn bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .env_clear()
        .arg("prepared-library")
        .args(args)
        .output()
        .unwrap()
}

fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn p(s: &Scratch, name: &str) -> String {
    s.0.join(name).to_str().unwrap().to_owned()
}

fn fixtures() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

/// Copy fixture ligands into `sub/` and write a list in the scratch root.
fn setup(s: &Scratch, names: &[&str]) {
    fs::create_dir(s.0.join("sub")).unwrap();
    for n in names {
        for ext in ["fdmol", "pdbqt"] {
            let f = format!("{n}.{ext}");
            fs::copy(fixtures().join(&f), s.0.join("sub").join(&f)).unwrap();
        }
    }
    let list: String = names.iter().map(|n| format!("sub/{n}.fdmol\n")).collect();
    fs::write(s.0.join("list.txt"), list).unwrap();
}

fn build(s: &Scratch, dir: &str) -> Output {
    bin(&[
        "build",
        "--fdmol-list",
        &p(s, "list.txt"),
        "--out",
        &p(s, dir),
    ])
}

#[test]
fn packs_in_order_inspects_and_verifies() {
    let s = Scratch::new("fd-plib");
    setup(&s, &["two_torsion_ligand", "rigid_ligand"]);
    let b = build(&s, "lib");
    assert!(b.status.success(), "{}", err(&b));
    assert!(out(&b).contains("rows = 2"));
    let lib = p(&s, "lib");
    let v = bin(&["verify", &lib]);
    assert!(v.status.success(), "{}", err(&v));
    assert!(out(&v).contains("verified_rows = 2"));
    let r1 = bin(&["inspect", &lib, "--row", "1"]);
    assert!(r1.status.success(), "{}", err(&r1));
    assert!(out(&r1).contains("path = sub/rigid_ligand.fdmol"));
    assert!(out(&r1).contains("molecule_id = synthetic-rigid-ligand"));
    let r0 = out(&bin(&["inspect", &lib, "--row", "0"]));
    assert!(r0.contains("path = sub/two_torsion_ligand.fdmol"));
    // Self-contained: sources may disappear.
    fs::remove_dir_all(s.0.join("sub")).unwrap();
    assert!(bin(&["verify", &lib]).status.success());
    assert!(!bin(&["inspect", &lib, "--row", "2"]).status.success());
}

#[test]
#[cfg(target_os = "linux")]
fn screen_reads_verified_rows_without_sources_and_rejects_corrupt_resume() {
    let s = Scratch::new("fd-plib-screen");
    let src = fixtures().join("pdb_complexes/3ptb");
    for name in ["a", "b"] {
        let dir = s.0.join(name);
        fs::create_dir(&dir).unwrap();
        for file in ["ligand.fdmol", "ligand.pdbqt"] {
            fs::copy(src.join(file), dir.join(file)).unwrap();
        }
    }
    fs::write(s.0.join("list.txt"), "a/ligand.fdmol\nb/ligand.fdmol\n").unwrap();
    let built = build(&s, "lib");
    assert!(built.status.success(), "{}", err(&built));
    let run = |dest: &str, fields: &str, packed: bool| {
        let entry = |id: &str, field: &str| {
            format!(
                r#"{{"task_id":"{id}","receptor":"{}/receptor.fdmol","box_json":"{}/box.json",{field}}}"#,
                src.display(),
                src.display()
            )
        };
        let body = if packed {
            format!(
                "[{},{}]",
                entry("one", fields),
                entry("two", r#""ligand_row":0"#)
            )
        } else {
            format!("[{}]", entry("one", fields))
        };
        fs::write(s.0.join("screen.json"), body).unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_ferrumdock"));
        cmd.args([
            "screen",
            "--manifest",
            &p(&s, "screen.json"),
            "--out-dir",
            &p(&s, dest),
            "--backend",
            "cpu",
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "3",
            "--local-evals",
            "32",
            "--num-modes",
            "3",
            "--seed",
            "42",
            "--resume",
        ]);
        if packed {
            cmd.args(["--ligand-library", &p(&s, "lib")]);
        }
        cmd.output().unwrap()
    };
    let reference = run("files", r#""ligand":"a/ligand.fdmol""#, false);
    assert!(reference.status.success(), "{}", err(&reference));
    for name in ["a", "b"] {
        fs::remove_dir_all(s.0.join(name)).unwrap();
    }
    let row = r#""ligand_row":1"#;
    for field in [r#""ligand_row":2"#, r#""ligand_row":0,"ligand":"none""#] {
        assert!(!run("invalid", field, true).status.success());
    }
    let first = run("packed", row, true);
    assert!(first.status.success(), "{}", err(&first));
    assert_eq!(
        fs::read(p(&s, "files/tasks/one/poses.pdbqt")).unwrap(),
        fs::read(p(&s, "packed/tasks/one/poses.pdbqt")).unwrap()
    );
    assert!(fs::read_to_string(p(&s, "packed/tasks/two/manifest.json"))
        .unwrap()
        .contains("prepared-library.pack#row=0"));
    let replay = run("packed", row, true);
    assert!(
        replay.status.success() && out(&replay).contains("Verified finalized"),
        "{}",
        err(&replay)
    );
    assert!(!run("packed", r#""ligand_row":0"#, true).status.success());
    let pack = p(&s, "lib/prepared-library.pack");
    let mut bytes = fs::read(&pack).unwrap();
    bytes[8] ^= 1;
    fs::write(pack, bytes).unwrap();
    let bad = run("packed", row, true);
    assert!(
        !bad.status.success() && err(&bad).contains("hash mismatch"),
        "{}",
        err(&bad)
    );
}

#[test]
fn rejects_bad_lists_and_members_without_publishing() {
    let s = Scratch::new("fd-plib-bad");
    setup(&s, &["rigid_ligand"]);
    for (i, bad) in [
        "sub/rigid_ligand.fdmol\n\n",
        "/abs.fdmol\n",
        "../x.fdmol\n",
        "sub/rigid_ligand.fdmol\nsub/rigid_ligand.fdmol\n",
        "sub/missing.fdmol\n",
        "sub/rigid_ligand.fdmol\nsub/missing.fdmol\n",
        "sub/rigid_ligand.fdmol\r",
        "sub//rigid_ligand.fdmol\n",
        "sub/./rigid_ligand.fdmol\n",
    ]
    .iter()
    .enumerate()
    {
        fs::write(s.0.join("list.txt"), bad).unwrap();
        let name = format!("lib{i}");
        let b = build(&s, &name);
        assert_eq!(b.status.code(), Some(1), "{bad:?}");
        assert!(!s.0.join(&name).exists());
    }
    // A receptor is not a ligand.
    fs::copy(
        fixtures().join("mini_receptor.fdmol"),
        s.0.join("sub/r.fdmol"),
    )
    .unwrap();
    fs::copy(
        fixtures().join("mini_receptor.pdbqt"),
        s.0.join("sub/mini_receptor.pdbqt"),
    )
    .unwrap();
    fs::write(s.0.join("list.txt"), "sub/r.fdmol\n").unwrap();
    assert!(!build(&s, "libr").status.success());
    assert!(!s.0.join("libr").exists());
    let staged = fs::read_dir(&s.0)
        .unwrap()
        .filter(|e| {
            e.as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".fd-stage-")
        })
        .count();
    assert_eq!(staged, 0);
}

#[cfg(unix)]
#[test]
fn rejects_links_to_external_sources_or_packs() {
    use std::os::unix::fs::symlink;
    let s = Scratch::new("fd-plib-links");
    setup(&s, &["rigid_ligand"]);
    fs::write(s.0.join("list.txt"), "sub/rigid_ligand.fdmol\r\n").unwrap();
    assert!(build(&s, "lib").status.success());
    for relative in ["sub/rigid_ligand.pdbqt", "lib/prepared-library.pack"] {
        let file = s.0.join(relative);
        let saved = file.with_extension("saved");
        fs::rename(&file, &saved).unwrap();
        symlink(saved, file).unwrap();
    }
    assert!(!build(&s, "linked").status.success());
    assert!(!s.0.join("linked").exists());
    assert!(!bin(&["verify", &p(&s, "lib")]).status.success());
}

#[test]
fn refuses_retired_smiles_build_without_creating_output() {
    let s = Scratch::new("fd-plib-smiles");
    let out = p(&s, "out");
    let result = bin(&["build", "--smiles-file", "old.smi", "--out", &out]);
    assert_eq!(result.status.code(), Some(2));
    assert!(!Path::new(&out).exists());
}

#[test]
fn never_overwrites_and_detects_corruption_and_unknown_versions() {
    let s = Scratch::new("fd-plib-corrupt");
    setup(&s, &["rigid_ligand"]);
    assert!(build(&s, "lib").status.success());
    assert!(!build(&s, "lib").status.success());
    let lib = p(&s, "lib");

    let pack = s.0.join("lib/prepared-library.pack");
    let good = fs::read(&pack).unwrap();
    let mut bad = good.clone();
    let last = bad.len() - 2;
    bad[last] ^= 1;
    fs::write(&pack, &bad).unwrap();
    let v = bin(&["verify", &lib]);
    assert!(!v.status.success());
    assert!(err(&v).contains("hash mismatch"), "{}", err(&v));
    fs::write(&pack, &good[..good.len() - 1]).unwrap();
    assert!(!bin(&["inspect", &lib]).status.success());
    fs::write(&pack, &good).unwrap();

    let man = s.0.join("lib/prepared-library.manifest");
    let text = fs::read_to_string(&man).unwrap();
    fs::write(
        &man,
        text.replace("fd-prepared-library-v2", "fd-prepared-library-v1"),
    )
    .unwrap();
    let v = bin(&["verify", &lib]);
    assert!(!v.status.success());
    assert!(err(&v).contains("unsupported"), "{}", err(&v));
    fs::write(&man, text.replace("sub/rigid", "sub/Rigid")).unwrap();
    assert!(err(&bin(&["verify", &lib])).contains("rows_sha256"));
}
