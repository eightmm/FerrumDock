use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use fd_chem::ensemble::load_receptor_ensemble;
use fd_chem::{load_prepared_molecule, sha256_hex, Element};

#[allow(dead_code)]
#[path = "../src/json_min.rs"]
mod json_min;
use json_min::{Parser, Value};

const CENTER_3PTB: &str = "-1.8555,14.366,16.748";
const CENTER_1STP: &str = "11.4195,2.371,-11.3725";
const SIZE: &str = "20,20,20";
const FRAME: &str = "prepared-pocket";
const STATE: &str = "test-receptor";

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let root = std::env::temp_dir().join(format!(
                "ferrumdock-sc0-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            ));
            match fs::create_dir(&root) {
                Ok(()) => return Self(root),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("{}: {err}", root.display()),
            }
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixture(target: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes")
        .join(target)
}

fn generate_args<'a>(input: &'a Path, out: &'a Path, center: &'a str) -> [&'a str; 15] {
    [
        "receptor-sidechains",
        "--receptor",
        input.to_str().unwrap(),
        "--out-dir",
        out.to_str().unwrap(),
        "--state-id",
        STATE,
        "--frame",
        FRAME,
        "--center",
        center,
        "--size",
        SIZE,
        "--seed",
        "42",
    ]
}

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}

fn check_exit(output: Output, code: i32) -> String {
    let diagnostic = String::from_utf8(output.stderr).unwrap();
    assert_eq!(
        output.status.code(),
        Some(code),
        "stdout: {}\nstderr: {diagnostic}",
        String::from_utf8_lossy(&output.stdout),
    );
    diagnostic
}

fn json(path: &Path) -> Value {
    Parser::new(&fs::read_to_string(path).unwrap())
        .parse_document()
        .unwrap()
}

fn field<'a>(value: &'a Value, key: &str) -> &'a Value {
    let Value::Object(fields) = value else {
        panic!("expected object for {key}: {value:?}");
    };
    &fields.iter().find(|(name, _)| name == key).unwrap().1
}

fn array(value: &Value) -> &[Value] {
    let Value::Array(entries) = value else {
        panic!("expected array: {value:?}");
    };
    entries
}

fn integer(value: &Value) -> usize {
    let Value::Number(number) = value else {
        panic!("expected number: {value:?}");
    };
    assert_eq!(number.fract(), 0.0);
    assert!(*number >= 0.0);
    *number as usize
}

fn string(value: &Value) -> &str {
    let Value::String(text) = value else {
        panic!("expected string: {value:?}");
    };
    text
}

fn ligand_ensemble(fixture: &Path, dir: &Path, center: &str) -> PathBuf {
    for file in ["ligand.fdmol", "ligand.pdbqt"] {
        fs::copy(fixture.join(file), dir.join(file)).unwrap();
    }
    let molecule = load_prepared_molecule(&dir.join("ligand.fdmol")).unwrap();
    let mut manifest = format!(
        "fdensemble-v1\nrole=ligand\nstate_id=test-ligand\nreference=ligand\nframe={FRAME}\ncenter={center}\nsize={SIZE}\nmember ligand ligand.fdmol fixture\n"
    );
    for atom in &molecule.atoms {
        let serial = atom.raw.serial;
        writeln!(manifest, "atom ligand a{serial} {serial}").unwrap();
    }
    let path = dir.join("ligand.fdensemble");
    fs::write(&path, manifest).unwrap();
    path
}

fn unchanged_sidecar_fields(bytes: &[u8]) -> Vec<&str> {
    std::str::from_utf8(bytes)
        .unwrap()
        .split_inclusive('\n')
        .filter(|line| {
            !matches!(
                line.split_ascii_whitespace().next(),
                Some("pdbqt" | "input_sha256")
            )
        })
        .collect()
}

fn real_generated_members_dock(target: &str, center: &str, replay: bool) {
    let scratch = Scratch::new();
    let fixture = fixture(target);
    let out = scratch.0.join("receptor-bundle");
    let source = fixture.join("receptor.fdmol");
    check_exit(cli(&generate_args(&source, &out, center)), 0);
    let receptor_path = out.join("receptor.fdensemble");
    let manifest = load_receptor_ensemble(&receptor_path).unwrap();
    assert_eq!(manifest.state_id, STATE);
    assert_eq!(manifest.frame, FRAME);
    assert_eq!(manifest.reference_member_id, "input");
    let count = manifest.members.len();
    assert!(
        (2..=8).contains(&count),
        "{target} retained {count} members"
    );

    let input = &manifest.members[0];
    assert_eq!(input.member_id, "input");
    assert_eq!(
        input.pdbqt_bytes,
        fs::read(fixture.join("receptor.pdbqt")).unwrap()
    );
    let original_sidecar = fs::read(&source).unwrap();
    let mut unique_coords = BTreeSet::new();
    let mut observed_mobile = BTreeSet::new();
    let input_text = std::str::from_utf8(&input.pdbqt_bytes).unwrap();
    for member in &manifest.members {
        assert!(unique_coords.insert(&member.pdbqt_sha256));
        assert_eq!(member.canonical_to_index, input.canonical_to_index);
        assert_eq!(member.molecule.bonds, input.molecule.bonds);
        assert_eq!(
            unchanged_sidecar_fields(&member.manifest_bytes),
            unchanged_sidecar_fields(&original_sidecar)
        );
        let text = std::str::from_utf8(&member.pdbqt_bytes).unwrap();
        let mut records = text.split_inclusive('\n');
        for old in input_text.split_inclusive('\n') {
            let new = records.next().unwrap();
            if old.starts_with("ATOM") || old.starts_with("HETATM") {
                assert_eq!((&old[..30], &old[54..]), (&new[..30], &new[54..]));
            } else {
                assert_eq!(old, new);
            }
        }
        assert!(records.next().is_none());
        for (original, generated) in input.molecule.atoms.iter().zip(&member.molecule.atoms) {
            let key = format!("a{}", original.raw.serial);
            assert_eq!(original.raw.serial, generated.raw.serial);
            assert_eq!(original.xs_type, generated.xs_type);
            assert_eq!(original.raw.partial_charge, generated.raw.partial_charge);
            assert_eq!(
                original.retained_parent_serial,
                generated.retained_parent_serial
            );
            if original.raw.position_angstrom != generated.raw.position_angstrom {
                observed_mobile.insert(key);
            } else {
                assert_eq!(original.raw.raw_record, generated.raw.raw_record);
            }
        }
    }
    assert_eq!(manifest.mobile_atom_ids, observed_mobile);
    assert!(
        observed_mobile
            .iter()
            .any(|id| { input.molecule.atoms[input.canonical_to_index[id]].element == Element::H }),
        "expected {target} to exercise retained hydrogen motion"
    );

    let provenance = json(&out.join("generation.json"));
    assert_eq!(integer(field(&provenance, "members_retained")), count);
    assert_eq!(integer(field(&provenance, "member_shortfall")), 8 - count);
    assert_eq!(
        string(field(field(&provenance, "source"), "fdmol_sha256")),
        sha256_hex(&original_sidecar)
    );
    assert_eq!(
        string(field(field(&provenance, "ensemble"), "sha256")),
        manifest.manifest_sha256
    );
    let work = field(&provenance, "work");
    assert_eq!(integer(field(work, "proposal_limit")), 128);
    assert!(integer(field(work, "pair_visits")) > 0);
    assert!(integer(field(work, "pair_visits")) <= integer(field(work, "pair_visit_limit")));
    assert_eq!(
        integer(field(work, "proposals_used")),
        array(field(work, "trials")).len()
    );
    assert_eq!(
        array(field(&provenance, "mobile_atoms")).len(),
        observed_mobile.len()
    );
    assert!(!out.join(".validation.fdensemble").exists());

    if replay {
        let duplicate = scratch.0.join("replay");
        check_exit(cli(&generate_args(&source, &duplicate, center)), 0);
        assert_eq!(
            fs::read_dir(&out).unwrap().count(),
            fs::read_dir(&duplicate).unwrap().count()
        );
        for entry in fs::read_dir(&out).unwrap() {
            let entry = entry.unwrap();
            assert_eq!(
                fs::read(entry.path()).unwrap(),
                fs::read(duplicate.join(entry.file_name())).unwrap(),
                "{:?}",
                entry.file_name()
            );
        }
    }

    let ligand = ligand_ensemble(&fixture, &scratch.0, center);
    let dock = scratch.0.join("dock");
    check_exit(
        cli(&[
            "dock",
            "--receptor-ensemble",
            receptor_path.to_str().unwrap(),
            "--ligand-ensemble",
            ligand.to_str().unwrap(),
            "--out-dir",
            dock.to_str().unwrap(),
            "--backend",
            "cpu",
            "--cpu-threads",
            "1",
            "--seed",
            "42",
            "--spacing",
            "1.25",
            "--mc-steps",
            "4",
            "--local-evals",
            "48",
            "--ensemble-starts",
            "1",
            "--num-modes",
            &count.to_string(),
            "--ensemble-max-proposals",
            &(4 * count).to_string(),
            "--ensemble-max-evaluations",
            &((5 * 48 + 1) * count).to_string(),
        ]),
        0,
    );
    let result = json(&dock.join("manifest.json"));
    assert_eq!(string(field(&result, "schema")), "fd-dock-ensemble-v1");
    let starts = array(field(&result, "starts"));
    let searched = starts
        .iter()
        .map(|start| {
            assert_eq!(string(field(start, "status")), "completed");
            string(field(start, "receptor_member_id"))
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(starts.len(), count);
    assert_eq!(
        searched,
        manifest
            .members
            .iter()
            .map(|member| member.member_id.as_str())
            .collect()
    );
    let mut generated_poses = 0;
    for candidate in array(field(&result, "candidates")) {
        if string(field(candidate, "status")) == "retained" {
            let id = string(field(candidate, "receptor_member_id"));
            let matched = string(field(
                field(candidate, "selection"),
                "matched_receptor_pdbqt",
            ));
            assert_eq!(
                fs::read(dock.join(matched)).unwrap(),
                fs::read(out.join(format!("{id}.pdbqt"))).unwrap(),
            );
            generated_poses += usize::from(id != "input");
        }
    }
    assert!(
        generated_poses > 0,
        "{target} retained no docked pose matched to a generated member"
    );
    println!(
        "{target}: members [{}], charged {} pair visits, completed {count} CPU starts, retained {} poses ({generated_poses} on generated members)",
        searched.into_iter().collect::<Vec<_>>().join(", "),
        integer(field(work, "pair_visits")),
        integer(field(field(&result, "summary"), "poses_written")),
    );
}

#[test]
fn generated_3ptb_members_replay_and_dock() {
    real_generated_members_dock("3ptb", CENTER_3PTB, true);
}

#[test]
fn generated_1stp_members_dock() {
    real_generated_members_dock("1stp", CENTER_1STP, false);
}

#[test]
fn generation_refuses_bad_input_and_preserves_existing_output() {
    let scratch = Scratch::new();
    let fixture = fixture("3ptb");
    let out = scratch.0.join("generated");
    let source = fixture.join("receptor.fdmol");
    let base = generate_args(&source, &out, CENTER_3PTB);
    for (flag, invalid) in [
        ("--state-id", "bad state"),
        ("--frame", "../frame"),
        ("--center", "NaN,0,0"),
        ("--size", "0,5,5"),
        ("--seed", "-1"),
    ] {
        let mut args = base;
        let offset = args.iter().position(|&arg| arg == flag).unwrap();
        args[offset + 1] = invalid;
        assert!(check_exit(cli(&args), 2).contains(flag));
        assert!(!out.exists());
    }
    assert!(check_exit(cli(&base[..13]), 2).contains("--seed"));
    let ligand = fixture.join("ligand.fdmol");
    check_exit(cli(&generate_args(&ligand, &out, CENTER_3PTB)), 1);
    assert!(!out.exists());

    fs::create_dir(&out).unwrap();
    assert!(check_exit(cli(&base), 2).contains("--out-dir"));
    assert_eq!(fs::read_dir(&out).unwrap().count(), 0);
    fs::write(out.join("keep"), b"untouched").unwrap();
    check_exit(cli(&base), 2);
    assert_eq!(fs::read(out.join("keep")).unwrap(), b"untouched");
    assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
}

fn mini_receptor(dir: &Path, pdbqt: &str) -> PathBuf {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let mut prepared = String::new();
    let digest = sha256_hex(pdbqt.as_bytes());
    for line in fs::read_to_string(fixtures.join("mini_receptor.fdmol"))
        .unwrap()
        .lines()
    {
        if line.starts_with("input_sha256 ") {
            writeln!(prepared, "input_sha256 {digest}").unwrap();
        } else if line.starts_with("pdbqt ") {
            writeln!(prepared, "{:<4096}", "  pdbqt   r").unwrap();
        } else {
            writeln!(prepared, "{line}").unwrap();
        }
    }
    fs::create_dir(dir).unwrap();
    fs::write(dir.join("r"), pdbqt).unwrap();
    let path = dir.join("mini_receptor.fdmol");
    fs::write(&path, prepared).unwrap();
    path
}

const MINI_PDBQT: &str = include_str!("../../../fixtures/mini_receptor.pdbqt");

#[test]
fn generation_keeps_ranked_prefix_when_ensemble_remark_capacity_is_reached() {
    let scratch = Scratch::new();
    let generate = |label: &str, pdbqt: &str| {
        let input = mini_receptor(&scratch.0.join(label), pdbqt);
        let out = scratch.0.join(format!("{label}-out"));
        let mut args = generate_args(&input, &out, "3,0,1");
        args[12] = "6,6,6";
        args[14] = "15";
        check_exit(cli(&args), 0);
        out
    };
    let full = generate("plain", MINI_PDBQT);
    let oversized = format!("{MINI_PDBQT}{}", "REMARK filler\n".repeat(12_000));
    let limited = generate("many-remarks", &oversized);
    let ensemble = load_receptor_ensemble(&limited.join("receptor.fdensemble")).unwrap();
    assert_eq!(ensemble.members.len(), 2);
    let reference = ensemble
        .members
        .iter()
        .find(|m| m.member_id == "input")
        .unwrap();
    assert_eq!(reference.pdbqt_bytes, oversized.as_bytes());

    let full_provenance = json(&full.join("generation.json"));
    let full_members = array(field(&full_provenance, "members"));
    assert!(full_members.len() >= 3);
    let limited_provenance = json(&limited.join("generation.json"));
    let limited_members = array(field(&limited_provenance, "members"));
    assert_eq!(limited_members.len(), 2);
    let ordinal = |row: &Value| integer(field(row, "proposal_ordinal"));
    assert!(limited_members
        .iter()
        .map(ordinal)
        .eq(full_members[..2].iter().map(ordinal)));
    let omitted = array(field(&limited_provenance, "capacity_omissions"));
    assert!(omitted
        .iter()
        .map(ordinal)
        .eq(full_members[2..].iter().map(ordinal)));
    assert!(omitted
        .iter()
        .all(|row| string(field(row, "limit")) == "ensemble-remark-count"));
    assert_eq!(integer(field(&limited_provenance, "member_shortfall")), 6);
    assert_eq!(fs::read_dir(&limited).unwrap().count(), 6);
}

#[test]
fn generation_rejects_unresolved_altloc_on_a_fixed_atom() {
    let scratch = Scratch::new();
    let mut pdbqt = String::new();
    for line in MINI_PDBQT.lines() {
        if line.starts_with("HETATM  200") {
            writeln!(pdbqt, "{}A{}", &line[..16], &line[17..]).unwrap();
        } else {
            writeln!(pdbqt, "{line}").unwrap();
        }
    }
    let input = mini_receptor(&scratch.0.join("input"), &pdbqt);
    let out = scratch.0.join("out");
    let diagnostic = check_exit(cli(&generate_args(&input, &out, "3,0,1")), 1);
    assert!(diagnostic.contains("receptor atom 200 has an unresolved alternate location"));
    assert!(!out.exists());
}
