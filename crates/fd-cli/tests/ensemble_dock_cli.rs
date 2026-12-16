use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fd_chem::{load_prepared_molecule, parse_atom_record, sha256_hex};
use fd_core::Vec3;

#[allow(dead_code)]
#[path = "../src/json_min.rs"]
mod json_min;

use json_min::{Parser, Value};

const RECEPTORS: [&str; 2] = ["rec-a", "rec-b"];
const LIGANDS: [&str; 2] = ["lig-a", "lig-b"];
const RECEPTOR_MOBILE: &[u32] = &[107, 108];
const MC_STEPS: usize = 4;
const LOCAL_EVALS: usize = 48;
const NUM_MODES: usize = 16;
const PROPOSAL_CAP_PER_PAIR: usize = MC_STEPS;
// One initialization solve, MC_STEPS proposal solves and one direct rescore.
const EVALUATION_CAP_PER_PAIR: usize = (1 + MC_STEPS) * LOCAL_EVALS + 1;
const CENTER: &str = "3.5,-0.5,2";
const SIZE: &str = "10,10,10";

#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

impl Scratch {
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

fn bin(args: &[String]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

fn is_atom(line: &str) -> bool {
    line.starts_with("ATOM  ") || line.starts_with("HETATM")
}

fn rotate_atoms(pdbqt: &str, axis: [u32; 2], moving: &[u32]) -> String {
    let positions: BTreeMap<_, _> = pdbqt
        .lines()
        .filter(|line| is_atom(line))
        .map(|line| {
            let atom = parse_atom_record(line).unwrap();
            (atom.serial, atom.position_angstrom)
        })
        .collect();
    assert!(moving.iter().all(|serial| positions.contains_key(serial)));

    let pivot = positions[&axis[1]];
    let direction = pivot - positions[&axis[0]];
    let unit = direction.try_normalize(0.0).unwrap();

    let mut rotated = String::new();
    for line in pdbqt.lines() {
        if is_atom(line) {
            let atom = parse_atom_record(line).unwrap();
            if moving.contains(&atom.serial) {
                let delta = atom.position_angstrom - pivot;
                // Rotate 120 degrees around the bond, preserving local bond lengths.
                let cos = -0.5;
                let sin = 3.0_f64.sqrt() / 2.0;
                let position = pivot
                    + delta * cos
                    + unit.cross(delta) * sin
                    + unit * (unit.dot(delta) * (1.0 - cos));
                writeln!(
                    rotated,
                    "{}{:8.3}{:8.3}{:8.3}{}",
                    &line[..30],
                    position.x,
                    position.y,
                    position.z,
                    &line[54..]
                )
                .unwrap();
                continue;
            }
        }
        writeln!(rotated, "{line}").unwrap();
    }
    rotated
}

fn write_member(dir: &Scratch, fixture_stem: &str, id: &str, pdbqt: &str) {
    fs::write(dir.path(&format!("{id}.pdbqt")), pdbqt).unwrap();
    let source = fs::read_to_string(fixture(&format!("{fixture_stem}.fdmol"))).unwrap();
    let digest = sha256_hex(pdbqt.as_bytes());
    let mut manifest = String::new();
    for line in source.lines() {
        if line.starts_with("pdbqt ") {
            writeln!(manifest, "pdbqt {id}.pdbqt").unwrap();
        } else if line.starts_with("input_sha256 ") {
            writeln!(manifest, "input_sha256 {digest}").unwrap();
        } else {
            writeln!(manifest, "{line}").unwrap();
        }
    }
    fs::write(dir.path(&format!("{id}.fdmol")), manifest).unwrap();
    let prepared = load_prepared_molecule(&dir.path(&format!("{id}.fdmol"))).unwrap();
    assert_eq!(prepared.provenance.input_sha256, digest);
}

fn create_members(dir: &Scratch) {
    let receptor = fs::read_to_string(fixture("mini_receptor.pdbqt")).unwrap();
    let ligand = fs::read_to_string(fixture("rigid_ligand.pdbqt")).unwrap();
    write_member(dir, "mini_receptor", RECEPTORS[0], &receptor);
    write_member(
        dir,
        "mini_receptor",
        RECEPTORS[1],
        &rotate_atoms(&receptor, [103, 106], RECEPTOR_MOBILE),
    );
    write_member(dir, "rigid_ligand", LIGANDS[0], &ligand);
    write_member(
        dir,
        "rigid_ligand",
        LIGANDS[1],
        &rotate_atoms(&ligand, [24, 27], &[29, 40, 41]),
    );
}

/// A fresh scratch directory holding the four prepared members.
fn member_dir() -> Scratch {
    let dir = Scratch::new("ferrumdock-ensemble");
    create_members(&dir);
    dir
}

/// `member_dir` plus its full 2x2 receptor and ligand ensembles.
fn full_fixture(reversed: bool) -> (Scratch, PathBuf, PathBuf) {
    let dir = member_dir();
    let (receptor, ligand) = write_full_ensembles(&dir, reversed);
    (dir, receptor, ligand)
}

/// An ensemble whose only member is also its reference.
fn write_solo_ensemble(dir: &Scratch, file: &str, role: &str, id: &str) -> PathBuf {
    write_ensemble(dir, file, role, id, &[(id, id)])
}

// Keep member IDs stable in all subsets. Pair IDs and derived RNG streams
// must depend on these IDs, even when a member moves to row zero.
fn write_ensemble(
    dir: &Scratch,
    file: &str,
    role: &str,
    reference: &str,
    members: &[(&str, &str)],
) -> PathBuf {
    let mut manifest = format!(
        "fdensemble-v1\nrole={role}\nstate_id=synthetic-{role}\nreference={reference}\nframe=synthetic-pocket\ncenter={CENTER}\nsize={SIZE}\n"
    );
    for &(id, stem) in members {
        writeln!(manifest, "member {id} {stem}.fdmol synthetic").unwrap();
    }
    for &(id, stem) in members {
        let member = load_prepared_molecule(&dir.path(&format!("{stem}.fdmol"))).unwrap();
        for atom in &member.atoms {
            let serial = atom.raw.serial;
            writeln!(manifest, "atom {id} a{serial} {serial}").unwrap();
        }
    }
    if role == "receptor" {
        for serial in RECEPTOR_MOBILE {
            writeln!(manifest, "mobile a{serial}").unwrap();
        }
    }
    let path = dir.path(file);
    fs::write(&path, manifest).unwrap();
    path
}

fn ensemble_args(
    backend: &str,
    receptor: &Path,
    ligand: &Path,
    out: &Path,
    pairs: usize,
) -> Vec<String> {
    let proposals = (PROPOSAL_CAP_PER_PAIR * pairs).to_string();
    let evaluations = (EVALUATION_CAP_PER_PAIR * pairs).to_string();
    let mut args = [
        "dock",
        "--receptor-ensemble",
        receptor.to_str().unwrap(),
        "--ligand-ensemble",
        ligand.to_str().unwrap(),
        "--out-dir",
        out.to_str().unwrap(),
        "--backend",
        backend,
        "--seed",
        "42",
        "--spacing",
        "0.5",
        "--num-modes",
        &NUM_MODES.to_string(),
        "--mc-steps",
        &MC_STEPS.to_string(),
        "--local-evals",
        &LOCAL_EVALS.to_string(),
        "--ensemble-max-proposals",
        &proposals,
        "--ensemble-max-evaluations",
        &evaluations,
    ]
    .map(str::to_owned)
    .to_vec();
    if backend == "cuda" {
        args.extend(["--device-ordinal".into(), "0".into()]);
    }
    args
}

fn flag_index(args: &[String], flag: &str) -> usize {
    args.iter().position(|arg| arg == flag).unwrap()
}

fn remove_option(args: &mut Vec<String>, flag: &str) {
    let index = flag_index(args, flag);
    args.drain(index..=index + 1);
}

fn set_option(args: &mut [String], flag: &str, value: &str) {
    let index = flag_index(args, flag);
    args[index + 1] = value.into();
}

fn assert_exit(output: &Output, code: i32, context: &str) {
    assert_eq!(
        output.status.code(),
        Some(code),
        "{context}\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

fn assert_usage(output: &Output, flag: &str) {
    assert_exit(output, 2, flag);
    let diagnostic = String::from_utf8_lossy(&output.stderr);
    assert!(diagnostic.contains(flag), "expected {flag} in {diagnostic}");
}

#[test]
fn ensemble_rejects_incompatible_flags_before_cuda_dispatch() {
    let dir = Scratch::new("ferrumdock-ensemble");
    let out = dir.path("invalid-out");
    let mut base = ensemble_args(
        "cuda",
        &dir.path("missing-receptor.ens"),
        &dir.path("missing-ligand.ens"),
        &out,
        1,
    );
    set_option(&mut base, "--device-ordinal", "9999");

    for flags in [
        &["--receptor", "singleton.fdmol"][..],
        &["--ligand", "singleton.fdmol"],
        &["--box-json", "singleton.json"],
        &["--center", CENTER],
        &["--size", SIZE],
        &["--seeds", "42,43"],
        &["--num-seeds", "2"],
        &["--overwrite"],
        &["--scoring", "vinardo"],
        &["--optimizer", "opt01"],
        &["--exhaustiveness", "2"],
        &["--devices", "0,1"],
        &["--ensemble-workers", "2"],
    ] {
        let mut args = base.clone();
        if matches!(flags[0], "--seeds" | "--num-seeds") {
            remove_option(&mut args, "--seed");
        }
        args.extend(flags.iter().map(|flag| (*flag).into()));
        assert_usage(&bin(&args), flags[0]);
        assert!(!out.exists());
    }

    for flag in [
        "--receptor-ensemble",
        "--ligand-ensemble",
        "--mc-steps",
        "--local-evals",
        "--ensemble-max-proposals",
        "--ensemble-max-evaluations",
    ] {
        let mut args = base.clone();
        remove_option(&mut args, flag);
        assert_usage(&bin(&args), flag);
        assert!(!out.exists());
    }

    let mut zero_starts = base.clone();
    zero_starts.extend(["--ensemble-starts".into(), "0".into()]);
    assert_usage(&bin(&zero_starts), "--ensemble-starts");
    assert!(!out.exists());

    for (flag, value) in [
        ("--mc-steps", "auto"),
        ("--local-evals", "auto"),
        ("--ensemble-max-proposals", "0"),
        ("--ensemble-max-evaluations", "0"),
        ("--num-modes", "0"),
    ] {
        let mut args = base.clone();
        set_option(&mut args, flag, value);
        assert_usage(&bin(&args), flag);
        assert!(!out.exists());
    }
}

fn grid_probe(dir: &Scratch, receptor: &str) -> f64 {
    let ligand = dir.path("lig-a.fdmol");
    let receptor = dir.path(&format!("{receptor}.fdmol"));
    let args = [
        "score-complex",
        "--receptor",
        receptor.to_str().unwrap(),
        "--ligand",
        ligand.to_str().unwrap(),
        "--mode",
        "grid",
        "--center",
        CENTER,
        "--size",
        SIZE,
        "--spacing",
        "0.5",
    ]
    .map(str::to_owned);
    let output = bin(&args);
    assert_exit(&output, 0, "fixture grid probe");
    let stdout = String::from_utf8(output.stdout).unwrap();
    stdout
        .lines()
        .find_map(|line| line.strip_prefix("intermolecular = "))
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
fn ensemble_fixture_geometry_changes_the_receptor_grid_and_ligand_shape() {
    let dir = member_dir();
    let reference_score = grid_probe(&dir, RECEPTORS[0]);
    let rotated_score = grid_probe(&dir, RECEPTORS[1]);
    assert!(
        (reference_score - rotated_score).abs() > 0.1,
        "fixed-pose grid energies should discriminate the receptor members: {reference_score}, {rotated_score}",
    );

    let load = |id| load_prepared_molecule(&dir.path(&format!("{id}.fdmol"))).unwrap();
    let a = load(RECEPTORS[0]);
    let b = load(RECEPTORS[1]);
    assert_eq!(a.bonds, b.bonds);
    for (left, right) in a.atoms.iter().zip(&b.atoms) {
        assert_eq!(left.raw.serial, right.raw.serial);
        let moved = (left.raw.position_angstrom - right.raw.position_angstrom).norm();
        if RECEPTOR_MOBILE.contains(&left.raw.serial) {
            assert!(moved > 1.0, "{} moved only {moved} Å", left.raw.atom_name);
        } else {
            assert_eq!(moved, 0.0, "{} moved {moved} Å", left.raw.atom_name);
        }
    }
    let hinge_distance = |id| {
        let ligand = load(id);
        let position = |serial| {
            ligand.atoms[ligand.serial_to_index[&serial]]
                .raw
                .position_angstrom
        };
        (position(12) - position(29)).norm()
    };
    assert!((hinge_distance(LIGANDS[0]) - hinge_distance(LIGANDS[1])).abs() > 0.1);
}

fn write_full_ensembles(dir: &Scratch, reversed: bool) -> (PathBuf, PathBuf) {
    let write = |role: &str, ids: [&str; 2]| {
        let mut members = ids.map(|id| (id, id));
        if reversed {
            members.reverse();
        }
        let suffix = if reversed { "-reversed" } else { "" };
        write_ensemble(dir, &format!("{role}{suffix}.ens"), role, ids[0], &members)
    };
    (write("receptor", RECEPTORS), write("ligand", LIGANDS))
}

#[test]
fn ensemble_rejects_request_caps_below_planned_work() {
    let (dir, receptor, ligand) = full_fixture(false);
    let out = dir.path("budget-out");
    let base = ensemble_args("cuda", &receptor, &ligand, &out, 4);
    for (flag, cap) in [
        ("--ensemble-max-proposals", PROPOSAL_CAP_PER_PAIR),
        ("--ensemble-max-evaluations", EVALUATION_CAP_PER_PAIR),
    ] {
        let mut args = base.clone();
        set_option(&mut args, "--device-ordinal", "9999");
        set_option(&mut args, flag, &(4 * cap - 1).to_string());
        let output = bin(&args);
        assert_exit(&output, 2, &format!("insufficient {flag}"));
        let diagnostic = String::from_utf8_lossy(&output.stderr).to_ascii_lowercase();
        let work = flag.rsplit('-').next().unwrap();
        assert!(
            diagnostic.contains(work),
            "missing budget-specific diagnostic for {flag}: {diagnostic}"
        );
        assert!(!out.exists());
    }
}

#[test]
fn ensemble_rejects_frame_and_box_mismatches_before_reserving_output() {
    let (dir, receptor, ligand) = full_fixture(false);
    let valid = fs::read_to_string(&ligand).unwrap();
    for (label, from, to) in [
        ("frame", "frame=synthetic-pocket", "frame=another-pocket"),
        ("center", "center=3.5,-0.5,2", "center=3.75,-0.5,2"),
        ("size", "size=10,10,10", "size=10,10,11"),
    ] {
        assert!(valid.contains(from));
        fs::write(&ligand, valid.replace(from, to)).unwrap();
        for backend in ["cpu", "cuda"] {
            let out = dir.path(&format!("{backend}-{label}-mismatch"));
            let mut args = ensemble_args(backend, &receptor, &ligand, &out, 4);
            if backend == "cuda" {
                set_option(&mut args, "--device-ordinal", "9999");
            }
            let output = bin(&args);
            assert_exit(&output, 2, label);
            let diagnostic = String::from_utf8_lossy(&output.stderr);
            assert!(
                diagnostic.contains("same frame and search box"),
                "{backend} {label}: {diagnostic}"
            );
            assert!(!out.exists(), "{backend} {label} reserved {out:?}");
        }
    }
}

fn read_manifest(run: &Path) -> Value {
    let text = fs::read_to_string(run.join("manifest.json")).unwrap();
    Parser::new(&text).parse_document().unwrap()
}

fn read_ledger(run: &Path) -> Vec<Value> {
    let text = fs::read_to_string(run.join("work-ledger.jsonl")).unwrap();
    assert!(text.ends_with('\n'), "ledger has an incomplete final row");
    text.lines()
        .map(|line| Parser::new(line).parse_document().unwrap())
        .collect()
}

fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    let Value::Object(fields) = value else {
        panic!("expected an object for {name}, got {value:?}");
    };
    fields
        .iter()
        .find_map(|(key, value)| (key == name).then_some(value))
        .unwrap_or_else(|| panic!("missing field {name}"))
}

fn string(value: &Value) -> &str {
    let Value::String(value) = value else {
        panic!("expected a string, got {value:?}");
    };
    value
}

fn array(value: &Value) -> &[Value] {
    let Value::Array(value) = value else {
        panic!("expected an array, got {value:?}");
    };
    value
}

fn number(value: &Value) -> f64 {
    let Value::Number(value) = value else {
        panic!("expected a number, got {value:?}");
    };
    assert!(value.is_finite());
    *value
}

fn check_artifact(run: &Path, artifact: &Value) -> Vec<u8> {
    let path = run.join(string(field(artifact, "path")));
    let bytes = fs::read(&path).unwrap();
    assert_eq!(
        number(field(artifact, "bytes")),
        bytes.len() as f64,
        "{path:?}"
    );
    assert_eq!(
        string(field(artifact, "sha256")),
        sha256_hex(&bytes),
        "{path:?}"
    );
    bytes
}

fn atom_positions(pdbqt: &[u8]) -> BTreeMap<u32, Vec3> {
    let mut atoms = BTreeMap::new();
    for line in std::str::from_utf8(pdbqt)
        .unwrap()
        .lines()
        .filter(|line| is_atom(line))
    {
        let atom = parse_atom_record(line).unwrap();
        assert!(atoms.insert(atom.serial, atom.position_angstrom).is_none());
    }
    atoms
}

type Pair = (String, String);

fn pair(row: &Value) -> Pair {
    (
        string(field(row, "receptor_member_id")).into(),
        string(field(row, "ligand_member_id")).into(),
    )
}

fn start_identity(row: &Value) -> (Pair, usize, &str, usize, f64, usize) {
    (
        pair(row),
        number(field(row, "start_index")) as usize,
        string(field(row, "stage")),
        number(field(row, "start_ordinal")) as usize,
        number(field(row, "seed")),
        number(field(row, "attempt")) as usize,
    )
}

#[test]
fn ensemble_equal_multistart_preserves_order_and_filters_candidates() {
    const STARTS_PER_PAIR: usize = 8;
    const STARTS: usize = RECEPTORS.len() * LIGANDS.len() * STARTS_PER_PAIR;
    // Input order must not become dispatch order.
    let (dir, receptor, ligand) = full_fixture(true);
    let full = dir.path("equal-full");
    let mut args = ensemble_args("cpu", &receptor, &ligand, &full, STARTS);
    set_option(&mut args, "--num-modes", &STARTS.to_string());
    args.extend(["--ensemble-starts".into(), STARTS_PER_PAIR.to_string()]);
    assert_exit(&bin(&args), 0, "equal multistart");

    let manifest = read_manifest(&full);
    let rows = array(field(&manifest, "starts"));
    let mut entries = read_checked_ledger(&full, STARTS);
    entries[1..].sort_by_key(|event| {
        let dispatch = string(field(event, "event")) == "dispatch";
        let row = if dispatch {
            event
        } else {
            field(event, "start")
        };
        (number(field(row, "start_ordinal")) as usize, !dispatch)
    });
    assert_eq!(string(field(&entries[0], "event")), "reservation");
    let planned = array(field(&entries[0], "starts"));
    assert_eq!(planned.len(), STARTS);
    assert_eq!(rows.len(), STARTS);
    assert_eq!(entries.len(), 1 + 2 * STARTS);
    let mut seeds = BTreeSet::new();
    for (ordinal, (row, events)) in rows.iter().zip(entries[1..].as_chunks::<2>().0).enumerate() {
        let (pair, index, stage, observed_ordinal, seed, attempt) = start_identity(row);
        assert_eq!(
            pair.0,
            RECEPTORS[ordinal / (LIGANDS.len() * STARTS_PER_PAIR)]
        );
        assert_eq!(pair.1, LIGANDS[ordinal / STARTS_PER_PAIR % LIGANDS.len()]);
        assert_eq!(index, ordinal % STARTS_PER_PAIR);
        assert_eq!(stage, "grid-search");
        assert_eq!(observed_ordinal, ordinal);
        assert_eq!(attempt, 1);
        assert!(
            seeds.insert(seed.to_bits()),
            "reused seed for {pair:?}/{index}"
        );
        assert_eq!(string(field(&events[0], "event")), "dispatch");
        assert_eq!(string(field(&events[1], "event")), "terminal");
        let terminal = field(&events[1], "start");
        for recorded in [&planned[ordinal], &events[0], terminal] {
            assert_eq!(start_identity(recorded), start_identity(row));
        }
        assert_eq!(string(field(terminal, "status")), "completed");
        assert_eq!(string(field(row, "status")), "completed");
    }

    let candidates = array(field(&manifest, "candidates"));
    assert_eq!(candidates.len(), STARTS);
    let mut winners = BTreeMap::new();
    let mut redundant = 0;
    for candidate in candidates {
        let selection = field(candidate, "selection");
        let receptor = string(field(candidate, "receptor_member_id"));
        let key = (number(field(selection, "basin_id")) as usize, receptor);
        let energy = number(field(candidate, "rank_energy"));
        match string(field(candidate, "status")) {
            "retained" => {
                let rank = number(field(selection, "rank"));
                assert!(winners.insert(key, (rank, energy)).is_none());
            }
            "redundant" => {
                let (rank, winner_energy) = winners[&key];
                assert_eq!(number(field(selection, "retained_rank")), rank);
                assert!(energy >= winner_energy);
                redundant += 1;
            }
            status => panic!("unexpected candidate status in uncapped pool: {status}"),
        }
    }
    assert!(redundant > 0, "fixture must exercise redundant filtering");
    assert!(winners.len() > 1, "fixture must exercise mode truncation");

    let capped = dir.path("equal-capped");
    set_option(&mut args, "--out-dir", capped.to_str().unwrap());
    set_option(&mut args, "--num-modes", "1");
    assert_exit(&bin(&args), 0, "capped equal multistart");
    let capped_manifest = read_manifest(&capped);
    let capped_candidates = array(field(&capped_manifest, "candidates"));
    assert_eq!(capped_candidates.len(), candidates.len());
    assert_eq!(
        number(field(field(&capped_manifest, "summary"), "poses_written")),
        1.0
    );
    assert_eq!(string(field(&capped_candidates[0], "status")), "retained");
    assert_eq!(
        number(field(field(&capped_candidates[0], "selection"), "rank")),
        1.0
    );
    let mut capped_count = 0;
    for (before, after) in candidates.iter().zip(capped_candidates) {
        for key in ["start_ordinal", "source_candidate_id", "rank_energy"] {
            assert_eq!(number(field(before, key)), number(field(after, key)));
        }
        if string(field(after, "status")) == "mode-cap" {
            assert!(matches!(field(after, "selection"), Value::Null));
            capped_count += 1;
        }
    }
    assert!(capped_count > 0);
    let pose_count = fs::read_dir(capped)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .filter(|name| name.to_string_lossy().starts_with("pose-"))
        .count();
    assert_eq!(pose_count, 1);
}

#[test]
fn ensemble_rank_policy_discloses_omitted_receptor_conformational_energy() {
    let (dir, receptor, ligand) = full_fixture(false);
    let out = dir.path("rank-policy");
    assert_exit(
        &bin(&ensemble_args("cpu", &receptor, &ligand, &out, 4)),
        0,
        "rank policy",
    );
    let text = fs::read_to_string(out.join("manifest.json")).unwrap();
    let manifest = Parser::new(&text).parse_document().unwrap();
    let policy = field(&manifest, "rank_policy");
    assert_eq!(
        string(field(policy, "quantity")),
        "direct_intermolecular_plus_intramolecular"
    );
    // The shared parser discards boolean values.
    field(policy, "includes_receptor_conformational_energy");
    let compact: String = text.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    assert!(compact.contains(r#""includes_receptor_conformational_energy":false"#));
    let caveat = string(field(policy, "caveat")).to_ascii_lowercase();
    for term in [
        "empirical",
        "interaction",
        "ligand strain",
        "receptor conformational energy",
        "binding free energy",
    ] {
        assert!(caveat.contains(term), "{term} missing from {caveat:?}");
    }
}

const STAGE1_STARTS: usize = 1;
const STAGE2_STARTS: usize = 2;
const STAGE2_PAIRS: usize = 2;
const EXPLORATORY_PAIRS: usize = 1;
const PAIR_COUNT: usize = RECEPTORS.len() * LIGANDS.len();
const BROAD_STARTS: usize = PAIR_COUNT * STAGE1_STARTS;
const ADAPTIVE_STARTS: usize = BROAD_STARTS + STAGE2_PAIRS * STAGE2_STARTS;

fn adaptive_args(backend: &str, receptor: &Path, ligand: &Path, out: &Path) -> Vec<String> {
    let mut args = ensemble_args(backend, receptor, ligand, out, ADAPTIVE_STARTS);
    args.extend(["--ensemble-policy".into(), "adaptive".into()]);
    for (flag, value) in [
        ("--ensemble-stage1-starts", STAGE1_STARTS),
        ("--ensemble-stage2-starts", STAGE2_STARTS),
        ("--ensemble-stage2-pairs", STAGE2_PAIRS),
        ("--ensemble-exploratory-pairs", EXPLORATORY_PAIRS),
    ] {
        args.extend([flag.into(), value.to_string()]);
    }
    args
}

#[test]
fn ensemble_adaptive_rejects_invalid_quotas_and_caps_before_reservation() {
    let (dir, receptor, ligand) = full_fixture(false);
    let out = dir.path("invalid-adaptive");
    let mut base = adaptive_args("cuda", &receptor, &ligand, &out);
    set_option(&mut base, "--device-ordinal", "9999");
    for (flag, value, diagnostic) in [
        ("--ensemble-stage1-starts", "0", "stage1"),
        ("--ensemble-stage2-starts", "0", "stage2"),
        ("--ensemble-stage2-pairs", "0", "stage2"),
        ("--ensemble-exploratory-pairs", "0", "exploratory"),
        ("--ensemble-stage1-starts", "1.5", "stage1"),
        ("--ensemble-stage2-starts", "4097", "start"),
        ("--ensemble-exploratory-pairs", "3", "exploratory"),
        ("--ensemble-policy", "unknown", "policy"),
    ] {
        let mut args = base.clone();
        set_option(&mut args, flag, value);
        let output = bin(&args);
        assert_exit(&output, 2, &format!("{flag} {value}"));
        let stderr = String::from_utf8_lossy(&output.stderr).to_ascii_lowercase();
        assert!(stderr.contains(diagnostic), "{flag} {value}: {stderr}");
        assert!(!stderr.contains("unknown option"), "{stderr}");
        assert!(!out.exists());
    }
    let mut conflicting = base.clone();
    conflicting.extend(["--ensemble-starts".into(), "1".into()]);
    assert_usage(&bin(&conflicting), "--ensemble-starts");
    assert!(!out.exists());
    let mut missing = base.clone();
    remove_option(&mut missing, "--ensemble-stage1-starts");
    assert_usage(&bin(&missing), "--ensemble-stage1-starts");
    assert!(!out.exists());
    let mut equal = base.clone();
    set_option(&mut equal, "--ensemble-policy", "equal");
    assert_exit(&bin(&equal), 2, "adaptive quotas in equal policy");
    assert!(!out.exists());
    for (flag, cap, unit) in [
        (
            "--ensemble-max-proposals",
            PROPOSAL_CAP_PER_PAIR,
            "proposals",
        ),
        (
            "--ensemble-max-evaluations",
            EVALUATION_CAP_PER_PAIR,
            "evaluations",
        ),
    ] {
        let mut args = base.clone();
        set_option(&mut args, flag, &(ADAPTIVE_STARTS * cap - 1).to_string());
        let output = bin(&args);
        assert_exit(&output, 2, flag);
        let stderr = String::from_utf8_lossy(&output.stderr).to_ascii_lowercase();
        assert!(stderr.contains(unit), "{flag}: {stderr}");
        assert!(!out.exists());
    }
}

#[test]
fn ensemble_cpu_adaptive_stages_conserve_effort_and_replay() {
    check_adaptive_run("cpu");
}

#[test]
fn ensemble_adaptive_recovers_a_receptor_with_no_valid_broad_rank() {
    let (dir, receptor, ligand) = full_fixture(false);
    // This seed and bounded broad search miss both ligands on rec-b. The
    // independent stage-2 starts can find a valid pose on that receptor.
    for path in [&receptor, &ligand] {
        let manifest = fs::read_to_string(path).unwrap();
        fs::write(
            path,
            manifest.replace(&format!("size={SIZE}"), "size=7,7,7"),
        )
        .unwrap();
    }
    let out = dir.path("adaptive-recovery");
    let mut args = adaptive_args("cpu", &receptor, &ligand, &out);
    for (key, value) in [
        ("--seed", "32"),
        ("--mc-steps", "1"),
        ("--local-evals", "4"),
        ("--spacing", "1"),
        ("--ensemble-max-proposals", "8"),
        ("--ensemble-max-evaluations", "72"),
    ] {
        set_option(&mut args, key, value);
    }
    args.extend(["--cpu-threads".into(), "1".into()]);
    assert_exit(&bin(&args), 1, "adaptive search with observed broad misses");
    let entries = read_ledger(&out);
    let alternate = |row: &Value| string(field(row, "receptor_member_id")) == RECEPTORS[1];
    let barrier_index = entries
        .iter()
        .position(|row| string(field(row, "event")) == "barrier")
        .unwrap();
    let broad_misses: Vec<_> = entries[..barrier_index]
        .iter()
        .filter(|row| string(field(row, "event")) == "terminal")
        .map(|row| field(row, "start"))
        .filter(|row| alternate(row))
        .collect();
    assert_eq!(broad_misses.len(), LIGANDS.len());
    for row in broad_misses {
        assert_eq!(string(field(row, "stage")), "stage1");
        assert_eq!(string(field(row, "status")), "failed");
        assert!(string(field(row, "error")).starts_with("no_valid_pose: NoFeasiblePoses"));
        assert!((1.0..=8.0).contains(&number(field(row, "search_evaluations"))));
        assert_eq!(number(field(row, "candidate_count")), 0.0);
        assert_eq!(number(field(row, "direct_evaluations")), 0.0);
    }
    let decisions = array(field(&entries[barrier_index], "pairs"));
    assert!(decisions.iter().any(|row| {
        !alternate(row) && matches!(field(row, "stage1_best_rank_energy"), Value::Number(_))
    }));
    let alternate_pairs: Vec<_> = decisions.iter().filter(|row| alternate(row)).collect();
    assert_eq!(alternate_pairs.len(), LIGANDS.len());
    for row in &alternate_pairs {
        assert!(matches!(field(row, "stage1_best_rank_energy"), Value::Null));
        assert!(matches!(
            field(row, "stage1_best_start_ordinal"),
            Value::Null
        ));
    }
    let selected = (RECEPTORS[1].to_owned(), LIGANDS[0].to_owned());
    assert_eq!(pair(alternate_pairs[0]), selected);
    assert_eq!(string(field(alternate_pairs[0], "decision")), "exploratory");
    assert_eq!(string(field(alternate_pairs[1], "decision")), "failed");

    let recovered: Vec<_> = entries[barrier_index + 1..]
        .iter()
        .filter(|row| string(field(row, "event")) == "terminal")
        .map(|row| field(row, "start"))
        .filter(|row| alternate(row))
        .collect();
    assert_eq!(recovered.len(), STAGE2_STARTS);
    for row in recovered {
        assert_eq!(pair(row), selected);
        assert_eq!(string(field(row, "stage")), "stage2");
        assert_eq!(string(field(row, "status")), "completed");
        assert_eq!(number(field(row, "direct_evaluations")), 1.0);
    }
    let recovered_pair = entries
        .iter()
        .filter(|row| string(field(row, "event")) == "pair-terminal")
        .map(|row| field(row, "pair"))
        .find(|row| pair(row) == selected)
        .unwrap();
    assert_eq!(string(field(recovered_pair, "status")), "completed");
    let manifest = read_manifest(&out);
    assert_eq!(
        string(field(field(&manifest, "summary"), "status")),
        "partial"
    );
    assert!(array(field(&manifest, "candidates")).iter().any(|row| {
        pair(row) == selected
            && string(field(row, "source_stage")) == "stage2"
            && string(field(row, "status")) == "retained"
    }));
}

#[test]
#[ignore = "requires a physical NVIDIA Blackwell CUDA device with bundled Rust PTX"]
fn ensemble_cuda_adaptive_stages_conserve_effort_and_replay() {
    check_adaptive_run("cuda");
}

#[test]
#[ignore = "requires two physical NVIDIA CUDA devices"]
fn adaptive_ensemble_preserves_device_and_ledger_identity_across_stages() {
    let (dir, receptor, ligand) = full_fixture(true);
    for resident in [false, true] {
        let out = dir.path(if resident { "resident" } else { "host" });
        let mut args = adaptive_args("cuda", &receptor, &ligand, &out);
        remove_option(&mut args, "--device-ordinal");
        args.extend(["--devices".into(), "0,1".into()]);
        if resident {
            args.push("--resident-mc".into());
        }
        let output = bin(&args);
        if !out.join("manifest.json").is_file() {
            assert_exit(&output, 0, "multi-device adaptive docking");
        }
        check_adaptive_artifacts(&out, "cuda", &output);
        let check_device = |row: &Value| {
            let receptor = string(field(row, "receptor_member_id"));
            let expected = RECEPTORS.iter().position(|&id| id == receptor).unwrap();
            assert_eq!(number(field(row, "cuda_device_ordinal")), expected as f64);
        };
        for row in array(field(&read_manifest(&out), "starts")) {
            check_device(row);
        }
        for event in read_ledger(&out) {
            match string(field(&event, "event")) {
                "reservation" | "barrier" => {
                    for row in array(field(&event, "starts")) {
                        check_device(row);
                    }
                }
                "dispatch" => check_device(&event),
                "terminal" => check_device(field(&event, "start")),
                "pair-terminal" => (),
                other => panic!("unexpected work-ledger event: {other}"),
            }
        }
    }
}

fn check_adaptive_run(backend: &str) {
    let (dir, receptor, ligand) = full_fixture(true);
    let out = dir.path("adaptive");
    let mut args = adaptive_args(backend, &receptor, &ligand, &out);
    if backend == "cpu" {
        args.extend(["--cpu-threads", "3", "--ensemble-workers", "1"].map(str::to_owned));
    }
    let output = bin(&args);
    if !out.join("manifest.json").is_file() {
        assert_exit(&output, 0, "adaptive docking");
    }
    check_adaptive_artifacts(&out, backend, &output);

    let replay = dir.path("adaptive-replay");
    let mut replay_args = args;
    set_option(&mut replay_args, "--out-dir", replay.to_str().unwrap());
    if backend == "cpu" {
        set_option(&mut replay_args, "--ensemble-workers", "3");
    }
    let replayed = bin(&replay_args);
    assert_exit(&replayed, output.status.code().unwrap(), "adaptive replay");
    check_adaptive_artifacts(&replay, backend, &replayed);
    let evidence = |path: &Path| {
        let mut artifacts = snapshot_outputs(path);
        let journal = artifacts.remove(Path::new("work-ledger.jsonl")).unwrap();
        let mut rows: Vec<_> = journal
            .split(|&byte| byte == b'\n')
            .map(<[u8]>::to_vec)
            .collect();
        rows.sort_unstable();
        (artifacts, rows)
    };
    assert_eq!(evidence(&out), evidence(&replay));
}

fn check_adaptive_artifacts(out: &Path, backend: &str, output: &Output) {
    let manifest = read_manifest(out);
    let config = field(&manifest, "config");
    assert_eq!(string(field(config, "backend")), backend);
    assert_eq!(string(field(config, "ensemble_policy")), "adaptive");
    for (key, quota) in [
        ("stage1_starts", STAGE1_STARTS),
        ("stage2_starts", STAGE2_STARTS),
        ("stage2_pairs", STAGE2_PAIRS),
        ("exploratory_pairs", EXPLORATORY_PAIRS),
    ] {
        assert_eq!(number(field(config, key)), quota as f64);
    }
    let reserved_proposals = number(field(config, "reserved_proposals"));
    let reserved_evaluations = number(field(config, "reserved_evaluations"));
    assert_eq!(
        reserved_proposals,
        (ADAPTIVE_STARTS * PROPOSAL_CAP_PER_PAIR) as f64
    );
    assert_eq!(
        reserved_evaluations,
        (ADAPTIVE_STARTS * EVALUATION_CAP_PER_PAIR) as f64
    );
    assert!(reserved_proposals <= number(field(config, "max_proposals")));
    assert!(reserved_evaluations <= number(field(config, "max_evaluations")));

    let starts = array(field(&manifest, "starts"));
    assert_eq!(starts.len(), ADAPTIVE_STARTS);
    let entries = read_ledger(out);
    assert_eq!(string(field(&entries[0], "event")), "reservation");
    assert_eq!(
        string(field(&entries[0], "request_id")),
        string(field(&manifest, "request_id"))
    );
    let reservation = field(&entries[0], "config");
    assert_eq!(
        number(field(reservation, "reserved_proposals")),
        reserved_proposals
    );
    assert_eq!(
        number(field(reservation, "reserved_evaluations")),
        reserved_evaluations
    );
    let mut dispatched = BTreeSet::new();
    let mut finished = BTreeSet::new();
    let mut pair_terminals = BTreeMap::new();
    let mut barrier = None;
    let mut proposals = 0.0;
    let mut search_evaluations = 0.0;
    let mut direct_evaluations = 0.0;
    let broad_plan = array(field(&entries[0], "starts"));
    assert_eq!(broad_plan.len(), BROAD_STARTS);
    for (planned, start) in broad_plan.iter().zip(starts) {
        assert_eq!(start_identity(planned), start_identity(start));
    }
    // Read charged work only from terminal events. Dispatch marks unknown
    // work and must never contribute to the actual-effort totals.
    for entry in &entries[1..] {
        let event = string(field(entry, "event"));
        let row = match event {
            "dispatch" => entry,
            "terminal" => field(entry, "start"),
            "barrier" => {
                assert!(finished.iter().copied().eq(0..BROAD_STARTS));
                assert!(barrier.replace(entry).is_none());
                let focused_plan = array(field(entry, "starts"));
                assert_eq!(focused_plan.len(), ADAPTIVE_STARTS - BROAD_STARTS);
                for (planned, start) in focused_plan.iter().zip(&starts[BROAD_STARTS..]) {
                    assert_eq!(start_identity(planned), start_identity(start));
                }
                continue;
            }
            "pair-terminal" => {
                assert_eq!(finished.len(), ADAPTIVE_STARTS);
                let terminal = field(entry, "pair");
                assert!(pair_terminals.insert(pair(terminal), terminal).is_none());
                continue;
            }
            event => panic!("unexpected work-ledger event: {event}"),
        };
        let (_, _, _, ordinal, _, attempt) = start_identity(row);
        assert_eq!(start_identity(row), start_identity(&starts[ordinal]));
        assert_eq!(attempt, 1);
        if event == "dispatch" {
            if ordinal >= BROAD_STARTS {
                assert!(barrier.is_some());
            }
            assert!(
                dispatched.insert(ordinal),
                "duplicate dispatch for {ordinal}"
            );
            for key in ["proposals", "search_evaluations", "direct_evaluations"] {
                assert!(matches!(field(row, key), Value::Null));
            }
        } else {
            assert!(
                dispatched.contains(&ordinal),
                "missing dispatch for {ordinal}"
            );
            assert!(finished.insert(ordinal), "duplicate terminal for {ordinal}");
            let status = string(field(row, "status"));
            assert_eq!(status, string(field(&starts[ordinal], "status")));
            for (key, sum, bound) in [
                ("proposals", &mut proposals, PROPOSAL_CAP_PER_PAIR),
                (
                    "search_evaluations",
                    &mut search_evaluations,
                    EVALUATION_CAP_PER_PAIR - 1,
                ),
                ("direct_evaluations", &mut direct_evaluations, 1),
            ] {
                let work = number(field(row, key));
                assert!((0.0..=bound as f64).contains(&work));
                assert_eq!(number(field(&starts[ordinal], key)), work);
                *sum += work;
            }
            if status == "completed" {
                assert_eq!(number(field(row, "proposals")), MC_STEPS as f64);
                assert!(number(field(row, "search_evaluations")) > 0.0);
                assert_eq!(number(field(row, "direct_evaluations")), 1.0);
            }
        }
    }
    assert_eq!(dispatched.len(), ADAPTIVE_STARTS);
    assert_eq!(finished, dispatched);
    assert!(proposals > 0.0 && proposals <= reserved_proposals);
    assert!(search_evaluations > 0.0);
    assert!(search_evaluations + direct_evaluations <= reserved_evaluations);
    let effort = field(&manifest, "actual_effort");
    for (key, total) in [
        ("proposals", proposals),
        ("search_evaluations", search_evaluations),
    ] {
        let subtotal = field(effort, key);
        assert_eq!(number(field(subtotal, "known_subtotal")), total);
        assert_eq!(number(field(subtotal, "unknown_starts")), 0.0);
    }
    assert_eq!(
        number(field(effort, "direct_evaluations")),
        direct_evaluations
    );

    let mut explored = BTreeMap::new();
    let mut seeds = BTreeSet::new();
    let mut failed_pairs = BTreeSet::new();
    let mut broad_miss_pairs = BTreeSet::new();
    let first_stage = string(field(&starts[0], "stage"));
    let second_stage = string(field(&starts[BROAD_STARTS], "stage"));
    assert_eq!((first_stage, second_stage), ("stage1", "stage2"));
    for (ordinal, row) in starts.iter().enumerate() {
        let (pair, index, stage, observed_ordinal, seed, attempt) = start_identity(row);
        let expected_stage = if ordinal < BROAD_STARTS {
            first_stage
        } else {
            second_stage
        };
        assert_eq!(stage, expected_stage);
        assert_eq!(observed_ordinal, ordinal);
        assert_eq!(attempt, 1);
        assert!(seeds.insert(seed.to_bits()), "reused logical RNG seed");
        let status = string(field(row, "status"));
        if backend == "cuda" && status == "failed" {
            let error = string(field(row, "error"));
            assert!(error.starts_with("no_valid_pose:"));
            if stage == first_stage
                && error == "no_valid_pose: NoFeasiblePoses with zero feasible candidates"
            {
                broad_miss_pairs.insert(pair.clone());
            } else {
                failed_pairs.insert(pair.clone());
            }
        } else {
            assert_eq!(status, "completed");
        }
        let indices = explored.entry(pair).or_insert_with(BTreeMap::new);
        assert!(indices
            .entry(stage)
            .or_insert_with(BTreeSet::new)
            .insert(index));
    }
    let reference = (RECEPTORS[0].to_owned(), LIGANDS[0].to_owned());
    assert_eq!(explored.len(), PAIR_COUNT);
    assert!(
        explored[&reference].contains_key(second_stage),
        "reference pair was pruned"
    );
    let selected: BTreeSet<_> = explored
        .iter()
        .filter_map(|(pair, stages)| stages.contains_key(second_stage).then_some(pair))
        .collect();
    assert_eq!(selected.len(), STAGE2_PAIRS);
    assert!(
        selected.iter().any(|pair| pair.0 == RECEPTORS[1]),
        "underexplored receptor got no stage-2 work"
    );
    for (receptor, ligand) in RECEPTORS.into_iter().flat_map(|r| LIGANDS.map(|l| (r, l))) {
        let stages = &explored[&(receptor.into(), ligand.into())];
        assert_eq!(stages[first_stage].len(), STAGE1_STARTS);
        if let Some(indices) = stages.get(second_stage) {
            assert_eq!(indices.len(), STAGE2_STARTS);
        }
    }

    // Pair outcomes are distinct from start outcomes: a pruned pair still
    // has a completed, charged stage-1 start and no stage-2 dispatch.
    let outcomes = array(field(&manifest, "pairs"));
    assert_eq!(outcomes.len(), PAIR_COUNT);
    assert_eq!(pair_terminals.len(), PAIR_COUNT);
    let barriers = array(field(barrier.unwrap(), "pairs"));
    assert_eq!(barriers.len(), PAIR_COUNT);
    let candidates = array(field(&manifest, "candidates"));
    let mut terminal_pairs = BTreeSet::new();
    let mut broad_rank = Vec::new();
    let mut pruned = 0;
    for (row, planned) in outcomes.iter().zip(barriers) {
        let pair = pair(row);
        assert!(terminal_pairs.insert(pair.clone()));
        assert_eq!(pair, self::pair(planned));
        let status = string(field(row, "status"));
        let decision = string(field(row, "decision"));
        assert!(matches!(field(planned, "status"), Value::Null));
        assert_eq!(decision, string(field(planned, "decision")));
        let terminal = pair_terminals[&pair];
        assert_eq!(status, string(field(terminal, "status")));
        assert_eq!(decision, string(field(terminal, "decision")));
        if let Value::Number(ordinal) = field(row, "stage1_best_start_ordinal") {
            let ordinal = *ordinal;
            assert!(ordinal < BROAD_STARTS as f64);
            let candidate = candidates
                .iter()
                .find(|candidate| number(field(candidate, "start_ordinal")) == ordinal)
                .unwrap();
            assert_eq!(self::pair(candidate), pair);
            assert_eq!(string(field(candidate, "source_stage")), first_stage);
            let energy = number(field(candidate, "rank_energy"));
            assert_eq!(number(field(planned, "stage1_best_rank_energy")), energy);
            assert_eq!(number(field(row, "stage1_best_rank_energy")), energy);
            broad_rank.push((energy, pair.clone()));
        }
        if selected.contains(&pair) {
            let expected = if pair == reference {
                "protected"
            } else {
                "exploratory"
            };
            assert_eq!(decision, expected);
            let expected = if failed_pairs.contains(&pair) {
                "failed"
            } else {
                "completed"
            };
            assert_eq!(status, expected);
        } else if failed_pairs.contains(&pair) || broad_miss_pairs.contains(&pair) {
            assert_eq!((decision, status), ("failed", "failed"));
        } else {
            assert_eq!((decision, status), ("pruned", "pruned"));
            pruned += 1;
        }
    }
    assert!(pruned > 0, "fixture must exercise pair pruning");
    assert!(terminal_pairs.iter().eq(explored.keys()));
    if backend == "cpu" {
        assert_eq!(broad_rank.len(), PAIR_COUNT);
        broad_rank.sort_by(|(a, pair_a), (b, pair_b)| a.total_cmp(b).then(pair_a.cmp(pair_b)));
        let top_by_energy: BTreeSet<_> = broad_rank
            .iter()
            .take(STAGE2_PAIRS)
            .map(|(_, pair)| pair)
            .collect();
        assert_ne!(selected, top_by_energy, "fixture must discriminate protected allocation from energy-only selection: {broad_rank:?}");
    }
    let summary = field(&manifest, "summary");
    let failed = number(field(summary, "failed_starts"));
    assert_exit(output, i32::from(failed > 0.0), "adaptive terminal status");
    assert!(number(field(summary, "poses_written")) > 0.0);
}

#[derive(Debug, PartialEq)]
struct Start {
    seed: u64,
    grid: String,
    error: Option<String>,
    proposals: f64,
    search_evaluations: f64,
    direct_evaluations: f64,
    candidate_count: f64,
}

#[derive(Debug)]
struct Candidate {
    pair: Pair,
    id: u64,
    seed: u64,
    quality: [f64; 4],
    pose: Option<BTreeMap<u32, Vec3>>,
}

impl Candidate {
    fn assert_matches(&self, other: &Self) {
        assert_eq!(self.pair, other.pair);
        assert_eq!(self.id, other.id);
        assert_eq!(self.seed, other.seed);
        for (left, right) in self.quality.into_iter().zip(other.quality) {
            assert!((left - right).abs() < 1e-4, "{self:?} vs {other:?}");
        }
        if let (Some(left), Some(right)) = (&self.pose, &other.pose) {
            assert!(left.keys().eq(right.keys()));
            for (serial, coord) in left {
                assert!(
                    (*coord - right[serial]).norm() <= 0.002,
                    "{self:?} vs {other:?}"
                );
            }
        }
    }
}

fn read_run(
    inputs: &Scratch,
    run: &Path,
    backend: &str,
    pair_count: usize,
) -> (BTreeMap<Pair, Start>, Vec<Candidate>) {
    let text = fs::read_to_string(run.join("manifest.json")).unwrap();
    let manifest = Parser::new(&text).parse_document().unwrap();
    assert_eq!(string(field(&manifest, "schema")), "fd-dock-ensemble-v1");
    let entries = read_checked_ledger(run, pair_count);
    let plan = &entries[0];
    assert_eq!(string(field(plan, "schema")), "fd-dock-ensemble-work-v1");
    assert_eq!(
        string(field(plan, "request_id")),
        string(field(&manifest, "request_id"))
    );
    for event in &entries[1..] {
        if string(field(event, "event")) == "dispatch" {
            continue;
        }
        let terminal = field(event, "start");
        let index = number(field(terminal, "start_ordinal")) as usize;
        let row = &array(field(&manifest, "starts"))[index];
        assert_eq!(pair(terminal), pair(row));
        assert_eq!(
            string(field(terminal, "status")),
            string(field(row, "status"))
        );
        assert_eq!(
            number(field(terminal, "observed_search_evaluations")),
            number(field(row, "observed_search_evaluations"))
        );
    }
    let config = field(&manifest, "config");
    assert_eq!(string(field(config, "backend")), backend);
    assert_eq!(string(field(config, "strategy")), "mc");
    assert_eq!(string(field(config, "optimizer")), "opt00");
    assert_eq!(number(field(config, "mc_steps")), MC_STEPS as f64);
    assert_eq!(number(field(config, "local_evals")), LOCAL_EVALS as f64);
    assert_eq!(number(field(config, "starts_per_pair")), 1.0);
    let max_proposals = number(field(config, "max_proposals"));
    let max_evaluations = number(field(config, "max_evaluations"));
    let reserved_proposals = number(field(config, "reserved_proposals"));
    let reserved_evaluations = number(field(config, "reserved_evaluations"));
    assert_eq!(max_proposals, (PROPOSAL_CAP_PER_PAIR * pair_count) as f64);
    assert_eq!(
        max_evaluations,
        (EVALUATION_CAP_PER_PAIR * pair_count) as f64
    );
    assert_eq!(reserved_proposals, max_proposals);
    assert_eq!(reserved_evaluations, max_evaluations);

    let mut member_paths = BTreeMap::new();
    for role in ["receptor_ensemble", "ligand_ensemble"] {
        let ensemble = field(&manifest, role);
        check_artifact(run, field(ensemble, "input"));
        for member in array(field(ensemble, "members")) {
            let id = string(field(member, "member_id"));
            for (name, extension) in [("prepared_manifest", "fdmol"), ("pdbqt", "pdbqt")] {
                let artifact = field(member, name);
                assert_eq!(
                    check_artifact(run, artifact),
                    fs::read(inputs.path(&format!("{id}.{extension}"))).unwrap()
                );
                member_paths.insert((id, extension), string(field(artifact, "path")));
            }
        }
    }

    // The shared JSON reader stores numbers as f64. Read the emitted seed
    // tokens as decimal integers so replay checks cover all 64 bits.
    let exact_seeds: Vec<u64> = text
        .lines()
        .filter(|line| {
            line.trim_start().starts_with("{\"start_ordinal\":")
                && line.contains("\"candidate_count\":")
        })
        .map(|line| {
            line.split_once("\"seed\":")
                .unwrap()
                .1
                .split_once(',')
                .unwrap()
                .0
                .parse()
                .unwrap()
        })
        .collect();
    let rows = array(field(&manifest, "starts"));
    assert_eq!(exact_seeds.len(), pair_count);
    assert_eq!(rows.len(), pair_count);
    let mut starts = BTreeMap::new();
    for ((ordinal, row), seed) in rows.iter().enumerate().zip(exact_seeds) {
        assert_eq!(number(field(row, "start_ordinal")), ordinal as f64);
        assert_eq!(number(field(row, "start_index")), 0.0);
        let error = match field(row, "error") {
            Value::Null => {
                assert_eq!(string(field(row, "status")), "completed");
                None
            }
            Value::String(error) if backend == "cuda" && error.starts_with("no_valid_pose:") => {
                assert_eq!(string(field(row, "status")), "failed");
                Some(error.clone())
            }
            error => panic!("unexpected {backend} start error: {error:?}"),
        };
        let pair = pair(row);
        let grid = string(field(row, "grid_identity"));
        let receptor_digest =
            sha256_hex(&fs::read(inputs.path(&format!("{}.pdbqt", pair.0))).unwrap());
        let receptor_input = field(field(&manifest, "receptor_ensemble"), "input");
        let ensemble_sha = string(field(receptor_input, "sha256"));
        assert!(grid.starts_with(&format!("receptor={receptor_digest}|")));
        assert!(grid.contains(&format!("|ensemble_manifest_sha256={ensemble_sha}|")));
        assert!(grid.ends_with(&format!("|member_pdbqt_sha256={receptor_digest}")));
        if backend == "cuda" {
            assert!(grid.contains(&format!("|ptx_sha256={}|", fd_cuda::grid_ptx_sha256())));
        }
        let start = Start {
            seed,
            // Raw manifest digests change for subsets and reordered rows.
            grid: grid.replace(&format!("|ensemble_manifest_sha256={ensemble_sha}|"), "|"),
            error,
            proposals: number(field(row, "proposals")),
            search_evaluations: number(field(row, "search_evaluations")),
            direct_evaluations: number(field(row, "direct_evaluations")),
            candidate_count: number(field(row, "candidate_count")),
        };
        if start.error.is_some() {
            assert_eq!(start.candidate_count, 0.0);
            assert_eq!(start.direct_evaluations, 0.0);
        } else {
            assert_eq!(start.candidate_count, 1.0);
            assert_eq!(start.direct_evaluations, 1.0);
            assert_eq!(start.proposals, MC_STEPS as f64);
        }
        assert!((0.0..=MC_STEPS as f64).contains(&start.proposals));
        assert!(start.search_evaluations > 0.0);
        assert!(starts.insert(pair, start).is_none());
    }
    let proposals = starts.values().map(|start| start.proposals).sum::<f64>();
    let evals = starts
        .values()
        .map(|start| start.search_evaluations + start.direct_evaluations)
        .sum::<f64>();
    assert!(proposals <= reserved_proposals);
    assert!(evals > 0.0 && evals <= reserved_evaluations);
    let summary = field(&manifest, "summary");
    assert_eq!(number(field(summary, "starts")), pair_count as f64);
    let failures = starts
        .values()
        .filter(|start| start.error.is_some())
        .count();
    assert_eq!(number(field(summary, "failed_starts")), failures as f64);
    assert_eq!(number(field(summary, "no_candidate_starts")), 0.0);
    assert_eq!(number(field(summary, "rejected_candidates")), 0.0);
    let effort = field(&manifest, "actual_effort");
    assert_eq!(
        number(field(field(effort, "proposals"), "known_subtotal")),
        proposals
    );
    let search_effort = field(effort, "search_evaluations");
    assert_eq!(number(field(search_effort, "unknown_starts")), 0.0);
    assert_eq!(
        number(field(search_effort, "known_subtotal"))
            + number(field(effort, "direct_evaluations")),
        evals,
    );

    let rank_policy = field(&manifest, "rank_policy");
    assert_eq!(string(field(rank_policy, "direction")), "lower-is-better");
    assert_eq!(string(field(rank_policy, "intra_reference")), "none");
    assert!(text.contains(r#""includes_search_penalties":false"#));

    let mut candidates = Vec::new();
    let mut retained = 0;
    let mut previous_energy = f64::NEG_INFINITY;
    for row in array(field(&manifest, "candidates")) {
        let pair = pair(row);
        let start_row = &rows[number(field(row, "start_ordinal")) as usize];
        assert_eq!(pair, self::pair(start_row));
        assert_eq!(number(field(row, "seed")), number(field(start_row, "seed")));
        let original = field(row, "original_report");
        let direct = field(row, "direct");
        let common_energy = number(field(row, "rank_energy"));
        assert!(
            common_energy >= previous_energy,
            "candidates out of rank order"
        );
        previous_energy = common_energy;
        let common_sum =
            number(field(direct, "intermolecular")) + number(field(direct, "intramolecular"));
        assert!((common_energy - common_sum).abs() < 1e-9);
        let pose = if string(field(row, "status")) == "retained" {
            retained += 1;
            let selection = field(row, "selection");
            for (name, member, extension) in [
                ("matched_receptor_pdbqt", pair.0.as_str(), "pdbqt"),
                ("matched_receptor_manifest", pair.0.as_str(), "fdmol"),
                ("initial_ligand_manifest", pair.1.as_str(), "fdmol"),
            ] {
                assert_eq!(
                    string(field(selection, name)),
                    member_paths[&(member, extension)]
                );
            }
            let pdbqt = check_artifact(run, field(selection, "ligand_pose"));
            let seed = starts[&pair].seed;
            assert!(std::str::from_utf8(&pdbqt).unwrap().lines().any(|line| {
                line.starts_with("REMARK FERRUMDOCK MOLECULE_ID=")
                    && line.ends_with(&format!(" SEED={seed}"))
            }));
            let pose = atom_positions(&pdbqt);
            let conformer =
                atom_positions(&fs::read(inputs.path(&format!("{}.pdbqt", pair.1))).unwrap());
            assert!(pose.keys().eq(conformer.keys()));
            let distance = |atoms: &BTreeMap<u32, Vec3>| (atoms[&12] - atoms[&29]).norm();
            assert!((distance(&pose) - distance(&conformer)).abs() < 0.002);
            Some(pose)
        } else {
            None
        };
        candidates.push(Candidate {
            seed: starts[&pair].seed,
            pair,
            id: number(field(row, "source_candidate_id")) as u64,
            quality: [
                common_energy,
                number(field(original, "intermolecular")),
                number(field(original, "search_objective")),
                number(field(original, "reported_score")),
            ],
            pose,
        });
    }
    assert_eq!(number(field(summary, "poses_written")), f64::from(retained));
    assert_eq!(
        candidates.len() as f64,
        starts
            .values()
            .map(|start| start.candidate_count)
            .sum::<f64>(),
    );
    (starts, candidates)
}

fn snapshot_outputs(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut files = BTreeMap::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(path) = pending.pop() {
        for entry in fs::read_dir(path).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if entry.file_type().unwrap().is_dir() {
                pending.push(path);
            } else {
                files.insert(
                    path.strip_prefix(dir).unwrap().to_path_buf(),
                    fs::read(path).unwrap(),
                );
            }
        }
    }
    files
}

fn run_ensemble(
    inputs: &Scratch,
    backend: &str,
    receptor: &Path,
    ligand: &Path,
    out: &Path,
    pairs: usize,
) -> (BTreeMap<Pair, Start>, Vec<Candidate>) {
    let output = bin(&ensemble_args(backend, receptor, ligand, out, pairs));
    if !out.join("manifest.json").is_file() {
        assert_exit(
            &output,
            0,
            &format!("{backend} ensemble docking in {}", out.display()),
        );
    }
    let (starts, candidates) = read_run(inputs, out, backend, pairs);
    let expected = i32::from(starts.values().any(|start| start.error.is_some()));
    assert_exit(
        &output,
        expected,
        "ensemble exit status matches start ledger",
    );
    (starts, candidates)
}

/// Identical failures agree byte for byte, so a multi-device comparison also
/// has to show useful work: every start did search work, its status agrees
/// with the exit code, and each receptor group (one device each in the
/// two-device layout) retained a pose from a completed start. At most one
/// start may miss, and only with the documented no-feasible-pose outcome.
const ALLOWED_MISS: &str = "no_valid_pose: NoFeasiblePoses with zero feasible candidates";

fn useful_work(
    starts: &BTreeMap<Pair, Start>,
    candidates: &[Candidate],
    exit_code: Option<i32>,
) -> Result<(), String> {
    let expected: BTreeSet<Pair> = RECEPTORS
        .iter()
        .flat_map(|r| LIGANDS.iter().map(move |l| (r.to_string(), l.to_string())))
        .collect();
    if starts.keys().cloned().collect::<BTreeSet<_>>() != expected {
        return Err(format!(
            "expected starts {expected:?}, found {:?}",
            starts.keys()
        ));
    }
    for (pair, start) in starts {
        if !(start.proposals > 0.0 && start.search_evaluations > 0.0) {
            return Err(format!("{pair:?} did no observed search work"));
        }
        if start.error.is_none() && start.direct_evaluations != 1.0 {
            return Err(format!("{pair:?} completed without its direct evaluation"));
        }
    }
    let missed = starts
        .values()
        .filter(|start| start.error.is_some())
        .count();
    if missed > 1 {
        return Err(format!("{missed} starts missed; at most one is allowed"));
    }
    if let Some((pair, start)) = starts
        .iter()
        .find(|(_, start)| start.error.as_deref().is_some_and(|e| e != ALLOWED_MISS))
    {
        return Err(format!("{pair:?} failed with {:?}", start.error));
    }
    if let Some(candidate) = candidates
        .iter()
        .find(|c| c.pose.is_some() && starts.get(&c.pair).is_some_and(|s| s.error.is_some()))
    {
        return Err(format!(
            "{:?} kept a pose from an errored start",
            candidate.pair
        ));
    }
    let retained: BTreeSet<&str> = candidates
        .iter()
        .filter(|candidate| candidate.pose.is_some())
        .map(|candidate| candidate.pair.0.as_str())
        .collect();
    if retained != RECEPTORS.into_iter().collect() {
        return Err(format!(
            "retained poses cover {retained:?}, not every receptor"
        ));
    }
    let failed = missed == 1;
    if exit_code != Some(i32::from(failed)) {
        return Err(format!(
            "exit status {exit_code:?} disagrees with the start ledger"
        ));
    }
    Ok(())
}

#[test]
fn useful_work_check_accepts_the_cpu_fixture_and_rejects_idle_or_missing_work() {
    let (dir, receptor, ligand) = full_fixture(false);
    let out = dir.path("useful-work");
    let output = bin(&ensemble_args("cpu", &receptor, &ligand, &out, 4));
    let (mut starts, candidates) = read_run(&dir, &out, "cpu", 4);
    useful_work(&starts, &candidates, output.status.code()).unwrap();
    assert!(useful_work(&starts, &candidates, Some(1)).is_err());
    assert!(useful_work(&starts, &[], output.status.code()).is_err());
    let first = starts.values_mut().next().unwrap();
    let evaluations = std::mem::replace(&mut first.search_evaluations, 0.0);
    assert!(useful_work(&starts, &candidates, output.status.code()).is_err());
    starts.values_mut().next().unwrap().search_evaluations = evaluations;
    let key = starts.keys().next().unwrap().clone();
    let removed = starts.remove(&key).unwrap();
    assert!(useful_work(&starts, &candidates, output.status.code()).is_err());
    starts.insert(key, removed);
    useful_work(&starts, &candidates, output.status.code()).unwrap();
}

#[test]
fn useful_work_allows_at_most_one_documented_miss() {
    let (dir, receptor, ligand) = full_fixture(false);
    let out = dir.path("useful-work-misses");
    let output = bin(&ensemble_args("cpu", &receptor, &ligand, &out, 4));
    let (mut starts, mut candidates) = read_run(&dir, &out, "cpu", 4);
    useful_work(&starts, &candidates, output.status.code()).unwrap();
    let pairs: Vec<Pair> = starts.keys().cloned().collect();
    let miss = |starts: &mut BTreeMap<Pair, Start>,
                candidates: &mut Vec<Candidate>,
                pair: &Pair,
                error: &str,
                keep_pose: bool| {
        starts.get_mut(pair).unwrap().error = Some(error.to_owned());
        if !keep_pose {
            for c in candidates.iter_mut().filter(|c| &c.pair == pair) {
                c.pose = None;
            }
        }
    };
    // One documented miss succeeds only with the failing exit status.
    let (a, b) = (pairs[0].clone(), pairs[3].clone());
    assert_ne!(a.0, b.0);
    let saved: Vec<_> = candidates.iter().map(|c| c.pose.clone()).collect();
    miss(&mut starts, &mut candidates, &a, ALLOWED_MISS, false);
    useful_work(&starts, &candidates, Some(1)).unwrap();
    assert!(useful_work(&starts, &candidates, Some(0)).is_err());
    // Two misses fail even though both receptors still retain poses.
    miss(&mut starts, &mut candidates, &b, ALLOWED_MISS, false);
    assert!(useful_work(&starts, &candidates, Some(1)).is_err());
    starts.get_mut(&b).unwrap().error = None;
    for (c, pose) in candidates.iter_mut().zip(&saved) {
        c.pose = pose.clone();
    }
    starts.get_mut(&a).unwrap().error = None;
    // Wrong error, a pose kept from an errored start, no proposals, no direct work.
    miss(
        &mut starts,
        &mut candidates,
        &a,
        "failed initialization",
        false,
    );
    assert!(useful_work(&starts, &candidates, Some(1)).is_err());
    starts.get_mut(&a).unwrap().error = None;
    for (c, pose) in candidates.iter_mut().zip(&saved) {
        c.pose = pose.clone();
    }
    miss(&mut starts, &mut candidates, &a, ALLOWED_MISS, true);
    assert!(useful_work(&starts, &candidates, Some(1)).is_err());
    starts.get_mut(&a).unwrap().error = None;
    let proposals = std::mem::replace(&mut starts.get_mut(&a).unwrap().proposals, 0.0);
    assert!(useful_work(&starts, &candidates, Some(0)).is_err());
    starts.get_mut(&a).unwrap().proposals = proposals;
    let direct = std::mem::replace(&mut starts.get_mut(&a).unwrap().direct_evaluations, 0.0);
    assert!(useful_work(&starts, &candidates, Some(0)).is_err());
    starts.get_mut(&a).unwrap().direct_evaluations = direct;
    // One receptor without any retained pose.
    for c in candidates.iter_mut().filter(|c| c.pair.0 == a.0) {
        c.pose = None;
    }
    assert!(useful_work(&starts, &candidates, Some(0)).is_err());
    for (c, pose) in candidates.iter_mut().zip(&saved) {
        c.pose = pose.clone();
    }
    useful_work(&starts, &candidates, output.status.code()).unwrap();
}

#[test]
fn ensemble_cpu_2x2_matches_independent_pairs_and_replays() {
    check_pair_parity("cpu");
}

#[test]
#[ignore = "requires a physical NVIDIA CUDA device with bundled Rust PTX support"]
fn ensemble_cuda_2x2_matches_independent_pairs() {
    check_pair_parity("cuda");
}

fn check_pair_parity(backend: &str) {
    let (dir, receptor, ligand) = full_fixture(false);
    let combined = dir.path("combined");
    let (combined_starts, combined_candidates) =
        run_ensemble(&dir, backend, &receptor, &ligand, &combined, 4);
    assert_eq!(
        combined_candidates
            .iter()
            .filter(|candidate| candidate.pose.is_some())
            .map(|candidate| candidate.pair.0.as_str())
            .collect::<BTreeSet<_>>(),
        RECEPTORS.into_iter().collect()
    );
    assert_eq!(
        combined_starts
            .values()
            .map(|start| start.seed)
            .collect::<BTreeSet<_>>()
            .len(),
        4
    );
    for receptor in RECEPTORS {
        let grid_a = &combined_starts[&(receptor.into(), LIGANDS[0].into())].grid;
        let grid_b = &combined_starts[&(receptor.into(), LIGANDS[1].into())].grid;
        assert_eq!(
            grid_a, grid_b,
            "ligand geometry must not change receptor grid identity"
        );
    }
    for ligand in LIGANDS {
        let first = &combined_starts[&(RECEPTORS[0].into(), ligand.into())];
        let alternate = &combined_starts[&(RECEPTORS[1].into(), ligand.into())];
        assert_ne!(
            first.grid, alternate.grid,
            "receptor geometry must distinguish grids"
        );
    }

    for receptor in RECEPTORS {
        for ligand in LIGANDS {
            let pair = (receptor.to_owned(), ligand.to_owned());
            let receptor_file = format!("solo-{receptor}.ens");
            let receptor_path = write_solo_ensemble(&dir, &receptor_file, "receptor", receptor);
            let ligand_file = format!("solo-{ligand}.ens");
            let ligand_path = write_solo_ensemble(&dir, &ligand_file, "ligand", ligand);
            let solo = dir.path(&format!("solo-{receptor}-{ligand}"));
            let (solo_starts, solo_candidates) =
                run_ensemble(&dir, backend, &receptor_path, &ligand_path, &solo, 1);
            assert_eq!(combined_starts[&pair], solo_starts[&pair], "{pair:?}");

            let combined_pair: BTreeMap<_, _> = combined_candidates
                .iter()
                .filter(|candidate| candidate.pair == pair)
                .map(|candidate| (candidate.id, candidate))
                .collect();
            assert_eq!(combined_pair.len(), solo_candidates.len());
            for candidate in &solo_candidates {
                assert_eq!(candidate.pair, pair);
                let pooled = combined_pair[&(candidate.id)];
                if pooled.pose.is_some() {
                    assert!(
                        candidate.pose.is_some(),
                        "{backend} {pair:?} solo pose missing"
                    );
                }
                pooled.assert_matches(candidate);
            }
            if solo_starts[&pair].error.is_none() {
                assert!(solo_candidates
                    .iter()
                    .any(|candidate| candidate.pose.is_some()));
            }
        }
    }

    if backend == "cpu" {
        check_single_pair_matched_budget(&dir, &combined);
        let (reordered_receptor, reordered_ligand) = write_full_ensembles(&dir, true);
        let replay = dir.path("replay");
        let (replay_starts, replay_candidates) = run_ensemble(
            &dir,
            "cpu",
            &reordered_receptor,
            &reordered_ligand,
            &replay,
            4,
        );
        assert_eq!(combined_starts, replay_starts);
        assert_eq!(combined_candidates.len(), replay_candidates.len());
        for (original, replayed) in combined_candidates.iter().zip(&replay_candidates) {
            original.assert_matches(replayed);
            assert_eq!(original.pose, replayed.pose);
        }

        let before = snapshot_outputs(&combined);
        let retry = bin(&ensemble_args("cpu", &receptor, &ligand, &combined, 4));
        assert_exit(&retry, 2, "same output directory");
        assert_eq!(before, snapshot_outputs(&combined), "no-clobber replay");
    }
}

fn check_single_pair_matched_budget(dir: &Scratch, combined: &Path) {
    const STARTS: usize = RECEPTORS.len() * LIGANDS.len();
    let out = dir.path("single-pair-matched-budget");
    let mut args = ensemble_args(
        "cpu",
        &dir.path(&format!("solo-{}.ens", RECEPTORS[0])),
        &dir.path(&format!("solo-{}.ens", LIGANDS[0])),
        &out,
        STARTS,
    );
    args.extend(["--ensemble-starts".into(), STARTS.to_string()]);
    assert_exit(&bin(&args), 0, "single pair with matched total budget");

    let singleton = read_manifest(&out);
    let combined = read_manifest(combined);
    let config = field(&singleton, "config");
    let combined_config = field(&combined, "config");
    assert_eq!(number(field(config, "starts_per_pair")), STARTS as f64);
    for key in ["local_evals", "reserved_proposals", "reserved_evaluations"] {
        assert_eq!(
            number(field(config, key)),
            number(field(combined_config, key))
        );
    }

    let rows = array(field(&singleton, "starts"));
    assert_eq!(rows.len(), STARTS);
    assert_eq!(
        number(field(field(&singleton, "summary"), "starts")),
        STARTS as f64
    );
    let ledger = read_checked_ledger(&out, STARTS);
    for event in &ledger[1..] {
        if string(field(event, "event")) == "terminal" {
            let terminal = field(event, "start");
            let ordinal = number(field(terminal, "start_ordinal")) as usize;
            let row = &rows[ordinal];
            assert_eq!(start_identity(terminal), start_identity(row));
            assert_eq!(number(field(row, "start_index")), ordinal as f64);
            assert_eq!(string(field(row, "status")), "completed");
            assert_eq!(string(field(terminal, "status")), "completed");
            for key in ["proposals", "search_evaluations", "direct_evaluations"] {
                assert_eq!(number(field(terminal, key)), number(field(row, key)));
            }
        }
    }
    let effort = field(&singleton, "actual_effort");
    let sum = |key| rows.iter().map(|row| number(field(row, key))).sum::<f64>();
    for key in ["proposals", "search_evaluations"] {
        let recorded = field(effort, key);
        assert_eq!(number(field(recorded, "known_subtotal")), sum(key));
        assert_eq!(number(field(recorded, "unknown_starts")), 0.0);
    }
    assert_eq!(
        number(field(effort, "direct_evaluations")),
        sum("direct_evaluations")
    );
    assert!(sum("proposals") <= number(field(config, "reserved_proposals")));
    assert!(
        sum("search_evaluations") + sum("direct_evaluations")
            <= number(field(config, "reserved_evaluations"))
    );

    let candidates = array(field(&singleton, "candidates"));
    assert_eq!(candidates.len(), STARTS);
    let mut previous_rank = f64::NEG_INFINITY;
    for candidate in candidates {
        let direct = field(candidate, "direct");
        let rank = number(field(candidate, "rank_energy"));
        let expected =
            number(field(direct, "intermolecular")) + number(field(direct, "intramolecular"));
        assert!((rank - expected).abs() < 1e-9);
        assert!(rank >= previous_rank);
        previous_rank = rank;
    }
}

#[test]
fn ensemble_accounts_for_every_start_when_no_pose_fits_the_box() {
    let (dir, receptor, ligand) = full_fixture(false);
    // The box diagonal is below the rigid ligands' heavy-atom diameter.
    for path in [&receptor, &ligand] {
        let manifest = fs::read_to_string(path).unwrap();
        let constrained = manifest.replace(&format!("size={SIZE}"), "size=2,2,2");
        assert_ne!(manifest, constrained);
        fs::write(path, constrained).unwrap();
    }
    let out = dir.path("no-feasible-poses");
    let output = bin(&ensemble_args("cpu", &receptor, &ligand, &out, 4));
    assert_exit(&output, 1, "no feasible ensemble pose");

    let manifest = read_manifest(&out);
    let summary = field(&manifest, "summary");
    assert_eq!(string(field(summary, "status")), "failed");
    assert_eq!(number(field(summary, "starts")), 4.0);
    assert_eq!(number(field(summary, "poses_written")), 0.0);
    let starts = array(field(&manifest, "starts"));
    let expected: BTreeSet<_> = RECEPTORS
        .into_iter()
        .flat_map(|receptor| {
            LIGANDS
                .into_iter()
                .map(move |ligand| (receptor.to_owned(), ligand.to_owned()))
        })
        .collect();
    assert_eq!(starts.len(), expected.len());
    assert_eq!(starts.iter().map(pair).collect::<BTreeSet<_>>(), expected);
    let candidates = array(field(&manifest, "candidates"));
    let mut failed = 0;
    let mut empty = 0;
    let mut rejected = 0;
    for start in starts {
        match string(field(start, "status")) {
            "failed" => {
                failed += 1;
                assert_eq!(number(field(start, "candidate_count")), 0.0);
                assert!(!string(field(start, "error")).is_empty());
            }
            "no-candidates" => {
                empty += 1;
                assert_eq!(number(field(start, "candidate_count")), 0.0);
            }
            "completed" => {
                // A start may return candidates that are rejected when pooled.
                let ordinal = number(field(start, "start_ordinal"));
                assert!(number(field(start, "candidate_count")) > 0.0);
                for candidate in candidates
                    .iter()
                    .filter(|candidate| number(field(candidate, "start_ordinal")) == ordinal)
                {
                    rejected += 1;
                    assert!(!matches!(
                        string(field(candidate, "status")),
                        "retained" | "redundant"
                    ));
                    assert!(matches!(field(candidate, "selection"), Value::Null));
                }
            }
            other => panic!("unexpected terminal start status {other}"),
        }
    }
    assert_eq!(number(field(summary, "failed_starts")), f64::from(failed));
    assert_eq!(
        number(field(summary, "no_candidate_starts")),
        f64::from(empty)
    );
    assert_eq!(
        number(field(summary, "rejected_candidates")),
        f64::from(rejected)
    );
    assert_eq!(candidates.len(), rejected as usize);
}

fn read_checked_ledger(path: &Path, starts: usize) -> Vec<Value> {
    let ledger = fs::read_to_string(path.join("work-ledger.jsonl")).unwrap();
    let events: Vec<_> = ledger
        .lines()
        .map(|line| Parser::new(line).parse_document().unwrap())
        .collect();
    assert_eq!(array(field(&events[0], "starts")).len(), starts);
    let mut phases = vec![0; starts];
    for event in &events[1..] {
        let (row, before) = match string(field(event, "event")) {
            "dispatch" => {
                assert!(matches!(field(event, "search_evaluations"), Value::Null));
                (event, 0)
            }
            "terminal" => (field(event, "start"), 1),
            other => panic!("unexpected work-ledger event {other}"),
        };
        let ordinal = number(field(row, "start_ordinal")) as usize;
        assert_eq!(phases[ordinal], before);
        phases[ordinal] += 1;
    }
    assert_eq!(phases, vec![2; starts]);
    events
}

#[test]
fn cpu_ensemble_workers_preserve_pose_bytes_and_accounting_across_ligands_and_starts() {
    let (dir, receptors, ligands) = full_fixture(false);
    let mut snapshots = Vec::new();
    for (threads, workers) in [
        (Some("3"), Some("1")),
        (Some("3"), Some("3")),
        (Some("3"), None),
        (Some("8"), None),
        (None, None),
    ] {
        let out = dir.path(&format!(
            "cpu-{}-workers-{}",
            threads.unwrap_or("auto"),
            workers.unwrap_or("auto")
        ));
        let mut args = ensemble_args("cpu", &receptors, &ligands, &out, 12);
        args.extend(["--ensemble-starts", "3"].map(str::to_owned));
        if let Some(threads) = threads {
            args.extend(["--cpu-threads", threads].map(str::to_owned));
        }
        if let Some(workers) = workers {
            args.extend(["--ensemble-workers", workers].map(str::to_owned));
        }
        let result = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
            .env("SLURM_CPUS_PER_TASK", "1")
            .env_remove("SLURM_CPUS_ON_NODE")
            .args(&args)
            .output()
            .unwrap();
        assert!(
            out.join("manifest.json").is_file(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        read_checked_ledger(&out, 12);
        let mut snapshot = snapshot_outputs(&out);
        snapshot.remove(Path::new("work-ledger.jsonl"));
        let json = read_manifest(&out);
        let budget = field(&json, "cpu_thread_budget");
        let (expected_threads, expected_source) = threads
            .map_or((1, "slurm-cpus-per-task"), |count| {
                (count.parse().unwrap(), "explicit")
            });
        assert_eq!(
            number(field(budget, "threads")),
            f64::from(expected_threads)
        );
        assert_eq!(string(field(budget, "source")), expected_source);
        let manifest = snapshot.get_mut(Path::new("manifest.json")).unwrap();
        let manifest_text = std::str::from_utf8(manifest).unwrap();
        let provenance_line = format!(
            "  \"cpu_thread_budget\":{{\"threads\":{expected_threads},\"source\":\"{expected_source}\"}},\n"
        );
        assert_eq!(manifest_text.matches(&provenance_line).count(), 1);
        *manifest = manifest_text.replacen(&provenance_line, "", 1).into_bytes();
        snapshots.push((result.status.code(), snapshot));
    }
    for snapshot in &snapshots[1..] {
        assert_eq!(snapshot, &snapshots[0]);
    }
}

#[test]
#[ignore = "requires two physical NVIDIA CUDA devices"]
fn ensemble_two_device_receptor_groups_match_single_device() {
    let (dir, receptors, ligands) = full_fixture(false);
    let mut outputs = Vec::new();
    for devices in ["0", "0,1"] {
        let out = dir.path(&format!("devices-{devices}"));
        let mut args = ensemble_args("cuda", &receptors, &ligands, &out, 4);
        remove_option(&mut args, "--device-ordinal");
        args.extend(["--devices".into(), devices.into()]);
        let result = bin(&args);
        assert!(
            out.join("manifest.json").is_file(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let (starts, candidates) = read_run(&dir, &out, "cuda", 4);
        useful_work(&starts, &candidates, result.status.code())
            .unwrap_or_else(|why| panic!("--devices {devices}: {why}"));
        let mut snapshot = snapshot_outputs(&out);
        snapshot.remove(Path::new("work-ledger.jsonl"));
        let manifest =
            String::from_utf8(snapshot.remove(Path::new("manifest.json")).unwrap()).unwrap();
        let json = Parser::new(&manifest).parse_document().unwrap();
        for (i, start) in array(field(&json, "starts")).iter().enumerate() {
            let expected = usize::from(devices == "0,1" && i >= 2);
            assert_eq!(number(field(start, "cuda_device_ordinal")), expected as f64);
        }
        outputs.push((
            result.status.code(),
            snapshot,
            manifest.replace(r#""cuda_device_ordinal":1"#, r#""cuda_device_ordinal":0"#),
        ));
    }
    assert_eq!(outputs[0], outputs[1]);
}

#[test]
#[ignore = "requires a physical NVIDIA CUDA device"]
fn resident_ensemble_packs_explicit_starts_within_each_request_cap() {
    let dir = member_dir();
    let receptor = write_solo_ensemble(&dir, "rec.ens", "receptor", RECEPTORS[0]);
    let ligand = write_solo_ensemble(&dir, "lig.ens", "ligand", LIGANDS[0]);
    let mut first = None;
    for count in [1, 3] {
        let out = dir.path(&format!("resident-{count}"));
        let mut args = ensemble_args("cuda", &receptor, &ligand, &out, count);
        args.extend([
            "--resident-mc".to_string(),
            "--ensemble-starts".into(),
            count.to_string(),
        ]);
        let result = bin(&args);
        assert!(
            out.join("manifest.json").is_file(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        read_checked_ledger(&out, count);
        let raw = fs::read_to_string(out.join("manifest.json")).unwrap();
        let manifest = Parser::new(&raw).parse_document().unwrap();
        let config = field(&manifest, "config");
        assert_eq!(string(field(config, "search_execution")), "resident-mc");
        assert_eq!(
            string(field(config, "rng_policy")),
            "pcg32-device-splitmix-v1"
        );
        let starts = array(field(&manifest, "starts"));
        for start in starts {
            let evals = number(field(start, "search_evaluations"));
            assert!(evals > 0.0 && evals <= ((1 + MC_STEPS) * LOCAL_EVALS) as f64);
            assert!(number(field(start, "proposals")) <= MC_STEPS as f64);
        }
        // Start 0 keeps its independent chain even when packed with starts 1 and 2.
        let start = raw
            .lines()
            .find(|line| line.trim_start().starts_with(r#"{"start_ordinal":0,"#))
            .unwrap()
            .trim_end_matches(',')
            .to_owned();
        let quality = array(field(&manifest, "candidates"))
            .iter()
            .find(|row| number(field(row, "start_ordinal")) == 0.0)
            .map(|row| {
                (
                    number(field(row, "rank_energy")),
                    number(field(field(row, "original_report"), "search_objective")),
                )
            });
        let evidence = (start, quality);
        if let Some(solo) = &first {
            assert_eq!(solo, &evidence);
        } else {
            first = Some(evidence);
        }
    }
}

#[test]
fn native_conformers_replay_preserve_identity_and_report_rigid_shortfall() {
    use fd_chem::ensemble::load_ligand_ensemble;
    let dir = Scratch::new("ferrumdock-ensemble");
    for (stem, name) in [
        ("pdb_complexes/1stp/ligand", "flex"),
        ("rigid_ligand", "rigid"),
    ] {
        let pdbqt = fs::read_to_string(fixture(&format!("{stem}.pdbqt"))).unwrap();
        write_member(&dir, stem, name, &pdbqt);
        let input = write_solo_ensemble(&dir, &format!("{name}.fdensemble"), "ligand", name);
        let mut first = None;
        for replay in 0..2 {
            let dest = dir.path(&format!("{name}-{replay}"));
            let args: Vec<_> = [
                "conformers",
                "--ligand-ensemble",
                input.to_str().unwrap(),
                "--out-dir",
                dest.to_str().unwrap(),
                "--count",
                "3",
                "--seed",
                "927",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect();
            let output = bin(&args);
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let result = load_ligand_ensemble(&dest.join("ligand.fdensemble")).unwrap();
            assert_eq!(result.reference_member_id, name);
            let reference = result.members.iter().find(|m| m.member_id == name).unwrap();
            assert_eq!(reference.pdbqt_bytes, pdbqt.as_bytes());
            if name == "flex" {
                assert_eq!(result.members.len(), 3);
                assert!(result
                    .members
                    .iter()
                    .any(|m| m.pdbqt_sha256 != reference.pdbqt_sha256));
            } else {
                assert_eq!(result.members.len(), 1);
                assert!(std::str::from_utf8(&result.manifest_bytes)
                    .unwrap()
                    .contains("shortfall=2"));
            }
            if let Some(prior) = &first {
                assert_eq!(prior, &result);
            } else {
                first = Some(result);
            }
            assert!(!bin(&args).status.success());
        }
    }
}
