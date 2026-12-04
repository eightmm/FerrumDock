use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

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

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        loop {
            let path = std::env::temp_dir().join(format!(
                "ferrumdock-ensemble-{}-{}",
                std::process::id(),
                NEXT_ID.fetch_add(1, Ordering::Relaxed),
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("create {}: {error}", path.display()),
            }
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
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
    let dir = Scratch::new();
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
    let dir = Scratch::new();
    create_members(&dir);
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
    let dir = Scratch::new();
    create_members(&dir);
    let (receptor, ligand) = write_full_ensembles(&dir, false);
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
    let ledger = fs::read_to_string(run.join("work-ledger.jsonl")).unwrap();
    let entries: Vec<_> = ledger
        .lines()
        .map(|line| Parser::new(line).parse_document().unwrap())
        .collect();
    let plan = &entries[0];
    assert_eq!(string(field(plan, "schema")), "fd-dock-ensemble-work-v1");
    assert_eq!(
        string(field(plan, "request_id")),
        string(field(&manifest, "request_id"))
    );
    assert_eq!(array(field(plan, "starts")).len(), pair_count);
    assert_eq!(entries.len(), 1 + 2 * pair_count);
    for (index, events) in entries[1..].chunks_exact(2).enumerate() {
        assert_eq!(string(field(&events[0], "event")), "dispatch");
        assert!(matches!(
            field(&events[0], "search_evaluations"),
            Value::Null
        ));
        assert_eq!(string(field(&events[1], "event")), "terminal");
        let terminal = field(&events[1], "start");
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
    let dir = Scratch::new();
    create_members(&dir);
    let (receptor, ligand) = write_full_ensembles(&dir, false);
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
            let receptor_path = write_ensemble(
                &dir,
                &format!("solo-{receptor}.ens"),
                "receptor",
                receptor,
                &[(receptor, receptor)],
            );
            let ligand_path = write_ensemble(
                &dir,
                &format!("solo-{ligand}.ens"),
                "ligand",
                ligand,
                &[(ligand, ligand)],
            );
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

#[test]
fn ensemble_accounts_for_every_start_when_no_pose_fits_the_box() {
    let dir = Scratch::new();
    create_members(&dir);
    let (receptor, ligand) = write_full_ensembles(&dir, false);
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

    let text = fs::read_to_string(out.join("manifest.json")).unwrap();
    let manifest = Parser::new(&text).parse_document().unwrap();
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

fn assert_parallel_ledger(path: &Path, starts: usize) {
    let ledger = fs::read_to_string(path.join("work-ledger.jsonl")).unwrap();
    let mut lines = ledger
        .lines()
        .map(|line| Parser::new(line).parse_document().unwrap());
    let reservation = lines.next().unwrap();
    assert_eq!(array(field(&reservation, "starts")).len(), starts);
    let mut phases = vec![0; starts];
    for event in lines {
        let (row, before) = match string(field(&event, "event")) {
            "dispatch" => (&event, 0),
            "terminal" => (field(&event, "start"), 1),
            other => panic!("unexpected work-ledger event {other}"),
        };
        let ordinal = number(field(row, "start_ordinal")) as usize;
        assert_eq!(phases[ordinal], before);
        phases[ordinal] += 1;
    }
    assert_eq!(phases, vec![2; starts]);
}

#[test]
fn cpu_ensemble_workers_preserve_pose_bytes_and_accounting_across_ligands_and_starts() {
    let dir = Scratch::new();
    create_members(&dir);
    let (receptors, ligands) = write_full_ensembles(&dir, false);
    let mut snapshots = Vec::new();
    for workers in ["1", "3"] {
        let out = dir.path(&format!("workers-{workers}"));
        let mut args = ensemble_args("cpu", &receptors, &ligands, &out, 12);
        args.extend(
            [
                "--ensemble-starts",
                "3",
                "--cpu-threads",
                "3",
                "--ensemble-workers",
                workers,
            ]
            .map(str::to_owned),
        );
        let result = bin(&args);
        assert!(
            out.join("manifest.json").is_file(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_parallel_ledger(&out, 12);
        let mut snapshot = snapshot_outputs(&out);
        snapshot.remove(Path::new("work-ledger.jsonl"));
        snapshots.push((result.status.code(), snapshot));
    }
    assert_eq!(snapshots[0], snapshots[1]);
}

#[test]
#[ignore = "requires two physical NVIDIA CUDA devices"]
fn ensemble_two_device_receptor_groups_match_single_device() {
    let dir = Scratch::new();
    create_members(&dir);
    let (receptors, ligands) = write_full_ensembles(&dir, false);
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
        assert_parallel_ledger(&out, 4);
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
    let dir = Scratch::new();
    create_members(&dir);
    let receptor = write_ensemble(
        &dir,
        "rec.ens",
        "receptor",
        RECEPTORS[0],
        &[(RECEPTORS[0], RECEPTORS[0])],
    );
    let ligand = write_ensemble(
        &dir,
        "lig.ens",
        "ligand",
        LIGANDS[0],
        &[(LIGANDS[0], LIGANDS[0])],
    );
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
        assert_parallel_ledger(&out, count);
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
