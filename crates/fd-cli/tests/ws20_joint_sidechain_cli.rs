//! #192 E3: opt-in CPU FP64 joint ligand + side-chain refinement in `dock`
//! double-ensemble mode.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use fd_chem::sha256_hex;

#[allow(dead_code)]
#[path = "../src/json_min.rs"]
mod json_min;

use json_min::{Parser, Value};

const FLAG: &str = "--ensemble-joint-refine";
const CENTER: &str = "4.0,0.0,1.0";
const SIZE: &str = "16,16,16";
const MC_STEPS: usize = 4;
const LOCAL_EVALS: usize = 48;
const EVALS: usize = (1 + MC_STEPS) * LOCAL_EVALS + 1;

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "ferrumdock-joint-{}-{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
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

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

fn bin(args: &[String]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}

fn copy_member(dir: &Scratch, stem: &str, id: &str) {
    let pdbqt = fs::read_to_string(fixture(&format!("{stem}.pdbqt"))).unwrap();
    let fdmol = fs::read_to_string(fixture(&format!("{stem}.fdmol"))).unwrap();
    write_member(dir, id, &pdbqt, &fdmol);
}

fn write_member(dir: &Scratch, id: &str, pdbqt: &str, fdmol: &str) {
    fs::write(dir.path(&format!("{id}.pdbqt")), pdbqt).unwrap();
    let digest = sha256_hex(pdbqt.as_bytes());
    let mut manifest = String::new();
    for line in fdmol.lines() {
        if line.starts_with("pdbqt ") {
            writeln!(manifest, "pdbqt {id}.pdbqt").unwrap();
        } else if line.starts_with("input_sha256 ") {
            writeln!(manifest, "input_sha256 {digest}").unwrap();
        } else {
            writeln!(manifest, "{line}").unwrap();
        }
    }
    fs::write(dir.path(&format!("{id}.fdmol")), manifest).unwrap();
}

fn ensemble(dir: &Scratch, role: &str, id: &str, serials: &[u32], mobile: &[u32]) -> PathBuf {
    let mut text = format!(
        "fdensemble-v1\nrole={role}\nstate_id=synthetic-{role}\nreference={id}\nframe=synthetic-pocket\ncenter={CENTER}\nsize={SIZE}\nmember {id} {id}.fdmol synthetic\n"
    );
    for serial in serials {
        writeln!(text, "atom {id} a{serial} {serial}").unwrap();
    }
    for serial in mobile {
        writeln!(text, "mobile a{serial}").unwrap();
    }
    let path = dir.path(&format!("{role}.fdensemble"));
    fs::write(&path, text).unwrap();
    path
}

fn serials(stem: &str) -> Vec<u32> {
    fs::read_to_string(fixture(&format!("{stem}.pdbqt")))
        .unwrap()
        .lines()
        .filter(|l| l.starts_with("ATOM  ") || l.starts_with("HETATM"))
        .map(|l| l[6..11].trim().parse().unwrap())
        .collect()
}

fn inputs(dir: &Scratch, mobile: &[u32]) -> (PathBuf, PathBuf) {
    copy_member(dir, "mini_receptor", "rec");
    copy_member(dir, "one_torsion_ligand", "lig");
    (
        ensemble(dir, "receptor", "rec", &serials("mini_receptor"), mobile),
        ensemble(dir, "ligand", "lig", &serials("one_torsion_ligand"), &[]),
    )
}

fn args(receptor: &Path, ligand: &Path, out: &Path, extra: &[&str]) -> Vec<String> {
    let mut args: Vec<String> = [
        "dock",
        "--receptor-ensemble",
        receptor.to_str().unwrap(),
        "--ligand-ensemble",
        ligand.to_str().unwrap(),
        "--out-dir",
        out.to_str().unwrap(),
        "--seed",
        "7",
        "--cpu-threads",
        "1",
        "--spacing",
        "0.5",
        "--ensemble-starts",
        "3",
        "--mc-steps",
        &MC_STEPS.to_string(),
        "--local-evals",
        &LOCAL_EVALS.to_string(),
        "--ensemble-max-proposals",
        &(3 * MC_STEPS).to_string(),
        "--ensemble-max-evaluations",
        &(3 * EVALS).to_string(),
    ]
    .map(str::to_owned)
    .to_vec();
    args.extend(extra.iter().map(|s| s.to_string()));
    args
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    let Value::Object(fields) = value else {
        panic!("expected object for {name}");
    };
    fields
        .iter()
        .find_map(|(k, v)| (k == name).then_some(v))
        .unwrap_or_else(|| panic!("missing {name}"))
}

fn num(value: &Value) -> f64 {
    let Value::Number(n) = value else {
        panic!("expected number, got {value:?}")
    };
    *n
}

fn text(value: &Value) -> &str {
    let Value::String(s) = value else {
        panic!("expected string, got {value:?}")
    };
    s
}

fn list(value: &Value) -> &[Value] {
    let Value::Array(a) = value else {
        panic!("expected array")
    };
    a
}

fn report(out: &Path) -> Value {
    let body = fs::read_to_string(out.join("joint-refinement.json")).unwrap();
    Parser::new(&body).parse_document().unwrap()
}

fn rejected(output: &Output, out: &Path, needle: &str) {
    assert_eq!(output.status.code(), Some(2), "{}", stderr(output));
    assert!(stderr(output).contains(needle), "{}", stderr(output));
    assert!(!out.exists(), "usage failures must not allocate output");
}

#[test]
fn joint_refinement_is_off_by_default_and_never_changes_rigid_output() {
    let dir = Scratch::new();
    let (receptor, ligand) = inputs(&dir, &[107, 108]);
    let plain = dir.path("plain");
    let output = bin(&args(&receptor, &ligand, &plain, &[]));
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    assert!(!plain.join("joint-refinement.json").exists());

    let joint = dir.path("joint");
    let output = bin(&args(&receptor, &ligand, &joint, &[FLAG]));
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    assert!(joint.join("joint-refinement.json").exists());
    let normalize = |dir: &Path| {
        fs::read_to_string(dir.join("manifest.json"))
            .unwrap()
            .replace(dir.to_str().unwrap(), "<out>")
    };
    assert_eq!(normalize(&plain), normalize(&joint));
}

#[test]
fn joint_refinement_lowers_the_joint_objective_within_budget() {
    let dir = Scratch::new();
    let (receptor, ligand) = inputs(&dir, &[107, 108]);
    let out = dir.path("run");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let report = report(&out);
    assert_eq!(text(field(&report, "precision")), "fp64");
    assert_eq!(text(field(&report, "backend")), "cpu");
    let rows = list(field(&report, "candidates"));
    assert!(!rows.is_empty());
    let cap = num(field(&report, "max_evaluations_per_candidate"));
    let (mut spent, mut oracle) = (0.0, 0.0);
    let mut improved = false;
    for row in rows {
        assert_eq!(text(field(row, "status")), "refined", "{row:?}");
        let (pre, post) = (field(row, "pre"), field(row, "post"));
        for terms in [pre, post] {
            let parts: f64 = [
                "ligand_fixed_inter",
                "ligand_mobile_inter",
                "ligand_intra",
                "ligand_box_penalty",
                "sidechain_strain",
                "sidechain_rotamer_prior",
            ]
            .iter()
            .map(|name| num(field(terms, name)))
            .sum();
            assert!((parts - num(field(terms, "total"))).abs() < 1e-9);
        }
        assert!(num(field(post, "total")) <= num(field(pre, "total")) + 1e-9);
        improved |= num(field(post, "total")) < num(field(pre, "total")) - 1e-9;
        // The refined pre-state reproduces the rigid direct energy: fixed
        // and mobile receptor pairs partition it without double counting.
        assert!(
            num(field(row, "pre_pairwise_minus_rigid_direct")).abs() < 1e-6,
            "{row:?}"
        );
        let used = num(field(row, "optimizer_evaluations"));
        assert!(used >= 1.0 && used <= cap, "{used}");
        spent += used;
        // One pre- and one post-optimization oracle evaluation, never
        // counted as optimizer work.
        assert_eq!(num(field(row, "oracle_evaluations")), 2.0);
        oracle += 2.0;
        let chi = num(field(row, "chi_after_radians"));
        assert!(chi.abs() <= std::f64::consts::PI);
        // Legacy fields stay XS-only (OG, prepared index 6); the group also
        // carries the retained polar HG (7, no XS site).
        let moved: Vec<f64> = list(field(row, "mobile_prepared_atom_indices"))
            .iter()
            .map(num)
            .collect();
        assert_eq!(moved, [6.0]);
        assert_eq!(list(field(row, "mobile_coords_angstrom")).len(), 1);
        let group_indices: Vec<f64> = list(field(
            &list(field(row, "sidechain_groups"))[0],
            "mobile_prepared_atom_indices",
        ))
        .iter()
        .map(num)
        .collect();
        assert_eq!(group_indices, [6.0, 7.0]);
        assert_eq!(group_coords(row, 0).len(), 2);
        assert_legacy_projection(row);
    }
    assert!(improved, "no candidate improved the joint objective");
    assert_eq!(num(field(&report, "optimizer_evaluations")), spent);
    assert_eq!(num(field(&report, "oracle_evaluations")), oracle);
    // Refinement reports coordinates only; the published receptor is the input.
    assert_eq!(
        fs::read(out.join("receptor-0001").join("rec.pdbqt")).unwrap(),
        fs::read(dir.path("rec.pdbqt")).unwrap()
    );
}

#[test]
fn joint_refinement_fails_closed_before_allocating_output() {
    let dir = Scratch::new();
    let (receptor, ligand) = inputs(&dir, &[107, 108]);
    let out = dir.path("cuda");
    let output = bin(&args(
        &receptor,
        &ligand,
        &out,
        &[FLAG, "--backend", "cuda"],
    ));
    rejected(&output, &out, "requires --backend cpu");

    // Unsupported non-ensemble use.
    let out = dir.path("solo");
    let output = bin(&[
        "dock".into(),
        FLAG.into(),
        "--receptor".into(),
        fixture("mini_receptor.fdmol").to_str().unwrap().into(),
        "--ligand".into(),
        fixture("one_torsion_ligand.fdmol").to_str().unwrap().into(),
        "--out-dir".into(),
        out.to_str().unwrap().into(),
    ]);
    rejected(&output, &out, "ensemble");
    let out = dir.path("screen");
    let output = bin(&[
        "screen".into(),
        FLAG.into(),
        "--out-dir".into(),
        out.to_str().unwrap().into(),
    ]);
    assert_eq!(output.status.code(), Some(2), "{}", stderr(&output));
    assert!(!out.exists());

    // No declared mobile atoms.
    let (receptor, ligand) = inputs(&dir, &[]);
    let out = dir.path("none");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    rejected(&output, &out, "no mobile side-chain atoms");
}

/// Extra single-chi residue appended to the synthetic receptor: backbone
/// N/CA/C/O, CB and an optional gamma atom, positioned relative to `ca`.
struct Residue {
    name: &'static str,
    seq: u32,
    first_serial: u32,
    ca: [f64; 3],
    gamma: Option<(&'static str, &'static str)>,
    /// A second atom with the gamma name: ambiguous chi path membership.
    duplicate_gamma: bool,
}

const RELATIVE: [(&str, &str, [f64; 3]); 5] = [
    ("N", "N", [-1.1, 0.6, -0.6]),
    ("CA", "C", [0.0, 0.0, 0.0]),
    ("C", "C", [1.2, 0.9, 0.2]),
    ("O", "OA", [1.3, 2.0, -0.3]),
    ("CB", "C", [0.2, -1.0, 1.2]),
];

impl Residue {
    fn atoms(&self) -> Vec<(u32, String, String, [f64; 3])> {
        let at = |rel: [f64; 3]| [0, 1, 2].map(|k| self.ca[k] + rel[k]);
        let mut atoms: Vec<_> = RELATIVE
            .iter()
            .map(|&(n, t, rel)| (n.to_owned(), t.to_owned(), at(rel)))
            .collect();
        if let Some((name, ty)) = self.gamma {
            atoms.push((name.into(), ty.into(), at([1.8, -1.1, 2.1])));
            if self.duplicate_gamma {
                atoms.push((name.into(), ty.into(), at([-1.8, -1.1, 2.1])));
            }
        }
        (self.first_serial..)
            .zip(atoms)
            .map(|(serial, (n, t, xyz))| (serial, n, t, xyz))
            .collect()
    }

    fn pdbqt(&self) -> String {
        let mut text = String::from("TER\n");
        for (serial, name, ty, [x, y, z]) in self.atoms() {
            writeln!(
                text,
                "ATOM  {serial:>5}  {name:<3} {res:>3} A{seq:>4}    {x:8.3}{y:8.3}{z:8.3}  1.00  0.00     0.000 {ty:<2}",
                res = self.name,
                seq = self.seq
            )
            .unwrap();
        }
        text
    }

    fn bonds(&self) -> String {
        let s = self.first_serial;
        let mut bonds = vec![(s, s + 1, "single"), (s + 1, s + 2, "single")];
        bonds.extend([(s + 2, s + 3, "double"), (s + 1, s + 4, "single")]);
        if self.gamma.is_some() {
            bonds.push((s + 4, s + 5, "single"));
        }
        let mut text = String::new();
        for (a, b, order) in bonds {
            writeln!(text, "bond {a} {b} {order} aromatic=false rotatable=false").unwrap();
        }
        text
    }

    fn serial(&self, name: &str) -> u32 {
        self.atoms().iter().find(|a| a.1 == name).unwrap().0
    }

    fn position(&self, name: &str) -> [f64; 3] {
        self.atoms().iter().find(|a| a.1 == name).unwrap().3
    }
}

fn cys(seq: u32, first_serial: u32, ca: [f64; 3]) -> Residue {
    Residue {
        name: "CYS",
        seq,
        first_serial,
        ca,
        gamma: Some(("SG", "SA")),
        duplicate_gamma: false,
    }
}

/// The mini receptor plus `extra` residues; `mobile` lists canonical serials.
fn extended_inputs(dir: &Scratch, extra: &[Residue], mobile: &[u32]) -> (PathBuf, PathBuf) {
    let parts: Vec<_> = extra.iter().map(|r| (r.pdbqt(), r.bonds())).collect();
    extended_raw(dir, &parts, mobile, |pdbqt| pdbqt)
}

/// As [`extended_inputs`] for pre-rendered (PDBQT, bond lines) residues;
/// `edit` may alter the combined PDBQT, for example to move the zinc.
fn extended_raw(
    dir: &Scratch,
    extra: &[(String, String)],
    mobile: &[u32],
    edit: impl Fn(String) -> String,
) -> (PathBuf, PathBuf) {
    let mut pdbqt = fs::read_to_string(fixture("mini_receptor.pdbqt")).unwrap();
    let mut fdmol = fs::read_to_string(fixture("mini_receptor.fdmol")).unwrap();
    for (atoms, bonds) in extra {
        pdbqt.push_str(atoms);
        fdmol.push_str(bonds);
    }
    let pdbqt = edit(pdbqt);
    write_member(dir, "rec", &pdbqt, &fdmol);
    copy_member(dir, "one_torsion_ligand", "lig");
    let all: Vec<u32> = pdbqt
        .lines()
        .filter(|l| l.starts_with("ATOM  ") || l.starts_with("HETATM"))
        .map(|l| l[6..11].trim().parse().unwrap())
        .collect();
    (
        ensemble(dir, "receptor", "rec", &all, mobile),
        ensemble(dir, "ligand", "lig", &serials("one_torsion_ligand"), &[]),
    )
}

fn distance(a: &Value, b: [f64; 3]) -> f64 {
    let p: Vec<f64> = list(a).iter().map(num).collect();
    ((p[0] - b[0]).powi(2) + (p[1] - b[1]).powi(2) + (p[2] - b[2]).powi(2)).sqrt()
}

#[test]
fn single_mobile_residue_reports_one_group_matching_the_legacy_fields() {
    let dir = Scratch::new();
    let (receptor, ligand) = inputs(&dir, &[107, 108]);
    let out = dir.path("run");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let report = report(&out);
    assert!(text(field(&report, "scope")).contains("one single-chi receptor side chain"));
    for row in list(field(&report, "candidates")) {
        let groups = list(field(row, "sidechain_groups"));
        assert_eq!(groups.len(), 1);
        for key in ["chi_before_radians", "chi_after_radians"] {
            assert!(same(field(&groups[0], key), field(row, key)));
        }
        assert_legacy_projection(row);
        assert_eq!(
            text(field(&groups[0], "residue")),
            text(field(row, "residue"))
        );
    }
}

#[test]
fn two_mobile_residues_refine_in_residue_identity_order() {
    let dir = Scratch::new();
    // CYS 0 follows SER 1 in residue identity but sits after it in the file,
    // so group order differs from prepared atom order.
    let cys0 = cys(0, 301, [2.0, 4.0, 1.0]);
    let sg = cys0.serial("SG");
    let (receptor, ligand) = extended_inputs(&dir, &[cys0], &[107, 108, sg]);
    let out = dir.path("run");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let report = report(&out);
    assert!(text(field(&report, "scope")).contains("two independent single-chi"));
    let cap = num(field(&report, "max_evaluations_per_candidate"));
    let rows = list(field(&report, "candidates"));
    assert!(!rows.is_empty());
    let (mut spent, mut oracle) = (0.0, 0.0);
    let mut improved = false;
    // Prepared indices: the mini receptor has 12 atoms; CYS follows, SG last.
    let cys_cb = cys(0, 301, [2.0, 4.0, 1.0]).position("CB");
    let ser_cb = [1.98, -0.76, 1.22];
    let ser_og = [3.4, -0.78, 1.22];
    let cys_sg = cys(0, 301, [2.0, 4.0, 1.0]).position("SG");
    for row in rows {
        assert_eq!(text(field(row, "status")), "refined", "{row:?}");
        let groups = list(field(row, "sidechain_groups"));
        assert_eq!(groups.len(), 2);
        assert_eq!(text(field(&groups[0], "residue")), "CYS");
        assert_eq!(text(field(&groups[1], "residue")), "SER");
        assert!(text(field(&groups[0], "residue_label")).starts_with("CYS A   0"));
        assert!(text(field(&groups[1], "residue_label")).starts_with("SER A   1"));
        let indices = |g: &Value| -> Vec<f64> {
            list(field(g, "mobile_prepared_atom_indices"))
                .iter()
                .map(num)
                .collect()
        };
        assert_eq!(indices(&groups[0]), [17.0]);
        assert_eq!(indices(&groups[1]), [6.0, 7.0]);
        // Legacy fields keep the first group's meaning.
        assert_eq!(text(field(row, "residue")), "CYS");
        assert_legacy_projection(row);
        assert!(same(
            field(row, "chi_after_radians"),
            field(&groups[0], "chi_after_radians")
        ));
        // The reported coordinates are the chi-rotated atoms: the rigid
        // CB-gamma bond is kept and the gamma atom is the one at the index.

        assert!((distance(&group_coords(row, 0)[0], cys_cb) - dist(cys_cb, cys_sg)).abs() < 1e-6);
        assert!((distance(&group_coords(row, 1)[0], ser_cb) - dist(ser_cb, ser_og)).abs() < 1e-6);
        for (k, g) in groups.iter().enumerate() {
            assert_eq!(group_coords(row, k).len(), indices(g).len(), "{row:?}");
            assert!(num(field(g, "chi_after_radians")).abs() <= std::f64::consts::PI);
        }
        let (pre, post) = (field(row, "pre"), field(row, "post"));
        assert!(num(field(post, "total")) <= num(field(pre, "total")) + 1e-9);
        improved |= num(field(post, "total")) < num(field(pre, "total")) - 1e-9;
        assert!(
            num(field(row, "pre_pairwise_minus_rigid_direct")).abs() < 1e-6,
            "{row:?}"
        );
        let used = num(field(row, "optimizer_evaluations"));
        assert!(used >= 1.0 && used <= cap, "{used}");
        spent += used;
        assert_eq!(num(field(row, "oracle_evaluations")), 2.0);
        oracle += 2.0;
    }
    assert!(improved, "no candidate improved the joint objective");
    assert_eq!(num(field(&report, "optimizer_evaluations")), spent);
    assert_eq!(num(field(&report, "oracle_evaluations")), oracle);
}

/// Mobile atom coordinates of group `k`, parallel to `sidechain_groups`.
fn group_coords(row: &Value, k: usize) -> &[Value] {
    list(&list(field(row, "sidechain_group_coords_angstrom"))[k])
}

/// The legacy `mobile_*` fields are the XS-site subset of the first group's
/// full arrays: each legacy index appears in the group in order, with
/// bit-identical coordinates, and anything omitted is a non-XS atom.
fn assert_legacy_projection(row: &Value) {
    let group = &list(field(row, "sidechain_groups"))[0];
    let full: Vec<f64> = list(field(group, "mobile_prepared_atom_indices"))
        .iter()
        .map(num)
        .collect();
    let legacy: Vec<f64> = list(field(row, "mobile_prepared_atom_indices"))
        .iter()
        .map(num)
        .collect();
    let legacy_coords = list(field(row, "mobile_coords_angstrom"));
    assert!(!legacy.is_empty() && legacy.len() <= full.len(), "{row:?}");
    assert_eq!(legacy_coords.len(), legacy.len(), "{row:?}");
    assert_eq!(group_coords(row, 0).len(), full.len(), "{row:?}");
    let mut at = 0;
    for (index, coord) in legacy.iter().zip(legacy_coords) {
        at += full[at..]
            .iter()
            .position(|f| f == index)
            .unwrap_or_else(|| panic!("legacy index {index} not in group: {row:?}"));
        assert!(same(coord, &group_coords(row, 0)[at]), "{row:?}");
        at += 1;
    }
}

fn same(a: &Value, b: &Value) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[test]
fn unsupported_mobile_residue_sets_fail_closed_before_allocating_output() {
    // Three supported residues exceed the two-group limit.
    let dir = Scratch::new();
    let (a, b) = (cys(0, 301, [2.0, 4.0, 1.0]), cys(9, 311, [3.0, -4.5, 2.0]));
    let mobile = [107, 108, a.serial("SG"), b.serial("SG")];
    let (receptor, ligand) = extended_inputs(&dir, &[a, b], &mobile);
    let out = dir.path("three");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    rejected(&output, &out, "at most 2 mobile side chains, found 3");

    // A second mobile residue without a supported single-chi table.
    let dir = Scratch::new();
    let ala = Residue {
        name: "ALA",
        seq: 5,
        first_serial: 301,
        ca: [2.0, 4.0, 1.0],
        gamma: None,
        duplicate_gamma: false,
    };
    let cb = ala.serial("CB");
    let (receptor, ligand) = extended_inputs(&dir, &[ala], &[107, 108, cb]);
    let out = dir.path("ala");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    rejected(&output, &out, "single-chi SER, CYS, THR and VAL, not ALA");

    // Duplicate gamma atom name: the chi path membership is ambiguous.
    let dir = Scratch::new();
    let mut dup = cys(0, 301, [2.0, 4.0, 1.0]);
    dup.duplicate_gamma = true;
    let sg = dup.serial("SG");
    let (receptor, ligand) = extended_inputs(&dir, &[dup], &[107, 108, sg]);
    let out = dir.path("dup");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    rejected(&output, &out, "duplicate-atom-name SG");
}

/// A hand-built residue with explicit atoms and bonds, used for branched
/// THR/VAL side chains. Gamma atoms are placed with tetrahedral internal
/// coordinates from the backbone N-CA-CB frame.
struct Side {
    name: &'static str,
    seq: u32,
    first_serial: u32,
    atoms: Vec<(&'static str, &'static str, [f64; 3])>,
    bonds: Vec<(&'static str, &'static str, &'static str)>,
}

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: V3) -> V3 {
    scale(a, 1.0 / dot(a, a).sqrt())
}

/// Natural-extension placement: bond `len` from `c`, `angle` degrees at `c`
/// from `b`, and `dihedral` degrees about `b`-`c` relative to `a`.
fn place(a: V3, b: V3, c: V3, len: f64, angle: f64, dihedral: f64) -> V3 {
    let bc = unit(sub(c, b));
    let n = unit(cross(sub(b, a), bc));
    let m = cross(n, bc);
    let (angle, dihedral) = (angle.to_radians(), dihedral.to_radians());
    let local = [
        -len * angle.cos(),
        len * angle.sin() * dihedral.cos(),
        len * angle.sin() * dihedral.sin(),
    ];
    add(
        c,
        add(
            scale(bc, local[0]),
            add(scale(m, local[1]), scale(n, local[2])),
        ),
    )
}

impl Side {
    /// `gamma` lists (name, type, parent, bond length, dihedral about N-CA-CB)
    /// for heavy gamma atoms; `hydrogens` lists (name, parent, grandparent,
    /// great-grandparent) retained polar hydrogens placed at 0.96 Å, 109.5°, 180°.
    fn new(
        name: &'static str,
        seq: u32,
        first_serial: u32,
        ca: V3,
        gamma: &[(&'static str, &'static str, f64, f64)],
        hydrogens: &[(&'static str, &'static str)],
    ) -> Self {
        let mut atoms: Vec<(&'static str, &'static str, V3)> = RELATIVE
            .iter()
            .map(|&(n, t, rel)| (n, t, add(ca, rel)))
            .collect();
        let find = |atoms: &[(&'static str, &'static str, V3)], n: &str| {
            atoms.iter().find(|a| a.0 == n).unwrap().2
        };
        let (n, ca_pos, cb) = (find(&atoms, "N"), find(&atoms, "CA"), find(&atoms, "CB"));
        let mut bonds = vec![
            ("N", "CA", "single"),
            ("CA", "C", "single"),
            ("C", "O", "double"),
            ("CA", "CB", "single"),
        ];
        for &(g, ty, len, dihedral) in gamma {
            atoms.push((g, ty, place(n, ca_pos, cb, len, 109.5, dihedral)));
            bonds.push(("CB", g, "single"));
        }
        for &(h, parent) in hydrogens {
            let p = find(&atoms, parent);
            atoms.push((h, "HD", place(ca_pos, cb, p, 0.96, 109.5, 180.0)));
            bonds.push((parent, h, "single"));
        }
        Self {
            name,
            seq,
            first_serial,
            atoms,
            bonds,
        }
    }

    fn serial(&self, name: &str) -> u32 {
        self.first_serial + self.atoms.iter().position(|a| a.0 == name).unwrap() as u32
    }

    fn render(&self) -> (String, String) {
        let mut text = String::from("TER\n");
        for (k, (name, ty, [x, y, z])) in self.atoms.iter().enumerate() {
            writeln!(
                text,
                "ATOM  {:>5}  {name:<3} {res:>3} A{seq:>4}    {x:8.3}{y:8.3}{z:8.3}  1.00  0.00     0.000 {ty:<2}",
                self.first_serial + k as u32,
                res = self.name,
                seq = self.seq
            )
            .unwrap();
        }
        let mut bonds = String::new();
        for (a, b, order) in &self.bonds {
            writeln!(
                bonds,
                "bond {} {} {order} aromatic=false rotatable=false",
                self.serial(a),
                self.serial(b)
            )
            .unwrap();
        }
        (text, bonds)
    }
}

fn thr(seq: u32, first_serial: u32, ca: V3) -> Side {
    Side::new(
        "THR",
        seq,
        first_serial,
        ca,
        &[("OG1", "OA", 1.43, -60.0), ("CG2", "C", 1.52, 60.0)],
        &[("HG1", "OG1")],
    )
}

fn val(seq: u32, first_serial: u32, ca: V3, with_cg2: bool) -> Side {
    let mut gamma = vec![("CG1", "C", 1.52, -60.0)];
    if with_cg2 {
        gamma.push(("CG2", "C", 1.52, 60.0));
    }
    Side::new("VAL", seq, first_serial, ca, &gamma, &[])
}

/// Prepared atoms in file order: (atom name, coordinates).
fn prepared_atoms(pdbqt: &str) -> Vec<(String, V3)> {
    pdbqt
        .lines()
        .filter(|l| l.starts_with("ATOM  ") || l.starts_with("HETATM"))
        .map(|l| {
            let c = |a: usize| l[a..a + 8].trim().parse::<f64>().unwrap();
            (l[12..16].trim().to_owned(), [c(30), c(38), c(46)])
        })
        .collect()
}

fn rotate_about(p: V3, pivot: V3, axis: V3, angle: f64) -> V3 {
    let r = sub(p, pivot);
    let (sin, cos) = angle.sin_cos();
    add(
        pivot,
        add(
            add(scale(r, cos), scale(cross(axis, r), sin)),
            scale(axis, dot(axis, r) * (1.0 - cos)),
        ),
    )
}

fn wrap(angle: f64) -> f64 {
    (angle + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}

/// Checks that group `k` of `row` reports exactly `expected` prepared indices
/// whose coordinates equal the input rotated rigidly about CA->CB by the
/// reported chi change. Returns (chi change, largest displacement).
fn check_rotation(
    row: &Value,
    k: usize,
    input: &[(String, V3)],
    ca: usize,
    cb: usize,
    expected: &[usize],
) -> (f64, f64) {
    let group = &list(field(row, "sidechain_groups"))[k];
    let indices: Vec<usize> = list(field(group, "mobile_prepared_atom_indices"))
        .iter()
        .map(|v| num(v) as usize)
        .collect();
    assert_eq!(indices, expected, "{row:?}");
    // One coordinate row per accepted index: no missing or extra hydrogen rows.
    assert_eq!(group_coords(row, k).len(), indices.len(), "{row:?}");
    let delta =
        wrap(num(field(group, "chi_after_radians")) - num(field(group, "chi_before_radians")));
    let axis = unit(sub(input[cb].1, input[ca].1));
    let mut largest = 0.0_f64;
    for (&i, got) in indices.iter().zip(group_coords(row, k)) {
        let want = rotate_about(input[i].1, input[cb].1, axis, delta);
        assert!(
            distance(got, want) < 1e-6,
            "atom {} ({}) off the CA-CB rotation by {}",
            i,
            input[i].0,
            distance(got, want)
        );
        largest = largest.max(dist(want, input[i].1));
    }
    (delta, largest)
}

#[test]
fn branched_thr_and_ser_follow_the_exact_ca_cb_rotation_including_hydrogens() {
    let dir = Scratch::new();
    let t = thr(0, 301, [2.0, 4.0, 1.0]);
    let mobile = [107, 108, t.serial("OG1"), t.serial("CG2"), t.serial("HG1")];
    let (rendered, bonds) = t.render();
    let (receptor, ligand) = extended_raw(&dir, &[(rendered, bonds)], &mobile, |p| p);
    let out = dir.path("run");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let input = prepared_atoms(&fs::read_to_string(dir.path("rec.pdbqt")).unwrap());
    let index = |n: &str, from: usize| from + input[from..].iter().position(|a| a.0 == n).unwrap();
    let (thr_ca, thr_cb) = (index("CA", 12), index("CB", 12));
    let thr_moved = [index("OG1", 12), index("CG2", 12), index("HG1", 12)];
    let report = report(&out);
    assert!(text(field(&report, "scope")).contains("two independent single-chi"));
    let (mut thr_moves, mut ser_moves, mut both_in_one_row) = (false, false, false);
    for row in list(field(&report, "candidates")) {
        assert_eq!(text(field(row, "status")), "refined", "{row:?}");
        let groups = list(field(row, "sidechain_groups"));
        assert_eq!(text(field(&groups[0], "residue")), "THR");
        assert_eq!(text(field(&groups[1], "residue")), "SER");
        let legacy_indices: Vec<usize> = list(field(row, "mobile_prepared_atom_indices"))
            .iter()
            .map(|v| num(v) as usize)
            .collect();
        assert_eq!(legacy_indices, thr_moved[..2], "{row:?}");
        assert_legacy_projection(row);
        let (thr_delta, thr_shift) = check_rotation(row, 0, &input, thr_ca, thr_cb, &thr_moved);
        let (ser_delta, ser_shift) = check_rotation(row, 1, &input, 2, 5, &[6, 7]);
        let (thr_row, ser_row) = (
            thr_delta.abs() > 1e-3 && thr_shift > 1e-3,
            ser_delta.abs() > 1e-3 && ser_shift > 1e-3,
        );
        thr_moves |= thr_row;
        ser_moves |= ser_row;
        both_in_one_row |= thr_row && ser_row;
    }
    assert!(both_in_one_row, "no single accepted row moved both groups");
    assert_eq!(thr_moved.len(), 3, "OG1, CG2 and the retained HG1");
    assert!(thr_moves, "THR chi and positions never changed");
    assert!(ser_moves, "SER chi and positions never changed");
}

#[test]
fn incomplete_ambiguous_and_metal_adjacent_groups_fail_closed() {
    // Branched VAL without its CG2: the heavy graph is incomplete.
    let dir = Scratch::new();
    let v = val(0, 301, [2.0, 4.0, 1.0], false);
    let (rendered, bonds) = v.render();
    let (receptor, ligand) = extended_raw(
        &dir,
        &[(rendered, bonds)],
        &[107, 108, v.serial("CG1")],
        |p| p,
    );
    let out = dir.path("val");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    rejected(&output, &out, "missing-heavy-atom CG2");

    // THR with its retained HG1 left out of the declared mobile atoms.
    let dir = Scratch::new();
    let t = thr(0, 301, [2.0, 4.0, 1.0]);
    let (rendered, bonds) = t.render();
    let mobile = [107, 108, t.serial("OG1"), t.serial("CG2")];
    let (receptor, ligand) = extended_raw(&dir, &[(rendered, bonds)], &mobile, |p| p);
    let out = dir.path("no-h");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    rejected(&output, &out, "omit moved atom");

    // THR 1 shares chain, number and insertion with SER 1: ambiguous identity.
    let dir = Scratch::new();
    let t = thr(1, 301, [2.0, 4.0, 1.0]);
    let (rendered, bonds) = t.render();
    let mobile = [107, 108, t.serial("OG1"), t.serial("CG2"), t.serial("HG1")];
    let (receptor, ligand) = extended_raw(&dir, &[(rendered, bonds)], &mobile, |p| p);
    let out = dir.path("ambiguous");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    rejected(&output, &out, "ambiguous-residue-identity");

    // Measured hazard: the fixture zinc moved to 2.28 Å from SER OG (index 6).
    let dir = Scratch::new();
    let (receptor, ligand) = inputs(&dir, &[107, 108]);
    let hazard = |p: String| {
        p.replace(
            "       9.900   1.500   0.000",
            "       3.400   1.500   1.220",
        )
    };
    let pdbqt = hazard(fs::read_to_string(fixture("mini_receptor.pdbqt")).unwrap());
    let atoms = prepared_atoms(&pdbqt);
    let (og, zn) = (&atoms[6], atoms.last().unwrap());
    assert!(dist(og.1, zn.1) < 3.0, "{} {}", og.0, zn.0);
    let fdmol = fs::read_to_string(fixture("mini_receptor.fdmol")).unwrap();
    write_member(&dir, "rec", &pdbqt, &fdmol);
    let out = dir.path("metal");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    rejected(&output, &out, "metal-proximity atom=107 metal=200");
}

#[test]
fn declared_cb_axis_atom_is_accepted_and_stays_fixed() {
    let dir = Scratch::new();
    let (receptor, ligand) = inputs(&dir, &[106, 107, 108]);
    let out = dir.path("run");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    for row in list(field(&report(&out), "candidates")) {
        assert_eq!(text(field(row, "status")), "refined", "{row:?}");
        let moved: Vec<f64> = list(field(row, "mobile_prepared_atom_indices"))
            .iter()
            .map(num)
            .collect();
        assert_eq!(moved, [6.0]);
        assert_legacy_projection(row);
    }
}

#[test]
fn non_single_bond_on_the_mobile_side_chain_fails_closed() {
    // Complete adjacency with CB-CG2 declared double: the shared template edge
    // set ignores order, so only the joint bond-order check can reject it.
    let dir = Scratch::new();
    let t = thr(0, 301, [2.0, 4.0, 1.0]);
    let (rendered, bonds) = t.render();
    let single = format!("bond {} {} single", t.serial("CB"), t.serial("CG2"));
    assert!(bonds.contains(&single));
    let bonds = bonds.replace(&single, &single.replace("single", "double"));
    let mobile = [107, 108, t.serial("OG1"), t.serial("CG2"), t.serial("HG1")];
    let (receptor, ligand) = extended_raw(&dir, &[(rendered, bonds)], &mobile, |p| p);
    let out = dir.path("double");
    let output = bin(&args(&receptor, &ligand, &out, &[FLAG]));
    rejected(&output, &out, "not a saturated single bond");
}
