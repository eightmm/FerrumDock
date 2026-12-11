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
    fs::write(dir.path(&format!("{id}.pdbqt")), &pdbqt).unwrap();
    let digest = sha256_hex(pdbqt.as_bytes());
    let mut manifest = String::new();
    for line in fs::read_to_string(fixture(&format!("{stem}.fdmol")))
        .unwrap()
        .lines()
    {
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
        // Only OG (prepared index 6) moves; HG has no XS site.
        assert_eq!(list(field(row, "mobile_prepared_atom_indices")).len(), 1);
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
