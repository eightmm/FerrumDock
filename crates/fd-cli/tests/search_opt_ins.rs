//! Opt-in CPU search features on `dock` (WS18 restraints, WS19 Halton starts,
//! WS10 diagonal preconditioning): validation, provenance and behavior on 3ptb.
//! The resident replay comparison requires a physical CUDA device.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Output;
use std::sync::LazyLock;

use fd_chem::sha256_hex;

#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

mod support;
use support::run as bin;

fn fixture(name: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes/3ptb")
        .join(name)
        .to_string_lossy()
        .into_owned()
}

/// Fast 3ptb CPU dock with seed 11 and extra flags; returns the process output.
fn dock(out: &Path, extra: &[&str]) -> Output {
    dock_seeded(out, &[&["--seed", "11"], extra].concat())
}

/// Fast 3ptb CPU dock whose seeding flags lead `tail`.
fn dock_seeded(out: &Path, tail: &[&str]) -> Output {
    let (receptor, ligand, boxj) = (
        fixture("receptor.fdmol"),
        fixture("ligand.fdmol"),
        fixture("box.json"),
    );
    let mut args = vec![
        "dock",
        "--receptor",
        &receptor,
        "--ligand",
        &ligand,
        "--box-json",
        &boxj,
        "--out-dir",
        out.to_str().unwrap(),
        "--overwrite",
        "--exhaustiveness",
        "4",
        "--mc-steps",
        "40",
    ];
    args.extend_from_slice(tail);
    bin(&args)
}

/// Default-flag run, docked once per test process and only read afterwards.
/// Its output bytes are captured before its private directory is removed.
static BASE: LazyLock<std::collections::BTreeMap<&str, Vec<u8>>> = LazyLock::new(|| {
    let scratch = Scratch::new("ferrumdock-optin-shared-base");
    let out = scratch.0.join("run");
    let output = dock(&out, &[]);
    support::assert_success(&output);
    ["manifest.json", "scores.tsv", "poses.pdbqt", "poses.sdf"]
        .map(|name| (name, fs::read(out.join(name)).unwrap()))
        .into()
});

fn utf8(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes).unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Requires a usage error (exit 2) whose stderr names `needle`.
fn assert_usage_error(output: &Output, needle: &str, context: &str) {
    let err = stderr(output);
    assert_eq!(output.status.code(), Some(2), "{context}: {err}");
    assert!(err.contains(needle), "{context}: {err}");
}

fn manifest(dir: &Path) -> String {
    fs::read_to_string(dir.join("manifest.json")).unwrap()
}

fn json_string(text: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\": \"");
    let start = text.find(&needle)? + needle.len();
    Some(text[start..start + text[start..].find('"')?].to_owned())
}

fn assert_finite_scores(dir: &Path) {
    assert_finite_rows(&fs::read_to_string(dir.join("scores.tsv")).unwrap());
}

fn assert_finite_rows(scores: &str) {
    let rows: Vec<&str> = scores.lines().skip(1).collect();
    assert!(!rows.is_empty());
    for row in rows {
        for field in row.split('\t').skip(1) {
            if let Ok(v) = field.parse::<f64>() {
                assert!(v.is_finite(), "{row}");
            }
        }
    }
}

/// Coordinates of PDBQT atom `serial` in the first MODEL.
fn first_model_atom(poses: &str, serial: u32) -> [f64; 3] {
    for line in poses.lines() {
        if line.starts_with("ENDMDL") {
            break;
        }
        if (line.starts_with("ATOM") || line.starts_with("HETATM"))
            && line[6..11].trim().parse::<u32>() == Ok(serial)
        {
            let c = |a: usize, b: usize| line[a..b].trim().parse::<f64>().unwrap();
            return [c(30, 38), c(38, 46), c(46, 54)];
        }
    }
    panic!("serial {serial} not in the first model");
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn tsv_rows(dir: &Path) -> Vec<std::collections::BTreeMap<String, String>> {
    support::tsv(dir.join("scores.tsv"))
}

fn column(row: &std::collections::BTreeMap<String, String>, key: &str) -> f64 {
    row[key].parse().unwrap()
}

fn write_restraints(dir: &Path, name: &str, text: &str) -> String {
    let path = dir.join(name);
    fs::write(&path, text).unwrap();
    path.to_string_lossy().into_owned()
}

// Ligand atom 1 sits at (-2.193, 13.627, 15.496) in the crystal pose; the
// target is 6 A away along +x, well outside where Vina places it.
const FAR_RESTRAINT: &str = r#"{"schema":"fd-restraints-v1","restraints":[
  {"ligand_serial":1,"point":[3.807,13.627,15.496],
   "lower_angstrom":0.0,"upper_angstrom":0.5,"force_constant":50.0}]}"#;
const FAR_TARGET: [f64; 3] = [3.807, 13.627, 15.496];

#[test]
fn defaults_leave_the_manifest_free_of_opt_in_keys() {
    let text = utf8(&BASE["manifest.json"]);
    for key in [
        "restraint_count",
        "restraints_sha256",
        "init_sampler",
        "precondition",
    ] {
        assert!(!text.contains(key), "default manifest must not carry {key}");
    }
    assert_finite_rows(utf8(&BASE["scores.tsv"]));
}

#[test]
fn incompatible_combinations_are_usage_errors_before_any_work() {
    let scratch = Scratch::new("ferrumdock-optin-reject");
    let dir = &scratch.0;
    let valid = write_restraints(dir, "ok.json", FAR_RESTRAINT);
    let cases: Vec<(Vec<&str>, &str)> = vec![
        (
            vec!["--backend", "cuda", "--restraints-json", &valid],
            "--restraints-json",
        ),
        (
            vec![
                "--backend",
                "cuda",
                "--init-sampler",
                "halton",
                "--search-strategy",
                "lga",
            ],
            "--init-sampler",
        ),
        (
            vec!["--backend", "cuda", "--precondition", "diagonal"],
            "--precondition",
        ),
        (
            vec!["--precondition", "diagonal", "--optimizer", "opt02"],
            "opt00 or opt01",
        ),
        (
            vec!["--precondition", "diagonal", "--optimizer", "opt03"],
            "opt00 or opt01",
        ),
        (
            vec!["--init-sampler", "sobol"],
            "unsupported --init-sampler",
        ),
        (vec!["--precondition", "full"], "unsupported --precondition"),
        (
            vec!["--restraints-json", "/nonexistent/restraints.json"],
            "cannot read",
        ),
    ];
    for (n, (extra, needle)) in cases.iter().enumerate() {
        let output = dock(&dir.join(format!("case{n}")), extra);
        assert_usage_error(&output, needle, &format!("{extra:?}"));
        assert!(
            !dir.join(format!("case{n}")).join("manifest.json").exists(),
            "{extra:?} wrote a manifest"
        );
    }
}

#[test]
fn malformed_and_unresolvable_restraint_files_are_usage_errors() {
    let scratch = Scratch::new("ferrumdock-optin-badfile");
    let dir = &scratch.0;
    let bad = [
        (
            r#"{"schema":"fd-restraints-v1","restraints":[],"extra":1}"#,
            "unknown key",
        ),
        (
            r#"{"schema":"fd-restraints-v1","restraints":[{"ligand_serial":1,"point":[0,0,0],"lower_angstrom":2,"upper_angstrom":1,"force_constant":1}]}"#,
            "lower <= upper",
        ),
        (
            r#"{"schema":"fd-restraints-v1","restraints":[{"ligand_serial":9999,"point":[0,0,0],"lower_angstrom":0,"upper_angstrom":1,"force_constant":1}]}"#,
            "ligand_serial 9999",
        ),
        (
            r#"{"schema":"fd-restraints-v1","restraints":[{"ligand_serial":1,"receptor_serial":99999,"lower_angstrom":0,"upper_angstrom":1,"force_constant":1}]}"#,
            "receptor_serial 99999",
        ),
        (
            r#"{"schema":"fd-restraints-v1","restraints":[{"ligand_serial":1,"point":[0,0,0],"lower_angstrom":0,"upper_angstrom":1,"force_constant":-1}]}"#,
            "non-negative",
        ),
    ];
    for (n, (text, needle)) in bad.iter().enumerate() {
        let path = write_restraints(dir, &format!("bad{n}.json"), text);
        let output = dock(&dir.join(format!("run{n}")), &["--restraints-json", &path]);
        assert_usage_error(&output, needle, text);
    }
}

#[test]
fn restraints_are_recorded_and_steer_the_search() {
    let scratch = Scratch::new("ferrumdock-optin-restrain");
    let dir = &scratch.0;
    let file = write_restraints(dir, "restraints.json", FAR_RESTRAINT);
    let (base, held) = (&*BASE, dir.join("held"));
    let output = dock(&held, &["--restraints-json", &file]);
    support::assert_success(&output);
    assert_finite_scores(&held);

    let text = manifest(&held);
    let digest = sha256_hex(FAR_RESTRAINT.as_bytes());
    assert_eq!(
        json_string(&text, "restraints_sha256").as_deref(),
        Some(digest.as_str())
    );
    assert!(text.contains("\"restraint_count\": 1"));
    assert_ne!(
        json_string(&text, "config_sha256"),
        json_string(utf8(&base["manifest.json"]), "config_sha256"),
        "restraints change the configuration hash"
    );

    // Reported scores never include the restraint penalty: every row's
    // (inter + intra - intra_reference) / reported_score is the same
    // conformational divisor even though the penalties differ per row, while
    // the search objective does include it.
    let rows = tsv_rows(&held);
    assert!(rows.len() >= 2);
    let divisors: Vec<f64> = rows
        .iter()
        .map(|r| {
            (column(r, "intermolecular") + column(r, "intramolecular")
                - column(r, "intramolecular_reference"))
                / column(r, "reported_score")
        })
        .collect();
    for d in &divisors {
        assert!((d - divisors[0]).abs() < 1e-5, "{divisors:?}");
    }
    let penalties: Vec<f64> = rows
        .iter()
        .map(|r| column(r, "constraint_penalty"))
        .collect();
    assert!(penalties.iter().any(|p| *p > 0.0));
    assert!(penalties.windows(2).any(|w| (w[0] - w[1]).abs() > 1e-6));
    for r in &rows {
        let objective = column(r, "intermolecular")
            + column(r, "intramolecular")
            + column(r, "box_penalty")
            + column(r, "constraint_penalty");
        assert!((objective - column(r, "search_objective")).abs() < 1e-5);
    }

    let free = distance(first_model_atom(utf8(&base["poses.pdbqt"]), 1), FAR_TARGET);
    let pulled = distance(
        first_model_atom(&fs::read_to_string(held.join("poses.pdbqt")).unwrap(), 1),
        FAR_TARGET,
    );
    assert!(
        pulled < free - 1.0,
        "restraint must pull atom 1 toward its target: free {free:.2} A, restrained {pulled:.2} A"
    );
}

#[test]
fn require_restraints_filters_released_poses_without_changing_direct_scores() {
    let scratch = Scratch::new("ferrumdock-optin-release");
    let dir = &scratch.0;
    let windows = |upper: usize| {
        format!(
            r#"{{"schema":"fd-restraints-v1","restraints":[
        {{"ligand_serial":1,"receptor_serial":1,"lower_angstrom":0,"upper_angstrom":100,"force_constant":10}},
        {{"ligand_serial":1,"point":[100,100,100],"lower_angstrom":0,"upper_angstrom":{upper},"force_constant":0}}
    ]}}"#
        )
    };
    let file = write_restraints(dir, "restraints.json", &windows(500));
    let args = ["--restraints-json", &file, "--refine-direct", "minimize"];
    let normal = dir.join("normal");
    let filtered = dir.join("filtered");
    let out = dock(&normal, &args);
    support::assert_success(&out);
    let mut required = args.to_vec();
    required.push("--require-restraints");
    let out = dock(&filtered, &required);
    support::assert_success(&out);
    let text = manifest(&filtered);
    assert!(text.contains("\"require_restraints\": true"));
    assert!(text.contains("\"restraint_outside_windows\": 0"));
    assert!(!manifest(&normal).contains("require_restraints"));
    assert_ne!(
        json_string(&manifest(&normal), "config_sha256"),
        json_string(&text, "config_sha256")
    );
    assert_finite_scores(&filtered);
    assert_eq!(
        tsv_rows(&normal)[0]["direct_reported_score"],
        tsv_rows(&filtered)[0]["direct_reported_score"]
    );

    // Same search and direct objective, but the second zero-weight window
    // now rejects every candidate. Overwrite must not leave the old poses.
    write_restraints(dir, "restraints.json", &windows(1));
    let out = dock(&filtered, &required);
    assert_eq!(out.status.code(), Some(1), "{}", stderr(&out));
    assert!(stderr(&out).contains("no_valid_pose"));
    let text = manifest(&filtered);
    assert!(text.contains("\"num_modes_written\": 0"));
    assert!(text.contains("\"restraint_inside_windows\": 0"));
    assert!(!text.contains("\"restraint_outside_windows\": 0"));
    assert!(!text.contains("\"direct_refine_evaluations\": 0"));
    assert!(tsv_rows(&filtered).is_empty());
    for name in ["poses.pdbqt", "poses.sdf"] {
        assert!(!filtered.join(name).exists());
    }
}

#[test]
fn require_restraints_rejects_missing_windows_or_missing_release() {
    let scratch = Scratch::new("ferrumdock-optin-release-usage");
    let dir = &scratch.0;
    let empty = write_restraints(
        dir,
        "empty.json",
        r#"{"schema":"fd-restraints-v1","restraints":[]}"#,
    );
    let valid = write_restraints(dir, "valid.json", FAR_RESTRAINT);
    for extra in [
        vec!["--require-restraints"],
        vec![
            "--require-restraints",
            "--restraints-json",
            &empty,
            "--refine-direct",
            "minimize",
        ],
        vec![
            "--require-restraints",
            "--restraints-json",
            &valid,
            "--refine-direct",
            "rescore",
        ],
        vec![
            "--require-restraints",
            "--restraints-json",
            &valid,
            "--refine-direct",
            "minimize",
            "--num-seeds",
            "2",
        ],
        vec![
            "--require-restraints",
            "--restraints-json",
            &valid,
            "--refine-direct",
            "minimize",
            "--parquet-dir",
            "unused",
        ],
    ] {
        let run = dir.join("run");
        assert_usage_error(
            &dock(&run, &extra),
            "--require-restraints",
            "release contract",
        );
        assert!(!run.exists());
    }
}

#[test]
fn an_inactive_zero_force_restraint_changes_only_provenance() {
    let scratch = Scratch::new("ferrumdock-optin-inactive");
    let dir = &scratch.0;
    let file = write_restraints(
        dir,
        "zero.json",
        r#"{"schema":"fd-restraints-v1","restraints":[
  {"ligand_serial":1,"point":[3.807,13.627,15.496],
   "lower_angstrom":0.0,"upper_angstrom":0.5,"force_constant":0.0}]}"#,
    );
    let (base, held) = (&*BASE, dir.join("held"));
    assert!(dock(&held, &["--restraints-json", &file]).status.success());
    for name in ["scores.tsv", "poses.pdbqt", "poses.sdf"] {
        assert_eq!(base[name], fs::read(held.join(name)).unwrap(), "{name}");
    }
    assert!(manifest(&held).contains("\"restraint_count\": 1"));
}

#[test]
fn halton_starts_are_deterministic_recorded_and_work_for_every_strategy() {
    let scratch = Scratch::new("ferrumdock-optin-halton");
    let dir = &scratch.0;
    let (a, b) = (dir.join("a"), dir.join("b"));
    for out in [&a, &b] {
        let output = dock(out, &["--init-sampler", "halton"]);
        support::assert_success(&output);
        assert_finite_scores(out);
    }
    assert_eq!(
        fs::read(a.join("scores.tsv")).unwrap(),
        fs::read(b.join("scores.tsv")).unwrap(),
        "Halton starts are deterministic"
    );
    let text = manifest(&a);
    assert_eq!(
        json_string(&text, "init_sampler").as_deref(),
        Some("halton")
    );
    assert_ne!(
        json_string(&text, "config_sha256"),
        json_string(utf8(&BASE["manifest.json"]), "config_sha256")
    );
    for strategy in ["lga", "csa"] {
        let out = dir.join(strategy);
        let output = dock(
            &out,
            &["--init-sampler", "halton", "--search-strategy", strategy],
        );
        assert!(output.status.success(), "{strategy}: {}", stderr(&output));
        assert_finite_scores(&out);
    }
}

#[test]
#[ignore = "requires a physical CUDA GPU"]
fn live_resident_halton_replays_the_explicit_cohort() {
    let scratch = Scratch::new("ferrumdock-optin-resident-halton");
    let dir = &scratch.0;
    let first = dir.join("first");
    let second = dir.join("second");
    for (out, explicit) in [(&first, false), (&second, true)] {
        let mut flags = vec!["--backend", "cuda", "--init-sampler", "halton"];
        if explicit {
            flags.push("--resident-mc");
        }
        let output = dock(out, &flags);
        support::assert_success(&output);
        assert_eq!(
            json_string(&manifest(out), "init_sampler").as_deref(),
            Some("halton")
        );
        assert_finite_scores(out);
    }
    for key in ["config_sha256", "search_execution", "rng_policy"] {
        let auto = json_string(&manifest(&first), key).unwrap();
        assert_eq!(Some(auto), json_string(&manifest(&second), key));
    }
    for name in ["scores.tsv", "poses.sdf", "poses.pdbqt"] {
        assert_eq!(
            fs::read(first.join(name)).unwrap(),
            fs::read(second.join(name)).unwrap()
        );
    }
}

#[test]
fn diagonal_preconditioning_runs_with_opt00_and_opt01_and_is_recorded() {
    let scratch = Scratch::new("ferrumdock-optin-precond");
    let dir = &scratch.0;
    for optimizer in ["opt00", "opt01"] {
        let out = dir.join(optimizer);
        let output = dock(
            &out,
            &["--precondition", "diagonal", "--optimizer", optimizer],
        );
        assert!(output.status.success(), "{optimizer}: {}", stderr(&output));
        assert_finite_scores(&out);
        let text = manifest(&out);
        assert_eq!(
            json_string(&text, "precondition").as_deref(),
            Some("diagonal")
        );
        assert!(text.contains("\"mc_proposals_completed\""));
    }
    assert!(!utf8(&BASE["manifest.json"]).contains("precondition"));
}

#[test]
fn halton_and_preconditioning_actually_change_the_search_for_every_strategy() {
    let scratch = Scratch::new("ferrumdock-optin-acts");
    let dir = &scratch.0;
    for strategy in ["mc", "lga", "csa"] {
        let base = dir.join(format!("{strategy}-base"));
        let strategy_args = ["--search-strategy", strategy, "--local-evals", "8"];
        let output = dock(&base, &strategy_args);
        assert!(output.status.success(), "{strategy}: {}", stderr(&output));
        let baseline = fs::read(base.join("scores.tsv")).unwrap();
        for (label, extra) in [
            ("halton", ["--init-sampler", "halton"]),
            ("precond", ["--precondition", "diagonal"]),
        ] {
            let out = dir.join(format!("{strategy}-{label}"));
            let mut args = strategy_args.to_vec();
            args.extend(extra);
            let output = dock(&out, &args);
            assert!(
                output.status.success(),
                "{strategy}/{label}: {}",
                stderr(&output)
            );
            assert_finite_scores(&out);
            assert_ne!(
                fs::read(out.join("scores.tsv")).unwrap(),
                baseline,
                "{strategy}/{label} left the search unchanged"
            );
            // Rerunning is bit-identical (determinism of the opt-in path).
            let again = dir.join(format!("{strategy}-{label}-again"));
            assert!(dock(&again, &args).status.success());
            assert_eq!(
                fs::read(out.join("scores.tsv")).unwrap(),
                fs::read(again.join("scores.tsv")).unwrap(),
                "{strategy}/{label} is not deterministic"
            );
        }
    }
}

#[test]
fn all_opt_ins_work_together_across_seeds() {
    let scratch = Scratch::new("ferrumdock-optin-seeds");
    let dir = &scratch.0;
    let file = write_restraints(dir, "restraints.json", FAR_RESTRAINT);
    let out = dir.join("multi");
    let output = dock_seeded(
        &out,
        &[
            "--seeds",
            "3,4",
            "--restraints-json",
            &file,
            "--init-sampler",
            "halton",
            "--precondition",
            "diagonal",
        ],
    );
    support::assert_success(&output);
    for seed in ["3", "4"] {
        let run = out.join("seeds").join(format!("seed_{seed}"));
        assert_finite_scores(&run);
        let text = manifest(&run);
        assert!(text.contains("\"restraint_count\": 1"), "seed {seed}");
        assert!(text.contains("\"init_sampler\": \"halton\""), "seed {seed}");
        assert!(
            text.contains("\"precondition\": \"diagonal\""),
            "seed {seed}"
        );
    }
    // The Halton cohort follows each seed, so the seeds search differently.
    assert_ne!(
        fs::read(out.join("seeds/seed_3/scores.tsv")).unwrap(),
        fs::read(out.join("seeds/seed_4/scores.tsv")).unwrap()
    );
}

#[test]
fn diagonal_preconditioning_never_exceeds_the_local_evaluation_budget() {
    let scratch = Scratch::new("ferrumdock-optin-budget");
    let dir = &scratch.0;
    let spent = |label: &str, extra: &[&str]| {
        let out = dir.join(label);
        let mut args = vec!["--local-evals", "1"];
        args.extend_from_slice(extra);
        let output = dock(&out, &args);
        assert!(output.status.success(), "{label}: {}", stderr(&output));
        let text = manifest(&out);
        let at = text.find("\"total_evaluations\": ").unwrap() + 21;
        text[at..]
            .split([',', '\n'])
            .next()
            .unwrap()
            .trim()
            .parse::<u64>()
            .unwrap()
    };
    // One evaluation per local solve is the whole budget, with or without the
    // metric: preconditioning adds no hidden re-evaluation.
    assert_eq!(
        spent("plain", &[]),
        spent("diag", &["--precondition", "diagonal"])
    );
}

#[test]
fn endless_special_files_are_rejected_without_exhausting_memory() {
    if !Path::new("/dev/zero").exists() {
        return;
    }
    let scratch = Scratch::new("ferrumdock-optin-devzero");
    let dir = &scratch.0;
    let output = dock(&dir.join("run"), &["--restraints-json", "/dev/zero"]);
    assert_usage_error(&output, "exceeds", "/dev/zero");
}
