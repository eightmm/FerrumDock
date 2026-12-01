//! FerrumDock scores of the four prepared RCSB crystal poses beside the stored
//! AutoDock Vina 1.2.7 `score_only` values (`FD-003.04`).
//!
//! The Vina numbers are **reported, not asserted against**: FerrumDock uses
//! analytic pair terms and its own grid, and no Vina compatibility is claimed.
//! Run with `-- --nocapture` to print the comparison recorded in
//! `docs/compatibility-and-validation.md`. The assertions on FerrumDock's own
//! values cover errors, finiteness, accounting and the box.

#![forbid(unsafe_code)]

use fd_chem::{build_molecular_system, load_prepared_molecule, Element, PreparedMolecule};
use fd_core::{Pose, Vec3};
use fd_scoring::{
    report_score, EnergyBreakdown, ReceptorGrid, ReportedScore, ReportingMode, SearchBox,
    TorsionAccounting, VinaPairScorer, VINA_ROTATIONAL_WEIGHT,
};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const SPACING: f64 = 0.375;
const STIFFNESS: f64 = 1000.0;

fn root(id: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes")
        .join(id)
}

/// The numbers of the first `"key":` entry, a scalar or a flat list. The
/// committed files are checked structurally by `real_pdb_fixtures.rs`.
fn numbers(json: &str, key: &str) -> Vec<f64> {
    let tail = json
        .split_once(&format!("\"{key}\":"))
        .unwrap_or_else(|| panic!("missing {key}"))
        .1
        .trim_start();
    let body = match tail.strip_prefix('[') {
        Some(list) => list.split_once(']').expect(key).0,
        None => tail.split([',', '\n', '}']).next().expect(key),
    };
    body.split(',')
        .map(|n| n.trim().parse().unwrap_or_else(|_| panic!("{key}: {n:?}")))
        .collect()
}

fn triple(json: &str, key: &str) -> Vec3 {
    let v = numbers(json, key);
    assert_eq!(v.len(), 3, "{key}");
    Vec3::new(v[0], v[1], v[2])
}

/// Smallest distance from a ligand heavy atom to a receptor atom of the wanted
/// hydrogen class.
fn closest_contact(receptor: &PreparedMolecule, ligand: &PreparedMolecule, hydrogen: bool) -> f64 {
    ligand
        .atoms
        .iter()
        .filter(|a| a.element != Element::H)
        .flat_map(|a| {
            receptor
                .atoms
                .iter()
                .filter(move |b| (b.element == Element::H) == hydrogen)
                .map(move |b| (a.raw.position_angstrom - b.raw.position_angstrom).norm())
        })
        .fold(f64::INFINITY, f64::min)
}

fn score(breakdown: &EnergyBreakdown, ligand: &PreparedMolecule) -> ReportedScore {
    report_score(
        breakdown,
        ReportingMode::ScoreOnly,
        TorsionAccounting {
            vina_effective_torsions: ligand.vina_effective_torsions,
            active_torsion_count: ligand.active_torsion_count,
            reported_torsdof: ligand.reported_torsdof,
        },
        VINA_ROTATIONAL_WEIGHT,
    )
    .expect("reported score")
}

fn compare(id: &str) {
    let load = |file: &str| {
        let path = root(id).join(file);
        load_prepared_molecule(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    };
    let (receptor, ligand) = (load("receptor.fdmol"), load("ligand.fdmol"));
    let bounds = fs::read_to_string(root(id).join("box.json")).expect("box.json");
    let mut search_box =
        SearchBox::new(triple(&bounds, "center"), triple(&bounds, "size")).expect("search box");
    search_box.penalty_stiffness = STIFFNESS;
    let system = build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default())
        .expect("molecular system");
    let started = Instant::now();
    let grid = ReceptorGrid::build(
        &system,
        &receptor.provenance.input_sha256,
        &receptor.provenance.typing_policy,
        SPACING,
    )
    .expect("grid");
    let build_seconds = started.elapsed().as_secs_f64();

    let pose = Pose::identity(ligand.active_torsion_count);
    let direct = system.evaluate_direct(&pose).expect("direct evaluation");
    let gridded = system.evaluate_grid(&grid, &pose).expect("grid evaluation");
    for (atom, position) in ligand.atoms.iter().zip(&direct.atom_coords) {
        assert!((atom.raw.position_angstrom - *position).norm() < 1e-12);
    }
    let reports = [&direct, &gridded].map(|evaluation| {
        let b = evaluation.breakdown;
        assert_eq!(b.box_penalty, 0.0, "{id}: crystal pose leaves the box");
        assert_eq!(b.constraint_penalty, 0.0);
        assert_eq!(b.search_objective, b.intermolecular + b.intramolecular);
        assert!(evaluation.param_gradient.iter().all(|g| g.is_finite()));
        let report = score(&b, &ligand);
        assert!(
            [b.intermolecular, b.intramolecular, report.reported_score]
                .iter()
                .all(|v| v.is_finite()),
            "{id}: {report:?}"
        );
        // ScoreOnly cancels the intramolecular term exactly.
        assert!(
            (report.reported_score - b.intermolecular / report.conformational_divisor).abs() < 1e-9
        );
        report
    });
    // Intramolecular pairs are analytic in both modes.
    assert_eq!(
        direct.breakdown.intramolecular,
        gridded.breakdown.intramolecular
    );

    let reference = fs::read_to_string(root(id).join("vina_reference.json")).expect("reference");
    // Column order is pinned by `real_pdb_fixtures.rs`.
    let vina = numbers(&reference, "score_only");
    assert_eq!(vina.len(), 8);
    let [total, inter, intra] = [vina[0], vina[1], vina[5]];
    assert_eq!(numbers(&reference, "total"), [total]);
    let [d, g] = &reports;

    let mut text = format!(
        "== {id}: {} receptor / {} ligand XS sites, {} intra pairs, grid {:?} built in {build_seconds:.1} s\n\
         closest ligand-heavy contact: receptor heavy {:.3} A, receptor H {:.3} A\n\
         {:<9}{:>11}{:>11}{:>11}{:>12}{:>12}{:>12}\n",
        system.receptor_sites.len(),
        system.ligand_sites.len(),
        system.intra_pairs.len(),
        grid.node_counts(),
        closest_contact(&receptor, &ligand, false),
        closest_contact(&receptor, &ligand, true),
        "term",
        "direct",
        "grid",
        "vina",
        "direct-vina",
        "grid-vina",
        "grid-direct",
    );
    for (term, a, b, v) in [
        ("inter", d.intermolecular, g.intermolecular, inter),
        ("intra", d.intramolecular, g.intramolecular, intra),
        ("total", d.reported_score, g.reported_score, total),
    ] {
        text += &format!(
            "{term:<9}{a:>11.4}{b:>11.4}{v:>11.3}{:>12.4}{:>12.4}{:>12.4}\n",
            a - v,
            b - v,
            b - a
        );
    }
    text += &format!(
        "divisor: FerrumDock {:.4} (N_eff {}), implied by Vina inter/total {:.4}; \
         FerrumDock direct inter / that divisor - Vina total = {:.4}",
        d.conformational_divisor,
        ligand.vina_effective_torsions,
        inter / total,
        d.intermolecular / (inter / total) - total
    );
    println!("{text}");
}

#[test]
fn glutathione_transferase_10gs() {
    compare("10gs");
}

#[test]
fn trypsin_benzamidine_3ptb() {
    compare("3ptb");
}

#[test]
fn streptavidin_biotin_1stp() {
    compare("1stp");
}

#[test]
fn hiv_protease_indinavir_1hsg() {
    compare("1hsg");
}
