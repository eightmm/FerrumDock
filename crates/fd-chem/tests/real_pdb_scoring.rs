//! FerrumDock scores of the four prepared RCSB crystal poses beside the stored
//! AutoDock Vina 1.2.7 `score_only` values (`FD-003.04`).
//!
//! Guard direct analytic energies against the B0-calibrated upstream fixture
//! envelope. The grid is not a direct evaluator; compare it separately with
//! upstream no_refine=True in vina_parity_check.py.
//! Run with `-- --nocapture` to print the comparison recorded in
//! `docs/compatibility-and-validation.md`. The assertions on FerrumDock's own
//! values cover errors, finiteness, accounting and the box.

#![forbid(unsafe_code)]

use fd_chem::{
    build_molecular_system, build_molecular_system_with_profile, load_prepared_molecule, Element,
    PreparedMolecule,
};
use fd_core::{Pose, Vec3};
use fd_scoring::{
    report_score, EnergyBreakdown, ReceptorGrid, ReportedScore, ReportingMode, ScoringProfileId,
    SearchBox, TorsionAccounting, VinaPairScorer, VINA_ROTATIONAL_WEIGHT,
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
    let [total, inter, flex_inter, other_inter, flex_intra, intra, torsions, unbound] =
        <[f64; 8]>::try_from(vina).expect("Vina 1.2.7 score layout");
    assert!(reference.contains("\"vina_version\": \"1.2.7\""));
    assert_eq!([flex_inter, other_inter, flex_intra], [0.0; 3]);
    assert_eq!(intra, unbound);
    let expected = match id {
        "10gs" => -1.564,
        "1hsg" => -1.674,
        "1stp" => -0.186,
        "3ptb" => -0.043,
        _ => panic!("unregistered Vina reference {id}"),
    };
    assert_eq!(intra, expected, "{id}: wrong ligand intra");
    assert_eq!(numbers(&reference, "total"), [total]);
    let [d, g] = &reports;
    for (component, delta, limit) in [
        ("lig_inter", d.intermolecular - inter, 0.011),
        ("lig_intra", d.intramolecular - intra, 0.001),
        ("total", d.reported_score - total, 0.006),
        (
            "torsions",
            d.reported_score - d.intermolecular - torsions,
            0.0045,
        ),
    ] {
        assert!(
            delta.abs() <= limit,
            "{id} {component}: {delta} vs ±{limit}"
        );
    }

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

/// Pinned upstream `vina==1.2.7`, `sf_name="vinardo"`, `spacing=0.375`,
/// `seed=0`, crystal-pose `score_only`, kcal/mol, loaded from
/// `fixtures/pdb_complexes/<id>/vinardo_reference.json`.
struct VinardoReference {
    id: &'static str,
    total: f64,
    lig_inter: f64,
    lig_intra: f64,
    torsions: f64,
}

fn load_vinardo_reference(id: &'static str) -> VinardoReference {
    let text = fs::read_to_string(root(id).join("vinardo_reference.json"))
        .expect("vinardo_reference.json");
    assert!(text.contains("\"vina_version\": \"1.2.7\""), "{id}");
    assert!(text.contains("\"sf_name\": \"vinardo\""), "{id}");
    assert!(text.contains("\"seed\": 0"), "{id}");
    let row = numbers(&text, "score_only");
    assert_eq!(row.len(), 8, "{id}");
    assert_eq!(numbers(&text, "total"), [row[0]], "{id}");
    VinardoReference {
        id,
        total: row[0],
        lig_inter: row[1],
        lig_intra: row[5],
        torsions: row[6],
    }
}

/// Vinardo scores of one crystal pose beside the pinned upstream numbers.
fn compare_vinardo(reference: &VinardoReference) -> String {
    let id = reference.id;
    let profile = ScoringProfileId::Vinardo;
    let load = |file: &str| {
        let path = root(id).join(file);
        load_prepared_molecule(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    };
    let (receptor, ligand) = (load("receptor.fdmol"), load("ligand.fdmol"));
    let bounds = fs::read_to_string(root(id).join("box.json")).expect("box.json");
    let mut search_box =
        SearchBox::new(triple(&bounds, "center"), triple(&bounds, "size")).expect("search box");
    search_box.penalty_stiffness = STIFFNESS;
    let build = |scorer, profile| {
        build_molecular_system_with_profile(&receptor, &ligand, search_box, scorer, profile)
    };
    // Vina weights must not be combined with Vinardo radii and shapes.
    assert!(build(VinaPairScorer::default(), profile).is_err(), "{id}");
    let system = build(VinaPairScorer::for_profile(profile), profile).expect("system");
    let vina_system =
        build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default())
            .expect("vina system");
    let grid = ReceptorGrid::build(
        &system,
        &receptor.provenance.input_sha256,
        &receptor.provenance.typing_policy,
        SPACING,
    )
    .expect("grid");
    assert_eq!(grid.key().scoring_profile, profile);
    let vina_grid = ReceptorGrid::build(
        &vina_system,
        &receptor.provenance.input_sha256,
        &receptor.provenance.typing_policy,
        // Coarse: only the profile mismatch matters here.
        2.0,
    )
    .expect("vina grid");
    assert_ne!(grid.key(), vina_grid.key());

    let pose = Pose::identity(ligand.active_torsion_count);
    for (a, b) in [(&system, &vina_grid), (&vina_system, &grid)] {
        assert!(
            a.evaluate_grid(b, &pose).is_err(),
            "{id}: cross-profile grid accepted"
        );
    }
    let direct = system.evaluate_direct(&pose).expect("direct evaluation");
    let gridded = system.evaluate_grid(&grid, &pose).expect("grid evaluation");
    let vina = vina_system.evaluate_direct(&pose).expect("vina evaluation");
    let [d, g] = [&direct, &gridded].map(|evaluation| {
        let b = evaluation.breakdown;
        assert_eq!(b.box_penalty, 0.0, "{id}: crystal pose leaves the box");
        assert_eq!(b.search_objective, b.intermolecular + b.intramolecular);
        assert!(evaluation.param_gradient.iter().all(|g| g.is_finite()));
        score(&b, &ligand)
    });
    // ScoreOnly: reported = inter / (1 + w N_eff), which upstream's own rows
    // satisfy too, so the conformational divisor is checked against them.
    let upstream_divisor = reference.lig_inter / reference.total;
    assert!(
        (d.conformational_divisor - upstream_divisor).abs() < 2e-3,
        "{id}: divisor {} vs upstream {upstream_divisor}",
        d.conformational_divisor
    );
    assert!(
        (reference.total - reference.torsions - reference.lig_inter).abs() < 2e-3,
        "{id}: recorded upstream rows disagree"
    );

    // Direct mode agrees with the three-decimal upstream rows to 5e-3 on all
    // four complexes (observed 4.6e-3 at most); the 1e-2 bound is far below the
    // Vinardo-Vina difference. This is pinned crystal-pose agreement, not
    // general parity. The 0.375 A grid differs by up to ~1.1 kcal/mol in
    // `inter` (hard cutoff, trilinear vs upstream spline) and is only reported.
    for (term, ours, upstream) in [
        ("inter", d.intermolecular, reference.lig_inter),
        ("intra", d.intramolecular, reference.lig_intra),
        ("total", d.reported_score, reference.total),
    ] {
        assert!(
            (ours - upstream).abs() < 1e-2,
            "{id} {term}: direct {ours} vs vina 1.2.7 {upstream}"
        );
    }
    assert!(
        (d.intermolecular - vina.breakdown.intermolecular).abs() > 0.1,
        "{id}: Vinardo must differ clearly from Vina"
    );
    let mut text = format!(
        "== {id} Vinardo: {} receptor / {} ligand XS sites, {} intra pairs\n\
         {:<9}{:>11}{:>11}{:>11}{:>12}{:>12}\n",
        system.receptor_sites.len(),
        system.ligand_sites.len(),
        system.intra_pairs.len(),
        "term",
        "direct",
        "grid",
        "vina1.2.7",
        "direct-ref",
        "grid-ref",
    );
    for (term, a, b, v) in [
        (
            "inter",
            d.intermolecular,
            g.intermolecular,
            reference.lig_inter,
        ),
        (
            "intra",
            d.intramolecular,
            g.intramolecular,
            reference.lig_intra,
        ),
        ("total", d.reported_score, g.reported_score, reference.total),
    ] {
        text += &format!(
            "{term:<9}{a:>11.4}{b:>11.4}{v:>11.3}{:>12.4}{:>12.4}\n",
            a - v,
            b - v
        );
    }
    text += &format!(
        "vina-profile direct inter {:.4} (Vinardo - Vina = {:.4})",
        vina.breakdown.intermolecular,
        d.intermolecular - vina.breakdown.intermolecular
    );
    text
}

fn vinardo(id: &'static str) {
    let reference = load_vinardo_reference(id);
    println!("{}", compare_vinardo(&reference));
}

#[test]
fn vinardo_trypsin_benzamidine_3ptb() {
    vinardo("3ptb");
}

#[test]
fn vinardo_streptavidin_biotin_1stp() {
    vinardo("1stp");
}

#[test]
fn vinardo_hiv_protease_indinavir_1hsg() {
    vinardo("1hsg");
}

#[test]
fn vinardo_glutathione_transferase_10gs() {
    vinardo("10gs");
}

fn vinardo_spacing_gap(id: &str, spacings: &[f64]) -> Vec<(f64, f64, f64)> {
    let profile = ScoringProfileId::Vinardo;
    let load = |file: &str| {
        let path = root(id).join(file);
        load_prepared_molecule(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    };
    let (receptor, ligand) = (load("receptor.fdmol"), load("ligand.fdmol"));
    let bounds = fs::read_to_string(root(id).join("box.json")).expect("box.json");
    let mut search_box =
        SearchBox::new(triple(&bounds, "center"), triple(&bounds, "size")).expect("search box");
    search_box.penalty_stiffness = STIFFNESS;
    let system = build_molecular_system_with_profile(
        &receptor,
        &ligand,
        search_box,
        VinaPairScorer::for_profile(profile),
        profile,
    )
    .expect("system");
    let pose = Pose::identity(ligand.active_torsion_count);
    let direct = system.evaluate_direct(&pose).expect("direct");
    spacings
        .iter()
        .map(|&sp| {
            let grid = ReceptorGrid::build(
                &system,
                &receptor.provenance.input_sha256,
                &receptor.provenance.typing_policy,
                sp,
            )
            .expect("grid");
            let gridded = system.evaluate_grid(&grid, &pose).expect("grid eval");
            (
                sp,
                gridded.breakdown.intermolecular,
                gridded.breakdown.intermolecular - direct.breakdown.intermolecular,
            )
        })
        .collect()
}

#[test]
fn vinardo_grid_convergence_3ptb() {
    let rows = vinardo_spacing_gap("3ptb", &[0.375, 0.25]);
    for (sp, inter, gap) in &rows {
        println!("3ptb Vinardo spacing {sp:.4} A: grid inter {inter:.4}, grid-direct {gap:+.4}");
        assert!(inter.is_finite() && gap.is_finite());
    }
    assert!(
        rows[1].2.abs() < rows[0].2.abs(),
        "expected 0.25 A Vinardo gap < 0.375 A gap on 3ptb: {rows:?}"
    );
}

#[test]
#[ignore = "slow in debug mode; run with --release -- --include-ignored for all-complex Vinardo convergence"]
fn vinardo_grid_convergence_all_complexes_release() {
    for id in ["10gs", "3ptb", "1stp", "1hsg"] {
        let rows = vinardo_spacing_gap(id, &[0.375, 0.25, 0.1875]);
        for (sp, inter, gap) in &rows {
            println!(
                "{id} Vinardo spacing {sp:.4} A: grid inter {inter:.4}, grid-direct {gap:+.4}"
            );
            assert!(inter.is_finite() && gap.is_finite());
        }
        assert!(
            rows[2].2.abs() < rows[0].2.abs(),
            "{id}: expected 0.1875 A gap < 0.375 A gap: {rows:?}"
        );
    }
}
