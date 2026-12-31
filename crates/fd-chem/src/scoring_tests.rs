#![cfg(test)]
//! Molecular objective checks on prepared molecules.

use super::*;
use fd_core::Pose;
use fd_scoring::{
    probe_parameters_for_profile, report_score, xs_probe_radius, EvaluationMode,
    MolecularEvaluation, MolecularSystem, PoseObjective, ReceptorGrid, ReportingMode,
    ScorerSiteType, ScoringProfileId, SearchBox, TorsionAccounting, VinaPairScorer, XsSiteTemplate,
    VINA_ROTATIONAL_WEIGHT, XS_PROBE_PARAMETERS,
};
use std::collections::BTreeSet;

macro_rules! fixture {
    ($name:literal) => {
        prepare_molecule(
            include_str!(concat!("../../../fixtures/", $name, ".fdmol")),
            include_str!(concat!("../../../fixtures/", $name, ".pdbqt")),
        )
        .unwrap()
    };
}

fn ligands() -> [PreparedMolecule; 3] {
    [
        fixture!("rigid_ligand"),
        fixture!("one_torsion_ligand"),
        fixture!("two_torsion_ligand"),
    ]
}

/// A synthetic ligand with movable 1-5+ pairs, which the fixture files lack.
///
/// `atoms` is `(serial, AD type, position, block)`. Block 0 is `ROOT`; block 1
/// hangs from serial 2 through serial 3; block 2, if any atom uses it, is
/// nested in block 1 from serial 5 through serial 6. The HD atom comes early so
/// that XS site indices differ from atom indices.
fn synthetic(atoms: &[(u32, &str, [f64; 3], u8)], bonds: &[(u32, u32)]) -> PreparedMolecule {
    let nested = atoms.iter().any(|atom| atom.3 == 2);
    let mut manifest = String::from(
        "schema_version fdmol-v1\nmolecule_id synthetic-hinge\nrole ligand\n\
         coordinate_unit angstrom\ncharge_unit elementary_charge\n\
         preparation_tool hand-authored-synthetic\npreparation_version 1\n\
         preparation_options\ntyping_policy vina-xs-bb64e5e-v1\n\
         hydrogen_policy united-nonpolar-polar-retained\nbond_source authoritative-graph\n",
    );
    for &(a, b) in bonds {
        let rotatable = (a, b) == (2, 3) || (nested && (a, b) == (5, 6));
        manifest += &format!("bond {a} {b} single aromatic=false rotatable={rotatable}\n");
    }
    let mut pdbqt = String::from("ROOT\n");
    let mut block = 0;
    for &(serial, kind, [x, y, z], next) in atoms {
        if next != block {
            pdbqt += match next {
                1 => "ENDROOT\nBRANCH 2 3\n",
                _ => "BRANCH 5 6\n",
            };
            block = next;
        }
        pdbqt += &format!(
            "ATOM  {serial:>5}  X   LIG A   1    {x:>8.3}{y:>8.3}{z:>8.3}              \
             {:>8} {kind}\n",
            "0.000"
        );
    }
    if nested {
        pdbqt += "ENDBRANCH 5 6\n";
    }
    pdbqt += "ENDBRANCH 2 3\nTORSDOF 1\n";
    prepare_molecule(&manifest, &pdbqt).unwrap()
}

/// ROOT `Q(1, NA) - P(2, C)` plus HD on Q; branch P-C with a rigid chain
/// `C(3) - X(4) - Y(5) - Z(7)`.
fn hinge() -> PreparedMolecule {
    synthetic(
        &[
            (1, "NA", [0.0, 0.0, 0.0], 0),
            (9, "HD", [-0.4, -0.9, 0.1], 0),
            (2, "C", [1.5, 0.1, 0.0], 0),
            (3, "C", [2.0, 1.5, 0.2], 1),
            (4, "C", [3.5, 1.6, 0.9], 1),
            (5, "C", [3.9, 3.1, 1.2], 1),
            (7, "OA", [5.4, 3.3, 1.9], 1),
        ],
        &[(1, 9), (1, 2), (2, 3), (3, 4), (4, 5), (5, 7)],
    )
}

/// [`hinge`] with a second rotatable bond Y(5)-C(6) followed by two atoms.
fn nested_hinge() -> PreparedMolecule {
    synthetic(
        &[
            (1, "NA", [0.0, 0.0, 0.0], 0),
            (9, "HD", [-0.4, -0.9, 0.1], 0),
            (2, "C", [1.5, 0.1, 0.0], 0),
            (3, "C", [2.0, 1.5, 0.2], 1),
            (4, "C", [3.5, 1.6, 0.9], 1),
            (5, "C", [3.9, 3.1, 1.2], 1),
            (6, "C", [5.4, 3.3, 1.9], 2),
            (7, "C", [5.9, 4.7, 1.8], 2),
            (8, "OA", [7.3, 4.9, 2.7], 2),
        ],
        &[
            (1, 9),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
        ],
    )
}

fn system(ligand: &PreparedMolecule, search_box: SearchBox) -> MolecularSystem {
    system_with_profile(ligand, search_box, ScoringProfileId::Vina)
}

fn system_with_profile(
    ligand: &PreparedMolecule,
    search_box: SearchBox,
    profile: ScoringProfileId,
) -> MolecularSystem {
    build_molecular_system_with_profile(
        &fixture!("mini_receptor"),
        ligand,
        search_box,
        VinaPairScorer::for_profile(profile),
        profile,
    )
    .unwrap()
}

const PROFILES: [ScoringProfileId; 2] = [ScoringProfileId::Vina, ScoringProfileId::Vinardo];

fn wide_box() -> SearchBox {
    SearchBox::new(Vec3::new(2.0, 0.0, 0.0), Vec3::new(18.0, 18.0, 18.0)).unwrap()
}

fn included_serials(molecule: &PreparedMolecule, system: &MolecularSystem) -> BTreeSet<(u32, u32)> {
    let serial = |site: usize| {
        molecule.atoms[system.ligand_sites[site].atom_index]
            .raw
            .serial
    };
    system
        .intra_pairs
        .iter()
        .map(|&(a, b)| (serial(a).min(serial(b)), serial(a).max(serial(b))))
        .collect()
}

#[test]
fn probe_table_and_site_mapping_match_the_xs_registry() {
    assert_eq!(XsAtomType::ALL.len(), XS_PROBE_PARAMETERS.len());
    for (id, (kind, &parameters)) in XsAtomType::ALL.iter().zip(&XS_PROBE_PARAMETERS).enumerate() {
        assert_eq!(*kind as usize, id);
        assert_eq!(
            parameters,
            (
                kind.radius_angstrom(),
                kind.hydrophobic(),
                kind.donor(),
                kind.acceptor()
            ),
            "{kind}"
        );
    }
    let molecule = hinge();
    let sites = molecule.to_scoring_sites();
    // Atom index 1 is the hydrogen.
    assert_eq!(
        sites.iter().map(|site| site.0).collect::<Vec<_>>(),
        [0, 2, 3, 4, 5, 6]
    );
    let receptor: PreparedMolecule = fixture!("mini_receptor");
    let receptor_sites = receptor.to_scoring_sites();
    assert_eq!(receptor_sites.len(), 10);
    for profile in PROFILES {
        let built = system_with_profile(&molecule, wide_box(), profile);
        let template = |index, kind: XsAtomType| {
            XsSiteTemplate::from_type_id_with_profile(index, kind as u8, profile).unwrap()
        };
        assert_eq!(built.receptor_sites.len(), receptor_sites.len());
        for (site, &(index, kind)) in built.receptor_sites.iter().zip(&receptor_sites) {
            assert_eq!(
                *site,
                (
                    receptor.atoms[index].raw.position_angstrom,
                    template(index, kind)
                )
            );
        }
        assert_eq!(built.ligand_sites.len(), sites.len());
        for (site, &(index, kind)) in built.ligand_sites.iter().zip(&sites) {
            assert_eq!(*site, template(index, kind));
        }
        assert_eq!(built.kinematics.reference_coords().len(), 7);
    }
}

#[test]
fn fixture_ligands_have_no_movable_pair_beyond_the_exclusions() {
    for ligand in ligands() {
        assert!(system(&ligand, wide_box()).intra_pairs.is_empty());
    }
}

#[test]
fn exclusions_cover_bonded_rigid_and_hinge_axis_pairs_only() {
    let molecule = hinge();
    let built = system(&molecule, wide_box());
    // P-Z (2, 7) is a 1-5 pair across fragments but P lies on the axis.
    // Q-Y and Q-Z (1-5, 1-6) move.
    assert_eq!(
        included_serials(&molecule, &built),
        BTreeSet::from([(1, 5), (1, 7)])
    );
    let index = |serial: u32| molecule.serial_to_index[&serial];
    for (a, b, depth) in [(1, 2, 1), (1, 3, 2), (1, 4, 3), (2, 5, 3)] {
        let key = (index(a).min(index(b)), index(a).max(index(b)));
        assert_eq!(molecule.bonded_exclusions[&key], depth);
        assert!(molecule.is_excluded_intra_pair(index(a), index(b)));
    }
    // P-Z crosses rigid fragments and is beyond 1-4: only the hinge rule
    // excludes it.
    let (p, z) = (index(2), index(7));
    assert!(!molecule.bonded_exclusions.contains_key(&(p, z)));
    assert_ne!(
        molecule.atoms[p].rigid_fragment,
        molecule.atoms[z].rigid_fragment
    );
    assert!(molecule.is_fixed_distance_pair(p, z));

    // C1-C2-N1-S1-C3 in one rigid fragment: C1-C3 is a 1-5 pair excluded
    // although it has no bonded exclusion.
    let rigid: PreparedMolecule = fixture!("rigid_ligand");
    let (c1, c3) = (rigid.serial_to_index[&10], rigid.serial_to_index[&27]);
    assert!(!rigid.bonded_exclusions.contains_key(&(c1, c3)));
    assert!(rigid.is_excluded_intra_pair(c1, c3));
}

/// The topological rule must agree with distances measured under torsions.
#[test]
fn fixed_distance_rule_agrees_with_perturbed_geometry() {
    for molecule in [hinge(), nested_hinge()] {
        let kinematics = molecule.to_kinematics().unwrap();
        let n = molecule.atoms.len();
        let mut changed = vec![vec![false; n]; n];
        let mut coords = vec![Vec3::ZERO; n];
        for sample in 0..12 {
            let mut pose = Pose::identity(molecule.active_torsion_count);
            for (k, angle) in pose.torsions.iter_mut().enumerate() {
                *angle = 3.0 * ((sample * 7 + k * 3 + 1) as f64 * 0.7548).sin();
            }
            kinematics.apply_pose(&pose, &mut coords).unwrap();
            for i in 0..n {
                for j in 0..i {
                    let reference = (kinematics.reference_coords()[i]
                        - kinematics.reference_coords()[j])
                        .norm();
                    changed[i][j] |= ((coords[i] - coords[j]).norm() - reference).abs() > 1e-9;
                }
            }
        }
        for (i, row) in changed.iter().enumerate() {
            for (j, &moved) in row.iter().enumerate().take(i) {
                assert_eq!(
                    molecule.is_fixed_distance_pair(i, j),
                    !moved,
                    "serials {} {}",
                    molecule.atoms[i].raw.serial,
                    molecule.atoms[j].raw.serial
                );
            }
        }
    }
    let molecule = nested_hinge();
    // All 1-5+ pairs are movable except P(2)-C(6), whose two atoms each lie
    // on one of the axes separating them.
    assert_eq!(
        included_serials(&molecule, &system(&molecule, wide_box())),
        BTreeSet::from([
            (1, 5),
            (1, 6),
            (1, 7),
            (1, 8),
            (2, 7),
            (2, 8),
            (3, 7),
            (3, 8),
            (4, 8)
        ])
    );
    let index = |serial: u32| molecule.serial_to_index[&serial];
    assert!(!molecule
        .bonded_exclusions
        .contains_key(&(index(2), index(6))));
    assert!(molecule.is_excluded_intra_pair(index(2), index(6)));
}

fn test_pose(torsions: usize) -> Pose {
    let mut pose = Pose::identity(torsions);
    pose.translation = Vec3::new(0.713, -3.137, 2.291);
    pose.orientation =
        fd_core::UnitQuaternion::from_rotation_vector(Vec3::new(0.31, -0.22, 0.47)).unwrap();
    for (k, angle) in pose.torsions.iter_mut().enumerate() {
        *angle = [0.61, -0.83][k];
    }
    pose
}

const KINK_MARGIN: f64 = 1e-4;

/// Fail loudly if a finite-difference stencil could cross a non-smooth point.
fn assert_smooth_neighborhood(
    system: &MolecularSystem,
    value: &MolecularEvaluation,
    grid_spacing: Option<f64>,
) {
    let x = |site: &XsSiteTemplate| value.atom_coords[site.atom_index];
    let check_pair = |r: f64, a: &XsSiteTemplate, b: &XsSiteTemplate| {
        assert!((r - 8.0).abs() > KINK_MARGIN, "cutoff at r = {r}");
        let d = r - a.radius_angstrom - b.radius_angstrom;
        for kink in [-0.7, -0.6, 0.0, 0.5, 1.5, 2.5] {
            assert!((d - kink).abs() > KINK_MARGIN, "kink at d = {d}");
        }
    };
    for &(a, b) in &system.intra_pairs {
        let (a, b) = (&system.ligand_sites[a], &system.ligand_sites[b]);
        check_pair((x(a) - x(b)).norm(), a, b);
    }
    let low = system.search_box.min_corner();
    let high = system.search_box.max_corner();
    for site in &system.ligand_sites {
        let p = x(site);
        for (v, l, h) in [
            (p.x, low.x, high.x),
            (p.y, low.y, high.y),
            (p.z, low.z, high.z),
        ] {
            assert!((v - l).abs() > KINK_MARGIN && (v - h).abs() > KINK_MARGIN);
            if let Some(spacing) = grid_spacing {
                let cell = (v - l) / spacing;
                assert!(
                    (cell - cell.round()).abs() * spacing > KINK_MARGIN,
                    "cell face"
                );
            }
        }
        if grid_spacing.is_none() {
            for (position, receptor) in &system.receptor_sites {
                check_pair((p - *position).norm(), site, receptor);
            }
        }
    }
}

fn check_pose_gradient(objective: PoseObjective<'_>, pose: &Pose, label: &str) {
    let mut gradient = vec![0.0; objective.dimension()];
    objective.evaluate_pose(pose, &mut gradient).unwrap();
    let h = 1e-6;
    let mut scratch = gradient.clone();
    for i in 0..gradient.len() {
        let mut energy = |step: f64| {
            let mut delta = vec![0.0; gradient.len()];
            delta[i] = step;
            let moved = objective.retract(pose, &delta).unwrap();
            objective.evaluate_pose(&moved, &mut scratch).unwrap()
        };
        let numerical = (energy(h) - energy(-h)) / (2.0 * h);
        assert!(
            (numerical - gradient[i]).abs() < 1e-6,
            "{label} parameter {i}: analytic {} numerical {numerical}",
            gradient[i]
        );
    }
}

#[test]
fn pose_gradients_match_finite_differences_in_both_modes() {
    pose_gradients_match_finite_differences(ScoringProfileId::Vina);
}

#[test]
fn vinardo_pose_gradients_match_finite_differences_in_both_modes() {
    pose_gradients_match_finite_differences(ScoringProfileId::Vinardo);
}

fn pose_gradients_match_finite_differences(profile: ScoringProfileId) {
    let receptor: PreparedMolecule = fixture!("mini_receptor");
    let [rigid, one, two] = ligands();
    // The tight box leaves some atoms outside, exercising the penalty and the
    // clamped-axis rule; its size is not a multiple of the spacing.
    let tight = SearchBox {
        center: Vec3::new(2.03, -2.51, 2.17),
        size: Vec3::new(2.5, 2.3, 2.1),
        penalty_stiffness: 10.0,
    };
    for (label, ligand) in [
        ("rigid", rigid),
        ("one", one),
        ("two", two),
        ("hinge", hinge()),
        ("nested", nested_hinge()),
    ] {
        for (box_label, search_box) in [("wide", wide_box()), ("tight", tight)] {
            let built = system_with_profile(&ligand, search_box, profile);
            assert_eq!(built.scoring_profile(), profile);
            let pose = test_pose(ligand.active_torsion_count);
            let direct = built.evaluate_direct(&pose).unwrap();
            assert_eq!(direct.breakdown.evaluation_mode, EvaluationMode::Direct);
            assert_eq!(
                direct.breakdown.box_penalty > 0.0,
                box_label == "tight",
                "{label}"
            );
            assert_smooth_neighborhood(&built, &direct, None);
            check_pose_gradient(PoseObjective::direct(&built), &pose, label);

            let spacing = 0.4;
            let grid = ReceptorGrid::build(
                &built,
                &receptor.provenance.input_sha256,
                &receptor.provenance.typing_policy,
                spacing,
            )
            .unwrap();
            let value = built.evaluate_grid(&grid, &pose).unwrap();
            assert_eq!(value.breakdown.evaluation_mode, EvaluationMode::Grid);
            assert_eq!(
                value.breakdown.intramolecular,
                direct.breakdown.intramolecular
            );
            assert_eq!(value.breakdown.box_penalty, direct.breakdown.box_penalty);
            assert_smooth_neighborhood(&built, &value, Some(spacing));
            check_pose_gradient(PoseObjective::grid(&built, &grid), &pose, label);
            // Hydrogens carry no direct derivative.
            for (atom, gradient) in value.atom_gradients.iter().enumerate() {
                if ligand.atoms[atom].xs_type.is_none() {
                    assert_eq!(*gradient, Vec3::ZERO);
                }
            }
        }
    }
}

/// RMS interpolation error over fixed off-lattice points shared by nested
/// lattices. Node values and near-cutoff errors need not converge pointwise.
#[test]
fn grid_error_decreases_with_resolution() {
    grid_error_decreases(ScoringProfileId::Vina);
}

#[test]
fn vinardo_grid_error_decreases_with_resolution() {
    grid_error_decreases(ScoringProfileId::Vinardo);
}

fn grid_error_decreases(profile: ScoringProfileId) {
    let search_box = SearchBox::new(Vec3::new(3.0, 3.0, 1.0), Vec3::new(8.0, 8.0, 6.0)).unwrap();
    let built = system_with_profile(&fixture!("one_torsion_ligand"), search_box, profile);
    let low = search_box.min_corner();
    let points: Vec<Vec3> = (1..=400)
        .map(|n| {
            let unit = |step: f64| (n as f64 * step).fract();
            low + Vec3::new(
                8.0 * unit(0.819_172_513_4),
                8.0 * unit(0.671_043_606_7),
                6.0 * unit(0.549_700_477_9),
            )
        })
        // Exclude the steep core of the repulsive wall.
        .filter(|point| {
            built
                .receptor_sites
                .iter()
                .all(|(position, _)| (*point - *position).norm() > 2.5)
        })
        .collect();
    assert!(points.len() > 100);
    let scorer = built.scorer;
    let errors = [1.0, 0.5, 0.25].map(|spacing| {
        let grid = ReceptorGrid::build(&built, "hash", "policy", spacing).unwrap();
        let mut sum = 0.0;
        for site in &built.ligand_sites {
            for &point in &points {
                let direct: f64 = built
                    .receptor_sites
                    .iter()
                    .map(|(position, receptor)| {
                        scorer
                            .evaluate_profile_pair(
                                profile,
                                &site.site_at(point),
                                &receptor.site_at(*position),
                            )
                            .unwrap()
                            .energy
                    })
                    .sum();
                let interpolated = grid.evaluate_point(site.xs_type_id, point).unwrap().0;
                sum += (interpolated - direct).powi(2);
            }
        }
        (sum / (points.len() * built.ligand_sites.len()) as f64).sqrt()
    });
    println!(
        "{profile:?} grid RMS error at 1.0/0.5/0.25 A: {errors:?} over {} points",
        points.len()
    );
    assert!(errors[1] < 0.5 * errors[0], "{errors:?}");
    assert!(errors[2] < 0.5 * errors[1], "{errors:?}");
}

#[test]
fn reported_score_uses_effective_torsions_and_mode_reference() {
    let torsions = |molecule: &PreparedMolecule| TorsionAccounting {
        vina_effective_torsions: molecule.vina_effective_torsions,
        active_torsion_count: molecule.active_torsion_count,
        reported_torsdof: molecule.reported_torsdof,
    };
    let two: PreparedMolecule = fixture!("two_torsion_ligand");
    let tight = SearchBox::new(Vec3::new(2.0, -2.5, 2.0), Vec3::new(1.0, 1.0, 1.0)).unwrap();
    let value = system(&two, tight).evaluate_direct(&test_pose(2)).unwrap();
    assert!(value.breakdown.box_penalty > 0.0);
    let score = report_score(
        &value.breakdown,
        ReportingMode::ScoreOnly,
        torsions(&two),
        VINA_ROTATIONAL_WEIGHT,
    )
    .unwrap();
    assert_eq!(score.vina_effective_torsions, 1.5);
    assert_eq!(score.active_torsion_count, 2);
    assert_eq!(score.reported_torsdof, Some(1));
    assert!(
        (score.reported_score - value.breakdown.intermolecular / (1.0 + 0.05846 * 1.5)).abs()
            < 1e-12
    );

    let nested = nested_hinge();
    let built = system(&nested, wide_box());
    let best = built.evaluate_direct(&test_pose(2)).unwrap().breakdown;
    let mut other_pose = test_pose(2);
    other_pose.torsions = vec![2.4, 1.9];
    let other = built.evaluate_direct(&other_pose).unwrap().breakdown;
    assert!((best.intramolecular - other.intramolecular).abs() > 1e-3);
    let report =
        |mode| report_score(&other, mode, torsions(&nested), VINA_ROTATIONAL_WEIGHT).unwrap();
    let docking = report(ReportingMode::Docking {
        best_pose_intra_energy: best.intramolecular,
    });
    let alone = report(ReportingMode::ScoreOnly);
    let expected = (other.intramolecular - best.intramolecular) / docking.conformational_divisor;
    assert!((docking.reported_score - alone.reported_score - expected).abs() < 1e-12);
}

#[test]
fn identity_pose_overlap_is_singular_in_direct_mode_only() {
    // Both synthetic fixtures place an atom at the origin.
    let built = system(&fixture!("one_torsion_ligand"), wide_box());
    let pose = Pose::identity(1);
    assert!(matches!(
        built.evaluate_direct(&pose),
        Err(fd_core::EvalError::SingularGeometry(_))
    ));
    let grid = ReceptorGrid::build(&built, "hash", "policy", 0.5).unwrap();
    assert!(built.evaluate_grid(&grid, &pose).is_ok());
}

#[test]
fn roles_are_checked() {
    let receptor: PreparedMolecule = fixture!("mini_receptor");
    let ligand: PreparedMolecule = fixture!("rigid_ligand");
    for (first, second) in [(&ligand, &ligand), (&receptor, &receptor)] {
        assert!(matches!(
            build_molecular_system(first, second, wide_box(), VinaPairScorer::default()),
            Err(PrepareError::RoleMismatch { .. })
        ));
    }
}

#[test]
fn xs_atom_types_agree_one_to_one_with_scorer_site_types() {
    assert_eq!(XsAtomType::ALL.len(), 19);
    assert_eq!(ScorerSiteType::ALL.len(), 19);
    let vina = probe_parameters_for_profile(ScoringProfileId::Vina);
    assert_eq!(vina, XS_PROBE_PARAMETERS);
    for (id, (xs, site)) in XsAtomType::ALL.iter().zip(ScorerSiteType::ALL).enumerate() {
        assert_eq!(xs.scorer_site_type(), site, "{xs}");
        assert_eq!(*xs as usize, id);
        assert_eq!(xs.code(), site.code());
        assert_eq!(xs.to_string(), site.code());
        assert_eq!(site.code().parse::<ScorerSiteType>().unwrap(), site);
        assert_eq!(xs.code().parse::<XsAtomType>().unwrap(), *xs);
        assert_eq!(xs.hydrophobic(), site.hydrophobic(), "{xs}");
        assert_eq!(xs.donor(), site.donor(), "{xs}");
        assert_eq!(xs.acceptor(), site.acceptor(), "{xs}");
        assert_eq!(
            xs.profile_radius(ScoringProfileId::Vina),
            xs.radius_angstrom()
        );
        assert_eq!(vina[id].0, xs.radius_angstrom(), "{xs}");
        for profile in PROFILES {
            assert_eq!(
                xs_probe_radius(profile, id),
                Some(xs.profile_radius(profile)),
                "{xs}"
            );
        }
    }
    assert_eq!(xs_probe_radius(ScoringProfileId::Vina, 19), None);
}

#[test]
fn vinardo_radii_flow_into_every_site_and_weights_cannot_be_mixed() {
    assert_eq!(
        XsAtomType::CH.profile_radius(ScoringProfileId::Vinardo),
        2.0
    );
    assert_eq!(
        XsAtomType::NDA.profile_radius(ScoringProfileId::Vinardo),
        1.7
    );
    assert_eq!(
        XsAtomType::OA.profile_radius(ScoringProfileId::Vinardo),
        1.6
    );
    let molecule = hinge();
    let built = system_with_profile(&molecule, wide_box(), ScoringProfileId::Vinardo);
    let sites = built
        .receptor_sites
        .iter()
        .map(|(_, site)| site)
        .chain(&built.ligand_sites);
    for site in sites {
        let kind = XsAtomType::ALL[usize::from(site.xs_type_id)];
        assert_eq!(
            site.radius_angstrom,
            kind.profile_radius(ScoringProfileId::Vinardo)
        );
    }
    // Vina weights with Vinardo radii must not build or evaluate.
    let receptor: PreparedMolecule = fixture!("mini_receptor");
    let mixed = build_molecular_system_with_profile(
        &receptor,
        &molecule,
        wide_box(),
        VinaPairScorer::default(),
        ScoringProfileId::Vinardo,
    );
    assert!(matches!(mixed, Err(PrepareError::Scoring(_))));
    let mut tampered = built.clone();
    tampered.scorer = VinaPairScorer::default();
    assert!(tampered.evaluate_direct(&test_pose(1)).is_err());
    // Vina radii under the Vinardo tag are rejected too.
    let mut tampered = built.clone();
    tampered.ligand_sites[0] = XsSiteTemplate::from_type_id(0, 0).unwrap();
    assert!(tampered.validate().is_err());
    // The two profiles score the same geometry differently.
    let pose = test_pose(1);
    let vina = system(&molecule, wide_box())
        .evaluate_direct(&pose)
        .unwrap();
    let vinardo = built.evaluate_direct(&pose).unwrap();
    assert!((vina.breakdown.intermolecular - vinardo.breakdown.intermolecular).abs() > 1e-3);
}

#[test]
fn grids_do_not_cross_scoring_profiles() {
    let ligand: PreparedMolecule = fixture!("one_torsion_ligand");
    let [vina, vinardo] = PROFILES.map(|profile| system_with_profile(&ligand, wide_box(), profile));
    let build =
        |built: &MolecularSystem| ReceptorGrid::build(built, "hash", "policy", 0.5).unwrap();
    let (vina_grid, vinardo_grid) = (build(&vina), build(&vinardo));
    assert_eq!(vina_grid.scoring_profile(), ScoringProfileId::Vina);
    assert_eq!(vinardo_grid.scoring_profile(), ScoringProfileId::Vinardo);
    assert_ne!(vina_grid.key(), vinardo_grid.key());
    assert_eq!(
        vinardo_grid.key().scoring_profile,
        ScoringProfileId::Vinardo
    );
    let pose = Pose::identity(1);
    assert!(vina.evaluate_grid(&vina_grid, &pose).is_ok());
    assert!(vinardo.evaluate_grid(&vinardo_grid, &pose).is_ok());
    for (built, grid) in [(&vinardo, &vina_grid), (&vina, &vinardo_grid)] {
        assert!(matches!(
            built.evaluate_grid(grid, &pose),
            Err(fd_core::EvalError::InvalidInput(
                "grid and molecular system scoring profiles differ"
            ))
        ));
    }
    assert!(ReceptorGrid::build_with_profile(
        &vina,
        "hash",
        "policy",
        0.5,
        ScoringProfileId::Vinardo
    )
    .is_err());
}
