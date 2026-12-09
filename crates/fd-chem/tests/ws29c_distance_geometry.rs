#![forbid(unsafe_code)]

use fd_chem::gateway::DeclaredBondOrder as Order;
use fd_chem::native_embedding::*;
use fd_chem::stereo::{BondStereo, ChiralParity};
use fd_core::Vec3;

fn one(s: &str, seed: u64) -> Vec<Vec3> {
    let graph = parse_smiles(s).unwrap();
    let result = embed(
        &graph,
        EmbedOptions {
            seed,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("{s}: {e}"));
    result.conformers[0].coordinates.clone()
}

#[test]
fn source_order_expanded_hydrogens_and_valence() {
    let g = parse_smiles("CC(C)(Cl)Br").unwrap();
    assert_eq!(
        g.atoms().iter().map(|a| a.element).collect::<Vec<_>>(),
        ["C", "C", "C", "Cl", "Br", "H", "H", "H", "H", "H", "H"]
    );
    for (i, a) in g.atoms().iter().enumerate() {
        assert_eq!(
            a.origin,
            if i < 5 {
                Origin::Source(i)
            } else {
                Origin::AddedHydrogen {
                    parent: if i < 8 { 0 } else { 2 },
                }
            }
        );
    }
    for (s, n) in [
        ("B", 4),
        ("P", 4),
        ("S", 3),
        ("I", 2),
        ("C#N", 3),
        ("[OH-]", 2),
        ("[NH4+]", 5),
        ("[2H]O[2H]", 3),
    ] {
        assert_eq!(parse_smiles(s).unwrap().atoms().len(), n, "{s}");
    }
    let g = parse_smiles("[13CH3]C#N").unwrap();
    assert_eq!(g.atoms()[0].isotope, Some(13));
    assert_eq!(g.bonds()[1].order, Order::Triple);
}

#[test]
fn aromatic_and_ring_closure_identity() {
    for (s, heavy, hydrogens, rings) in [
        ("c1ccccc1", 6, 6, 1),
        ("c%10ccc2ccccc2c%10", 10, 8, 2),
        ("[nH+]1ccccc1", 6, 6, 1),
        ("[nH]1cccc1", 5, 5, 1),
        ("o1cccc1", 5, 4, 1),
        ("C0CCCCC0", 6, 12, 1),
        ("C%10CCCCC%10", 6, 12, 1),
    ] {
        let g = parse_smiles(s).unwrap();
        assert_eq!(g.atoms().len(), heavy + hydrogens, "{s}");
        assert_eq!(g.bonds().len(), heavy + hydrogens - 1 + rings);
        if s.contains('c') {
            assert!(g.atoms()[..heavy].iter().all(|a| a.aromatic));
        }
    }
    assert_eq!(
        parse_smiles("[nH+]1ccccc1").unwrap().atoms()[0].formal_charge,
        1
    );
}

#[test]
fn rejects_unsupported_state_and_malformed_grammar() {
    for s in [
        "",
        ".",
        "CC.O",
        "C>>C",
        "*",
        "[C;H3]",
        "[Fe]",
        "[C",
        "[CH3]",
        "C1CC",
        "CC(",
        "C()C",
        "C((C))",
        "C=(C)",
        "(CC)",
        "C1C1",
        "C11",
        "C%1C",
        "C-1CC=1",
        "C=O=",
        "C==O",
        "[C@TH1H](F)(Cl)Br",
        "F[C@](F)(Cl)Br",
        "F/C=C",
        "C/C",
        "FC=CF",
        "FC(Cl)(Br)I",
        r"C/C(\F)=C/C",
        "C=C=C",
        "C1:C:C:1",
        "c1cccc1",
        "c:c",
        "C(F)(F)(F)(F)F",
        "[O+9]",
        "[999999CH4]",
        "C |&1:0|",
    ] {
        assert!(parse_smiles(s).is_err(), "accepted {s}");
    }
    assert_eq!(
        parse_smiles(&"C".repeat(MAX_DG_ATOMS + 1)).unwrap_err(),
        Error::AtomLimit
    );
    assert_eq!(parse_smiles(&"C".repeat(85)).unwrap_err(), Error::AtomLimit);
    assert_eq!(parse_smiles(&"C".repeat(84)).unwrap().atoms().len(), 254);
}

const ETHANOL: &str = "ethanol
     RDKit          2D

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0
    1.0000    0.0000    0.0000 C   0  0
    2.0000    1.0000    0.0000 O   0  0
  1  2  1  0
  2  3  1  0
M  END
$$$$
";

const ALKENE: &str = "alkene
     RDKit          2D

  0  0  0  0  0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 4 3 0 0 0
M  V30 BEGIN ATOM
M  V30 1 F 0 1 0 0
M  V30 2 C 1 0 0 0 MASS=13
M  V30 3 C 2 0 0 0
M  V30 4 F 3 -1 0 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2
M  V30 2 2 2 3
M  V30 3 1 3 4
M  V30 END BOND
M  V30 END CTAB
M  END
$$$$
";

#[test]
fn sdf_both_dialects_share_the_ordered_graph_and_stereo() {
    let a = parse_sdf_2d(ETHANOL.as_bytes()).unwrap();
    let b = parse_smiles("CCO").unwrap();
    assert_eq!(a.atoms(), b.atoms());
    assert_eq!(a.bonds(), b.bonds());
    let a = parse_sdf_2d(ALKENE.as_bytes()).unwrap();
    let b = parse_smiles("F/[13CH]=C/F").unwrap();
    assert_eq!(a.atoms(), b.atoms());
    assert_eq!(a.bonds(), b.bonds());
    assert_eq!(a.stereo(), b.stereo());
    let ion = ETHANOL.replace("M  END", "M  CHG  1   3  -1\nM  END");
    assert_eq!(
        parse_sdf_2d(ion.as_bytes()).unwrap().atoms(),
        parse_smiles("CC[O-]").unwrap().atoms()
    );
    for input in [
        ETHANOL.replace("2D", "3D"),
        ETHANOL.replace("2D", "  "),
        ETHANOL.replace("0.0000 O", "1.0000 O"),
        ETHANOL.repeat(2),
        ETHANOL.replace("  2  3  1  0", "  2  3  1  4"),
        ETHANOL.replace("M  END", "M  RAD  1   1   2\nM  END"),
        ETHANOL
            .replace("  3  2  0", "  3  1  0")
            .replace("  2  3  1  0\n", ""),
        ALKENE.replace("F 3 -1", "F 3 0"),
        ALKENE.replace(
            "M  V30 END CTAB",
            "M  V30 BEGIN COLLECTION\nM  V30 END COLLECTION\nM  V30 END CTAB",
        ),
    ] {
        assert!(parse_sdf_2d(input.as_bytes()).is_err(), "{input}");
    }
}

fn determinant(p: &[Vec3], refs: [usize; 4]) -> f64 {
    let [a, b, c, d] = refs.map(|i| p[i]);
    (a - d).dot((b - d).cross(c - d))
}

#[test]
fn tetrahedral_handedness_survives_permutation_hydrogen_and_ring_slots() {
    // Common reference order F, Cl, Br, H, regardless of source order.
    for (s, refs, positive) in [
        ("F[C@H](Cl)Br", [0, 2, 3, 4], true),
        ("F[C@@H](Cl)Br", [0, 2, 3, 4], false),
        ("Cl[C@@H](F)Br", [2, 0, 3, 4], true),
        ("[C@H](F)(Cl)Br", [1, 2, 3, 4], false),
    ] {
        for seed in [5, 49] {
            assert_eq!(determinant(&one(s, seed), refs) > 0.0, positive, "{s}");
        }
    }
    let g = parse_smiles("N[C@]1(F)CCO1").unwrap();
    assert_eq!(g.stereo().tetrahedral_centers[0].neighbors, [0, 5, 2, 3]);
    assert_eq!(g.stereo().tetrahedral_centers[0].parity, ChiralParity::Ccw);
    assert!(determinant(&one("N[C@]1(F)CCO1", 17), [0, 5, 2, 3]) > 0.0);
}

#[test]
fn alkene_geometry_uses_references_at_both_ends() {
    for (s, trans) in [(r"F/C=C/F", true), (r"F/C=C\F", false), (r"F\C=C\F", true)] {
        let g = parse_smiles(s).unwrap();
        assert_eq!(
            g.stereo().double_bonds[0].stereo,
            if trans {
                BondStereo::Trans
            } else {
                BondStereo::Cis
            }
        );
        for seed in [3, 24] {
            let p = one(s, seed);
            let axis = p[2] - p[1];
            let a = axis.cross(p[0] - p[1]);
            let b = axis.cross(p[3] - p[2]);
            let cosine = a.dot(b) / (a.norm() * b.norm());
            assert!(if trans { cosine < -0.97 } else { cosine > 0.97 });
            assert!((1.30..1.38).contains(&axis.norm()));
        }
    }
}

#[test]
fn triangular_closure_propagates_both_ends_and_detects_conflict() {
    let mut b = DistanceBounds::new(4, 20.0).unwrap();
    b.constrain(0, 1, 1.0, 2.0).unwrap();
    b.constrain(1, 2, 10.0, 11.0).unwrap();
    b.constrain(2, 3, 1.0, 3.0).unwrap();
    let smoothed = b.smooth().unwrap();
    assert_eq!(smoothed.interval(0, 3), Some((5.0, 16.0)));
    assert_eq!(smoothed.interval(3, 0), smoothed.interval(0, 3));
    let mut b = DistanceBounds::new(3, 10.0).unwrap();
    b.constrain(0, 1, 1.0, 1.0).unwrap();
    b.constrain(1, 2, 1.0, 1.0).unwrap();
    b.constrain(0, 2, 3.0, 4.0).unwrap();
    assert!(b.smooth().is_err());
    assert!(DistanceBounds::new(257, 1.0).is_err());
    assert!(DistanceBounds::new(2, f64::MAX).unwrap().smooth().is_ok());
    assert!(DistanceBounds::new(3, f64::MAX).unwrap().smooth().is_err());
    assert!(DistanceBounds::new(2, f64::NAN).is_err());
}

#[test]
fn aromatic_planarity_bonds_and_nonbonded_floors() {
    for s in [
        "c1ccccc1",
        "c1ccc2ccccc2c1",
        "[nH+]1ccccc1",
        "CC(=O)N",
        "C=CC=C",
        "C1CCCCC1",
    ] {
        let g = parse_smiles(s).unwrap();
        let p = one(s, 42);
        let bounds = distance_bounds(&g).unwrap();
        for i in 0..p.len() {
            for j in 0..i {
                let d = (p[i] - p[j]).norm();
                let (lower, upper) = bounds.interval(i, j).unwrap();
                assert!((lower..=upper).contains(&d));
            }
        }
        if s.starts_with('c') {
            let normal = (p[1] - p[0])
                .cross(p[2] - p[0])
                .try_normalize(1e-6)
                .unwrap();
            for (i, a) in g.atoms().iter().enumerate().filter(|(_, a)| a.aromatic) {
                assert!((p[i] - p[0]).dot(normal).abs() < 0.075, "{s} {a:?}");
            }
            assert!((1.37..1.43).contains(&(p[1] - p[0]).norm()));
            assert!(
                (p[3] - p[0]).norm() > 2.65,
                "{s} distance {} interval {:?}",
                (p[3] - p[0]).norm(),
                bounds.interval(0, 3)
            );
        }
        if s == "CC(=O)N" || s == "C=CC=C" {
            assert!(determinant(&p, [0, 1, 2, 3]).abs() < 0.10);
        }
    }
}

#[test]
fn deterministic_members_are_independent_of_batch_and_scientifically_distinct() {
    let g = parse_smiles("CCCCC").unwrap();
    let options = EmbedOptions {
        seed: 1234,
        requested: 2,
        max_attempts: 12,
        rmsd_cutoff: 0.15,
        ..Default::default()
    };
    let result = embed(&g, options).unwrap();
    assert_eq!(result.shortfall, 0);
    assert_eq!(embed(&g, options).unwrap(), result);
    for c in &result.conformers {
        assert!((c.coordinates[0] - c.coordinates[4]).norm() >= 2.0 * 1.70 * 0.83);
        let replay = embed(
            &g,
            EmbedOptions {
                first_member: c.member_id,
                max_attempts: 1,
                requested: 1,
                ..options
            },
        )
        .unwrap();
        assert_eq!(c, &replay.conformers[0]);
        for (a, b) in c.coordinates.iter().zip(&replay.conformers[0].coordinates) {
            assert_eq!(
                [a.x, a.y, a.z].map(f64::to_bits),
                [b.x, b.y, b.z].map(f64::to_bits)
            );
        }
    }
    let other = one("CCCCC", 82);
    assert!(aligned_rmsd(&result.conformers[0].coordinates[..5], &other[..5]).unwrap() > 0.01);
    assert!(
        aligned_rmsd(
            &result.conformers[0].coordinates[..5],
            &result.conformers[1].coordinates[..5]
        )
        .unwrap()
            >= 0.15
    );
}

#[test]
fn proper_rotation_alignment_preserves_mirror_difference() {
    let a = [
        Vec3::ZERO,
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 3.0),
    ];
    assert!(
        aligned_rmsd(&a, &a.map(|v| Vec3::new(4.0 - v.y, 2.0 + v.x, 1.0 + v.z))).unwrap() < 1e-10
    );
    assert!(aligned_rmsd(&a, &a.map(|v| Vec3::new(-v.x, v.y, v.z))).unwrap() > 0.4);
    assert!(aligned_rmsd(&[], &[]).is_err());
}

#[test]
fn budgets_report_shortfall_duplicates_and_zero_success() {
    let g = parse_smiles("C").unwrap();
    let r = embed(
        &g,
        EmbedOptions {
            requested: 4,
            max_attempts: 3,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        (
            r.attempted,
            r.conformers.len(),
            r.rejected.duplicate,
            r.shortfall
        ),
        (3, 1, 2, 3)
    );
    assert!(matches!(
        embed(
            &g,
            EmbedOptions {
                max_attempts: 0,
                ..Default::default()
            }
        ),
        Err(Error::NoConformers { attempted: 0, .. })
    ));
    let g = parse_smiles("[Cl-]").unwrap();
    assert!(matches!(
        embed(
            &g,
            EmbedOptions {
                max_attempts: 2,
                ..Default::default()
            }
        ),
        Err(Error::NoConformers {
            attempted: 2,
            rejected: Rejections { metric: 2, .. }
        })
    ));
    assert!(embed(
        &g,
        EmbedOptions {
            max_attempts: 65,
            ..Default::default()
        }
    )
    .is_err());
}

#[test]
fn sdf_wedge_and_ctfile_parity_must_agree() {
    // With F toward the viewer, the ordered remaining frame Cl, Br, H
    // is anticlockwise. Source order at the center is F, Cl, Br, H.
    let wedge = ALKENE
        .replace("4 3 0 0 0", "4 3 0 0 1")
        .replace("1 F 0 1", "1 F 1 0")
        .replace("2 C 1 0 0 0 MASS=13", "2 C 0 0 0 0 CFG=2")
        .replace("3 C 2 0", "3 Cl -1 1")
        .replace("4 F 3 -1", "4 Br -1 -1")
        .replace("1 1 1 2", "1 1 2 1 CFG=1")
        .replace("2 2 2 3", "2 1 2 3")
        .replace("3 1 3 4", "3 1 2 4");
    let g = parse_sdf_2d(wedge.as_bytes()).unwrap();
    let p = embed(&g, EmbedOptions::default()).unwrap();
    assert!(determinant(&p.conformers[0].coordinates, [0, 2, 3, 4]) > 0.0);
    for bad in [
        wedge.replace("CFG=2", "CFG=1"),
        wedge.replace("CFG=2", "CFG=3"),
        wedge.replace("4 3 0 0 1", "4 3 0 0 0"),
        wedge.replace(" CFG=1", ""),
    ] {
        assert!(parse_sdf_2d(bad.as_bytes()).is_err());
    }
}

#[test]
fn unresolved_ring_and_heteroatom_stereo_fails_closed() {
    for s in [
        "CC1CCC(C)CC1",
        "C1CCC2CCCCC2C1",
        "CC=NC",
        "C1=CCCCCCC1",
        r"C/1=C\CCCC1",
    ] {
        assert!(parse_smiles(s).is_err(), "{s}");
    }
    let small = parse_smiles("C1=CCCCC1").unwrap();
    assert_eq!(small.stereo().double_bonds[0].stereo, BondStereo::Cis);
    assert_eq!(parse_smiles("CC1CCCCC1").unwrap().atoms().len(), 21);
}

#[test]
fn conjugated_carbonyl_and_terminal_alkene_keep_stereogenic_ez_labels() {
    for smiles in [
        "C/C=C/C(=O)O",
        "O=C/C=C/c1ccccc1",
        "C=C/C=C/C",
        "CN(C)C/C=C/C(=O)Nc1ccccc1",
    ] {
        let g = parse_smiles(smiles).unwrap();
        assert_eq!(g.stereo().double_bonds.len(), 1, "{smiles}");
        assert_eq!(
            g.stereo().double_bonds[0].stereo,
            BondStereo::Trans,
            "{smiles}"
        );
    }
    let cis = parse_smiles(r"C\C=C/C(=O)O").unwrap();
    assert_eq!(cis.stereo().double_bonds[0].stereo, BondStereo::Cis);
    assert!(parse_smiles("C/C=C").is_err());
}
