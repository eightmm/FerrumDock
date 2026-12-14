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
        ("CS", 6),
        ("CI", 5),
        ("C#N", 3),
        ("C[O-]", 5),
        ("C[NH3+]", 8),
        ("[2H]OC", 6),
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
        "CB",
        "CP",
        "S",
        "I",
        "[Cl-]",
        "[OH-]",
        "[NH4+]",
        "[2H]O[2H]",
        "[CH2-]C",
        "C[OH2+]",
        "C[NH-]",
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
    let g = parse_smiles("C1CCCCCCC1").unwrap();
    assert!(matches!(
        embed(
            &g,
            EmbedOptions {
                seed: 2,
                max_attempts: 1,
                ..Default::default()
            }
        ),
        Err(Error::NoConformers {
            attempted: 1,
            rejected: Rejections { geometry: 1, .. }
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

#[test]
fn unassigned_tetrahedron_with_stereo_distinct_branches_is_rejected() {
    // The configurations at C2 and C4 leave C3 unresolved between xylitol
    // and ribitol. Its two CH(OH)CH2OH arms have identical connectivity.
    let cases = [
        "OC[C@H](O)C(O)[C@H](O)CO",
        "F[C@H](Cl)CC(O)C[C@H](Cl)F",
        r"C/C=C/C(O)/C=C\C",
    ];
    for smiles in cases {
        assert_eq!(
            parse_smiles(smiles).unwrap_err(),
            Error::Input("unresolved tetrahedral substituent stereochemistry"),
            "{smiles}"
        );
    }
}

#[test]
fn achiral_branches_and_symmetry_outside_stereo_are_preserved() {
    for smiles in ["CC(C)O", "F[C@H](Cl)CCO", "F[C@H](Cl)CC(C)C", r"C/C=C/CC"] {
        assert!(parse_smiles(smiles).is_ok(), "{smiles}");
    }
}

#[test]
fn central_double_bond_with_stereo_distinct_arms_fails_closed() {
    let unspecified = r"C/C=C/C(=C(F)Cl)/C=C\C";
    assert_eq!(
        parse_smiles(unspecified).unwrap_err(),
        Error::Input("unresolved alkene substituent stereochemistry")
    );
    let terminal = parse_smiles(r"C/C=C/C(=C)/C=C\C").unwrap();
    assert_eq!(terminal.stereo().double_bonds.len(), 2);
}

#[test]
fn early_explicit_hydrogen_keeps_its_ctfile_parity_slot() {
    let early_h = "halomethane
     FerrumDock     2D

  0  0  0  0  0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 5 4 0 0 1
M  V30 BEGIN ATOM
M  V30 1 H 0 -1 0 0
M  V30 2 F 1 0 0 0
M  V30 3 C 0 0 0 0 CFG=1
M  V30 4 Cl 0 1 0 0
M  V30 5 Br -1 0 0 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 3 1
M  V30 2 1 3 2 CFG=1
M  V30 3 1 3 4
M  V30 4 1 3 5
M  V30 END BOND
M  V30 END CTAB
M  END
$$$$
";
    let graph = parse_sdf_2d(early_h.as_bytes()).unwrap();
    let center = &graph.stereo().tetrahedral_centers[0];
    assert_eq!(center.neighbors, [0, 1, 3, 4]);
    assert_eq!(center.parity, ChiralParity::Cw);
    let e = embed(&graph, EmbedOptions::default()).unwrap();
    assert!(determinant(&e.conformers[0].coordinates, [0, 1, 3, 4]) < 0.);
    for bad in [
        early_h.replace("0 0 CFG=1", "0 0 CFG=2"),
        early_h.replace(
            "1 1 3 1\nM  V30 2 1 3 2 CFG=1",
            "1 1 3 2 CFG=1\nM  V30 2 1 3 1",
        ),
    ] {
        assert!(parse_sdf_2d(bad.as_bytes()).is_err());
    }
}

#[test]
fn benzene_declarations_share_perceived_geometry_and_preparation() {
    use fd_chem::gateway::Declared;
    use fd_chem::native_ligand::NativeProfile;
    use fd_scoring::ad4::Ad4AtomType;

    let base = parse_smiles("c1ccccc1").unwrap();
    let kekule = parse_smiles("C1=CC=CC=C1").unwrap();
    let bounds = distance_bounds(&base).unwrap();
    let sdf = "benzene
     FerrumDock     2D

  0  0  0  0  0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 6 6 0 0 0
M  V30 BEGIN ATOM
M  V30 1 C 1 0 0 0
M  V30 2 C 0.5 0.866 0 0
M  V30 3 C -0.5 0.866 0 0
M  V30 4 C -1 0 0 0
M  V30 5 C -0.5 -0.866 0 0
M  V30 6 C 0.5 -0.866 0 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 4 1 2
M  V30 2 4 2 3
M  V30 3 4 3 4
M  V30 4 4 4 5
M  V30 5 4 5 6
M  V30 6 4 6 1
M  V30 END BOND
M  V30 END CTAB
M  END
$$$$
";
    let type4 = parse_sdf_2d(sdf.as_bytes()).unwrap();
    let EmbeddingSource::Sdf(state) = type4.source() else {
        panic!("lost CTfile source")
    };
    assert!(state
        .bonds
        .iter()
        .all(|b| b.order == Declared::Known(Order::Aromatic)));
    let EmbeddingSource::Smiles { state, .. } = kekule.source() else {
        panic!("lost SMILES source")
    };
    assert_eq!(
        state
            .bonds
            .iter()
            .filter(|b| b.order == Declared::Known(Order::Double))
            .count(),
        3
    );
    for graph in [&base, &kekule, &type4] {
        assert_eq!(graph.atoms(), base.atoms());
        assert!(graph.stereo().double_bonds.is_empty());
        assert_eq!(graph.perception().len(), 6);
        assert!(graph.perception().iter().all(|b| b.aromatic && b.ring));
        let current = distance_bounds(graph).unwrap();
        for i in 0..graph.atoms().len() {
            for j in 0..i {
                assert_eq!(current.interval(i, j), bounds.interval(i, j));
            }
        }
        let ensemble = embed(graph, EmbedOptions::default()).unwrap();
        let prep = ensemble.conformers[0]
            .prepare(graph, NativeProfile::Ad4)
            .unwrap();
        let sites = prep.prepared.ad4_sites().unwrap();
        assert_eq!(sites.len(), 6);
        assert!(sites
            .iter()
            .all(|s| s.atom_type == Ad4AtomType::A && s.charge.abs() < 1e-12));
        assert_eq!(prep.prepared.torsions().active, 0);
    }
}

#[test]
fn nitrile_and_alkyne_conformers_retain_native_ad4_sites_and_rotors() {
    use fd_chem::native_ligand::{NativeProfile, PartialChargeModel};
    use fd_scoring::ad4::Ad4AtomType::{C, NA};

    // United-atom references from RDKit 2026.09.3 / Meeko 0.8.0, source order.
    let nitrile = [
        0.020009353931264,
        0.116514811597309,
        0.061834240590865,
        -0.198358406119438,
    ];
    let alkyne = [
        0.004731850751379,
        0.009558407223066,
        0.089043508342666,
        -0.103333766317111,
        -0.103333766317111,
        0.089043508342666,
        0.009558407223066,
        0.004731850751379,
    ];
    for (smiles, types, charges, axes) in [
        ("CCC#N", &[C, C, C, NA][..], &nitrile[..], &[][..]),
        ("CCCC#CCCC", &[C; 8][..], &alkyne[..], &[[1, 2], [5, 6]][..]),
    ] {
        let graph = parse_smiles(smiles).unwrap();
        let ensemble = embed(&graph, EmbedOptions::default()).unwrap();
        let prep = ensemble.conformers[0]
            .prepare(&graph, NativeProfile::Ad4)
            .unwrap();
        assert_eq!(prep.charges.model, PartialChargeModel::RdkitGasteiger12V1);
        let sites = prep.prepared.ad4_sites().unwrap();
        assert_eq!(sites.len(), types.len());
        for ((site, ty), q) in sites.iter().zip(types).zip(charges) {
            assert_eq!(site.atom_type, *ty);
            assert!((site.charge - q).abs() < 1e-12, "{smiles}: {site:?} vs {q}");
        }
        let mut joints: Vec<_> = prep
            .prepared
            .kinematics()
            .joints()
            .iter()
            .map(|j| {
                let mut ends = [j.parent_atom, j.child_atom];
                ends.sort_unstable();
                ends
            })
            .collect();
        joints.sort_unstable();
        assert_eq!(joints, axes);
        let torsions = prep.prepared.torsions();
        assert_eq!(
            (torsions.active, torsions.torsdof),
            (axes.len(), axes.len())
        );
    }
}

#[test]
fn handoff_validates_graph_identity_and_conformer_coordinates() {
    use fd_chem::native_ligand::NativeProfile;
    let original = parse_smiles("F[C@H](Cl)Br").unwrap();
    let opposite = parse_smiles("F[C@@H](Cl)Br").unwrap();
    assert_eq!(original.atoms(), opposite.atoms());
    let mut ensemble = embed(&original, EmbedOptions::default()).unwrap();
    let conformer = &mut ensemble.conformers[0];
    assert!(matches!(
        conformer.prepare(&opposite, NativeProfile::Vina),
        Err(Error::Input(_))
    ));
    for atom in &mut conformer.coordinates {
        atom.x = -atom.x;
    }
    assert!(matches!(
        conformer.prepare(&original, NativeProfile::Vina),
        Err(Error::Geometry(_))
    ));
}

#[test]
fn isotope_stereo_uses_native_default_mass_equivalence() {
    assert!(parse_smiles("[1H][C@H](F)Cl").is_err());
    let graph = parse_smiles("[2H][C@H](F)Cl").unwrap();
    assert_eq!(graph.atoms()[0].isotope, Some(2));
    assert_eq!(graph.stereo().tetrahedral_centers.len(), 1);
    assert!(parse_smiles("[2H]C(F)Cl").is_err());
}

#[test]
fn embedded_smiles_adapts_directly_to_prepared_vina_molecule() {
    use fd_chem::gateway::AtomId;
    use fd_chem::native_ligand::{NativeAtomId, NativeProfile};
    use fd_chem::{sha256_hex, Element};

    let text = "N[C@@H](C)C(=O)O";
    let graph = parse_smiles(text).unwrap();
    let options = EmbedOptions {
        seed: 11,
        first_member: 3,
        ..Default::default()
    };
    let ensemble = embed(&graph, options).unwrap();
    let conformer = &ensemble.conformers[0];
    let member = conformer
        .prepared_molecule(&graph, NativeProfile::Vina)
        .unwrap();
    let molecule = &member.molecule;

    // Deterministic replay with an independently constructed graph.
    let replay = embed(&parse_smiles(text).unwrap(), options).unwrap();
    assert_eq!(replay.conformers[0], *conformer);
    assert_eq!(
        member,
        replay.conformers[0]
            .prepared_molecule(&graph, NativeProfile::Vina)
            .unwrap()
    );

    // Raw SMILES digest, source state, member identity and graph authority.
    let provenance = &molecule.provenance;
    assert_eq!(provenance.input_sha256, sha256_hex(text.as_bytes()));
    assert_eq!(provenance.molecule_id, graph.source().state_id());
    assert_eq!(provenance.schema_version, EMBEDDED_SMILES_SCHEMA);
    assert_ne!(provenance.schema_version, "native-sdf-graph-v1");
    assert!(provenance
        .preparation_options
        .contains(&format!("graph={EMBEDDED_SMILES_SCHEMA}")));
    assert_eq!(
        (member.member_id, member.member_seed),
        (3, conformer.member_seed)
    );
    assert_eq!(
        provenance.bond_source,
        fd_chem::BondSource::AuthoritativeGraph
    );
    assert!(provenance.preparation_options.contains(&format!(
        "member_id={} member_seed={}",
        conformer.member_id, conformer.member_seed
    )));
    assert!(provenance
        .preparation_options
        .contains(&format!("hydrogen_geometry={PROFILE_ID} ")));
    assert!(!provenance.preparation_options.contains("native-local-h-v1"));
    assert_eq!(conformer.member_id, 3);
    assert_eq!(molecule.reported_torsdof, None);

    // Source heavy atoms keep order and ids; only polar H are retained.
    let heavy = graph.atoms().iter().filter(|a| a.element != "H").count();
    for (i, atom) in molecule.atoms[..heavy].iter().enumerate() {
        assert_eq!(atom.raw.id, NativeAtomId::Source(AtomId(i + 1)));
        assert!(atom.raw.position_angstrom == conformer.coordinates[i]);
    }
    let polar: Vec<_> = molecule.atoms[heavy..].iter().collect();
    assert_eq!(polar.len(), 3, "NH2 and OH hydrogens only");
    for atom in polar {
        assert_eq!(atom.element, Element::H);
        let NativeAtomId::GeneratedHydrogen { parent, ordinal } = atom.raw.id else {
            panic!("embedded hydrogen must be generated")
        };
        assert!(ordinal >= 1);
        assert_eq!(atom.retained_parent_serial, Some(parent.0 as u32));
        assert!(matches!(
            molecule.atoms[parent.0 - 1].element,
            Element::N | Element::O
        ));
    }

    // Authoritative stereo still indexes the explicit-H graph and resolves to
    // retained source atoms.
    let [center] = graph.stereo().tetrahedral_centers.as_slice() else {
        panic!("expected one stereocenter")
    };
    assert_eq!(
        molecule.atoms[center.center_atom].raw.id,
        NativeAtomId::Source(AtomId(center.center_atom + 1))
    );

    // Full H/charge ledgers and the explicit-H id map travel with the member.
    assert_eq!(member.stereo_atom_ids.len(), graph.atoms().len());
    assert_eq!(
        member.stereo_atom_ids[center.center_atom],
        molecule.atoms[center.center_atom].raw.id
    );
    assert_eq!(member.hydrogens.len(), graph.atoms().len() - heavy);
    assert_eq!(
        member
            .hydrogens
            .iter()
            .filter(|h| h.prepared_index.is_some())
            .count(),
        3
    );
    assert!(member.hydrogens.iter().any(|h| h.prepared_index.is_none()));
    assert_eq!(
        member.charges.model,
        fd_chem::native_ligand::PartialChargeModel::RdkitGasteiger12V1
    );
    molecule.to_kinematics().unwrap();
    assert_eq!(molecule.active_torsion_count, molecule.branches.len());
}

#[test]
fn embedded_adapter_rejects_foreign_unsupported_and_invalid_inputs() {
    use fd_chem::native_ligand::NativeProfile;

    let original = parse_smiles("F[C@H](Cl)Br").unwrap();
    let opposite = parse_smiles("F[C@@H](Cl)Br").unwrap();
    let mut ensemble = embed(&original, EmbedOptions::default()).unwrap();
    let conformer = &mut ensemble.conformers[0];
    conformer
        .prepared_molecule(&original, NativeProfile::Vina)
        .unwrap();
    for profile in [
        NativeProfile::Vinardo,
        NativeProfile::Ad4,
        NativeProfile::FerrumS0,
    ] {
        assert!(matches!(
            conformer.prepared_molecule(&original, profile),
            Err(Error::Input(_))
        ));
    }
    assert!(matches!(
        conformer.prepared_molecule(&opposite, NativeProfile::Vina),
        Err(Error::Input(_))
    ));
    let sdf = parse_sdf_2d(ETHANOL.as_bytes()).unwrap();
    let sdf_conformer = embed(&sdf, EmbedOptions::default())
        .unwrap()
        .conformers
        .remove(0);
    assert!(matches!(
        sdf_conformer.prepared_molecule(&sdf, NativeProfile::Vina),
        Err(Error::Input(_))
    ));
    for atom in &mut conformer.coordinates {
        atom.x = -atom.x;
    }
    assert!(matches!(
        conformer.prepared_molecule(&original, NativeProfile::Vina),
        Err(Error::Geometry(_))
    ));
    conformer.coordinates.pop();
    assert!(matches!(
        conformer.prepared_molecule(&original, NativeProfile::Vina),
        Err(Error::Geometry(_))
    ));
}

fn vec3_bits(v: Vec3) -> [u64; 3] {
    [v.x, v.y, v.z].map(f64::to_bits)
}

fn assert_prepared_member_bitwise_eq(left: &PreparedMember, right: &PreparedMember) {
    assert_eq!(left.source_state_id(), right.source_state_id());
    assert_eq!(left.chemical_graph_id(), right.chemical_graph_id());
    assert_eq!(left.member_id, right.member_id);
    assert_eq!(left.member_seed, right.member_seed);
    assert_eq!(left.refinement_steps, right.refinement_steps);
    assert_eq!(left.profile, right.profile);
    assert_eq!(left.coordinates.len(), right.coordinates.len());
    for (&a, &b) in left.coordinates.iter().zip(&right.coordinates) {
        assert_eq!(vec3_bits(a), vec3_bits(b));
    }
    assert_eq!(left.preparation.charges, right.preparation.charges);
    assert_eq!(
        left.preparation.hydrogens.len(),
        right.preparation.hydrogens.len()
    );
    for (a, b) in left
        .preparation
        .hydrogens
        .iter()
        .zip(&right.preparation.hydrogens)
    {
        assert_eq!(a.atom, b.atom);
        assert_eq!(a.parent, b.parent);
        assert_eq!(a.isotope, b.isotope);
        assert_eq!(a.prepared_index, b.prepared_index);
        assert_eq!(
            vec3_bits(a.position_angstrom),
            vec3_bits(b.position_angstrom)
        );
        assert_eq!(
            a.transferred_charge_e.to_bits(),
            b.transferred_charge_e.to_bits()
        );
    }
    let (ls, rs) = (&left.preparation.prepared, &right.preparation.prepared);
    assert_eq!(ls.atoms().len(), rs.atoms().len());
    for (a, b) in ls.atoms().iter().zip(rs.atoms()) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.element, b.element);
        assert_eq!(a.formal_charge, b.formal_charge);
        assert_eq!(a.isotope, b.isotope);
        assert_eq!(a.rigid_fragment, b.rigid_fragment);
        assert_eq!(a.partial_charge_e.to_bits(), b.partial_charge_e.to_bits());
        assert_eq!(
            vec3_bits(a.position_angstrom),
            vec3_bits(b.position_angstrom)
        );
    }
    assert_eq!(ls.bonds(), rs.bonds());
    assert_eq!(ls.root_atoms(), rs.root_atoms());
    assert_eq!(ls.torsions(), rs.torsions());
    assert_eq!(ls.bonded_exclusions(), rs.bonded_exclusions());
    assert_eq!(ls.kinematics().joints(), rs.kinematics().joints());
    assert_eq!(
        vec3_bits(ls.kinematics().pivot_ref()),
        vec3_bits(rs.kinematics().pivot_ref())
    );
    for (&a, &b) in ls
        .kinematics()
        .reference_coords()
        .iter()
        .zip(rs.kinematics().reference_coords())
    {
        assert_eq!(vec3_bits(a), vec3_bits(b));
    }
    assert_eq!(ls.xs_types(), rs.xs_types());
    assert_eq!(ls.ad4_sites(), rs.ad4_sites());
    assert_eq!(ls.ferrum_sites(), rs.ferrum_sites());
}

#[test]
fn prepared_ensemble_retains_deterministic_multi_member_receipts_without_quantization() {
    use fd_chem::native_ligand::{NativeAtomId, NativeProfile};

    let pentane = parse_smiles("CCCCC").unwrap();
    let expected_graph_id = pentane.chemical_graph_id().unwrap();
    let options = EmbedOptions {
        seed: 1234,
        first_member: 10,
        requested: 3,
        max_attempts: 16,
        rmsd_cutoff: 0.15,
    };
    let embedded = embed(&pentane, options).unwrap();
    assert_eq!(embedded.conformers.len(), 3);
    assert_eq!(embedded.shortfall, 0);

    for profile in [
        NativeProfile::Vina,
        NativeProfile::Vinardo,
        NativeProfile::Ad4,
        NativeProfile::FerrumS0,
    ] {
        let prepared = embed_and_prepare(&pentane, options, profile).unwrap();
        let via_ensemble = embedded.prepare(&pentane, profile).unwrap();
        assert_eq!(prepared.source_state_id(), pentane.source().state_id());
        assert_eq!(via_ensemble.source_state_id(), pentane.source().state_id());
        assert_eq!(prepared.chemical_graph_id(), expected_graph_id);
        assert_eq!(via_ensemble.chemical_graph_id(), expected_graph_id);
        assert_eq!(prepared.profile, profile);
        assert_eq!(prepared.requested, 3);
        assert_eq!(prepared.attempted, embedded.attempted);
        assert_eq!(prepared.rejected, embedded.rejected);
        assert!(prepared.preparation_failures.is_empty());
        assert_eq!(prepared.shortfall, 0);
        assert_eq!(prepared.accounted_attempts(), prepared.attempted);
        assert_eq!(prepared.members.len(), 3);
        assert!(prepared
            .members
            .windows(2)
            .all(|w| w[0].member_id < w[1].member_id));

        let ref_member = &prepared.members[0];
        for ((member, from_ensemble), conformer) in prepared
            .members
            .iter()
            .zip(&via_ensemble.members)
            .zip(&embedded.conformers)
        {
            assert_prepared_member_bitwise_eq(member, from_ensemble);
            assert_eq!(member.source_state_id(), pentane.source().state_id());
            assert_eq!(member.chemical_graph_id(), expected_graph_id);
            assert_eq!(member.member_id, conformer.member_id);
            assert_eq!(member.member_seed, conformer.member_seed);
            assert_eq!(member.refinement_steps, conformer.refinement_steps);

            // Single-member replay by logical member_id reproduces the exact receipt.
            let replay = embed_and_prepare(
                &pentane,
                EmbedOptions {
                    first_member: member.member_id,
                    requested: 1,
                    max_attempts: 1,
                    ..options
                },
                profile,
            )
            .unwrap();
            assert_eq!(replay.members.len(), 1);
            assert_prepared_member_bitwise_eq(member, &replay.members[0]);

            // Direct Conformer::prepare produces the exact same typed preparation.
            let single = conformer.prepare(&pentane, profile).unwrap();
            assert_eq!(member.preparation.charges, single.charges);

            // Every member shares topology, typing, charges, kinematics tree and exclusions.
            let (sys, ref_sys) = (
                &member.preparation.prepared,
                &ref_member.preparation.prepared,
            );
            assert_eq!(member.preparation.charges, ref_member.preparation.charges);
            assert_eq!(sys.bonds(), ref_sys.bonds());
            assert_eq!(sys.root_atoms(), ref_sys.root_atoms());
            assert_eq!(sys.torsions(), ref_sys.torsions());
            assert_eq!(sys.bonded_exclusions(), ref_sys.bonded_exclusions());
            assert_eq!(sys.kinematics().joints(), ref_sys.kinematics().joints());
            assert_eq!(sys.xs_types(), ref_sys.xs_types());
            assert_eq!(
                sys.atoms()
                    .iter()
                    .map(|a| (
                        a.id,
                        a.element,
                        a.formal_charge,
                        a.isotope,
                        a.partial_charge_e.to_bits()
                    ))
                    .collect::<Vec<_>>(),
                ref_sys
                    .atoms()
                    .iter()
                    .map(|a| (
                        a.id,
                        a.element,
                        a.formal_charge,
                        a.isotope,
                        a.partial_charge_e.to_bits()
                    ))
                    .collect::<Vec<_>>(),
            );

            // Coordinates retain full FP64 values from embedding without 3-decimal PDBQT rounding.
            let mut has_sub_millangstrom_precision = false;
            for atom in sys.atoms() {
                if let NativeAtomId::Source(id) = atom.id {
                    let expected = member.coordinates[id.0 - 1];
                    assert_eq!(vec3_bits(atom.position_angstrom), vec3_bits(expected));
                    let rounded = Vec3::new(
                        (expected.x * 1e3).round() * 1e-3,
                        (expected.y * 1e3).round() * 1e-3,
                        (expected.z * 1e3).round() * 1e-3,
                    );
                    if vec3_bits(atom.position_angstrom) != vec3_bits(rounded) {
                        has_sub_millangstrom_precision = true;
                    }
                }
            }
            assert!(has_sub_millangstrom_precision);
        }

        // Retained prepared members remain geometrically distinct.
        for i in 0..prepared.members.len() {
            for j in 0..i {
                let a: Vec<_> = prepared.members[i].preparation.prepared.atoms()[..5]
                    .iter()
                    .map(|atom| atom.position_angstrom)
                    .collect();
                let b: Vec<_> = prepared.members[j].preparation.prepared.atoms()[..5]
                    .iter()
                    .map(|atom| atom.position_angstrom)
                    .collect();
                assert!(aligned_rmsd(&a, &b).unwrap() >= options.rmsd_cutoff);
            }
        }
    }

    // 2D SDF fixture preserves CTfile source_state_id, chemical_graph_id and polar-H retention across members.
    let ethanol_2d = parse_sdf_2d(ETHANOL.as_bytes()).unwrap();
    let ethanol_ens = embed_and_prepare(
        &ethanol_2d,
        EmbedOptions {
            seed: 77,
            requested: 2,
            max_attempts: 12,
            rmsd_cutoff: 0.05,
            ..Default::default()
        },
        NativeProfile::Vina,
    )
    .unwrap();
    assert_eq!(
        ethanol_ens.source_state_id(),
        ethanol_2d.source().state_id()
    );
    assert_eq!(
        ethanol_ens.chemical_graph_id(),
        ethanol_2d.chemical_graph_id().unwrap()
    );
    assert!(ethanol_ens.members.len() >= 2);
    for m in &ethanol_ens.members {
        // United-atom ethanol retains C, C, O plus the polar hydroxyl H (4 atoms).
        assert_eq!(m.preparation.prepared.atoms().len(), 4);
        assert_eq!(m.preparation.hydrogens.len(), 6);
        assert_eq!(
            m.preparation
                .hydrogens
                .iter()
                .filter(|h| h.prepared_index.is_some())
                .count(),
            1
        );
    }
}

#[test]
fn prepared_ensemble_separates_member_preparation_failures_without_renumbering() {
    use fd_chem::native_ligand::NativeProfile;

    let chiral = parse_smiles("F[C@H](Cl)CCO").unwrap();
    let options = EmbedOptions {
        seed: 314,
        first_member: 5,
        requested: 3,
        max_attempts: 16,
        rmsd_cutoff: 0.10,
    };
    let clean_ensemble = embed(&chiral, options).unwrap();
    assert_eq!(clean_ensemble.conformers.len(), 3);
    let clean_prepared = clean_ensemble
        .prepare(&chiral, NativeProfile::Vina)
        .unwrap();
    let original_ids: Vec<u64> = clean_ensemble
        .conformers
        .iter()
        .map(|c| c.member_id)
        .collect();
    let original_seeds: Vec<u64> = clean_ensemble
        .conformers
        .iter()
        .map(|c| c.member_seed)
        .collect();

    // Invert stereochemistry on the middle member: surviving members 0 and 2 keep
    // their exact member_id, member_seed and prepared receipts without renumbering.
    let mut middle_corrupted = clean_ensemble.clone();
    for p in &mut middle_corrupted.conformers[1].coordinates {
        p.x = -p.x;
    }
    let partial = middle_corrupted
        .prepare(&chiral, NativeProfile::Vina)
        .unwrap();
    assert_eq!(partial.source_state_id(), chiral.source().state_id());
    assert_eq!(
        partial.chemical_graph_id(),
        chiral.chemical_graph_id().unwrap()
    );
    assert_eq!(partial.requested, 3);
    assert_eq!(partial.attempted, clean_ensemble.attempted);
    assert_eq!(partial.rejected, clean_ensemble.rejected);
    assert_eq!(partial.shortfall, clean_ensemble.shortfall + 1);
    assert_eq!(partial.members.len(), 2);
    assert_eq!(partial.members[0].member_id, original_ids[0]);
    assert_eq!(partial.members[1].member_id, original_ids[2]);
    assert_eq!(partial.members[0].member_seed, original_seeds[0]);
    assert_eq!(partial.members[1].member_seed, original_seeds[2]);
    assert_prepared_member_bitwise_eq(&partial.members[0], &clean_prepared.members[0]);
    assert_prepared_member_bitwise_eq(&partial.members[1], &clean_prepared.members[2]);
    assert_eq!(partial.preparation_failures.len(), 1);
    assert_eq!(partial.preparation_failures[0].member_id, original_ids[1]);
    assert_eq!(
        partial.preparation_failures[0].member_seed,
        original_seeds[1]
    );
    assert!(matches!(
        partial.preparation_failures[0].error,
        Error::Geometry(_)
    ));
    assert_eq!(partial.accounted_attempts(), partial.attempted);

    // Rigid translation past the 1e6 Å native finite-coordinate domain passes
    // internal DG distance/stereo checks and fails inside native_ligand preparation.
    let mut chemistry_corrupted = clean_ensemble.clone();
    for p in &mut chemistry_corrupted.conformers[0].coordinates {
        p.x += 2.0e6;
    }
    let partial_chem = chemistry_corrupted
        .prepare(&chiral, NativeProfile::Ad4)
        .unwrap();
    assert_eq!(partial_chem.rejected, clean_ensemble.rejected);
    assert_eq!(partial_chem.members.len(), 2);
    assert_eq!(
        partial_chem
            .members
            .iter()
            .map(|m| (m.member_id, m.member_seed))
            .collect::<Vec<_>>(),
        vec![
            (original_ids[1], original_seeds[1]),
            (original_ids[2], original_seeds[2]),
        ]
    );
    assert_eq!(partial_chem.preparation_failures.len(), 1);
    assert_eq!(
        partial_chem.preparation_failures[0].member_id,
        original_ids[0]
    );
    assert!(matches!(
        partial_chem.preparation_failures[0].error,
        Error::Chemistry(_)
    ));
    assert_eq!(partial_chem.shortfall, clean_ensemble.shortfall + 1);
    assert_eq!(partial_chem.accounted_attempts(), partial_chem.attempted);

    // Zero surviving prepared conformers fails closed while preserving both
    // embedding rejections and per-member preparation failure records.
    let mut all_corrupted = clean_ensemble.clone();
    for c in &mut all_corrupted.conformers {
        for p in &mut c.coordinates {
            p.x = -p.x;
        }
    }
    let err = all_corrupted
        .prepare(&chiral, NativeProfile::Vina)
        .unwrap_err();
    match err {
        Error::NoPreparedConformers {
            attempted,
            rejected,
            preparation_failures,
        } => {
            assert_eq!(attempted, clean_ensemble.attempted);
            assert_eq!(rejected, clean_ensemble.rejected);
            assert_eq!(
                preparation_failures
                    .iter()
                    .map(|f| (f.member_id, f.member_seed))
                    .collect::<Vec<_>>(),
                vec![
                    (original_ids[0], original_seeds[0]),
                    (original_ids[1], original_seeds[1]),
                    (original_ids[2], original_seeds[2]),
                ]
            );
        }
        other => panic!("expected NoPreparedConformers, got {other:?}"),
    }
}

#[test]
fn prepared_ensemble_shortfall_and_contract_invariants() {
    use fd_chem::native_ligand::NativeProfile;

    // Duplicate-limited methane reports exact shortfall and attempt accounting.
    let methane = parse_smiles("C").unwrap();
    let prepared = embed_and_prepare(
        &methane,
        EmbedOptions {
            requested: 4,
            max_attempts: 3,
            ..Default::default()
        },
        NativeProfile::Vina,
    )
    .unwrap();
    assert_eq!(
        (
            prepared.requested,
            prepared.attempted,
            prepared.members.len(),
            prepared.rejected.duplicate,
            prepared.preparation_failures.len(),
            prepared.shortfall,
            prepared.accounted_attempts(),
        ),
        (4, 3, 1, 2, 0, 3, 3)
    );
    assert_eq!(prepared.members[0].member_id, 0);

    // Zero-conformer embedding failures propagate without fabricating an empty receipt.
    assert!(matches!(
        embed_and_prepare(
            &methane,
            EmbedOptions {
                max_attempts: 0,
                ..Default::default()
            },
            NativeProfile::Vina,
        ),
        Err(Error::NoConformers { attempted: 0, .. })
    ));
    let cyclooctane = parse_smiles("C1CCCCCCC1").unwrap();
    assert!(matches!(
        embed_and_prepare(
            &cyclooctane,
            EmbedOptions {
                seed: 2,
                max_attempts: 1,
                ..Default::default()
            },
            NativeProfile::Vina,
        ),
        Err(Error::NoConformers {
            attempted: 1,
            rejected: Rejections { geometry: 1, .. },
        })
    ));

    // Cross-state and malformed Ensemble inputs fail closed at the boundary.
    let original = parse_smiles("F[C@H](Cl)Br").unwrap();
    let opposite = parse_smiles("F[C@@H](Cl)Br").unwrap();
    let base = embed(&original, EmbedOptions::default()).unwrap();
    assert_eq!(
        base.prepare(&opposite, NativeProfile::Vina).unwrap_err(),
        Error::Input("conformer and graph source identities differ")
    );

    let pentane = parse_smiles("CCCCC").unwrap();
    let multi = embed(
        &pentane,
        EmbedOptions {
            seed: 1234,
            requested: 2,
            max_attempts: 12,
            rmsd_cutoff: 0.15,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(multi.conformers.len(), 2);
    let mut reordered = multi.clone();
    reordered.conformers.swap(0, 1);
    assert_eq!(
        reordered
            .prepare(&pentane, NativeProfile::Vina)
            .unwrap_err(),
        Error::Input("embedded ensemble member IDs must be strictly ascending")
    );
    let mut duplicated_id = multi;
    duplicated_id.conformers[1].member_id = duplicated_id.conformers[0].member_id;
    assert_eq!(
        duplicated_id
            .prepare(&pentane, NativeProfile::Vina)
            .unwrap_err(),
        Error::Input("embedded ensemble member IDs must be strictly ascending")
    );

    let foreign = embed(
        &opposite,
        EmbedOptions {
            first_member: 60,
            ..Default::default()
        },
    )
    .unwrap();
    let mut mixed_state = Ensemble {
        conformers: vec![base.conformers[0].clone(), foreign.conformers[0].clone()],
        attempted: 2,
        rejected: Rejections::default(),
        shortfall: 0,
    };
    assert_eq!(
        mixed_state
            .prepare(&original, NativeProfile::Vina)
            .unwrap_err(),
        Error::Input("conformer and graph source identities differ")
    );

    mixed_state.conformers.pop();
    mixed_state.attempted = 5;
    assert_eq!(
        mixed_state
            .prepare(&original, NativeProfile::Vina)
            .unwrap_err(),
        Error::Input("invalid embedded ensemble accounting")
    );

    let empty = Ensemble {
        conformers: vec![],
        attempted: 0,
        rejected: Rejections::default(),
        shortfall: 1,
    };
    assert_eq!(
        empty.prepare(&original, NativeProfile::Vina).unwrap_err(),
        Error::Input("embedded ensemble contains no conformers")
    );

    let over_budget = Ensemble {
        conformers: vec![base.conformers[0].clone()],
        attempted: 1,
        rejected: Rejections::default(),
        shortfall: MAX_DG_CANDIDATES,
    };
    assert_eq!(
        over_budget
            .prepare(&original, NativeProfile::Vina)
            .unwrap_err(),
        Error::Input("embedded ensemble exceeds candidate budget")
    );
}

#[test]
fn chemical_graph_id_is_coordinate_free_and_separate_from_source_identity() {
    let id = |g: &Graph| g.chemical_graph_id().unwrap();
    // Same ordered chemistry, two declarations and two 2D geometries.
    let first = parse_sdf_2d(ETHANOL.as_bytes()).unwrap();
    let moved = ETHANOL.replace("2.0000    1.0000", "2.0000   -1.0000");
    let second = parse_sdf_2d(moved.as_bytes()).unwrap();
    let smiles = parse_smiles("CCO").unwrap();
    assert_ne!(first.source().state_id(), second.source().state_id());
    assert_ne!(first.source().state_id(), smiles.source().state_id());
    assert_eq!(id(&first), id(&second));
    assert_eq!(id(&first), id(&smiles));
    assert!(id(&first).starts_with("sha256:"));
    // Embedded conformers keep their own member identities under one graph ID.
    let before = id(&smiles);
    let ensemble = embed(&smiles, EmbedOptions::default()).unwrap();
    assert_eq!(
        ensemble.conformers[0].source_state_id(),
        smiles.source().state_id()
    );
    assert_eq!(id(&smiles), before);

    let alkene = parse_sdf_2d(ALKENE.as_bytes()).unwrap();
    assert_eq!(id(&alkene), id(&parse_smiles("F/[13CH]=C/F").unwrap()));

    let distinct = [
        "CCO",
        "CC[O-]",
        "C=CO",
        "CC=O",
        "OCC",
        "[2H]CCO",
        "F[C@H](Cl)Br",
        "F[C@@H](Cl)Br",
        "F/C=C/F",
        "F/C=C\\F",
        "c1ccccc1",
        "C1=CC=CC=C1",
    ];
    let ids: Vec<_> = distinct
        .iter()
        .map(|s| id(&parse_smiles(s).unwrap()))
        .collect();
    // Kekulé and aromatic benzene are the same normalized aromatic graph.
    assert_eq!(ids[10], ids[11]);
    for i in 0..ids.len() - 1 {
        for j in 0..i {
            assert_ne!(ids[i], ids[j], "{} vs {}", distinct[i], distinct[j]);
        }
    }
    assert_ne!(ids[0], ids[4], "atom order is significant");
}

#[test]
fn typed_smiles_ensemble_preserves_provider_chemistry_conformer_lineage_and_unrounded_coordinates()
{
    use fd_chem::native_ligand::{NativeAtomId, NativeProfile};
    use fd_chem::sha256_hex;
    use std::collections::BTreeMap;

    // Two distinct SMILES declarations of one ordered explicit-H chemistry:
    // source_state_id / input_sha256 differ, coordinate-free chemical_graph_id matches.
    let aromatic_text = "c1ccccc1[C@H](O)CCN";
    let kekule_text = "C1=CC=CC=C1[C@H](O)CCN";
    let aromatic = parse_smiles(aromatic_text).unwrap();
    let kekule = parse_smiles(kekule_text).unwrap();
    let graph_id = aromatic.chemical_graph_id().unwrap();
    assert_eq!(graph_id, kekule.chemical_graph_id().unwrap());
    assert_ne!(aromatic.source().state_id(), kekule.source().state_id());

    let options = EmbedOptions {
        seed: 42,
        first_member: 7,
        requested: 3,
        max_attempts: 24,
        rmsd_cutoff: 0.20,
    };
    let embedded = embed(&aromatic, options).unwrap();
    assert_eq!(embedded.conformers.len(), 3);
    let prepared = embed_and_prepare(&aromatic, options, NativeProfile::Vina).unwrap();
    assert_eq!(prepared.members.len(), 3);
    assert_eq!(prepared.chemical_graph_id(), graph_id);
    assert_eq!(prepared.source_state_id(), aromatic.source().state_id());

    let kekule_single = embed(&kekule, EmbedOptions::default()).unwrap().conformers[0]
        .prepared_molecule(&kekule, NativeProfile::Vina)
        .unwrap();
    assert_eq!(kekule_single.chemical_graph_id(), graph_id);
    assert_ne!(
        kekule_single.source_state_id(),
        aromatic.source().state_id()
    );

    let typed_members: Vec<EmbeddedPreparedMember> = prepared
        .members
        .iter()
        .map(|m| m.prepared_molecule(&aromatic).unwrap())
        .collect();
    assert!(typed_members
        .windows(2)
        .all(|w| w[0].member_id < w[1].member_id && w[0].member_seed != w[1].member_seed));
    assert!(typed_members[0].member_id >= 7);

    let heavy_count = aromatic.atoms().iter().filter(|a| a.element != "H").count();
    let first = &typed_members[0];

    for ((typed, prep_member), conformer) in typed_members
        .iter()
        .zip(&prepared.members)
        .zip(&embedded.conformers)
    {
        // Conformer::prepared_molecule, PreparedMember::prepared_molecule and standalone
        // single-member replay by logical member_id agree identically.
        let from_conformer = conformer
            .prepared_molecule(&aromatic, NativeProfile::Vina)
            .unwrap();
        assert_eq!(typed, &from_conformer);
        let single_replay = embed(
            &aromatic,
            EmbedOptions {
                first_member: conformer.member_id,
                requested: 1,
                max_attempts: 1,
                ..options
            },
        )
        .unwrap()
        .conformers[0]
            .prepared_molecule(&aromatic, NativeProfile::Vina)
            .unwrap();
        assert_eq!(typed, &single_replay);

        // Graph, state and ordered conformer lineage identities.
        assert_eq!(typed.chemical_graph_id(), graph_id);
        assert_eq!(typed.source_state_id(), aromatic.source().state_id());
        assert_eq!(
            typed.molecule.provenance.molecule_id,
            aromatic.source().state_id()
        );
        assert_eq!(
            typed.molecule.provenance.input_sha256,
            sha256_hex(aromatic_text.as_bytes())
        );
        assert_eq!(
            typed.molecule.provenance.schema_version,
            EMBEDDED_SMILES_SCHEMA
        );
        assert_eq!(typed.member_id, conformer.member_id);
        assert_eq!(typed.member_seed, conformer.member_seed);
        assert_eq!(typed.member_id, prep_member.member_id);
        assert!(typed
            .molecule
            .provenance
            .preparation_options
            .contains(&format!(
                "member_id={} member_seed={}",
                conformer.member_id, conformer.member_seed
            )));

        // Single and non-first conformers share underlying provider chemistry,
        // exact typed H/charge/stereo metadata and torsion tree.
        assert_eq!(typed.charges, first.charges);
        assert_eq!(typed.charges, kekule_single.charges);
        assert_eq!(typed.stereo_atom_ids, first.stereo_atom_ids);
        assert_eq!(typed.stereo_atom_ids, kekule_single.stereo_atom_ids);
        assert_eq!(
            typed
                .hydrogens
                .iter()
                .map(|h| (
                    h.atom,
                    h.parent,
                    h.isotope,
                    h.prepared_index,
                    h.transferred_charge_e.to_bits()
                ))
                .collect::<Vec<_>>(),
            first
                .hydrogens
                .iter()
                .map(|h| (
                    h.atom,
                    h.parent,
                    h.isotope,
                    h.prepared_index,
                    h.transferred_charge_e.to_bits()
                ))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            typed
                .molecule
                .atoms
                .iter()
                .map(|a| (
                    a.raw.id,
                    a.element,
                    a.xs_type,
                    a.formal_charge,
                    a.isotope,
                    a.retained_parent_serial,
                    a.rigid_fragment,
                    a.raw.partial_charge_e.to_bits()
                ))
                .collect::<Vec<_>>(),
            first
                .molecule
                .atoms
                .iter()
                .map(|a| (
                    a.raw.id,
                    a.element,
                    a.xs_type,
                    a.formal_charge,
                    a.isotope,
                    a.retained_parent_serial,
                    a.rigid_fragment,
                    a.raw.partial_charge_e.to_bits()
                ))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            typed.molecule.serial_to_index,
            first.molecule.serial_to_index
        );
        assert_eq!(typed.molecule.bonds, first.molecule.bonds);
        assert_eq!(
            typed.molecule.root_atom_indices,
            first.molecule.root_atom_indices
        );
        assert_eq!(typed.molecule.branches, first.molecule.branches);
        assert_eq!(
            typed.molecule.active_torsion_count,
            first.molecule.active_torsion_count
        );
        assert_eq!(
            typed.molecule.vina_effective_torsions,
            first.molecule.vina_effective_torsions
        );
        assert_eq!(
            typed.molecule.bonded_exclusions,
            first.molecule.bonded_exclusions
        );

        // No rounded PDBQT text quantization on coordinates or charges across
        // both heavy source atoms and retained generated polar hydrogens.
        let coords_by_id: BTreeMap<NativeAtomId, Vec3> = typed
            .stereo_atom_ids
            .iter()
            .copied()
            .zip(conformer.coordinates.iter().copied())
            .collect();
        let kinematics = typed.molecule.to_kinematics().unwrap();
        let mut unrounded_heavy = false;
        let mut unrounded_polar_h = false;
        let mut unrounded_charge = false;
        for (idx, atom) in typed.molecule.atoms.iter().enumerate() {
            let expected = coords_by_id[&atom.raw.id];
            assert_eq!(vec3_bits(atom.raw.position_angstrom), vec3_bits(expected));
            assert_eq!(
                vec3_bits(kinematics.reference_coords()[idx]),
                vec3_bits(expected)
            );
            let rounded_pos = Vec3::new(
                (expected.x * 1e3).round() * 1e-3,
                (expected.y * 1e3).round() * 1e-3,
                (expected.z * 1e3).round() * 1e-3,
            );
            if vec3_bits(atom.raw.position_angstrom) != vec3_bits(rounded_pos) {
                if matches!(atom.raw.id, NativeAtomId::Source(_)) {
                    unrounded_heavy = true;
                } else {
                    unrounded_polar_h = true;
                }
            }
            let rounded_q = (atom.raw.partial_charge_e * 1e3).round() * 1e-3;
            if atom.raw.partial_charge_e.to_bits() != rounded_q.to_bits() {
                unrounded_charge = true;
            }
        }
        assert!(unrounded_heavy && unrounded_polar_h && unrounded_charge);
    }

    // Multi-conformer diversity holds on the typed Vina molecules' heavy atoms.
    for i in 0..typed_members.len() {
        assert_ne!(
            typed_members[i].molecule.provenance.preparation_options,
            typed_members[(i + 1) % typed_members.len()]
                .molecule
                .provenance
                .preparation_options
        );
        for j in 0..i {
            let a: Vec<_> = typed_members[i].molecule.atoms[..heavy_count]
                .iter()
                .map(|atom| atom.raw.position_angstrom)
                .collect();
            let b: Vec<_> = typed_members[j].molecule.atoms[..heavy_count]
                .iter()
                .map(|atom| atom.raw.position_angstrom)
                .collect();
            assert!(aligned_rmsd(&a, &b).unwrap() >= options.rmsd_cutoff);
        }
    }

    // Corrupting the first conformer leaves surviving non-first PreparedMembers
    // unrenumbered and bit-identical when adapted to EmbeddedPreparedMember.
    let mut first_corrupted = embedded.clone();
    for p in &mut first_corrupted.conformers[0].coordinates {
        p.x = -p.x;
    }
    let partial = first_corrupted
        .prepare(&aromatic, NativeProfile::Vina)
        .unwrap();
    assert_eq!(partial.members.len(), 2);
    assert_eq!(partial.preparation_failures.len(), 1);
    assert_eq!(
        partial.members[0].prepared_molecule(&aromatic).unwrap(),
        typed_members[1]
    );
    assert_eq!(
        partial.members[1].prepared_molecule(&aromatic).unwrap(),
        typed_members[2]
    );

    // Combined E/Z + tetrahedral SMILES preserves authoritative stereo across
    // first and non-first typed conformers.
    let ez_chiral = parse_smiles("F/C=C/[C@H](O)CCN").unwrap();
    assert_eq!(ez_chiral.stereo().double_bonds.len(), 1);
    assert_eq!(ez_chiral.stereo().tetrahedral_centers.len(), 1);
    let ez_prepared = embed_and_prepare(
        &ez_chiral,
        EmbedOptions {
            seed: 19,
            first_member: 2,
            requested: 2,
            max_attempts: 20,
            rmsd_cutoff: 0.15,
        },
        NativeProfile::Vina,
    )
    .unwrap();
    assert_eq!(ez_prepared.members.len(), 2);
    let ez_typed: Vec<_> = ez_prepared
        .members
        .iter()
        .map(|m| m.prepared_molecule(&ez_chiral).unwrap())
        .collect();
    assert_eq!(
        ez_typed[0].chemical_graph_id(),
        ez_typed[1].chemical_graph_id()
    );
    assert_ne!(ez_typed[0].member_id, ez_typed[1].member_id);
    assert_eq!(ez_typed[0].stereo_atom_ids, ez_typed[1].stereo_atom_ids);
}

#[test]
fn prepared_member_typed_adapter_rejects_unsupported_foreign_and_desynchronized_inputs() {
    use fd_chem::native_ligand::NativeProfile;

    let aromatic = parse_smiles("c1ccccc1[C@H](O)CCN").unwrap();
    let kekule = parse_smiles("C1=CC=CC=C1[C@H](O)CCN").unwrap();
    let opposite = parse_smiles("c1ccccc1[C@@H](O)CCN").unwrap();

    for profile in [
        NativeProfile::Vinardo,
        NativeProfile::Ad4,
        NativeProfile::FerrumS0,
    ] {
        let non_vina = embed_and_prepare(&aromatic, EmbedOptions::default(), profile).unwrap();
        assert!(matches!(
            non_vina.members[0].prepared_molecule(&aromatic),
            Err(Error::Input(_))
        ));
    }

    let sdf = parse_sdf_2d(ETHANOL.as_bytes()).unwrap();
    let sdf_ens = embed_and_prepare(&sdf, EmbedOptions::default(), NativeProfile::Vina).unwrap();
    assert!(matches!(
        sdf_ens.members[0].prepared_molecule(&sdf),
        Err(Error::Input(_))
    ));

    let vina_ens =
        embed_and_prepare(&aromatic, EmbedOptions::default(), NativeProfile::Vina).unwrap();
    let clean_member = &vina_ens.members[0];
    // Same chemical_graph_id (Kekulé) still fails closed because source_state_id differs.
    assert_eq!(
        aromatic.chemical_graph_id().unwrap(),
        kekule.chemical_graph_id().unwrap()
    );
    assert!(matches!(
        clean_member.prepared_molecule(&kekule),
        Err(Error::Input(_))
    ));
    assert!(matches!(
        clean_member.prepared_molecule(&opposite),
        Err(Error::Input(_))
    ));

    // Rigidly translated coordinates pass DG distance/stereo checks but fail closed
    // when desynchronized from PreparedMember.preparation.
    let mut translated = clean_member.clone();
    for p in &mut translated.coordinates {
        p.x += 1.0;
    }
    assert!(matches!(
        translated.prepared_molecule(&aromatic),
        Err(Error::Chemistry(_))
    ));

    let mut inverted = clean_member.clone();
    for p in &mut inverted.coordinates {
        p.x = -p.x;
    }
    assert!(matches!(
        inverted.prepared_molecule(&aromatic),
        Err(Error::Geometry(_))
    ));
    inverted.coordinates.pop();
    assert!(matches!(
        inverted.prepared_molecule(&aromatic),
        Err(Error::Geometry(_))
    ));
}

#[test]
fn prepared_member_typed_adapter_rejects_relabeled_merged_and_retained_hydrogen_topology() {
    use fd_chem::gateway::{AtomId, Isotope};
    use fd_chem::native_ligand::{NativeAtomId, NativeProfile};
    use fd_chem::Element;
    use std::collections::BTreeMap;

    let assert_coherent_charge_accounting = |member: &PreparedMember| {
        let unmerged: BTreeMap<NativeAtomId, f64> = member
            .preparation
            .charges
            .unmerged_charges_e
            .iter()
            .copied()
            .collect();
        let mut merged_by_parent: BTreeMap<AtomId, f64> = BTreeMap::new();
        for row in &member.preparation.hydrogens {
            if row.prepared_index.is_none() {
                *merged_by_parent.entry(row.parent).or_default() += row.transferred_charge_e;
            } else {
                assert_eq!(row.transferred_charge_e, 0.0);
            }
        }
        for atom in member.preparation.prepared.atoms() {
            let extra = match atom.id {
                NativeAtomId::Source(id) => merged_by_parent.get(&id).copied().unwrap_or(0.0),
                NativeAtomId::GeneratedHydrogen { .. } => 0.0,
            };
            assert!((atom.partial_charge_e - (unmerged[&atom.id] + extra)).abs() <= 1e-12);
        }
        let unmerged_sum: f64 = member
            .preparation
            .charges
            .unmerged_charges_e
            .iter()
            .map(|(_, q)| q)
            .sum();
        assert!((unmerged_sum - member.preparation.charges.partial_total_e).abs() <= 1e-12);
    };

    // 1. Explicit source merged H (`[2H]CCO`, `NativeAtomId::Source(AtomId(1))` on C1 `AtomId(2)`)
    // physically relabeled onto C2 (`AtomId(3)`) with C1/C2 unmerged charges adjusted so every
    // charge sum, coordinate and source-ID partition still balances.
    let deuterated = parse_smiles("[2H]CCO").unwrap();
    let d_ens =
        embed_and_prepare(&deuterated, EmbedOptions::default(), NativeProfile::Vina).unwrap();
    let d_clean = &d_ens.members[0];
    assert!(d_clean.prepared_molecule(&deuterated).is_ok());

    let mut relabeled_source_h = d_clean.clone();
    let d_row_idx = relabeled_source_h
        .preparation
        .hydrogens
        .iter()
        .position(|h| h.atom == NativeAtomId::Source(AtomId(1)))
        .unwrap();
    assert_eq!(
        relabeled_source_h.preparation.hydrogens[d_row_idx].prepared_index,
        None
    );
    let old_c = relabeled_source_h.preparation.hydrogens[d_row_idx].parent;
    let new_c = AtomId(3);
    assert_eq!(old_c, AtomId(2));
    for cid in [old_c, new_c] {
        assert!(relabeled_source_h
            .preparation
            .prepared
            .atoms()
            .iter()
            .any(|a| a.id == NativeAtomId::Source(cid) && a.element == Element::C));
    }
    let q_transfer = relabeled_source_h.preparation.hydrogens[d_row_idx].transferred_charge_e;
    relabeled_source_h.preparation.hydrogens[d_row_idx].parent = new_c;
    for (id, q) in &mut relabeled_source_h.preparation.charges.unmerged_charges_e {
        if *id == NativeAtomId::Source(old_c) {
            *q += q_transfer;
        } else if *id == NativeAtomId::Source(new_c) {
            *q -= q_transfer;
        }
    }
    assert_coherent_charge_accounting(&relabeled_source_h);
    let err = relabeled_source_h
        .prepared_molecule(&deuterated)
        .unwrap_err();
    assert!(
        matches!(err, Error::Chemistry(ref msg) if msg.contains("explicit-H topology")),
        "expected explicit-H topology failure, got {err:?}"
    );

    // 2. Generated merged H (`c1ccccc1[C@H](O)CCN`, `NativeAtomId::GeneratedHydrogen`)
    // physically relabeled onto a different C while preserving all charge accounting.
    let aromatic = parse_smiles("c1ccccc1[C@H](O)CCN").unwrap();
    let a_ens = embed_and_prepare(&aromatic, EmbedOptions::default(), NativeProfile::Vina).unwrap();
    let a_clean = &a_ens.members[0];
    assert!(a_clean.prepared_molecule(&aromatic).is_ok());

    let mut relabeled_gen_h = a_clean.clone();
    let gen_idx = relabeled_gen_h
        .preparation
        .hydrogens
        .iter()
        .position(|h| {
            h.prepared_index.is_none()
                && matches!(h.atom, NativeAtomId::GeneratedHydrogen { .. })
                && h.parent == AtomId(9)
        })
        .unwrap();
    let q_gen = relabeled_gen_h.preparation.hydrogens[gen_idx].transferred_charge_e;
    relabeled_gen_h.preparation.hydrogens[gen_idx].parent = AtomId(7);
    for (id, q) in &mut relabeled_gen_h.preparation.charges.unmerged_charges_e {
        if *id == NativeAtomId::Source(AtomId(9)) {
            *q += q_gen;
        } else if *id == NativeAtomId::Source(AtomId(7)) {
            *q -= q_gen;
        }
    }
    assert_coherent_charge_accounting(&relabeled_gen_h);
    let err = relabeled_gen_h.prepared_molecule(&aromatic).unwrap_err();
    assert!(
        matches!(err, Error::Chemistry(ref msg) if msg.contains("explicit-H topology")),
        "expected explicit-H topology failure, got {err:?}"
    );

    // 3. Swapping `(parent, transferred_charge_e)` across two merged Hs on distinct carbons
    // leaves `unmerged_charges_e` untouched and still fails closed against Graph edges.
    let mut swapped_merged = a_clean.clone();
    let c7_h = swapped_merged
        .preparation
        .hydrogens
        .iter()
        .position(|h| h.prepared_index.is_none() && h.parent == AtomId(7))
        .unwrap();
    let c9_h = swapped_merged
        .preparation
        .hydrogens
        .iter()
        .position(|h| h.prepared_index.is_none() && h.parent == AtomId(9))
        .unwrap();
    let (p7, q7) = (
        swapped_merged.preparation.hydrogens[c7_h].parent,
        swapped_merged.preparation.hydrogens[c7_h].transferred_charge_e,
    );
    let (p9, q9) = (
        swapped_merged.preparation.hydrogens[c9_h].parent,
        swapped_merged.preparation.hydrogens[c9_h].transferred_charge_e,
    );
    swapped_merged.preparation.hydrogens[c7_h].parent = p9;
    swapped_merged.preparation.hydrogens[c7_h].transferred_charge_e = q9;
    swapped_merged.preparation.hydrogens[c9_h].parent = p7;
    swapped_merged.preparation.hydrogens[c9_h].transferred_charge_e = q7;
    assert_coherent_charge_accounting(&swapped_merged);
    assert!(matches!(
        swapped_merged.prepared_molecule(&aromatic),
        Err(Error::Chemistry(ref msg)) if msg.contains("explicit-H topology")
    ));

    // 4. Retained polar H parent mismatch and explicit source polar `[2H]` isotope mismatch
    // also fail closed against explicit-H Graph topology.
    let mut relabeled_polar = a_clean.clone();
    let oh_idx = relabeled_polar
        .preparation
        .hydrogens
        .iter()
        .position(|h| h.prepared_index.is_some() && h.parent == AtomId(8))
        .unwrap();
    relabeled_polar.preparation.hydrogens[oh_idx].parent = AtomId(11);
    assert!(matches!(
        relabeled_polar.prepared_molecule(&aromatic),
        Err(Error::Chemistry(ref msg)) if msg.contains("explicit-H topology")
    ));

    let polar_d = parse_smiles("[2H]OC").unwrap();
    let polar_d_ens =
        embed_and_prepare(&polar_d, EmbedOptions::default(), NativeProfile::Vina).unwrap();
    let polar_d_clean = &polar_d_ens.members[0];
    let adapted_polar_d = polar_d_clean.prepared_molecule(&polar_d).unwrap();
    assert_eq!(adapted_polar_d.molecule.atoms[0].isotope, Some(2));
    let mut bad_isotope = polar_d_clean.clone();
    bad_isotope.preparation.hydrogens[0].isotope = Isotope::Default;
    assert!(matches!(
        bad_isotope.prepared_molecule(&polar_d),
        Err(Error::Chemistry(ref msg)) if msg.contains("explicit-H topology")
    ));
}

#[test]
fn rederive_member_reconstructs_typed_member_and_rejects_mapping_tamper() {
    use fd_chem::native_ligand::NativeProfile;

    let aromatic = parse_smiles("c1ccccc1[C@H](O)CCN").unwrap();
    let kekule = parse_smiles("C1=CC=CC=C1[C@H](O)CCN").unwrap();
    let embedded = embed(
        &aromatic,
        EmbedOptions {
            seed: 42,
            first_member: 7,
            ..Default::default()
        },
    )
    .unwrap();
    let conformer = &embedded.conformers[0];
    assert_eq!(
        conformer.member_seed,
        derive_member_seed(42, conformer.member_id)
    );
    let original = conformer
        .prepared_molecule(&aromatic, NativeProfile::Vina)
        .unwrap();
    let reconstructed = rederive_member(
        &aromatic,
        &original.molecule,
        &original.hydrogens,
        original.member_id,
        original.member_seed,
    )
    .unwrap();
    assert_eq!(reconstructed, original);

    // `rederive_member` copies caller-supplied `(member_id, member_seed)` labels
    // without re-running `embed`, while recomputing authoritative charges.
    let alt_seed = derive_member_seed(42, 11);
    let relabeled = rederive_member(
        &aromatic,
        &original.molecule,
        &original.hydrogens,
        11,
        alt_seed,
    )
    .unwrap();
    assert_eq!((relabeled.member_id, relabeled.member_seed), (11, alt_seed));
    assert_eq!(relabeled.chemical_graph_id(), original.chemical_graph_id());
    assert_eq!(relabeled.source_state_id(), original.source_state_id());
    assert_eq!(relabeled.charges, original.charges);
    assert_eq!(relabeled.hydrogens, original.hydrogens);
    assert_eq!(relabeled.stereo_atom_ids, original.stereo_atom_ids);
    assert_ne!(
        relabeled.molecule.provenance.preparation_options,
        original.molecule.provenance.preparation_options
    );

    let mut charge_tampered = original.molecule.clone();
    charge_tampered.atoms[0].raw.partial_charge_e += 0.05;
    charge_tampered.atoms[1].raw.partial_charge_e -= 0.05;
    let from_charge_tampered = rederive_member(
        &aromatic,
        &charge_tampered,
        &original.hydrogens,
        original.member_id,
        original.member_seed,
    )
    .unwrap();
    assert_eq!(from_charge_tampered, original);
    assert_ne!(from_charge_tampered.molecule, charge_tampered);

    // Foreign graphs (even with matching chemical_graph_id) and mapping tamper fail closed.
    assert!(matches!(
        rederive_member(
            &kekule,
            &original.molecule,
            &original.hydrogens,
            original.member_id,
            original.member_seed
        ),
        Err(Error::Input(_))
    ));
    let sdf = parse_sdf_2d(ETHANOL.as_bytes()).unwrap();
    assert!(matches!(
        rederive_member(
            &sdf,
            &original.molecule,
            &original.hydrogens,
            original.member_id,
            original.member_seed
        ),
        Err(Error::Input(_))
    ));

    let mut dup_h = original.hydrogens.clone();
    dup_h.push(original.hydrogens[0].clone());
    assert!(matches!(
        rederive_member(
            &aromatic,
            &original.molecule,
            &dup_h,
            original.member_id,
            original.member_seed
        ),
        Err(Error::Input(_))
    ));

    let mut dup_retained = original.molecule.clone();
    dup_retained.atoms[1].raw.id = dup_retained.atoms[0].raw.id;
    assert!(matches!(
        rederive_member(
            &aromatic,
            &dup_retained,
            &original.hydrogens,
            original.member_id,
            original.member_seed
        ),
        Err(Error::Input(_))
    ));

    let mut polar_mismatch = original.molecule.clone();
    let polar_idx = original
        .hydrogens
        .iter()
        .find_map(|h| h.prepared_index)
        .unwrap();
    polar_mismatch.atoms[polar_idx].raw.position_angstrom.x += 0.01;
    assert!(matches!(
        rederive_member(
            &aromatic,
            &polar_mismatch,
            &original.hydrogens,
            original.member_id,
            original.member_seed
        ),
        Err(Error::Input(_))
    ));

    let mut missing_h = original.hydrogens.clone();
    let merged_pos = missing_h
        .iter()
        .position(|h| h.prepared_index.is_none())
        .unwrap();
    missing_h.remove(merged_pos);
    assert!(matches!(
        rederive_member(
            &aromatic,
            &original.molecule,
            &missing_h,
            original.member_id,
            original.member_seed
        ),
        Err(Error::Input(_))
    ));

    let mut inverted_mol = original.molecule.clone();
    for atom in &mut inverted_mol.atoms {
        atom.raw.position_angstrom.x = -atom.raw.position_angstrom.x;
    }
    let mut inverted_h = original.hydrogens.clone();
    for h in &mut inverted_h {
        h.position_angstrom.x = -h.position_angstrom.x;
    }
    assert!(matches!(
        rederive_member(
            &aromatic,
            &inverted_mol,
            &inverted_h,
            original.member_id,
            original.member_seed
        ),
        Err(Error::Geometry(_))
    ));
}

#[test]
fn prepared_member_typed_adapter_rejects_foreign_isotope_and_inconsistent_charge_receipts() {
    use fd_chem::native_ligand::{NativeProfile, PartialChargeModel};

    // A receipt prepared from the other heavy-isotope declaration, at bit-identical
    // explicit-H coordinates, must not adapt under the retained graph identity.
    let plain = parse_smiles("CCO").unwrap();
    let labeled = parse_smiles("[13CH3]CO").unwrap();
    assert_ne!(
        plain.chemical_graph_id().unwrap(),
        labeled.chemical_graph_id().unwrap()
    );
    let plain_ens = embed(&plain, EmbedOptions::default()).unwrap();
    let mut labeled_ens = embed(&labeled, EmbedOptions::default()).unwrap();
    labeled_ens.conformers[0].coordinates = plain_ens.conformers[0].coordinates.clone();
    let plain_prepared = plain_ens.prepare(&plain, NativeProfile::Vina).unwrap();
    let labeled_prepared = labeled_ens.prepare(&labeled, NativeProfile::Vina).unwrap();
    let plain_member = &plain_prepared.members[0];
    let labeled_member = &labeled_prepared.members[0];
    assert_eq!(
        plain_member
            .coordinates
            .iter()
            .copied()
            .map(vec3_bits)
            .collect::<Vec<_>>(),
        labeled_member
            .coordinates
            .iter()
            .copied()
            .map(vec3_bits)
            .collect::<Vec<_>>()
    );
    let plain_adapted = plain_member.prepared_molecule(&plain).unwrap();
    assert_eq!(
        plain_adapted,
        plain_ens.conformers[0]
            .prepared_molecule(&plain, NativeProfile::Vina)
            .unwrap()
    );
    assert_eq!(
        plain_member.clone().prepared_molecule(&plain).unwrap(),
        plain_adapted
    );
    assert!(labeled_member.prepared_molecule(&labeled).is_ok());
    for (member, graph, foreign) in [
        (plain_member, &plain, labeled_member),
        (labeled_member, &labeled, plain_member),
    ] {
        let mut swapped = member.clone();
        swapped.preparation = foreign.preparation.clone();
        assert!(matches!(
            swapped.prepared_molecule(graph),
            Err(Error::Chemistry(_))
        ));
    }

    // Multi-letter elements, S and a nonzero formal charge keep adapting bit-for-bit.
    for text in ["ClCCS", "CC[NH3+]"] {
        let graph = parse_smiles(text).unwrap();
        let ensemble = embed(&graph, EmbedOptions::default()).unwrap();
        let prepared = ensemble.prepare(&graph, NativeProfile::Vina).unwrap();
        assert_eq!(
            prepared.members[0].prepared_molecule(&graph).unwrap(),
            ensemble.conformers[0]
                .prepared_molecule(&graph, NativeProfile::Vina)
                .unwrap(),
            "{text}"
        );
    }
    assert_eq!(
        parse_smiles("CC[NH3+]")
            .ok()
            .and_then(|g| embed_and_prepare(&g, EmbedOptions::default(), NativeProfile::Vina).ok())
            .map(|e| e.members[0].preparation.charges.formal_total_e),
        Some(1)
    );

    // Charge receipt scalars and the explicit-H unmerged order are bound to the
    // retained preparation and graph; values stay untouched where not mutated.
    type Mutation = fn(&mut PreparedMember);
    let mutations: [(&str, Mutation); 6] = [
        ("model", |m| {
            m.preparation.charges.model = match m.preparation.charges.model {
                PartialChargeModel::RdkitGasteiger12V1 => PartialChargeModel::ApproximateSigmaV1,
                PartialChargeModel::ApproximateSigmaV1 => PartialChargeModel::RdkitGasteiger12V1,
            }
        }),
        ("partial_total_e NaN", |m| {
            m.preparation.charges.partial_total_e = f64::NAN
        }),
        ("partial_total_e shifted", |m| {
            let q = &mut m.preparation.charges.partial_total_e;
            *q = f64::from_bits(q.to_bits() + 1);
        }),
        ("formal_total_e", |m| {
            m.preparation.charges.formal_total_e += 1
        }),
        ("iterations", |m| m.preparation.charges.iterations += 1),
        ("unmerged order", |m| {
            m.preparation.charges.unmerged_charges_e.reverse()
        }),
    ];
    for (case, mutate) in mutations {
        let mut tampered = plain_member.clone();
        mutate(&mut tampered);
        assert!(
            matches!(tampered.prepared_molecule(&plain), Err(Error::Chemistry(_))),
            "{case} receipt mutation must fail closed"
        );
    }
}
