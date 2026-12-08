use fd_chem::{
    build_molecular_system,
    gateway::SdfVersion,
    native_preparation::prepare_native_ligand,
    native_preparation::{prepare_native_receptor, MAX_NATIVE_SOURCE_BYTES},
    BondOrder, XsAtomType,
};
use fd_core::{Pose, Vec3};
use fd_scoring::{AtomSite, SearchBox, VinaPairScorer};

const SDF: &str = include_str!("fixtures/native_score/butanol.sdf");
const PDB: &str = include_str!("fixtures/native_score/glycine.pdb");

#[test]
fn native_preparation_preserves_atoms_and_builds_the_shared_scoring_system() {
    let ligand = prepare_native_ligand(SDF.as_bytes(), SdfVersion::V3000).unwrap();
    let receptor = prepare_native_receptor(PDB.as_bytes()).unwrap();
    assert_eq!(ligand.atoms.len(), 15);
    assert_eq!(receptor.atoms.len(), 10);
    assert_eq!(ligand.serial_to_index[&15], 14);
    assert_eq!(ligand.atoms[4].xs_type, Some(XsAtomType::ODA));
    assert_eq!(ligand.atoms[14].retained_parent_serial, Some(5));
    assert_eq!(
        ligand.atoms[0].raw.position_angstrom.x.to_bits(),
        0.012345678912_f64.to_bits()
    );
    assert_eq!(receptor.atoms[0].formal_charge, Some(1));
    assert_eq!(receptor.atoms[4].formal_charge, Some(-1));
    assert_eq!(receptor.atoms[0].xs_type, Some(XsAtomType::ND));
    assert_eq!(receptor.atoms[4].xs_type, Some(XsAtomType::OA));
    assert_eq!(receptor.bonds[2].order, BondOrder::Double);
    assert_eq!(ligand.active_torsion_count, 2);
    assert_eq!(ligand.vina_effective_torsions, 2.0);
    assert_eq!(ligand.reported_torsdof, None);
    assert!(ligand.is_excluded_intra_pair(0, 3));
    assert!(!ligand.is_excluded_intra_pair(0, 4));
    let box_ = SearchBox::new(Vec3::ZERO, Vec3::new(20.0, 20.0, 20.0)).unwrap();
    let system =
        build_molecular_system(&receptor, &ligand, box_, VinaPairScorer::default()).unwrap();
    assert_eq!(system.intra_pairs, [(0, 4)]);
    let evaluation = system.evaluate_direct(&Pose::identity(2)).unwrap();
    let site = |coords: [f64; 3], radius_angstrom, hydrophobic, donor, acceptor| AtomSite {
        position: Vec3::new(coords[0], coords[1], coords[2]),
        radius_angstrom,
        hydrophobic,
        donor,
        acceptor,
    };
    let receptor_sites = [
        site([-1.22, -1.0, -0.14], 1.8, false, true, false),
        site([0.0, -0.30, 0.0], 1.9, false, false, false),
        site([1.15, -1.20, -0.14], 1.9, false, false, false),
        site([2.30, -0.76, -0.30], 1.7, false, false, true),
        site([0.94, -2.43, -0.06], 1.7, false, false, true),
    ];
    let ligand_sites = [
        site([0.012345678912, -1.0, 3.6], 1.9, true, false, false),
        site([1.4, -0.4, 3.9], 1.9, true, false, false),
        site([2.6, -1.25, 3.6], 1.9, true, false, false),
        site([3.8, -0.45, 3.92], 1.9, false, false, false),
        site([4.95, -1.10, 3.5], 1.7, false, true, true),
    ];
    let scorer = VinaPairScorer::default();
    let intra = scorer.evaluate(&ligand_sites[0], &ligand_sites[4]).unwrap();
    let mut expected_inter = 0.0;
    for (i, ligand_site) in ligand_sites.iter().enumerate() {
        let mut expected_gradient = Vec3::ZERO;
        for receptor_site in &receptor_sites {
            let pair = scorer.evaluate(ligand_site, receptor_site).unwrap();
            expected_inter += pair.energy;
            expected_gradient = expected_gradient + pair.gradient_left;
        }
        let expected_gradient = match i {
            0 => expected_gradient + intra.gradient_left,
            4 => expected_gradient + intra.gradient_right,
            _ => expected_gradient,
        };
        assert!((evaluation.atom_gradients[i] - expected_gradient).norm() < 1e-12);
    }
    assert!((evaluation.breakdown.intermolecular - expected_inter).abs() < 1e-12);
    assert!((evaluation.breakdown.intramolecular - intra.energy).abs() < 1e-12);
    for (atom, point) in ligand.atoms.iter().zip(evaluation.atom_coords.iter()) {
        assert_eq!(*point, atom.raw.position_angstrom);
    }
}

#[test]
fn unsupported_source_state_is_rejected() {
    for (input, expected) in [
        (SDF.replacen("3D", "2D", 1), "InconsistentDimensionality"),
        (
            SDF.replacen("M  V30 1 C ", "M  V30 1 Zn ", 1),
            "UnsupportedElement",
        ),
        (
            SDF.replacen("M  V30 1 1 1 2", "M  V30 1 4 1 2", 1),
            "AromaticBond",
        ),
        (
            SDF.replacen("COUNTS 15 14 0 0 0", "COUNTS 15 14 0 0 1", 1),
            "ChiralFlag",
        ),
        (
            SDF.replacen("M  V30 1 1 1 2", "M  V30 1 1 2 4", 1),
            "Disconnected",
        ),
        (SDF.repeat(2), "single SDF record"),
        (" ".repeat(MAX_NATIVE_SOURCE_BYTES + 1), "source exceeds"),
    ] {
        let error = prepare_native_ligand(input.as_bytes(), SdfVersion::V3000).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
    for (input, expected) in [
        (PDB.replacen("ATOM  ", "HETATM", 1), "ATOM-only"),
        (PDB.replacen("GLY A", "GLY B", 1), "one GLY residue"),
        (PDB.replacen(" N GLY", " NAGLY", 1), "alternate"),
        (PDB.replacen(" N1+", " N  ", 1), "formal charge"),
    ] {
        let error = prepare_native_receptor(input.as_bytes()).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}
