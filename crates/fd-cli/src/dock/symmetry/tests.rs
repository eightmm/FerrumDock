use super::super::{fixture, load_prepared_molecule};
use super::*;

fn make_synthetic_molecule_from_template(
    template: &PreparedMolecule,
    atom_specs: &[(Element, Vec3)],
    bonds: &[(usize, usize, fd_chem::BondOrder)],
) -> PreparedMolecule {
    let base_atom = template.atoms[0].clone();
    let atoms = atom_specs
        .iter()
        .enumerate()
        .map(|(idx, &(element, pos))| {
            let mut atom = base_atom.clone();
            atom.raw.serial = (idx + 1) as u32;
            atom.raw.position_angstrom = pos;
            atom.element = element;
            atom.formal_charge = None;
            atom.isotope = None;
            atom.xs_type = Some(fd_chem::XsAtomType::CH);
            atom.rigid_fragment = 0;
            atom
        })
        .collect();
    let mol_bonds = bonds
        .iter()
        .map(|&(a, b, order)| fd_chem::Bond {
            atom_a: a,
            atom_b: b,
            order,
            aromatic: false,
            rotatable: false,
        })
        .collect();
    let mut mol = template.clone();
    mol.atoms = atoms;
    mol.bonds = mol_bonds;
    mol.active_torsion_count = 0;
    mol.reported_torsdof = Some(0);
    mol.vina_effective_torsions = 0.0;
    mol
}

#[test]
fn symmetry_rmsd_preserves_chiral_and_ez_stereo_and_discloses_cap() {
    for (rel, expected_auts) in [("3ptb", 2), ("1stp", 1), ("10gs", 4), ("1hsg", 12)] {
        let ligand =
            load_prepared_molecule(&fixture(&format!("pdb_complexes/{rel}/ligand.fdmol"))).unwrap();
        let heavy_indices: Vec<usize> = ligand
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.element != Element::H)
            .map(|(i, _)| i)
            .collect();
        let info = build_rmsd_metric(&ligand, &heavy_indices, RmsdMetricKind::Symmetry).unwrap();
        assert_eq!(info.metric_name, "automorphism-exact-rmsd", "{rel}");
        assert!(info.exact, "{rel}");
        assert_eq!(info.automorphism_count, expected_auts, "{rel}");
        assert!(info.symmetry_fallback.is_none(), "{rel}");
    }

    let template = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();

    // Synthetic chiral + E-double-bond sanity:
    // (1) Two constitutionally identical chiral centers in (R,S) meso configuration:
    //     F-CH(Cl)-CH(Cl)-F where center 0 has parity +1 and center 3 has parity -1.
    //     Swapping halves maps R->S, so stereo constraints must reject the improper swap
    //     and leave only the identity automorphism (count == 1).
    let meso_atoms = [
        (Element::C, Vec3::new(-0.75, 0.0, 0.0)),  // 0: C1
        (Element::F, Vec3::new(-1.3, 1.0, 0.8)),   // 1: F1
        (Element::Cl, Vec3::new(-1.3, -1.0, 0.8)), // 2: Cl1
        (Element::C, Vec3::new(0.75, 0.0, 0.0)),   // 3: C2
        (Element::F, Vec3::new(1.3, 1.0, 0.8)),    // 4: F2 (mirror across x=0 -> opposite parity)
        (Element::Cl, Vec3::new(1.3, -1.0, 0.8)),  // 5: Cl2
    ];
    let meso_bonds = [
        (0, 1, fd_chem::BondOrder::Single),
        (0, 2, fd_chem::BondOrder::Single),
        (0, 3, fd_chem::BondOrder::Single),
        (3, 4, fd_chem::BondOrder::Single),
        (3, 5, fd_chem::BondOrder::Single),
    ];
    let meso_mol = make_synthetic_molecule_from_template(&template, &meso_atoms, &meso_bonds);
    let meso_heavy: Vec<usize> = (0..meso_atoms.len()).collect();
    let meso_info = build_rmsd_metric(&meso_mol, &meso_heavy, RmsdMetricKind::Symmetry).unwrap();
    assert_eq!(meso_info.automorphism_count, 1);
    assert!(meso_info.exact);

    // (2) E-double-bond derivative (Cl-C=C-Cl) derives a double-bond constraint.
    let ez_atoms = [
        (Element::C, Vec3::new(-0.67, 0.0, 0.0)),
        (Element::C, Vec3::new(0.67, 0.0, 0.0)),
        (Element::Cl, Vec3::new(-1.2, 1.1, 0.0)),
        (Element::Cl, Vec3::new(1.2, -1.1, 0.0)),
    ];
    let ez_bonds = [
        (0, 1, fd_chem::BondOrder::Double),
        (0, 2, fd_chem::BondOrder::Single),
        (1, 3, fd_chem::BondOrder::Single),
    ];
    let ez_mol = make_synthetic_molecule_from_template(&template, &ez_atoms, &ez_bonds);
    let ez_labels = vec![
        GraphNodeLabel {
            element_key: 6 << 16,
            formal_charge: None,
            isotope: None,
            aromatic: false,
            xs_type_id: None,
        },
        GraphNodeLabel {
            element_key: 6 << 16,
            formal_charge: None,
            isotope: None,
            aromatic: false,
            xs_type_id: None,
        },
        GraphNodeLabel {
            element_key: 17 << 16,
            formal_charge: None,
            isotope: None,
            aromatic: false,
            xs_type_id: None,
        },
        GraphNodeLabel {
            element_key: 17 << 16,
            formal_charge: None,
            isotope: None,
            aromatic: false,
            xs_type_id: None,
        },
    ];
    let ez_graph_bonds = vec![(0, 1, 2 << 1), (0, 2, 1 << 1), (1, 3, 1 << 1)];
    let ez_adj = vec![
        vec![
            (1, fd_chem::BondOrder::Double, false),
            (2, fd_chem::BondOrder::Single, false),
        ],
        vec![
            (0, fd_chem::BondOrder::Double, false),
            (3, fd_chem::BondOrder::Single, false),
        ],
        vec![(0, fd_chem::BondOrder::Single, false)],
        vec![(1, fd_chem::BondOrder::Single, false)],
    ];
    let (ez_stereo, ez_bounded) = derive_stereo_constraints(
        &ez_mol,
        &[0, 1, 2, 3],
        &ez_labels,
        &ez_graph_bonds,
        &[false; 4],
        &[0; 4],
        &ez_adj,
    );
    assert!(!ez_bounded);
    assert_eq!(ez_stereo.double_bonds.len(), 1);
    assert_eq!(ez_stereo.double_bonds[0].stereo, DoubleBondParity::E);

    // (3) Achiral tert-butyl and gem-dimethyl groups leave all symmetric permutations intact
    //     (1hsg above matches RDKit's 12 automorphisms; gem-dichloroalkene keeps 2).
    let gem_atoms = [
        (Element::C, Vec3::new(-0.67, 0.0, 0.0)),
        (Element::C, Vec3::new(0.67, 0.0, 0.0)),
        (Element::Cl, Vec3::new(-1.2, 1.1, 0.0)),
        (Element::Cl, Vec3::new(-1.2, -1.1, 0.0)),
        (Element::F, Vec3::new(1.2, 1.1, 0.0)),
    ];
    let gem_bonds = [
        (0, 1, fd_chem::BondOrder::Double),
        (0, 2, fd_chem::BondOrder::Single),
        (0, 3, fd_chem::BondOrder::Single),
        (1, 4, fd_chem::BondOrder::Single),
    ];
    let gem_mol = make_synthetic_molecule_from_template(&template, &gem_atoms, &gem_bonds);
    let gem_info = build_rmsd_metric(&gem_mol, &[0, 1, 2, 3, 4], RmsdMetricKind::Symmetry).unwrap();
    assert_eq!(gem_info.automorphism_count, 2);

    // (3b) Ring para-stereocenters (1,4- & 1,3-dimethylcyclohexane) vs solitary ring
    //      substitution (methylcyclohexane) match RDKit UseChirality counts exactly.
    let ring_atoms_base = [
        (Element::C, Vec3::new(1.4, 0.0, 0.25)),    // 0
        (Element::C, Vec3::new(0.7, 1.21, -0.25)),  // 1
        (Element::C, Vec3::new(-0.7, 1.21, 0.25)),  // 2
        (Element::C, Vec3::new(-1.4, 0.0, -0.25)),  // 3
        (Element::C, Vec3::new(-0.7, -1.21, 0.25)), // 4
        (Element::C, Vec3::new(0.7, -1.21, -0.25)), // 5
    ];
    let ring_bonds_base = [
        (0, 1, fd_chem::BondOrder::Single),
        (1, 2, fd_chem::BondOrder::Single),
        (2, 3, fd_chem::BondOrder::Single),
        (3, 4, fd_chem::BondOrder::Single),
        (4, 5, fd_chem::BondOrder::Single),
        (5, 0, fd_chem::BondOrder::Single),
    ];
    // Methylcyclohexane: 2 (solitary ring center C0 pruned -> mirror flip allowed)
    let mut mch_atoms = ring_atoms_base.to_vec();
    mch_atoms.push((Element::C, Vec3::new(1.4, 0.0, 1.75)));
    let mut mch_bonds = ring_bonds_base.to_vec();
    mch_bonds.push((0, 6, fd_chem::BondOrder::Single));
    let mch_mol = make_synthetic_molecule_from_template(&template, &mch_atoms, &mch_bonds);
    assert_eq!(
        build_rmsd_metric(
            &mch_mol,
            &(0..7).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );
    // Trans- and cis-1,4-dimethylcyclohexane: 2 each (para-stereocenters C0 & C3 reject mirror planes)
    for z3 in [-1.75_f64, 1.25_f64] {
        let mut dmch_atoms = mch_atoms.clone();
        dmch_atoms.push((Element::C, Vec3::new(-1.4, 0.0, z3)));
        let mut dmch_bonds = mch_bonds.clone();
        dmch_bonds.push((3, 7, fd_chem::BondOrder::Single));
        let dmch_mol = make_synthetic_molecule_from_template(&template, &dmch_atoms, &dmch_bonds);
        let dmch_info = build_rmsd_metric(
            &dmch_mol,
            &(0..8).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry,
        )
        .unwrap();
        assert_eq!(dmch_info.automorphism_count, 2, "1,4-dmch z3={z3}");
        assert!(dmch_info.exact);
    }
    // Cis-(meso)-1,3-dimethylcyclohexane -> 1; trans-1,3-dimethylcyclohexane -> 2
    for (z2, expected) in [(1.75_f64, 1usize), (-1.25_f64, 2usize)] {
        let mut dm13_atoms = mch_atoms.clone();
        dm13_atoms.push((Element::C, Vec3::new(-0.7, 1.21, z2)));
        let mut dm13_bonds = mch_bonds.clone();
        dm13_bonds.push((2, 7, fd_chem::BondOrder::Single));
        let dm13_mol = make_synthetic_molecule_from_template(&template, &dm13_atoms, &dm13_bonds);
        let dm13_info = build_rmsd_metric(
            &dm13_mol,
            &(0..8).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry,
        )
        .unwrap();
        assert_eq!(dm13_info.automorphism_count, expected, "1,3-dmch z2={z2}");
    }
    // (3c) Pyramidal trivalent amines invert freely: 1,4-dimethylpiperidine -> 2, 1,4-dimethylpiperazine -> 4
    let mut pip_atoms = mch_atoms.clone();
    pip_atoms.push((Element::C, Vec3::new(-1.4, 0.0, -1.75)));
    pip_atoms[0].0 = Element::N;
    let mut pip_bonds = mch_bonds.clone();
    pip_bonds.push((3, 7, fd_chem::BondOrder::Single));
    let pip_mol = make_synthetic_molecule_from_template(&template, &pip_atoms, &pip_bonds);
    assert_eq!(
        build_rmsd_metric(
            &pip_mol,
            &(0..8).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );
    let mut pipz_atoms = pip_atoms;
    pipz_atoms[3].0 = Element::N;
    let pipz_mol = make_synthetic_molecule_from_template(&template, &pipz_atoms, &pip_bonds);
    assert_eq!(
        build_rmsd_metric(
            &pipz_mol,
            &(0..8).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        4
    );
    // (3d) Bridged motifs: adamantane -> 24, bicyclo[2.2.2]octane -> 12, norbornane -> 2
    let bh = [
        Vec3::new(1.4, 1.4, 1.4),
        Vec3::new(1.4, -1.4, -1.4),
        Vec3::new(-1.4, 1.4, -1.4),
        Vec3::new(-1.4, -1.4, 1.4),
    ];
    let mut adam_atoms: Vec<(Element, Vec3)> = bh.iter().map(|&p| (Element::C, p)).collect();
    let mut adam_bonds = Vec::new();
    for i in 0..4 {
        for j in (i + 1)..4 {
            let m = adam_atoms.len();
            adam_atoms.push((
                Element::C,
                (bh[i] + bh[j]).try_normalize(1e-6).unwrap() * 1.6,
            ));
            adam_bonds.push((i, m, fd_chem::BondOrder::Single));
            adam_bonds.push((j, m, fd_chem::BondOrder::Single));
        }
    }
    let adam_mol = make_synthetic_molecule_from_template(&template, &adam_atoms, &adam_bonds);
    assert_eq!(
        build_rmsd_metric(
            &adam_mol,
            &(0..10).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        24
    );
    let mut b222_atoms = vec![
        (Element::C, Vec3::new(0.0, 0.0, 1.3)),
        (Element::C, Vec3::new(0.0, 0.0, -1.3)),
    ];
    let mut b222_bonds = Vec::new();
    for k in 0..3 {
        let ang = (k as f64) * 2.0 * std::f64::consts::PI / 3.0;
        let x = 1.2 * ang.cos();
        let y = 1.2 * ang.sin();
        let a = b222_atoms.len();
        b222_atoms.push((Element::C, Vec3::new(x, y, 0.5)));
        b222_atoms.push((Element::C, Vec3::new(x, y, -0.5)));
        b222_bonds.push((0, a, fd_chem::BondOrder::Single));
        b222_bonds.push((a, a + 1, fd_chem::BondOrder::Single));
        b222_bonds.push((a + 1, 1, fd_chem::BondOrder::Single));
    }
    let b222_mol = make_synthetic_molecule_from_template(&template, &b222_atoms, &b222_bonds);
    assert_eq!(
        build_rmsd_metric(
            &b222_mol,
            &(0..8).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        12
    );
    let norb_atoms = [
        (Element::C, Vec3::new(0.0, 1.1, 0.0)),
        (Element::C, Vec3::new(0.0, -1.1, 0.0)),
        (Element::C, Vec3::new(0.0, 0.0, 1.2)),
        (Element::C, Vec3::new(1.1, 0.7, -0.3)),
        (Element::C, Vec3::new(1.1, -0.7, -0.3)),
        (Element::C, Vec3::new(-1.1, 0.7, -0.3)),
        (Element::C, Vec3::new(-1.1, -0.7, -0.3)),
    ];
    let norb_bonds = [
        (0, 2, fd_chem::BondOrder::Single),
        (1, 2, fd_chem::BondOrder::Single),
        (0, 3, fd_chem::BondOrder::Single),
        (3, 4, fd_chem::BondOrder::Single),
        (4, 1, fd_chem::BondOrder::Single),
        (0, 5, fd_chem::BondOrder::Single),
        (5, 6, fd_chem::BondOrder::Single),
        (6, 1, fd_chem::BondOrder::Single),
    ];
    let norb_mol = make_synthetic_molecule_from_template(&template, &norb_atoms, &norb_bonds);
    assert_eq!(
        build_rmsd_metric(
            &norb_mol,
            &(0..7).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );
    // (3e) Protonated tertiary ammonium ([NH+], attached_h == 1) and trivalent P/S
    //      remain stereogenic, whereas neutral tertiary amines (attached_h == 0, q <= 0) invert.
    let bis_n_fixed = [
        (Element::C, Vec3::new(-3.0, 0.8, 0.5)),   // 0: Et1_b
        (Element::C, Vec3::new(-2.0, 0.5, 0.3)),   // 1: Et1_a
        (Element::N, Vec3::new(-0.75, 0.0, 0.0)),  // 2: N1
        (Element::C, Vec3::new(-1.2, -1.2, 0.9)),  // 3: Me1
        (Element::C, Vec3::new(0.0, 0.8, -0.5)),   // 4: CH2_link
        (Element::N, Vec3::new(0.75, 0.0, 0.0)),   // 5: N2
        (Element::C, Vec3::new(1.2, -1.2, 0.9)),   // 6: Me2 (mirror -> opposite parity)
        (Element::C, Vec3::new(2.0, 0.5, 0.3)),    // 7: Et2_a
        (Element::C, Vec3::new(3.0, 0.8, 0.5)),    // 8: Et2_b
        (Element::H, Vec3::new(-0.75, 0.0, -1.0)), // 9: H on N1
        (Element::H, Vec3::new(0.75, 0.0, -1.0)),  // 10: H on N2
    ];
    let bis_n_bonds = [
        (0, 1, fd_chem::BondOrder::Single),
        (1, 2, fd_chem::BondOrder::Single),
        (2, 3, fd_chem::BondOrder::Single),
        (2, 4, fd_chem::BondOrder::Single),
        (4, 5, fd_chem::BondOrder::Single),
        (5, 6, fd_chem::BondOrder::Single),
        (5, 7, fd_chem::BondOrder::Single),
        (7, 8, fd_chem::BondOrder::Single),
    ];
    let neutral_bis_n =
        make_synthetic_molecule_from_template(&template, &bis_n_fixed[..9], &bis_n_bonds);
    assert_eq!(
        build_rmsd_metric(
            &neutral_bis_n,
            &(0..9).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );
    let mut nh_bonds = bis_n_bonds.to_vec();
    nh_bonds.push((2, 9, fd_chem::BondOrder::Single));
    nh_bonds.push((5, 10, fd_chem::BondOrder::Single));
    // Explicit attached H alone (formal_charge == None) keeps protonated N stereogenic (-> 1).
    let nh_only_bis_n = make_synthetic_molecule_from_template(&template, &bis_n_fixed, &nh_bonds);
    assert_eq!(
        build_rmsd_metric(
            &nh_only_bis_n,
            &(0..9).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        1
    );
    // United-atom positive charge alone (attached_h == 0, formal_charge == Some(1)) also keeps it (-> 1).
    let mut q_only_bis_n = neutral_bis_n;
    q_only_bis_n.atoms[2].formal_charge = Some(1);
    q_only_bis_n.atoms[5].formal_charge = Some(1);
    assert_eq!(
        build_rmsd_metric(
            &q_only_bis_n,
            &(0..9).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        1
    );
    // Meso diphosphine F-P(Cl)-P(Cl)-F preserves non-inverting P chirality (-> 1).
    let mut p_atoms = meso_atoms;
    p_atoms[0].0 = Element::P;
    p_atoms[3].0 = Element::P;
    let p_mol = make_synthetic_molecule_from_template(&template, &p_atoms, &meso_bonds);
    assert_eq!(
        build_rmsd_metric(&p_mol, &meso_heavy, RmsdMetricKind::Symmetry)
            .unwrap()
            .automorphism_count,
        1
    );
    // Secondary trivalent phosphine C[P@H]CC[P@@H]C (explicit single P-H retained): meso -> 1, C2 -> 2.
    let mut sec_triv_p_meso_atoms = [
        (Element::C, Vec3::new(-2.8, 0.8, 0.6)),  // 0: Me1
        (Element::P, Vec3::new(-1.5, 0.0, 0.0)),  // 1: P1
        (Element::C, Vec3::new(-0.6, 0.4, -0.5)), // 2: CH2_a
        (Element::C, Vec3::new(0.6, 0.4, -0.5)),  // 3: CH2_b
        (Element::P, Vec3::new(1.5, 0.0, 0.0)),   // 4: P2
        (Element::C, Vec3::new(2.8, 0.8, 0.6)),   // 5: Me2 (mirror -> opposite parity)
        (Element::H, Vec3::new(-1.5, -1.0, 0.8)), // 6: P1-H
        (Element::H, Vec3::new(1.5, -1.0, 0.8)),  // 7: P2-H
    ];
    let sec_triv_p_bonds = [
        (0, 1, fd_chem::BondOrder::Single),
        (1, 2, fd_chem::BondOrder::Single),
        (2, 3, fd_chem::BondOrder::Single),
        (3, 4, fd_chem::BondOrder::Single),
        (4, 5, fd_chem::BondOrder::Single),
        (1, 6, fd_chem::BondOrder::Single),
        (4, 7, fd_chem::BondOrder::Single),
    ];
    let sec_triv_p_meso =
        make_synthetic_molecule_from_template(&template, &sec_triv_p_meso_atoms, &sec_triv_p_bonds);
    assert_eq!(
        build_rmsd_metric(
            &sec_triv_p_meso,
            &(0..6).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        1
    );
    for idx in [3usize, 5, 7] {
        sec_triv_p_meso_atoms[idx].1.z = -sec_triv_p_meso_atoms[idx].1.z;
    }
    let sec_triv_p_c2 =
        make_synthetic_molecule_from_template(&template, &sec_triv_p_meso_atoms, &sec_triv_p_bonds);
    assert_eq!(
        build_rmsd_metric(
            &sec_triv_p_c2,
            &(0..6).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );
    // (3f) Pyramidal S=O sulfoxides and tetrahedral P=O phosphine oxides vs S(=O)2 sulfones
    //      (sulfones and Kekule phosphodiesters P(=O)(O-) are excluded as achiral via duplicate
    //      or resonance-equivalent terminal oxygens):
    //      meso bis-sulfoxide C[S@](=O)CC[S@@](C)=O -> 1; C2 bis-sulfoxide -> 2; bis-sulfone -> 8.
    let s_base_atoms = [
        (Element::C, Vec3::new(-2.8, 0.8, 0.6)),  // 0: Me1
        (Element::S, Vec3::new(-1.5, 0.0, 0.0)),  // 1: S1
        (Element::O, Vec3::new(-1.5, -1.2, 0.9)), // 2: =O1
        (Element::C, Vec3::new(-0.6, 0.4, -0.5)), // 3: CH2_a
        (Element::C, Vec3::new(0.6, 0.4, -0.5)),  // 4: CH2_b
        (Element::S, Vec3::new(1.5, 0.0, 0.0)),   // 5: S2
        (Element::O, Vec3::new(1.5, -1.2, 0.9)),  // 6: =O2 (mirror -> opposite parity)
        (Element::C, Vec3::new(2.8, 0.8, 0.6)),   // 7: Me2
    ];
    let s_bonds = [
        (0, 1, fd_chem::BondOrder::Single),
        (1, 2, fd_chem::BondOrder::Double),
        (1, 3, fd_chem::BondOrder::Single),
        (3, 4, fd_chem::BondOrder::Single),
        (4, 5, fd_chem::BondOrder::Single),
        (5, 6, fd_chem::BondOrder::Double),
        (5, 7, fd_chem::BondOrder::Single),
    ];
    let meso_sulfoxide = make_synthetic_molecule_from_template(&template, &s_base_atoms, &s_bonds);
    assert_eq!(
        build_rmsd_metric(
            &meso_sulfoxide,
            &(0..8).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        1
    );
    let mut c2_s_atoms = s_base_atoms;
    // Rotate right half 180 deg around the Y-axis: (x, y, z) -> (-x, y, -z) (C2 chiral).
    c2_s_atoms[4] = (Element::C, Vec3::new(0.6, 0.4, 0.5));
    c2_s_atoms[6] = (Element::O, Vec3::new(1.5, -1.2, -0.9));
    c2_s_atoms[7] = (Element::C, Vec3::new(2.8, 0.8, -0.6));
    let c2_sulfoxide = make_synthetic_molecule_from_template(&template, &c2_s_atoms, &s_bonds);
    assert_eq!(
        build_rmsd_metric(
            &c2_sulfoxide,
            &(0..8).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );
    let mut sulfone_atoms = s_base_atoms.to_vec();
    sulfone_atoms.push((Element::O, Vec3::new(-1.5, 0.5, 1.2))); // 8: =O1b
    sulfone_atoms.push((Element::O, Vec3::new(1.5, 0.5, 1.2))); // 9: =O2b
    let mut sulfone_bonds = s_bonds.to_vec();
    sulfone_bonds.push((1, 8, fd_chem::BondOrder::Double));
    sulfone_bonds.push((5, 9, fd_chem::BondOrder::Double));
    let bis_sulfone =
        make_synthetic_molecule_from_template(&template, &sulfone_atoms, &sulfone_bonds);
    assert_eq!(
        build_rmsd_metric(
            &bis_sulfone,
            &(0..10).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        8
    );
    // Tetrahedral bis-phosphine oxide CC[P@](C)(=O)CC[P@](C)(=O)CC: meso -> 1, C2 -> 2.
    let p_ox_meso_atoms = [
        (Element::C, Vec3::new(-3.8, 1.1, 0.8)),  // 0: Et1_b
        (Element::C, Vec3::new(-2.8, 0.8, 0.6)),  // 1: Et1_a
        (Element::P, Vec3::new(-1.5, 0.0, 0.0)),  // 2: P1
        (Element::C, Vec3::new(-1.6, 0.9, -1.2)), // 3: Me1
        (Element::O, Vec3::new(-1.5, -1.2, 0.9)), // 4: =O1
        (Element::C, Vec3::new(-0.6, 0.4, -0.5)), // 5: CH2_a
        (Element::C, Vec3::new(0.6, 0.4, -0.5)),  // 6: CH2_b
        (Element::P, Vec3::new(1.5, 0.0, 0.0)),   // 7: P2
        (Element::O, Vec3::new(1.5, -1.2, 0.9)),  // 8: =O2 (mirror -> opposite parity)
        (Element::C, Vec3::new(1.6, 0.9, -1.2)),  // 9: Me2
        (Element::C, Vec3::new(2.8, 0.8, 0.6)),   // 10: Et2_a
        (Element::C, Vec3::new(3.8, 1.1, 0.8)),   // 11: Et2_b
    ];
    let p_ox_bonds = [
        (0, 1, fd_chem::BondOrder::Single),
        (1, 2, fd_chem::BondOrder::Single),
        (2, 3, fd_chem::BondOrder::Single),
        (2, 4, fd_chem::BondOrder::Double),
        (2, 5, fd_chem::BondOrder::Single),
        (5, 6, fd_chem::BondOrder::Single),
        (6, 7, fd_chem::BondOrder::Single),
        (7, 8, fd_chem::BondOrder::Double),
        (7, 9, fd_chem::BondOrder::Single),
        (7, 10, fd_chem::BondOrder::Single),
        (10, 11, fd_chem::BondOrder::Single),
    ];
    let p_ox_meso = make_synthetic_molecule_from_template(&template, &p_ox_meso_atoms, &p_ox_bonds);
    assert_eq!(
        build_rmsd_metric(
            &p_ox_meso,
            &(0..12).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        1
    );
    let mut p_ox_c2_atoms = p_ox_meso_atoms;
    // Rotate right half 180 deg around Y-axis: (x, y, z) -> (-x, y, -z).
    for idx in [6usize, 8, 9, 10, 11] {
        p_ox_c2_atoms[idx].1.z = -p_ox_c2_atoms[idx].1.z;
    }
    let p_ox_c2 = make_synthetic_molecule_from_template(&template, &p_ox_c2_atoms, &p_ox_bonds);
    assert_eq!(
        build_rmsd_metric(
            &p_ox_c2,
            &(0..12).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );
    // Secondary phosphine oxide C[P@H](=O)CC[P@@H](C)=O (explicit compressed P-H): meso -> 1, C2 -> 2.
    let mut sec_p_meso_atoms = s_base_atoms.to_vec();
    sec_p_meso_atoms[1].0 = Element::P;
    sec_p_meso_atoms[5].0 = Element::P;
    sec_p_meso_atoms.push((Element::H, Vec3::new(-1.5, 0.9, -1.2))); // 8: P1-H
    sec_p_meso_atoms.push((Element::H, Vec3::new(1.5, 0.9, -1.2))); // 9: P2-H
    let mut sec_p_bonds = s_bonds.to_vec();
    sec_p_bonds.push((1, 8, fd_chem::BondOrder::Single));
    sec_p_bonds.push((5, 9, fd_chem::BondOrder::Single));
    let sec_p_meso =
        make_synthetic_molecule_from_template(&template, &sec_p_meso_atoms, &sec_p_bonds);
    assert_eq!(
        build_rmsd_metric(
            &sec_p_meso,
            &(0..8).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        1
    );
    let mut sec_p_c2_atoms = sec_p_meso_atoms;
    for idx in [4usize, 6, 7, 9] {
        sec_p_c2_atoms[idx].1.z = -sec_p_c2_atoms[idx].1.z;
    }
    let sec_p_c2 = make_synthetic_molecule_from_template(&template, &sec_p_c2_atoms, &sec_p_bonds);
    assert_eq!(
        build_rmsd_metric(
            &sec_p_c2,
            &(0..8).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );
    // Sulfoximine C[S@](=O)(=NC)CC[S@@](C)(=O)=NC (4-coord S with 2 double bonds): meso -> 1, C2 -> 2.
    let mut sx_meso_atoms = p_ox_meso_atoms;
    sx_meso_atoms[2].0 = Element::S;
    sx_meso_atoms[7].0 = Element::S;
    sx_meso_atoms[1].0 = Element::N;
    sx_meso_atoms[10].0 = Element::N;
    // Double-bond N=S on each side (index 1->2 and 10->7), single-bond Me-N (0->1, 11->10):
    let mut sx_bonds = p_ox_bonds;
    sx_bonds[1] = (1, 2, fd_chem::BondOrder::Double);
    sx_bonds[9] = (7, 10, fd_chem::BondOrder::Double);
    let sx_meso = make_synthetic_molecule_from_template(&template, &sx_meso_atoms, &sx_bonds);
    assert_eq!(
        build_rmsd_metric(
            &sx_meso,
            &(0..12).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        1
    );
    let mut sx_c2_atoms = sx_meso_atoms;
    for idx in [6usize, 8, 9, 10, 11] {
        sx_c2_atoms[idx].1.z = -sx_c2_atoms[idx].1.z;
    }
    let sx_c2 = make_synthetic_molecule_from_template(&template, &sx_c2_atoms, &sx_bonds);
    assert_eq!(
        build_rmsd_metric(
            &sx_c2,
            &(0..12).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );
    // Kekule bis-phosphinate P(=O)(O-): resonance-equivalent terminal =O and -O-
    // leave P unconstrained so C2 half-swap remains permitted even with mixed 3D parity.
    let mut pdiester_atoms = p_ox_meso_atoms;
    pdiester_atoms[3].0 = Element::O;
    pdiester_atoms[9].0 = Element::O;
    for idx in [6usize, 10, 11] {
        pdiester_atoms[idx].1.z = -pdiester_atoms[idx].1.z;
    }
    let mut pdiester =
        make_synthetic_molecule_from_template(&template, &pdiester_atoms, &p_ox_bonds);
    pdiester.atoms[3].formal_charge = Some(-1);
    pdiester.atoms[9].formal_charge = Some(-1);
    assert_eq!(
        build_rmsd_metric(
            &pdiester,
            &(0..12).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );
    // Isotopically labelled P(=[18O])(O-) preserves true P stereochemistry -> meso (1).
    pdiester.atoms[4].isotope = Some(18);
    pdiester.atoms[8].isotope = Some(18);
    assert_eq!(
        build_rmsd_metric(
            &pdiester,
            &(0..12).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        1
    );
    // (3g) Explicit hydrogen isotopes (CD3-CH3): deuterium tags prevent C0 <-> C1 swap (-> 1).
    let ethane_atoms = [
        (Element::C, Vec3::new(-0.77, 0.0, 0.0)),
        (Element::C, Vec3::new(0.77, 0.0, 0.0)),
        (Element::H, Vec3::new(-1.1, 0.9, 0.0)),
        (Element::H, Vec3::new(-1.1, -0.5, 0.8)),
        (Element::H, Vec3::new(-1.1, -0.5, -0.8)),
        (Element::H, Vec3::new(1.1, 0.9, 0.0)),
        (Element::H, Vec3::new(1.1, -0.5, 0.8)),
        (Element::H, Vec3::new(1.1, -0.5, -0.8)),
    ];
    let ethane_bonds = [
        (0, 1, fd_chem::BondOrder::Single),
        (0, 2, fd_chem::BondOrder::Single),
        (0, 3, fd_chem::BondOrder::Single),
        (0, 4, fd_chem::BondOrder::Single),
        (1, 5, fd_chem::BondOrder::Single),
        (1, 6, fd_chem::BondOrder::Single),
        (1, 7, fd_chem::BondOrder::Single),
    ];
    let ch3_ch3 = make_synthetic_molecule_from_template(&template, &ethane_atoms, &ethane_bonds);
    assert_eq!(
        build_rmsd_metric(&ch3_ch3, &[0, 1], RmsdMetricKind::Symmetry)
            .unwrap()
            .automorphism_count,
        2
    );
    let mut cd3_ch3 = ch3_ch3;
    cd3_ch3.atoms[2].isotope = Some(2);
    cd3_ch3.atoms[3].isotope = Some(2);
    cd3_ch3.atoms[4].isotope = Some(2);
    assert_eq!(
        build_rmsd_metric(&cd3_ch3, &[0, 1], RmsdMetricKind::Symmetry)
            .unwrap()
            .automorphism_count,
        1
    );
    // Isotope-induced chirality (C[C@H]([2H])[C@H]([2H])C): meso (2R,3S) -> 1, chiral (2R,3R) -> 2.
    let mut dbut_meso_atoms = [
        (Element::C, Vec3::new(-2.0, 0.5, 0.3)),  // 0: Me1
        (Element::C, Vec3::new(-0.75, 0.0, 0.0)), // 1: C2
        (Element::C, Vec3::new(0.75, 0.0, 0.0)),  // 2: C3
        (Element::C, Vec3::new(2.0, 0.5, 0.3)),   // 3: Me2
        (Element::H, Vec3::new(-0.9, -1.0, 0.6)), // 4: H on C2
        (Element::H, Vec3::new(-0.9, 0.6, -1.0)), // 5: D on C2
        (Element::H, Vec3::new(0.9, -1.0, 0.6)),  // 6: H on C3 (mirror -> opposite parity)
        (Element::H, Vec3::new(0.9, 0.6, -1.0)),  // 7: D on C3
    ];
    let dbut_bonds = [
        (0, 1, fd_chem::BondOrder::Single),
        (1, 2, fd_chem::BondOrder::Single),
        (2, 3, fd_chem::BondOrder::Single),
        (1, 4, fd_chem::BondOrder::Single),
        (1, 5, fd_chem::BondOrder::Single),
        (2, 6, fd_chem::BondOrder::Single),
        (2, 7, fd_chem::BondOrder::Single),
    ];
    let mut dbut_meso =
        make_synthetic_molecule_from_template(&template, &dbut_meso_atoms, &dbut_bonds);
    dbut_meso.atoms[5].isotope = Some(2);
    dbut_meso.atoms[7].isotope = Some(2);
    assert_eq!(
        build_rmsd_metric(&dbut_meso, &[0, 1, 2, 3], RmsdMetricKind::Symmetry)
            .unwrap()
            .automorphism_count,
        1
    );
    // Rotate right half 180 deg around Y-axis: (x, y, z) -> (-x, y, -z) -> (2R,3R) gives 2.
    for idx in [3usize, 6, 7] {
        dbut_meso_atoms[idx].1.z = -dbut_meso_atoms[idx].1.z;
    }
    let mut dbut_c2 =
        make_synthetic_molecule_from_template(&template, &dbut_meso_atoms, &dbut_bonds);
    dbut_c2.atoms[5].isotope = Some(2);
    dbut_c2.atoms[7].isotope = Some(2);
    assert_eq!(
        build_rmsd_metric(&dbut_c2, &[0, 1, 2, 3], RmsdMetricKind::Symmetry)
            .unwrap()
            .automorphism_count,
        2
    );
    // Repeated-H mixed groups on a valence-valid C2-symmetric C20 scaffold bearing
    // 10 terminal -CH2D groups (every carbon tetravalent) must stay collapsed
    // (exact == true, count == 2) without triggering 2^10 = 1024 H-permutation blowup.
    let mut ch2d_atoms = Vec::new();
    let mut ch2d_bonds = Vec::new();
    let mut side_c0 = [0usize; 2];
    let mut d_indices = Vec::new();
    for (side, c0_slot) in side_c0.iter_mut().enumerate() {
        let sign = if side == 0 { -1.0 } else { 1.0 };
        let mut prev_c: Option<usize> = None;
        for step in 0..5usize {
            let x = sign * ((step + 1) as f64) * 1.4;
            let y = if step % 2 == 0 { 0.0 } else { 0.5 };
            let z = sign * 0.2;
            let c_idx = ch2d_atoms.len();
            ch2d_atoms.push((Element::C, Vec3::new(x, y, z)));
            if step == 0 {
                *c0_slot = c_idx;
            }
            if let Some(p) = prev_c {
                ch2d_bonds.push((p, c_idx, fd_chem::BondOrder::Single));
            }
            prev_c = Some(c_idx);

            // Attach one terminal -CH2D group (1 C + 2 H + 1 D = valence 4).
            let m_idx = ch2d_atoms.len();
            ch2d_atoms.push((Element::C, Vec3::new(x, y + 1.2, z + sign * 0.7)));
            ch2d_bonds.push((c_idx, m_idx, fd_chem::BondOrder::Single));
            for h_k in 0..3usize {
                let h_idx = ch2d_atoms.len();
                ch2d_atoms.push((
                    Element::H,
                    Vec3::new(x + (h_k as f64) * 0.3, y + 1.8, z + sign * 0.7),
                ));
                ch2d_bonds.push((m_idx, h_idx, fd_chem::BondOrder::Single));
                if h_k == 0 {
                    d_indices.push(h_idx);
                }
            }
            // Fill remaining backbone carbon valence to 4 (1 H for step < 4, 2 H for step == 4).
            let backbone_h = if step < 4 { 1 } else { 2 };
            for bh in 0..backbone_h {
                let h_idx = ch2d_atoms.len();
                ch2d_atoms.push((
                    Element::H,
                    Vec3::new(x, y - 0.8 - (bh as f64) * 0.3, z - sign * 0.5),
                ));
                ch2d_bonds.push((c_idx, h_idx, fd_chem::BondOrder::Single));
            }
        }
    }
    // Connect the two C0 centers (forming a symmetric decane backbone with 10 -CH2D branches).
    ch2d_bonds.push((side_c0[0], side_c0[1], fd_chem::BondOrder::Single));
    let mut ch2d_mol = make_synthetic_molecule_from_template(&template, &ch2d_atoms, &ch2d_bonds);
    for d_idx in d_indices {
        ch2d_mol.atoms[d_idx].isotope = Some(2);
    }
    let ch2d_heavy: Vec<usize> = ch2d_atoms
        .iter()
        .enumerate()
        .filter(|(_, (e, _))| *e != Element::H)
        .map(|(i, _)| i)
        .collect();
    let ch2d_info = build_rmsd_metric(&ch2d_mol, &ch2d_heavy, RmsdMetricKind::Symmetry).unwrap();
    assert!(ch2d_info.exact);
    assert_eq!(ch2d_info.automorphism_count, 2);
    assert!(ch2d_info.symmetry_fallback.is_none());
    // (3h) Spiro[3.3]heptane: plain symmetric spiro center is pruned (8 automorphisms).
    let spiro_atoms = [
        (Element::C, Vec3::new(0.0, 0.0, 0.0)),   // 0: spiro center
        (Element::C, Vec3::new(-1.1, 0.9, 0.2)),  // 1: ring A
        (Element::C, Vec3::new(-2.1, 0.0, -0.2)), // 2: ring A
        (Element::C, Vec3::new(-1.1, -0.9, 0.2)), // 3: ring A
        (Element::C, Vec3::new(1.1, 0.2, 0.9)),   // 4: ring B
        (Element::C, Vec3::new(2.1, -0.2, 0.0)),  // 5: ring B
        (Element::C, Vec3::new(1.1, 0.2, -0.9)),  // 6: ring B
    ];
    let spiro_bonds = [
        (0, 1, fd_chem::BondOrder::Single),
        (1, 2, fd_chem::BondOrder::Single),
        (2, 3, fd_chem::BondOrder::Single),
        (3, 0, fd_chem::BondOrder::Single),
        (0, 4, fd_chem::BondOrder::Single),
        (4, 5, fd_chem::BondOrder::Single),
        (5, 6, fd_chem::BondOrder::Single),
        (6, 0, fd_chem::BondOrder::Single),
    ];
    let spiro_mol = make_synthetic_molecule_from_template(&template, &spiro_atoms, &spiro_bonds);
    assert_eq!(
        build_rmsd_metric(
            &spiro_mol,
            &(0..7).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        8
    );
    // (3i) Pseudoasymmetric (r/s) centers with enantiomorphic (R)/(S) branches:
    //      F[C@]([C@H](Cl)Br)([C@@H](Cl)Br)[C@](F)([C@H](Cl)Br)[C@@H](Cl)Br (r,s -> 1)
    //      vs C2-symmetric (s,s -> 2) vs achiral (R,R) center (2).
    let mut pseudo_atoms = vec![
        (Element::C, Vec3::new(-1.0, 0.0, 0.0)),   // 0: C1
        (Element::F, Vec3::new(-1.4, -1.2, 0.4)),  // 1: F1
        (Element::C, Vec3::new(-1.5, 0.9, 1.0)),   // 2: Ca1 (R)
        (Element::Cl, Vec3::new(-1.0, 1.9, 1.2)),  // 3: Cl_a1
        (Element::Br, Vec3::new(-2.6, 0.9, 1.5)),  // 4: Br_a1
        (Element::C, Vec3::new(-1.5, 0.9, -1.0)),  // 5: Cb1 (S)
        (Element::Cl, Vec3::new(-1.0, 1.9, -1.2)), // 6: Cl_b1
        (Element::Br, Vec3::new(-2.6, 0.9, -1.5)), // 7: Br_b1
        (Element::C, Vec3::new(1.0, 0.0, 0.0)),    // 8: C2
        (Element::F, Vec3::new(1.4, 1.2, -0.4)),   // 9: F2 (flipped y -> opposite parity)
        (Element::C, Vec3::new(1.5, 0.9, -1.0)),   // 10: Ca2 (R)
        (Element::Cl, Vec3::new(1.0, 1.9, -1.2)),  // 11: Cl_a2
        (Element::Br, Vec3::new(2.6, 0.9, -1.5)),  // 12: Br_a2
        (Element::C, Vec3::new(1.5, 0.9, 1.0)),    // 13: Cb2 (S)
        (Element::Cl, Vec3::new(1.0, 1.9, 1.2)),   // 14: Cl_b2
        (Element::Br, Vec3::new(2.6, 0.9, 1.5)),   // 15: Br_b2
    ];
    let pseudo_bonds = [
        (0, 8, fd_chem::BondOrder::Single),
        (0, 1, fd_chem::BondOrder::Single),
        (0, 2, fd_chem::BondOrder::Single),
        (2, 3, fd_chem::BondOrder::Single),
        (2, 4, fd_chem::BondOrder::Single),
        (0, 5, fd_chem::BondOrder::Single),
        (5, 6, fd_chem::BondOrder::Single),
        (5, 7, fd_chem::BondOrder::Single),
        (8, 9, fd_chem::BondOrder::Single),
        (8, 10, fd_chem::BondOrder::Single),
        (10, 11, fd_chem::BondOrder::Single),
        (10, 12, fd_chem::BondOrder::Single),
        (8, 13, fd_chem::BondOrder::Single),
        (13, 14, fd_chem::BondOrder::Single),
        (13, 15, fd_chem::BondOrder::Single),
    ];
    let pseudo_rs = make_synthetic_molecule_from_template(&template, &pseudo_atoms, &pseudo_bonds);
    assert_eq!(
        build_rmsd_metric(
            &pseudo_rs,
            &(0..16).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        1
    );
    pseudo_atoms[9].1.y = -pseudo_atoms[9].1.y;
    let pseudo_c2 = make_synthetic_molecule_from_template(&template, &pseudo_atoms, &pseudo_bonds);
    assert_eq!(
        build_rmsd_metric(
            &pseudo_c2,
            &(0..16).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );
    // Achiral single center with two identical (R)-CH(Cl)Br branches permits swapping (-> 2).
    let achiral_rr_atoms = [
        (Element::C, Vec3::new(-1.0, 0.0, 0.0)),
        (Element::F, Vec3::new(-1.4, -1.2, 0.4)),
        (Element::C, Vec3::new(-1.5, 0.9, 1.0)),
        (Element::Cl, Vec3::new(-1.0, 1.9, 1.2)),
        (Element::Br, Vec3::new(-2.6, 0.9, 1.5)),
        (Element::C, Vec3::new(-1.5, 0.9, -1.0)),
        (Element::Br, Vec3::new(-1.0, 1.9, -1.2)),
        (Element::Cl, Vec3::new(-2.6, 0.9, -1.5)),
        (Element::C, Vec3::new(1.0, 0.0, 0.0)),
    ];
    let achiral_rr_bonds = [
        (0, 8, fd_chem::BondOrder::Single),
        (0, 1, fd_chem::BondOrder::Single),
        (0, 2, fd_chem::BondOrder::Single),
        (2, 3, fd_chem::BondOrder::Single),
        (2, 4, fd_chem::BondOrder::Single),
        (0, 5, fd_chem::BondOrder::Single),
        (5, 6, fd_chem::BondOrder::Single),
        (5, 7, fd_chem::BondOrder::Single),
    ];
    let achiral_rr =
        make_synthetic_molecule_from_template(&template, &achiral_rr_atoms, &achiral_rr_bonds);
    assert_eq!(
        build_rmsd_metric(
            &achiral_rr,
            &(0..9).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );
    // Geometric E/Z double bond with (R)/(S) branches stays constrained (-> 1), whereas
    // (R)/(R) branches make the double bond non-stereogenic (-> 2).
    let mut ez_rs_atoms = [
        (Element::C, Vec3::new(-0.7, 0.0, 0.0)),   // 0: C_left
        (Element::C, Vec3::new(0.7, 0.0, 0.0)),    // 1: C_right
        (Element::F, Vec3::new(1.5, 1.0, 0.0)),    // 2: F
        (Element::Cl, Vec3::new(1.5, -1.0, 0.0)),  // 3: Cl_right
        (Element::C, Vec3::new(-1.5, 1.0, 0.0)),   // 4: Ca (R)
        (Element::Cl, Vec3::new(-1.0, 1.9, 1.2)),  // 5: Cl_a
        (Element::Br, Vec3::new(-2.6, 1.0, 1.5)),  // 6: Br_a
        (Element::C, Vec3::new(-1.5, -1.0, 0.0)),  // 7: Cb (S)
        (Element::Cl, Vec3::new(-1.0, -1.9, 1.2)), // 8: Cl_b
        (Element::Br, Vec3::new(-2.6, -1.0, 1.5)), // 9: Br_b
    ];
    let ez_bonds = [
        (0, 1, fd_chem::BondOrder::Double),
        (1, 2, fd_chem::BondOrder::Single),
        (1, 3, fd_chem::BondOrder::Single),
        (0, 4, fd_chem::BondOrder::Single),
        (4, 5, fd_chem::BondOrder::Single),
        (4, 6, fd_chem::BondOrder::Single),
        (0, 7, fd_chem::BondOrder::Single),
        (7, 8, fd_chem::BondOrder::Single),
        (7, 9, fd_chem::BondOrder::Single),
    ];
    let ez_rs = make_synthetic_molecule_from_template(&template, &ez_rs_atoms, &ez_bonds);
    assert_eq!(
        build_rmsd_metric(
            &ez_rs,
            &(0..10).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        1
    );
    ez_rs_atoms[8].1.z = -ez_rs_atoms[8].1.z;
    ez_rs_atoms[9].1.z = -ez_rs_atoms[9].1.z;
    let ez_rr = make_synthetic_molecule_from_template(&template, &ez_rs_atoms, &ez_bonds);
    assert_eq!(
        build_rmsd_metric(
            &ez_rr,
            &(0..10).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );
    // Tetrahedral center carrying (E)-propenyl vs (Z)-propenyl branches stays stereogenic (-> 1),
    // whereas (E)/(E) drops the center (-> 2).
    let mut ez_pseudo_atoms = [
        (Element::C, Vec3::ZERO),                // 0: C0
        (Element::F, Vec3::new(0.0, -1.2, 0.6)), // 1: F
        (Element::C, Vec3::new(-1.2, 0.6, 0.3)), // 2: C1a
        (Element::C, Vec3::new(-2.4, 0.6, 0.3)), // 3: C2a
        (Element::C, Vec3::new(-2.8, 1.7, 0.3)), // 4: C3a (E)
        (Element::C, Vec3::new(1.2, 0.6, 0.3)),  // 5: C1b
        (Element::C, Vec3::new(2.4, 0.6, 0.3)),  // 6: C2b
        (Element::C, Vec3::new(2.8, -1.7, 0.3)), // 7: C3b (Z)
    ];
    let ez_pseudo_bonds = [
        (0, 1, fd_chem::BondOrder::Single),
        (0, 2, fd_chem::BondOrder::Single),
        (2, 3, fd_chem::BondOrder::Double),
        (3, 4, fd_chem::BondOrder::Single),
        (0, 5, fd_chem::BondOrder::Single),
        (5, 6, fd_chem::BondOrder::Double),
        (6, 7, fd_chem::BondOrder::Single),
    ];
    let ez_pseudo =
        make_synthetic_molecule_from_template(&template, &ez_pseudo_atoms, &ez_pseudo_bonds);
    assert_eq!(
        build_rmsd_metric(
            &ez_pseudo,
            &(0..8).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        1
    );
    ez_pseudo_atoms[7].1.y = 1.7;
    let ez_same =
        make_synthetic_molecule_from_template(&template, &ez_pseudo_atoms, &ez_pseudo_bonds);
    assert_eq!(
        build_rmsd_metric(
            &ez_same,
            &(0..8).collect::<Vec<_>>(),
            RmsdMetricKind::Symmetry
        )
        .unwrap()
        .automorphism_count,
        2
    );

    // (4) C(CF3)4 has 0 stereogenic centers (all 4 CF3 substituents are equivalent under
    //     1-WL refinement), giving 4! * (3!)^4 = 31,104 automorphisms (> 1024 cap), so
    //     metadata must explicitly mark exact=false and disclose the cap.
    let mut cap_atoms = vec![(Element::C, Vec3::ZERO)];
    let mut cap_bonds = Vec::new();
    let dirs = [
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(-1.0, 1.0, -1.0),
        Vec3::new(-1.0, -1.0, 1.0),
    ];
    for d in dirs {
        let c_idx = cap_atoms.len();
        cap_atoms.push((Element::C, d));
        cap_bonds.push((0, c_idx, fd_chem::BondOrder::Single));
        for k in 0..3 {
            let offset = match k {
                0 => Vec3::new(0.8, 0.0, 0.0),
                1 => Vec3::new(0.0, 0.8, 0.0),
                _ => Vec3::new(0.0, 0.0, 0.8),
            };
            let f_idx = cap_atoms.len();
            cap_atoms.push((Element::F, d + offset));
            cap_bonds.push((c_idx, f_idx, fd_chem::BondOrder::Single));
        }
    }
    let cap_mol = make_synthetic_molecule_from_template(&template, &cap_atoms, &cap_bonds);
    let cap_heavy: Vec<usize> = (0..cap_atoms.len()).collect();
    let cap_info = build_rmsd_metric(&cap_mol, &cap_heavy, RmsdMetricKind::Symmetry).unwrap();
    assert_eq!(cap_info.metric_name, "automorphism-capped-rmsd");
    assert!(!cap_info.exact);
    assert_eq!(cap_info.automorphism_count, MAX_RMSD_AUTOMORPHISMS);
    assert_eq!(
        cap_info.symmetry_fallback,
        Some("bounded-automorphism-cap-1024")
    );

    // (5) Symmetric neutral-amine dendritic branches with mixed (R)/(S) CH(Cl)Br leaves:
    //     connected DFS ordering solves exact equivalence cleanly, while an exhausted
    //     branch-search budget must honestly downgrade `exact` and record fallback provenance.
    let mut dend_atoms = vec![
        (Element::C, Vec3::ZERO),                // 0: central carbon
        (Element::F, Vec3::new(0.0, -1.2, 0.5)), // 1: F
        (Element::C, Vec3::new(0.0, 1.2, 0.5)),  // 2: Me
    ];
    let mut dend_bonds = vec![
        (0, 1, fd_chem::BondOrder::Single),
        (0, 2, fd_chem::BondOrder::Single),
    ];
    for side in 0..2usize {
        let sx = if side == 0 { -1.0 } else { 1.0 };
        let root_n = dend_atoms.len();
        dend_atoms.push((Element::N, Vec3::new(sx * 1.4, 0.0, 0.0)));
        dend_bonds.push((0, root_n, fd_chem::BondOrder::Single));
        for sub in 0..2usize {
            let sy = if sub == 0 { -1.2 } else { 1.2 };
            let mid_n = dend_atoms.len();
            dend_atoms.push((Element::N, Vec3::new(sx * 2.6, sy, 0.0)));
            dend_bonds.push((root_n, mid_n, fd_chem::BondOrder::Single));
            for leaf in 0..2usize {
                let sz = if leaf == 0 { -1.0 } else { 1.0 };
                // Make one leaf (S) and the remaining three (R) on each side so the two
                // top branches match under a unique pairing of subtrees while internal
                // sibling forks have nontrivial asymmetry.
                let parity_sign = if sub == 1 && leaf == 1 { -1.0 } else { 1.0 };
                let c_idx = dend_atoms.len();
                let cl_idx = c_idx + 1;
                let br_idx = c_idx + 2;
                let base = Vec3::new(sx * 3.8, sy * 1.4, sx * sz);
                dend_atoms.push((Element::C, base));
                dend_atoms.push((Element::Cl, base + Vec3::new(sx * 0.6, 0.9, sx * 0.2)));
                dend_atoms.push((
                    Element::Br,
                    base + Vec3::new(-sx * 0.5, 0.2, sx * parity_sign * 1.1),
                ));
                dend_bonds.push((mid_n, c_idx, fd_chem::BondOrder::Single));
                dend_bonds.push((c_idx, cl_idx, fd_chem::BondOrder::Single));
                dend_bonds.push((c_idx, br_idx, fd_chem::BondOrder::Single));
            }
        }
    }
    let dend_mol = make_synthetic_molecule_from_template(&template, &dend_atoms, &dend_bonds);
    let dend_heavy: Vec<usize> = (0..dend_atoms.len()).collect();
    let dend_exact = build_rmsd_metric(&dend_mol, &dend_heavy, RmsdMetricKind::Symmetry)
        .expect("dendritic amine symmetry RMSD");
    assert!(dend_exact.exact);
    assert!(dend_exact.symmetry_fallback.is_none());
    assert_eq!(dend_exact.automorphism_count, 8);

    let dend_bounded =
        build_rmsd_metric_with_visit_limit(&dend_mol, &dend_heavy, RmsdMetricKind::Symmetry, 4)
            .expect("bounded branch-search fallback");
    assert!(!dend_bounded.exact);
    assert_eq!(dend_bounded.metric_name, "automorphism-capped-rmsd");
    assert_eq!(
        dend_bounded.symmetry_fallback,
        Some("bounded-branch-stereo-equivalence")
    );
    assert_eq!(dend_bounded.automorphism_count, 4);

    // (6) Reordered linear 30-carbon alkane [0, 29, 1, 28, 2, 4, ..., 26, 3, 5, ..., 27]:
    //     WL colors + connected DFS enumeration resolves exact 2-fold symmetry without
    //     factorial backtracking; an exhausted enumeration visit budget also marks exact=false.
    let mut perm_order = vec![0usize, 29, 1, 28];
    for i in (2..=26).step_by(2) {
        perm_order.push(i);
    }
    for i in (3..=27).step_by(2) {
        perm_order.push(i);
    }
    let mut c30_pos = vec![0usize; 30];
    for (new_idx, &path_pos) in perm_order.iter().enumerate() {
        c30_pos[path_pos] = new_idx;
    }
    let mut c30_atoms = vec![(Element::C, Vec3::ZERO); 30];
    for (path_pos, &atom_idx) in c30_pos.iter().enumerate() {
        c30_atoms[atom_idx] = (Element::C, Vec3::new((path_pos as f64) * 1.4, 0.0, 0.0));
    }
    let c30_bonds: Vec<(usize, usize, fd_chem::BondOrder)> = (0..29)
        .map(|p| (c30_pos[p], c30_pos[p + 1], fd_chem::BondOrder::Single))
        .collect();
    let c30_mol = make_synthetic_molecule_from_template(&template, &c30_atoms, &c30_bonds);
    let c30_heavy: Vec<usize> = (0..30).collect();
    let c30_info = build_rmsd_metric(&c30_mol, &c30_heavy, RmsdMetricKind::Symmetry)
        .expect("reordered C30 symmetry RMSD");
    assert!(c30_info.exact);
    assert!(c30_info.symmetry_fallback.is_none());
    assert_eq!(c30_info.automorphism_count, 2);

    let enum_bounded = build_rmsd_metric_with_limits(
        &cap_mol,
        &cap_heavy,
        RmsdMetricKind::Symmetry,
        MAX_BRANCH_ISO_VISITS,
        64,
    )
    .expect("bounded enumeration visit cap");
    assert!(!enum_bounded.exact);
    assert_eq!(enum_bounded.metric_name, "automorphism-capped-rmsd");
    assert_eq!(
        enum_bounded.symmetry_fallback,
        Some("bounded-automorphism-visit-cap")
    );
    assert!(enum_bounded.automorphism_count >= 1);
    assert!(enum_bounded.automorphism_count < MAX_RMSD_AUTOMORPHISMS);
}
