use fd_chem::gateway::{
    AtomId, DeclaredBondOrder, Dimensionality, Isotope, NativeLigandError as AdmissionError,
    NativeLigandRejection, SdfVersion, ValidatedChemicalState,
};
use fd_chem::native_ligand::{
    prepare_sdf_ligand, prepare_sdf_ligand_with_observed_phosphorus,
    prepare_sdf_ligand_with_stereo_policy, HydrogenAddition, NativeAtomId, NativeLigandError,
    NativeLigandOptions, NativeLigandPreparation, NativePhosphorusPreparation, NativeProfile,
    NativeStereoPolicy, PartialChargeModel, MAX_SDF_BYTES, MAX_SOURCE_ATOMS, STEREO_COORDINATES,
    STEREO_POLICY_OBSERVED_CARBON, STEREO_POLICY_OBSERVED_CARBON_AND_PHOSPHORUS,
    STEREO_POLICY_OBSERVED_PHOSPHORUS, STEREO_POLICY_STRICT,
};
use fd_chem::stereo::{BondStereo, ChiralParity};
use fd_chem::{
    build_molecular_system, build_molecular_system_with_profile, load_prepared_molecule, XsAtomType,
};
use fd_core::{LocalChart, Pose, Vec3};
use fd_scoring::ad4::{Ad4AtomType, Ad4Profile};
use fd_scoring::ad4_pose::Ad4Scratch;
use fd_scoring::ferrum_pose::FerrumScratch;
use fd_scoring::{ScoringProfileId, SearchBox, VinaPairScorer};
use std::fmt::Write;
use std::path::PathBuf;

#[derive(Clone, Copy)]
struct Atom<'a> {
    symbol: &'a str,
    position: [f64; 3],
    options: &'a str,
    parity: u8,
}

type Connection = (usize, usize, u8);

fn atom(symbol: &str, x: f64, y: f64, z: f64) -> Atom<'_> {
    Atom {
        symbol,
        position: [x, y, z],
        options: "",
        parity: 0,
    }
}

fn v3000(atoms: &[Atom<'_>], bonds: &[Connection], chiral: bool) -> String {
    let mut text = format!("WS29-A fixture\n{:20}3D\n\n  0  0  0  0  0  0            999 V3000\nM  V30 BEGIN CTAB\nM  V30 COUNTS {} {} 0 0 {}\nM  V30 BEGIN ATOM\n", "FerrumDock", atoms.len(), bonds.len(), u8::from(chiral));
    for (i, atom) in atoms.iter().enumerate() {
        let [x, y, z] = atom.position;
        writeln!(
            text,
            "M  V30 {} {} {x} {y} {z} 0{}",
            i + 1,
            atom.symbol,
            atom.options
        )
        .unwrap();
    }
    text.push_str("M  V30 END ATOM\nM  V30 BEGIN BOND\n");
    for (i, &(a, b, order)) in bonds.iter().enumerate() {
        writeln!(text, "M  V30 {} {order} {a} {b}", i + 1).unwrap();
    }
    text.push_str("M  V30 END BOND\nM  V30 END CTAB\nM  END\n$$$$\n");
    text
}

fn v2000(atoms: &[Atom<'_>], bonds: &[Connection], chiral: bool) -> String {
    let mut text = format!(
        "WS29-A fixture\n{:20}3D\n\n{:>3}{:>3}  0  0{:>3}  0            999 V2000\n",
        "FerrumDock",
        atoms.len(),
        bonds.len(),
        u8::from(chiral)
    );
    for atom in atoms {
        let [x, y, z] = atom.position;
        writeln!(
            text,
            "{x:10.4}{y:10.4}{z:10.4} {:3} 0  0{:3}  0  0  0  0  0  0  0  0  0",
            atom.symbol, atom.parity
        )
        .unwrap();
    }
    for &(a, b, order) in bonds {
        writeln!(text, "{a:3}{b:3}{order:3}  0  0  0  0").unwrap();
    }
    text.push_str("M  END\n$$$$\n");
    text
}

fn options(profile: NativeProfile, hydrogen_addition: HydrogenAddition) -> NativeLigandOptions {
    NativeLigandOptions {
        profile,
        hydrogen_addition,
    }
}

fn prepare(text: &str, profile: NativeProfile) -> NativeLigandPreparation {
    prepare_sdf_ligand(
        text.as_bytes(),
        SdfVersion::V3000,
        options(profile, HydrogenAddition::CompleteValence),
    )
    .unwrap()
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a} differs from {b} by more than {tolerance}"
    );
}

fn exact_source_coords(prep: &NativeLigandPreparation) {
    for (source, state) in prep.source().atoms.iter().zip(&prep.state().atoms) {
        assert_eq!(source.number, state.id.0);
        let Some(atom) = prep
            .prepared()
            .atoms()
            .iter()
            .find(|a| a.id == NativeAtomId::Source(state.id))
        else {
            assert_eq!(source.symbol, "H");
            continue;
        };
        let bits = |p: Vec3| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
        assert_eq!(bits(source.position), bits(state.position));
        assert_eq!(bits(source.position), bits(atom.position_angstrom));
    }
}

fn butanol() -> ([Atom<'static>; 5], [Connection; 4]) {
    // Same declared heavy geometry and retained polar H as the pinned
    // hand-authored one_torsion_ligand fixture.
    (
        [
            atom("C", 0., 0., 0.),
            atom("C", 1.53, 0., 0.),
            atom("C", 2.04, 1.44, 0.),
            atom("O", 3.47, 1.43, 0.),
            atom("H", 3.79, 2.34, 0.),
        ],
        [(1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1)],
    )
}

#[test]
fn native_conformer_coordinates_are_exact_and_hydrogen_transfer_is_auditable() {
    let (mut atoms, bonds) = butanol();
    atoms[0].position = [-0.0, 0.123456789012345, 0.];
    atoms[0].options = " MASS=13";
    atoms[4].options = " MASS=2";
    let text = v3000(&atoms, &bonds, false);
    let united = prepare(&text, NativeProfile::Ad4);
    let explicit = prepare(&text, NativeProfile::FerrumS0);
    assert_eq!(united.state().dimensionality, Dimensionality::Declared3d);
    assert_eq!(
        united.state().provenance.source_sha256,
        fd_chem::sha256_hex(text.as_bytes())
    );
    exact_source_coords(&united);
    exact_source_coords(&explicit);
    assert_eq!(
        united.prepared().atoms()[0].isotope,
        Isotope::MassNumber(13)
    );
    assert_eq!(united.prepared().atoms()[4].isotope, Isotope::MassNumber(2));
    assert_eq!(
        united.prepared().atoms()[0].position_angstrom.x.to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        united.charges().model,
        PartialChargeModel::RdkitGasteiger12V1
    );
    assert_eq!(
        united.charges().unmerged_charges_e,
        explicit.charges().unmerged_charges_e
    );
    assert_eq!(
        united
            .hydrogens()
            .iter()
            .filter(|h| h.prepared_index.is_none())
            .count(),
        7
    );
    assert!(explicit
        .hydrogens()
        .iter()
        .all(|h| h.prepared_index.is_some()));
    assert_eq!(united.hydrogens()[0].parent, AtomId(4));
    assert_eq!(united.hydrogens()[0].prepared_index, Some(4));
    assert_eq!(united.hydrogens()[0].transferred_charge_e, 0.);
    for atom in united.prepared().atoms() {
        let before = explicit
            .prepared()
            .atoms()
            .iter()
            .find(|a| a.id == atom.id)
            .unwrap()
            .partial_charge_e;
        let transfer: f64 = united
            .hydrogens()
            .iter()
            .filter(|h| NativeAtomId::Source(h.parent) == atom.id)
            .map(|h| h.transferred_charge_e)
            .sum();
        close(atom.partial_charge_e, before + transfer, 2e-16);
    }
    for h in &united.hydrogens()[1..] {
        let parent = united.state().atoms[h.parent.0 - 1].position;
        close((h.position_angstrom - parent).norm(), 1.09, 1e-14);
    }
    close(united.charges().partial_total_e, 0., 1e-12);
    let explicit_error =
        ValidatedChemicalState::from_sdf(text.as_bytes(), SdfVersion::V3000, 1).unwrap_err();
    assert!(matches!(
        &explicit_error,
        AdmissionError::Rejected {
            reason: NativeLigandRejection::UnsatisfiedValence {
                atom: AtomId(1),
                ..
            },
            ..
        }
    ));
    assert!(
        matches!(prepare_sdf_ligand(text.as_bytes(), SdfVersion::V3000, options(NativeProfile::Ad4, HydrogenAddition::ExplicitOnly)),
        Err(NativeLigandError::Admission(actual)) if actual == explicit_error)
    );
    assert_eq!(united.hydrogen_geometry_policy(), "native-local-h-v1");
    assert_eq!(united.torsion_policy(), "native-acyclic-heavy-rotors-v1");
    let (atoms, bonds) = butanol();
    let v2 = prepare_sdf_ligand(
        v2000(&atoms, &bonds, false).as_bytes(),
        SdfVersion::V2000,
        options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
    )
    .unwrap();
    exact_source_coords(&v2);
}

#[test]
fn conjugated_neutral_ester_is_ad4_qualified_by_atom_mapped_rdkit_parity() {
    let text = v3000(
        &[
            atom("C", 0., 0., 0.),
            atom("C", 1.5, 0., 0.),
            atom("O", 2.1, 1.1, 0.),
            atom("O", 2.2, -1.1, 0.),
            atom("C", 3.6, -1.1, 0.),
        ],
        &[(1, 2, 1), (2, 3, 2), (2, 4, 1), (4, 5, 1)],
        false,
    );
    let prep = prepare(&text, NativeProfile::Ad4);
    assert_eq!(prep.prepared().ad4_atom_type(3), Some(Ad4AtomType::OA));
    // Ester oxygen is sp2 as in RDKit; see ws29a_native_rdkit_parity.rs.
    assert_eq!(prep.charges().model, PartialChargeModel::RdkitGasteiger12V1);
    assert!(prep.prepared().ad4_sites().is_some());
}

#[test]
fn explicit_atom_charges_match_the_pinned_meeko_reference() {
    // Every graph has carbon first, followed by the indicated element. AddHs
    // appends H in parent order. WS29-A records the reference recipe.
    let cases: &[(&str, u8, &[f64])] = &[
        (
            "O",
            1,
            &[
                0.031940683717728,
                -0.399630243557307,
                0.052686631817630,
                0.052686631817630,
                0.052686631817630,
                0.209629664386690,
            ],
        ),
        (
            "O",
            2,
            &[
                0.106382253658542,
                -0.307097026186410,
                0.100357386263934,
                0.100357386263934,
            ],
        ),
        (
            "F",
            1,
            &[
                0.078507957114791,
                -0.254729738495739,
                0.058740593793649,
                0.058740593793649,
                0.058740593793649,
            ],
        ),
        (
            "Cl",
            1,
            &[
                0.010839185573870,
                -0.130430634198531,
                0.039863816208220,
                0.039863816208220,
                0.039863816208220,
            ],
        ),
        (
            "Br",
            1,
            &[
                -0.008478783163140,
                -0.096551507677219,
                0.035010096946786,
                0.035010096946786,
                0.035010096946786,
            ],
        ),
        (
            "I",
            1,
            &[
                -0.012097334964143,
                -0.090134358388300,
                0.034077231117481,
                0.034077231117481,
                0.034077231117481,
            ],
        ),
        (
            "S",
            1,
            &[
                -0.021450825072965,
                -0.182803759389940,
                0.034113353639709,
                0.034113353639709,
                0.034113353639709,
                0.101914523543779,
            ],
        ),
        (
            "S",
            2,
            &[
                -0.035149355872475,
                -0.097277364544278,
                0.066213360208376,
                0.066213360208376,
            ],
        ),
        (
            "N",
            1,
            &[
                -0.019502380004263,
                -0.333269054757071,
                0.038858758728168,
                0.038858758728168,
                0.038858758728168,
                0.118097579288416,
                0.118097579288416,
            ],
        ),
        (
            "N",
            3,
            &[0.046163383444775, -0.201967245309733, 0.155803861864959],
        ),
        (
            "C",
            3,
            &[
                -0.123544287428693,
                -0.123544287428693,
                0.123544287428693,
                0.123544287428693,
            ],
        ),
    ];
    for &(symbol, order, reference) in cases {
        let text = v3000(
            &[atom("C", 0., 0., 0.), atom(symbol, 1.4, 0., 0.)],
            &[(1, 2, order)],
            false,
        );
        let prep = prepare(&text, NativeProfile::Ad4);
        assert_eq!(prep.charges().model, PartialChargeModel::RdkitGasteiger12V1);
        assert_eq!(prep.charges().iterations, 12);
        let charges = &prep.charges().unmerged_charges_e;
        assert_eq!(charges.len(), reference.len());
        for ((_, actual), &expected) in charges.iter().zip(reference) {
            close(*actual, expected, 1e-12);
        }
        if symbol == "O" && order == 1 {
            let sites = prep.prepared().ad4_sites().unwrap();
            assert_eq!(sites.len(), 3);
            for (site, expected) in
                sites
                    .iter()
                    .zip([0.190000579170618, -0.399630243557307, 0.209629664386690])
            {
                close(site.charge, expected, 1e-12);
            }
        }
    }
}

#[test]
fn fused_cycles_agree_across_kekule_and_aromatic_encodings() {
    let atoms = [
        (0., 0.7),
        (0., -0.7),
        (-1.21, -1.4),
        (-2.42, -0.7),
        (-2.42, 0.7),
        (-1.21, 1.4),
        (1.21, -1.4),
        (2.42, -0.7),
        (2.42, 0.7),
        (1.21, 1.4),
    ]
    .map(|(x, y)| atom("C", x, y, 0.));
    let bonds = [
        (1, 2, 2),
        (2, 3, 1),
        (3, 4, 2),
        (4, 5, 1),
        (5, 6, 2),
        (6, 1, 1),
        (2, 7, 1),
        (7, 8, 2),
        (8, 9, 1),
        (9, 10, 2),
        (10, 1, 1),
    ];
    let aromatic = bonds.map(|(a, b, _)| (a, b, 4));
    let kekule = prepare(&v3000(&atoms, &bonds, false), NativeProfile::Ad4);
    let declared = prepare(&v3000(&atoms, &aromatic, false), NativeProfile::Ad4);
    assert_eq!(kekule.perception(), declared.perception());
    assert!(declared.perception().iter().all(|b| b.ring && b.aromatic));
    assert_eq!(declared.prepared().torsions().active, 0);
    assert_eq!(declared.hydrogens().len(), 8);
    assert!(declared
        .prepared()
        .ad4_sites()
        .unwrap()
        .iter()
        .all(|s| s.atom_type == Ad4AtomType::A));
    assert_eq!(
        kekule.prepared().ad4_sites(),
        declared.prepared().ad4_sites()
    );
}

const HEXAGON_EDGES: [(usize, usize); 6] = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1)];
const HEXAGON_DOUBLE_EDGES: [&[usize]; 2] = [&[0, 2, 4], &[1, 3, 5]];

fn hexagon(symbols: [&str; 6]) -> [Atom<'_>; 6] {
    std::array::from_fn(|i| {
        let (sin, cos) = (i as f64 * std::f64::consts::TAU / 6.).sin_cos();
        atom(symbols[i], 1.4 * cos, 1.4 * sin, 0.)
    })
}

fn check_heteroaromatic_encodings(
    atoms: &[Atom<'_>],
    ring_edges: &[(usize, usize)],
    kekule_doubles: [&[usize]; 2],
    extra_bonds: &[Connection],
    acceptors: &[usize],
    nonaccepting_donors: &[(usize, usize)],
    (hydrogen_count, meeko_site_charges): (usize, &[f64]),
) {
    for profile in [
        NativeProfile::Ad4,
        NativeProfile::Vina,
        NativeProfile::Vinardo,
    ] {
        let mut reference: Option<NativeLigandPreparation> = None;
        for (index, double_edges) in [None, Some(kekule_doubles[0]), Some(kekule_doubles[1])]
            .into_iter()
            .enumerate()
        {
            let bonds: Vec<_> = ring_edges
                .iter()
                .enumerate()
                .map(|(i, &(a, b))| {
                    let order =
                        double_edges.map_or(4, |doubles| 1 + u8::from(doubles.contains(&i)));
                    (a, b, order)
                })
                .chain(extra_bonds.iter().copied())
                .collect();
            let case = format!("{profile:?} encoding {index}");
            let sdf = v3000(atoms, &bonds, false);
            let prep = prepare_sdf_ligand(
                sdf.as_bytes(),
                SdfVersion::V3000,
                options(profile, HydrogenAddition::CompleteValence),
            )
            .unwrap_or_else(|err| panic!("{case}: {err}"));
            let prepared = prep.prepared();
            assert_eq!(prep.source().bonds.len(), bonds.len(), "{case}");
            for (source, &(a, b, order)) in prep.source().bonds.iter().zip(&bonds) {
                let expected = match order {
                    1 => DeclaredBondOrder::Single,
                    2 => DeclaredBondOrder::Double,
                    4 => DeclaredBondOrder::Aromatic,
                    _ => unreachable!("fixture bond order"),
                };
                assert_eq!(
                    (source.first, source.second, source.order),
                    (a, b, expected)
                );
            }
            exact_source_coords(&prep);
            assert!(prep.perception()[..ring_edges.len()]
                .iter()
                .all(|b| b.ring && b.aromatic && !b.amide));
            assert_eq!(prep.hydrogens().len(), hydrogen_count);
            assert_eq!(prep.charges().formal_total_e, 0);
            assert_eq!(prepared.torsions().active, 0);
            assert!(prepared.bonds().iter().all(|bond| !bond.rotatable));
            for &(i, expected_count) in nonaccepting_donors {
                let bound_hydrogens: Vec<_> = prep
                    .hydrogens()
                    .iter()
                    .filter(|h| h.parent == AtomId(i + 1))
                    .collect();
                assert_eq!(bound_hydrogens.len(), expected_count, "{case}, atom {i}");
                assert!(
                    bound_hydrogens
                        .iter()
                        .all(|h| h.position_angstrom.z.abs() < 1e-12),
                    "{case}, atom {i}: donor hydrogens must lie in the ring plane"
                );
            }
            if profile == NativeProfile::Ad4 {
                let sites = prepared.ad4_sites().unwrap();
                assert_eq!(prep.charges().model, PartialChargeModel::RdkitGasteiger12V1);
                assert_eq!(sites.len(), meeko_site_charges.len());
                for (site, &expected) in sites.iter().zip(meeko_site_charges) {
                    close(site.charge, expected, 1e-12);
                }
                for &i in acceptors {
                    assert_eq!(sites[i].atom_type, Ad4AtomType::NA, "{case}, atom {i}");
                }
                for &(i, _) in nonaccepting_donors {
                    assert_eq!(sites[i].atom_type, Ad4AtomType::N, "{case}, atom {i}");
                }
            } else {
                let (_, types) = prepared.xs_types().unwrap();
                for &i in acceptors {
                    assert_eq!(types[i], Some(XsAtomType::NA), "{case}, atom {i}");
                }
                for &(i, _) in nonaccepting_donors {
                    assert_eq!(types[i], Some(XsAtomType::ND), "{case}, atom {i}");
                }
            }
            if let Some(declared) = &reference {
                assert_eq!(prep.perception(), declared.perception(), "{case}");
                assert_eq!(prep.hydrogens(), declared.hydrogens(), "{case}");
                assert_eq!(prep.charges(), declared.charges(), "{case}");
                let declared = declared.prepared();
                assert_eq!(prepared.atoms(), declared.atoms(), "{case}");
                assert_eq!(prepared.bonds(), declared.bonds(), "{case}");
                assert_eq!(prepared.torsions(), declared.torsions(), "{case}");
                assert_eq!(prepared.ad4_sites(), declared.ad4_sites(), "{case}");
                assert_eq!(prepared.xs_types(), declared.xs_types(), "{case}");
            } else {
                reference = Some(prep);
            }
        }
    }
}

#[test]
fn pyrimidine_preparation_is_independent_of_bond_encoding() {
    check_heteroaromatic_encodings(
        &hexagon(["N", "C", "N", "C", "C", "C"]),
        &HEXAGON_EDGES,
        HEXAGON_DOUBLE_EDGES,
        &[],
        &[0, 2],
        &[],
        (
            4,
            &[
                -0.244831909561581,
                0.221000920843831,
                -0.244831909561581,
                0.114246462651149,
                0.040169972977032,
                0.114246462651149,
            ],
        ),
    );
}

#[test]
fn one_three_five_triazine_preparation_is_independent_of_bond_encoding() {
    check_heteroaromatic_encodings(
        &hexagon(["N", "C", "N", "C", "N", "C"]),
        &HEXAGON_EDGES,
        HEXAGON_DOUBLE_EDGES,
        &[],
        &[0, 2, 4],
        &[],
        (
            3,
            &[
                -0.224903631479512,
                0.224903631479512,
                -0.224903631479512,
                0.224903631479512,
                -0.224903631479512,
                0.224903631479512,
            ],
        ),
    );
}

#[test]
fn purine_preparation_is_independent_of_bond_encoding() {
    let atoms = [
        atom("C", 0., 0.7, 0.),
        atom("C", 0., -0.7, 0.),
        atom("N", -1.21, -1.4, 0.),
        atom("C", -2.42, -0.7, 0.),
        atom("N", -2.42, 0.7, 0.),
        atom("C", -1.21, 1.4, 0.),
        atom("N", 1.33, -1.13, 0.),
        atom("C", 2.15, 0., 0.),
        atom("N", 1.33, 1.13, 0.),
        // Keep the tautomer fixed by explicitly bonding H to N9 (atom 7).
        atom("H", 2.25, -1.43, 0.),
    ];
    let ring_edges = [
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, 1),
        (2, 7),
        (7, 8),
        (8, 9),
        (9, 1),
    ];
    check_heteroaromatic_encodings(
        &atoms,
        &ring_edges,
        [&[0, 2, 4, 8], &[1, 3, 5, 8]],
        &[(7, 10, 1)],
        &[2, 4, 8],
        &[(6, 1)],
        (
            4,
            &[
                0.125728858926365,
                0.160040446646091,
                -0.216924937430681,
                0.223786297865237,
                -0.242388378635364,
                0.144761714760477,
                -0.329156790219975,
                0.198602781960505,
                -0.233524918942822,
                0.169074925070167,
            ],
        ),
    );
}

#[test]
fn two_aminopyridine_preparation_is_independent_of_bond_encoding() {
    let mut atoms = hexagon(["N", "C", "C", "C", "C", "C"]).to_vec();
    atoms.push(atom("N", 1.375, 2.382, 0.));
    check_heteroaromatic_encodings(
        &atoms,
        &HEXAGON_EDGES,
        HEXAGON_DOUBLE_EDGES,
        &[(2, 7, 1)],
        &[0],
        &[(6, 2)],
        (
            6,
            &[
                -0.239787788312757,
                0.122766265814137,
                0.046331526009098,
                0.005380448710099,
                0.020249616899754,
                0.113271044717519,
                -0.383702812633850,
                0.157745849398000,
                0.157745849398000,
            ],
        ),
    );
}

#[test]
fn an_exocyclic_biaryl_bond_is_a_bridge_and_hindered_axes_are_rejected() {
    let mut atoms = Vec::new();
    let mut bonds = Vec::new();
    for ring in 0..2 {
        let direction = if ring == 0 { 1. } else { -1. };
        for i in 0..6 {
            let (sin, cos) = (i as f64 * std::f64::consts::TAU / 6.).sin_cos();
            atoms.push(atom("C", direction * (-2.1 + 1.4 * cos), 1.4 * sin, 0.));
            bonds.push((ring * 6 + i + 1, ring * 6 + (i + 1) % 6 + 1, 4));
        }
    }
    bonds.push((1, 7, 1));
    let biphenyl = prepare(&v3000(&atoms, &bonds, false), NativeProfile::Vina);
    assert!(biphenyl.perception()[..12]
        .iter()
        .all(|b| b.ring && b.aromatic));
    let bridge = biphenyl.perception()[12];
    assert!(!bridge.ring && !bridge.aromatic && bridge.conjugated_single);
    assert_eq!(biphenyl.prepared().torsions().active, 0);

    atoms.push(atom("F", -0.735, 2.364, 0.));
    atoms.push(atom("F", 0.735, 2.364, 0.));
    bonds.extend([(2, 13, 1), (8, 14, 1)]);
    let hindered = v3000(&atoms, &bonds, false);
    assert!(matches!(
        prepare_sdf_ligand(
            hindered.as_bytes(),
            SdfVersion::V3000,
            options(NativeProfile::Vina, HydrogenAddition::CompleteValence)
        ),
        Err(NativeLigandError::Bond(
            AtomId(1),
            AtomId(7),
            "potential axial stereochemistry"
        ))
    ));
}

#[test]
fn heterocycle_amide_and_zwitterion_types_are_chemical_state_dependent() {
    let methylamine = v3000(
        &[atom("N", 0., 0., 0.), atom("C", 1.45, 0., 0.)],
        &[(1, 2, 1)],
        false,
    );
    assert_eq!(
        prepare(&methylamine, NativeProfile::Ad4)
            .prepared()
            .ad4_sites()
            .unwrap()[0]
            .atom_type,
        Ad4AtomType::NA
    );
    for profile in [NativeProfile::Vina, NativeProfile::Vinardo] {
        assert_eq!(
            prepare(&methylamine, profile)
                .prepared()
                .xs_types()
                .unwrap()
                .1[0],
            Some(XsAtomType::NDA)
        );
    }
    let ring = std::array::from_fn::<_, 6, _>(|i| {
        let (sin, cos) = (i as f64 * std::f64::consts::TAU / 6.).sin_cos();
        atom(if i == 0 { "N" } else { "C" }, 1.4 * cos, 1.4 * sin, 0.)
    });
    let bonds = std::array::from_fn::<_, 6, _>(|i| (i + 1, (i + 1) % 6 + 1, 4));
    let pyridine = prepare(&v3000(&ring, &bonds, false), NativeProfile::Vina);
    assert_eq!(
        pyridine.prepared().xs_types().unwrap().1[0],
        Some(XsAtomType::NA)
    );
    let mut salt_free = ring;
    salt_free[0].options = " CHG=1";
    let pyridinium = prepare(&v3000(&salt_free, &bonds, false), NativeProfile::Vina);
    assert_eq!(
        pyridinium.prepared().xs_types().unwrap().1[0],
        Some(XsAtomType::ND)
    );
    close(pyridinium.charges().partial_total_e, 1., 1e-12);

    let mut pyrrole: Vec<_> = (0..5)
        .map(|i| {
            let (sin, cos) = (f64::from(i) * std::f64::consts::TAU / 5.).sin_cos();
            atom(if i == 0 { "N" } else { "C" }, 1.18 * cos, 1.18 * sin, 0.)
        })
        .collect();
    pyrrole.push(atom("H", 2.19, 0., 0.));
    let pyrrole_bonds = [
        (1, 2, 4),
        (2, 3, 4),
        (3, 4, 4),
        (4, 5, 4),
        (5, 1, 4),
        (1, 6, 1),
    ];
    let pyrrole = prepare(&v3000(&pyrrole, &pyrrole_bonds, false), NativeProfile::Vina);
    assert_eq!(
        pyrrole.prepared().xs_types().unwrap().1[0],
        Some(XsAtomType::ND)
    );
    assert!(pyrrole.perception()[..5].iter().all(|b| b.aromatic));
    assert!(!pyrrole.perception()[5].ring);

    let amide = [
        atom("C", -1.5, 0., 0.),
        atom("C", 0., 0., 0.),
        atom("O", 0.65, 1.1, 0.),
        atom("N", 0.65, -1.17, 0.),
        atom("C", 2.1, -1.17, 0.),
    ];
    let amide = prepare(
        &v3000(&amide, &[(1, 2, 1), (2, 3, 2), (2, 4, 1), (4, 5, 1)], false),
        NativeProfile::Vina,
    );
    assert!(amide.perception()[2].amide && amide.perception()[2].conjugated_single);
    assert_eq!(
        amide.prepared().xs_types().unwrap().1[3],
        Some(XsAtomType::ND)
    );
    assert_eq!(amide.prepared().torsions().active, 0);

    let mut glycine = [
        atom("N", -1.2, 0.8, 0.1),
        atom("C", 0., 0., 0.),
        atom("C", 1.45, 0.2, 0.),
        atom("O", 2., 1.25, 0.),
        atom("O", 2., -1., 0.),
    ];
    glycine[0].options = " CHG=1";
    glycine[4].options = " CHG=-1";
    let glycine = prepare(
        &v3000(
            &glycine,
            &[(1, 2, 1), (2, 3, 1), (3, 4, 2), (3, 5, 1)],
            false,
        ),
        NativeProfile::Ad4,
    );
    let rows = glycine.prepared().atoms();
    assert_eq!((rows[0].formal_charge, rows[4].formal_charge), (1, -1));
    assert_eq!(glycine.charges().formal_total_e, 0);
    close(glycine.charges().partial_total_e, 0., 1e-12);
    close(rows[3].partial_charge_e, rows[4].partial_charge_e, 1e-14);
    assert!(rows[3].partial_charge_e < -0.4);
    assert_eq!(glycine.prepared().ad4_atom_type(0), Some(Ad4AtomType::N));
    assert_eq!(
        glycine.charges().model,
        PartialChargeModel::RdkitGasteiger12V1
    );
    assert!(glycine.prepared().ad4_sites().is_some());
}

fn tetrahedron() -> ([Atom<'static>; 5], [Connection; 4]) {
    let mut atoms = [
        atom("C", 0., 0., 0.),
        atom("F", 0.8, 0.8, 0.8),
        atom("Cl", 1., -1., -1.),
        atom("Br", -1.1, 1.1, -1.1),
        atom("H", -0.63, -0.63, 0.63),
    ];
    atoms[0].parity = 2;
    atoms[0].options = " CFG=2";
    (atoms, [(1, 2, 1), (1, 3, 1), (1, 4, 1), (1, 5, 1)])
}

#[test]
fn absolute_tetrahedral_parity_tracks_atom_permutation_and_checks_3d() {
    let (mut atoms, bonds) = tetrahedron();
    let original = prepare(&v3000(&atoms, &bonds, true), NativeProfile::Vina);
    assert_eq!(
        original.stereo().tetrahedral_centers[0].parity,
        ChiralParity::Ccw
    );
    assert_eq!(
        original.stereo().tetrahedral_centers[0].neighbors,
        vec![1, 2, 3, 4]
    );
    atoms.swap(1, 2);
    atoms[0].parity = 1;
    let swapped = prepare_sdf_ligand(
        v2000(&atoms, &bonds, true).as_bytes(),
        SdfVersion::V2000,
        options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly),
    )
    .unwrap();
    assert_eq!(
        swapped.stereo().tetrahedral_centers[0].parity,
        ChiralParity::Cw
    );
    let types = |p: &NativeLigandPreparation| p.prepared().xs_types().unwrap().1.to_vec();
    assert_eq!(types(&original)[1], types(&swapped)[2]);
    assert_eq!(types(&original)[2], types(&swapped)[1]);
    for (a, b) in [(0, 0), (1, 2), (2, 1), (3, 3)] {
        close(
            original.prepared().atoms()[a].partial_charge_e,
            swapped.prepared().atoms()[b].partial_charge_e,
            1e-14,
        );
    }
    atoms[0].parity = 2;
    assert!(matches!(
        prepare_sdf_ligand(
            v2000(&atoms, &bonds, true).as_bytes(),
            SdfVersion::V2000,
            options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly)
        ),
        Err(NativeLigandError::Atom(_, _))
    ));
    assert!(!original
        .stereo()
        .preserves_permutation(&[0, 2, 1, 3, 4])
        .unwrap());
}

#[test]
fn sdf_alkene_geometry_supplies_e_z_and_is_invariant_to_reversing_endpoints() {
    let mut atoms = [
        atom("F", -1.37, 1.15, 0.),
        atom("C", -0.67, 0., 0.),
        atom("C", 0.67, 0., 0.),
        atom("Cl", 1.53, -1.44, 0.),
    ];
    let bonds = [(1, 2, 1), (2, 3, 2), (3, 4, 1)];
    let e = prepare(&v3000(&atoms, &bonds, false), NativeProfile::Vina);
    assert_eq!(e.stereo().double_bonds[0].stereo, BondStereo::E);
    atoms.reverse();
    let reversed = prepare(&v3000(&atoms, &bonds, false), NativeProfile::Vina);
    assert_eq!(reversed.stereo().double_bonds[0].stereo, BondStereo::E);
    assert_eq!(reversed.stereo().double_bonds[0].ref_a, Some(0));
    atoms[0].position[1] *= -1.;
    let z = prepare(&v3000(&atoms, &bonds, false), NativeProfile::Vina);
    assert_eq!(z.stereo().double_bonds[0].stereo, BondStereo::Z);
    assert_eq!(z.prepared().torsions().active, 0);
}

#[test]
fn shared_explicit_admission_preserves_the_same_source_graph_in_preparation() {
    let (mut atoms, bonds) = tetrahedron();
    atoms[0].options = "";
    atoms[0].parity = 0;
    atoms[2].symbol = "F";
    for (text, version) in [
        (v2000(&atoms, &bonds, false), SdfVersion::V2000),
        (v3000(&atoms, &bonds, false), SdfVersion::V3000),
    ] {
        let source = ValidatedChemicalState::from_sdf(text.as_bytes(), version, 1).unwrap();
        let prep = prepare_sdf_ligand(
            text.as_bytes(),
            version,
            options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly),
        )
        .unwrap();
        assert_eq!(source.as_state().atoms, prep.state().atoms);
        assert_eq!(source.as_state().bonds, prep.state().bonds);
        assert_eq!(
            source.as_state().state_id,
            prep.state().lineage.as_ref().unwrap().parent_state_id
        );
        assert!(prep.stereo().tetrahedral_centers.is_empty());
    }
}

#[test]
fn source_admission_preserves_the_shared_charge_boundary() {
    // Three single bonds satisfy oxonium valence, but the shared charge policy
    // only supports neutral oxygen and O−.
    let mut atoms = [
        atom("O", 0., 0., 0.),
        atom("C", 1.43, 0., 0.),
        atom("H", -0.4, 0.9, 0.),
        atom("H", -0.4, -0.45, 0.8),
    ];
    atoms[0].options = " CHG=1";
    let text = v3000(&atoms, &[(1, 2, 1), (1, 3, 1), (1, 4, 1)], false);
    let error =
        ValidatedChemicalState::from_sdf(text.as_bytes(), SdfVersion::V3000, 1).unwrap_err();
    assert!(matches!(
        error,
        AdmissionError::Rejected {
            reason: NativeLigandRejection::UnsupportedCharge {
                atom: AtomId(1),
                charge: 1
            },
            ..
        }
    ));
    let result = prepare_sdf_ligand(
        text.as_bytes(),
        SdfVersion::V3000,
        options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
    );
    assert!(matches!(result, Err(NativeLigandError::Admission(actual)) if actual == error));
}

fn nitromethane(swap_oxygens: bool) -> ([Atom<'static>; 7], [Connection; 6]) {
    let double_o = atom("O", 2.08, 1.08, 0.);
    let single_o_minus = Atom {
        options: " CHG=-1",
        ..atom("O", 2.08, -1.08, 0.)
    };
    let (o3, o4, b3, b4) = if swap_oxygens {
        (single_o_minus, double_o, 1, 2)
    } else {
        (double_o, single_o_minus, 2, 1)
    };
    (
        [
            atom("C", 0., 0., 0.),
            Atom {
                options: " CHG=1",
                ..atom("N", 1.49, 0., 0.)
            },
            o3,
            o4,
            atom("H", -0.36, 1.03, 0.),
            atom("H", -0.36, -0.51, 0.89),
            atom("H", -0.36, -0.51, -0.89),
        ],
        [
            (1, 2, 1),
            (2, 3, b3),
            (2, 4, b4),
            (1, 5, 1),
            (1, 6, 1),
            (1, 7, 1),
        ],
    )
}

#[test]
fn achiral_terminal_nitro_is_admitted_without_double_bond_stereo_or_graph_rewrite() {
    use fd_chem::{BondOrder, Element};

    for swap_oxygens in [false, true] {
        let (atoms, mut bonds) = nitromethane(swap_oxygens);
        let expected_charges = if swap_oxygens {
            [0, 1, -1, 0]
        } else {
            [0, 1, 0, -1]
        };
        let expected_orders = if swap_oxygens {
            [BondOrder::Single, BondOrder::Single, BondOrder::Double]
        } else {
            [BondOrder::Single, BondOrder::Double, BondOrder::Single]
        };
        for reverse_double in [false, true] {
            if reverse_double {
                let idx = if swap_oxygens { 2 } else { 1 };
                bonds[idx] = (bonds[idx].1, bonds[idx].0, bonds[idx].2);
            }
            let text = v3000(&atoms, &bonds, false);
            let admitted =
                ValidatedChemicalState::from_sdf(text.as_bytes(), SdfVersion::V3000, 1).unwrap();
            for addition in [
                HydrogenAddition::ExplicitOnly,
                HydrogenAddition::CompleteValence,
            ] {
                let vina = prepare_sdf_ligand(
                    text.as_bytes(),
                    SdfVersion::V3000,
                    options(NativeProfile::Vina, addition),
                )
                .unwrap();
                assert_eq!(admitted.as_state().atoms, vina.state().atoms);
                assert_eq!(admitted.as_state().bonds, vina.state().bonds);
                exact_source_coords(&vina);
                assert!(vina.stereo().double_bonds.is_empty());
                assert!(vina.stereo().tetrahedral_centers.is_empty());
                assert_eq!(vina.charges().formal_total_e, 0);
                close(vina.charges().partial_total_e, 0., 1e-12);

                let prepared = vina.prepared();
                assert_eq!(prepared.torsions().active, 0);
                let ids: Vec<_> = prepared.atoms().iter().map(|a| a.id).collect();
                assert_eq!(
                    ids,
                    [
                        NativeAtomId::Source(AtomId(1)),
                        NativeAtomId::Source(AtomId(2)),
                        NativeAtomId::Source(AtomId(3)),
                        NativeAtomId::Source(AtomId(4)),
                    ]
                );
                let elements: Vec<_> = prepared.atoms().iter().map(|a| a.element).collect();
                assert_eq!(elements, [Element::C, Element::N, Element::O, Element::O]);
                let charges: Vec<_> = prepared.atoms().iter().map(|a| a.formal_charge).collect();
                assert_eq!(charges, expected_charges);
                let bond_summary: Vec<_> = prepared
                    .bonds()
                    .iter()
                    .map(|b| {
                        (
                            b.atom_a.min(b.atom_b),
                            b.atom_a.max(b.atom_b),
                            b.order,
                            b.aromatic,
                        )
                    })
                    .collect();
                assert_eq!(
                    bond_summary,
                    [
                        (0, 1, expected_orders[0], false),
                        (1, 2, expected_orders[1], false),
                        (1, 3, expected_orders[2], false),
                    ]
                );
                assert_eq!(
                    prepared.xs_types().unwrap().1,
                    &[
                        Some(XsAtomType::CP),
                        Some(XsAtomType::NP),
                        Some(XsAtomType::OA),
                        Some(XsAtomType::OA),
                    ]
                );
            }

            let ad4 = prepare_sdf_ligand(
                text.as_bytes(),
                SdfVersion::V3000,
                options(NativeProfile::Ad4, HydrogenAddition::ExplicitOnly),
            )
            .unwrap();
            assert_eq!(ad4.charges().model, PartialChargeModel::ApproximateSigmaV1);
            assert!(ad4.prepared().ad4_sites().is_none());
            assert_eq!(
                [0, 1, 2, 3].map(|i| ad4.prepared().ad4_atom_type(i)),
                [
                    Some(Ad4AtomType::C),
                    Some(Ad4AtomType::N),
                    Some(Ad4AtomType::OA),
                    Some(Ad4AtomType::OA),
                ]
            );

            let ferrum = prepare_sdf_ligand(
                text.as_bytes(),
                SdfVersion::V3000,
                options(NativeProfile::FerrumS0, HydrogenAddition::ExplicitOnly),
            )
            .unwrap();
            assert_eq!(ferrum.prepared().atoms().len(), 7);
            assert!(ferrum.stereo().double_bonds.is_empty());
        }
    }

    let (atoms, bonds) = nitromethane(false);
    let v2 =
        v2000(&atoms, &bonds, false).replace("M  END\n", "M  CHG  2   2   1   4  -1\nM  END\n");
    let v2_prep = prepare_sdf_ligand(
        v2.as_bytes(),
        SdfVersion::V2000,
        options(NativeProfile::Vinardo, HydrogenAddition::ExplicitOnly),
    )
    .unwrap();
    assert!(v2_prep.stereo().double_bonds.is_empty());
    assert_eq!(
        v2_prep.prepared().xs_types().unwrap().1,
        &[
            Some(XsAtomType::CP),
            Some(XsAtomType::NP),
            Some(XsAtomType::OA),
            Some(XsAtomType::OA),
        ]
    );
    let exported = fd_chem::native_ligand::export::export_ligand(
        v2_prep.prepared(),
        fd_chem::native_ligand::export::ExportOptions {
            molecule_id: "nitromethane",
            preparation_options: "test",
            hydrogens: v2_prep.hydrogens(),
        },
    )
    .unwrap();
    let round_tripped = fd_chem::prepare_molecule(&exported.fdmol, &exported.pdbqt).unwrap();
    assert_eq!(
        round_tripped
            .atoms
            .iter()
            .map(|a| (a.element, a.formal_charge, a.xs_type))
            .collect::<Vec<_>>(),
        [
            (Element::C, Some(0), Some(XsAtomType::CP)),
            (Element::N, Some(1), Some(XsAtomType::NP)),
            (Element::O, Some(0), Some(XsAtomType::OA)),
            (Element::O, Some(-1), Some(XsAtomType::OA)),
        ]
    );

    // Composes with observed V2000 carbon/phosphorus stereo options without
    // relaxing strict carbon parity when chiral_flag is clear.
    let (base_tet, _) = tetrahedron();
    let chiral_nitro_atoms = [
        base_tet[0],
        base_tet[1],
        base_tet[2],
        Atom {
            options: " CHG=1",
            ..atom("N", -0.82, 0.82, -0.82)
        },
        base_tet[4],
        atom("O", -1.85, 1.35, -0.45),
        Atom {
            options: " CHG=-1",
            ..atom("O", -0.55, 0.95, -1.98)
        },
    ];
    let chiral_nitro_bonds = [
        (1, 2, 1),
        (1, 3, 1),
        (1, 4, 1),
        (1, 5, 1),
        (4, 6, 2),
        (4, 7, 1),
    ];
    let chiral_nitro_v2 = v2000(&chiral_nitro_atoms, &chiral_nitro_bonds, false)
        .replace("M  END\n", "M  CHG  2   4   1   7  -1\nM  END\n");
    for strict_res in [
        prepare_sdf_ligand(
            chiral_nitro_v2.as_bytes(),
            SdfVersion::V2000,
            options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly),
        )
        .map(|_| ()),
        p_prepare(
            &chiral_nitro_v2,
            SdfVersion::V2000,
            NativeProfile::Vina,
            HydrogenAddition::ExplicitOnly,
            NativeStereoPolicy::Strict,
        )
        .map(|_| ()),
    ] {
        assert!(matches!(
            strict_res,
            Err(NativeLigandError::Atom(
                AtomId(1),
                "tetrahedral center requires consistent absolute CTfile parity"
            ))
        ));
    }
    let carbon_admitted = observed_v2000(&chiral_nitro_v2).unwrap();
    assert!(carbon_admitted.stereo().double_bonds.is_empty());
    assert_eq!(
        carbon_admitted.stereo_provenance().observed_parity_centers,
        [NativeAtomId::Source(AtomId(1))]
    );
    let composed_admitted = p_prepare(
        &chiral_nitro_v2,
        SdfVersion::V2000,
        NativeProfile::Vina,
        HydrogenAddition::ExplicitOnly,
        OBSERVED,
    )
    .unwrap();
    assert!(composed_admitted.observed_phosphorus_centers().is_empty());
    assert!(composed_admitted
        .preparation()
        .stereo()
        .double_bonds
        .is_empty());
    assert_eq!(
        composed_admitted
            .preparation()
            .stereo_provenance()
            .observed_parity_centers,
        [NativeAtomId::Source(AtomId(1))]
    );

    // Aryl nitro on an aromatic ring carbon keeps ring aromaticity and
    // discrete charge-separated terminal nitro bond orders.
    let mut aryl = hexagon(["C", "C", "C", "C", "C", "C"]).to_vec();
    aryl.extend([
        Atom {
            options: " CHG=1",
            ..atom("N", 2.88, 0., 0.)
        },
        atom("O", 3.47, 1.08, 0.),
        Atom {
            options: " CHG=-1",
            ..atom("O", 3.47, -1.08, 0.)
        },
    ]);
    let mut aryl_bonds: Vec<_> = HEXAGON_EDGES.iter().map(|&(a, b)| (a, b, 4)).collect();
    aryl_bonds.extend([(1, 7, 1), (7, 8, 2), (7, 9, 1)]);
    let nitrobenzene = prepare(&v3000(&aryl, &aryl_bonds, false), NativeProfile::Vina);
    assert!(nitrobenzene.stereo().double_bonds.is_empty());
    assert!(nitrobenzene.perception()[..6].iter().all(|b| b.aromatic));
    assert!(nitrobenzene.perception()[6..].iter().all(|b| !b.aromatic));
}

#[test]
fn non_nitro_n_o_lookalikes_and_unsupported_hetero_double_bonds_remain_rejected() {
    let (valid_atoms, valid_bonds) = nitromethane(false);
    let valid_v3000 = v3000(&valid_atoms, &valid_bonds, false);
    let valid_v2000 = v2000(&valid_atoms, &valid_bonds, false)
        .replace("M  END\n", "M  CHG  2   2   1   4  -1\nM  END\n");

    // Explicit ambiguous cis/trans stereo on nitro N=O must fail closed.
    let v3_ambiguous = valid_v3000.replace("M  V30 2 2 2 3", "M  V30 2 2 2 3 CFG=2");
    assert!(prepare_sdf_ligand(
        v3_ambiguous.as_bytes(),
        SdfVersion::V3000,
        options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly),
    )
    .is_err());
    let v2_ambiguous = valid_v2000.replace("  2  3  2  0  0  0  0", "  2  3  2  3  0  0  0");
    assert!(prepare_sdf_ligand(
        v2_ambiguous.as_bytes(),
        SdfVersion::V2000,
        options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly),
    )
    .is_err());

    let stereo_rejected = [
        (
            "nitroso C-N=O",
            v3000(
                &[
                    atom("C", 0., 0., 0.),
                    atom("N", 1.45, 0., 0.),
                    atom("O", 2.08, 1.05, 0.),
                ],
                &[(1, 2, 1), (2, 3, 2)],
                false,
            ),
            (AtomId(2), AtomId(3)),
        ),
        (
            "nitrite ester C-O-N=O",
            v3000(
                &[
                    atom("C", 0., 0., 0.),
                    atom("O", 1.43, 0., 0.),
                    atom("N", 2.15, 1.15, 0.),
                    atom("O", 3.35, 1.15, 0.),
                ],
                &[(1, 2, 1), (2, 3, 1), (3, 4, 2)],
                false,
            ),
            (AtomId(3), AtomId(4)),
        ),
        (
            "nitrate ester C-O-[N+](=O)[O-]",
            v3000(
                &[
                    atom("C", 0., 0., 0.),
                    atom("O", 1.43, 0., 0.),
                    Atom {
                        options: " CHG=1",
                        ..atom("N", 2.25, 1.1, 0.)
                    },
                    atom("O", 3.45, 1.1, 0.),
                    Atom {
                        options: " CHG=-1",
                        ..atom("O", 1.65, 2.2, 0.)
                    },
                ],
                &[(1, 2, 1), (2, 3, 1), (3, 4, 2), (3, 5, 1)],
                false,
            ),
            (AtomId(3), AtomId(4)),
        ),
        (
            "nitramine C-NH-[N+](=O)[O-]",
            v3000(
                &[
                    atom("C", 0., 0., 0.),
                    atom("N", 1.45, 0., 0.),
                    Atom {
                        options: " CHG=1",
                        ..atom("N", 2.25, 1.1, 0.)
                    },
                    atom("O", 3.45, 1.1, 0.),
                    Atom {
                        options: " CHG=-1",
                        ..atom("O", 1.65, 2.2, 0.)
                    },
                ],
                &[(1, 2, 1), (2, 3, 1), (3, 4, 2), (3, 5, 1)],
                false,
            ),
            (AtomId(3), AtomId(4)),
        ),
        (
            "nitronic acid C-[N+](=O)OH (missing O- charge / external H)",
            v3000(
                &[
                    atom("C", 0., 0., 0.),
                    Atom {
                        options: " CHG=1",
                        ..atom("N", 1.49, 0., 0.)
                    },
                    atom("O", 2.08, 1.08, 0.),
                    atom("O", 2.08, -1.08, 0.),
                    atom("H", 3.04, -1.08, 0.),
                ],
                &[(1, 2, 1), (2, 3, 2), (2, 4, 1), (4, 5, 1)],
                false,
            ),
            (AtomId(2), AtomId(3)),
        ),
        (
            "O-alkyl nitronate C-[N+](=O)-O-C (external O substituent)",
            v3000(
                &[
                    atom("C", 0., 0., 0.),
                    Atom {
                        options: " CHG=1",
                        ..atom("N", 1.49, 0., 0.)
                    },
                    atom("O", 2.08, 1.08, 0.),
                    atom("O", 2.08, -1.08, 0.),
                    atom("C", 3.48, -1.08, 0.),
                ],
                &[(1, 2, 1), (2, 3, 2), (2, 4, 1), (4, 5, 1)],
                false,
            ),
            (AtomId(2), AtomId(3)),
        ),
        (
            "protonated C-[NH+]=O without O-",
            v3000(
                &[
                    atom("C", 0., 0., 0.),
                    Atom {
                        options: " CHG=1",
                        ..atom("N", 1.45, 0., 0.)
                    },
                    atom("O", 2.08, 1.08, 0.),
                    atom("H", 1.95, -0.88, 0.),
                ],
                &[(1, 2, 1), (2, 3, 2), (2, 4, 1)],
                false,
            ),
            (AtomId(2), AtomId(3)),
        ),
        (
            "thionitroso C-N=S",
            v3000(
                &[
                    atom("C", 0., 0., 0.),
                    atom("N", 1.45, 0., 0.),
                    atom("S", 2.25, 1.35, 0.),
                ],
                &[(1, 2, 1), (2, 3, 2)],
                false,
            ),
            (AtomId(2), AtomId(3)),
        ),
        (
            "phosphaalkene C=P",
            v3000(
                &[
                    atom("C", -1.45, 0.2, 0.),
                    atom("C", 0., 0., 0.),
                    atom("P", 1.67, 0., 0.),
                    atom("C", 2.65, 1.45, 0.),
                ],
                &[(1, 2, 1), (2, 3, 2), (3, 4, 1)],
                false,
            ),
            (AtomId(2), AtomId(3)),
        ),
        (
            "azo N=N",
            v3000(
                &[
                    atom("C", -1.35, 0.8, 0.),
                    atom("N", 0., 0., 0.),
                    atom("N", 1.25, 0., 0.),
                    atom("C", 2.1, -1.1, 0.),
                ],
                &[(1, 2, 1), (2, 3, 2), (3, 4, 1)],
                false,
            ),
            (AtomId(2), AtomId(3)),
        ),
    ];
    for (name, sdf, (first, second)) in stereo_rejected {
        for err in [
            prepare_sdf_ligand(
                sdf.as_bytes(),
                SdfVersion::V3000,
                options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
            )
            .expect_err(name),
            observed(
                &sdf,
                SdfVersion::V3000,
                HydrogenAddition::CompleteValence,
                OBSERVED,
            )
            .expect_err(name),
            p_prepare(
                &sdf,
                SdfVersion::V3000,
                NativeProfile::Vina,
                HydrogenAddition::CompleteValence,
                NativeStereoPolicy::Strict,
            )
            .expect_err(name),
            p_prepare(
                &sdf,
                SdfVersion::V3000,
                NativeProfile::Vina,
                HydrogenAddition::CompleteValence,
                OBSERVED,
            )
            .expect_err(name),
        ] {
            assert!(
                matches!(
                    err,
                    NativeLigandError::Bond(
                        a,
                        b,
                        "unsupported non-carbon double bond stereo"
                    ) if a == first && b == second
                ),
                "{name}: unexpected error {err:?}"
            );
        }
    }

    // Preserved #268 acyclic C=N imine/oxime contract: 3D-resolved geometry
    // perceives E/Z, while collinear N-substituent geometry fails closed.
    for (name, resolved, collinear) in [
        (
            "imine C=N",
            v3000(
                &[
                    atom("C", -0.7, 1.2, 0.),
                    atom("C", 0., 0., 0.),
                    atom("N", 1.28, 0., 0.),
                    atom("C", 2.05, 1.22, 0.),
                ],
                &[(1, 2, 1), (2, 3, 2), (3, 4, 1)],
                false,
            ),
            v3000(
                &[
                    atom("C", -0.7, 1.2, 0.),
                    atom("C", 0., 0., 0.),
                    atom("N", 1.28, 0., 0.),
                    atom("C", 2.70, 0., 0.),
                ],
                &[(1, 2, 1), (2, 3, 2), (3, 4, 1)],
                false,
            ),
        ),
        (
            "oxime C=N-OH",
            v3000(
                &[
                    atom("C", -0.7, 1.2, 0.),
                    atom("C", 0., 0., 0.),
                    atom("N", 1.28, 0., 0.),
                    atom("O", 2.05, 1.15, 0.),
                ],
                &[(1, 2, 1), (2, 3, 2), (3, 4, 1)],
                false,
            ),
            v3000(
                &[
                    atom("C", -0.7, 1.2, 0.),
                    atom("C", 0., 0., 0.),
                    atom("N", 1.28, 0., 0.),
                    atom("O", 2.68, 0., 0.),
                ],
                &[(1, 2, 1), (2, 3, 2), (3, 4, 1)],
                false,
            ),
        ),
    ] {
        let prep = prepare_sdf_ligand(
            resolved.as_bytes(),
            SdfVersion::V3000,
            options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
        )
        .unwrap_or_else(|err| panic!("{name}: {err:?}"));
        assert_eq!(prep.stereo().double_bonds.len(), 1, "{name}");
        assert_eq!(
            prep.stereo().double_bonds[0].stereo,
            BondStereo::Z,
            "{name}"
        );
        assert!(
            matches!(
                prepare_sdf_ligand(
                    collinear.as_bytes(),
                    SdfVersion::V3000,
                    options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
                ),
                Err(NativeLigandError::Bond(
                    AtomId(2),
                    AtomId(3),
                    "alkene 3D geometry does not uniquely encode cis or trans"
                ))
            ),
            "{name} collinear geometry must fail closed"
        );
    }

    // Missing or altered formal charges on a nitro connectivity fail closed
    // across both ExplicitOnly and CompleteValence.
    for (name, bad) in [
        ("missing N+ charge", valid_v3000.replace(" CHG=1", "")),
        ("missing O- charge", valid_v3000.replace(" CHG=-1", "")),
        (
            "uncharged both",
            valid_v3000.replace(" CHG=1", "").replace(" CHG=-1", ""),
        ),
        ("wrong N charge", valid_v3000.replace("CHG=1", "CHG=2")),
        ("wrong O charge", valid_v3000.replace("CHG=-1", "CHG=-2")),
        (
            "pentavalent uncharged N(=O)=O",
            valid_v3000
                .replace(" CHG=1", "")
                .replace(" CHG=-1", "")
                .replace("M  V30 3 1 2 4", "M  V30 3 2 2 4"),
        ),
    ] {
        for addition in [
            HydrogenAddition::ExplicitOnly,
            HydrogenAddition::CompleteValence,
        ] {
            assert!(
                prepare_sdf_ligand(
                    bad.as_bytes(),
                    SdfVersion::V3000,
                    options(NativeProfile::Vina, addition),
                )
                .is_err(),
                "unexpectedly accepted {name} ({addition:?})"
            );
        }
    }
}

#[test]
fn invalid_or_ambiguous_source_records_fail_closed() {
    let (atoms, bonds) = butanol();
    let valid = v3000(&atoms, &bonds, false);
    let attempt = |input: &str| {
        prepare_sdf_ligand(
            input.as_bytes(),
            SdfVersion::V3000,
            options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
        )
    };
    let (stereo_atoms, stereo_bonds) = tetrahedron();
    let stereo = v3000(&stereo_atoms, &stereo_bonds, true);
    for (name, input) in [
        ("salt", v3000(&[atoms[0], Atom { options: " CHG=1", ..atom("Na", 4., 0., 0.) }], &[], false)),
        ("disconnected ordinary fragments", v3000(&atoms, &bonds[..2], false)),
        ("2D", valid.replacen("3D", "2D", 1)),
        ("undeclared dimensions", valid.replacen("3D", "  ", 1)),
        ("radical", valid.replace("C 0 0 0 0", "C 0 0 0 0 RAD=2")),
        ("metal", valid.replace("O 3.47", "Zn 3.47")),
        ("nonfinite", valid.replace("C 1.53", "C NaN")),
        ("missing atom", valid.replace("M  V30 2 C 1.53 0 0 0\n", "")),
        ("duplicate atom ID", valid.replace("M  V30 2 C", "M  V30 1 C")),
        ("duplicate bond ID", valid.replace("M  V30 2 1 2 3", "M  V30 1 1 2 3")),
        ("duplicate bond pair", valid.replace("M  V30 2 1 2 3", "M  V30 2 1 2 1")),
        ("missing terminator", valid.replace("M  END\n", "")),
        ("extra record", valid.repeat(2)),
        ("empty", String::new()),
        ("query bond", valid.replace("M  V30 1 1 1 2", "M  V30 1 5 1 2")),
        ("unresolved valence", valid.replace("O 3.47 1.43 0 0", "O 3.47 1.43 0 0 VAL=3")),
        ("overvalence", valid.replace("M  V30 3 1 3 4", "M  V30 3 3 3 4")),
        ("disallowed aromatic bridge", valid.replace("M  V30 1 1 1 2", "M  V30 1 4 1 2")),
        ("ambiguous tetrahedral parity", stereo.replace("CFG=2", "CFG=3")),
        ("unmarked tetrahedral parity", stereo.replace(" CFG=2", "")),
        ("relative tetrahedral parity", stereo.replace("COUNTS 5 4 0 0 1", "COUNTS 5 4 0 0 0")),
        ("ambiguous bond stereo", valid.replace("M  V30 1 1 1 2", "M  V30 1 1 1 2 CFG=2")),
        ("enhanced stereo", stereo.replace("M  V30 END CTAB", "M  V30 BEGIN COLLECTION\nM  V30 MDLV30/STEREL1 ATOMS=(1 1)\nM  V30 END COLLECTION\nM  V30 END CTAB")),
        ("cumulated axial stereochemistry", v3000(&[atom("C", -1.3, 0., 0.), atom("C", 0., 0., 0.), atom("C", 1.3, 0., 0.)], &[(1, 2, 2), (2, 3, 2)], false)),
    ] {
        assert!(attempt(&input).is_err(), "unexpectedly accepted {name}");
    }
    assert!(matches!(
        attempt(&"x".repeat(MAX_SDF_BYTES + 1)),
        Err(NativeLigandError::Limit(_))
    ));
    let oversized = vec![atoms[0]; MAX_SOURCE_ATOMS + 1];
    assert!(matches!(
        attempt(&v3000(&oversized, &[], false)),
        Err(NativeLigandError::Limit(_))
    ));
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

fn finite_difference(z: &[f64], analytic: &[f64], mut evaluation: impl FnMut(&[f64]) -> f64) {
    let eps = 1e-6;
    for (i, &gradient) in analytic.iter().enumerate() {
        let mut point = z.to_vec();
        point[i] += eps;
        let upper = evaluation(&point);
        point[i] -= 2. * eps;
        let lower = evaluation(&point);
        close(
            (upper - lower) / (2. * eps),
            gradient,
            1e-5 * (1. + gradient.abs()),
        );
    }
    assert!(analytic[6].abs() > 1e-4, "torsion column was not exercised");
}

#[test]
fn scoring_kinematics_and_fixed_chart_gradients_match_legacy_on_pinned_geometry() {
    let (atoms, bonds) = butanol();
    let text = v3000(&atoms, &bonds, false);
    let receptor = load_prepared_molecule(&fixture("mini_receptor.fdmol")).unwrap();
    let ligand = load_prepared_molecule(&fixture("one_torsion_ligand.fdmol")).unwrap();
    let search = SearchBox::new(Vec3::ZERO, Vec3::new(30., 30., 30.)).unwrap();
    let chart = LocalChart::new(Pose::identity(1)).unwrap();
    let z = [0.2, -0.14, 3.7, 0.12, -0.08, 0.11, 0.31];
    let pose = chart.pose_at(&z).unwrap();
    for (native, profile) in [
        (NativeProfile::Vina, ScoringProfileId::Vina),
        (NativeProfile::Vinardo, ScoringProfileId::Vinardo),
    ] {
        let prepared = prepare(&text, native);
        let native = prepared.prepared();
        let scorer = VinaPairScorer::for_profile(profile);
        let reference = if profile == ScoringProfileId::Vina {
            build_molecular_system(&receptor, &ligand, search, scorer).unwrap()
        } else {
            build_molecular_system_with_profile(&receptor, &ligand, search, scorer, profile)
                .unwrap()
        };
        assert_eq!(native.kinematics(), &reference.kinematics);
        assert_eq!(native.root_atoms(), ligand.root_atom_indices);
        assert_eq!(native.bonded_exclusions(), &ligand.bonded_exclusions);
        assert_eq!(native.torsions().active, ligand.active_torsion_count);
        assert_eq!(native.torsions().torsdof, ligand.reported_torsdof.unwrap());
        assert_eq!(
            native.torsions().vina_effective,
            ligand.vina_effective_torsions
        );
        let model = native.xs_system(&receptor, search).unwrap();
        let result = model.evaluate_direct(&pose).unwrap();
        assert_eq!(result, reference.evaluate_direct(&pose).unwrap());
        let mut gradient = vec![0.; z.len()];
        chart
            .pullback_gradient(&z, &result.param_gradient, &mut gradient)
            .unwrap();
        finite_difference(&z, &gradient, |point| {
            model
                .evaluate_direct(&chart.pose_at(point).unwrap())
                .unwrap()
                .breakdown
                .search_objective
        });
    }

    let prepared = prepare(&text, NativeProfile::Ad4);
    let native = prepared.prepared();
    // The fixture's hand-set charges are independent of Gasteiger. Match the
    // derived charges explicitly to isolate site, score and kinematic parity.
    let mut charged_ligand = ligand.clone();
    for (atom, site) in charged_ligand
        .atoms
        .iter_mut()
        .zip(native.ad4_sites().unwrap())
    {
        atom.raw.partial_charge = site.charge;
    }
    let reference = fd_chem::ad4::PreparedAd4::new(&receptor, &charged_ligand).unwrap();
    assert_eq!(reference.ligand_sites, native.ad4_sites().unwrap());
    let profile = Ad4Profile::default();
    let ad4 = native
        .ad4_evaluator(reference.receptor_sites.clone(), profile, search)
        .unwrap();
    let ad4_ref = reference
        .direct_evaluator(&charged_ligand, profile, search)
        .unwrap();
    let mut scratch = Ad4Scratch::new();
    let mut analytic = vec![0.; z.len()];
    let mut objective = vec![0.; z.len()];
    let scored = ad4
        .evaluate_chart(&chart, &z, &mut scratch, &mut analytic, &mut objective)
        .unwrap();
    assert_eq!(
        scored,
        ad4_ref.evaluate(&pose, &mut Ad4Scratch::new()).unwrap()
    );
    finite_difference(&z, &objective, |point| {
        ad4.evaluate(&chart.pose_at(point).unwrap(), &mut scratch)
            .unwrap()
            .search_objective()
    });

    let prepared = prepare(&text, NativeProfile::FerrumS0);
    let native = prepared.prepared();
    let receptor = load_prepared_molecule(&fixture("pdb_complexes/1hsg/receptor.fdmol")).unwrap();
    let reference = fd_chem::ferrum::PreparedFerrum::new(&receptor, &ligand).unwrap();
    let ferrum = native.ferrum_s0_evaluator(&reference.receptor).unwrap();
    let ferrum_ref = reference.pose_evaluator_s0(&ligand).unwrap();
    let z = [26.8, 34.3, 3.7, 0.12, -0.08, 0.11, 0.31];
    let pose = chart.pose_at(&z).unwrap();
    let mut scratch = FerrumScratch::new();
    let scored = ferrum
        .evaluate_chart(&chart, &z, &mut scratch, &mut analytic, &mut objective)
        .unwrap();
    close(
        scored.energy(),
        ferrum_ref
            .evaluate(&pose, &mut FerrumScratch::new())
            .unwrap()
            .energy(),
        1e-12,
    );
    finite_difference(&z, &objective, |point| {
        ferrum
            .evaluate(&chart.pose_at(point).unwrap(), &mut scratch)
            .unwrap()
            .search_objective()
    });
}

#[test]
fn nested_acyclic_torsions_keep_rigid_bonds_and_exclude_exact_graph_distances() {
    let atoms = [
        atom("C", 0., 0., 0.),
        atom("C", 1.5, 0., 0.),
        atom("C", 2., 1.42, 0.),
        atom("C", 3.5, 1.5, 0.25),
        atom("C", 4.0, 2.9, 0.4),
    ];
    let bonds = [(1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1)];
    let native = prepare(&v3000(&atoms, &bonds, false), NativeProfile::Vina);
    let prepared = native.prepared();
    assert_eq!(prepared.torsions().active, 2);
    assert_eq!(prepared.root_atoms(), &[0, 1]);
    assert_eq!(
        prepared.kinematics().joints()[0].moving_atoms,
        vec![2, 3, 4]
    );
    assert_eq!(prepared.kinematics().joints()[1].moving_atoms, vec![3, 4]);
    assert_eq!(prepared.bonded_exclusions().get(&(0, 3)), Some(&3));
    assert_eq!(prepared.bonded_exclusions().get(&(0, 4)), None);
    let mut coords = vec![Vec3::ZERO; atoms.len()];
    let mut pose = Pose::identity(2);
    pose.torsions.copy_from_slice(&[0.37, -0.51]);
    prepared
        .kinematics()
        .apply_pose(&pose, &mut coords)
        .unwrap();
    for bond in prepared.bonds() {
        let reference = prepared.kinematics().reference_coords();
        close(
            (coords[bond.atom_a] - coords[bond.atom_b]).norm(),
            (reference[bond.atom_a] - reference[bond.atom_b]).norm(),
            1e-12,
        );
    }
}

/// Rewrite the V2000 stereo column (bond-block field 4) of one bond line.
fn v2000_with_bond_stereo(text: &str, bond: usize, code: u8) -> String {
    let count: usize = text.lines().nth(3).unwrap()[..3].trim().parse().unwrap();
    let first_bond = 4 + count;
    text.lines()
        .enumerate()
        .map(|(i, line)| {
            if i == first_bond + bond {
                format!("{}{code:3}{}", &line[..9], &line[12..])
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

#[test]
fn perceived_3d_sdf_accepts_wedges_but_never_undefined_bond_stereo() {
    let (atoms, bonds) = tetrahedron();
    let plain = v2000(&atoms, &bonds, true);
    let prepare_v2000 = |text: &str| {
        prepare_sdf_ligand(
            text.as_bytes(),
            SdfVersion::V2000,
            options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly),
        )
    };
    let reference = prepare_v2000(&plain).unwrap();
    for code in [1, 6] {
        let wedged = prepare_v2000(&v2000_with_bond_stereo(&plain, 0, code)).unwrap();
        // Parity comes from the 3D coordinates and the atom-block parity.
        assert_eq!(
            wedged.stereo().tetrahedral_centers,
            reference.stereo().tetrahedral_centers
        );
        assert_eq!(
            wedged.stereo().tetrahedral_centers[0].parity,
            ChiralParity::Ccw
        );
    }
    for code in [3, 4] {
        let error = prepare_v2000(&v2000_with_bond_stereo(&plain, 0, code)).unwrap_err();
        assert!(
            format!("{error:?}").contains("BondStereo"),
            "code {code}: {error:?}"
        );
    }
    // The strict explicit gateway still refuses wedges.
    assert!(ValidatedChemicalState::from_sdf(
        v2000_with_bond_stereo(&plain, 0, 1).as_bytes(),
        SdfVersion::V2000,
        0
    )
    .is_err());
}

fn methyl_phosphate() -> ([Atom<'static>; 6], [Connection; 5]) {
    (
        [
            atom("C", 0., 0., 0.),
            atom("O", 1.43, 0., 0.),
            atom("P", 2.2, 1.2, 0.),
            atom("O", 3.4, 1.2, 0.6),
            atom("O", 1.7, 2.3, 1.2),
            atom("O", 1.7, 2.3, -1.2),
        ],
        [(1, 2, 1), (2, 3, 1), (3, 4, 2), (3, 5, 1), (3, 6, 1)],
    )
}

#[test]
fn phosphate_and_phosphine_are_admitted_with_approximate_charges() {
    let (atoms, bonds) = methyl_phosphate();
    for profile in [
        NativeProfile::Vina,
        NativeProfile::Vinardo,
        NativeProfile::Ad4,
    ] {
        let prep = prepare(&v3000(&atoms, &bonds, false), profile);
        // Gasteiger parameters for P were not compared with RDKit.
        assert_eq!(prep.charges().model, PartialChargeModel::ApproximateSigmaV1);
        let p = prep
            .prepared()
            .atoms()
            .iter()
            .position(|a| a.id == NativeAtomId::Source(AtomId(3)))
            .unwrap();
        // Two P-OH hydrogens are generated; the P is sp3 and the
        // charge model stays approximate.
        assert_eq!(prep.hydrogens().len(), 5);
        match profile {
            NativeProfile::Ad4 => {
                assert_eq!(prep.prepared().ad4_atom_type(p), Some(Ad4AtomType::P));
                assert!(prep.prepared().ad4_sites().is_none());
            }
            _ => assert_eq!(
                prep.prepared().xs_types().unwrap().1[p],
                Some(XsAtomType::PP)
            ),
        }
    }
    // Trivalent phosphine: trimethylphosphine.
    let phosphine = [
        atom("P", 0., 0., 0.),
        atom("C", 1.4, 1.0, 0.8),
        atom("C", -1.4, 1.0, 0.8),
        atom("C", 0., -1.6, 0.8),
    ];
    let prep = prepare(
        &v3000(&phosphine, &[(1, 2, 1), (1, 3, 1), (1, 4, 1)], false),
        NativeProfile::Vina,
    );
    assert_eq!(prep.charges().model, PartialChargeModel::ApproximateSigmaV1);
    // Pentavalent phosphorus needs a P=X bond: four single bonds are rejected.
    let mut four = phosphine.to_vec();
    four.push(atom("C", 0., 0., -1.8));
    let rejected = prepare_sdf_ligand(
        v3000(&four, &[(1, 2, 1), (1, 3, 1), (1, 4, 1), (1, 5, 1)], false).as_bytes(),
        SdfVersion::V3000,
        options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
    );
    assert!(rejected.is_err());
}

/// Explicit-H, parity-zero neutral methyl phosphate with P first, so no
/// missing-H or unrelated rejection precedes the phosphorus decision.
fn explicit_h_methyl_phosphate() -> (Vec<Atom<'static>>, Vec<Connection>) {
    (
        vec![
            atom("P", 0., 0., 0.),
            atom("O", 0.854, 0.854, 0.854),
            atom("O", 0.912, -0.912, -0.912),
            atom("O", -0.912, 0.912, -0.912),
            atom("O", -0.912, -0.912, 0.912),
            atom("C", -2.342, -0.912, 0.912),
            atom("H", 0.912, -1.882, -0.912),
            atom("H", -0.912, 0.912, -1.882),
            atom("H", -2.705, 0.116, 0.912),
            atom("H", -2.705, -1.425, 1.801),
            atom("H", -2.705, -1.425, 0.023),
        ],
        vec![
            (1, 2, 2),
            (1, 3, 1),
            (1, 4, 1),
            (1, 5, 1),
            (5, 6, 1),
            (3, 7, 1),
            (4, 8, 1),
            (6, 9, 1),
            (6, 10, 1),
            (6, 11, 1),
        ],
    )
}

/// Explicit-H, parity-zero methylphosphine: trivalent P first.
fn explicit_h_methylphosphine() -> (Vec<Atom<'static>>, Vec<Connection>) {
    (
        vec![
            atom("P", 0., 0., 0.),
            atom("C", 1.85, 0., 0.),
            atom("H", -0.17, 1.41, 0.),
            atom("H", -0.17, -0.70, 1.22),
            atom("H", 2.213, 1.028, 0.),
            atom("H", 2.213, -0.513, 0.889),
            atom("H", 2.213, -0.513, -0.889),
        ],
        vec![
            (1, 2, 1),
            (1, 3, 1),
            (1, 4, 1),
            (2, 5, 1),
            (2, 6, 1),
            (2, 7, 1),
        ],
    )
}

#[test]
fn public_validated_state_refuses_phosphorus_but_3d_preparation_admits_it() {
    for (name, (atoms, bonds)) in [
        ("oxophosphate", explicit_h_methyl_phosphate()),
        ("phosphine", explicit_h_methylphosphine()),
    ] {
        for version in [SdfVersion::V2000, SdfVersion::V3000] {
            let text = match version {
                SdfVersion::V2000 => v2000(&atoms, &bonds, false),
                SdfVersion::V3000 => v3000(&atoms, &bonds, false),
            };
            let document = match version {
                SdfVersion::V2000 => fd_chem::gateway::parse_sdf_v2000(text.as_bytes()),
                SdfVersion::V3000 => fd_chem::gateway::parse_sdf_v3000(text.as_bytes()),
            }
            .unwrap();
            let record = document.single().unwrap();
            assert!(!record.chiral_flag);
            assert_eq!(record.atoms[0].symbol, "P");
            assert_eq!(record.atoms[0].stereo_parity, 0);
            assert_eq!(record.atoms[0].formal_charge, 0);
            // Public source admission has no phosphorus stereo model.
            let public = ValidatedChemicalState::from_sdf(text.as_bytes(), version, 1);
            assert!(
                public.is_err(),
                "public {name} {version:?} unexpectedly accepted the complete parity-zero P fixture"
            );
            assert!(
                matches!(
                    public,
                    Err(AdmissionError::Rejected {
                        reason: NativeLigandRejection::UnsupportedElement { atom: AtomId(1), ref symbol },
                        ..
                    }) if symbol == "P"
                ),
                "public {name} {version:?} must reject phosphorus: {public:?}"
            );
            // The same bytes pass only through the separate 3D preparation route.
            let prep = prepare_sdf_ligand(
                text.as_bytes(),
                version,
                options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly),
            )
            .unwrap_or_else(|e| panic!("3D {name} {version:?}: {e:?}"));
            exact_source_coords(&prep);
            assert_eq!(prep.source().atoms.len(), atoms.len());
            assert!(prep
                .hydrogens()
                .iter()
                .all(|h| matches!(h.atom, NativeAtomId::Source(_))));
            assert_eq!(prep.charges().model, PartialChargeModel::ApproximateSigmaV1);
            let p = prep
                .prepared()
                .atoms()
                .iter()
                .position(|a| a.id == NativeAtomId::Source(AtomId(1)))
                .unwrap();
            assert_eq!(
                prep.prepared().xs_types().unwrap().1[p],
                Some(XsAtomType::PP)
            );
        }
    }
}

fn oxime(oxygen_y: f64) -> String {
    let atoms = [
        atom("C", -0.7, 1.2, 0.),
        atom("C", 0., 0., 0.),
        atom("N", 1.28, 0., 0.),
        atom("O", 1.98, oxygen_y, 0.),
        atom("H", 2.9, 1.0, 0.),
    ];
    v3000(&atoms, &[(1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 1)], false)
}

#[test]
fn acyclic_imine_stereo_is_perceived_from_3d_and_fails_closed_when_ambiguous() {
    let stereo = |text: &str| {
        prepare_sdf_ligand(
            text.as_bytes(),
            SdfVersion::V3000,
            options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
        )
    };
    let z = stereo(&oxime(1.1)).unwrap();
    assert_eq!(z.stereo().double_bonds[0].stereo, BondStereo::Z);
    assert_eq!(z.stereo().double_bonds[0].ref_a, Some(0));
    assert_eq!(z.stereo().double_bonds[0].ref_b, Some(3));
    let e = stereo(&oxime(-1.1)).unwrap();
    assert_eq!(e.stereo().double_bonds[0].stereo, BondStereo::E);
    // Collinear N substituent: no cis/trans can be read from the geometry.
    assert!(stereo(&oxime(0.0)).is_err());
    // Equivalent carbon substituents carry no stereo.
    let acetone_oxime = v3000(
        &[
            atom("C", -0.7, 1.2, 0.),
            atom("C", 0., 0., 0.),
            atom("C", -0.7, -1.2, 0.),
            atom("N", 1.28, 0., 0.),
            atom("O", 1.98, 1.1, 0.),
            atom("H", 2.9, 1.0, 0.),
        ],
        &[(1, 2, 1), (2, 3, 1), (2, 4, 2), (4, 5, 1), (5, 6, 1)],
        false,
    );
    assert!(stereo(&acetone_oxime)
        .unwrap()
        .stereo()
        .double_bonds
        .is_empty());
    // Azo N=N stays unsupported rather than guessed.
    let azo = v3000(
        &[
            atom("C", -0.7, 1.0, 0.),
            atom("N", 0., 0., 0.),
            atom("N", 1.25, 0., 0.),
            atom("C", 1.95, 1.0, 0.),
        ],
        &[(1, 2, 1), (2, 3, 2), (3, 4, 1)],
        false,
    );
    assert!(stereo(&azo).is_err());
}

const OBSERVED: NativeStereoPolicy = NativeStereoPolicy::ObservedV2000CarbonParity3d;

fn observed(
    text: &str,
    version: SdfVersion,
    addition: HydrogenAddition,
    policy: NativeStereoPolicy,
) -> Result<NativeLigandPreparation, NativeLigandError> {
    prepare_sdf_ligand_with_stereo_policy(
        text.as_bytes(),
        version,
        options(NativeProfile::Vina, addition),
        policy,
    )
}

fn observed_v2000(text: &str) -> Result<NativeLigandPreparation, NativeLigandError> {
    observed(
        text,
        SdfVersion::V2000,
        HydrogenAddition::ExplicitOnly,
        OBSERVED,
    )
}

#[test]
fn observed_v2000_carbon_parity_is_opt_in_and_recorded() {
    let (atoms, bonds) = tetrahedron();
    let flag_clear = v2000(&atoms, &bonds, false);
    // The strict default and an explicit Strict policy reject the same bytes.
    for strict in [
        prepare_sdf_ligand(
            flag_clear.as_bytes(),
            SdfVersion::V2000,
            options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly),
        ),
        observed(
            &flag_clear,
            SdfVersion::V2000,
            HydrogenAddition::ExplicitOnly,
            NativeStereoPolicy::Strict,
        ),
    ] {
        assert!(matches!(
            strict,
            Err(NativeLigandError::Atom(
                AtomId(1),
                "tetrahedral center requires consistent absolute CTfile parity"
            ))
        ));
    }
    let admitted = observed_v2000(&flag_clear).unwrap();
    assert_eq!(
        admitted.stereo().tetrahedral_centers[0].parity,
        ChiralParity::Ccw
    );
    let provenance = admitted.stereo_provenance();
    assert_eq!(provenance.policy, OBSERVED);
    assert_eq!(provenance.policy_identifier, STEREO_POLICY_OBSERVED_CARBON);
    assert_eq!(provenance.coordinates, STEREO_COORDINATES);
    assert_eq!(
        provenance.observed_parity_centers,
        [NativeAtomId::Source(AtomId(1))]
    );
    // The source record is carried unchanged; nothing was rewritten to chiral.
    assert!(!admitted.source().chiral_flag);
    assert_eq!(admitted.source().atoms[0].stereo_parity, 2);
    exact_source_coords(&admitted);
    // Options (and thus option-derived identities) are untouched.
    assert_eq!(
        admitted.options(),
        options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly)
    );

    // A flagged record is the unchanged absolute rule; it relied on no relaxation.
    let flagged = v2000(&atoms, &bonds, true);
    let strict = prepare_sdf_ligand(
        flagged.as_bytes(),
        SdfVersion::V2000,
        options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly),
    )
    .unwrap();
    assert_eq!(
        strict.stereo_provenance().policy_identifier,
        STEREO_POLICY_STRICT
    );
    assert!(strict
        .stereo_provenance()
        .observed_parity_centers
        .is_empty());
    let flagged_opt_in = observed_v2000(&flagged).unwrap();
    assert!(flagged_opt_in
        .stereo_provenance()
        .observed_parity_centers
        .is_empty());
    assert_eq!(flagged_opt_in.stereo(), strict.stereo());
    assert_eq!(flagged_opt_in.stereo(), admitted.stereo());
}

#[test]
fn observed_v2000_carbon_parity_rejects_contradiction_and_missing_or_unknown_marks() {
    let (mut atoms, bonds) = tetrahedron();
    // Inverted parity, and the mirror-image geometry, both contradict the mark.
    atoms[0].parity = 1;
    assert!(matches!(
        observed_v2000(&v2000(&atoms, &bonds, false)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "tetrahedral parity disagrees with the 3D conformer"
        ))
    ));
    atoms[0].parity = 2;
    let mut mirror = atoms;
    for atom in &mut mirror {
        atom.position[0] = -atom.position[0];
    }
    assert!(matches!(
        observed_v2000(&v2000(&mirror, &bonds, false)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "tetrahedral parity disagrees with the 3D conformer"
        ))
    ));
    // Absent (0), "either" (3) and undefined marks are never promoted.
    for parity in [0, 3] {
        atoms[0].parity = parity;
        assert!(matches!(
            observed_v2000(&v2000(&atoms, &bonds, false)),
            Err(NativeLigandError::Atom(AtomId(1), _))
        ));
    }
}

#[test]
fn observed_v2000_carbon_parity_is_limited_to_distinct_neutral_carbon() {
    let (atoms, bonds) = tetrahedron();
    // Quaternary N+ (with a methyl so the record still contains carbon).
    let nitrogen = v2000(&atoms, &bonds, false)
        .replacen(" C   0  0  2", " N   0  3  2", 1)
        .replacen(" Cl  0  0  0", " C   0  0  0", 1);
    assert!(nitrogen.contains(" N   0  3  2") && !nitrogen.contains(" Cl "));
    let outcome = observed(
        &nitrogen,
        SdfVersion::V2000,
        HydrogenAddition::CompleteValence,
        OBSERVED,
    );
    assert!(matches!(
        outcome,
        Err(NativeLigandError::Atom(
            AtomId(1),
            "tetrahedral center requires consistent absolute CTfile parity"
        ))
    ));
    // Two interchangeable fluorines: not a stereocenter, so the mark is spurious.
    let (mut tied, bonds) = tetrahedron();
    tied[3] = atom("F", -1.1, 1.1, -1.1);
    assert!(matches!(
        observed_v2000(&v2000(&tied, &bonds, false)),
        Err(NativeLigandError::Atom(AtomId(1), _))
    ));
}

#[test]
fn observed_v2000_carbon_parity_requires_robust_source_tetrahedron() {
    let (mut atoms, bonds) = tetrahedron();
    // Planar substituents give no 3D parity at all.
    for atom in &mut atoms[1..] {
        atom.position[2] = 0.;
    }
    atoms[1].position = [1., 0., 0.];
    atoms[2].position = [-0.5, 0.87, 0.];
    atoms[3].position = [-0.5, -0.87, 0.];
    atoms[4].position = [0.0, 1.0, 0.];
    assert!(observed_v2000(&v2000(&atoms, &bonds, false)).is_err());
    // All substituents on one side: a nonzero signed volume, but the carbon
    // is outside its neighbors, so the observed reading is refused.
    atoms[1].position = [1., 0., 0.3];
    atoms[2].position = [-0.5, 0.87, 0.3];
    atoms[3].position = [-0.5, -0.87, 0.3];
    atoms[4].position = [0., 0., 1.];
    let mut messages = Vec::new();
    for parity in [1, 2] {
        atoms[0].parity = parity;
        match observed_v2000(&v2000(&atoms, &bonds, false)) {
            Err(NativeLigandError::Atom(AtomId(1), why)) => messages.push(why),
            other => panic!("{other:?}"),
        }
    }
    // Whichever mark agrees with the sign is still refused as non-robust.
    assert!(
        messages.contains(&"observed carbon parity requires robust source tetrahedral geometry")
    );
}

#[test]
fn observed_v2000_carbon_parity_implicit_hydrogen_follows_the_hydrogen_policy() {
    let (atoms, bonds) = tetrahedron();
    // Same stereocenter with the H left implicit.
    let implicit = v2000(&atoms[..4], &bonds[..3], false);
    let admitted = observed(
        &implicit,
        SdfVersion::V2000,
        HydrogenAddition::CompleteValence,
        OBSERVED,
    )
    .unwrap();
    assert_eq!(
        admitted.stereo().tetrahedral_centers[0].parity,
        ChiralParity::Ccw
    );
    assert_eq!(
        admitted.stereo_provenance().observed_parity_centers,
        [NativeAtomId::Source(AtomId(1))]
    );
    assert!(matches!(
        admitted.stereo_atom_ids()[4],
        NativeAtomId::GeneratedHydrogen { .. }
    ));
    // Denied: no hydrogen addition requested, or no opt-in.
    assert!(observed(
        &implicit,
        SdfVersion::V2000,
        HydrogenAddition::ExplicitOnly,
        OBSERVED
    )
    .is_err());
    assert!(observed(
        &implicit,
        SdfVersion::V2000,
        HydrogenAddition::CompleteValence,
        NativeStereoPolicy::Strict
    )
    .is_err());
}

#[test]
fn observed_carbon_parity_never_applies_to_v3000() {
    let (atoms, bonds) = tetrahedron();
    let flag_clear = v3000(&atoms, &bonds, false);
    for policy in [NativeStereoPolicy::Strict, OBSERVED] {
        assert!(matches!(
            observed(
                &flag_clear,
                SdfVersion::V3000,
                HydrogenAddition::ExplicitOnly,
                policy
            ),
            Err(NativeLigandError::Atom(
                AtomId(1),
                "tetrahedral center requires consistent absolute CTfile parity"
            ))
        ));
    }
    // The flagged V3000 parent behavior is unchanged under the opt-in policy.
    let flagged = v3000(&atoms, &bonds, true);
    let parent = prepare(&flagged, NativeProfile::Vina);
    let opted = observed(
        &flagged,
        SdfVersion::V3000,
        HydrogenAddition::CompleteValence,
        OBSERVED,
    )
    .unwrap();
    assert_eq!(parent.stereo(), opted.stereo());
    assert!(opted.stereo_provenance().observed_parity_centers.is_empty());
}

fn chair_ring(symbols: [&'static str; 6]) -> (Vec<Atom<'static>>, Vec<Connection>) {
    let atoms = (0..6)
        .map(|i| {
            let angle = i as f64 * std::f64::consts::TAU / 6.;
            let z = if i % 2 == 0 { 0.25 } else { -0.25 };
            atom(symbols[i], 1.45 * angle.cos(), 1.45 * angle.sin(), z)
        })
        .collect();
    let bonds = (0..6).map(|i| (i + 1, (i + 1) % 6 + 1, 1)).collect();
    (atoms, bonds)
}

fn chair_site(index: usize, axial: bool, length: f64) -> [f64; 3] {
    let angle = index as f64 * std::f64::consts::TAU / 6.;
    let sign = if index % 2 == 0 { 1. } else { -1. };
    let base = [1.45 * angle.cos(), 1.45 * angle.sin(), 0.25 * sign];
    let dir = if axial {
        [0., 0., sign]
    } else {
        let radial = (8_f64 / 9.).sqrt();
        [radial * angle.cos(), radial * angle.sin(), -sign / 3.]
    };
    std::array::from_fn(|k| base[k] + length * dir[k])
}

fn monosubstituted_cycloalkane(ring_size: usize) -> (Vec<Atom<'static>>, Vec<Connection>) {
    let chord = 1.50;
    let radius = chord / (2. * (std::f64::consts::PI / ring_size as f64).sin());
    let mut atoms: Vec<_> = (0..ring_size)
        .map(|i| {
            let angle = i as f64 * std::f64::consts::TAU / ring_size as f64;
            let z = if i % 2 == 0 { 0.18 } else { -0.18 };
            atom("C", radius * angle.cos(), radius * angle.sin(), z)
        })
        .collect();
    let mut bonds: Vec<_> = (0..ring_size)
        .map(|i| (i + 1, (i + 1) % ring_size + 1, 1))
        .collect();
    atoms.push(atom("C", radius + 1.48, 0., 0.58));
    bonds.push((1, ring_size + 1, 1));
    (atoms, bonds)
}

fn explicit_sdf_from_prepared(
    prep: &NativeLigandPreparation,
) -> (Vec<Atom<'static>>, Vec<Connection>) {
    let mut atoms: Vec<_> = prep
        .source()
        .atoms
        .iter()
        .map(|a| {
            let symbol = match a.symbol.as_str() {
                "C" => "C",
                "H" => "H",
                "O" => "O",
                "N" => "N",
                "S" => "S",
                "F" => "F",
                "Cl" => "Cl",
                "Br" => "Br",
                "I" => "I",
                _ => unreachable!("test element"),
            };
            atom(symbol, a.position.x, a.position.y, a.position.z)
        })
        .collect();
    let mut bonds: Vec<_> = prep
        .source()
        .bonds
        .iter()
        .map(|b| {
            let order = match b.order {
                DeclaredBondOrder::Single => 1,
                DeclaredBondOrder::Double => 2,
                DeclaredBondOrder::Triple => 3,
                DeclaredBondOrder::Aromatic => 4,
            };
            (b.first, b.second, order)
        })
        .collect();
    for h in prep.hydrogens() {
        if matches!(h.atom, NativeAtomId::GeneratedHydrogen { .. }) {
            atoms.push(atom(
                "H",
                h.position_angstrom.x,
                h.position_angstrom.y,
                h.position_angstrom.z,
            ));
            bonds.push((h.parent.0, atoms.len(), 1));
        }
    }
    (atoms, bonds)
}

#[test]
fn monosubstituted_and_gem_symmetric_saturated_monocycles_prepare_without_false_stereo() {
    for ring_size in 3..=8 {
        let (atoms, bonds) = monosubstituted_cycloalkane(ring_size);
        let prep = prepare(&v3000(&atoms, &bonds, false), NativeProfile::Vina);
        assert!(
            prep.stereo().tetrahedral_centers.is_empty(),
            "ring size {ring_size}"
        );
        assert_eq!(
            prep.prepared().torsions().active,
            0,
            "ring size {ring_size}"
        );
    }

    // Chair ethylcyclohexane exercises V2000/V3000, all scoring profiles,
    // explicit-only H admission, and preserves the strict explicit gateway gate.
    let (mut atoms, mut bonds) = chair_ring(["C"; 6]);
    let c7 = chair_site(0, false, 1.53);
    atoms.push(atom("C", c7[0], c7[1], c7[2]));
    atoms.push(atom("C", c7[0] + 0.85, c7[1] + 1.22, c7[2] + 0.35));
    bonds.extend([(1, 7, 1), (7, 8, 1)]);
    for profile in [
        NativeProfile::Vina,
        NativeProfile::Vinardo,
        NativeProfile::Ad4,
        NativeProfile::FerrumS0,
    ] {
        let prep = prepare(&v3000(&atoms, &bonds, false), profile);
        exact_source_coords(&prep);
        assert!(prep.stereo().tetrahedral_centers.is_empty());
        assert!(prep.perception()[..6].iter().all(|b| b.ring && !b.aromatic));
        assert!(prep.perception()[6..].iter().all(|b| !b.ring));
        assert_eq!(prep.charges().model, PartialChargeModel::ApproximateSigmaV1);
        assert_eq!(prep.prepared().torsions().active, 1);
        if profile == NativeProfile::Ad4 {
            assert!(prep.prepared().ad4_sites().is_none());
            assert_eq!(prep.prepared().ad4_atom_type(0), Some(Ad4AtomType::C));
        }
    }
    let v2 = prepare_sdf_ligand(
        v2000(&atoms, &bonds, false).as_bytes(),
        SdfVersion::V2000,
        options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
    )
    .unwrap();
    assert!(v2.stereo().tetrahedral_centers.is_empty());

    let completed = prepare(&v3000(&atoms, &bonds, false), NativeProfile::FerrumS0);
    let (explicit_atoms, explicit_bonds) = explicit_sdf_from_prepared(&completed);
    let explicit_v3000 = v3000(&explicit_atoms, &explicit_bonds, false);
    let explicit_prep = prepare_sdf_ligand(
        explicit_v3000.as_bytes(),
        SdfVersion::V3000,
        options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly),
    )
    .unwrap();
    assert!(explicit_prep.stereo().tetrahedral_centers.is_empty());
    // The strict explicit-state gateway keeps its local terminal-only boundary.
    assert!(matches!(
        ValidatedChemicalState::from_sdf(explicit_v3000.as_bytes(), SdfVersion::V3000, 1),
        Err(AdmissionError::Rejected {
            reason: NativeLigandRejection::PotentialTetrahedralStereo { atom: AtomId(1) },
            ..
        })
    ));

    // Gem-symmetric substituents and divalent neutral O/S heterocycles stay achiral.
    let (mut gem_f, mut gem_f_bonds) = chair_ring(["C"; 6]);
    let m1 = chair_site(0, false, 1.53);
    let f_eq = chair_site(3, false, 1.38);
    let f_ax = chair_site(3, true, 1.38);
    gem_f.extend([
        atom("C", m1[0], m1[1], m1[2]),
        atom("F", f_eq[0], f_eq[1], f_eq[2]),
        atom("F", f_ax[0], f_ax[1], f_ax[2]),
    ]);
    gem_f_bonds.extend([(1, 7, 1), (4, 8, 1), (4, 9, 1)]);
    assert!(
        prepare(&v3000(&gem_f, &gem_f_bonds, false), NativeProfile::Ad4)
            .stereo()
            .tetrahedral_centers
            .is_empty()
    );

    let mut gem_et = gem_f[..7].to_vec();
    let mut gem_et_bonds = gem_f_bonds[..7].to_vec();
    let e1 = chair_site(3, false, 1.53);
    let e2 = chair_site(3, true, 1.53);
    gem_et.extend([
        atom("C", e1[0], e1[1], e1[2]),
        atom("C", e1[0] - 0.9, e1[1] + 1.2, e1[2] - 0.3),
        atom("C", e2[0], e2[1], e2[2]),
        atom("C", e2[0] - 0.9, e2[1] - 1.2, e2[2] + 0.3),
    ]);
    gem_et_bonds.extend([(4, 8, 1), (8, 9, 1), (4, 10, 1), (10, 11, 1)]);
    assert!(
        prepare(&v3000(&gem_et, &gem_et_bonds, false), NativeProfile::Vina)
            .stereo()
            .tetrahedral_centers
            .is_empty()
    );

    for heteroatom in ["O", "S"] {
        let (mut hetero, mut hetero_bonds) = chair_ring(["C", "C", "C", heteroatom, "C", "C"]);
        hetero.push(atom("C", m1[0], m1[1], m1[2]));
        hetero_bonds.push((1, 7, 1));
        assert!(
            prepare(&v3000(&hetero, &hetero_bonds, false), NativeProfile::Vina)
                .stereo()
                .tetrahedral_centers
                .is_empty(),
            "heteroatom {heteroatom}"
        );
    }

    // A genuine declared chiral center on the exocyclic substituent stays enforced
    // while the attached monosubstituted cyclohexyl carbon remains non-stereogenic.
    let (mut chiral_sub, mut chiral_bonds) = chair_ring(["C"; 6]);
    let center = Vec3::new(c7[0], c7[1], c7[2]);
    let mut c_star = atom("C", center.x, center.y, center.z);
    c_star.options = " CFG=1";
    chiral_sub.extend([
        c_star,
        atom("F", center.x + 0.85, center.y + 0.95, center.z + 0.55),
        atom("Cl", center.x + 0.95, center.y - 1.35, center.z + 0.55),
        atom("H", center.x + 0.45, center.y + 0.10, center.z - 0.98),
    ]);
    chiral_bonds.extend([(1, 7, 1), (7, 8, 1), (7, 9, 1), (7, 10, 1)]);
    let text = v3000(&chiral_sub, &chiral_bonds, true);
    let result = prepare_sdf_ligand(
        text.as_bytes(),
        SdfVersion::V3000,
        options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
    );
    let prep = match result {
        Ok(prep) => prep,
        Err(NativeLigandError::Atom(
            AtomId(7),
            "tetrahedral parity disagrees with the 3D conformer",
        )) => {
            chiral_sub[6].options = " CFG=2";
            prepare(
                &v3000(&chiral_sub, &chiral_bonds, true),
                NativeProfile::Vina,
            )
        }
        Err(other) => panic!("unexpected error on chiral substituent + cyclohexyl: {other}"),
    };
    assert_eq!(prep.stereo().tetrahedral_centers.len(), 1);
    assert_eq!(prep.stereo().tetrahedral_centers[0].center_atom, 6);
}

#[test]
fn ring_symmetry_rejects_false_ties_and_asymmetric_isotopes() {
    let attempt = |text: &str| {
        prepare_sdf_ligand(
            text.as_bytes(),
            SdfVersion::V3000,
            options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
        )
    };
    let m1 = chair_site(0, false, 1.53);

    // 1-WL false tie without any declared atom parity: C4 carries (E)- and (Z)-2-fluorovinyl.
    let (mut ez_tie, mut ez_bonds) = chair_ring(["C"; 6]);
    let [ex, ey, ez] = chair_site(3, false, 1.52);
    let eq4 = Vec3::new(ex, ey, ez);
    let [ax, ay, az] = chair_site(3, true, 1.52);
    let ax4 = Vec3::new(ax, ay, az);
    ez_tie.extend([
        atom("C", m1[0], m1[1], m1[2]),
        // (E)-CH=CHF along -x in the x-y plane.
        atom("C", eq4.x, eq4.y, eq4.z),
        atom("H", eq4.x - 0.54, eq4.y + 0.94, eq4.z),
        atom("C", eq4.x - 1.34, eq4.y, eq4.z),
        atom("H", eq4.x - 1.88, eq4.y - 0.94, eq4.z),
        atom("F", eq4.x - 2.02, eq4.y + 1.15, eq4.z),
        // (Z)-CH=CHF along -z in the y-z plane (away from C4).
        atom("C", ax4.x, ax4.y, ax4.z),
        atom("H", ax4.x, ax4.y + 0.94, ax4.z - 0.54),
        atom("C", ax4.x, ax4.y, ax4.z - 1.34),
        atom("H", ax4.x, ax4.y + 0.94, ax4.z - 1.88),
        atom("F", ax4.x, ax4.y - 1.15, ax4.z - 2.02),
    ]);
    ez_bonds.extend([
        (1, 7, 1),
        (4, 8, 1),
        (8, 9, 1),
        (8, 10, 2),
        (10, 11, 1),
        (10, 12, 1),
        (4, 13, 1),
        (13, 14, 1),
        (13, 15, 2),
        (15, 16, 1),
        (15, 17, 1),
    ]);
    assert!(matches!(
        attempt(&v3000(&ez_tie, &ez_bonds, false)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "unresolved stereogenic substituent equivalence"
        ))
    ));

    // 1-WL false tie from (R)- vs (S)-chlorofluoromethyl substituents at C4.
    let (mut rs_tie, mut rs_bonds) = chair_ring(["C"; 6]);
    let mut r_arm = atom("C", eq4.x, eq4.y, eq4.z);
    r_arm.options = " CFG=1";
    let mut s_arm = atom("C", ax4.x, ax4.y, ax4.z);
    s_arm.options = " CFG=2";
    rs_tie.extend([
        atom("C", m1[0], m1[1], m1[2]),
        r_arm,
        atom("F", eq4.x - 0.85, eq4.y + 0.95, eq4.z + 0.55),
        atom("Cl", eq4.x - 0.95, eq4.y - 1.35, eq4.z + 0.55),
        atom("H", eq4.x - 0.55, eq4.y + 0.10, eq4.z - 0.92),
        s_arm,
        atom("F", ax4.x - 0.85, ax4.y + 0.95, ax4.z - 0.55),
        atom("Cl", ax4.x + 0.95, ax4.y - 1.35, ax4.z - 0.55),
        atom("H", ax4.x + 0.10, ax4.y + 0.55, ax4.z - 0.92),
    ]);
    rs_bonds.extend([
        (1, 7, 1),
        (4, 8, 1),
        (8, 9, 1),
        (8, 10, 1),
        (8, 11, 1),
        (4, 12, 1),
        (12, 13, 1),
        (12, 14, 1),
        (12, 15, 1),
    ]);
    assert!(matches!(
        attempt(&v3000(&rs_tie, &rs_bonds, true)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "unresolved stereogenic substituent equivalence"
        ))
    ));

    // Asymmetric apex H/D isotope keeps C2 and C6 tied in 1-WL labels yet creates cis/trans stereo.
    let (mut apex_hd, mut apex_hd_bonds) = chair_ring(["C"; 6]);
    let h4_eq = chair_site(3, false, 1.09);
    let h4_ax = chair_site(3, true, 1.09);
    let mut deuterium = atom("H", h4_ax[0], h4_ax[1], h4_ax[2]);
    deuterium.options = " MASS=2";
    apex_hd.extend([
        atom("C", m1[0], m1[1], m1[2]),
        atom("H", h4_eq[0], h4_eq[1], h4_eq[2]),
        deuterium,
    ]);
    apex_hd_bonds.extend([(1, 7, 1), (4, 8, 1), (4, 9, 1)]);
    assert!(matches!(
        attempt(&v3000(&apex_hd, &apex_hd_bonds, false)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "unresolved stereogenic substituent equivalence"
        ))
    ));
    // Positive symmetric-isotope control: C4(D)(D) restores exact arm/apex equivalence.
    apex_hd[7].options = " MASS=2";
    assert!(attempt(&v3000(&apex_hd, &apex_hd_bonds, false))
        .unwrap()
        .stereo()
        .tetrahedral_centers
        .is_empty());

    // Paired C2(H)(D) and C6(H)(D) also tie C2 and C6 constitutionally while creating ring stereo.
    let (mut paired_hd, mut paired_hd_bonds) = chair_ring(["C"; 6]);
    let h2_eq = chair_site(1, false, 1.09);
    let h2_ax = chair_site(1, true, 1.09);
    let h6_eq = chair_site(5, false, 1.09);
    let h6_ax = chair_site(5, true, 1.09);
    let mut d2 = atom("H", h2_ax[0], h2_ax[1], h2_ax[2]);
    d2.options = " MASS=2";
    let mut d6 = atom("H", h6_ax[0], h6_ax[1], h6_ax[2]);
    d6.options = " MASS=2";
    paired_hd.extend([
        atom("C", m1[0], m1[1], m1[2]),
        atom("H", h2_eq[0], h2_eq[1], h2_eq[2]),
        d2,
        atom("H", h6_eq[0], h6_eq[1], h6_eq[2]),
        d6,
    ]);
    paired_hd_bonds.extend([(1, 7, 1), (2, 8, 1), (2, 9, 1), (6, 10, 1), (6, 11, 1)]);
    assert!(matches!(
        attempt(&v3000(&paired_hd, &paired_hd_bonds, false)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "unresolved stereogenic substituent equivalence"
        ))
    ));

    // Single-arm 13C breaks arm equivalence so C1 becomes a true unassigned stereocenter.
    let (mut arm_13c, mut arm_13c_bonds) = chair_ring(["C"; 6]);
    arm_13c[1].options = " MASS=13";
    arm_13c.push(atom("C", m1[0], m1[1], m1[2]));
    arm_13c_bonds.push((1, 7, 1));
    assert!(matches!(
        attempt(&v3000(&arm_13c, &arm_13c_bonds, false)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "tetrahedral center requires consistent absolute CTfile parity"
        ))
    ));
}

#[test]
fn ring_symmetry_rejects_para_and_ring_relative_stereochemistry() {
    let attempt = |text: &str| {
        prepare_sdf_ligand(
            text.as_bytes(),
            SdfVersion::V3000,
            options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
        )
    };
    let m1 = chair_site(0, false, 1.53);

    // Both cis- and trans-1,4-disubstituted cyclohexanes carry para ring-relative stereo.
    for (axial, substituent) in [(false, "C"), (true, "C"), (false, "O")] {
        let (mut para, mut para_bonds) = chair_ring(["C"; 6]);
        let m4 = chair_site(3, axial, 1.50);
        para.extend([
            atom("C", m1[0], m1[1], m1[2]),
            atom(substituent, m4[0], m4[1], m4[2]),
        ]);
        para_bonds.extend([(1, 7, 1), (4, 8, 1)]);
        assert!(
            matches!(
                attempt(&v3000(&para, &para_bonds, false)),
                Err(NativeLigandError::Atom(
                    AtomId(1),
                    "unresolved stereogenic substituent equivalence"
                ))
            ),
            "axial={axial}, substituent={substituent}"
        );
    }

    // 1,3-dimethylcyclobutane (k = 4 apex ring-relative stereo).
    let (mut cyclobutane, mut cb_bonds) = monosubstituted_cycloalkane(4);
    cyclobutane.push(atom("C", cyclobutane[2].position[0] - 1.48, 0., -0.58));
    cb_bonds.push((3, 6, 1));
    assert!(matches!(
        attempt(&v3000(&cyclobutane, &cb_bonds, false)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "unresolved stereogenic substituent equivalence"
        ))
    ));

    // Meso 1,3,5-trimethylcyclohexane: even with declared C3/C5 parities, C1 is pseudoasymmetric.
    for (cfg3, cfg5) in [(" CFG=1", " CFG=2"), (" CFG=2", " CFG=1")] {
        let (mut meso, mut meso_bonds) = chair_ring(["C"; 6]);
        meso[2].options = cfg3;
        meso[4].options = cfg5;
        let m3 = chair_site(2, false, 1.53);
        let m5 = chair_site(4, false, 1.53);
        meso.extend([
            atom("C", m1[0], m1[1], m1[2]),
            atom("C", m3[0], m3[1], m3[2]),
            atom("C", m5[0], m5[1], m5[2]),
        ]);
        meso_bonds.extend([(1, 7, 1), (3, 8, 1), (5, 9, 1)]);
        assert!(attempt(&v3000(&meso, &meso_bonds, true)).is_err());
    }
}

#[test]
fn ring_symmetry_enforces_caps_and_keeps_unsupported_and_existing_gates_closed() {
    let attempt = |text: &str| {
        prepare_sdf_ligand(
            text.as_bytes(),
            SdfVersion::V3000,
            options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
        )
    };
    let m1 = chair_site(0, false, 1.53);

    // Ring-size cap: 9-membered monosubstituted monocycle fails closed.
    let (ring9, bonds9) = monosubstituted_cycloalkane(9);
    assert!(matches!(
        attempt(&v3000(&ring9, &bonds9, false)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "unresolved stereogenic substituent equivalence"
        ))
    ));

    // Exocyclic subtree atom cap on gem-disubstituted C4: two heptyl chains (22 atoms each > 16) fail closed.
    let (mut long_gem, mut long_bonds) = chair_ring(["C"; 6]);
    long_gem.push(atom("C", m1[0], m1[1], m1[2]));
    long_bonds.push((1, 7, 1));
    for (branch, sign) in [(false, -1.0_f64), (true, 1.0_f64)] {
        let mut prev = 4;
        let start = chair_site(3, branch, 1.53);
        for step in 0..7 {
            let idx = long_gem.len() + 1;
            long_gem.push(atom(
                "C",
                start[0] - step as f64 * 1.25,
                start[1] + sign * (0.4 + (step % 2) as f64 * 0.75),
                start[2] + sign * step as f64 * 0.45,
            ));
            long_bonds.push((prev, idx, 1));
            prev = idx;
        }
    }
    assert!(matches!(
        attempt(&v3000(&long_gem, &long_bonds, false)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "unresolved stereogenic substituent equivalence"
        ))
    ));

    // Bridged polycycle (1-methylbicyclo[2.2.2]octane) and spiro polycycle (2-methylspiro[3.5]nonane).
    let bicyclo = [
        atom("C", 0., 0., 1.28),
        atom("C", 1.22, 0., 0.65),
        atom("C", 1.22, 0., -0.65),
        atom("C", 0., 0., -1.28),
        atom("C", -0.61, 1.06, 0.65),
        atom("C", -0.61, 1.06, -0.65),
        atom("C", -0.61, -1.06, 0.65),
        atom("C", -0.61, -1.06, -0.65),
        atom("C", 0., 0., 2.80),
    ];
    let bicyclo_bonds = [
        (1, 2, 1),
        (2, 3, 1),
        (3, 4, 1),
        (1, 5, 1),
        (5, 6, 1),
        (6, 4, 1),
        (1, 7, 1),
        (7, 8, 1),
        (8, 4, 1),
        (1, 9, 1),
    ];
    assert!(matches!(
        attempt(&v3000(&bicyclo, &bicyclo_bonds, false)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "unresolved stereogenic substituent equivalence"
        ))
    ));

    let (mut spiro, mut spiro_bonds) = chair_ring(["C"; 6]);
    let s1 = chair_site(3, false, 1.52);
    let s3 = chair_site(3, true, 1.52);
    spiro.extend([
        atom("C", m1[0], m1[1], m1[2]),
        atom("C", s1[0], s1[1], s1[2]),
        atom("C", (s1[0] + s3[0]) * 0.5 - 1.05, 0., (s1[2] + s3[2]) * 0.5),
        atom("C", s3[0], s3[1], s3[2]),
    ]);
    spiro_bonds.extend([(1, 7, 1), (4, 8, 1), (8, 9, 1), (9, 10, 1), (10, 4, 1)]);
    assert!(matches!(
        attempt(&v3000(&spiro, &spiro_bonds, false)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "unresolved stereogenic substituent equivalence"
        ))
    ));

    // Trivalent ring N/P, charged N+, and unsaturated apex C4=O remain rejected.
    for apex in ["N", "P"] {
        let (mut hetero, mut hetero_bonds) = chair_ring(["C", "C", "C", apex, "C", "C"]);
        hetero.push(atom("C", m1[0], m1[1], m1[2]));
        hetero_bonds.push((1, 7, 1));
        assert!(
            matches!(
                attempt(&v3000(&hetero, &hetero_bonds, false)),
                Err(NativeLigandError::Atom(
                    AtomId(1),
                    "unresolved stereogenic substituent equivalence"
                ))
            ),
            "apex {apex}"
        );
    }
    let (mut piperidinium, mut pip_bonds) = chair_ring(["C", "C", "C", "N", "C", "C"]);
    piperidinium[3].options = " CHG=1";
    piperidinium.push(atom("C", m1[0], m1[1], m1[2]));
    pip_bonds.push((1, 7, 1));
    assert!(matches!(
        attempt(&v3000(&piperidinium, &pip_bonds, false)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "unresolved stereogenic substituent equivalence"
        ))
    ));

    let (mut ketone, mut ketone_bonds) = chair_ring(["C"; 6]);
    let o4 = chair_site(3, false, 1.22);
    ketone.extend([
        atom("C", m1[0], m1[1], m1[2]),
        atom("O", o4[0], o4[1], o4[2]),
    ]);
    ketone_bonds.extend([(1, 7, 1), (4, 8, 2)]);
    assert!(matches!(
        attempt(&v3000(&ketone, &ketone_bonds, false)),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "unresolved stereogenic substituent equivalence"
        ))
    ));

    // Declared CTfile parity (including V2000 observed-parity opt-in and wedges)
    // on an achiral monosubstituted ring stays fail-closed.
    for (cfg, chiral) in [
        (" CFG=1", true),
        (" CFG=2", true),
        (" CFG=3", true),
        (" CFG=1", false),
    ] {
        let (mut marked, mut marked_bonds) = chair_ring(["C"; 6]);
        marked[0].options = cfg;
        marked.push(atom("C", m1[0], m1[1], m1[2]));
        marked_bonds.push((1, 7, 1));
        assert!(
            matches!(
                attempt(&v3000(&marked, &marked_bonds, chiral)),
                Err(NativeLigandError::Atom(
                    AtomId(1),
                    "unresolved stereogenic substituent equivalence"
                ))
            ),
            "{cfg} chiral={chiral}"
        );
    }
    let (mut v2_ring, mut v2_bonds) = chair_ring(["C"; 6]);
    v2_ring.push(atom("C", m1[0], m1[1], m1[2]));
    v2_bonds.push((1, 7, 1));
    let wedged_v2 = v2000_with_bond_stereo(&v2000(&v2_ring, &v2_bonds, false), 6, 1);
    assert!(matches!(
        observed(
            &wedged_v2,
            SdfVersion::V2000,
            HydrogenAddition::CompleteValence,
            OBSERVED
        ),
        Err(NativeLigandError::Atom(
            AtomId(1),
            "unresolved stereogenic substituent equivalence"
        ))
    ));
    for parity in [1, 2] {
        v2_ring[0].parity = parity;
        assert!(matches!(
            observed(
                &v2000(&v2_ring, &v2_bonds, false),
                SdfVersion::V2000,
                HydrogenAddition::CompleteValence,
                OBSERVED
            ),
            Err(NativeLigandError::Atom(
                AtomId(1),
                "unresolved stereogenic substituent equivalence"
            ))
        ));
    }

    // Existing alkene E/Z gate stays fail-closed on (fluoromethylene)cyclohexane.
    let (mut alkene_ring, mut alkene_bonds) = chair_ring(["C"; 6]);
    alkene_ring[0].position[2] = 0.;
    alkene_ring.extend([atom("C", 2.79, 0., 0.), atom("F", 3.47, 1.15, 0.)]);
    alkene_bonds.extend([(1, 7, 2), (7, 8, 1)]);
    assert!(matches!(
        attempt(&v3000(&alkene_ring, &alkene_bonds, false)),
        Err(NativeLigandError::Bond(
            AtomId(1),
            AtomId(7),
            "unresolved alkene substituent equivalence"
        ))
    ));
}

// ---- observed neutral oxo-P(V) parity (explicit additive entry point) ----

/// Logical atoms: 1 P, 2 P=O, 3 P-OH, 4 and 5 bridging O (4-methyl, 5-ethyl),
/// 6 hydroxyl H, then the carbon/H substituents. `order[l - 1]` is the 0-based
/// source row of logical atom `l`; `rotate` rigidly rotates every coordinate.
fn p_motif(
    order: &[usize],
    rotate: bool,
    parity: u8,
    ethyl: bool,
) -> (Vec<Atom<'static>>, Vec<Connection>) {
    let dirs: [[f64; 3]; 4] = [[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]];
    let unit = |v: [f64; 3]| {
        let n = v.iter().map(|c| c * c).sum::<f64>().sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    };
    let add =
        |a: [f64; 3], b: [f64; 3], k: f64| [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    // Three hydrogens (or fewer) around `c`, pointing away along `u`.
    let fan = |c: [f64; 3], u: [f64; 3], n: usize| -> Vec<[f64; 3]> {
        let e1 = unit(cross(u, [0.3, 0.5, 0.8]));
        let e2 = cross(u, e1);
        (0..n)
            .map(|k| {
                let phi = 2.0 * std::f64::consts::PI * k as f64 / n as f64 + 0.4;
                let radial = add([0.; 3], e1, phi.cos());
                let radial = add(radial, e2, phi.sin());
                add(add(c, u, 0.36), radial, 1.03)
            })
            .collect()
    };
    let mut atoms: Vec<([f64; 3], &'static str)> = vec![([0.; 3], "P")];
    let mut bonds: Vec<Connection> = vec![(1, 2, 2), (1, 3, 1), (1, 4, 1), (1, 5, 1)];
    let mut oxygen = [[0.; 3]; 4];
    for (k, d) in dirs.iter().enumerate() {
        oxygen[k] = add([0.; 3], unit(*d), if k == 0 { 1.48 } else { 1.60 });
        atoms.push((oxygen[k], "O"));
    }
    let u = |k: usize| unit(dirs[k]);
    atoms.push((add(oxygen[1], u(1), 0.96), "H"));
    bonds.push((3, 6, 1));
    let carbon = |from: usize,
                  k: usize,
                  hydrogens: usize,
                  atoms: &mut Vec<_>,
                  bonds: &mut Vec<Connection>| {
        let c = add(oxygen[k], u(k), 1.43);
        atoms.push((c, "C"));
        let ci = atoms.len();
        bonds.push((from, ci, 1));
        for h in fan(c, u(k), hydrogens) {
            atoms.push((h, "H"));
            bonds.push((ci, atoms.len(), 1));
        }
        (ci, c)
    };
    carbon(4, 2, 3, &mut atoms, &mut bonds);
    if ethyl {
        let (ci, c) = carbon(5, 3, 2, &mut atoms, &mut bonds);
        let methyl = add(c, u(3), 1.52);
        atoms.push((methyl, "C"));
        let mi = atoms.len();
        bonds.push((ci, mi, 1));
        for h in fan(methyl, u(3), 3) {
            atoms.push((h, "H"));
            bonds.push((mi, atoms.len(), 1));
        }
    } else {
        carbon(5, 3, 3, &mut atoms, &mut bonds);
    }
    let rotate_point = |p: [f64; 3]| {
        if rotate {
            // 90 degrees about z, then 90 degrees about x.
            let q = [-p[1], p[0], p[2]];
            [q[0], -q[2], q[1]]
        } else {
            p
        }
    };
    let total = atoms.len();
    let mut placed: Vec<Option<Atom<'static>>> = vec![None; total];
    for (l, (position, symbol)) in atoms.into_iter().enumerate() {
        let row = if l < order.len() { order[l] } else { l };
        let [x, y, z] = rotate_point(position);
        placed[row] = Some(Atom {
            symbol,
            position: [x, y, z],
            options: "",
            parity: if l == 0 { parity } else { 0 },
        });
    }
    let remap = |l: usize| {
        if l <= order.len() {
            order[l - 1] + 1
        } else {
            l
        }
    };
    (
        placed.into_iter().map(Option::unwrap).collect(),
        bonds
            .into_iter()
            .map(|(a, b, o)| (remap(a), remap(b), o))
            .collect(),
    )
}

const IDENTITY: [usize; 6] = [0, 1, 2, 3, 4, 5];

fn p_prepare(
    text: &str,
    version: SdfVersion,
    profile: NativeProfile,
    addition: HydrogenAddition,
    carbon: NativeStereoPolicy,
) -> Result<NativePhosphorusPreparation, NativeLigandError> {
    prepare_sdf_ligand_with_observed_phosphorus(
        text.as_bytes(),
        version,
        options(profile, addition),
        carbon,
    )
}

fn p_ok(text: &str) -> Result<NativePhosphorusPreparation, NativeLigandError> {
    p_prepare(
        text,
        SdfVersion::V2000,
        NativeProfile::Vina,
        HydrogenAddition::ExplicitOnly,
        NativeStereoPolicy::Strict,
    )
}

/// The one parity mark in {1, 2} that agrees with the fixture geometry.
fn p_agreeing(order: &[usize], rotate: bool) -> u8 {
    let agreeing: Vec<u8> = [1u8, 2]
        .into_iter()
        .filter(|&parity| {
            let (atoms, bonds) = p_motif(order, rotate, parity, true);
            p_ok(&v2000(&atoms, &bonds, false)).is_ok()
        })
        .collect();
    assert_eq!(agreeing.len(), 1, "exactly one mark can match the geometry");
    agreeing[0]
}

fn p_text(parity: u8) -> String {
    let (atoms, bonds) = p_motif(&IDENTITY, false, parity, true);
    v2000(&atoms, &bonds, false)
}

fn p_err(result: Result<NativePhosphorusPreparation, NativeLigandError>) -> String {
    format!("{:?}", result.expect_err("must fail closed"))
}

const P_UNSUPPORTED: &str = "stereogenic phosphorus center is unsupported";

#[test]
fn observed_phosphorus_parity_is_additive_and_maps_prepared_atoms() {
    let parity = p_agreeing(&IDENTITY, false);
    let text = p_text(parity);
    // Legacy entry points keep their historical rejection and bytes.
    for legacy in [
        prepare_sdf_ligand(
            text.as_bytes(),
            SdfVersion::V2000,
            options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly),
        ),
        prepare_sdf_ligand_with_stereo_policy(
            text.as_bytes(),
            SdfVersion::V2000,
            options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly),
            NativeStereoPolicy::ObservedV2000CarbonParity3d,
        ),
    ] {
        assert!(matches!(
            legacy,
            Err(NativeLigandError::Atom(AtomId(1), P_UNSUPPORTED))
        ));
    }
    for profile in [NativeProfile::Vina, NativeProfile::Vinardo] {
        let admitted = p_prepare(
            &text,
            SdfVersion::V2000,
            profile,
            HydrogenAddition::ExplicitOnly,
            NativeStereoPolicy::Strict,
        )
        .unwrap();
        assert_eq!(
            admitted.policy_identifier(),
            STEREO_POLICY_OBSERVED_PHOSPHORUS
        );
        let prep = admitted.preparation();
        assert_eq!(prep.charges().model, PartialChargeModel::ApproximateSigmaV1);
        exact_source_coords(prep);
        // The old provenance is untouched by the additive option.
        let provenance = prep.stereo_provenance();
        assert_eq!(provenance.policy, NativeStereoPolicy::Strict);
        assert_eq!(provenance.policy_identifier, STEREO_POLICY_STRICT);
        assert!(provenance.observed_parity_centers.is_empty());
        let [center] = admitted.observed_phosphorus_centers() else {
            panic!("exactly one admitted center");
        };
        assert_eq!(center.center, AtomId(1));
        assert_eq!(
            center.ordered_neighbors,
            [AtomId(2), AtomId(3), AtomId(4), AtomId(5)]
        );
        assert_eq!(center.terminal_oxo, AtomId(2));
        assert_eq!(center.hydroxyl_oxygen, AtomId(3));
        assert_eq!(center.hydroxyl_hydrogen, AtomId(6));
        assert_eq!(center.bridging_oxygens, [AtomId(4), AtomId(5)]);
        assert_eq!(center.source_parity, parity);
        let expected = if parity == 1 {
            ChiralParity::Cw
        } else {
            ChiralParity::Ccw
        };
        assert_eq!(center.parity, expected);
        let recorded = &prep.stereo().tetrahedral_centers[0];
        assert_eq!((recorded.center_atom, recorded.parity), (0, expected));
        // Prepared indices are distinct, verified atoms bonded to the center.
        let atoms = prep.prepared().atoms();
        assert_eq!(
            atoms[center.prepared_center].id,
            NativeAtomId::Source(AtomId(1))
        );
        let mut seen = vec![center.prepared_center];
        for (id, &prepared) in center
            .ordered_neighbors
            .iter()
            .zip(&center.prepared_ordered_neighbors)
        {
            assert_eq!(atoms[prepared].id, NativeAtomId::Source(*id));
            assert!(!seen.contains(&prepared));
            seen.push(prepared);
            assert!(prep.prepared().bonds().iter().any(|b| {
                (b.atom_a, b.atom_b) == (center.prepared_center, prepared)
                    || (b.atom_b, b.atom_a) == (center.prepared_center, prepared)
            }));
        }
        // The separate receipt survives both borrowed and owned conversions.
        assert_phosphorus_receipt(
            admitted,
            STEREO_POLICY_OBSERVED_PHOSPHORUS,
            NativeStereoPolicy::Strict,
            1,
        );
    }
}

/// Exact phosphorus receipt on the borrowed and the consumed preparation, with
/// the independent carbon axis unchanged on both.
fn assert_phosphorus_receipt(
    admitted: NativePhosphorusPreparation,
    identifier: &str,
    carbon: NativeStereoPolicy,
    centers: usize,
) {
    assert_eq!(admitted.policy_identifier(), identifier);
    let receipt = admitted.observed_phosphorus_centers().to_vec();
    assert_eq!(receipt.len(), centers);
    let carbon_provenance = admitted.preparation().stereo_provenance().clone();
    assert_eq!(carbon_provenance.policy, carbon);
    assert_eq!(carbon_provenance.policy_identifier, carbon.identifier());
    let borrowed = admitted.preparation();
    assert_eq!(borrowed.phosphorus_policy_identifier(), Some(identifier));
    assert_eq!(borrowed.observed_phosphorus_centers(), Some(&receipt[..]));
    let owned = admitted.into_preparation();
    assert_eq!(owned.phosphorus_policy_identifier(), Some(identifier));
    assert_eq!(owned.observed_phosphorus_centers(), Some(&receipt[..]));
    assert_eq!(owned.stereo_provenance(), &carbon_provenance);
}

fn assert_no_phosphorus_receipt(prep: &NativeLigandPreparation) {
    assert_eq!(prep.phosphorus_policy_identifier(), None);
    assert_eq!(prep.observed_phosphorus_centers(), None);
}

#[test]
fn observed_phosphorus_parity_tracks_reordering_and_rigid_rotation() {
    let base = p_agreeing(&IDENTITY, false);
    // A rigid rotation keeps both the geometry's handedness and the mark.
    assert_eq!(p_agreeing(&IDENTITY, true), base);
    // Swapping two neighbor rows flips the mark that matches the same geometry.
    let swapped = [0, 2, 1, 3, 4, 5];
    assert_eq!(p_agreeing(&swapped, false), 3 - base);
    let (atoms, bonds) = p_motif(&swapped, false, 3 - base, true);
    let admitted = p_ok(&v2000(&atoms, &bonds, false)).unwrap();
    let [center] = admitted.observed_phosphorus_centers() else {
        panic!("exactly one admitted center");
    };
    // Receipts follow the moved rows: logical P=O now sits in source row 3.
    assert_eq!(center.terminal_oxo, AtomId(3));
    assert_eq!(center.hydroxyl_oxygen, AtomId(2));
    assert_eq!(
        center.ordered_neighbors,
        [AtomId(2), AtomId(3), AtomId(4), AtomId(5)]
    );
    // The wrong mark for the reordered rows is rejected against the geometry.
    let (atoms, bonds) = p_motif(&swapped, false, base, true);
    assert!(p_err(p_ok(&v2000(&atoms, &bonds, false))).contains("disagrees with the 3D conformer"));
}

#[test]
fn observed_phosphorus_option_composes_with_carbon_and_keeps_ordinary_phosphorus() {
    let parity = p_agreeing(&IDENTITY, false);
    let text = p_text(parity);
    let composed = p_prepare(
        &text,
        SdfVersion::V2000,
        NativeProfile::Vina,
        HydrogenAddition::ExplicitOnly,
        NativeStereoPolicy::ObservedV2000CarbonParity3d,
    )
    .unwrap();
    assert_eq!(
        composed.policy_identifier(),
        STEREO_POLICY_OBSERVED_CARBON_AND_PHOSPHORUS
    );
    assert_eq!(
        composed.preparation().stereo_provenance().policy_identifier,
        STEREO_POLICY_OBSERVED_CARBON
    );
    // Composition leaves the phosphorus receipt itself unchanged.
    assert_eq!(
        composed.observed_phosphorus_centers(),
        p_ok(&text).unwrap().observed_phosphorus_centers()
    );
    assert_phosphorus_receipt(
        composed,
        STEREO_POLICY_OBSERVED_CARBON_AND_PHOSPHORUS,
        NativeStereoPolicy::ObservedV2000CarbonParity3d,
        1,
    );
    // The phosphorus option does not relax carbon; the carbon policy still does.
    let (atoms, bonds) = tetrahedron();
    let flag_clear = v2000(&atoms, &bonds, false);
    assert!(p_ok(&flag_clear).is_err());
    assert!(p_prepare(
        &flag_clear,
        SdfVersion::V2000,
        NativeProfile::Vina,
        HydrogenAddition::ExplicitOnly,
        NativeStereoPolicy::ObservedV2000CarbonParity3d,
    )
    .is_ok());
    // Composed opt-in with zero phosphorus centers still records the option;
    // the carbon-only entry point records none.
    let composed_zero = p_prepare(
        &flag_clear,
        SdfVersion::V2000,
        NativeProfile::Vina,
        HydrogenAddition::ExplicitOnly,
        NativeStereoPolicy::ObservedV2000CarbonParity3d,
    )
    .unwrap();
    assert_phosphorus_receipt(
        composed_zero,
        STEREO_POLICY_OBSERVED_CARBON_AND_PHOSPHORUS,
        NativeStereoPolicy::ObservedV2000CarbonParity3d,
        0,
    );
    assert_no_phosphorus_receipt(
        &prepare_sdf_ligand_with_stereo_policy(
            flag_clear.as_bytes(),
            SdfVersion::V2000,
            options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly),
            NativeStereoPolicy::ObservedV2000CarbonParity3d,
        )
        .unwrap(),
    );
    // A nonstereogenic phosphate still prepares identically with no receipt.
    let (atoms, bonds) = methyl_phosphate();
    let ordinary = v3000(&atoms, &bonds, false);
    let legacy = prepare(&ordinary, NativeProfile::Vina);
    let via_option = p_prepare(
        &ordinary,
        SdfVersion::V3000,
        NativeProfile::Vina,
        HydrogenAddition::CompleteValence,
        NativeStereoPolicy::Strict,
    )
    .unwrap();
    assert!(via_option.observed_phosphorus_centers().is_empty());
    assert_eq!(
        format!("{:?}", via_option.preparation().prepared().atoms()),
        format!("{:?}", legacy.prepared().atoms())
    );
    // Zero admitted centers under the option is a receipt; legacy has none.
    assert_no_phosphorus_receipt(&legacy);
    assert_phosphorus_receipt(
        via_option,
        STEREO_POLICY_OBSERVED_PHOSPHORUS,
        NativeStereoPolicy::Strict,
        0,
    );
}

#[test]
fn observed_phosphorus_parity_fails_closed_outside_its_scope() {
    let parity = p_agreeing(&IDENTITY, false);
    let (atoms, bonds) = p_motif(&IDENTITY, false, parity, true);
    let good = v2000(&atoms, &bonds, false);
    // Missing, unsupported and conflicting parity marks.
    for bad in [0, 3, 3 - parity] {
        let (atoms, bonds) = p_motif(&IDENTITY, false, bad, true);
        let text = v2000(&atoms, &bonds, false);
        assert!(p_ok(&text).is_err(), "parity {bad}");
    }
    // A set chiral flag, V3000 and every other profile or hydrogen policy.
    assert!(p_ok(&v2000(&atoms, &bonds, true)).is_err());
    for profile in [NativeProfile::Ad4, NativeProfile::FerrumS0] {
        assert!(p_prepare(
            &good,
            SdfVersion::V2000,
            profile,
            HydrogenAddition::ExplicitOnly,
            NativeStereoPolicy::Strict
        )
        .is_err());
    }
    assert!(p_prepare(
        &good,
        SdfVersion::V2000,
        NativeProfile::Vina,
        HydrogenAddition::CompleteValence,
        NativeStereoPolicy::Strict
    )
    .is_err());
    // Unobserved hydroxyl H (implicit under CompleteValence) never passes.
    let (mut no_h_atoms, mut no_h_bonds) = p_motif(&IDENTITY, false, parity, true);
    no_h_atoms.remove(5);
    no_h_bonds = no_h_bonds
        .into_iter()
        .filter(|&(a, b, _)| a != 6 && b != 6)
        .map(|(a, b, o)| (a - usize::from(a > 6), b - usize::from(b > 6), o))
        .collect();
    assert!(p_prepare(
        &v2000(&no_h_atoms, &no_h_bonds, false),
        SdfVersion::V2000,
        NativeProfile::Vina,
        HydrogenAddition::CompleteValence,
        NativeStereoPolicy::Strict
    )
    .is_err());
    // Charge, isotope on P or O and tied bridging substituents (no stereocenter).
    for (record, label) in [
        ("M  CHG  1   2   1\n", "charged oxo"),
        ("M  CHG  1   3  -1\n", "charged hydroxyl"),
        ("M  ISO  1   1  32\n", "isotopic P"),
        ("M  ISO  1   2  18\n", "isotopic O"),
    ] {
        let text = good.replace("M  END\n", &format!("{record}M  END\n"));
        assert!(p_ok(&text).is_err(), "{label}");
    }
    let (tied_atoms, tied_bonds) = p_motif(&IDENTITY, false, parity, false);
    assert!(p_ok(&v2000(&tied_atoms, &tied_bonds, false)).is_err());
    // Wrong shape: a second P=O in place of the hydroxyl.
    let mut wrong_bonds = bonds.clone();
    wrong_bonds[1] = (1, 3, 2);
    assert!(p_ok(&v2000(&atoms, &wrong_bonds, false)).is_err());
    // Collapsed geometry cannot satisfy the robust tetrahedron requirement.
    let mut flat = atoms.clone();
    for a in flat.iter_mut().take(5) {
        a.position[2] = 0.;
    }
    assert!(p_ok(&v2000(&flat, &bonds, false)).is_err());
}

// ---- strict-default alkene boundary and trivalent-P closure ----

fn exocyclic_alkene(bond: (usize, usize, u8), terminal: &'static str) -> String {
    let (mut ring, mut bonds) = chair_ring(["C"; 6]);
    ring[0].position[2] = 0.;
    ring.push(atom("C", 2.79, 0., 0.));
    bonds.push(bond);
    if terminal == "F" {
        ring.push(atom("F", 3.47, 1.15, 0.));
        bonds.push((7, 8, 1));
    }
    v3000(&ring, &bonds, false)
}

#[test]
fn a_symmetric_alkene_side_is_accepted_whichever_end_has_the_unresolved_ring() {
    let complete = HydrogenAddition::CompleteValence;
    // Methylenecyclohexane: the =CH2 side is positively symmetric, so there is
    // no E/Z whatever the (unresolved) ring side is, for either endpoint order
    // and under every stereo policy.
    for bond in [(1, 7, 2), (7, 1, 2)] {
        let text = exocyclic_alkene(bond, "H");
        let strict = prepare_sdf_ligand(
            text.as_bytes(),
            SdfVersion::V3000,
            options(NativeProfile::Vina, complete),
        )
        .unwrap_or_else(|e| panic!("{bond:?}: {e:?}"));
        assert!(strict.stereo().double_bonds.is_empty());
        for policy in [NativeStereoPolicy::Strict, OBSERVED] {
            observed(&text, SdfVersion::V3000, complete, policy)
                .unwrap_or_else(|e| panic!("{bond:?} {policy:?}: {e:?}"));
            p_prepare(
                &text,
                SdfVersion::V3000,
                NativeProfile::Vina,
                complete,
                policy,
            )
            .unwrap_or_else(|e| panic!("{bond:?} {policy:?} +P: {e:?}"));
        }
        // Genuinely configurational: an asymmetric =CHF side with the same
        // unresolved ring side stays rejected for the unresolved equivalence.
        let fluoro = exocyclic_alkene(bond, "F");
        assert!(matches!(
            prepare_sdf_ligand(
                fluoro.as_bytes(),
                SdfVersion::V3000,
                options(NativeProfile::Vina, complete)
            ),
            Err(NativeLigandError::Bond(
                _,
                _,
                "unresolved alkene substituent equivalence"
            ))
        ));
    }
}

#[test]
fn geminal_equal_terminal_alkene_groups_keep_no_e_z_for_either_endpoint_order() {
    // (NC)2C=C(F)Cl and (OHC)2C=C(F)Cl were accepted without E/Z on #261; the
    // P(III) stereo-inert requirement must not apply to alkene sides.
    for (tail, order) in [("N", 3), ("O", 2)] {
        for double in [(1, 2, 2), (2, 1, 2)] {
            let mut atoms = vec![
                atom("C", -0.67, 0., 0.),
                atom("C", 0.67, 0., 0.),
                atom("F", 1.37, 1.15, 0.),
                atom("Cl", 1.53, -1.44, 0.),
            ];
            let mut bonds = vec![double, (2, 3, 1), (2, 4, 1)];
            for sign in [1., -1.] {
                let c = atoms.len() + 1;
                atoms.push(atom("C", -1.39, 1.25 * sign, 0.));
                bonds.push((1, c, 1));
                let [x, y] = if order == 3 {
                    [-1.96, 2.25 * sign]
                } else {
                    [-0.785, 2.298 * sign]
                };
                atoms.push(atom(tail, x, y, 0.));
                bonds.push((c, c + 1, order));
                if order == 2 {
                    atoms.push(atom("H", -2.49, 1.25 * sign, 0.));
                    bonds.push((c, c + 2, 1));
                }
            }
            let prep = prepare_sdf_ligand(
                v3000(&atoms, &bonds, false).as_bytes(),
                SdfVersion::V3000,
                options(NativeProfile::Vina, HydrogenAddition::CompleteValence),
            )
            .unwrap_or_else(|e| panic!("{tail} {double:?}: {e:?}"));
            assert!(prep.stereo().double_bonds.is_empty(), "{tail} {double:?}");
        }
    }
}

fn phosphine(parity: u8, substituents: &[&str]) -> (Vec<Atom<'static>>, Vec<Connection>) {
    // P with an ethyl-or-methyl/hydroxyl fan; `substituents` is any of
    // "Me", "Et", "OH" in source order.
    let mut atoms = vec![atom("P", 0., 0., 0.)];
    atoms[0].parity = parity;
    let mut bonds = Vec::new();
    for (k, kind) in substituents.iter().enumerate() {
        let angle = k as f64 * std::f64::consts::TAU / 3.;
        let (x, y) = (1.8 * angle.cos(), 1.8 * angle.sin());
        let first = atoms.len() + 1;
        atoms.push(atom(if *kind == "OH" { "O" } else { "C" }, x, y, 0.8));
        bonds.push((1, first, 1));
        if *kind == "Et" {
            atoms.push(atom("C", 2.9 * angle.cos(), 2.9 * angle.sin(), 1.3));
            bonds.push((first, first + 1, 1));
        }
    }
    (atoms, bonds)
}

#[test]
fn trivalent_phosphorus_with_distinct_or_unresolved_substituents_fails_closed_on_every_route() {
    let complete = HydrogenAddition::CompleteValence;
    // Routes: no opt-in, carbon-only, P-only, and both options.
    let route = |parity: u8, subs: &[&str], version: SdfVersion, route: usize| {
        let (atoms, bonds) = phosphine(parity, subs);
        let text = match version {
            SdfVersion::V2000 => v2000(&atoms, &bonds, false),
            _ => v3000(&atoms, &bonds, false),
        };
        match route {
            0 => prepare_sdf_ligand(
                text.as_bytes(),
                version,
                options(NativeProfile::Vina, complete),
            )
            .map(|_| ()),
            1 => observed(&text, version, complete, OBSERVED).map(|_| ()),
            2 => p_prepare(
                &text,
                version,
                NativeProfile::Vina,
                complete,
                NativeStereoPolicy::Strict,
            )
            .map(|_| ()),
            _ => p_prepare(&text, version, NativeProfile::Vina, complete, OBSERVED).map(|_| ()),
        }
    };
    for version in [SdfVersion::V2000, SdfVersion::V3000] {
        for r in 0..4 {
            // Positively symmetric trimethyl control stays accepted.
            route(0, &["Me", "Me", "Me"], version, r)
                .unwrap_or_else(|e| panic!("trimethyl {version:?} route {r}: {e:?}"));
            // Distinct (Me/Et/OH) and unresolved (Et/Et/Me) branches, with absent
            // and nonzero source parity alike, are unsupported.
            for subs in [&["Me", "Et", "OH"][..], &["Et", "Et", "Me"][..]] {
                for parity in [0, 1, 2] {
                    let result = route(parity, subs, version, r);
                    if r == 0 && parity != 0 {
                        // The explicit-policy gateway refuses the mark first.
                        assert!(result.is_err(), "{subs:?} {parity} route {r}");
                        continue;
                    }
                    let message = format!("{:?}", result.expect_err("must fail closed"));
                    assert!(
                        message.contains(P_UNSUPPORTED),
                        "{subs:?} {parity} {version:?} route {r}: {message}"
                    );
                }
            }
        }
    }
    // Nonzero parity on a trivalent P is refused even for the symmetric control.
    for r in 1..4 {
        let result = route(1, &["Me", "Me", "Me"], SdfVersion::V2000, r);
        let message = format!("{:?}", result.expect_err("parity on trivalent P"));
        assert!(message.contains(P_UNSUPPORTED), "route {r}: {message}");
    }
}

#[test]
fn trivalent_phosphorus_with_opposite_marked_halomethyl_groups_is_never_certified_equal() {
    let complete = HydrogenAddition::CompleteValence;
    // P(CFClBr)(CFClBr)(CH3): the two carbons are constitutionally equal but
    // configurationally distinct; the carbons' own marks never make P inert.
    let build = |mirror: bool, marks: (u8, u8)| {
        let mut atoms = vec![atom("P", 0., 0., 0.)];
        atoms[0].parity = 0;
        let mut bonds = Vec::new();
        for (k, mark) in [marks.0, marks.1].into_iter().enumerate() {
            let sign: f64 = if k == 1 && mirror { -1.0 } else { 1.0 };
            let x: f64 = if k == 0 { 1.8 } else { -1.8 };
            let c = atoms.len() + 1;
            let mut carbon = atom("C", x, 0., 0.);
            carbon.parity = mark;
            atoms.push(carbon);
            bonds.push((1, c, 1));
            for (e, dx, dy, dz) in [
                ("F", 0.6, 1.2, 0.5),
                ("Cl", 0.6, -1.0, 1.1),
                ("Br", 0.9, -0.5, -1.6),
            ] {
                atoms.push(atom(e, x + dx * x.signum() * sign.abs(), dy * sign, dz));
                bonds.push((c, atoms.len(), 1));
            }
        }
        atoms.push(atom("C", 0., 1.8, -0.8));
        bonds.push((1, atoms.len(), 1));
        v2000(&atoms, &bonds, false)
    };
    for text in [
        build(true, (1, 2)),
        build(true, (2, 1)),
        build(false, (1, 2)),
        build(false, (1, 1)),
    ] {
        for r in 0..4 {
            let result = match r {
                0 => prepare_sdf_ligand(
                    text.as_bytes(),
                    SdfVersion::V2000,
                    options(NativeProfile::Vina, complete),
                )
                .map(|_| ()),
                1 => observed(&text, SdfVersion::V2000, complete, OBSERVED).map(|_| ()),
                2 => p_prepare(
                    &text,
                    SdfVersion::V2000,
                    NativeProfile::Vina,
                    complete,
                    NativeStereoPolicy::Strict,
                )
                .map(|_| ()),
                _ => p_prepare(
                    &text,
                    SdfVersion::V2000,
                    NativeProfile::Vina,
                    complete,
                    OBSERVED,
                )
                .map(|_| ()),
            };
            let message = format!("{:?}", result.expect_err("never accepted"));
            assert!(message.contains(P_UNSUPPORTED), "route {r}: {message}");
        }
    }
}

#[test]
fn public_validated_state_refuses_parity_zero_oxophosphate_but_private_observed_p_is_exact() {
    // The complete methyl/ethyl oxophosphate has two distinct oxygen bridges,
    // a neutral terminal P=O, and a hydroxyl: no missing-H or unrelated error.
    let (atoms, bonds) = p_motif(&IDENTITY, false, 0, true);
    for version in [SdfVersion::V2000, SdfVersion::V3000] {
        let text = match version {
            SdfVersion::V2000 => v2000(&atoms, &bonds, false),
            SdfVersion::V3000 => v3000(&atoms, &bonds, false),
        };
        let document = match version {
            SdfVersion::V2000 => fd_chem::gateway::parse_sdf_v2000(text.as_bytes()),
            SdfVersion::V3000 => fd_chem::gateway::parse_sdf_v3000(text.as_bytes()),
        }
        .unwrap();
        let record = document.single().unwrap();
        assert!(!record.chiral_flag);
        assert_eq!(record.atoms[0].stereo_parity, 0);
        assert_eq!(record.atoms[1].formal_charge, 0);
        let public = ValidatedChemicalState::from_sdf(text.as_bytes(), version, 1);
        assert!(
            public.is_err(),
            "public {version:?} unexpectedly accepted the complete parity-zero P(V) fixture"
        );
        assert!(
            matches!(
                public,
                Err(AdmissionError::Rejected {
                    reason: NativeLigandRejection::UnsupportedElement { atom: AtomId(1), symbol },
                    ..
                }) if symbol == "P"
            ),
            "public {version:?} must reject phosphorus"
        );
        assert!(matches!(
            prepare_sdf_ligand(
                text.as_bytes(),
                version,
                options(NativeProfile::Vina, HydrogenAddition::ExplicitOnly)
            ),
            Err(NativeLigandError::Atom(AtomId(1), P_UNSUPPORTED))
        ));
    }
    // Only add the observed source parity; graph, coordinates and explicit H
    // are identical to the public parity-zero counterexample above.
    let parity = p_agreeing(&IDENTITY, false);
    let text = p_text(parity);
    let admitted = p_ok(&text).unwrap();
    let prep = admitted.preparation();
    exact_source_coords(prep);
    assert_eq!(prep.source().atoms.len(), atoms.len());
    assert!(prep
        .hydrogens()
        .iter()
        .all(|h| matches!(h.atom, NativeAtomId::Source(_))));
    let unmarked = fd_chem::gateway::parse_sdf_v2000(p_text(0).as_bytes()).unwrap();
    let mut unmarked = unmarked.single().unwrap().clone();
    unmarked.atoms[0].stereo_parity = parity;
    assert_eq!(prep.source(), &unmarked);
    assert_eq!(admitted.observed_phosphorus_centers().len(), 1);
    let center = &admitted.observed_phosphorus_centers()[0];
    assert_eq!(center.center, AtomId(1));
    assert_eq!(center.source_parity, parity);
    assert_eq!(center.terminal_oxo, AtomId(2));
    assert_eq!(center.bridging_oxygens, [AtomId(4), AtomId(5)]);
}

#[test]
fn public_validated_state_entry_refuses_unresolved_trivalent_phosphorus() {
    use fd_chem::gateway::ValidatedChemicalState;
    for subs in [&["Me", "Et", "OH"][..], &["Et", "Et", "Me"][..]] {
        for parity in [0, 1] {
            let (atoms, bonds) = phosphine(parity, subs);
            let text = v3000(&atoms, &bonds, false);
            // The public entry has no partial output: it is an error.
            assert!(
                ValidatedChemicalState::from_sdf(text.as_bytes(), SdfVersion::V3000, 1).is_err(),
                "{subs:?} {parity}"
            );
        }
    }
}
