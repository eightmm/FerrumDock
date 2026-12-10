//! WS29-A C2: atom-mapped RDKit Gasteiger parity, sulfonyl admission and the
//! AD4 charge-domain boundary. `fixtures/native_parity/rdkit_gasteiger.tsv`
//! holds `ComputeGasteigerCharges` output (RDKit 2026.9.3, `AddHs`, seed 42
//! embedding) in SDF atom order; the SDF files carry the same geometry.

use fd_chem::gateway::SdfVersion;
use fd_chem::native_embedding::{embed, parse_smiles, EmbedOptions};
use fd_chem::native_ligand::{
    prepare_sdf_ligand, HydrogenAddition, NativeLigandOptions, NativeLigandPreparation,
    NativeProfile, PartialChargeModel,
};
use fd_chem::XsAtomType;
use fd_core::Vec3;
use fd_scoring::ad4::{Ad4AtomType, Ad4Profile};
use fd_scoring::SearchBox;
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/native_parity")
}

fn prepare(name: &str, profile: NativeProfile) -> NativeLigandPreparation {
    let bytes = std::fs::read(dir().join(format!("{name}.sdf"))).unwrap();
    prepare_sdf_ligand(
        &bytes,
        SdfVersion::V2000,
        NativeLigandOptions {
            profile,
            hydrogen_addition: HydrogenAddition::CompleteValence,
        },
    )
    .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn charges(prep: &NativeLigandPreparation) -> Vec<f64> {
    prep.charges()
        .unmerged_charges_e
        .iter()
        .map(|c| c.1)
        .collect()
}

fn reference() -> Vec<(String, Vec<f64>)> {
    std::fs::read_to_string(dir().join("rdkit_gasteiger.tsv"))
        .unwrap()
        .lines()
        .map(|line| {
            let f: Vec<_> = line.split('\t').collect();
            let q = f[2].split(',').map(|x| x.parse().unwrap()).collect();
            (f[0].to_owned(), q)
        })
        .collect()
}

/// Molecules whose atom environments are not in the verified set. Their
/// charges still equal RDKit's, but the model stays approximate for AD4.
const FAIL_CLOSED: [&str; 3] = ["thioanisole", "sulfanilamide", "methyl_vinyl_ketone"];

fn search() -> SearchBox {
    SearchBox::new(Vec3::ZERO, Vec3::new(30., 30., 30.)).unwrap()
}

#[test]
fn atom_mapped_charges_match_rdkit_and_model_gates_ad4() {
    let rows = reference();
    assert!(rows.len() >= 18);
    for (name, expected) in rows {
        let prep = prepare(&name, NativeProfile::Ad4);
        let got = charges(&prep);
        assert_eq!(got.len(), expected.len(), "{name}");
        let delta = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        assert!(delta <= 1e-9, "{name}: max |dq| {delta}");
        if FAIL_CLOSED.contains(&name.as_str()) {
            assert_eq!(prep.charges().model, PartialChargeModel::ApproximateSigmaV1);
            assert!(prep.prepared().ad4_sites().is_none(), "{name}");
            assert!(prep
                .prepared()
                .ad4_model(Ad4Profile::default(), search())
                .is_err());
        } else {
            assert_eq!(
                prep.charges().model,
                PartialChargeModel::RdkitGasteiger12V1,
                "{name}"
            );
            assert!(prep.prepared().ad4_sites().is_some(), "{name}");
            prep.prepared()
                .ad4_model(Ad4Profile::default(), search())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }
}

fn heavy_types(prep: &NativeLigandPreparation) -> Vec<(String, Option<Ad4AtomType>)> {
    prep.prepared()
        .atoms()
        .iter()
        .enumerate()
        .map(|(i, a)| (format!("{:?}", a.element), prep.prepared().ad4_atom_type(i)))
        .collect()
}

#[test]
fn methanesulfonamide_matches_meeko_types_and_torsions() {
    let prep = prepare("methanesulfonamide", NativeProfile::Ad4);
    // Meeko 0.8.0: C, S, 2xOA, NA, 2xHD (methyl H merged).
    let types = heavy_types(&prep);
    let types: Vec<_> = types.iter().map(|(_, t)| t.unwrap()).collect();
    assert_eq!(
        types,
        [
            Ad4AtomType::C,
            Ad4AtomType::S,
            Ad4AtomType::OA,
            Ad4AtomType::OA,
            Ad4AtomType::NA,
            Ad4AtomType::HD,
            Ad4AtomType::HD
        ]
    );
    // The only S-N rotor carries a terminal NH2, which native policy freezes.
    assert_eq!(prep.prepared().torsions().active, 0);

    let vina = prepare("methanesulfonamide", NativeProfile::Vina);
    let (_, xs) = vina.prepared().xs_types().unwrap();
    assert_eq!(xs[1], Some(XsAtomType::SP));
    assert_eq!(xs[2], Some(XsAtomType::OA));
}

#[test]
fn sulfonyl_rotors_and_types_match_meeko_for_substituted_sulfonamide() {
    // Meeko: S-N and S-C(aryl) rotate (TORSDOF 2 after counting the N-CH3 rotor
    // as terminal-methyl in native policy).
    let prep = prepare("n_methylbenzenesulfonamide", NativeProfile::Ad4);
    assert_eq!(prep.prepared().torsions().active, 2);
    let sulfur: Vec<_> = heavy_types(&prep)
        .into_iter()
        .filter(|(e, _)| e == "S")
        .collect();
    assert_eq!(sulfur, [("S".to_owned(), Some(Ad4AtomType::S))]);
    // Divalent sulfur remains an acceptor.
    let thioether = prepare("thioanisole", NativeProfile::Ad4);
    assert!(heavy_types(&thioether).contains(&("S".to_owned(), Some(Ad4AtomType::SA))));
}

#[test]
fn smiles_sulfonamide_round_trips_for_ad4() {
    let graph = parse_smiles("CS(=O)(=O)N").unwrap();
    let ensemble = embed(
        &graph,
        EmbedOptions {
            seed: 42,
            ..Default::default()
        },
    )
    .unwrap();
    let prep = ensemble.conformers[0]
        .prepare(&graph, NativeProfile::Ad4)
        .unwrap();
    assert_eq!(prep.charges.model, PartialChargeModel::RdkitGasteiger12V1);
    let reference = reference();
    let expected = &reference
        .iter()
        .find(|r| r.0 == "methanesulfonamide")
        .unwrap()
        .1;
    let got: Vec<_> = prep
        .charges
        .unmerged_charges_e
        .iter()
        .map(|c| c.1)
        .collect();
    for (a, b) in got.iter().zip(expected) {
        assert!((a - b).abs() <= 1e-6, "{a} vs {b}");
    }
    assert!(prep.prepared.ad4_sites().is_some());
    prep.prepared
        .ad4_model(Ad4Profile::default(), search())
        .unwrap();
}

fn sdf(atoms: &[(&str, [f64; 3])], bonds: &[(usize, usize, u8)]) -> String {
    let mut text = format!(
        "cumulation\n  FerrumDock\n\n{:>3}{:>3}  0  0  0  0            999 V2000\n",
        atoms.len(),
        bonds.len()
    );
    for (symbol, [x, y, z]) in atoms {
        text +=
            &format!("{x:10.4}{y:10.4}{z:10.4} {symbol:<3} 0  0  0  0  0  0  0  0  0  0  0  0\n");
    }
    for &(a, b, order) in bonds {
        text += &format!("{a:3}{b:3}{order:3}  0  0  0  0\n");
    }
    text + "M  END\n$$$$\n"
}

#[test]
fn true_cumulated_multiple_bonds_remain_rejected() {
    let reject = |text: String| {
        prepare_sdf_ligand(
            text.as_bytes(),
            SdfVersion::V2000,
            NativeLigandOptions {
                profile: NativeProfile::Ad4,
                hydrogen_addition: HydrogenAddition::CompleteValence,
            },
        )
        .is_err()
    };
    // Allene C=C=C.
    assert!(reject(sdf(
        &[
            ("C", [-1.3, 0., 0.]),
            ("C", [0., 0., 0.]),
            ("C", [1.3, 0., 0.]),
            ("H", [-1.9, 0.9, 0.]),
            ("H", [-1.9, -0.9, 0.]),
            ("H", [1.9, 0., 0.9]),
            ("H", [1.9, 0., -0.9]),
        ],
        &[
            (1, 2, 2),
            (2, 3, 2),
            (1, 4, 1),
            (1, 5, 1),
            (3, 6, 1),
            (3, 7, 1)
        ],
    )));
    // S(=O)(=O) with only one further substituent (sulfonyl radical-like).
    assert!(reject(sdf(
        &[
            ("C", [0., 0., 0.]),
            ("S", [1.8, 0., 0.]),
            ("O", [2.4, 1.3, 0.]),
            ("O", [2.4, -1.3, 0.]),
        ],
        &[(1, 2, 1), (2, 3, 2), (2, 4, 2)],
    )));
    // Cumulated S=O=S-like: a sulfonyl whose =O is not terminal.
    assert!(reject(sdf(
        &[
            ("C", [0., 0., 0.]),
            ("S", [1.8, 0., 0.]),
            ("O", [2.4, 1.3, 0.]),
            ("O", [2.4, -1.3, 0.]),
            ("C", [3.2, 2.2, 0.]),
            ("C", [1.8, 0., 1.8]),
        ],
        &[(1, 2, 1), (2, 3, 2), (2, 4, 2), (3, 5, 1), (2, 6, 1)],
    )));
}
