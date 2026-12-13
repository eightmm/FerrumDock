#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use fd_chem::{
    ad4::PreparedAd4,
    ferrum::{FerrumFeaturePlan, PreparedFerrum, SideFeatures},
    PreparedMolecule,
};
use fd_chem::{
    build_molecular_system_with_profile, load_prepared_molecule, parse_atom_record, sha256_hex,
};
use fd_cli::cpu_runtime::{heavy_atom_indices, FEASIBILITY_BOX_TOLERANCE_ANGSTROM};
use fd_core::{LocalChart, Objective, Pose, UnitQuaternion, Vec3};
use fd_optim::mc_search::SearchBoxBounds;
use fd_optim::{minimize, BfgsOptions, Termination};
use fd_scoring::ad4::{Ad4Profile, Ad4Terms};
use fd_scoring::ad4_pose::Ad4Scratch;
use fd_scoring::ferrum::S1Terms;
use fd_scoring::ferrum_interactions::{ChargeGroup, HbondFeatures, HbondSite, InteractionFeatures};
use fd_scoring::ferrum_pose::{FerrumPoseEvaluator, FerrumScratch};
use fd_scoring::profiles::profile_for;
use fd_scoring::{
    EnergyBreakdown, FixedChartObjective, PreparedDirectEvaluator, PreparedGridEvaluator,
    ReceptorGrid, ScoringProfileId, SearchBox, VinaPairScorer,
};

#[allow(dead_code)]
#[path = "../src/json_min.rs"]
mod json_min;
use json_min::{Parser, Value};

fn tested_binary() -> &'static Path {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        std::env::var_os("FD_WS26_ARTIFACT")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_ferrumdock")))
    })
}

fn source_root() -> &'static Path {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| {
        std::env::var_os("FD_WS26_SOURCE_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
    })
}

fn fixture_path(relative: &str) -> PathBuf {
    source_root().join("fixtures").join(relative)
}

const REC: &str = "mini_receptor";
const LIG: &str = "rigid_ligand";
const BOX: [&str; 4] = ["--center", "4,0,0", "--size", "24,24,24"];
const BUDGET: [&str; 8] = [
    "--exhaustiveness",
    "1",
    "--mc-steps",
    "4",
    "--local-evals",
    "48",
    "--num-modes",
    "1",
];

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let dir = std::env::temp_dir().join(format!(
                "ws26-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("scratch: {e}"),
            }
        }
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(code: i32, args: &[&str]) -> String {
    let result = Command::new(tested_binary()).args(args).output().unwrap();
    assert_eq!(
        result.status.code(),
        Some(code),
        "{args:?}\n{}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(if code == 0 {
        result.stdout
    } else {
        result.stderr
    })
    .unwrap()
}

fn fixture(stem: &str) -> String {
    fixture_path(&format!("{stem}.fdmol"))
        .to_str()
        .unwrap()
        .to_owned()
}

fn json(path: &Path) -> Value {
    Parser::new(&fs::read_to_string(path).unwrap())
        .parse_document()
        .unwrap()
}
fn field<'a>(value: &'a Value, key: &str) -> &'a Value {
    let Value::Object(fields) = value else {
        panic!("expected object for {key}")
    };
    &fields
        .iter()
        .find(|(k, _)| k == key)
        .unwrap_or_else(|| panic!("missing {key}"))
        .1
}
fn string<'a>(v: &'a Value, key: &str) -> &'a str {
    let Value::String(s) = field(v, key) else {
        panic!("expected string {key}")
    };
    s
}
fn num(v: &Value, key: &str) -> f64 {
    let Value::Number(n) = field(v, key) else {
        panic!("expected number {key}")
    };
    assert!(n.is_finite());
    *n
}
fn rows<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    let Value::Array(a) = field(v, key) else {
        panic!("expected array {key}")
    };
    a
}
fn only<'a>(v: &'a Value, key: &str) -> &'a Value {
    let [row] = rows(v, key) else {
        panic!("expected one row for {key}")
    };
    row
}
fn property<'a>(stdout: &'a str, key: &str) -> &'a str {
    stdout
        .lines()
        .filter_map(|s| s.split_once(" = "))
        .find(|(k, _)| *k == key)
        .unwrap_or_else(|| panic!("missing {key}: {stdout}"))
        .1
}
fn delta(a: f64, b: f64, limit: f64) -> f64 {
    let error = (a - b).abs();
    assert!(error <= limit, "{a} vs {b}, absolute limit {limit}");
    error
}
fn evidence(id: &str, error: f64, device_ptx: Option<&str>) {
    detailed_evidence(id, error, device_ptx, "");
}

fn detailed_evidence(id: &str, error: f64, device_ptx: Option<&str>, details: &str) {
    let Some(dir) = std::env::var_os("FD_WS26_EVIDENCE_DIR") else {
        return;
    };
    static SHA: OnceLock<String> = OnceLock::new();
    let artifact = SHA.get_or_init(|| sha256_hex(&fs::read(tested_binary()).unwrap()));
    let ptx = device_ptx.map_or_else(|| "null".into(), |hash| format!("\"{hash}\""));
    let record = format!(
        r#"{{"row_id":"{id}","artifact_digest":"{artifact}","observed_error":{error},"device_evaluated":{},"ptx_sha256":{ptx}{details}}}"#,
        device_ptx.is_some()
    );
    let path = Path::new(&dir).join(format!("{id}.json"));
    fs::File::create_new(path)
        .unwrap()
        .write_all(record.as_bytes())
        .unwrap();
}

#[test]
fn score_only_matches_prepared_docking_objective_at_start() {
    let ligand_path = fixture("pdb_complexes/3ptb/ligand");
    let receptor_path = fixture("pdb_complexes/3ptb/receptor");
    let rec = load_prepared_molecule(Path::new(&receptor_path)).unwrap();
    let lig = load_prepared_molecule(Path::new(&ligand_path)).unwrap();
    // The identity pose has scored atoms beyond the box faces.
    let bounds =
        SearchBox::new(Vec3::new(-1.8555, 14.366, 16.748), Vec3::new(4.0, 4.0, 4.0)).unwrap();
    for (name, profile) in [
        ("vina", ScoringProfileId::Vina),
        ("vinardo", ScoringProfileId::Vinardo),
    ] {
        let sys = build_molecular_system_with_profile(
            &rec,
            &lig,
            bounds,
            VinaPairScorer::for_profile(profile),
            profile,
        )
        .unwrap();
        let grid = ReceptorGrid::build_for_ligand_types(
            &sys,
            &rec.provenance.input_sha256,
            &rec.provenance.typing_policy,
            0.5,
            profile,
            1,
        )
        .unwrap();
        let pose = Pose::identity(lig.active_torsion_count);
        let direct = PreparedDirectEvaluator::new(&sys).unwrap();
        for mode in ["direct", "grid"] {
            let mut args = vec![
                "score-complex",
                "--receptor",
                &receptor_path,
                "--ligand",
                &ligand_path,
                "--scoring",
                name,
                "--mode",
                mode,
                "--center",
                "-1.8555,14.366,16.748",
                "--size",
                "4,4,4",
            ];
            if mode == "grid" {
                args.extend(["--spacing", "0.5"]);
            }
            let out = run(0, &args);
            assert_eq!(property(&out, "pose"), "identity");
            assert_eq!(property(&out, "scoring"), name);
            assert_eq!(property(&out, "evaluation_mode"), mode);
            let (reference, chart) = if mode == "grid" {
                (
                    sys.evaluate_grid(&grid, &pose).unwrap(),
                    FixedChartObjective::prepared_grid(
                        PreparedGridEvaluator::new(&sys, &grid).unwrap(),
                        pose.clone(),
                    )
                    .unwrap(),
                )
            } else {
                (
                    sys.evaluate_direct(&pose).unwrap(),
                    FixedChartObjective::prepared_direct(&direct, pose.clone()).unwrap(),
                )
            };
            assert_eq!(reference.atom_coords.len(), lig.atoms.len());
            assert_eq!(reference.atom_gradients.len(), lig.atoms.len());
            for ((coord, grad), atom) in reference
                .atom_coords
                .iter()
                .zip(&reference.atom_gradients)
                .zip(&lig.atoms)
            {
                assert!((*coord - atom.raw.position_angstrom).norm() < 1e-12 && grad.is_finite());
            }
            let e = reference.breakdown;
            assert!(e.box_penalty > 0.0);
            let mut gradient = vec![f64::NAN; chart.dimension()];
            let start = chart
                .evaluate(&vec![0.0; chart.dimension()], &mut gradient)
                .unwrap();
            assert_eq!(gradient.len(), reference.param_gradient.len());
            for (g, r) in gradient.iter().zip(reference.param_gradient) {
                delta(*g, r, 1e-10);
            }
            // A one-call BFGS budget exposes the actual initial E/G before any accepted update.
            let origin = vec![0.0; chart.dimension()];
            let initial = minimize(
                &chart,
                &origin,
                &BfgsOptions {
                    max_evaluations: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(initial.termination, Termination::MaximumEvaluations);
            assert_eq!((initial.evaluations, initial.iterations), (1, 0));
            assert_eq!(initial.point, origin);
            assert_eq!(initial.energy, start);
            assert_eq!(initial.gradient, gradient);
            // Central differences at this fixture's smooth identity pose cover translation,
            // rotation and the active torsion, including the nonzero box derivative.
            for (i, &analytic) in gradient.iter().enumerate() {
                let energy = |step| {
                    let mut z = origin.clone();
                    z[i] = step;
                    let trial = chart.chart().pose_at(&z).unwrap();
                    let evaluated = if mode == "grid" {
                        sys.evaluate_grid(&grid, &trial)
                    } else {
                        sys.evaluate_direct(&trial)
                    };
                    evaluated.unwrap().breakdown.search_objective
                };
                let h = 1e-6;
                delta(analytic, (energy(h) - energy(-h)) / (2.0 * h), 1e-5);
            }
            let mut error = delta(start, e.search_objective, 1e-10);
            for (key, value) in [
                ("intermolecular", e.intermolecular),
                ("intramolecular", e.intramolecular),
                ("box_penalty", e.box_penalty),
                ("constraint_penalty", e.constraint_penalty),
                ("search_objective", start),
            ] {
                error = error.max(delta(property(&out, key).parse().unwrap(), value, 1e-10));
            }
            evidence(&format!("score-{name}-{mode}"), error, None);
        }
    }
}

const ENERGY_TOLERANCE: f64 = 1e-9;
const MINIMIZE_BUDGET: &str = "16";
const S1_PROFILE_ID: &str = "ferrum-s1-eff-ff-2.2-int-1.6-partial-v1";
const S1_FEATURES: &str = r#"{
  "schema": "fd-ferrum-features-v1",
  "receptor": {
    "hydrophobes": [101],
    "charge_groups": [{"charge": 1, "members": [{"serial": 102, "weight": 1}]}],
    "hbond_donors": [{"serial": 102, "neighbors": [104], "target_cosine": 0.9}],
    "hbond_acceptors": []
  },
  "ligand": {
    "hydrophobes": [5],
    "charge_groups": [{"charge": -1, "members": [{"serial": 11, "weight": 1}]}],
    "hbond_donors": [],
    "hbond_acceptors": [{"serial": 11, "neighbors": [8], "target_cosine": 0.9}]
  }
}"#;
const S1_COMPONENTS: &[(&str, f64)] = &[
    ("inter_lj_repulsive", 13.797_327_598_469_732),
    ("inter_lj_attractive", -3.469_951_092_055_547_6),
    ("inter_steric_barrier", 0.546_167_667_721_378_7),
    ("intra_lj_repulsive", 0.024_086_089_843_726_666),
    ("intra_lj_attractive", -0.061_834_846_380_884_31),
    ("ferrum_physical_score", 10.835_795_417_598_405),
    ("interaction_hydrophobic", -0.110_971_202_452_878_49),
    ("interaction_hydrogen_bond", -0.103_600_854_088_717_01),
    ("interaction_screened_formal_charge", -1.146_556_903_988_812),
    ("ferrum_interaction_score", -1.361_128_960_530_407_6),
    ("ferrum_s1_score", 9.474_666_457_067_997),
];

fn s1_fixture(dir: &Path) -> (PathBuf, PathBuf) {
    let receptor = component_receptor(dir, true);
    let features = dir.join("features.json");
    fs::write(&features, S1_FEATURES).unwrap();
    (receptor, features)
}

fn s1_provenance(profile_id: &str, features_hash: &str) -> String {
    assert_eq!(profile_id, S1_PROFILE_ID);
    assert_eq!(features_hash, sha256_hex(S1_FEATURES.as_bytes()));
    let profile_hash = sha256_hex(profile_id.as_bytes());
    format!(
        r#","profile_id":"{profile_id}","profile_id_sha256":"{profile_hash}","features_sha256":"{features_hash}""#
    )
}

fn s1_evaluator(
    prepared: &PreparedFerrum,
    rec: &PreparedMolecule,
    lig: &PreparedMolecule,
) -> FerrumPoseEvaluator {
    // Resolve the fixed synthetic declaration independently of the CLI JSON reader.
    let [rec_serials, lig_serials] = [
        (rec, &prepared.receptor_atom_indices),
        (lig, &prepared.ligand_atom_indices),
    ]
    .map(|(mol, indices)| {
        indices
            .iter()
            .map(|&i| mol.atoms[i].raw.serial)
            .collect::<Vec<_>>()
    });
    assert_eq!(rec_serials, [101, 102, 104]);
    assert_eq!(lig_serials, [2, 5, 8, 11]);
    let site = |atom, neighbor| HbondSite {
        atom,
        neighbors: vec![neighbor],
        target_cosine: 0.9,
    };
    let group = |atom, charge| ChargeGroup {
        charge,
        members: vec![(atom, 1.0)],
    };
    let receptor = InteractionFeatures {
        hydrophobes: vec![0],
        charge_groups: vec![group(1, 1)],
        hbond: HbondFeatures {
            donors: vec![site(1, 2)],
            acceptors: vec![],
        },
    };
    let ligand = InteractionFeatures {
        hydrophobes: vec![1],
        charge_groups: vec![group(3, -1)],
        hbond: HbondFeatures {
            donors: vec![],
            acceptors: vec![site(3, 2)],
        },
    };
    let plan = FerrumFeaturePlan::new(
        prepared,
        rec,
        lig,
        SideFeatures::confirmed(&receptor),
        SideFeatures::confirmed(&ligand),
    )
    .unwrap();
    prepared.pose_evaluator_s1(lig, &plan).unwrap()
}

fn component_evidence(id: &str, observations: &[(&str, f64, f64)], provenance: &str) {
    let mut details = format!(r#"{provenance},"components":{{"#);
    let mut error: f64 = 0.0;
    for (i, &(key, observed, expected)) in observations.iter().enumerate() {
        error = error.max(delta(observed, expected, ENERGY_TOLERANCE));
        if i > 0 {
            details.push(',');
        }
        write!(details, r#""{key}":{observed}"#).unwrap();
    }
    details.push('}');
    detailed_evidence(id, error, None, &details);
}

fn printed(out: &str, key: &str) -> f64 {
    property(out, key).parse().unwrap()
}

fn component_receptor(dir: &Path, s1: bool) -> PathBuf {
    // A single carbon close contact and a separate N–HD donor activate
    // distinct S0 and AD4 channels with the prepared one-torsion ligand.
    let pdbqt = concat!(
        "ATOM    101  C   SER A   1      -2.500   0.000   0.000  1.00  0.00     0.200 C\n",
        "ATOM    102  N   SER A   1       6.000   1.430   0.000  1.00  0.00    -0.300 N\n",
        "ATOM    103  HN  SER A   1       5.000   1.430   0.000  1.00  0.00     0.150 HD\n",
    );
    let (extra_atom, extra_bond) = if s1 {
        (
            "ATOM    104  CA  SER A   1       7.400   1.430   0.000  1.00  0.00     0.000 C\n",
            "bond 102 104 single aromatic=false rotatable=false\n",
        )
    } else {
        ("", "")
    };
    let pdbqt = format!("{pdbqt}{extra_atom}");
    let input = dir.join("component-receptor.fdmol");
    fs::write(dir.join("component-receptor.pdbqt"), &pdbqt).unwrap();
    fs::write(
        &input,
        format!(
            concat!(
                "schema_version fdmol-v1\nmolecule_id ws26-component-receptor\nrole receptor\n",
                "pdbqt component-receptor.pdbqt\ninput_sha256 {}\ncoordinate_unit angstrom\n",
                "charge_unit elementary_charge\npreparation_tool hand-authored-synthetic\n",
                "preparation_version 1\npreparation_options hand-authored component oracle\n",
                "typing_policy vina-xs-bb64e5e-v1\nhydrogen_policy united-nonpolar-polar-retained\n",
                "bond_source authoritative-graph\nbond 102 103 single aromatic=false rotatable=false\n{}",
            ),
            sha256_hex(pdbqt.as_bytes()),
            extra_bond
        ),
    )
    .unwrap();
    input
}

fn score_request<'a>(
    receptor: &'a str,
    ligand: &'a str,
    profile: &'a str,
    mode: &'a str,
) -> Vec<&'a str> {
    vec![
        "--receptor",
        receptor,
        "--ligand",
        ligand,
        "--scoring",
        profile,
        "--mode",
        mode,
        "--backend",
        "cpu",
    ]
}

#[test]
fn native_cpu_direct_components_match_independent_synthetic_oracles() {
    let dir = Scratch::new();
    let receptor = component_receptor(&dir.0, false);
    let ligand = fixture("one_torsion_ligand");
    // Fixed values from scalar substitution of the 5 × 3 AD4 pairs and 4 × 2
    // heavy S0 pairs; S0 intra contains only the half-weight C1–O1 1–4 pair.
    // See the WS26 workstream for the input and formula conventions.
    for (profile, expected) in [
        (
            "ad4",
            &[
                ("vdw", 6.695_783_120_580_528),
                ("hbond", 9.019_745_587_690_577),
                ("elec", -0.030_018_490_066_204_894),
                ("desolv", 0.044_630_784_987_754_14),
                ("intermolecular_ad4_kcal_mol", 15.730_141_003_192_655),
                ("torsdof_used", 1.0),
                ("torsional_entropy_kcal_mol", 0.2983),
                ("ad4_inter_plus_tors_kcal_mol", 16.028_441_003_192_654),
            ][..],
        ),
        (
            "ferrum-s0",
            &[
                ("inter_lj_repulsive", 13.766_838_276_906_297),
                ("inter_lj_attractive", -3.334_171_065_144_267_3),
                ("inter_steric_barrier", 0.546_167_667_721_378_7),
                ("intra_lj_repulsive", 0.024_086_089_843_726_694),
                ("intra_lj_attractive", -0.061_834_846_380_884_344),
                ("ferrum_physical_score", 10.941_086_122_946_25),
            ][..],
        ),
    ] {
        let mut args = vec!["score-complex"];
        args.extend(score_request(
            receptor.to_str().unwrap(),
            &ligand,
            profile,
            "direct",
        ));
        let out = run(0, &args);
        assert_eq!(property(&out, "evaluation_mode"), "direct");
        assert_eq!(property(&out, "pose"), "identity");
        assert_eq!(property(&out, "scoring"), profile);
        let observed: Vec<_> = expected
            .iter()
            .map(|&(key, value)| (key, printed(&out, key), value))
            .collect();
        component_evidence(&format!("score-{profile}-components"), &observed, "");
    }
}

#[test]
fn imported_ad4_maps_isolate_affinity_and_signed_and_absolute_charge() {
    let scratch = Scratch::new();
    let ligand = fixture("one_torsion_ligand");
    let mut observations = Vec::new();
    // Affinity uses the ligand's three carbons, one OA and one HD. Their
    // x coordinates sum to 10.83 Å. The signed and absolute charge sums
    // are 0.05 and 0.83 e. Exercise each field alone before combining them.
    for (case, affinity, electrostatic, desolvation, expected) in [
        ("affinity", 1, 0, 0, 11.7075),
        ("signed_charge", 0, 3, 0, 0.15),
        ("absolute_charge", 0, 0, 5, 4.15),
        ("combined", 1, 3, 5, 16.0075),
    ] {
        let prefix = scratch.0.join(case);
        let mut hashes = Vec::new();
        for (kind, constant, slope) in [
            ("C", affinity, 0.25 * f64::from(affinity)),
            ("OA", 2 * affinity, 0.25 * f64::from(affinity)),
            ("HD", 4 * affinity, 0.25 * f64::from(affinity)),
            ("e", electrostatic, 0.0),
            ("d", desolvation, 0.0),
        ] {
            let mut map = String::from(concat!(
                "GRID_PARAMETER_FILE target.gpf\nGRID_DATA_FILE target.maps.fld\n",
                "MACROMOLECULE target.pdbqt\nSPACING 3\nNELEMENTS 4 4 4\nCENTER 0 0 0\n",
            ));
            for index in 0..125 {
                let x = f64::from(index % 5 * 3 - 6);
                writeln!(map, "{}", f64::from(constant) + slope * x).unwrap();
            }
            fs::write(prefix.with_extension(format!("{kind}.map")), &map).unwrap();
            hashes.push((format!("map_sha256[{kind}]"), sha256_hex(map.as_bytes())));
        }
        let out = run(
            0,
            &[
                "score-complex",
                "--ad4-maps",
                prefix.to_str().unwrap(),
                "--ligand",
                &ligand,
            ],
        );
        assert_eq!(property(&out, "evaluation_mode"), "imported-autogrid4");
        assert_eq!(property(&out, "pose"), "identity");
        for (key, hash) in hashes {
            assert_eq!(property(&out, &key), hash);
        }
        observations.push((case, printed(&out, "intermolecular_ad4_kcal_mol"), expected));
        if case == "combined" {
            observations.push((
                "reported_score",
                printed(&out, "ad4_inter_plus_tors_kcal_mol"),
                expected + 0.2983,
            ));
        }
    }
    component_evidence("score-ad4-imported-maps", &observations, "");
}

#[test]
fn partial_s1_components_and_fixed_chart_gradients_match_independent_references() {
    const STEP: f64 = 1e-6;
    const GRADIENT_TOLERANCE: f64 = 1e-6;
    const CHART: [f64; 7] = [0.02, -0.03, 0.04, 0.02, -0.04, 0.05, -0.06];

    let dir = Scratch::new();
    let (receptor, features) = s1_fixture(&dir.0);
    let ligand = fixture("one_torsion_ligand");
    let mut args = vec!["score-complex"];
    args.extend(score_request(
        receptor.to_str().unwrap(),
        &ligand,
        "ferrum-s1",
        "direct",
    ));
    args.extend(["--ferrum-features", features.to_str().unwrap()]);
    let out = run(0, &args);
    for (key, expected) in [
        ("evaluation_mode", "direct"),
        ("pose", "identity"),
        ("scoring", "ferrum-s1"),
        ("features_schema", "fd-ferrum-features-v1"),
        (
            "not_included",
            "pi_stacking,cation_pi,halogen_bond,metal_coordination,torsion_strain",
        ),
    ] {
        assert_eq!(property(&out, key), expected);
    }
    let provenance = s1_provenance(
        property(&out, "profile_id"),
        property(&out, "features_sha256"),
    );
    let observed: Vec<_> = S1_COMPONENTS
        .iter()
        .map(|&(key, value)| (key, printed(&out, key), value))
        .collect();
    component_evidence("score-ferrum-s1-components", &observed, &provenance);

    let rec = load_prepared_molecule(&receptor).unwrap();
    let lig = load_prepared_molecule(Path::new(&ligand)).unwrap();
    let prepared = PreparedFerrum::new(&rec, &lig).unwrap();
    let bounds = SearchBox::new(Vec3::new(1.0, 1.0, 0.0), Vec3::new(4.0, 4.0, 4.0)).unwrap();
    let s1 = s1_evaluator(&prepared, &rec, &lig)
        .with_search_box(bounds)
        .unwrap();
    let s0 = prepared.pose_evaluator_s0(&lig).unwrap();
    assert_eq!(s1.profile_id(), S1_PROFILE_ID);
    let chart = LocalChart::new(Pose::identity(lig.active_torsion_count)).unwrap();
    let mut scratch = FerrumScratch::new();
    let mut score = [0.0; 7];
    let mut objective = [0.0; 7];
    let eval = s1
        .evaluate_chart(&chart, &CHART, &mut scratch, &mut score, &mut objective)
        .unwrap();
    assert!(eval.box_penalty > 0.0);
    assert!(eval.terms.hydrophobic.abs() > 1e-3);
    assert!(eval.terms.hydrogen_bond.abs() > 1e-3);
    assert!(eval.terms.screened_formal_charge.abs() > 1e-3);
    let mut physical = [0.0; 7];
    s0.evaluate_chart(&chart, &CHART, &mut scratch, &mut physical, &mut [0.0; 7])
        .unwrap();
    let interaction: Vec<_> = score.iter().zip(physical).map(|(s, p)| s - p).collect();
    let mut fd_interaction = [0.0; 7];
    let mut fd_objective = [0.0; 7];
    let mut error: f64 = 0.0;
    for i in 0..CHART.len() {
        let [minus, plus] = [-STEP, STEP].map(|step| {
            let mut z = CHART;
            z[i] += step;
            let pose = chart.pose_at(&z).unwrap();
            s1.evaluate(&pose, &mut scratch).unwrap()
        });
        fd_interaction[i] =
            (plus.terms.interaction_total() - minus.terms.interaction_total()) / (2.0 * STEP);
        fd_objective[i] = (plus.search_objective() - minus.search_objective()) / (2.0 * STEP);
        error = error
            .max(delta(interaction[i], fd_interaction[i], GRADIENT_TOLERANCE))
            .max(delta(objective[i], fd_objective[i], GRADIENT_TOLERANCE));
    }
    let details = format!(
        r#"{provenance},"gradient":{{"step":{STEP},"chart":{CHART:?},"interaction":{interaction:?},"interaction_fd":{fd_interaction:?},"objective":{objective:?},"objective_fd":{fd_objective:?}}}"#,
    );
    detailed_evidence("gradient-ferrum-s1-direct", error, None, &details);
}

fn numbers(value: &Value, key: &str) -> Vec<f64> {
    rows(value, key)
        .iter()
        .map(|v| match v {
            Value::Number(n) if n.is_finite() => *n,
            _ => panic!("expected finite number in {key}"),
        })
        .collect()
}

fn vec3(value: &Value, key: &str) -> Vec3 {
    let [x, y, z] = numbers(value, key).try_into().unwrap();
    Vec3::new(x, y, z)
}

fn replay_pose(manifest: &Value, pivot: Vec3, torsions: usize) -> Pose {
    let serialized = field(manifest, "final_pose");
    let [w, x, y, z] = numbers(serialized, "quaternion_wxyz").try_into().unwrap();
    delta(w * w + x * x + y * y + z * z, 1.0, 1e-12);
    let pose = Pose {
        translation: vec3(serialized, "world_translation_angstrom") - pivot,
        orientation: UnitQuaternion::new_normalized(w, x, y, z).unwrap(),
        torsions: numbers(serialized, "torsions_radians"),
    };
    assert_eq!(pose.torsions.len(), torsions);
    pose
}

type ScoreValues = BTreeMap<&'static str, f64>;

fn vina_terms(e: EnergyBreakdown, divisor: f64) -> ScoreValues {
    BTreeMap::from([
        ("intermolecular", e.intermolecular),
        ("intramolecular", e.intramolecular),
        ("box_penalty", e.box_penalty),
        ("constraint_penalty", e.constraint_penalty),
        ("search_objective", e.search_objective),
        ("intramolecular_reference", e.intramolecular),
        ("conformational_divisor", divisor),
        ("reported_score", e.intermolecular / divisor),
    ])
}

fn ferrum_terms(t: S1Terms) -> ScoreValues {
    let p = t.physical;
    BTreeMap::from([
        ("inter_lj_repulsive", p.inter_lj_repulsive),
        ("inter_lj_attractive", p.inter_lj_attractive),
        ("inter_steric_barrier", p.inter_steric_barrier),
        ("intra_lj_repulsive", p.intra_lj_repulsive),
        ("intra_lj_attractive", p.intra_lj_attractive),
        ("hydrophobic", t.hydrophobic),
        ("hydrogen_bond", t.hydrogen_bond),
        ("screened_formal_charge", t.screened_formal_charge),
    ])
}

fn compare_ad4_terms(terms: &Value, expected: Ad4Terms) {
    for (key, value) in [
        ("vdw", expected.vdw),
        ("hbond", expected.hbond),
        ("electrostatic", expected.elec),
        ("desolvation", expected.desolv),
    ] {
        delta(num(terms, key), value, ENERGY_TOLERANCE);
    }
}

fn score_values_json(values: &ScoreValues) -> String {
    let fields: Vec<_> = values
        .iter()
        .map(|(key, value)| format!(r#""{key}":{value}"#))
        .collect();
    format!("{{{}}}", fields.join(","))
}

#[test]
fn cpu_minimize_replays_full_precision_pose_and_accounted_work() {
    let scratch = Scratch::new();
    let synthetic_receptor = component_receptor(&scratch.0, false);
    let s1_dir = Scratch::new();
    let (s1_receptor, features) = s1_fixture(&s1_dir.0);
    for (profile, mode, analytic) in [
        ("vina", "direct", Some(ScoringProfileId::Vina)),
        ("vina", "grid", Some(ScoringProfileId::Vina)),
        ("vinardo", "direct", Some(ScoringProfileId::Vinardo)),
        ("vinardo", "grid", Some(ScoringProfileId::Vinardo)),
        ("ad4", "direct", None),
        ("ferrum-s0", "direct", None),
        ("ferrum-s1", "direct", None),
    ] {
        let id = format!("minimize-{profile}-{mode}");
        let s1 = profile == "ferrum-s1";
        let (receptor_path, ligand_path, center, size) = if analytic.is_some() {
            (
                fixture("pdb_complexes/3ptb/receptor"),
                fixture("pdb_complexes/3ptb/ligand"),
                "-1.8555,14.366,16.748",
                "4,4,4",
            )
        } else {
            (
                (if s1 {
                    &s1_receptor
                } else {
                    &synthetic_receptor
                })
                .to_str()
                .unwrap()
                .to_owned(),
                fixture("one_torsion_ligand"),
                "1,1,0",
                "4,4,4",
            )
        };
        let inline_vec = |v: &str| {
            let [x, y, z] = v
                .split(',')
                .map(|f| f.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            Vec3::new(x, y, z)
        };
        let bounds = SearchBox::new(inline_vec(center), inline_vec(size)).unwrap();
        let mut request = score_request(&receptor_path, &ligand_path, profile, mode);
        if mode == "grid" {
            request.extend(["--spacing", "0.5"]);
        }
        if s1 {
            request.extend(["--ferrum-features", features.to_str().unwrap()]);
        }
        let box_args = ["--center", center, "--size", size];
        let mut score_args = vec!["score-complex"];
        score_args.extend_from_slice(&request);
        if !matches!(profile, "ferrum-s0" | "ferrum-s1") {
            score_args.extend(box_args);
        }
        let score_only = run(0, &score_args);
        let mut args = vec!["minimize"];
        args.extend(request);
        args.extend(box_args);
        args.extend(["--optimizer", "opt00", "--local-evals", MINIMIZE_BUDGET]);
        let out = scratch.0.join(&id);
        args.extend(["--out-dir", out.to_str().unwrap()]);
        let cli = run(0, &args);
        let manifest_path = out.join("manifest.json");
        let manifest = json(&manifest_path);
        let analytic_run = analytic.is_some();
        let schema = if analytic_run {
            "fd-minimize-v1"
        } else {
            "fd-minimize-direct-v1"
        };
        for (key, expected) in [
            ("schema_version", schema),
            ("operation", "minimize"),
            ("backend", "cpu"),
            ("precision", "fp64"),
            ("scoring", profile),
            ("evaluation_mode", mode),
            ("optimizer", "opt00"),
        ] {
            assert_eq!(string(&manifest, key), expected, "{id} {key}");
        }
        assert_eq!(
            property(&cli, "termination"),
            string(&manifest, "termination")
        );
        let configured_box = field(&manifest, "box");
        assert_eq!(vec3(configured_box, "center_angstrom"), bounds.center);
        assert_eq!(vec3(configured_box, "size_angstrom"), bounds.size);
        assert_eq!(
            num(configured_box, "penalty_stiffness"),
            bounds.penalty_stiffness
        );
        if analytic_run {
            assert!(matches!(field(&manifest, "cuda"), Value::Null));
            if mode == "grid" {
                assert_eq!(num(&manifest, "grid_spacing_angstrom"), 0.5);
            } else {
                assert!(matches!(
                    field(&manifest, "grid_spacing_angstrom"),
                    Value::Null
                ));
            }
        }
        let rec = load_prepared_molecule(Path::new(&receptor_path)).unwrap();
        let lig = load_prepared_molecule(Path::new(&ligand_path)).unwrap();
        check_minimized_inputs(&manifest, &rec, &lig);
        let kine = lig.to_kinematics().unwrap();
        let identity = Pose::identity(lig.active_torsion_count);
        let final_pose = replay_pose(&manifest, kine.pivot_ref(), lig.active_torsion_count);
        let [start, final_score] = [
            field(&manifest, "initial_score"),
            field(&manifest, "final_score"),
        ];
        let mut scoring_atoms = heavy_atom_indices(&lig);
        let [start_reference, replay] = if let Some(scoring) = analytic {
            let system = build_molecular_system_with_profile(
                &rec,
                &lig,
                bounds,
                VinaPairScorer::for_profile(scoring),
                scoring,
            )
            .unwrap();
            scoring_atoms = system
                .ligand_sites
                .iter()
                .map(|site| site.atom_index)
                .collect();
            let grid = (mode == "grid").then(|| {
                ReceptorGrid::build_for_ligand_types(
                    &system,
                    &rec.provenance.input_sha256,
                    &rec.provenance.typing_policy,
                    0.5,
                    scoring,
                    1,
                )
                .unwrap()
            });
            let divisor = 1.0 + profile_for(scoring).rotor_weight() * lig.vina_effective_torsions;
            [&identity, &final_pose].map(|pose| {
                let evaluation = if let Some(grid) = &grid {
                    system.evaluate_grid(grid, pose)
                } else {
                    system.evaluate_direct(pose)
                }
                .unwrap();
                assert!(evaluation.param_gradient.iter().all(|g| g.is_finite()));
                vina_terms(evaluation.breakdown, divisor)
            })
        } else if profile == "ad4" {
            let evaluator = PreparedAd4::new(&rec, &lig)
                .unwrap()
                .direct_evaluator(&lig, Ad4Profile::default(), bounds)
                .unwrap();
            [(&identity, start), (&final_pose, final_score)].map(|(pose, recorded)| {
                let mut scratch = Ad4Scratch::new();
                let e = evaluator.evaluate(pose, &mut scratch).unwrap();
                assert!(scratch.objective_gradient().iter().all(|g| g.is_finite()));
                compare_ad4_terms(
                    field(recorded, "weighted_inter_terms"),
                    e.inter_terms.unwrap(),
                );
                compare_ad4_terms(field(recorded, "weighted_intra_terms"), e.intra_terms);
                BTreeMap::from([
                    ("intermolecular", e.inter),
                    ("intramolecular", e.intra),
                    ("box_penalty", e.box_penalty),
                    ("search_objective", e.inter + e.intra + e.box_penalty),
                    ("torsdof", lig.reported_torsdof.unwrap() as f64),
                    ("torsional_penalty", 0.2983),
                    ("inter_plus_torsion", e.inter + 0.2983),
                    ("reported_score", e.inter + 0.2983),
                ])
            })
        } else {
            let prepared = PreparedFerrum::new(&rec, &lig).unwrap();
            let evaluator = if s1 {
                s1_evaluator(&prepared, &rec, &lig)
            } else {
                prepared.pose_evaluator_s0(&lig).unwrap()
            }
            .with_search_box(bounds)
            .unwrap();
            [&identity, &final_pose].map(|pose| {
                let mut scratch = FerrumScratch::new();
                let e = evaluator.evaluate(pose, &mut scratch).unwrap();
                assert!(scratch.objective_gradient().iter().all(|g| g.is_finite()));
                let mut terms = ferrum_terms(e.terms);
                let energy: f64 = terms.values().sum();
                terms.extend([
                    ("reported_score", energy),
                    ("search_objective", energy + e.box_penalty),
                    ("box_penalty", e.box_penalty),
                ]);
                terms
            })
        };
        let measured = |score: &Value, reference: &ScoreValues| -> (ScoreValues, f64) {
            let mut error: f64 = 0.0;
            let values = reference
                .iter()
                .map(|(&key, &expected)| {
                    let value = num(score, key);
                    error = error.max(delta(value, expected, ENERGY_TOLERANCE));
                    (key, value)
                })
                .collect();
            (values, error)
        };
        let (initial, start_error) = measured(start, &start_reference);
        let (final_values, replay_error) = measured(final_score, &replay);
        let score_key = match profile {
            "ad4" => "ad4_inter_plus_tors_kcal_mol",
            "ferrum-s0" => "ferrum_physical_score",
            "ferrum-s1" => "ferrum_s1_score",
            _ => "reported_score",
        };
        if analytic_run {
            for (&key, &value) in &initial {
                delta(printed(&score_only, key), value, ENERGY_TOLERANCE);
            }
        } else if profile == "ad4" {
            delta(
                printed(&score_only, "intermolecular_ad4_kcal_mol"),
                initial["intermolecular"],
                ENERGY_TOLERANCE,
            );
        } else {
            for key in [
                "inter_lj_repulsive",
                "inter_lj_attractive",
                "inter_steric_barrier",
                "intra_lj_repulsive",
                "intra_lj_attractive",
            ] {
                delta(printed(&score_only, key), initial[key], ENERGY_TOLERANCE);
            }
            if s1 {
                for key in ["hydrophobic", "hydrogen_bond", "screened_formal_charge"] {
                    delta(
                        printed(&score_only, &format!("interaction_{key}")),
                        initial[key],
                        ENERGY_TOLERANCE,
                    );
                }
                for &(key, expected) in S1_COMPONENTS {
                    delta(printed(&score_only, key), expected, ENERGY_TOLERANCE);
                }
            }
        }
        let score_only_reported = printed(&score_only, score_key);
        let score_only_error = delta(
            initial["reported_score"],
            score_only_reported,
            ENERGY_TOLERANCE,
        );
        assert!(initial["box_penalty"] > 0.0, "{id}");
        assert!(
            final_values["search_objective"] < initial["search_objective"],
            "{id}"
        );
        assert!(final_values["box_penalty"] >= 0.0, "{id}");
        delta(
            printed(&cli, "initial_reported_score"),
            initial["reported_score"],
            ENERGY_TOLERANCE,
        );
        delta(
            printed(&cli, "final_reported_score"),
            final_values["reported_score"],
            ENERGY_TOLERANCE,
        );

        let budget: usize = MINIMIZE_BUDGET.parse().unwrap();
        let (local, iterations, total) =
            check_minimized_work(&manifest, &cli, analytic_run, budget);
        let hashes = check_minimized_artifacts(
            &out,
            &manifest,
            &kine,
            &lig,
            &final_pose,
            bounds,
            &scoring_atoms,
        );
        let provenance = if s1 {
            let hash = string(&manifest, "features_sha256");
            let profile_id = string(start, "profile_id");
            assert_eq!(string(final_score, "profile_id"), profile_id);
            assert_eq!(property(&score_only, "profile_id"), profile_id);
            assert_eq!(property(&score_only, "features_sha256"), hash);
            let mut provenance = s1_provenance(profile_id, hash);
            let mut coords = vec![Vec3::ZERO; lig.atoms.len()];
            kine.apply_pose(&final_pose, &mut coords).unwrap();
            let moved = coords
                .iter()
                .zip(kine.reference_coords())
                .map(|(a, b)| (*a - *b).norm())
                .fold(0.0, f64::max);
            assert!(moved > 0.001, "{id} did not move the ligand");
            write!(provenance, r#","max_atom_displacement_angstrom":{moved}"#).unwrap();
            provenance
        } else {
            String::new()
        };
        let mut details = format!(
            r#"{provenance},"minimum":{{"schema_version":"{schema}","initial":{},"initial_replay":{},"final":{},"replay":{},"score_only_reported_score":{score_only_reported},"termination":"{}","local_limit":{budget},"local_joint_evaluations":{local},"local_iterations":{iterations},"total_evaluations":{total},"initial_evaluation":"{}","initial_joint_evaluations":{},"artifact_sha256":{{"#,
            score_values_json(&initial),
            score_values_json(&start_reference),
            score_values_json(&final_values),
            score_values_json(&replay),
            string(&manifest, "termination"),
            string(&manifest, "initial_evaluation"),
            usize::from(analytic_run),
        );
        for (key, hash) in hashes {
            write!(details, r#""{key}":"{hash}","#).unwrap();
        }
        let manifest_sha = sha256_hex(&fs::read(manifest_path).unwrap());
        write!(details, r#""manifest.json":"{manifest_sha}"}}}}"#).unwrap();
        detailed_evidence(
            &id,
            start_error.max(replay_error).max(score_only_error),
            None,
            &details,
        );
    }
}

fn check_minimized_inputs(manifest: &Value, rec: &PreparedMolecule, lig: &PreparedMolecule) {
    assert_eq!(
        string(manifest, "receptor_sha256"),
        rec.provenance.input_sha256
    );
    assert_eq!(
        string(manifest, "ligand_sha256"),
        lig.provenance.input_sha256
    );
}

fn check_minimized_work(
    manifest: &Value,
    cli: &str,
    analytic: bool,
    budget: usize,
) -> (usize, usize, usize) {
    let count = |key| {
        let value = num(manifest, key);
        assert!(value >= 0.0 && value.fract() == 0.0 && value <= (budget + 1) as f64);
        value as usize
    };
    let local = count("local_joint_evaluations");
    let iterations = count("local_iterations");
    let total = count("total_evaluations");
    assert_eq!(count("local_evaluation_limit"), budget);
    assert_eq!(printed(cli, "local_joint_evaluations"), local as f64);
    // Nine analytic chart trials consume budget before reaching the evaluator.
    // The native direct solver counts all calls in its own local budget.
    assert_eq!(local, if analytic { 7 } else { budget });
    assert_eq!(iterations, 1);
    assert_eq!(total, local + usize::from(analytic));
    assert_eq!(
        string(manifest, "initial_evaluation"),
        if analytic {
            assert_eq!(count("initial_energy_only_evaluations"), 0);
            assert_eq!(count("initial_joint_evaluations"), 1);
            "cpu-molecular-value-gradient"
        } else {
            "included-in-local-budget"
        }
    );
    assert_eq!(string(manifest, "termination"), "maximum-evaluations");
    (local, iterations, total)
}

fn check_minimized_artifacts(
    out: &Path,
    manifest: &Value,
    kine: &fd_core::MolecularKinematics,
    ligand: &PreparedMolecule,
    pose: &Pose,
    bounds: SearchBox,
    scoring_atoms: &[usize],
) -> BTreeMap<&'static str, String> {
    let mut coords = vec![Vec3::ZERO; ligand.atoms.len()];
    kine.apply_pose(pose, &mut coords).unwrap();
    let max_box_violation = SearchBoxBounds::new(bounds.center, bounds.size)
        .unwrap()
        .max_violation(&scoring_atoms.iter().map(|&i| coords[i]).collect::<Vec<_>>());
    let pose_record = field(manifest, "final_pose");
    delta(
        num(pose_record, "max_box_violation_angstrom"),
        max_box_violation,
        1e-10,
    );
    let feasible = max_box_violation <= FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
    assert!(matches!(field(pose_record, "feasible"), Value::Bool));
    let raw_manifest = fs::read_to_string(out.join("manifest.json")).unwrap();
    assert!(raw_manifest.contains(&format!(r#""feasible":{feasible}"#)));

    let mut hashes = BTreeMap::new();
    for entry in rows(manifest, "artifacts") {
        let bytes = check_artifact(out, entry);
        let name = match string(entry, "path") {
            "poses.pdbqt" => {
                let text = std::str::from_utf8(&bytes).unwrap();
                let parsed: Vec<_> = text
                    .lines()
                    .filter(|s| s.starts_with("ATOM  ") || s.starts_with("HETATM"))
                    .map(|s| parse_atom_record(s).unwrap())
                    .collect();
                assert_eq!(parsed.len(), coords.len());
                for ((atom, source), position) in parsed.iter().zip(&ligand.atoms).zip(&coords) {
                    assert_eq!(
                        (atom.serial, &atom.raw_ad_type),
                        (source.raw.serial, &source.raw.raw_ad_type)
                    );
                    let error = atom.position_angstrom - *position;
                    assert!(error.x.abs().max(error.y.abs()).max(error.z.abs()) <= 0.000_501);
                }
                "poses.pdbqt"
            }
            "poses.sdf" => {
                let document = fd_chem::gateway::parse_sdf_v2000(&bytes).unwrap();
                let [record] = document.records.as_slice() else {
                    panic!("expected one minimized SDF record");
                };
                assert_eq!(record.atoms.len(), coords.len());
                for (atom, position) in record.atoms.iter().zip(&coords) {
                    let error = atom.position - *position;
                    assert!(error.x.abs().max(error.y.abs()).max(error.z.abs()) <= 0.000_051);
                }
                "poses.sdf"
            }
            other => panic!("unexpected minimize artifact {other}"),
        };
        assert!(hashes.insert(name, sha256_hex(&bytes)).is_none());
    }
    assert_eq!(hashes.len(), 2);
    hashes
}

fn dock(code: i32, out: &Path, backend: &str, seed: &str, real: bool, extra: &[&str]) -> String {
    let (r, l) = if real {
        ("pdb_complexes/3ptb/receptor", "pdb_complexes/3ptb/ligand")
    } else {
        (REC, LIG)
    };
    let (r, l) = (fixture(r), fixture(l));
    let box_json = fixture_path("pdb_complexes/3ptb/box.json")
        .to_str()
        .unwrap()
        .to_owned();
    let mut args = vec![
        "dock",
        "--receptor",
        &r,
        "--ligand",
        &l,
        "--backend",
        backend,
        "--out-dir",
        out.to_str().unwrap(),
        "--seed",
        seed,
        "--optimizer",
        "opt00",
        "--spacing",
        "0.5",
    ];
    if real {
        args.extend(["--box-json", &box_json]);
    } else {
        args.extend(BOX);
    }
    args.extend(BUDGET);
    args.extend_from_slice(extra);
    run(code, &args)
}

fn check_artifact(dir: &Path, entry: &Value) -> Vec<u8> {
    let bytes = fs::read(dir.join(string(entry, "path"))).unwrap();
    assert_eq!(string(entry, "sha256"), sha256_hex(&bytes));
    assert_eq!(num(entry, "bytes"), bytes.len() as f64);
    bytes
}

fn checked_dock(dir: &Path, backend: &str, r: &str, l: &str) -> Value {
    let m = json(&dir.join("manifest.json"));
    assert_eq!(string(&m, "schema_version"), "fd-dock-run-v1");
    assert_eq!(string(&m, "status"), "completed");
    let cfg = field(&m, "configuration");
    assert_eq!(string(cfg, "backend"), backend);
    let hash = string(cfg, "config_sha256");
    assert_eq!(hash.len(), 64);
    assert!(hash.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(string(&m, "run_id"), format!("fd-{}", &hash[..16]));
    for (role, stem) in [("ligand", l), ("receptor", r)] {
        let info = field(field(&m, "inputs"), role);
        for (ext, key) in [("fdmol", "fdmol_sha256"), ("pdbqt", "pdbqt_sha256")] {
            assert_eq!(
                string(info, key),
                sha256_hex(&fs::read(fixture_path(&format!("{stem}.{ext}"))).unwrap())
            );
        }
    }
    let mut names = BTreeSet::new();
    for a in rows(&m, "artifacts") {
        check_artifact(dir, a);
        assert!(names.insert(string(a, "path")));
    }
    assert_eq!(
        names,
        BTreeSet::from(["poses.pdbqt", "poses.sdf", "scores.tsv"])
    );
    let pose = only(&m, "poses");
    let body = fs::read_to_string(dir.join("poses.pdbqt")).unwrap();
    assert!(body.contains(&format!(
        "RANK=1 CANDIDATE_ID={} ",
        num(pose, "candidate_id")
    )));
    let atoms: Vec<_> = body
        .lines()
        .filter(|s| s.starts_with("ATOM  ") || s.starts_with("HETATM"))
        .map(|s| parse_atom_record(s).unwrap())
        .collect();
    let ligand = load_prepared_molecule(Path::new(&fixture(l))).unwrap();
    assert_eq!(atoms.len(), ligand.atoms.len());
    for (posed, input) in atoms.iter().zip(ligand.atoms) {
        assert_eq!(
            (posed.serial, &posed.atom_name, &posed.raw_ad_type),
            (
                input.raw.serial,
                &input.raw.atom_name,
                &input.raw.raw_ad_type
            )
        );
    }
    m
}

fn ensemble(dir: &Path, backend: &str) -> Value {
    for (role, stem) in [("receptor", REC), ("ligand", LIG)] {
        for ext in ["fdmol", "pdbqt"] {
            let name = format!("{stem}.{ext}");
            fs::copy(fixture_path(&name), dir.join(&name)).unwrap();
        }
        let mut description=format!("fdensemble-v1\nrole={role}\nstate_id=test-{role}\nreference={role}\nframe=test\ncenter=4,0,0\nsize=24,24,24\nmember {role} {stem}.fdmol synthetic\n");
        for atom in load_prepared_molecule(Path::new(&fixture(stem)))
            .unwrap()
            .atoms
        {
            let serial = atom.raw.serial;
            writeln!(description, "atom {role} a{serial} {serial}").unwrap();
        }
        fs::write(dir.join(role), description).unwrap();
    }
    let out = dir.join("ensemble");
    let r = dir.join("receptor");
    let l = dir.join("ligand");
    let mut args = vec![
        "dock",
        "--receptor-ensemble",
        r.to_str().unwrap(),
        "--ligand-ensemble",
        l.to_str().unwrap(),
        "--backend",
        backend,
        "--out-dir",
        out.to_str().unwrap(),
        "--mc-steps",
        "4",
        "--local-evals",
        "48",
        "--num-modes",
        "1",
        "--spacing",
        "0.5",
        "--seed",
        "42",
        "--ensemble-max-proposals",
        "4",
        "--ensemble-max-evaluations",
        "241",
    ];
    if backend == "cuda" {
        args.push("--resident-mc");
    }
    run(0, &args);
    let m = json(&out.join("manifest.json"));
    assert_eq!(string(&m, "schema"), "fd-dock-ensemble-v1");
    assert_eq!(string(field(&m, "config"), "backend"), backend);
    assert_eq!(string(only(&m, "starts"), "status"), "completed");
    assert_eq!(string(only(&m, "candidates"), "status"), "retained");
    m
}

#[test]
fn singleton_ensemble_matches_dock_on_same_rigid_start() {
    let dir = Scratch::new();
    let m = ensemble(&dir.0, "cpu");
    let c = only(&m, "candidates");
    let selected = field(c, "selection");
    let bytes = check_artifact(&dir.0.join("ensemble"), field(selected, "ligand_pose"));
    let pdbqt = String::from_utf8(bytes).unwrap();
    // Read the exact u64 from the published PDBQT (the repository JSON reader uses f64).
    let seed = pdbqt
        .lines()
        .find_map(|l| l.split_once(" SEED=").map(|(_, s)| s))
        .unwrap();
    let single = dir.0.join("singleton");
    dock(
        0,
        &single,
        "cpu",
        seed,
        false,
        &["--refine-direct", "rescore"],
    );
    let d = checked_dock(&single, "cpu", REC, LIG);
    let pose = only(&d, "poses");
    assert_eq!(num(selected, "rank"), num(pose, "rank"));
    assert_eq!(num(c, "source_candidate_id"), num(pose, "candidate_id"));
    let original = field(c, "original_report");
    let mut error = delta(
        num(original, "search_objective"),
        num(pose, "search_score"),
        1e-6,
    );
    for (key, orig) in [
        ("intermolecular", "grid_intermolecular"),
        ("intramolecular", "grid_intramolecular"),
        ("reported_score", "grid_reported_score"),
    ] {
        error = error.max(delta(num(original, key), num(pose, orig), 1e-6));
    }
    assert_eq!(
        string(field(&m, "rank_policy"), "quantity"),
        "direct_intermolecular_plus_intramolecular"
    );
    error = error.max(delta(
        num(c, "rank_energy"),
        num(pose, "direct_intermolecular") + num(pose, "direct_intramolecular"),
        1e-6,
    ));
    evidence("ensemble-singleton", error, None);
}

fn screen_manifest(dir: &Path, broken: bool) -> PathBuf {
    let mut tasks = Vec::new();
    for (id, seed) in [("second", 42), ("first", 43)] {
        let r = if broken && id == "first" {
            "missing"
        } else {
            "pdb_complexes/3ptb/receptor"
        };
        let box_path = fixture_path("pdb_complexes/3ptb/box.json");
        tasks.push(format!(
            r#"{{"task_id":"{id}","seed":{seed},"receptor":"{}","ligand":"{}","box_json":"{}"}}"#,
            fixture(r),
            fixture("pdb_complexes/3ptb/ligand"),
            box_path.display()
        ));
    }
    let p = dir.join("tasks.json");
    fs::write(&p, format!(r#"{{"tasks":[{}]}}"#, tasks.join(","))).unwrap();
    p
}

fn screen(code: i32, manifest: &Path, out: &Path, backend: &str, width: &str) -> String {
    let mut args = vec![
        "screen",
        "--manifest",
        manifest.to_str().unwrap(),
        "--out-dir",
        out.to_str().unwrap(),
        "--backend",
        backend,
        "--optimizer",
        "opt00",
        "--spacing",
        "0.5",
        "--max-inflight",
        width,
    ];
    args.extend(BUDGET);
    if width == "2" && backend == "cpu" {
        args.extend(["--prep-prefetch", "--output-worker"]);
    }
    run(code, &args)
}

fn tsv(dir: &Path) -> Vec<BTreeMap<String, String>> {
    let file = fs::read_to_string(dir.join("batch_summary.tsv")).unwrap();
    let mut lines = file.lines();
    let header = lines.next().unwrap();
    lines
        .map(|line| {
            header
                .split('\t')
                .map(str::to_string)
                .zip(line.split('\t').map(str::to_string))
                .collect()
        })
        .collect()
}

fn widths(dir: &Path, backend: &str) -> PathBuf {
    let manifest = screen_manifest(dir, false);
    let seq = dir.join("seq");
    let wide = dir.join("wide");
    screen(0, &manifest, &seq, backend, "1");
    let output = screen(0, &manifest, &wide, backend, "2");
    if backend == "cuda" {
        assert_eq!(property(&output, "packed_tasks"), "2");
    }
    let (a, b) = (tsv(&seq), tsv(&wide));
    assert_eq!(a.len(), 2);
    assert_eq!(b.len(), 2);
    for ((left, right), (id, seed)) in a.iter().zip(&b).zip([("second", 42.0), ("first", 43.0)]) {
        assert_eq!(left["task_id"], id);
        assert_eq!(left["status"], "completed");
        for key in [
            "task_id",
            "status",
            "best_reported_score",
            "total_evaluations",
            "modes_written",
        ] {
            assert_eq!(left[key], right[key]);
        }
        for base in [&seq, &wide] {
            let dest = base.join("tasks").join(id);
            let m = checked_dock(
                &dest,
                backend,
                "pdb_complexes/3ptb/receptor",
                "pdb_complexes/3ptb/ligand",
            );
            assert_eq!(num(field(&m, "configuration"), "seed"), seed);
        }
        let path = format!("tasks/{id}/scores.tsv");
        assert_eq!(
            fs::read(seq.join(&path)).unwrap(),
            fs::read(wide.join(path)).unwrap()
        );
    }
    wide
}
#[test]
fn screen_width_preserves_task_identity_scores_and_effort() {
    widths(&Scratch::new().0, "cpu");
    evidence("screen-width", 0.0, None);
}

fn cuda_rejections(dir: &Path) {
    let out = dir.join("reject");
    for profile in ["ferrum-s1", "ferrum-s2"] {
        let msg = dock(2, &out, "cuda", "42", false, &["--scoring", profile]);
        assert!(
            msg.contains(profile) && msg.contains("unsupported --backend cuda"),
            "{msg}"
        );
        assert!(!out.exists());
    }
    // This helper requests grid spacing, which direct S0 must reject before launch.
    let msg = dock(2, &out, "cuda", "42", false, &["--scoring", "ferrum-s0"]);
    assert!(
        msg.contains("--spacing") && msg.contains("direct ferrum-s0"),
        "{msg}"
    );
    assert!(!out.exists());
    let msg = dock(
        1,
        &out,
        "cuda",
        "42",
        false,
        &["--device-ordinal", "2147483647"],
    );
    assert!(msg.contains("CPU fallback is disabled"), "{msg}");
    assert!(!out.exists());
}

#[test]
fn failures_preserve_successful_and_partial_artifacts() {
    let dir = Scratch::new();
    cuda_rejections(&dir.0);
    let manifest = screen_manifest(&dir.0, true);
    let out = dir.0.join("partial");
    screen(1, &manifest, &out, "cpu", "1");
    let ledger = tsv(&out);
    assert_eq!(ledger.len(), 2);
    assert_eq!(
        (
            &ledger[1]["task_id"][..],
            &ledger[1]["status"][..],
            &ledger[1]["failure_kind"][..]
        ),
        ("first", "failed", "preparation")
    );
    assert!(!out.join("tasks/first").exists());
    let task = out.join("tasks/second");
    let manifest_before = fs::read(task.join("manifest.json")).unwrap();
    let batch_before = fs::read(out.join("batch_manifest.json")).unwrap();
    let summary_before = fs::read(out.join("batch_summary.tsv")).unwrap();
    screen(2, &manifest, &out, "cpu", "2");
    assert_eq!(
        batch_before,
        fs::read(out.join("batch_manifest.json")).unwrap()
    );
    assert_eq!(
        summary_before,
        fs::read(out.join("batch_summary.tsv")).unwrap()
    );
    assert_eq!(
        manifest_before,
        fs::read(task.join("manifest.json")).unwrap()
    );
    checked_dock(
        &task,
        "cpu",
        "pdb_complexes/3ptb/receptor",
        "pdb_complexes/3ptb/ligand",
    );
    evidence("failure-integrity", 0.0, None);
}

#[test]
fn advertised_capabilities_match_dispatch() {
    let status = run(0, &["status"]);
    let capability = fd_cuda::status();
    assert!(!capability.hardware_probed);
    let probed: Vec<_> = status
        .lines()
        .filter_map(|s| s.strip_prefix("CUDA hardware probed by status: "))
        .collect();
    assert_eq!(probed, ["false"]);
    let label = if capability.implemented {
        "available (uses bundled Rust PTX and requires a CUDA driver and GPU)".to_owned()
    } else {
        format!("unavailable ({})", capability.reason)
    };
    assert!(status.lines().any(
        |s| s == format!("CUDA grid build and batched local solvers (--backend cuda): {label}")
    ));
    assert!(status.lines().any(|s| s
        == format!(
            "CUDA backend build status: implemented={}, reason=\"{}\"",
            capability.implemented, capability.reason
        )));
    assert!(status.lines().any(|s| {
        s.starts_with("Device list validation and multi-device shard runtime (screen --devices): ")
            && s.contains("historical two-GPU static-shard validation recorded")
            && s.contains("hardware not probed")
    }));
    assert!(status.lines().any(|s| s.starts_with("Open gaps: ")
        && s.contains("sustained/dynamic and four-GPU runtime qualification")));
    let s0_dock_row = "dock cuda direct — ferrum-s0 (single-seed host MC with opt00)";
    assert_eq!(
        status
            .lines()
            .filter(|line| line.trim() == s0_dock_row)
            .count(),
        usize::from(capability.implemented)
    );
    let ad4_dock_row = "dock cuda grid — ad4 (single-seed host MC with opt00)";
    assert_eq!(
        status
            .lines()
            .filter(|line| line.trim() == ad4_dock_row)
            .count(),
        usize::from(capability.implemented)
    );
    let ad4_minimize_row = "minimize cuda grid — vina, vinardo, ad4";
    assert_eq!(
        status
            .lines()
            .filter(|line| line.trim() == ad4_minimize_row)
            .count(),
        usize::from(capability.implemented)
    );
    for line in status.lines() {
        let lower = line.to_lowercase();
        if lower.contains("rescore") {
            assert!(
                lower.contains("--refine-direct") && !lower.contains("external"),
                "{line}"
            );
        }
        let words: Vec<_> = lower.split_whitespace().collect();
        if matches!(
            words.as_slice(),
            ["minimize" | "dock" | "screen" | "ensemble", "cuda", ..]
                | ["research", "api", "cuda", ..]
        ) && ![s0_dock_row, ad4_dock_row, ad4_minimize_row].contains(&line.trim())
        {
            assert!(
                !lower.contains("ad4") && !lower.contains("ferrum"),
                "{line}"
            );
        }
    }
    if capability.implemented {
        let rows: Vec<_> = status
            .lines()
            .map(str::trim)
            .filter(|line| line.starts_with("score-complex cuda "))
            .collect();
        assert_eq!(
            rows,
            [
                "score-complex cuda direct — vina, vinardo, ad4, ferrum-s0",
                "score-complex cuda grid — vina, vinardo",
            ]
        );
    }
    let help = run(0, &["--help"]);
    assert!(!help
        .lines()
        .any(|l| l.split_whitespace().take(2).eq(["ferrumdock", "rescore"])));
    let prose = help.split_whitespace().collect::<Vec<_>>().join(" ");
    for claim in [
        "Historical two-GPU static-shard validation of screen --devices",
        "Broader workloads, other GPU types, sustained and dynamic-schedule throughput and four-GPU scaling remain unqualified.",
        "CR-06 cooperative optimizer check on RTX 4070 Ti SUPER failed and is unresolved.",
        "Help and status do not probe hardware.",
    ] {
        assert!(prose.contains(claim), "{claim}");
    }
    assert!(!prose.contains("unverified on physical multi-GPU hardware"));
    assert!(run(2, &["rescore"]).contains("rescore"));
    evidence("status", 0.0, None);
}

fn bundled_sha() -> String {
    let root = source_root();
    let manifest = json(&root.join("kernels/rust-ptx/manifest.json"));
    let sha = sha256_hex(&fs::read(root.join(string(&manifest, "ptx_path"))).unwrap());
    assert_eq!(sha, string(&manifest, "ptx_sha256"));
    assert_eq!(sha, fd_cuda::grid_ptx_sha256());
    sha
}
fn device_work(m: &Value, sha: &str) {
    let cuda = field(m, "cuda_execution");
    assert_eq!(string(cuda, "ptx_sha256"), sha);
    assert_eq!(string(cuda, "ptx_source"), "rust-bundled");
    assert!(num(cuda, "kernel_ms") > 0.0 && num(cuda, "batches_executed") > 0.0);
    assert!(num(field(m, "effort"), "total_evaluations") > 0.0);
}

#[test]
#[ignore = "requires one visible NVIDIA GPU"]
fn live_dock_matches_fp64_grid_at_returned_3ptb_pose() {
    let dir = Scratch::new();
    let out = dir.0.join("dock");
    cuda_rejections(&dir.0);
    dock(0, &out, "cuda", "42", true, &[]);
    let m = checked_dock(
        &out,
        "cuda",
        "pdb_complexes/3ptb/receptor",
        "pdb_complexes/3ptb/ligand",
    );
    let sha = bundled_sha();
    device_work(&m, &sha);
    if let Some(evidence_dir) = std::env::var_os("FD_WS26_EVIDENCE_DIR") {
        fs::copy(
            out.join("manifest.json"),
            Path::new(&evidence_dir).join("device.manifest"),
        )
        .unwrap();
    }
    let pose = fs::read_to_string(out.join("poses.pdbqt")).unwrap();
    let body = pose
        .lines()
        .skip(1)
        .take_while(|l| *l != "ENDMDL")
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let definition = fs::read_to_string(fixture("pdb_complexes/3ptb/ligand")).unwrap();
    let mut lines = Vec::new();
    let digest = format!("input_sha256 {}", sha256_hex(body.as_bytes()));
    for line in definition.lines() {
        lines.push(if line.starts_with("input_sha256 ") {
            &digest
        } else {
            line
        });
    }
    let ligand = dir.0.join("ligand.fdmol");
    fs::write(dir.0.join("ligand.pdbqt"), body).unwrap();
    fs::write(&ligand, lines.join("\n") + "\n").unwrap();
    let reference = run(
        0,
        &[
            "score-complex",
            "--mode",
            "grid",
            "--scoring",
            "vina",
            "--receptor",
            &fixture("pdb_complexes/3ptb/receptor"),
            "--ligand",
            ligand.to_str().unwrap(),
            "--center",
            "-1.8555,14.366,16.748",
            "--size",
            "20,20,20",
            "--spacing",
            "0.5",
        ],
    );
    let error = delta(
        num(only(&m, "poses"), "search_objective"),
        property(&reference, "search_objective").parse().unwrap(),
        0.02,
    );
    evidence("cuda-dock", error, Some(&sha));
}

#[test]
#[ignore = "requires one visible NVIDIA GPU"]
fn live_screen_executes_packed_device_work() {
    let dir = Scratch::new();
    let wide = widths(&dir.0, "cuda");
    let sha = bundled_sha();
    for id in ["first", "second"] {
        for base in [&wide, &dir.0.join("seq")] {
            device_work(
                &json(&base.join("tasks").join(id).join("manifest.json")),
                &sha,
            );
        }
    }
    evidence("cuda-screen", 0.0, Some(&sha));
}

#[test]
#[ignore = "requires one visible NVIDIA GPU"]
fn live_ensemble_executes_resident_work() {
    let dir = Scratch::new();
    let m = ensemble(&dir.0, "cuda");
    let start = only(&m, "starts");
    assert_eq!(
        string(field(&m, "config"), "search_execution"),
        "resident-mc"
    );
    assert_eq!(num(start, "cuda_device_ordinal"), 0.0);
    assert!(
        num(start, "search_evaluations") > 0.0 && num(start, "observed_search_evaluations") > 0.0
    );
    let sha = bundled_sha();
    let grid = string(start, "grid_identity");
    for flag in [
        "backend=cuda-f32",
        "kernels=rust",
        &format!("ptx_sha256={sha}"),
    ] {
        assert!(grid.split('|').any(|part| part == flag));
    }
    evidence("cuda-ensemble", 0.0, Some(&sha));
}

#[test]
#[ignore = "requires one visible NVIDIA GPU"]
fn live_ad4_grid_minimize_matches_fp64_pose_replay() {
    let dir = Scratch::new();
    let receptor_path = component_receptor(&dir.0, false);
    let ligand_path = fixture("one_torsion_ligand");
    let out = dir.0.join("ad4-minimum");
    run(
        0,
        &[
            "minimize",
            "--backend",
            "cuda",
            "--scoring",
            "ad4",
            "--mode",
            "grid",
            "--receptor",
            receptor_path.to_str().unwrap(),
            "--ligand",
            &ligand_path,
            "--out-dir",
            out.to_str().unwrap(),
            "--center",
            "2.125,1.125,0.125",
            "--size",
            "8,8,8",
            "--spacing",
            "0.5",
            "--local-evals",
            "1",
        ],
    );
    let manifest = json(&out.join("manifest.json"));
    assert_eq!(string(&manifest, "backend"), "cuda");
    assert_eq!(string(&manifest, "precision"), "fp32");
    assert_eq!(string(&manifest, "optimizer"), "opt00");
    assert_eq!(
        string(field(&manifest, "grid"), "source"),
        "native-analytic"
    );
    let sha = bundled_sha();
    assert_eq!(string(field(&manifest, "cuda"), "ptx_sha256"), sha);
    for (field, value) in [
        ("local_evaluation_limit", 1.0),
        ("local_joint_evaluations", 1.0),
        ("local_iterations", 0.0),
        ("initial_energy_only_evaluations", 1.0),
        ("final_energy_only_evaluations", 1.0),
        ("total_evaluations", 3.0),
    ] {
        assert_eq!(num(&manifest, field), value);
    }

    let receptor = load_prepared_molecule(&receptor_path).unwrap();
    let ligand = load_prepared_molecule(Path::new(&ligand_path)).unwrap();
    let prepared = PreparedAd4::new(&receptor, &ligand).unwrap();
    let bounds = SearchBox::new(Vec3::new(2.125, 1.125, 0.125), Vec3::new(8.0, 8.0, 8.0)).unwrap();
    let profile = Ad4Profile::default();
    let types: Vec<_> = ["C", "OA", "HD"].map(|ty| ty.parse().unwrap()).into();
    let grid =
        fd_scoring::Ad4ReceptorGrid::new(&prepared.receptor_sites, &bounds, 0.5, &profile, &types)
            .unwrap();
    let evaluator = prepared.grid_evaluator(&ligand, grid, bounds).unwrap();
    let kine = ligand.to_kinematics().unwrap();
    let initial_pose = Pose::identity(ligand.active_torsion_count);
    let final_pose = replay_pose(&manifest, kine.pivot_ref(), ligand.active_torsion_count);
    assert_eq!(initial_pose, final_pose);
    let mut error: f64 = 0.0;
    for (field_name, pose) in [
        ("initial_score", &initial_pose),
        ("final_score", &final_pose),
    ] {
        let replay = evaluator.evaluate(pose, &mut Ad4Scratch::new()).unwrap();
        let observed = field(&manifest, field_name);
        for (field, value) in [
            ("intermolecular", replay.inter),
            ("intramolecular", replay.intra),
            ("box_penalty", replay.box_penalty),
            ("search_objective", replay.search_objective()),
            ("reported_score", replay.inter_plus_torsion()),
            ("torsional_penalty", replay.torsional_penalty),
        ] {
            error = error.max(delta(num(observed, field), value, 1e-3));
        }
    }
    check_minimized_artifacts(
        &out,
        &manifest,
        &kine,
        &ligand,
        &final_pose,
        bounds,
        &heavy_atom_indices(&ligand),
    );
    detailed_evidence(
        "cuda-ad4-grid-minimize",
        error,
        Some(&sha),
        r#","ad4_grid_work":{"source":"native-analytic","local_joint_evaluations":1,"initial_energy_only_evaluations":1,"final_energy_only_evaluations":1,"total_evaluations":3}"#,
    );
}
