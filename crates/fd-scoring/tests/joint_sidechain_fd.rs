#![forbid(unsafe_code)]

use fd_core::{
    EvalError, MolecularKinematics, Objective, Pose, TorsionJoint, UnitQuaternion, Vec3,
};
use fd_scoring::molecular::SearchBox;
use fd_scoring::profiles::TypedSite;
use fd_scoring::sidechain::{
    JointLigandSite, JointSidechainChart, JointSidechainGroup, JointSidechainGroupsInput,
    JointSidechainInput, JointSidechainOracle, RotamerMode, SidechainInput, SidechainOracle,
};
use fd_scoring::{profile_for, ScorerSiteType, ScoringProfileId};
use std::collections::BTreeSet;

const KT: f64 = 0.596;
const EPS: f64 = 1e-6;
const PROFILES: [&str; 2] = ["vina", "vinardo"];

fn site(id: usize, site_type: ScorerSiteType, x: f64, y: f64, z: f64) -> TypedSite {
    TypedSite {
        atom_index: id,
        site_type,
        position: Vec3::new(x, y, z),
    }
}

struct ResidueFixture {
    receptor: Vec<TypedSite>,
    mobile: Vec<usize>,
    bonds: Vec<(usize, usize)>,
    strain_pairs: Vec<(usize, usize)>,
    path: Vec<usize>,
    modes: Vec<RotamerMode>,
}

fn residue_fixture(residue: &str) -> ResidueFixture {
    use ScorerSiteType::*;
    macro_rules! table {
        ($name:literal) => {
            include_str!(concat!(
                "../../fd-chem/data/rotamers/richardson-top8000-7b0c33dd/",
                $name,
                ".csv"
            ))
        };
    }
    let (count, terminal, table) = match residue {
        "SER" => (1, ODA, table!("SER")),
        "ASP" => (2, OA, table!("ASP")),
        "LYS" => (4, ND, table!("LYS")),
        _ => unreachable!(),
    };
    let modes = table
        .lines()
        .skip(1)
        .map(|row| {
            let fields: Vec<_> = row.split(',').collect();
            RotamerMode {
                frequency: fields[3].parse().unwrap(),
                center_radians: (0..count)
                    .map(|k| fields[4 + 2 * k].parse::<f64>().unwrap().to_radians())
                    .collect(),
            }
        })
        .collect();
    let mut receptor = vec![
        site(0, ND, -0.6, 1.3, 0.1),
        site(1, CP, 0.0, 0.0, 0.0),
        site(2, CH, 1.53, 0.0, 0.0),
        site(3, CH, 2.04, 0.52, 1.32),
        site(4, CH, 3.52, 0.88, 1.33),
        site(5, CH, 3.97, 2.19, 1.98),
        site(6, ND, 5.23, 2.21, 2.71),
    ];
    receptor.truncate(3 + count);
    receptor.last_mut().unwrap().site_type = terminal;
    receptor[count + 1].site_type = CP;
    let path: Vec<_> = (0..receptor.len()).collect();
    let mut bonds: Vec<_> = path.windows(2).map(|w| (w[0], w[1])).collect();
    let mut attach = |parent, ty, x, y, z| {
        let idx = receptor.len();
        receptor.push(site(idx, ty, x, y, z));
        bonds.push((parent, idx));
        idx
    };
    if residue == "ASP" {
        attach(3, OA, 1.29, 0.83, 2.25);
    }
    let c = attach(1, CP, -0.59, -1.28, -0.55);
    attach(c, OA, -1.76, -1.50, -0.81);
    let depths: &[usize] = match residue {
        "SER" => &[1],
        "ASP" => &[1, 2, 2],
        "LYS" => &[1, 2, 3, 4],
        _ => unreachable!(),
    };
    let mut strain_pairs = Vec::new();
    for (i, depth) in (3..c).zip(depths) {
        for (j, fixed_depth) in [(0, 2), (1, 1), (2, 0), (c, 2), (c + 1, 3)] {
            if depth + fixed_depth > 3 {
                strain_pairs.push((i, j));
            }
        }
    }
    ResidueFixture {
        receptor,
        mobile: (3..c).collect(),
        bonds,
        strain_pairs,
        path,
        modes,
    }
}

fn ligand_fixture() -> (
    MolecularKinematics,
    Vec<JointLigandSite>,
    Vec<(usize, usize)>,
    SearchBox,
) {
    // Five-atom two-torsion ligand with 1-5 intramolecular pair (0, 4).
    let ref_coords = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.5, 0.0, 0.0),
        Vec3::new(2.2, 1.2, 0.0),
        Vec3::new(3.7, 1.2, 0.0),
        Vec3::new(4.4, 0.1, 0.8),
    ];
    let joints = vec![
        TorsionJoint {
            parent_atom: 1,
            child_atom: 2,
            moving_atoms: vec![3, 4],
        },
        TorsionJoint {
            parent_atom: 2,
            child_atom: 3,
            moving_atoms: vec![4],
        },
    ];
    let kin = MolecularKinematics::new(ref_coords, Vec3::ZERO, joints).unwrap();
    let sites = vec![
        JointLigandSite {
            atom_index: 0,
            site_type: ScorerSiteType::OA,
        },
        JointLigandSite {
            atom_index: 1,
            site_type: ScorerSiteType::CP,
        },
        JointLigandSite {
            atom_index: 2,
            site_type: ScorerSiteType::CH,
        },
        JointLigandSite {
            atom_index: 3,
            site_type: ScorerSiteType::CH,
        },
        JointLigandSite {
            atom_index: 4,
            site_type: ScorerSiteType::ND,
        },
    ];
    let intra = vec![(0, 4)];
    // Deliberately tight enough that at least one displaced atom exercises the box penalty.
    let search_box = SearchBox::new(Vec3::new(2.0, 1.0, 1.5), Vec3::new(3.0, 3.0, 3.0)).unwrap();
    (kin, sites, intra, search_box)
}

#[test]
fn joint_sidechain_rejects_multiple_valid_chis() {
    let (lig_kin, lig_sites, lig_intra, _) = ligand_fixture();
    for residue in ["ASP", "LYS"] {
        let res = residue_fixture(residue);
        let sidechain = SidechainOracle::new(
            "vina",
            SidechainInput {
                receptor: &res.receptor,
                mobile_atoms: &res.mobile,
                strain_pairs: &res.strain_pairs,
                bonds: &res.bonds,
                chi_path: &res.path,
                environment: &[],
            },
            &res.modes,
            KT,
        )
        .unwrap();
        assert_eq!(
            sidechain
                .evaluate(&res.modes[0].center_radians)
                .unwrap()
                .d_energy_d_chi
                .len(),
            res.path.len() - 3
        );
        assert_eq!(
            JointSidechainOracle::new(
                "vina",
                JointSidechainInput {
                    receptor: &res.receptor,
                    mobile_atoms: &res.mobile,
                    strain_pairs: &res.strain_pairs,
                    receptor_bonds: &res.bonds,
                    chi_path: &res.path,
                    ligand_kinematics: &lig_kin,
                    ligand_sites: &lig_sites,
                    ligand_intra_pairs: &lig_intra,
                    search_box: None,
                },
                &res.modes,
                KT,
            )
            .err(),
            Some(EvalError::InvalidInput(
                "joint sidechain optimization supports at most one chi"
            )),
            "{residue}"
        );
    }
}

#[test]
fn joint_ligand_intra_pairs_follow_reordered_site_indices() {
    let (lig_kin, lig_sites, lig_intra, _) = ligand_fixture();
    let mut reordered_sites = lig_sites.clone();
    reordered_sites.swap(1, 4);
    let res = residue_fixture("SER");
    let evaluate = |sites, pairs| {
        let oracle = JointSidechainOracle::new(
            "vina",
            JointSidechainInput {
                receptor: &res.receptor,
                mobile_atoms: &res.mobile,
                strain_pairs: &res.strain_pairs,
                receptor_bonds: &res.bonds,
                chi_path: &res.path,
                ligand_kinematics: &lig_kin,
                ligand_sites: sites,
                ligand_intra_pairs: pairs,
                search_box: None,
            },
            &res.modes,
            KT,
        )
        .unwrap();
        let mut pose = Pose::identity(2);
        pose.translation = Vec3::new(1.8, 1.6, 2.3);
        pose.torsions = vec![0.4, -0.65];
        oracle.evaluate(&pose, oracle.reference_chis()).unwrap()
    };
    let identity = evaluate(&lig_sites, &lig_intra);
    let reordered = evaluate(&reordered_sites, &[(0, 1)]);
    assert!(identity.energy.ligand_intra.abs() > 1e-6);
    assert!((identity.energy.ligand_intra - reordered.energy.ligand_intra).abs() <= 1e-12);
    for (expected, actual) in identity
        .d_energy_d_ligand_pose
        .iter()
        .zip(reordered.d_energy_d_ligand_pose)
    {
        assert!((expected - actual).abs() <= 1e-12);
    }
}

#[test]
fn joint_sidechain_chart_gradients_match_central_finite_differences_and_sidechain_parity() {
    let (lig_kin, lig_sites, lig_intra, search_box) = ligand_fixture();
    let res = residue_fixture("SER");
    for profile in PROFILES {
        let input = JointSidechainInput {
            receptor: &res.receptor,
            mobile_atoms: &res.mobile,
            strain_pairs: &res.strain_pairs,
            receptor_bonds: &res.bonds,
            chi_path: &res.path,
            ligand_kinematics: &lig_kin,
            ligand_sites: &lig_sites,
            ligand_intra_pairs: &lig_intra,
            search_box: Some(search_box),
        };
        let oracle = JointSidechainOracle::new(profile, input, &res.modes, KT).unwrap();
        let base_pose = Pose {
            translation: Vec3::new(1.8, 1.6, 2.3),
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.42, -0.31, 0.55))
                .unwrap(),
            torsions: vec![0.4, -0.65],
        };
        let base_chis: Vec<f64> = oracle
            .reference_chis()
            .iter()
            .enumerate()
            .map(|(k, &c)| c + 0.15 * (k as f64 + 1.0))
            .collect();
        let chart =
            JointSidechainChart::new(&oracle, base_pose.clone(), base_chis.clone()).unwrap();
        // Evaluate strictly away from the chart origin (nonzero phi, eta, chi).
        let mut point = vec![0.0; chart.dimension()];
        point[0] = 0.08;
        point[1] = -0.05;
        point[2] = 0.06;
        point[3] = 0.35;
        point[4] = -0.25;
        point[5] = 0.18;
        point[6] = -0.12;
        point[7] = 0.09;
        for k in 0..oracle.chi_count() {
            point[8 + k] = 0.07 * ((k % 2) as f64 * 2.0 - 1.0);
        }

        let mut analytic = vec![0.0; chart.dimension()];
        let _val = chart.evaluate(&point, &mut analytic).unwrap();

        let mut scratch = vec![0.0; chart.dimension()];
        for i in 0..chart.dimension() {
            let mut plus = point.clone();
            plus[i] += EPS;
            let mut minus = point.clone();
            minus[i] -= EPS;
            let ep = chart.evaluate(&plus, &mut scratch).unwrap();
            let em = chart.evaluate(&minus, &mut scratch).unwrap();
            let fd = (ep - em) / (2.0 * EPS);
            let diff = (analytic[i] - fd).abs();
            assert!(
                diff <= 1e-5,
                "SER/{profile} dof={i}: analytic={} fd={fd} diff={diff}",
                analytic[i]
            );
        }

        // Parity check vs standalone SidechainOracle at the decoded state.
        let (decoded_pose, decoded_chis) = chart.decode(&point).unwrap();
        let joint_eval = oracle.evaluate(&decoded_pose, &decoded_chis).unwrap();
        let env: Vec<TypedSite> = lig_sites
            .iter()
            .map(|s| {
                site(
                    10_000 + s.atom_index,
                    s.site_type,
                    joint_eval.ligand_coords[s.atom_index].x,
                    joint_eval.ligand_coords[s.atom_index].y,
                    joint_eval.ligand_coords[s.atom_index].z,
                )
            })
            .collect();
        let sc_only = SidechainOracle::new(
            profile,
            SidechainInput {
                receptor: &res.receptor,
                mobile_atoms: &res.mobile,
                strain_pairs: &res.strain_pairs,
                bonds: &res.bonds,
                chi_path: &res.path,
                environment: &env,
            },
            &res.modes,
            KT,
        )
        .unwrap();
        let sc_eval = sc_only.evaluate(&decoded_chis).unwrap();
        assert!(
            (joint_eval.energy.ligand_mobile_inter - sc_eval.energy.interaction).abs() <= 1e-12
        );
        assert!((joint_eval.energy.sidechain_strain - sc_eval.energy.strain).abs() <= 1e-12);
        assert!(
            (joint_eval.energy.sidechain_rotamer_prior - sc_eval.energy.rotamer_prior).abs()
                <= 1e-12
        );
    }
}

#[test]
fn joint_sidechain_validation_rejects_invalid_indices_pairs_and_dimensions() {
    let res = residue_fixture("SER");
    let (lig_kin, lig_sites, lig_intra, _) = ligand_fixture();

    let mut bad_site = lig_sites.clone();
    bad_site[0].atom_index = 99;
    assert_eq!(
        JointSidechainOracle::new(
            "vina",
            JointSidechainInput {
                receptor: &res.receptor,
                mobile_atoms: &res.mobile,
                strain_pairs: &res.strain_pairs,
                receptor_bonds: &res.bonds,
                chi_path: &res.path,
                ligand_kinematics: &lig_kin,
                ligand_sites: &bad_site,
                ligand_intra_pairs: &lig_intra,
                search_box: None,
            },
            &res.modes,
            KT,
        )
        .err()
        .unwrap(),
        EvalError::InvalidInput("joint sidechain ligand site index out of range")
    );

    assert_eq!(
        JointSidechainOracle::new(
            "vina",
            JointSidechainInput {
                receptor: &res.receptor,
                mobile_atoms: &res.mobile,
                strain_pairs: &res.strain_pairs,
                receptor_bonds: &res.bonds,
                chi_path: &res.path,
                ligand_kinematics: &lig_kin,
                ligand_sites: &lig_sites,
                ligand_intra_pairs: &[(0, 0)],
                search_box: None,
            },
            &res.modes,
            KT,
        )
        .err()
        .unwrap(),
        EvalError::InvalidInput("invalid or duplicate joint sidechain ligand intra pair")
    );

    let oracle = JointSidechainOracle::new(
        "vina",
        JointSidechainInput {
            receptor: &res.receptor,
            mobile_atoms: &res.mobile,
            strain_pairs: &res.strain_pairs,
            receptor_bonds: &res.bonds,
            chi_path: &res.path,
            ligand_kinematics: &lig_kin,
            ligand_sites: &lig_sites,
            ligand_intra_pairs: &lig_intra,
            search_box: None,
        },
        &res.modes,
        KT,
    )
    .unwrap();
    assert!(oracle.evaluate(&Pose::identity(0), &[0.0]).is_err());
    assert!(oracle.evaluate(&Pose::identity(2), &[0.0, 0.0]).is_err());
}

// ---- Two independent single-chi groups -----------------------------------

struct TwoResidues {
    receptor: Vec<TypedSite>,
    bonds: Vec<(usize, usize)>,
    mobile: [Vec<usize>; 2],
    path: [Vec<usize>; 2],
    strain: [Vec<(usize, usize)>; 2],
    modes: [Vec<RotamerMode>; 2],
}

/// Bonded graph distance; `usize::MAX` when unreachable.
fn graph_distance(count: usize, bonds: &[(usize, usize)], from: usize, to: usize) -> usize {
    let mut dist = vec![usize::MAX; count];
    dist[from] = 0;
    let mut queue = std::collections::VecDeque::from([from]);
    while let Some(i) = queue.pop_front() {
        for &(a, b) in bonds {
            for (x, y) in [(a, b), (b, a)] {
                if x == i && dist[y] == usize::MAX {
                    dist[y] = dist[i] + 1;
                    queue.push_back(y);
                }
            }
        }
    }
    dist[to]
}

/// Single-chi view of a fixture: chi_path N,CA,CB,X with every atom beyond CB mobile.
fn single_chi(residue: &str) -> ResidueFixture {
    let mut res = residue_fixture(residue);
    res.path.truncate(4);
    for mode in &mut res.modes {
        mode.center_radians.truncate(1);
    }
    res
}

fn two_residues(first: &str, second: &str) -> TwoResidues {
    let (a, b) = (single_chi(first), single_chi(second));
    let offset = a.receptor.len();
    // Proper 180° rotation about z plus a shift puts the mobile atoms of both
    // groups within interaction range of each other and of the ligand.
    let shift = Vec3::new(7.5, 3.2, 1.4);
    let mut receptor = a.receptor.clone();
    receptor.extend(b.receptor.iter().map(|s| TypedSite {
        atom_index: 100 + s.atom_index,
        site_type: s.site_type,
        position: Vec3::new(-s.position.x, -s.position.y, s.position.z) + shift,
    }));
    let mut bonds = a.bonds.clone();
    bonds.extend(b.bonds.iter().map(|&(x, y)| (x + offset, y + offset)));
    let mobile = [
        a.mobile.clone(),
        b.mobile.iter().map(|i| i + offset).collect::<Vec<_>>(),
    ];
    let path = [
        a.path.clone(),
        b.path.iter().map(|i| i + offset).collect::<Vec<_>>(),
    ];
    let all_mobile: BTreeSet<usize> = mobile.iter().flatten().copied().collect();
    let strain = [0, 1].map(|g| {
        let mut pairs = Vec::new();
        for &m in &mobile[g] {
            for f in (0..receptor.len()).filter(|f| !all_mobile.contains(f)) {
                if graph_distance(receptor.len(), &bonds, m, f) > 3 {
                    pairs.push((m, f));
                }
            }
        }
        pairs
    });
    TwoResidues {
        receptor,
        bonds,
        mobile,
        path,
        strain,
        modes: [a.modes, b.modes],
    }
}

fn groups(t: &TwoResidues) -> [JointSidechainGroup<'_>; 2] {
    [0, 1].map(|g| JointSidechainGroup {
        mobile_atoms: &t.mobile[g],
        strain_pairs: &t.strain[g],
        chi_path: &t.path[g],
        modes: &t.modes[g],
    })
}

type LigandFixture = (
    MolecularKinematics,
    Vec<JointLigandSite>,
    Vec<(usize, usize)>,
    SearchBox,
);

fn two_group_oracle<'a>(
    profile: &str,
    t: &'a TwoResidues,
    groups: &'a [JointSidechainGroup<'a>],
    lig: &'a LigandFixture,
    search_box: Option<SearchBox>,
) -> Result<JointSidechainOracle<'a>, EvalError> {
    JointSidechainOracle::new_groups(
        profile,
        JointSidechainGroupsInput {
            receptor: &t.receptor,
            receptor_bonds: &t.bonds,
            groups,
            ligand_kinematics: &lig.0,
            ligand_sites: &lig.1,
            ligand_intra_pairs: &lig.2,
            search_box,
        },
        KT,
    )
}

fn base_pose() -> Pose {
    Pose {
        translation: Vec3::new(1.8, 1.6, 2.3),
        orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.42, -0.31, 0.55)).unwrap(),
        torsions: vec![0.4, -0.65],
    }
}

fn dihedral(x: &[Vec3], q: &[usize]) -> f64 {
    let (b0, b1, b2) = (x[q[1]] - x[q[0]], x[q[2]] - x[q[1]], x[q[3]] - x[q[2]]);
    let (n1, n2) = (b0.cross(b1), b1.cross(b2));
    let m = n1.cross(b1.try_normalize(1e-9).unwrap());
    (-m.dot(n2)).atan2(n1.dot(n2)).abs() * (n1.cross(n2).dot(b1)).signum()
}

/// Cross-group strain from the actual receptor coordinates, using the profile
/// pair kernel and the full bond graph.
fn cross_energy(profile: &str, t: &TwoResidues, coords: &[Vec3]) -> (f64, usize) {
    let profile = profile_for(if profile == "vina" {
        ScoringProfileId::Vina
    } else {
        ScoringProfileId::Vinardo
    });
    let (mut energy, mut count) = (0.0, 0);
    for &a in &t.mobile[0] {
        for &b in &t.mobile[1] {
            if graph_distance(t.receptor.len(), &t.bonds, a, b) <= 3 {
                continue;
            }
            let pair = |i: usize| TypedSite {
                position: coords[i],
                ..t.receptor[i]
            };
            energy += profile.evaluate_pair(&pair(a), &pair(b)).unwrap().energy;
            count += 1;
        }
    }
    (energy, count)
}

#[test]
fn two_group_energy_terms_match_independent_reconstruction() {
    let lig = ligand_fixture();
    for (first, second) in [("SER", "SER"), ("ASP", "SER"), ("ASP", "ASP")] {
        let t = two_residues(first, second);
        let g = groups(&t);
        for profile_name in PROFILES {
            let oracle = two_group_oracle(profile_name, &t, &g, &lig, Some(lig.3)).unwrap();
            assert_eq!(oracle.chi_count(), 2);
            assert_eq!(oracle.total_dof(), 10);
            let chis: Vec<f64> = oracle
                .reference_chis()
                .iter()
                .zip([0.7, -0.9])
                .map(|(c, d)| c + d)
                .collect();
            let eval = oracle.evaluate(&base_pose(), &chis).unwrap();
            let profile = profile_for(if profile_name == "vina" {
                ScoringProfileId::Vina
            } else {
                ScoringProfileId::Vinardo
            });

            let all_mobile: BTreeSet<usize> = t.mobile.iter().flatten().copied().collect();
            let rec = |i: usize| TypedSite {
                position: eval.receptor_coords[i],
                ..t.receptor[i]
            };
            let lsite = |s: &JointLigandSite| TypedSite {
                atom_index: 10_000 + s.atom_index,
                site_type: s.site_type,
                position: eval.ligand_coords[s.atom_index],
            };
            let (mut fixed, mut mobile, mut intra, mut boxed, mut strain) =
                (0.0, 0.0, 0.0, 0.0, 0.0);
            for s in &lig.1 {
                for i in 0..t.receptor.len() {
                    let e = profile.evaluate_pair(&lsite(s), &rec(i)).unwrap().energy;
                    if all_mobile.contains(&i) {
                        mobile += e;
                    } else {
                        fixed += e;
                    }
                }
                boxed += lig.3.penalty(eval.ligand_coords[s.atom_index]).0;
            }
            for &(a, b) in &lig.2 {
                intra += profile
                    .evaluate_pair(&lsite(&lig.1[a]), &lsite(&lig.1[b]))
                    .unwrap()
                    .energy;
            }
            for pairs in &t.strain {
                for &(m, f) in pairs {
                    strain += profile.evaluate_pair(&rec(m), &rec(f)).unwrap().energy;
                }
            }
            let (cross, count) = cross_energy(profile_name, &t, &eval.receptor_coords);
            // Mobile-atom products, each exactly once; no same-group pair.
            assert_eq!(count, t.mobile[0].len() * t.mobile[1].len());
            assert!(cross.abs() > 1e-3, "{first}/{second}/{profile_name}");
            strain += cross;
            let mut prior = 0.0;
            for g in 0..2 {
                let single = SidechainOracle::new(
                    profile_name,
                    SidechainInput {
                        receptor: &t.receptor,
                        mobile_atoms: &t.mobile[g],
                        strain_pairs: &t.strain[g],
                        bonds: &t.bonds,
                        chi_path: &t.path[g],
                        environment: &[],
                    },
                    &t.modes[g],
                    KT,
                )
                .unwrap();
                prior += single.evaluate(&chis[g..=g]).unwrap().energy.rotamer_prior;
            }
            let e = eval.energy;
            for (name, got, want) in [
                ("fixed", e.ligand_fixed_inter, fixed),
                ("mobile", e.ligand_mobile_inter, mobile),
                ("intra", e.ligand_intra, intra),
                ("box", e.ligand_box_penalty, boxed),
                ("strain", e.sidechain_strain, strain),
                ("prior", e.sidechain_rotamer_prior, prior),
            ] {
                assert!(
                    (got - want).abs() <= 1e-12,
                    "{first}/{second}/{profile_name} {name}: {got} vs {want}"
                );
            }
            assert!(boxed > 0.0 && intra.abs() > 1e-6 && prior > 0.0);
            assert!((e.total - (fixed + mobile + intra + boxed + strain + prior)).abs() <= 1e-12);

            // Both groups move the actual coordinates; every other site is bit-identical.
            for i in 0..t.receptor.len() {
                let (a, b) = (t.receptor[i].position, eval.receptor_coords[i]);
                if all_mobile.contains(&i) {
                    assert!((a - b).norm_sq().sqrt() > 1e-3, "mobile atom {i} unmoved");
                } else {
                    assert_eq!(
                        [a.x.to_bits(), a.y.to_bits(), a.z.to_bits()],
                        [b.x.to_bits(), b.y.to_bits(), b.z.to_bits()],
                        "fixed atom {i}"
                    );
                }
            }
            for (g, &want) in chis.iter().enumerate() {
                let got = dihedral(&eval.receptor_coords, &t.path[g]);
                let d = (got - want + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI)
                    - std::f64::consts::PI;
                assert!(d.abs() <= 1e-9, "{first}/{second} chi {g}: {got} vs {want}");
            }

            // The cross-group pair depends on both chis (so both endpoints carry derivatives).
            for g in 0..2 {
                let mut moved = chis.clone();
                moved[g] += 0.05;
                let other = oracle.evaluate(&base_pose(), &moved).unwrap();
                let (shifted, _) = cross_energy(profile_name, &t, &other.receptor_coords);
                assert!((shifted - cross).abs() > 1e-5, "chi {g} leaves cross pair");
            }
        }
    }
}

#[test]
fn two_group_chart_gradients_match_central_finite_differences() {
    let lig = ligand_fixture();
    for (first, second) in [("SER", "SER"), ("ASP", "SER"), ("ASP", "ASP")] {
        let t = two_residues(first, second);
        let g = groups(&t);
        for profile in PROFILES {
            let oracle = two_group_oracle(profile, &t, &g, &lig, Some(lig.3)).unwrap();
            let base_chis: Vec<f64> = oracle
                .reference_chis()
                .iter()
                .enumerate()
                .map(|(k, &c)| c + 0.15 * (k as f64 + 1.0))
                .collect();
            let chart = JointSidechainChart::new(&oracle, base_pose(), base_chis).unwrap();
            assert_eq!(chart.dimension(), 10);
            let mut point = vec![0.0; chart.dimension()];
            point[..8].copy_from_slice(&[0.08, -0.05, 0.06, 0.35, -0.25, 0.18, -0.12, 0.09]);
            point[8] = 0.07;
            point[9] = -0.11;
            let mut analytic = vec![0.0; chart.dimension()];
            chart.evaluate(&point, &mut analytic).unwrap();
            let mut scratch = vec![0.0; chart.dimension()];
            for i in 0..chart.dimension() {
                let (mut plus, mut minus) = (point.clone(), point.clone());
                plus[i] += EPS;
                minus[i] -= EPS;
                let fd = (chart.evaluate(&plus, &mut scratch).unwrap()
                    - chart.evaluate(&minus, &mut scratch).unwrap())
                    / (2.0 * EPS);
                assert!(
                    (analytic[i] - fd).abs() <= 1e-5,
                    "{first}/{second}/{profile} dof={i}: analytic={} fd={fd}",
                    analytic[i]
                );
            }
            assert!(analytic[8].abs() > 1e-6 && analytic[9].abs() > 1e-6);
        }
    }
}

#[test]
fn two_group_validation_rejects_invalid_groups() {
    let lig = ligand_fixture();
    let t = two_residues("SER", "SER");
    let g = groups(&t);
    let invalid = |t: &TwoResidues, g: &[JointSidechainGroup<'_>]| match two_group_oracle(
        "vina", t, g, &lig, None,
    ) {
        Err(EvalError::InvalidInput(msg)) => msg,
        other => panic!("expected InvalidInput, got {:?}", other.err()),
    };
    assert!(two_group_oracle("vina", &t, &g, &lig, None).is_ok());
    assert_eq!(
        invalid(&t, &g[..1]),
        "joint sidechain groups require exactly two side chains"
    );
    let three = [g[0], g[1], g[0]];
    assert_eq!(
        invalid(&t, &three),
        "joint sidechain groups require exactly two side chains"
    );
    // The same residue twice: identical mobile atoms.
    assert_eq!(
        invalid(&t, &[g[0], g[0]]),
        "joint sidechain groups overlap in mobile atoms or anchors"
    );
    // Aliased and out-of-range mobile atoms fail the graph-cut check.
    let alias = [g[0].mobile_atoms[0], g[0].mobile_atoms[0]];
    let aliased = JointSidechainGroup {
        mobile_atoms: &alias,
        ..g[0]
    };
    assert!(invalid(&t, &[aliased, g[1]]).contains("chi subtree"));
    let out_of_range = JointSidechainGroup {
        mobile_atoms: &[99],
        ..g[1]
    };
    assert!(invalid(&t, &[g[0], out_of_range]).contains("chi subtree"));
    let bad_path = JointSidechainGroup {
        chi_path: &[0, 1, 2, 99],
        ..g[1]
    };
    assert_eq!(
        invalid(&t, &[g[0], bad_path]),
        "invalid bonded sidechain chi path"
    );
    // A strain partner that moves with the other group is neither fixed nor constant.
    let mut partner = t.strain[1].clone();
    partner.push((t.mobile[1][0], t.mobile[0][0]));
    let bad_partner = JointSidechainGroup {
        strain_pairs: &partner,
        ..g[1]
    };
    assert_eq!(
        invalid(&t, &[g[0], bad_partner]),
        "joint sidechain strain partner is mobile in the other group"
    );
    let mut duplicate = t.strain[0].clone();
    duplicate.push(duplicate[0]);
    let bad_duplicate = JointSidechainGroup {
        strain_pairs: &duplicate,
        ..g[0]
    };
    assert_eq!(
        invalid(&t, &[bad_duplicate, g[1]]),
        "invalid or duplicate mobile–fixed strain pair"
    );
    // A bond from one group's mobile atom into the other residue cannot be
    // represented by independent chi charts.
    let mut linked = two_residues("SER", "SER");
    linked.bonds.push((linked.mobile[0][0], linked.path[1][2]));
    let linked_groups = groups(&linked);
    assert!(invalid(&linked, &linked_groups).contains("chi subtree"));
    // Multi-chi groups are outside the first qualified domain.
    let mut multi = two_residues("SER", "SER");
    let asp = residue_fixture("ASP");
    multi.receptor = asp.receptor.clone();
    multi.bonds = asp.bonds.clone();
    multi.mobile = [asp.mobile.clone(), asp.mobile.clone()];
    multi.path = [asp.path.clone(), asp.path.clone()];
    multi.strain = [asp.strain_pairs.clone(), asp.strain_pairs.clone()];
    multi.modes = [asp.modes.clone(), asp.modes.clone()];
    let multi_groups = groups(&multi);
    assert_eq!(
        invalid(&multi, &multi_groups),
        "joint sidechain groups support exactly one chi each"
    );
    // Non-finite receptor input.
    let mut nan = two_residues("SER", "SER");
    nan.receptor[0].position = Vec3::new(f64::NAN, 0.0, 0.0);
    let nan_groups = groups(&nan);
    assert!(matches!(
        two_group_oracle("vina", &nan, &nan_groups, &lig, None).err(),
        Some(EvalError::NonFinite(_))
    ));
}

#[test]
fn two_group_dimension_errors_are_reported() {
    let lig = ligand_fixture();
    let t = two_residues("SER", "SER");
    let g = groups(&t);
    let oracle = two_group_oracle("vina", &t, &g, &lig, None).unwrap();
    for chis in [&[0.0][..], &[0.0, 0.0, 0.0][..]] {
        assert_eq!(
            oracle.evaluate(&base_pose(), chis).err(),
            Some(EvalError::Dimension {
                expected: 2,
                actual: chis.len()
            })
        );
    }
    assert!(JointSidechainChart::new(&oracle, base_pose(), vec![0.0]).is_err());
}
