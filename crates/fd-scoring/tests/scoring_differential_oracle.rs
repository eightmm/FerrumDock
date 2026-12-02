#![forbid(unsafe_code)]

use fd_core::{MolecularKinematics, Pose, TorsionJoint, Vec3};
use fd_scoring::oracle::{
    compare_grid_vs_direct_poses, compare_pair_decomposition, compare_system_decomposition,
    derive_expected_xs_type, verify_atom_typing_snapshots, verify_cartesian_gradient_fd,
    verify_fixed_chart_gradient_fd, verify_grid_and_cutoff, verify_intra_exclusions,
    verify_pose_gradient_fd, DeclaredAtom, DeclaredBond, ErrorDistribution, NonsmoothReason,
    OracleAdLabel, PairInteractionKind,
};
use fd_scoring::{
    report_score, FixedChartObjective, MolecularSystem, ReceptorGrid, ReportingMode,
    ScorerSiteType, ScoringProfileId, SearchBox, TorsionAccounting, VinaPairScorer, XsSiteTemplate,
    VINA_ROTATIONAL_WEIGHT,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::str::FromStr;

struct FixtureComplex {
    receptor_sha256: String,
    receptor_atoms: Vec<DeclaredAtom>,
    receptor_bonds: Vec<DeclaredBond>,
    ligand_atoms: Vec<DeclaredAtom>,
    ligand_bonds: Vec<DeclaredBond>,
    ligand_effective_torsions: f64,
    ligand_active_torsions: usize,
    ligand_torsdof: usize,
    vina_ref_total: f64,
    vina_ref_inter: f64,
    vina_ref_intra: f64,
    system: MolecularSystem,
}

fn fixture_dir(id: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes")
        .join(id)
}

fn json_numbers(json: &str, key: &str) -> Vec<f64> {
    let tail = json
        .split_once(&format!("\"{key}\":"))
        .unwrap_or_else(|| panic!("missing json key {key}"))
        .1
        .trim_start();
    let body = match tail.strip_prefix('[') {
        Some(list) => list.split_once(']').expect(key).0,
        None => tail.split([',', '\n', '}']).next().expect(key),
    };
    body.split(',')
        .map(|s| {
            s.trim()
                .parse::<f64>()
                .unwrap_or_else(|_| panic!("{key}: {s:?}"))
        })
        .collect()
}

fn parse_pdbqt_atom(line: &str) -> (u32, Vec3, OracleAdLabel) {
    let serial: u32 = line[6..11].trim().parse().expect("atom serial");
    let x: f64 = line[30..38].trim().parse().expect("x");
    let y: f64 = line[38..46].trim().parse().expect("y");
    let z: f64 = line[46..54].trim().parse().expect("z");
    let label = OracleAdLabel::from_str(line[77..].trim()).expect("ad4 label");
    (serial, Vec3::new(x, y, z), label)
}

fn parse_fdmol_bonds(
    fdmol_text: &str,
    serial_to_index: &BTreeMap<u32, usize>,
) -> (String, Vec<DeclaredBond>) {
    let mut sha = String::new();
    let mut bonds = Vec::new();
    for line in fdmol_text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_ascii_whitespace().collect();
        match parts.as_slice() {
            ["input_sha256", hash] => sha = (*hash).to_owned(),
            ["bond", a, b, _order, _arom, rot] => {
                let sa: u32 = a.parse().expect("bond serial a");
                let sb: u32 = b.parse().expect("bond serial b");
                let rotatable = match *rot {
                    "rotatable=true" => true,
                    "rotatable=false" => false,
                    other => panic!("unexpected rotatable flag: {other}"),
                };
                bonds.push(DeclaredBond {
                    atom_a: serial_to_index[&sa],
                    atom_b: serial_to_index[&sb],
                    rotatable,
                });
            }
            _ => {}
        }
    }
    (sha, bonds)
}

fn assign_templates(
    profile: ScoringProfileId,
    atoms: &[DeclaredAtom],
    bonds: &[DeclaredBond],
) -> Vec<XsSiteTemplate> {
    let mut adj = vec![Vec::new(); atoms.len()];
    for b in bonds {
        adj[b.atom_a].push(atoms[b.atom_b].ad_label);
        adj[b.atom_b].push(atoms[b.atom_a].ad_label);
    }
    atoms
        .iter()
        .enumerate()
        .filter_map(|(idx, atom)| {
            let xs = derive_expected_xs_type(atom.ad_label, &adj[idx])?;
            let id = ScorerSiteType::ALL
                .iter()
                .position(|&t| t == xs)
                .expect("xs id") as u8;
            Some(XsSiteTemplate::from_type_id_with_profile(atom.atom_index, id, profile).unwrap())
        })
        .collect()
}

fn compute_effective_torsions(atoms: &[DeclaredAtom], bonds: &[DeclaredBond]) -> f64 {
    let is_heavy = |idx: usize| !atoms[idx].ad_label.is_hydrogen();
    let mut heavy_adj = vec![Vec::new(); atoms.len()];
    let mut rot_edges = BTreeSet::new();
    for b in bonds {
        if is_heavy(b.atom_a) && is_heavy(b.atom_b) {
            heavy_adj[b.atom_a].push(b.atom_b);
            heavy_adj[b.atom_b].push(b.atom_a);
            if b.rotatable {
                rot_edges.insert((b.atom_a.min(b.atom_b), b.atom_a.max(b.atom_b)));
            }
        }
    }
    let rotors: usize = (0..atoms.len())
        .filter(|&i| is_heavy(i))
        .map(|i| {
            heavy_adj[i]
                .iter()
                .filter(|&&j| rot_edges.contains(&(i.min(j), i.max(j))) && heavy_adj[j].len() > 1)
                .count()
        })
        .sum();
    0.5 * rotors as f64
}

fn compute_intra_pairs(
    atoms: &[DeclaredAtom],
    bonds: &[DeclaredBond],
    sites: &[XsSiteTemplate],
    joints: &[TorsionJoint],
) -> Vec<(usize, usize)> {
    let n = atoms.len();
    let mut adj = vec![Vec::new(); n];
    for b in bonds {
        adj[b.atom_a].push((b.atom_b, b.rotatable));
        adj[b.atom_b].push((b.atom_a, b.rotatable));
    }
    let mut dist = vec![vec![usize::MAX; n]; n];
    for (s, row) in dist.iter_mut().enumerate() {
        let mut q = VecDeque::from([s]);
        row[s] = 0;
        while let Some(u) = q.pop_front() {
            for &(v, _) in &adj[u] {
                if row[v] == usize::MAX {
                    row[v] = row[u] + 1;
                    q.push_back(v);
                }
            }
        }
    }
    let mut frag = vec![usize::MAX; n];
    let mut f_id = 0;
    for s in 0..n {
        if frag[s] == usize::MAX {
            let mut st = vec![s];
            frag[s] = f_id;
            while let Some(u) = st.pop() {
                for &(v, rot) in &adj[u] {
                    if !rot && frag[v] == usize::MAX {
                        frag[v] = f_id;
                        st.push(v);
                    }
                }
            }
            f_id += 1;
        }
    }

    let mut pairs = Vec::new();
    for (a, site_a) in sites.iter().enumerate() {
        let ia = site_a.atom_index;
        for (b, site_b) in sites.iter().enumerate().skip(a + 1) {
            let ib = site_b.atom_index;
            let movable = joints.iter().any(|j| {
                let ma = j.moving_atoms.contains(&ia);
                let mb = j.moving_atoms.contains(&ib);
                let on_a = ia == j.parent_atom || ia == j.child_atom;
                let on_b = ib == j.parent_atom || ib == j.child_atom;
                ma != mb && !on_a && !on_b
            });
            if dist[ia][ib] > 3 && frag[ia] != frag[ib] && movable {
                pairs.push((a, b));
            }
        }
    }
    pairs
}

fn load_complex(id: &str, profile: ScoringProfileId) -> FixtureComplex {
    let dir = fixture_dir(id);
    let rec_pdbqt = fs::read_to_string(dir.join("receptor.pdbqt")).expect("receptor.pdbqt");
    let rec_fdmol = fs::read_to_string(dir.join("receptor.fdmol")).expect("receptor.fdmol");
    let lig_pdbqt = fs::read_to_string(dir.join("ligand.pdbqt")).expect("ligand.pdbqt");
    let lig_fdmol = fs::read_to_string(dir.join("ligand.fdmol")).expect("ligand.fdmol");
    let box_json = fs::read_to_string(dir.join("box.json")).expect("box.json");
    let ref_json =
        fs::read_to_string(dir.join("vina_reference.json")).expect("vina_reference.json");

    let mut rec_serial_to_idx = BTreeMap::new();
    let mut receptor_atoms = Vec::new();
    let mut rec_coords = Vec::new();
    for line in rec_pdbqt.lines() {
        if line.starts_with("ATOM") || line.starts_with("HETATM") {
            let (serial, pos, ad_label) = parse_pdbqt_atom(line);
            let atom_index = receptor_atoms.len();
            rec_serial_to_idx.insert(serial, atom_index);
            receptor_atoms.push(DeclaredAtom {
                atom_index,
                ad_label,
            });
            rec_coords.push(pos);
        }
    }
    let (receptor_sha256, receptor_bonds) = parse_fdmol_bonds(&rec_fdmol, &rec_serial_to_idx);
    let receptor_sites = assign_templates(profile, &receptor_atoms, &receptor_bonds)
        .into_iter()
        .map(|tmpl| (rec_coords[tmpl.atom_index], tmpl))
        .collect();

    let mut lig_serial_to_idx = BTreeMap::new();
    let mut ligand_atoms = Vec::new();
    let mut lig_coords = Vec::new();
    let mut root_heavy_coords = Vec::new();
    let mut in_root = false;
    let mut open_branches: Vec<(u32, u32, usize)> = Vec::new();
    let mut joints: Vec<TorsionJoint> = Vec::new();
    let mut torsdof = 0_usize;

    for line in lig_pdbqt.lines() {
        let trimmed = line.trim();
        if trimmed == "ROOT" {
            in_root = true;
        } else if trimmed == "ENDROOT" {
            in_root = false;
        } else if let Some(rest) = trimmed.strip_prefix("BRANCH") {
            let nums: Vec<u32> = rest
                .split_ascii_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            let j_idx = joints.len();
            joints.push(TorsionJoint {
                parent_atom: lig_serial_to_idx[&nums[0]],
                child_atom: usize::MAX,
                moving_atoms: Vec::new(),
            });
            open_branches.push((nums[0], nums[1], j_idx));
        } else if trimmed.starts_with("ENDBRANCH") {
            open_branches.pop().expect("balanced ENDBRANCH");
        } else if let Some(rest) = trimmed.strip_prefix("TORSDOF") {
            torsdof = rest.trim().parse().expect("TORSDOF");
        } else if line.starts_with("ATOM") || line.starts_with("HETATM") {
            let (serial, pos, ad_label) = parse_pdbqt_atom(line);
            let atom_index = ligand_atoms.len();
            lig_serial_to_idx.insert(serial, atom_index);
            ligand_atoms.push(DeclaredAtom {
                atom_index,
                ad_label,
            });
            lig_coords.push(pos);
            if in_root && !ad_label.is_hydrogen() {
                root_heavy_coords.push(pos);
            }
            for &(_, child_serial, j_idx) in &open_branches {
                if serial == child_serial {
                    joints[j_idx].child_atom = atom_index;
                }
                joints[j_idx].moving_atoms.push(atom_index);
            }
        }
    }

    let (_, ligand_bonds) = parse_fdmol_bonds(&lig_fdmol, &lig_serial_to_idx);
    let ligand_sites = assign_templates(profile, &ligand_atoms, &ligand_bonds);
    let intra_pairs = compute_intra_pairs(&ligand_atoms, &ligand_bonds, &ligand_sites, &joints);
    let pivot = root_heavy_coords.iter().fold(Vec3::ZERO, |acc, &p| acc + p)
        * (1.0 / root_heavy_coords.len() as f64);
    let active_torsions = joints.len();
    let kinematics = MolecularKinematics::new(lig_coords, pivot, joints).expect("kinematics");
    let effective_torsions = compute_effective_torsions(&ligand_atoms, &ligand_bonds);

    let center = json_numbers(&box_json, "center");
    let size = json_numbers(&box_json, "size");
    let search_box = SearchBox::new(
        Vec3::new(center[0], center[1], center[2]),
        Vec3::new(size[0], size[1], size[2]),
    )
    .expect("search box");

    let vina_scores = json_numbers(&ref_json, "score_only");
    let system = MolecularSystem {
        receptor_sites,
        ligand_sites,
        intra_pairs,
        kinematics,
        scorer: VinaPairScorer::for_profile(profile),
        search_box,
    };
    system.validate().expect("validated system");

    FixtureComplex {
        receptor_sha256,
        receptor_atoms,
        receptor_bonds,
        ligand_atoms,
        ligand_bonds,
        ligand_effective_torsions: effective_torsions,
        ligand_active_torsions: active_torsions,
        ligand_torsdof: torsdof,
        vina_ref_total: vina_scores[0],
        vina_ref_inter: vina_scores[1],
        vina_ref_intra: vina_scores[5],
        system,
    }
}

fn assert_error_dist_invariants(dist: ErrorDistribution, label: &str) {
    assert!(dist.count > 0, "{label}: empty ErrorDistribution");
    assert!(dist.worst_index.is_some(), "{label}: missing worst_index");
    assert!(
        dist.worst_index.unwrap() < dist.count,
        "{label}: worst_index out of range"
    );
    assert!(
        dist.max_abs_err >= 0.0 && dist.max_abs_err.is_finite(),
        "{label}"
    );
    assert!(
        dist.rmse >= 0.0 && dist.rmse <= dist.max_abs_err + 1e-15,
        "{label}"
    );
    assert!(
        dist.p95_abs_err >= 0.0 && dist.p95_abs_err <= dist.max_abs_err + 1e-15,
        "{label}"
    );
}

#[test]
fn real_complex_atom_typing_and_intra_exclusions_3ptb_and_1stp() {
    let expected_counts = [("3ptb", 2010, 12, 9, 1, 6), ("1stp", 2224, 19, 16, 6, 55)];
    for &(id, rec_n, lig_n, lig_xs, torsions, expected_intra) in &expected_counts {
        for profile in [ScoringProfileId::Vina, ScoringProfileId::Vinardo] {
            let fx = load_complex(id, profile);
            assert_eq!(fx.receptor_atoms.len(), rec_n);
            assert_eq!(fx.ligand_atoms.len(), lig_n);
            assert_eq!(fx.system.ligand_sites.len(), lig_xs);
            assert_eq!(fx.ligand_active_torsions, torsions);

            let rec_templates: Vec<XsSiteTemplate> =
                fx.system.receptor_sites.iter().map(|&(_, t)| t).collect();
            let rec_report = verify_atom_typing_snapshots(
                profile,
                &fx.receptor_atoms,
                &fx.receptor_bonds,
                &rec_templates,
            )
            .unwrap();
            assert!(rec_report.passed, "{id} {profile:?} receptor typing failed");
            assert_eq!(rec_report.mismatch_count, 0);

            let lig_report = verify_atom_typing_snapshots(
                profile,
                &fx.ligand_atoms,
                &fx.ligand_bonds,
                &fx.system.ligand_sites,
            )
            .unwrap();
            assert!(lig_report.passed, "{id} {profile:?} ligand typing failed");
            assert_eq!(lig_report.expected_active_sites, lig_xs);
            assert_eq!(lig_report.hydrogen_atoms, lig_n - lig_xs);

            let intra_report =
                verify_intra_exclusions(&fx.ligand_atoms, &fx.ligand_bonds, &fx.system).unwrap();
            assert!(
                intra_report.passed,
                "{id} {profile:?} intra exclusions failed"
            );
            assert!(intra_report.missing_pairs.is_empty());
            assert!(intra_report.unexpected_pairs.is_empty());
            assert_eq!(intra_report.actual_included_count, expected_intra);
            assert!(intra_report.excluded_12_13_14_count > 0);
            assert!(intra_report.excluded_same_fragment_count > 0);

            println!(
                "[{id}/{profile:?}] typing: rec={} ({} active, {} H), lig={} ({} active, {} H); \
                 intra: {}/{} included (1-4 excl={}, same_frag excl={}, fixed_axis excl={})",
                rec_report.total_atoms,
                rec_report.expected_active_sites,
                rec_report.hydrogen_atoms,
                lig_report.total_atoms,
                lig_report.expected_active_sites,
                lig_report.hydrogen_atoms,
                intra_report.actual_included_count,
                intra_report.total_site_pairs,
                intra_report.excluded_12_13_14_count,
                intra_report.excluded_same_fragment_count,
                intra_report.excluded_fixed_axis_count,
            );
        }
    }

    // Negative mutation checks on 3ptb: typing corruption & exclusion corruption must be flagged.
    let mut bad = load_complex("3ptb", ScoringProfileId::Vina);
    let mut bad_sites = bad.system.ligand_sites.clone();
    bad_sites[0].radius_angstrom += 0.1;
    let bad_typing = verify_atom_typing_snapshots(
        ScoringProfileId::Vina,
        &bad.ligand_atoms,
        &bad.ligand_bonds,
        &bad_sites,
    )
    .unwrap();
    assert!(!bad_typing.passed);
    assert_eq!(bad_typing.mismatch_count, 1);

    let removed = bad.system.intra_pairs.pop().unwrap();
    let missing_intra =
        verify_intra_exclusions(&bad.ligand_atoms, &bad.ligand_bonds, &bad.system).unwrap();
    assert!(!missing_intra.passed);
    assert_eq!(missing_intra.missing_pairs, vec![removed]);
    bad.system.intra_pairs.push(removed);
    // Insert an excluded 1-2 bonded pair (site 0 and site 1).
    bad.system.intra_pairs.insert(0, (0, 1));
    let extra_intra =
        verify_intra_exclusions(&bad.ligand_atoms, &bad.ligand_bonds, &bad.system).unwrap();
    assert!(!extra_intra.passed);
    assert_eq!(extra_intra.unexpected_pairs, vec![(0, 1)]);
}

#[test]
fn real_complex_per_pair_and_term_decomposition_3ptb_and_1stp() {
    for id in ["3ptb", "1stp"] {
        for profile in [ScoringProfileId::Vina, ScoringProfileId::Vinardo] {
            let fx = load_complex(id, profile);
            let crystal = Pose::identity(fx.ligand_active_torsions);
            let mut perturbed = crystal.clone();
            perturbed.translation = Vec3::new(0.35, -0.25, 0.4);
            perturbed.torsions[0] = 0.45;
            if fx.ligand_active_torsions > 1 {
                perturbed.torsions[1] = -0.35;
            }

            for (pose_name, pose) in [("crystal", &crystal), ("perturbed", &perturbed)] {
                let diff = compare_system_decomposition(&fx.system, pose).unwrap();
                assert!(diff.active_inter_pairs > 0);
                assert!(diff.max_unweighted_term_abs_err.gauss1 < 1e-13);
                assert!(diff.max_unweighted_term_abs_err.gauss2 < 1e-13);
                assert!(diff.max_unweighted_term_abs_err.repulsion < 1e-13);
                assert!(diff.max_unweighted_term_abs_err.hydrophobic < 1e-13);
                assert!(diff.max_unweighted_term_abs_err.hydrogen_bond < 1e-13);
                assert!(diff.max_weighted_term_abs_err.total < 1e-13);
                assert!(diff.pair_energy_error.max_abs_err < 1e-13);
                assert!(diff.pair_gradient_error.max_abs_err < 1e-12);
                assert!(diff.atom_gradient_error.max_abs_err < 1e-12);
                assert!((diff.inter_scorer_total - diff.inter_oracle_total).abs() < 1e-12);
                assert!((diff.intra_scorer_total - diff.intra_oracle_total).abs() < 1e-12);
                assert!((diff.objective_scorer - diff.objective_oracle).abs() < 1e-12);

                if profile == ScoringProfileId::Vina && pose_name == "crystal" {
                    let eval = fx.system.evaluate_direct(pose).unwrap();
                    let reported = report_score(
                        &eval.breakdown,
                        ReportingMode::ScoreOnly,
                        TorsionAccounting {
                            vina_effective_torsions: fx.ligand_effective_torsions,
                            active_torsion_count: fx.ligand_active_torsions,
                            reported_torsdof: Some(fx.ligand_torsdof),
                        },
                        VINA_ROTATIONAL_WEIGHT,
                    )
                    .unwrap();
                    assert!((eval.breakdown.intermolecular - fx.vina_ref_inter).abs() < 1e-2);
                    assert!((eval.breakdown.intramolecular - fx.vina_ref_intra).abs() < 1e-2);
                    assert!((reported.reported_score - fx.vina_ref_total).abs() < 1e-2);
                }

                println!(
                    "[{id}/{profile:?}/{pose_name}] pairs={}+{} (active {}+{}), inter={:.4}, \
                     intra={:.4}, max_pair_e_err={:.3e}, max_pair_g_err={:.3e}, \
                     terms(g1={:.3}, g2={:.3}, rep={:.3}, hy={:.3}, hb={:.3})",
                    diff.total_inter_pairs,
                    diff.total_intra_pairs,
                    diff.active_inter_pairs,
                    diff.active_intra_pairs,
                    diff.inter_oracle_total,
                    diff.intra_oracle_total,
                    diff.pair_energy_error.max_abs_err,
                    diff.pair_gradient_error.max_abs_err,
                    diff.inter_weighted_terms_oracle.gauss1,
                    diff.inter_weighted_terms_oracle.gauss2,
                    diff.inter_weighted_terms_oracle.repulsion,
                    diff.inter_weighted_terms_oracle.hydrophobic,
                    diff.inter_weighted_terms_oracle.hydrogen_bond,
                );
            }
        }
    }

    // Direct pair-level decomposition differential check with custom weights & inactive features.
    let scorer = VinaPairScorer::default();
    let a = fd_scoring::AtomSite {
        position: Vec3::ZERO,
        radius_angstrom: 1.9,
        hydrophobic: true,
        donor: false,
        acceptor: false,
    };
    let b = fd_scoring::AtomSite {
        position: Vec3::new(3.6, 0.0, 0.0),
        radius_angstrom: 1.7,
        hydrophobic: false,
        donor: false,
        acceptor: true,
    };
    let pair =
        compare_pair_decomposition(&scorer, PairInteractionKind::Intermolecular, 0, &a, 1, &b)
            .unwrap();
    assert!(pair.within_cutoff);
    assert_eq!(pair.oracle_terms.hydrophobic, 0.0);
    assert_eq!(pair.oracle_terms.hydrogen_bond, 0.0);
    assert!(pair.weighted_diff.total.abs() < 1e-14);
}

#[test]
fn real_complex_cartesian_and_pose_gradient_fd_oracle_3ptb_and_1stp() {
    let fd_eps = 1e-6;
    let cart_tol = 1e-7;
    let pose_tol = 1e-6;

    for id in ["3ptb", "1stp"] {
        for profile in [ScoringProfileId::Vina, ScoringProfileId::Vinardo] {
            let fx = load_complex(id, profile);
            let crystal = Pose::identity(fx.ligand_active_torsions);
            let mut chart_point = vec![0.0; 6 + fx.ligand_active_torsions];
            chart_point[0] = 0.22;
            chart_point[1] = -0.18;
            chart_point[2] = 0.14;
            chart_point[3] = 0.25;
            chart_point[4] = -0.15;
            chart_point[5] = 0.10;
            chart_point[6] = 0.35;

            let chart_obj = FixedChartObjective::direct(&fx.system, crystal.clone()).unwrap();
            let shifted_pose = chart_obj.chart().pose_at(&chart_point).unwrap();

            let cart_report =
                verify_cartesian_gradient_fd(&fx.system, None, &shifted_pose, fd_eps, cart_tol)
                    .unwrap();
            assert!(cart_report.passed, "{id} {profile:?} cartesian FD failed");
            assert!(cart_report.checked_count > 0);
            assert_error_dist_invariants(cart_report.error_distribution, "cartesian_fd");

            let pose_report =
                verify_pose_gradient_fd(&fx.system, None, &shifted_pose, fd_eps, pose_tol).unwrap();
            assert!(pose_report.passed, "{id} {profile:?} pose FD failed");
            assert!(pose_report.checked_count > 0);
            assert_error_dist_invariants(pose_report.error_distribution, "pose_fd");

            let chart_report = verify_fixed_chart_gradient_fd(
                &fx.system,
                None,
                &chart_obj,
                &chart_point,
                fd_eps,
                pose_tol,
            )
            .unwrap();
            assert!(chart_report.passed, "{id} {profile:?} chart FD failed");
            assert_error_dist_invariants(chart_report.error_distribution, "chart_fd");

            println!(
                "[{id}/{profile:?}] Direct FD: cart checked={}/{} max={:.3e} rmse={:.3e}; \
                 pose checked={}/{} max={:.3e}; chart checked={}/{} max={:.3e}",
                cart_report.checked_count,
                cart_report.total_components,
                cart_report.error_distribution.max_abs_err,
                cart_report.error_distribution.rmse,
                pose_report.checked_count,
                pose_report.total_components,
                pose_report.error_distribution.max_abs_err,
                chart_report.checked_count,
                chart_report.total_components,
                chart_report.error_distribution.max_abs_err,
            );
        }
    }

    // Grid-mode FD check on a compact 0.5 A binding-pocket box around 3ptb + explicit knot skip check.
    let mut fx = load_complex("3ptb", ScoringProfileId::Vina);
    let pocket_box =
        SearchBox::new(fx.system.kinematics.pivot_ref(), Vec3::new(8.0, 8.0, 8.0)).unwrap();
    fx.system.search_box = pocket_box;
    let pocket_grid =
        ReceptorGrid::build(&fx.system, &fx.receptor_sha256, "vina-xs-bb64e5e-v1", 0.5).unwrap();
    let mut pose = Pose::identity(fx.ligand_active_torsions);
    pose.translation = Vec3::new(0.11, -0.09, 0.07);
    let grid_cart =
        verify_cartesian_gradient_fd(&fx.system, Some(&pocket_grid), &pose, fd_eps, 1e-6).unwrap();
    assert!(grid_cart.passed, "3ptb grid cartesian FD failed");
    let grid_pose =
        verify_pose_gradient_fd(&fx.system, Some(&pocket_grid), &pose, fd_eps, 1e-5).unwrap();
    assert!(grid_pose.passed, "3ptb grid pose FD failed");

    // Place a synthetic two-site system right on the Vina hydrophobic knot (d = 0.5, r = 4.3)
    // and verify the oracle explicitly skips those components rather than failing on the kink.
    let site = |idx, xs| XsSiteTemplate::from_type_id(idx, xs).unwrap();
    let knot_sys = MolecularSystem {
        receptor_sites: vec![(Vec3::ZERO, site(0, 0))],
        ligand_sites: vec![site(0, 0)],
        intra_pairs: vec![],
        kinematics: MolecularKinematics::new(
            vec![Vec3::new(4.3, 0.0, 0.0)],
            Vec3::new(4.3, 0.0, 0.0),
            vec![],
        )
        .unwrap(),
        scorer: VinaPairScorer::default(),
        search_box: SearchBox::new(Vec3::ZERO, Vec3::new(12.0, 12.0, 12.0)).unwrap(),
    };
    let knot_report =
        verify_cartesian_gradient_fd(&knot_sys, None, &Pose::identity(0), 1e-6, 1e-8).unwrap();
    assert_eq!(knot_report.checked_count, 0);
    assert_eq!(knot_report.skipped_count, 3);
    assert!(!knot_report.passed);
    assert!(knot_report.components[0]
        .skipped_reasons
        .iter()
        .any(|r| matches!(r, NonsmoothReason::HydrophobicKnot { .. })));
}

#[test]
fn real_complex_grid_node_trilinear_and_cutoff_residuals_3ptb_and_1stp() {
    let probes = [0_u8, 1, 3, 4, 8, 10]; // C_H, C_P, N_D, N_A, O_A, S_P
    for (id, pocket_spacing) in [("3ptb", 0.375_f64), ("1stp", 0.5_f64)] {
        let fx = load_complex(id, ScoringProfileId::Vina);

        // 1. Full 20x20x20 A box grid at 1.0 A spacing.
        let full_grid =
            ReceptorGrid::build(&fx.system, &fx.receptor_sha256, "vina-xs-bb64e5e-v1", 1.0)
                .unwrap();
        let full_report =
            verify_grid_and_cutoff(&fx.system, &full_grid, &probes, 4, 4, 1e-6).unwrap();

        assert!(full_report.node_error.max_abs_err < 1e-12);
        assert!(full_report.trilinear_consistency_error.max_abs_err < 1e-12);
        assert!(full_report.grid_fd_gradient_error.max_abs_err < 1e-6);
        assert_eq!(full_report.beyond_cutoff_direct_max_abs, 0.0);
        assert!(full_report.cutoff_step_discontinuity.max_abs_err > 1e-4);
        assert_error_dist_invariants(full_report.node_error, "full_node_error");
        assert_error_dist_invariants(full_report.all_interpolation_error, "full_interp_error");
        assert_error_dist_invariants(
            full_report.cutoff_step_discontinuity,
            "full_cutoff_discontinuity",
        );
        assert_eq!(
            full_report.all_interpolation_error.count,
            full_report.interior_interpolation_error.count
                + full_report.cutoff_shell_interpolation_error.count
        );

        // 2. Fine binding-pocket grid (8x8x8 A around ligand root centroid) + multi-pose comparison.
        let mut pocket_sys = fx.system.clone();
        pocket_sys.search_box =
            SearchBox::new(fx.system.kinematics.pivot_ref(), Vec3::new(8.0, 8.0, 8.0)).unwrap();
        let pocket_grid = ReceptorGrid::build(
            &pocket_sys,
            &fx.receptor_sha256,
            "vina-xs-bb64e5e-v1",
            pocket_spacing,
        )
        .unwrap();
        let pocket_report =
            verify_grid_and_cutoff(&pocket_sys, &pocket_grid, &probes, 5, 4, 1e-6).unwrap();
        assert!(pocket_report.node_error.max_abs_err < 1e-12);
        assert!(pocket_report.trilinear_consistency_error.max_abs_err < 1e-12);
        assert!(pocket_report.grid_fd_gradient_error.max_abs_err < 1e-6);
        assert!(pocket_report.cutoff_shell_interpolation_error.count > 0);
        assert_error_dist_invariants(pocket_report.all_interpolation_error, "pocket_interp");

        // Compare Grid vs Direct over 8 crystal-neighborhood poses.
        let mut poses = Vec::with_capacity(8);
        for k in 0..8 {
            let mut p = Pose::identity(fx.ligand_active_torsions);
            let s = (k as f64 - 3.5) * 0.08;
            p.translation = Vec3::new(s, -0.5 * s, 0.7 * s);
            p.torsions[0] = s * 0.4;
            poses.push(p);
        }
        let pose_cmp = compare_grid_vs_direct_poses(&pocket_sys, &pocket_grid, &poses).unwrap();
        assert_eq!(pose_cmp.pose_count, 8);
        assert_eq!(pose_cmp.intramolecular_max_diff, 0.0);
        assert_eq!(pose_cmp.box_penalty_max_diff, 0.0);
        assert_error_dist_invariants(pose_cmp.intermolecular_error, "pose_inter_err");
        assert_error_dist_invariants(pose_cmp.param_gradient_norm_error, "pose_grad_err");

        println!(
            "[{id}] full(h=1.0, {:?}): node_max={:.3e}, trilin_max={:.3e}, \
             interp(n={}, max={:.4}, rmse={:.4}, p95={:.4}, worst={:?}), \
             cutoff_shell(n={}, max={:.4}, rmse={:.4}), cutoff_jump_max={:.5}; \
             pocket(h={}, {:?}): interior(n={}, max={:.4}), cutoff_shell(n={}, max={:.4}), \
             poses_inter(n={}, max={:.4}, rmse={:.4}, p95={:.4}, worst={:?})",
            full_report.node_counts,
            full_report.node_error.max_abs_err,
            full_report.trilinear_consistency_error.max_abs_err,
            full_report.all_interpolation_error.count,
            full_report.all_interpolation_error.max_abs_err,
            full_report.all_interpolation_error.rmse,
            full_report.all_interpolation_error.p95_abs_err,
            full_report.all_interpolation_error.worst_index,
            full_report.cutoff_shell_interpolation_error.count,
            full_report.cutoff_shell_interpolation_error.max_abs_err,
            full_report.cutoff_shell_interpolation_error.rmse,
            full_report.cutoff_step_discontinuity.max_abs_err,
            pocket_spacing,
            pocket_report.node_counts,
            pocket_report.interior_interpolation_error.count,
            pocket_report.interior_interpolation_error.max_abs_err,
            pocket_report.cutoff_shell_interpolation_error.count,
            pocket_report.cutoff_shell_interpolation_error.max_abs_err,
            pose_cmp.intermolecular_error.count,
            pose_cmp.intermolecular_error.max_abs_err,
            pose_cmp.intermolecular_error.rmse,
            pose_cmp.intermolecular_error.p95_abs_err,
            pose_cmp.intermolecular_error.worst_index,
        );
    }
}
