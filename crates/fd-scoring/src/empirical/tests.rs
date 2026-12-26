//! Comprehensive unit, invariance, binning-parity, and central finite-difference
//! gradient tests for `fd_scoring::empirical`.

use super::*;
use crate::{ScorerProfileId, ScorerSiteType};
use fd_core::Vec3;

fn rotate_xyz(p: Vec3, axis: Vec3, angle: f64) -> Vec3 {
    let k = axis.try_normalize(1e-12).unwrap();
    let (s, c) = angle.sin_cos();
    p * c + k.cross(p) * s + k * (k.dot(p) * (1.0 - c))
}

fn make_ring_atoms(
    center: Vec3,
    normal_axis: Vec3,
    radius: f64,
    n: usize,
    start_idx: usize,
) -> (Vec<ChemAtomDescriptor>, Vec<Vec3>, AromaticRing) {
    // Build orthonormal basis (u, v) perpendicular to normal_axis
    let nz = normal_axis.try_normalize(1e-12).unwrap();
    let ref_v = if nz.x.abs() < 0.8 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let u = nz.cross(ref_v).try_normalize(1e-12).unwrap();
    let v = nz.cross(u).try_normalize(1e-12).unwrap();

    let mut atoms = Vec::with_capacity(n);
    let mut coords = Vec::with_capacity(n);
    let mut ring_idx = [0usize; 6];
    for (k, slot) in ring_idx.iter_mut().enumerate().take(n) {
        let th = k as f64 * std::f64::consts::TAU / n as f64;
        let pos = center + u * (radius * th.cos()) + v * (radius * th.sin());
        let idx = start_idx + k;
        *slot = idx;
        atoms.push(ChemAtomDescriptor {
            atom_index: idx,
            serial: (idx + 1) as u32,
            element: ChemElement::C,
            xs_type: Some(ScorerSiteType::CH),
            formal_charge: Some(0),
            partial_charge: 0.0,
            hybridization: Hybridization::Aromatic,
            is_aromatic: true,
            ring_size_min: Some(n as u8),
            is_hbond_donor: false,
            is_hbond_acceptor: false,
            is_hydrophobic: true,
            is_amide: false,
            is_conjugated: true,
            is_halogen_donor: false,
            residue_role: ResidueRole::Ligand,
            heavy_neighbors: [
                Some(start_idx + (k + n - 1) % n),
                Some(start_idx + (k + 1) % n),
                None,
                None,
            ],
            heavy_neighbor_count: 2,
            metal_kind: None,
            pb_vdw_radius: 1.70,
            pb_cov_radius: 0.76,
        });
        coords.push(pos);
    }
    let ring = AromaticRing {
        atoms: ring_idx,
        len: n as u8,
        fused_weight: 1.0,
    };
    (atoms, coords, ring)
}

fn check_fd_grad(
    label: &str,
    eval: &PreparedEmpiricalEvaluator<'_>,
    base_coords: &[Vec3],
    h: f64,
    abs_tol: f64,
    rel_tol: f64,
) {
    let mut scratch = EmpiricalEvalScratch::new(eval.ligand);
    let mut grad = vec![Vec3::ZERO; base_coords.len()];
    let b0 = eval
        .evaluate_energy_and_gradient(base_coords, None, &mut scratch, &mut grad)
        .expect("eval_energy_and_gradient failed");
    assert!(b0.valid, "{label}: invalid breakdown");
    let mut reference_grad = vec![Vec3::ZERO; base_coords.len()];
    let reference = eval
        .evaluate_bruteforce_reference(base_coords, None, &mut scratch, Some(&mut reference_grad))
        .unwrap();
    assert!(reference.valid);
    assert!((b0.empirical_total - reference.empirical_total).abs() <= abs_tol);
    for (i, (&a, &b)) in grad.iter().zip(&reference_grad).enumerate() {
        assert!(
            (a - b).norm() <= abs_tol,
            "{label}: atom {i} cell-list gradient mismatch"
        );
    }

    let mut coords = base_coords.to_vec();
    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    for i in 0..coords.len() {
        for axis in 0..3 {
            let orig = match axis {
                0 => coords[i].x,
                1 => coords[i].y,
                _ => coords[i].z,
            };
            match axis {
                0 => coords[i].x = orig + h,
                1 => coords[i].y = orig + h,
                _ => coords[i].z = orig + h,
            }
            let ep = eval
                .evaluate_energy(&coords, None, &mut scratch)
                .unwrap()
                .empirical_total;
            match axis {
                0 => coords[i].x = orig - h,
                1 => coords[i].y = orig - h,
                _ => coords[i].z = orig - h,
            }
            let em = eval
                .evaluate_energy(&coords, None, &mut scratch)
                .unwrap()
                .empirical_total;
            match axis {
                0 => coords[i].x = orig,
                1 => coords[i].y = orig,
                _ => coords[i].z = orig,
            }
            let fd = (ep - em) / (2.0 * h);
            let an = match axis {
                0 => grad[i].x,
                1 => grad[i].y,
                _ => grad[i].z,
            };
            let err = (an - fd).abs();
            let scale = fd.abs().max(an.abs()).max(1.0);
            let rel = err / scale;
            max_abs = max_abs.max(err);
            max_rel = max_rel.max(rel);
            assert!(
                err <= abs_tol || rel <= rel_tol,
                "{label}: atom {i} axis {axis}: analytic={an:.12e} fd={fd:.12e} abs_err={err:.3e} rel_err={rel:.3e}"
            );
        }
    }
    // Keep the active Cartesian fixture at the evaluation point, but put it
    // away from the fixed chart's origin. Differencing pose.retract() here
    // instead would only test tangent gradients, not the SO(3) pullback.
    use fd_core::{LocalChart, MolecularKinematics, Pose, TorsionJoint, UnitQuaternion};
    let mut joints = Vec::new();
    if coords.len() >= 3 {
        // Synthetic probe: move just one off-axis site. Rotating every atom
        // after the two axis endpoints would be a second rigid rotation.
        let axis = coords[1] - coords[0];
        let moving = (2..coords.len())
            .filter(|&i| axis.cross(coords[i] - coords[0]).norm() > 1e-6)
            .max_by(|&a, &b| {
                let torque = |i: usize| axis.cross(coords[i] - coords[0]).dot(grad[i]).abs();
                torque(a).total_cmp(&torque(b))
            })
            .expect("non-collinear torsion probe");
        joints.push(TorsionJoint {
            parent_atom: 0,
            child_atom: 1,
            moving_atoms: vec![moving],
        });
    }
    let base = Pose {
        translation: Vec3::new(-0.1, 0.2, -0.3),
        orientation: UnitQuaternion::from_rotation_vector(Vec3::new(-0.25, 0.35, -0.15)).unwrap(),
        torsions: vec![-0.37; joints.len()],
    };
    let mut z = vec![0.1, -0.2, 0.3, 0.25, -0.35, 0.15];
    z.resize(base.dof(), 0.37);
    let chart = LocalChart::new(base).unwrap();
    let kin = MolecularKinematics::new(coords.clone(), Vec3::new(0.3, 0.1, -0.2), joints).unwrap();
    let pose = chart.pose_at(&z).unwrap();
    kin.apply_pose(&pose, &mut coords).unwrap();
    assert!(coords
        .iter()
        .zip(base_coords)
        .all(|(&a, &b)| (a - b).norm() < 1e-12));
    let mut tangent = vec![0.0; z.len()];
    let mut pulled = vec![0.0; z.len()];
    kin.project_gradient(&pose, &coords, &grad, &mut tangent)
        .unwrap();
    chart.pullback_gradient(&z, &tangent, &mut pulled).unwrap();
    let mut chart_max_abs = 0.0_f64;
    for (d, &an) in pulled.iter().enumerate() {
        let mut energy = |step| {
            let mut trial = z.clone();
            trial[d] += step;
            kin.apply_pose_reference(&chart.pose_at(&trial).unwrap(), &mut coords)
                .unwrap();
            eval.evaluate_energy(&coords, None, &mut scratch)
                .unwrap()
                .empirical_total
        };
        let fd = (energy(h) - energy(-h)) / (2.0 * h);
        let err = (an - fd).abs();
        chart_max_abs = chart_max_abs.max(err);
        let rel = err / fd.abs().max(an.abs()).max(1.0);
        assert!(err <= abs_tol || rel <= rel_tol,
                "{label}: chart DOF {d}: analytic={an:.12e} fd={fd:.12e} abs_err={err:.3e} rel_err={rel:.3e}");
    }
    eprintln!(
        "[FD OK] {label}: max_abs={max_abs:.3e} max_rel={max_rel:.3e} chart_max_abs={chart_max_abs:.3e} chart_dofs={}",
        z.len()
    );
}

fn synthetic_atom(
    idx: usize,
    el: ChemElement,
    xs: Option<ScorerSiteType>,
    q: f64,
    donor: bool,
    acc: bool,
) -> ChemAtomDescriptor {
    ChemAtomDescriptor {
        atom_index: idx,
        serial: (idx + 1) as u32,
        element: el,
        xs_type: xs,
        formal_charge: Some(0),
        partial_charge: q,
        hybridization: Hybridization::Sp3,
        is_aromatic: false,
        ring_size_min: None,
        is_hbond_donor: donor,
        is_hbond_acceptor: acc,
        is_hydrophobic: xs.is_some_and(|t| t.hydrophobic()),
        is_amide: false,
        is_conjugated: false,
        is_halogen_donor: false,
        residue_role: ResidueRole::Ligand,
        heavy_neighbors: [None; 4],
        heavy_neighbor_count: 0,
        metal_kind: None,
        pb_vdw_radius: match el {
            ChemElement::H => 1.20,
            ChemElement::C => 1.70,
            ChemElement::N => 1.60,
            ChemElement::O => 1.55,
            ChemElement::P => 1.95,
            ChemElement::S => 1.80,
            ChemElement::F => 1.50,
            ChemElement::Cl => 1.80,
            ChemElement::Br => 1.90,
            ChemElement::I => 2.10,
            ChemElement::Si => 2.10,
            _ => 1.70,
        },
        pb_cov_radius: match el {
            ChemElement::H => 0.31,
            ChemElement::C => 0.76,
            ChemElement::N => 0.71,
            ChemElement::O => 0.66,
            ChemElement::P => 1.07,
            ChemElement::S => 1.05,
            ChemElement::F => 0.57,
            ChemElement::Cl => 1.02,
            ChemElement::Br => 1.20,
            ChemElement::I => 1.39,
            ChemElement::Si => 1.11,
            _ => 0.76,
        },
    }
}

fn build_rich_pair(
    mode: HydrogenGeometryMode,
) -> (ReceptorChemCache, StaticChemTopology, Vec<Vec3>) {
    // Receptor: donor N-H (+ heavy nbr), acceptor O (=C), aromatic ring, carboxylate (-1),
    // positive guanidinium (+1), hydrophobe C, and acceptor for halogen bond.
    let mut rec_atoms = vec![
        synthetic_atom(
            0,
            ChemElement::C,
            Some(ScorerSiteType::CP),
            0.3,
            false,
            false,
        ),
        synthetic_atom(
            1,
            ChemElement::N,
            Some(ScorerSiteType::ND),
            -0.4,
            true,
            false,
        ),
        synthetic_atom(2, ChemElement::H, None, 0.25, false, false),
        synthetic_atom(
            3,
            ChemElement::C,
            Some(ScorerSiteType::CP),
            0.4,
            false,
            false,
        ),
        synthetic_atom(
            4,
            ChemElement::O,
            Some(ScorerSiteType::OA),
            -0.5,
            false,
            true,
        ),
        synthetic_atom(
            5,
            ChemElement::O,
            Some(ScorerSiteType::OA),
            -0.5,
            false,
            true,
        ),
        synthetic_atom(
            6,
            ChemElement::N,
            Some(ScorerSiteType::NP),
            0.5,
            false,
            false,
        ),
        synthetic_atom(
            7,
            ChemElement::C,
            Some(ScorerSiteType::CH),
            0.0,
            false,
            false,
        ),
    ];
    let mut rec_coords = vec![
        Vec3::new(-1.3, 0.2, 0.1),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.95, 0.2, 0.1),
        Vec3::new(-1.2, 4.0, 0.0),
        Vec3::new(0.0, 4.0, 0.0),
        Vec3::new(0.0, -3.5, 0.2),
        Vec3::new(4.2, -3.0, 0.5),
        Vec3::new(2.0, 2.2, 3.5),
    ];
    // Move aromatic ring slightly further so both pi_parallel and pi_tshaped are active,
    // and add a receptor acceptor placed linearly ahead of C-Br (atoms 8 -> 9 -> rec_acc 14).
    let (r_ring_atoms, r_ring_coords, r_ring) = make_ring_atoms(
        Vec3::new(3.0, 0.0, -1.0),
        Vec3::new(0.2, 0.1, 1.0),
        1.4,
        6,
        rec_atoms.len(),
    );
    rec_atoms.extend(r_ring_atoms);
    rec_coords.extend(r_ring_coords);
    // Receptor acceptor for halogen bond (placed ~3.1 A beyond Br along C-Br vector)
    let halo_acc_idx = rec_atoms.len();
    rec_atoms.push(synthetic_atom(
        halo_acc_idx,
        ChemElement::O,
        Some(ScorerSiteType::OA),
        -0.4,
        false,
        true,
    ));
    rec_coords.push(Vec3::new(-1.5, -3.2, 0.1));

    let rec_topo = StaticChemTopology {
        atoms: rec_atoms,
        donors: vec![DonorSite {
            heavy_atom: 1,
            hydrogen_atom: Some(2),
            heavy_neighbors: [Some(0), None, None],
            heavy_neighbor_count: 1,
            is_charged: false,
            residue_role: ResidueRole::Backbone,
            ideal_cone_cos: 0.3333,
            virtual_is_cone: false,
            is_rotatable_donor: false,
        }],
        acceptors: vec![
            AcceptorSite {
                heavy_atom: 4,
                heavy_neighbors: [Some(3), None, None],
                heavy_neighbor_count: 1,
                is_charged: false,
                residue_role: ResidueRole::Sidechain,
            },
            AcceptorSite {
                heavy_atom: 5,
                heavy_neighbors: [Some(3), None, None],
                heavy_neighbor_count: 1,
                is_charged: true,
                residue_role: ResidueRole::Sidechain,
            },
            AcceptorSite {
                heavy_atom: halo_acc_idx,
                heavy_neighbors: [None, None, None],
                heavy_neighbor_count: 0,
                is_charged: false,
                residue_role: ResidueRole::Sidechain,
            },
        ],
        rings: vec![r_ring],
        charge_groups: vec![
            ChargeGroup {
                members: [4, 5, 0, 0],
                len: 2,
                formal_charge: -1.0,
                is_delocalized: true,
                residue_role: ResidueRole::Sidechain,
            },
            ChargeGroup {
                members: [6, 0, 0, 0],
                len: 1,
                formal_charge: 1.0,
                is_delocalized: false,
                residue_role: ResidueRole::Sidechain,
            },
        ],
        hydrophobes: vec![7, 8, 9, 10],
        halogen_donors: vec![],
        torsions: vec![],
        metals: vec![],
        metal_ligators: vec![],
        heavy_atom_count: rec_coords.len() - 1,
        rotatable_bond_count: 0,
        provenance: DescriptorProvenance {
            hydrogen_mode: mode,
            ..DescriptorProvenance::default()
        },
    };
    let rec_cache = ReceptorChemCache::build(rec_topo, &rec_coords, mode, 8.0).unwrap();

    // Ligand: acceptor O (=C) near rec donor, donor N-H (+ heavy nbr) near rec acceptor,
    // aromatic ring near rec ring & cation, cation N, anion O, hydrophobe C, halogen C-Br,
    // and 4-atom rotatable torsion.
    let mut lig_atoms = vec![
        synthetic_atom(
            0,
            ChemElement::C,
            Some(ScorerSiteType::CP),
            0.3,
            false,
            false,
        ),
        synthetic_atom(
            1,
            ChemElement::O,
            Some(ScorerSiteType::OA),
            -0.45,
            false,
            true,
        ),
        synthetic_atom(
            2,
            ChemElement::C,
            Some(ScorerSiteType::CP),
            0.25,
            false,
            false,
        ),
        synthetic_atom(
            3,
            ChemElement::N,
            Some(ScorerSiteType::ND),
            -0.35,
            true,
            false,
        ),
        synthetic_atom(4, ChemElement::H, None, 0.2, false, false),
        synthetic_atom(
            5,
            ChemElement::N,
            Some(ScorerSiteType::NP),
            0.7,
            false,
            false,
        ),
        synthetic_atom(
            6,
            ChemElement::O,
            Some(ScorerSiteType::OA),
            -0.6,
            false,
            true,
        ),
        synthetic_atom(
            7,
            ChemElement::C,
            Some(ScorerSiteType::CH),
            0.05,
            false,
            false,
        ),
        synthetic_atom(
            8,
            ChemElement::C,
            Some(ScorerSiteType::CH),
            0.1,
            false,
            false,
        ),
        synthetic_atom(
            9,
            ChemElement::Br,
            Some(ScorerSiteType::BrH),
            -0.05,
            false,
            false,
        ),
    ];
    let mut lig_coords = vec![
        Vec3::new(3.8, 0.9, 0.3),
        Vec3::new(2.7, 0.45, 0.25),
        Vec3::new(3.5, 3.3, 0.4),
        Vec3::new(2.2, 3.55, 0.35),
        Vec3::new(1.35, 3.85, 0.2),
        Vec3::new(2.6, -2.5, 0.8),
        Vec3::new(3.3, -1.6, 1.3),
        Vec3::new(2.4, 1.8, 1.6),
        Vec3::new(2.8, -4.2, 0.4),
        Vec3::new(1.5, -3.9, 0.3),
    ];
    let (l_ring_atoms, l_ring_coords, l_ring) = make_ring_atoms(
        Vec3::new(3.7, -0.4, 3.0),
        Vec3::new(0.55, -0.3, 0.8),
        1.4,
        6,
        lig_atoms.len(),
    );
    lig_atoms.extend(l_ring_atoms);
    lig_coords.extend(l_ring_coords);

    let lig_topo = StaticChemTopology {
        atoms: lig_atoms,
        donors: vec![DonorSite {
            heavy_atom: 3,
            hydrogen_atom: Some(4),
            heavy_neighbors: [Some(2), None, None],
            heavy_neighbor_count: 1,
            is_charged: false,
            residue_role: ResidueRole::Ligand,
            ideal_cone_cos: 0.3333,
            virtual_is_cone: true,
            is_rotatable_donor: true,
        }],
        acceptors: vec![
            AcceptorSite {
                heavy_atom: 1,
                heavy_neighbors: [Some(0), None, None],
                heavy_neighbor_count: 1,
                is_charged: false,
                residue_role: ResidueRole::Ligand,
            },
            AcceptorSite {
                heavy_atom: 6,
                heavy_neighbors: [Some(5), None, None],
                heavy_neighbor_count: 1,
                is_charged: true,
                residue_role: ResidueRole::Ligand,
            },
        ],
        rings: vec![l_ring],
        charge_groups: vec![
            ChargeGroup {
                members: [5, 0, 0, 0],
                len: 1,
                formal_charge: 1.0,
                is_delocalized: false,
                residue_role: ResidueRole::Ligand,
            },
            ChargeGroup {
                members: [6, 0, 0, 0],
                len: 1,
                formal_charge: -1.0,
                is_delocalized: false,
                residue_role: ResidueRole::Ligand,
            },
        ],
        hydrophobes: vec![7, 8, 10, 11, 12],
        halogen_donors: vec![(8, 9)],
        torsions: vec![TorsionTermSpec {
            atoms: [0, 1, 2, 3],
            class: TorsionClass::Sp3Sp3,
            in_ring: false,
            rotatable: true,
            terms: [(3, 0.3, 0.0), (1, 0.1, 0.5), (0, 0.0, 0.0)],
            term_count: 2,
            weight: 1.0,
        }],
        metals: vec![],
        metal_ligators: vec![],
        heavy_atom_count: lig_coords.len() - 1,
        rotatable_bond_count: 1,
        provenance: DescriptorProvenance {
            hydrogen_mode: mode,
            ..DescriptorProvenance::default()
        },
    };
    (rec_cache, lig_topo, lig_coords)
}

#[test]
fn cartesian_rejects_incomplete_buried_polar_gradient_but_preserves_ranking() {
    let mode = HydrogenGeometryMode::Explicit;
    let (rec, lig, mut coords) = build_rich_pair(mode);
    let mut profile = EmpiricalScoringProfile::rank_v1();
    // Keep the density penalty on its plateau. Moving only H changes satisfaction.
    profile.params.buried_thresh = 1.0;
    profile.params.buried_width = 0.5;
    let mut scratch = EmpiricalEvalScratch::new(&lig);
    let n = coords.len();
    for hbond in [0.0, profile.weights.hbond] {
        profile.weights.hbond = hbond;
        let eval = PreparedEmpiricalEvaluator::new(&rec, &lig, profile.clone(), mode).unwrap();
        let rank = eval.evaluate_energy(&coords, None, &mut scratch).unwrap();
        assert!(rank.valid && rank.buried_polar > 0.0);
        let raw = eval
            .evaluate_all_raw_terms(&coords, None, None, &mut scratch)
            .unwrap();
        assert_eq!(rank.buried_polar, raw.buried_polar);
        assert_eq!(rank.empirical_total, raw.empirical_total);
        let reference = eval
            .evaluate_bruteforce_reference(&coords, None, &mut scratch, None)
            .unwrap();
        assert!((rank.empirical_total - reference.empirical_total).abs() < 1e-12);
        let x = coords[4].x;
        coords[4].x = x + 1e-6;
        let plus = eval.evaluate_energy(&coords, None, &mut scratch).unwrap();
        coords[4].x = x - 1e-6;
        let minus = eval.evaluate_energy(&coords, None, &mut scratch).unwrap();
        coords[4].x = x;
        assert!(((plus.buried_polar - minus.buried_polar) / 2e-6).abs() > 1e-4);

        let sentinel = Vec3::new(1.0, 2.0, 3.0);
        let mut grad = vec![sentinel; n];
        for result in [
            eval.evaluate_energy_and_gradient(&coords, None, &mut scratch, &mut grad),
            eval.evaluate_energy_and_gradient_with_bases(
                &coords,
                None,
                None,
                &mut scratch,
                &mut grad,
            ),
            eval.evaluate_bruteforce_reference(&coords, None, &mut scratch, Some(&mut grad)),
        ] {
            assert!(matches!(result, Err(fd_core::EvalError::InvalidInput(_))));
        }
        assert_eq!(grad, vec![sentinel; n]);
    }
}

#[test]
fn cartesian_gradient_checks_both_lengths_before_writing() {
    let mode = HydrogenGeometryMode::Explicit;
    let (rec, lig, coords) = build_rich_pair(mode);
    let eval =
        PreparedEmpiricalEvaluator::new(&rec, &lig, EmpiricalScoringProfile::core_v1(), mode)
            .unwrap();
    let mut scratch = EmpiricalEvalScratch::new(&lig);
    let n = coords.len();
    let sentinel = Vec3::new(1.0, 2.0, 3.0);
    for (input, output) in [(n, 0), (n, n - 1), (n, n + 1), (n - 1, n)] {
        let mut grad = vec![sentinel; output];
        let coords = &coords[..input];
        for result in [
            eval.evaluate_energy_and_gradient(coords, None, &mut scratch, &mut grad),
            eval.evaluate_energy_and_gradient_with_bases(
                coords,
                None,
                None,
                &mut scratch,
                &mut grad,
            ),
            eval.evaluate_bruteforce_reference(coords, None, &mut scratch, Some(&mut grad)),
        ] {
            assert!(matches!(result, Err(fd_core::EvalError::InvalidInput(_))));
        }
        assert_eq!(grad, vec![sentinel; output]);
    }
}

#[test]
fn cartesian_rejects_weighted_base_energies_without_their_gradients() {
    use crate::{EnergyBreakdown, EvaluationMode};

    let mode = HydrogenGeometryMode::Explicit;
    let (rec, lig, coords) = build_rich_pair(mode);
    let mut scratch = EmpiricalEvalScratch::new(&lig);
    let mut grad = vec![Vec3::ZERO; coords.len()];
    let base = EnergyBreakdown {
        intermolecular: -3.0,
        intramolecular: 1.0,
        box_penalty: 0.0,
        constraint_penalty: 0.0,
        search_objective: -2.0,
        evaluation_mode: EvaluationMode::Direct,
    };
    let mut profile = EmpiricalScoringProfile::core_v1();
    let eval = PreparedEmpiricalEvaluator::new(&rec, &lig, profile.clone(), mode).unwrap();
    assert!(
        eval.evaluate_energy(&coords, Some(base), &mut scratch)
            .unwrap()
            .valid
    );
    assert!(eval
        .evaluate_energy_and_gradient(&coords, Some(base), &mut scratch, &mut grad)
        .is_err());
    assert!(eval
        .evaluate_bruteforce_reference(&coords, Some(base), &mut scratch, Some(&mut grad))
        .is_err());
    profile.weights.base_inter = 0.0;
    profile.weights.base_intra = 0.0;
    let eval = PreparedEmpiricalEvaluator::new(&rec, &lig, profile.clone(), mode).unwrap();
    eval.evaluate_energy_and_gradient(&coords, Some(base), &mut scratch, &mut grad)
        .unwrap();
    profile.weights.vinardo_inter = 0.25;
    let eval = PreparedEmpiricalEvaluator::new(&rec, &lig, profile, mode).unwrap();
    assert!(eval
        .evaluate_energy_and_gradient_with_bases(&coords, None, Some(base), &mut scratch, &mut grad)
        .is_err());
}

#[test]
fn torsion_gradient_rejects_wrong_lengths_before_accumulating() {
    let (_, lig, coords) = build_rich_pair(HydrogenGeometryMode::Explicit);
    let n = coords.len();
    let sentinel = Vec3::new(1.0, 2.0, 3.0);
    for (input, output) in [(n, 3), (n, n - 1), (n, n + 1), (n - 1, n)] {
        let mut grad = vec![sentinel; output];
        let result = terms::eval_torsion_strain(&lig, &coords[..input], Some(&mut grad));
        assert!(matches!(result, Err(fd_core::EvalError::InvalidInput(_))));
        assert_eq!(grad, vec![sentinel; output]);
    }
}

#[test]
fn torsion_hinge_gradient_on_both_sides_of_threshold() {
    let mode = HydrogenGeometryMode::Explicit;
    let (rec, mut lig, coords) = build_rich_pair(mode);
    let mut profile = EmpiricalScoringProfile::pure_v1();
    profile.weights = EmpiricalTermWeights::default();
    profile.weights.torsion_strain_hinge = 0.7;
    lig.torsions[0].terms[0] = (1, 1.0, std::f64::consts::FRAC_PI_2);
    lig.torsions[0].term_count = 1;
    for (weight, active) in [(0.5, false), (10.0, true)] {
        lig.torsions[0].weight = weight;
        let eval = PreparedEmpiricalEvaluator::new(&rec, &lig, profile.clone(), mode).unwrap();
        let mut scratch = EmpiricalEvalScratch::new(&lig);
        let b = eval.evaluate_energy(&coords, None, &mut scratch).unwrap();
        assert_eq!(b.torsion_strain_hinge > 0.0, active);
        check_fd_grad("torsion_strain_hinge", &eval, &coords, 1e-6, 1e-6, 1e-5);
    }
}

#[test]
fn finite_difference_gradients_all_terms_explicit_h() {
    let (rec, lig, coords) = build_rich_pair(HydrogenGeometryMode::Explicit);
    let mut base = EmpiricalScoringProfile::pure_v1();
    base.weights = EmpiricalTermWeights::default();

    type WeightSetter = fn(&mut EmpiricalTermWeights);
    let cases: &[(&str, WeightSetter)] = &[
        ("hbond_sat", |w| w.hbond = 1.0),
        ("pi_parallel", |w| w.pi_parallel = 1.0),
        ("pi_tshaped", |w| w.pi_tshaped = 1.0),
        ("cation_pi", |w| w.cation_pi = 1.0),
        ("ionic_attract", |w| w.ionic_attract = 1.0),
        ("ionic_repulse", |w| w.ionic_repulse = 1.0),
        ("hydrophobic_sat", |w| w.hydrophobic_sat = 1.0),
        ("torsion_strain", |w| w.torsion_strain = 1.0),
        ("electrostatic", |w| w.electrostatic = 1.0),
        ("vdw", |w| w.vdw = 1.0),
        ("halogen_bond", |w| w.halogen_bond = 1.0),
    ];

    for &(name, set_w) in cases {
        let mut prof = base.clone();
        prof.profile_id = format!("fd-test-{name}");
        set_w(&mut prof.weights);
        let eval =
            PreparedEmpiricalEvaluator::new(&rec, &lig, prof, HydrogenGeometryMode::Explicit)
                .unwrap();
        let mut scratch = EmpiricalEvalScratch::new(&lig);
        let b = eval.evaluate_energy(&coords, None, &mut scratch).unwrap();
        assert!(
            b.empirical_total.abs() > 1e-4,
            "{name}: test geometry produced near-zero energy ({})",
            b.empirical_total
        );
        check_fd_grad(name, &eval, &coords, 1e-6, 1e-6, 1e-5);
    }

    // Combined pure_v1 (excluding buried_polar whose gradient holds sat fixed)
    let mut pure = EmpiricalScoringProfile::pure_v1();
    pure.weights.buried_polar = 0.0;
    let eval =
        PreparedEmpiricalEvaluator::new(&rec, &lig, pure, HydrogenGeometryMode::Explicit).unwrap();
    check_fd_grad(
        "combined_pure_v1_no_buried",
        &eval,
        &coords,
        1e-6,
        1e-6,
        1e-5,
    );
}

#[test]
fn finite_difference_gradients_hbond_invalid_explicit_h() {
    let mode = HydrogenGeometryMode::Explicit;
    let (rec, lig, mut coords) = build_rich_pair(mode);
    let donor = &lig.donors[0];
    let h = donor.hydrogen_atom.unwrap();
    // Place D on the falling radial slope of the receptor acceptor at (0, 4, 0).
    let origin = Vec3::new(2.5, 4.3, 0.2);
    coords[donor.heavy_atom] = origin;

    for saturated in [true, false] {
        let mut prof = EmpiricalScoringProfile::pure_v1();
        prof.weights = EmpiricalTermWeights::default();
        prof.weights.hbond = 1.0;
        prof.params.hb_use_saturation = saturated;
        let eval = PreparedEmpiricalEvaluator::new(&rec, &lig, prof, mode).unwrap();
        for length in [0.2, 2.0] {
            coords[h] = origin + Vec3::new(length, 0.0, 0.0);
            let label = format!("invalid explicit D-H length={length} saturated={saturated}");
            check_fd_grad(&label, &eval, &coords, 1e-6, 1e-6, 1e-5);
        }
    }
}

#[test]
fn finite_difference_gradients_hbond_virtual_and_unsat() {
    let (rec, lig, coords) = build_rich_pair(HydrogenGeometryMode::DeterministicVirtual);
    let mut prof = EmpiricalScoringProfile::pure_v1();
    prof.weights = EmpiricalTermWeights::default();
    prof.weights.hbond = 1.0;
    let eval = PreparedEmpiricalEvaluator::new(
        &rec,
        &lig,
        prof.clone(),
        HydrogenGeometryMode::DeterministicVirtual,
    )
    .unwrap();
    check_fd_grad("hbond_virtual_sat", &eval, &coords, 1e-6, 1e-6, 1e-5);

    prof.params.hb_use_saturation = false;
    let eval_unsat = PreparedEmpiricalEvaluator::new(
        &rec,
        &lig,
        prof,
        HydrogenGeometryMode::DeterministicVirtual,
    )
    .unwrap();
    check_fd_grad(
        "hbond_virtual_unsat",
        &eval_unsat,
        &coords,
        1e-6,
        1e-6,
        1e-5,
    );
}

#[test]
fn geometric_invariance_translation_rotation_ring_normal_and_cell_parity() {
    let (rec, lig, coords) = build_rich_pair(HydrogenGeometryMode::Explicit);
    let prof = EmpiricalScoringProfile::pure_v1();
    let eval =
        PreparedEmpiricalEvaluator::new(&rec, &lig, prof.clone(), HydrogenGeometryMode::Explicit)
            .unwrap();
    let mut scratch = EmpiricalEvalScratch::new(&lig);

    let b_binned = eval.evaluate_energy(&coords, None, &mut scratch).unwrap();
    let b_brute = eval
        .evaluate_bruteforce_reference(&coords, None, &mut scratch, None)
        .unwrap();
    assert!((b_binned.empirical_total - b_brute.empirical_total).abs() < 1e-12);
    assert!((b_binned.hbond - b_brute.hbond).abs() < 1e-12);
    assert!((b_binned.hydrophobic_sat - b_brute.hydrophobic_sat).abs() < 1e-12);
    assert!((b_binned.electrostatic - b_brute.electrostatic).abs() < 1e-12);
    assert!((b_binned.vdw - b_brute.vdw).abs() < 1e-12);

    // Rigid translation + rotation of BOTH receptor and ligand together
    let shift = Vec3::new(13.7, -8.2, 4.9);
    let axis = Vec3::new(0.4, -0.7, 0.55);
    let angle = 1.2345;
    let xform = |p: Vec3| rotate_xyz(p, axis, angle) + shift;

    let rec_coords_xf: Vec<Vec3> = rec.frame.coords.iter().map(|&p| xform(p)).collect();
    let lig_coords_xf: Vec<Vec3> = coords.iter().map(|&p| xform(p)).collect();
    let rec_xf = ReceptorChemCache::build(
        rec.topology.clone(),
        &rec_coords_xf,
        HydrogenGeometryMode::Explicit,
        8.0,
    )
    .unwrap();
    let eval_xf = PreparedEmpiricalEvaluator::new(
        &rec_xf,
        &lig,
        prof.clone(),
        HydrogenGeometryMode::Explicit,
    )
    .unwrap();
    let b_xf = eval_xf
        .evaluate_energy(&lig_coords_xf, None, &mut scratch)
        .unwrap();
    assert!(
        (b_binned.empirical_total - b_xf.empirical_total).abs() < 1e-11,
        "SE(3) invariance failed: {} vs {}",
        b_binned.empirical_total,
        b_xf.empirical_total
    );

    // Flip ring normal sign by reversing ring atom order
    let mut lig_rev = lig.clone();
    let r = &mut lig_rev.rings[0];
    r.atoms[..usize::from(r.len)].reverse();
    let eval_rev =
        PreparedEmpiricalEvaluator::new(&rec, &lig_rev, prof, HydrogenGeometryMode::Explicit)
            .unwrap();
    let b_rev = eval_rev
        .evaluate_energy(&coords, None, &mut scratch)
        .unwrap();
    assert!((b_binned.pi_parallel - b_rev.pi_parallel).abs() < 1e-12);
    assert!((b_binned.pi_tshaped - b_rev.pi_tshaped).abs() < 1e-12);
    assert!((b_binned.cation_pi - b_rev.cation_pi).abs() < 1e-12);
}

#[test]
fn degenerate_ring_and_invalid_inputs_fail_safely() {
    let (rec, mut lig, mut coords) = build_rich_pair(HydrogenGeometryMode::Explicit);
    // Make ligand ring collinear (zero area)
    for (k, &idx) in lig.rings[0].atoms.iter().enumerate() {
        coords[idx] = Vec3::new(3.0 + 0.5 * k as f64, 0.0, 2.0);
    }
    let prof = EmpiricalScoringProfile::pure_v1();
    let eval =
        PreparedEmpiricalEvaluator::new(&rec, &lig, prof.clone(), HydrogenGeometryMode::Explicit)
            .unwrap();
    let mut scratch = EmpiricalEvalScratch::new(&lig);
    let b = eval.evaluate_energy(&coords, None, &mut scratch).unwrap();
    assert!(b.valid && b.empirical_total.is_finite());
    assert!(b.degenerate_ring_count >= 1);
    assert_eq!(b.pi_parallel, 0.0);
    assert_eq!(b.pi_tshaped, 0.0);

    // NaN coordinate must fail explicitly
    coords[0].x = f64::NAN;
    assert!(eval.evaluate_energy(&coords, None, &mut scratch).is_err());

    // Incompatible profile (vdw + Vina base without flag) must fail
    let mut bad = EmpiricalScoringProfile::rank_v1();
    bad.weights.vdw = 1.0;
    assert!(bad.validate().is_err());

    // Unknown artifact key must fail
    assert!(EmpiricalScoringProfile::from_kv_artifact("not_a_real_key = 1.0").is_err());

    // Embedded P4 fitted artifact loads, validates, and matches Python formula.
    let fitted = EmpiricalScoringProfile::rank_v2_fitted().expect("rank_v2_fitted must load");
    assert_eq!(fitted.profile_id, "empirical-rank-v2-fitted");
    assert_eq!(fitted.base_profile, Some(ScorerProfileId::Vina));
    assert!(fitted.weights.base_inter == 1.0);
    assert!(fitted.weights.buried_polar == 0.0);
    assert!(fitted.parameter_hash().len() == 64);

    // Sparse core_v1 profile validates and has deterministic hash.
    let core = EmpiricalScoringProfile::core_v1();
    core.validate().expect("core_v1 must validate");
    assert_eq!(core.profile_id, "empirical-core-v1");
    assert_eq!(
        core.parameter_hash(),
        EmpiricalScoringProfile::core_v1().parameter_hash()
    );
    assert_eq!(core.weights.hbond, 0.0);
    assert_eq!(core.weights.pi_parallel, 0.0);
    assert_eq!(core.weights.ionic_attract, 0.6);
    assert_eq!(core.weights.hydrophobic_sat, 0.15);
    assert_eq!(core.weights.halogen_bond, 0.3);
    lig.rings.clear();
}

#[test]
fn empirical_pose_evaluator_matches_central_finite_differences_across_dofs() {
    use crate::{MolecularSystem, SearchBox, VinaPairScorer, XsSiteTemplate};
    use fd_core::{MolecularKinematics, Pose, TorsionJoint, UnitQuaternion};

    let (rec, lig, coords) = build_rich_pair(HydrogenGeometryMode::Explicit);
    let rec_sites: Vec<(Vec3, XsSiteTemplate)> = rec
        .topology
        .atoms
        .iter()
        .zip(&rec.frame.coords)
        .filter_map(|(a, &pos)| {
            let xs = a.xs_type?;
            let id = ScorerSiteType::ALL.iter().position(|&s| s == xs)? as u8;
            Some((pos, XsSiteTemplate::from_type_id(a.atom_index, id).unwrap()))
        })
        .collect();
    let lig_sites: Vec<XsSiteTemplate> = lig
        .atoms
        .iter()
        .filter_map(|a| {
            let xs = a.xs_type?;
            let id = ScorerSiteType::ALL.iter().position(|&s| s == xs)? as u8;
            Some(XsSiteTemplate::from_type_id(a.atom_index, id).unwrap())
        })
        .collect();
    // Pick a valid non-adjacent intramolecular pair and a torsion joint rotating
    // the trailing atoms (halogen/hydrophobic/polar tail) so all 7 pose DOFs
    // (3 translation + 3 SO(3) rotation + 1 torsion) have nonzero gradients.
    let intra_pairs = vec![(0, lig_sites.len() - 1), (1, lig_sites.len() - 2)];
    let pivot = coords[0];
    let n = coords.len();
    let axis_parent = 0usize;
    let axis_child = 1usize;
    let moving: Vec<usize> = (2..n).collect();
    let joint = TorsionJoint {
        parent_atom: axis_parent,
        child_atom: axis_child,
        moving_atoms: moving,
    };
    let kinematics = MolecularKinematics::new(coords.clone(), pivot, vec![joint]).unwrap();
    let system = MolecularSystem {
        receptor_sites: rec_sites,
        ligand_sites: lig_sites,
        intra_pairs,
        kinematics,
        scorer: VinaPairScorer::for_profile(ScorerProfileId::Vina),
        search_box: SearchBox::new(Vec3::new(1.0, 0.5, 1.5), Vec3::new(10.0, 10.0, 10.0)).unwrap(),
    };

    // Reject profiles with non-zero buried_polar (approximate gradient).
    let mut with_buried = EmpiricalScoringProfile::rank_v1();
    assert!(with_buried.weights.buried_polar > 0.0);
    assert!(PreparedEmpiricalPoseEvaluator::new(
        &system,
        &rec,
        &lig,
        with_buried.clone(),
        HydrogenGeometryMode::Explicit,
    )
    .is_err());
    with_buried.weights.buried_polar = 0.0;

    // Non-trivial pose away from identity SO(3) origin so the left Jacobian is exercised.
    let pose = Pose {
        translation: Vec3::new(0.18, -0.11, 0.24),
        orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.25, -0.35, 0.15)).unwrap(),
        torsions: vec![0.37],
    };

    let mut scaled_inter = EmpiricalScoringProfile::core_v1();
    scaled_inter.weights.base_inter = 0.85;
    scaled_inter.weights.base_intra = 0.4;

    let mut vinardo = system.clone();
    vinardo.scorer = VinaPairScorer::for_profile(ScorerProfileId::Vinardo);
    for site in vinardo
        .ligand_sites
        .iter_mut()
        .chain(vinardo.receptor_sites.iter_mut().map(|(_, site)| site))
    {
        *site = XsSiteTemplate::from_type_id_with_profile(
            site.atom_index,
            site.xs_type_id,
            ScorerProfileId::Vinardo,
        )
        .unwrap();
    }
    let mut no_intra = EmpiricalScoringProfile::core_v2();
    no_intra.include_base_intra = false;
    let profiles = [
        ("core_v2_blend", EmpiricalScoringProfile::core_v2()),
        ("core_v2_no_intra", no_intra),
        ("core_v1", EmpiricalScoringProfile::core_v1()),
        (
            "rank_v2_fitted",
            EmpiricalScoringProfile::rank_v2_fitted().unwrap(),
        ),
        ("scaled_inter_intra", scaled_inter),
        ("rank_v1_no_buried", with_buried),
    ];

    let h = 1e-6;
    for (label, profile) in profiles {
        let blend = profile.uses_vinardo_blend();
        let eval = PreparedEmpiricalPoseEvaluator::new(
            &system,
            &rec,
            &lig,
            profile,
            HydrogenGeometryMode::Explicit,
        )
        .unwrap();
        let eval = if blend {
            eval.with_vinardo_system(&vinardo).unwrap()
        } else {
            eval
        };
        let mut scratch = EmpiricalPoseEvalScratch::new(&lig);
        let base = eval
            .evaluate_pose_with_scratch(&pose, &mut scratch)
            .unwrap();
        assert_eq!(base.param_gradient.len(), pose.dof());
        let mut max_abs = 0.0_f64;
        let mut max_rel = 0.0_f64;
        for d in 0..pose.dof() {
            let mut dp = vec![0.0; pose.dof()];
            dp[d] = h;
            let mut dm = vec![0.0; pose.dof()];
            dm[d] = -h;
            let ep = eval
                .evaluate_pose_with_scratch(&pose.retract(&dp).unwrap(), &mut scratch)
                .unwrap()
                .total_objective;
            let em = eval
                .evaluate_pose_with_scratch(&pose.retract(&dm).unwrap(), &mut scratch)
                .unwrap()
                .total_objective;
            let fd = (ep - em) / (2.0 * h);
            let an = base.param_gradient[d];
            let abs = (an - fd).abs();
            let rel = abs / an.abs().max(fd.abs()).max(1.0);
            max_abs = max_abs.max(abs);
            max_rel = max_rel.max(rel);
            assert!(
                abs <= 1e-5 || rel <= 1e-5,
                "{label} dof {d}: analytic={an:.12e} fd={fd:.12e} abs={abs:.3e} rel={rel:.3e}"
            );
        }
        assert!(
            max_abs.is_finite() && max_rel.is_finite(),
            "{label}: non-finite error"
        );
    }
}

#[test]
fn r2_pb_wall_radii_and_central_fd_gradient() {
    let mut rec_topo = StaticChemTopology::empty(HydrogenGeometryMode::Explicit);
    // Atom 0: receptor oxygen (non-metal vdW 1.55 A); Atom 1: receptor Zn (covalent 1.22 A)
    rec_topo.atoms.push(synthetic_atom(
        0,
        ChemElement::O,
        Some(ScorerSiteType::OA),
        0.0,
        false,
        true,
    ));
    let mut zn = synthetic_atom(
        1,
        ChemElement::Metal,
        Some(ScorerSiteType::MetD),
        0.0,
        true,
        false,
    );
    zn.metal_kind = Some(MetalKind::TransitionDivalent { is_zinc: true });
    zn.pb_vdw_radius = 2.10;
    zn.pb_cov_radius = 1.22;
    rec_topo.atoms.push(zn);
    rec_topo.metals.push(MetalSite {
        atom_index: 1,
        kind: MetalKind::TransitionDivalent { is_zinc: true },
        cn_prot: 0.0,
        open_face_norm: 0.0,
        vacancy: 0.0,
    });
    let rec_coords = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(10.0, 0.0, 0.0)];
    let rec_cache =
        ReceptorChemCache::build(rec_topo, &rec_coords, HydrogenGeometryMode::Explicit, 8.0)
            .unwrap();

    let mut lig_topo = StaticChemTopology::empty(HydrogenGeometryMode::Explicit);
    lig_topo.atoms.push(synthetic_atom(
        0,
        ChemElement::O,
        Some(ScorerSiteType::OA),
        0.0,
        false,
        true,
    ));
    lig_topo.atoms.push(synthetic_atom(
        1,
        ChemElement::O,
        Some(ScorerSiteType::OA),
        0.0,
        false,
        true,
    ));

    // Atom 0: O-O at 2.15 A -> r_sum = 3.10 -> rho = 0.6935 < 0.78 -> wall > 0.
    // Atom 1: Zn-O at 2.05 A -> covalent r_sum = 1.22 + 0.66 = 1.88 -> rho = 1.09 >> 0.78 -> wall == 0!
    let lig_coords = vec![Vec3::new(2.15, 0.12, -0.07), Vec3::new(12.05, 0.0, 0.0)];
    let mut frame = DynamicChemFrame::allocate_for(&lig_topo);
    frame
        .update_from_coords(&lig_topo, &lig_coords, HydrogenGeometryMode::Explicit)
        .unwrap();
    let mut scratch = terms::TermScratch::default();
    let mut grad = vec![Vec3::ZERO; 2];
    let mut profile = EmpiricalScoringProfile::pure_v1();
    profile.weights = EmpiricalTermWeights::default();
    profile.weights.pb_wall = 1.0;
    let wall = PreparedEmpiricalEvaluator::new(
        &rec_cache,
        &lig_topo,
        profile,
        HydrogenGeometryMode::Explicit,
    )
    .unwrap();
    check_fd_grad("pb_wall", &wall, &lig_coords, 1e-6, 1e-6, 1e-5);
    let (e0, rho0) = terms::eval_pb_wall(
        &rec_cache,
        &lig_topo,
        &frame,
        0.78,
        false,
        &mut scratch,
        Some(&mut grad),
    );
    assert!(
        e0 > 0.0,
        "expected positive Pauli wall for 2.15 A O-O clash"
    );
    assert!(rho0 < 0.72);
    assert_eq!(
        grad[1],
        Vec3::ZERO,
        "2.05 A Zn-O coordination must NOT trigger PB covalent wall"
    );

    // Central finite-difference check on atom 0
    let h = 1e-6;
    for axis in 0..3 {
        let mut p_plus = lig_coords.clone();
        let mut p_minus = lig_coords.clone();
        match axis {
            0 => {
                p_plus[0].x += h;
                p_minus[0].x -= h;
            }
            1 => {
                p_plus[0].y += h;
                p_minus[0].y -= h;
            }
            _ => {
                p_plus[0].z += h;
                p_minus[0].z -= h;
            }
        }
        frame
            .update_from_coords(&lig_topo, &p_plus, HydrogenGeometryMode::Explicit)
            .unwrap();
        let (ep, _) = terms::eval_pb_wall(
            &rec_cache,
            &lig_topo,
            &frame,
            0.78,
            false,
            &mut scratch,
            None,
        );
        frame
            .update_from_coords(&lig_topo, &p_minus, HydrogenGeometryMode::Explicit)
            .unwrap();
        let (em, _) = terms::eval_pb_wall(
            &rec_cache,
            &lig_topo,
            &frame,
            0.78,
            false,
            &mut scratch,
            None,
        );
        let fd = (ep - em) / (2.0 * h);
        let an = [grad[0].x, grad[0].y, grad[0].z][axis];
        assert!(
            (an - fd).abs() < 1e-5,
            "pb_wall axis {axis}: an={an:.10} fd={fd:.10}"
        );
    }
}

#[test]
fn r3_metal_coord_vacancy_open_face_guard_saturation_and_fd_gradient() {
    // 1. Symmetrically enclosed tetrahedral ZnCys4 -> vacancy == 0.0!
    let mut enc_topo = StaticChemTopology::empty(HydrogenGeometryMode::Explicit);
    let mut zn = synthetic_atom(
        0,
        ChemElement::Metal,
        Some(ScorerSiteType::MetD),
        0.0,
        true,
        false,
    );
    zn.metal_kind = Some(MetalKind::TransitionDivalent { is_zinc: true });
    enc_topo.atoms.push(zn);
    enc_topo.metals.push(MetalSite {
        atom_index: 0,
        kind: MetalKind::TransitionDivalent { is_zinc: true },
        cn_prot: 0.0,
        open_face_norm: 0.0,
        vacancy: 0.0,
    });
    let tet = [
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(-1.0, 1.0, -1.0),
        Vec3::new(-1.0, -1.0, 1.0),
    ];
    let mut enc_coords = vec![Vec3::ZERO];
    for (k, v) in tet.iter().enumerate() {
        enc_topo.atoms.push(synthetic_atom(
            k + 1,
            ChemElement::S,
            Some(ScorerSiteType::SP),
            0.0,
            false,
            false,
        ));
        enc_coords.push(v.try_normalize(1e-12).unwrap() * 2.30);
    }
    let enc_cache =
        ReceptorChemCache::build(enc_topo, &enc_coords, HydrogenGeometryMode::Explicit, 8.0)
            .unwrap();
    assert_eq!(
        enc_cache.metals[0].vacancy, 0.0,
        "symmetrically enclosed ZnCys4 must have zero vacancy"
    );

    // 2. Catalytic His2 + bidentate Glu Zn (4 receptor ligators on one hemisphere) -> open_face_norm >= 0.35, vacancy == 1.0!
    let mut cat_topo = StaticChemTopology::empty(HydrogenGeometryMode::Explicit);
    cat_topo.atoms.push(zn);
    cat_topo.metals.push(MetalSite {
        atom_index: 0,
        kind: MetalKind::TransitionDivalent { is_zinc: true },
        cn_prot: 0.0,
        open_face_norm: 0.0,
        vacancy: 0.0,
    });
    let hemi = [
        (ChemElement::N, Vec3::new(-1.0, 0.7, 0.7), 2.05),
        (ChemElement::N, Vec3::new(-1.0, -0.7, 0.7), 2.05),
        (ChemElement::O, Vec3::new(-1.0, 0.5, -0.7), 2.05),
        (ChemElement::O, Vec3::new(-1.0, -0.5, -0.7), 2.20),
    ];
    let mut cat_coords = vec![Vec3::ZERO];
    for (k, &(el, dir, dist)) in hemi.iter().enumerate() {
        cat_topo.atoms.push(synthetic_atom(
            k + 1,
            el,
            Some(ScorerSiteType::OA),
            0.0,
            false,
            true,
        ));
        cat_coords.push(dir.try_normalize(1e-12).unwrap() * dist);
    }
    let cat_cache =
        ReceptorChemCache::build(cat_topo, &cat_coords, HydrogenGeometryMode::Explicit, 8.0)
            .unwrap();
    assert!(cat_cache.metals[0].open_face_norm > 0.35);
    assert!(
        (cat_cache.metals[0].vacancy - 1.0).abs() < 1e-6,
        "catalytic 4-coord open-face Zn should expand to CN_max=5 (vacancy=1.0), got {}",
        cat_cache.metals[0].vacancy
    );

    // 3. Evaluate ligand chelating oxygen + FD gradient check in transition slope (r = 2.62 A)
    let mut lig_topo = StaticChemTopology::empty(HydrogenGeometryMode::Explicit);
    lig_topo.atoms.push(synthetic_atom(
        0,
        ChemElement::O,
        Some(ScorerSiteType::OA),
        0.0,
        false,
        true,
    ));
    lig_topo.metal_ligators.push(MetalLigatorSite {
        atom_index: 0,
        element: ChemElement::O,
        weight: 1.0,
    });
    let lig_coords = vec![Vec3::new(2.55, 0.45, -0.35)];
    let mut frame = DynamicChemFrame::allocate_for(&lig_topo);
    frame
        .update_from_coords(&lig_topo, &lig_coords, HydrogenGeometryMode::Explicit)
        .unwrap();
    let mut grad = vec![Vec3::ZERO; 1];
    let mut profile = EmpiricalScoringProfile::pure_v1();
    profile.weights = EmpiricalTermWeights::default();
    profile.weights.metal_coord = 1.0;
    let metal = PreparedEmpiricalEvaluator::new(
        &cat_cache,
        &lig_topo,
        profile,
        HydrogenGeometryMode::Explicit,
    )
    .unwrap();
    check_fd_grad("metal_coord", &metal, &lig_coords, 1e-6, 1e-6, 1e-5);
    let (e0, cnt) = terms::eval_metal_coord(&cat_cache, &lig_topo, &frame, Some(&mut grad));
    assert!(e0 < 0.0 && cnt == 1);
    let keys = super::metal26::metal_keys(&cat_cache, &lig_topo, &lig_coords).unwrap();
    assert_eq!(keys[0].to_bits(), e0.to_bits());
    assert_eq!(keys[2], keys[0]); // No competing metal site.
    assert!(keys[1] > keys[0] && keys[1] <= 0.0);
    let blocked = super::metal26::metal_keys(&cat_cache, &lig_topo, &cat_coords[1..2]).unwrap();
    assert!(blocked[0] < 0.0);
    assert_eq!(blocked[4], 0.0); // An existing receptor atom occupies this direction.
    let mut bridge = cat_cache.clone();
    let mut second = bridge.metals[0];
    second.atom_index = bridge.frame.coords.len();
    bridge.frame.coords.push(lig_coords[0] * 2.0);
    bridge.metals.push(second);
    let shared = super::metal26::metal_keys(&bridge, &lig_topo, &lig_coords).unwrap();
    assert_eq!(shared[0], 2.0 * e0);
    assert!(shared[2] > shared[0] && shared[2] < 0.0);
    let h = 1e-6;
    for axis in 0..3 {
        let mut pp = lig_coords.clone();
        let mut pm = lig_coords.clone();
        match axis {
            0 => {
                pp[0].x += h;
                pm[0].x -= h;
            }
            1 => {
                pp[0].y += h;
                pm[0].y -= h;
            }
            _ => {
                pp[0].z += h;
                pm[0].z -= h;
            }
        }
        frame
            .update_from_coords(&lig_topo, &pp, HydrogenGeometryMode::Explicit)
            .unwrap();
        let (ep, _) = terms::eval_metal_coord(&cat_cache, &lig_topo, &frame, None);
        frame
            .update_from_coords(&lig_topo, &pm, HydrogenGeometryMode::Explicit)
            .unwrap();
        let (em, _) = terms::eval_metal_coord(&cat_cache, &lig_topo, &frame, None);
        let fd = (ep - em) / (2.0 * h);
        let an = [grad[0].x, grad[0].y, grad[0].z][axis];
        assert!(
            (an - fd).abs() < 1e-5,
            "metal_coord axis {axis}: an={an:.10} fd={fd:.10}"
        );
    }

    // 4. Strictly inert (0.0) on non-metal receptors
    let (non_metal_rec, non_metal_lig, nm_coords) = build_rich_pair(HydrogenGeometryMode::Explicit);
    let mut nm_frame = DynamicChemFrame::allocate_for(&non_metal_lig);
    nm_frame
        .update_from_coords(&non_metal_lig, &nm_coords, HydrogenGeometryMode::Explicit)
        .unwrap();
    let (e_nm, c_nm) = terms::eval_metal_coord(&non_metal_rec, &non_metal_lig, &nm_frame, None);
    assert_eq!(e_nm, 0.0);
    assert_eq!(c_nm, 0);
}

#[test]
fn r4_hbond_geom_resid_nonnegative_and_central_fd_gradient() {
    let (rec, lig, coords) = build_rich_pair(HydrogenGeometryMode::Explicit);
    let mut prof = EmpiricalScoringProfile::pure_v1();
    prof.weights = EmpiricalTermWeights::default();
    prof.weights.hbond_geom_resid = 0.5;
    let eval =
        PreparedEmpiricalEvaluator::new(&rec, &lig, prof, HydrogenGeometryMode::Explicit).unwrap();
    let mut scratch = EmpiricalEvalScratch::new(&lig);
    let mut grad = vec![Vec3::ZERO; lig.atoms.len()];
    let res = eval
        .evaluate_energy_and_gradient(&coords, None, &mut scratch, &mut grad)
        .unwrap();
    check_fd_grad("hbond_geom_resid", &eval, &coords, 1e-6, 1e-6, 1e-5);
    assert!(res.hbond_geom_resid >= 0.0);
    assert!(res.empirical_total >= 0.0);

    let h = 1e-6;
    for i in 0..lig.atoms.len() {
        for axis in 0..3 {
            let mut pp = coords.clone();
            let mut pm = coords.clone();
            match axis {
                0 => {
                    pp[i].x += h;
                    pm[i].x -= h;
                }
                1 => {
                    pp[i].y += h;
                    pm[i].y -= h;
                }
                _ => {
                    pp[i].z += h;
                    pm[i].z -= h;
                }
            }
            let ep = eval
                .evaluate_energy(&pp, None, &mut scratch)
                .unwrap()
                .empirical_total;
            let em = eval
                .evaluate_energy(&pm, None, &mut scratch)
                .unwrap()
                .empirical_total;
            let fd = (ep - em) / (2.0 * h);
            let an = [grad[i].x, grad[i].y, grad[i].z][axis];
            assert!(
                (an - fd).abs() < 1e-5,
                "hbond_geom_resid atom {i} axis {axis}: an={an:.10} fd={fd:.10}"
            );
        }
    }
}
