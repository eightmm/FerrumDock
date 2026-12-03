use fd_core::Vec3;
use fd_scoring::ferrum::{
    evaluate_s0, evaluate_s1, FerrumAtom, IntraPair, IntraScale, S1_PROFILE_ID,
};
use fd_scoring::ferrum_interactions::{
    evaluate, ChargeGroup, HbondFeatures, HbondSite, InteractionFeatures,
};

fn atom(z: u8, x: f64, y: f64, z_coord: f64) -> FerrumAtom {
    FerrumAtom {
        atomic_number: z,
        position: Vec3::new(x, y, z_coord),
    }
}

fn close(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs())),
        "{a} vs {b}"
    );
}

#[test]
fn uff_minimum_and_cutoffs() {
    let rec = [atom(6, 0.0, 0.0, 0.0)];
    let r = (3.851_f64.powi(2) - 0.75_f64.powi(2)).sqrt();
    let e = evaluate_s0(&rec, &[atom(6, r, 0.0, 0.0)], &[]).unwrap();
    close(e.terms.inter_lj_repulsive, 0.105, 1e-12);
    close(e.terms.inter_lj_attractive, -0.210, 1e-12);
    close(e.terms.total(), -0.105, 1e-12);
    close(e.ligand_gradients[0].x, 0.0, 1e-12);
    let clash = evaluate_s0(&rec, &[atom(6, 2.0, 0.0, 0.0)], &[]).unwrap();
    assert!(clash.terms.inter_steric_barrier > 0.0);
    assert!(clash.ligand_gradients[0].x < 0.0);
    let far = evaluate_s0(&rec, &[atom(6, 8.0, 0.0, 0.0)], &[]).unwrap();
    assert_eq!(far.terms.total(), 0.0);
    assert_eq!(far.ligand_gradients[0], Vec3::ZERO);
}

#[test]
fn physical_gradient_and_rotation() {
    let rec = [atom(6, 0.0, 0.0, 0.0)];
    for r in [1.8, 2.8, 3.1, 3.8, 6.5, 7.9, 8.1] {
        let lig = [atom(8, r, 0.0, 0.0)];
        let e = evaluate_s0(&rec, &lig, &[]).unwrap();
        let h = 1e-6;
        let value = |x| {
            evaluate_s0(&rec, &[atom(8, x, 0.0, 0.0)], &[])
                .unwrap()
                .terms
                .total()
        };
        close(
            e.ligand_gradients[0].x,
            (value(r + h) - value(r - h)) / (2.0 * h),
            2e-6,
        );
        let rotated = evaluate_s0(
            &[atom(6, 1.0, 2.0, 3.0)],
            &[atom(8, 1.0, 2.0 + r, 3.0)],
            &[],
        )
        .unwrap();
        close(e.terms.total(), rotated.terms.total(), 1e-10);
        close(
            e.ligand_gradients[0].x,
            rotated.ligand_gradients[0].y,
            1e-10,
        );
    }
}

#[test]
fn intra_scale_and_rejections() {
    let rec = [atom(6, 100.0, 0.0, 0.0)];
    let lig = [atom(6, 0.0, 0.0, 0.0), atom(8, 3.0, 0.0, 0.0)];
    let full_pair = IntraPair {
        a: 0,
        b: 1,
        scale: IntraScale::Nonbonded,
    };
    let half_pair = IntraPair {
        scale: IntraScale::OneFour,
        ..full_pair
    };
    let full = evaluate_s0(&rec, &lig, &[full_pair]).unwrap();
    let half = evaluate_s0(&rec, &lig, &[half_pair]).unwrap();
    close(half.terms.total(), 0.5 * full.terms.total(), 1e-12);
    close(
        half.ligand_gradients[1].x,
        0.5 * full.ligand_gradients[1].x,
        1e-12,
    );
    assert_eq!(half.ligand_gradients[0], -half.ligand_gradients[1]);
    assert!(evaluate_s0(&rec, &lig, &[full_pair, half_pair]).is_err());
    assert!(evaluate_s0(&rec, &[atom(30, 0.0, 0.0, 0.0)], &[]).is_err());
    assert!(evaluate_s0(&lig[..1], &lig[..1], &[]).is_err());
}

#[test]
fn hydrophobic_saturation_charge_sign_and_gradients() {
    let rec = [atom(6, 0.0, 0.0, 0.0), atom(6, 0.0, 0.1, 0.0)];
    let lig = [atom(6, 4.0, 0.0, 0.0), atom(7, 4.0, 1.0, 0.0)];
    let rf = InteractionFeatures {
        hydrophobes: vec![0, 1],
        charge_groups: vec![ChargeGroup {
            members: vec![(0, 1.0)],
            charge: -1,
        }],
        ..Default::default()
    };
    let lf = InteractionFeatures {
        hydrophobes: vec![0],
        charge_groups: vec![ChargeGroup {
            members: vec![(0, 0.25), (1, 0.75)],
            charge: 1,
        }],
        ..Default::default()
    };
    let result = evaluate(&rec, &lig, &rf, &lf).unwrap();
    assert!(result.hydrophobic > -0.25 && result.hydrophobic < 0.0);
    assert!(result.screened_formal_charge < 0.0);
    let mut positive = rf.clone();
    positive.charge_groups[0].charge = 1;
    close(
        evaluate(&rec, &lig, &positive, &lf)
            .unwrap()
            .screened_formal_charge,
        -result.screened_formal_charge,
        1e-12,
    );
    let h = 1e-6;
    for i in 0..lig.len() {
        let value = |delta| {
            let mut changed = lig;
            changed[i].position.x += delta;
            let e = evaluate(&rec, &changed, &rf, &lf).unwrap();
            e.hydrophobic + e.screened_formal_charge
        };
        close(
            result.ligand_gradients[i].x,
            (value(h) - value(-h)) / (2.0 * h),
            2e-6,
        );
    }
    let mut invalid = lf.clone();
    invalid.charge_groups[0].members[0].1 = 0.1;
    assert!(evaluate(&rec, &lig, &rf, &invalid).is_err());
}

fn site(atom: usize, neighbors: &[usize], target_cosine: f64) -> HbondSite {
    HbondSite {
        atom,
        neighbors: neighbors.to_vec(),
        target_cosine,
    }
}

/// Two idealized H-bonds, perturbed so the cone gates sit on their slopes:
/// a ligand donor (N0, neighbors C1/C2) to a receptor acceptor (O1, neighbor
/// C0), and a receptor donor (N3, neighbors C2/C4) to a ligand acceptor (O3,
/// neighbor C4). Receptor C5 touches ligand C1 hydrophobically; O1 (-1) and
/// N0 (+1) form a screened charge pair.
fn hbond_fixture() -> (
    Vec<FerrumAtom>,
    Vec<FerrumAtom>,
    InteractionFeatures,
    InteractionFeatures,
) {
    let rec = vec![
        atom(6, -1.21, -0.03, 0.05),
        atom(8, 0.05, 0.0, -0.04),
        atom(6, -1.182, 0.72, 8.0),
        atom(7, 0.0, 0.0, 8.0),
        atom(6, 1.172, 0.7, 8.03),
        atom(6, 3.0, 6.4, 0.0),
        // A second, off-axis acceptor for the ligand donor (neighbor C7).
        atom(8, 0.27, 0.35, -2.08),
        atom(6, -0.23, -0.45, -2.88),
    ];
    let lig = vec![
        atom(7, 1.55, 2.431, 0.12),
        atom(6, 2.9, 2.611, -0.1),
        atom(6, 0.65, 3.774, 0.08),
        atom(8, -0.1, -2.78, 8.1),
        atom(6, 1.125, -3.565, 8.04),
        // A second, off-axis acceptor for the receptor donor (neighbor C4).
        atom(8, 2.06, -2.45, 8.0),
    ];
    let rf = InteractionFeatures {
        hydrophobes: vec![5],
        charge_groups: vec![ChargeGroup {
            members: vec![(1, 1.0)],
            charge: -1,
        }],
        hbond: HbondFeatures {
            donors: vec![site(3, &[2, 4], 1.0)],
            acceptors: vec![site(1, &[0], 0.5), site(6, &[7], 0.5)],
        },
    };
    let lf = InteractionFeatures {
        hydrophobes: vec![1],
        charge_groups: vec![ChargeGroup {
            members: vec![(0, 1.0)],
            charge: 1,
        }],
        hbond: HbondFeatures {
            donors: vec![site(0, &[1, 2], 1.0)],
            acceptors: vec![site(3, &[4], 0.5), site(5, &[4], 0.5)],
        },
    };
    (rec, lig, rf, lf)
}

#[test]
fn hydrogen_bond_terms_are_active_and_gradients_match_finite_differences() {
    let (rec, lig, rf, lf) = hbond_fixture();
    let e = evaluate(&rec, &lig, &rf, &lf).unwrap();
    // Both donor->acceptor and acceptor<-donor rows contribute, and the term
    // stays below the saturation bound of one epsilon per row.
    assert!(
        e.hydrogen_bond < -0.05,
        "H-bond term is inactive: {}",
        e.hydrogen_bond
    );
    assert!(e.hydrogen_bond > -2.0);
    // Disable each side and require its own non-zero contribution.
    let mut no_acceptors = lf.clone();
    no_acceptors.hbond.acceptors.clear();
    let donor_only = evaluate(&rec, &lig, &rf, &no_acceptors)
        .unwrap()
        .hydrogen_bond;
    let mut no_donors = lf.clone();
    no_donors.hbond.donors.clear();
    let acceptor_only = evaluate(&rec, &lig, &rf, &no_donors).unwrap().hydrogen_bond;
    assert!(
        donor_only < -0.01,
        "ligand donor row inactive: {donor_only}"
    );
    assert!(
        acceptor_only < -0.01,
        "receptor donor row inactive: {acceptor_only}"
    );
    close(donor_only + acceptor_only, e.hydrogen_bond, 1e-12);

    // Every ligand coordinate, including the neighbor atoms that define the
    // cone axes, against central differences, over several jittered poses. The
    // second partner per row exercises the multi-column soft-OR coefficient.
    let h = 1e-6;
    let mut worst: f64 = 0.0;
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut jitter = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 0.3
    };
    for pose in 0..8 {
        let lig: Vec<FerrumAtom> = if pose == 0 {
            lig.clone()
        } else {
            lig.iter()
                .map(|a| FerrumAtom {
                    position: a.position + Vec3::new(jitter(), jitter(), jitter()),
                    ..*a
                })
                .collect()
        };
        let e = evaluate(&rec, &lig, &rf, &lf).unwrap();
        assert!(
            e.hydrogen_bond < -0.01,
            "pose {pose}: inactive {}",
            e.hydrogen_bond
        );
        let total = |ligand: &[FerrumAtom]| {
            let e = evaluate(&rec, ligand, &rf, &lf).unwrap();
            e.hydrophobic + e.hydrogen_bond + e.screened_formal_charge
        };
        for i in 0..lig.len() {
            for axis in 0..3 {
                let shifted = |delta: f64| {
                    let mut changed = lig.clone();
                    match axis {
                        0 => changed[i].position.x += delta,
                        1 => changed[i].position.y += delta,
                        _ => changed[i].position.z += delta,
                    }
                    total(&changed)
                };
                let numeric = (shifted(h) - shifted(-h)) / (2.0 * h);
                let g = e.ligand_gradients[i];
                let analytic = [g.x, g.y, g.z][axis];
                worst = worst.max((analytic - numeric).abs());
                close(analytic, numeric, 1e-6);
            }
        }
    }
    println!("hbond+hydrophobic+charge worst FD error over 8 poses {worst:e}");
    assert!(worst < 1e-6, "worst finite-difference error {worst:e}");
    // The neighbor-defined axes carry real gradient (not only the site atom).
    assert!(e.ligand_gradients[1].norm() > 1e-4 && e.ligand_gradients[4].norm() > 1e-4);
}

#[test]
fn hydrogen_bond_terms_are_rigid_motion_invariant_and_fail_closed() {
    let (rec, lig, rf, lf) = hbond_fixture();
    let base = evaluate(&rec, &lig, &rf, &lf).unwrap();
    // Rotating the ligand about its donor without moving the receptor changes
    // geometry; translating everything together must not.
    let shift = Vec3::new(5.0, -3.0, 2.0);
    let move_all = |atoms: &[FerrumAtom]| -> Vec<FerrumAtom> {
        atoms
            .iter()
            .map(|a| FerrumAtom {
                position: a.position + shift,
                ..*a
            })
            .collect()
    };
    let moved = evaluate(&move_all(&rec), &move_all(&lig), &rf, &lf).unwrap();
    close(moved.hydrogen_bond, base.hydrogen_bond, 1e-10);
    // Beyond the 4.1 A cutoff the pair vanishes with zero gradient.
    let far: Vec<FerrumAtom> = lig
        .iter()
        .map(|a| FerrumAtom {
            position: a.position + Vec3::new(30.0, 0.0, 0.0),
            ..*a
        })
        .collect();
    let gone = evaluate(&rec, &far, &rf, &lf).unwrap();
    assert_eq!(gone.hydrogen_bond, 0.0);

    let mut bad = lf.clone();
    bad.hbond.donors[0].neighbors.clear();
    assert!(evaluate(&rec, &lig, &rf, &bad).is_err());
    let mut bad = lf.clone();
    bad.hbond.donors[0].neighbors = vec![0, 1];
    assert!(
        evaluate(&rec, &lig, &rf, &bad).is_err(),
        "site as its own neighbor"
    );
    let mut bad = lf.clone();
    bad.hbond.acceptors[0].target_cosine = 1.5;
    assert!(evaluate(&rec, &lig, &rf, &bad).is_err());
    let mut bad = lf.clone();
    bad.hbond.acceptors[0].atom = 99;
    assert!(evaluate(&rec, &lig, &rf, &bad).is_err());
    let mut bad = lf.clone();
    bad.hbond.acceptors.push(site(3, &[4], 0.5));
    assert!(
        evaluate(&rec, &lig, &rf, &bad).is_err(),
        "duplicate acceptor"
    );
}

#[test]
fn s1_is_s0_plus_interactions_with_matching_gradients() {
    let (rec, lig, rf, lf) = hbond_fixture();
    let pairs = [IntraPair {
        a: 1,
        b: 2,
        scale: IntraScale::Nonbonded,
    }];
    let s1 = evaluate_s1(&rec, &lig, &pairs, &rf, &lf).unwrap();
    let s0 = evaluate_s0(&rec, &lig, &pairs).unwrap();
    let interactions = evaluate(&rec, &lig, &rf, &lf).unwrap();
    assert_eq!(s1.terms.physical, s0.terms);
    close(
        s1.terms.total(),
        s0.terms.total()
            + interactions.hydrophobic
            + interactions.hydrogen_bond
            + interactions.screened_formal_charge,
        1e-12,
    );
    assert!(S1_PROFILE_ID.starts_with("ferrum-s1-"));
    for term in [
        s1.terms.hydrophobic,
        s1.terms.hydrogen_bond,
        s1.terms.screened_formal_charge,
        s1.terms.physical.inter_lj_attractive,
    ] {
        assert!(term != 0.0, "every S1 component is exercised");
    }
    // Total S1 gradient against central differences, every coordinate.
    let h = 1e-6;
    let mut worst: f64 = 0.0;
    for i in 0..lig.len() {
        for axis in 0..3 {
            let at = |delta: f64| {
                let mut changed = lig.clone();
                match axis {
                    0 => changed[i].position.x += delta,
                    1 => changed[i].position.y += delta,
                    _ => changed[i].position.z += delta,
                }
                evaluate_s1(&rec, &changed, &pairs, &rf, &lf)
                    .unwrap()
                    .terms
                    .total()
            };
            let numeric = (at(h) - at(-h)) / (2.0 * h);
            let g = s1.ligand_gradients[i];
            worst = worst.max(([g.x, g.y, g.z][axis] - numeric).abs());
        }
    }
    println!("S1 total worst FD error {worst:e}");
    assert!(worst < 1e-6, "worst S1 finite-difference error {worst:e}");
    // S1 without any features degenerates to S0.
    let empty = InteractionFeatures::default();
    let bare = evaluate_s1(&rec, &lig, &pairs, &empty, &empty).unwrap();
    assert_eq!(bare.terms.total(), s0.terms.total());
    assert_eq!(bare.ligand_gradients, s0.ligand_gradients);
}

/// Collinear geometry with the ligand donor's axis pointing away from the
/// receptor acceptor (cosine -1 on both cones), the pole of the gate.
fn pole_fixture(
    target: f64,
    offset: Vec3,
) -> (
    Vec<FerrumAtom>,
    Vec<FerrumAtom>,
    InteractionFeatures,
    InteractionFeatures,
) {
    let rec = vec![atom(8, 2.9, 0.0, 0.0), atom(6, 1.65, 0.0, 0.0)];
    let lig = vec![
        FerrumAtom {
            atomic_number: 7,
            position: Vec3::new(0.0, 0.0, 0.0) + offset,
        },
        atom(6, 1.4, 0.0, 0.0),
    ];
    let rf = InteractionFeatures {
        hbond: HbondFeatures {
            donors: vec![],
            acceptors: vec![site(0, &[1], target)],
        },
        ..Default::default()
    };
    let lf = InteractionFeatures {
        hbond: HbondFeatures {
            donors: vec![site(0, &[1], target)],
            acceptors: vec![],
        },
        ..Default::default()
    };
    (rec, lig, rf, lf)
}

#[test]
fn cone_gate_is_continuous_and_differentiable_at_the_cosine_poles() {
    for target in [-1.0, -0.9999, -0.99] {
        let energy = |offset: Vec3| {
            let (rec, lig, rf, lf) = pole_fixture(target, offset);
            evaluate(&rec, &lig, &rf, &lf).unwrap()
        };
        // Ideal alignment: unit gates give a full-strength bond (~ -1).
        let ideal = energy(Vec3::ZERO);
        if target == -1.0 {
            close(ideal.hydrogen_bond, -1.0, 1e-6);
        }
        assert!(
            ideal.hydrogen_bond < -0.99 || target > -1.0,
            "{target}: {}",
            ideal.hydrogen_bond
        );
        // A 1e-6 A lateral move changes the energy smoothly (no jump to 0).
        let nudged = energy(Vec3::new(0.0, 1e-6, 0.0));
        assert!(
            (nudged.hydrogen_bond - ideal.hydrogen_bond).abs() < 1e-6,
            "{target}: {} -> {}",
            ideal.hydrogen_bond,
            nudged.hydrogen_bond
        );
        // Analytic gradients against central differences, on and off axis.
        for offset in [
            Vec3::ZERO,
            Vec3::new(0.0, 0.3, 0.1),
            Vec3::new(0.2, -0.4, 0.3),
        ] {
            let (rec, lig, rf, lf) = pole_fixture(target, offset);
            let g = evaluate(&rec, &lig, &rf, &lf).unwrap().ligand_gradients;
            let h = 1e-6;
            for i in 0..lig.len() {
                for axis in 0..3 {
                    let at = |delta: f64| {
                        let mut changed = lig.clone();
                        match axis {
                            0 => changed[i].position.x += delta,
                            1 => changed[i].position.y += delta,
                            _ => changed[i].position.z += delta,
                        }
                        evaluate(&rec, &changed, &rf, &lf).unwrap().hydrogen_bond
                    };
                    let numeric = (at(h) - at(-h)) / (2.0 * h);
                    close([g[i].x, g[i].y, g[i].z][axis], numeric, 1e-6);
                }
            }
        }
    }
}
