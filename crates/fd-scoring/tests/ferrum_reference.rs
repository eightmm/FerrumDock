use fd_core::Vec3;
use fd_scoring::ferrum::{evaluate_s0, FerrumAtom, IntraPair, IntraScale};
use fd_scoring::ferrum_interactions::{evaluate, ChargeGroup, InteractionFeatures};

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
    };
    let lf = InteractionFeatures {
        hydrophobes: vec![0],
        charge_groups: vec![ChargeGroup {
            members: vec![(0, 0.25), (1, 0.75)],
            charge: 1,
        }],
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
