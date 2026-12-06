use fd_core::Vec3;
use fd_cuda::{ad4, CudaSession};
use fd_scoring::ad4::{Ad4AtomType, Ad4Profile, Ad4Site, Ad4Terms};

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ad4_components_and_gradients_match_fp64_for_charged_and_hbond_pairs() {
    use Ad4AtomType::*;
    let session = CudaSession::new(0).unwrap();
    let shift = Vec3::new(1e9, -1e9, 5e8);
    let site = |x, y, z, atom_type, charge| Ad4Site {
        position: Vec3::new(x, y, z) + shift,
        atom_type,
        charge,
    };
    let mut receptor = vec![site(0.0, 0.0, 0.0, OA, -0.45), site(-1.0, 0.5, 1.0, C, 0.2)];
    // Dense contacts exercise all four warps and the next 128-site stride.
    receptor.extend((0..130).map(|i| {
        site(
            f64::from(i % 5) * 0.25,
            -2.5 - f64::from(i / 5 % 5) * 0.25,
            f64::from(i / 25) * 0.25,
            C,
            0.125,
        )
    }));
    let ligand = [
        site(1.95, 0.0, 0.0, HD, 0.4),
        site(3.125, 1.5, 0.5, N, -0.3),
        site(8.0, 0.0, 0.0, Cl, 0.0),
    ];
    let profile = Ad4Profile::default();
    let result =
        ad4::evaluate_direct(&session, &receptor, &ligand, &[(0, 2), (1, 2)], &profile).unwrap();
    let mut inter = Ad4Terms::default();
    let mut intra = Ad4Terms::default();
    let mut gradient = [Vec3::ZERO; 3];
    let add = |sum: &mut Ad4Terms, t: Ad4Terms| {
        sum.vdw += t.vdw;
        sum.hbond += t.hbond;
        sum.elec += t.elec;
        sum.desolv += t.desolv;
    };
    for (i, a) in ligand.iter().enumerate() {
        for b in &receptor {
            let pair = profile.evaluate(a, b).unwrap();
            add(&mut inter, pair.terms);
            gradient[i] = gradient[i] + pair.gradient_left;
        }
    }
    for (i, j) in [(0, 2), (1, 2)] {
        let pair = profile.evaluate(&ligand[i], &ligand[j]).unwrap();
        add(&mut intra, pair.terms);
        gradient[i] = gradient[i] + pair.gradient_left;
        gradient[j] = gradient[j] + pair.gradient_right;
    }
    let close = |a: f64, b: f64| assert!((a - b).abs() < 3e-5 + 4e-5 * b.abs(), "{a} vs {b}");
    for (gpu, cpu) in [(result.inter, inter), (result.intra, intra)] {
        close(gpu.vdw, cpu.vdw);
        close(gpu.hbond, cpu.hbond);
        close(gpu.elec, cpu.elec);
        close(gpu.desolv, cpu.desolv);
    }
    for (g, r) in result.gradients.iter().zip(gradient) {
        close(g.x, r.x);
        close(g.y, r.y);
        close(g.z, r.z);
    }
    assert!(ad4::evaluate_direct(&session, &receptor, &[receptor[0]], &[], &profile).is_err());
}
