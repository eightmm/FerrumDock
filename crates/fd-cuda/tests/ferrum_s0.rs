use fd_core::Vec3;
use fd_cuda::{ferrum, CudaSession};
use fd_scoring::ferrum::{evaluate_s0, FerrumAtom, IntraPair, IntraScale, PhysicalTerms};

fn terms(t: PhysicalTerms) -> [f64; 5] {
    [
        t.inter_lj_repulsive,
        t.inter_lj_attractive,
        t.inter_steric_barrier,
        t.intra_lj_repulsive,
        t.intra_lj_attractive,
    ]
}

#[test]
#[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
fn live_ferrum_s0_terms_gradients_scales_cutoffs_and_failures() {
    let gpu = CudaSession::new(0).unwrap();
    let shift = Vec3::new(1e9, -1e9, 5e8);
    let atom = |atomic_number, x, y, z| FerrumAtom {
        atomic_number,
        position: Vec3::new(x, y, z) + shift,
    };
    let mut receptor = vec![atom(8, 0.0, 0.0, 0.0), atom(6, 1.25, 0.0, 2.0)];
    // Dense contacts exercise all four warps and the next 128-site stride.
    receptor.extend((0..130).map(|i| {
        atom(
            6,
            f64::from(i % 5) * 0.25,
            -2.5 - f64::from(i / 5 % 5) * 0.25,
            f64::from(i / 25) * 0.25,
        )
    }));
    let pairs = [
        IntraPair {
            a: 1,
            b: 0,
            scale: IntraScale::OneFour,
        },
        IntraPair {
            a: 0,
            b: 2,
            scale: IntraScale::Nonbonded,
        },
    ];
    for x in [2.0, 2.65, 3.1, 5.0, 6.5, 7.875, 8.0, 8.25] {
        let ligand = [
            atom(7, x, 0.0, 0.0),
            atom(6, 4.0, 2.0, 0.0),
            atom(17, 6.0, 2.5, 1.0),
        ];
        let device = ferrum::evaluate_s0(&gpu, &receptor, &ligand, &pairs).unwrap();
        let reference = evaluate_s0(&receptor, &ligand, &pairs).unwrap();
        let close = |actual: f64, target: f64| {
            assert!(
                (actual - target).abs() <= 5e-5 + 3e-5 * target.abs(),
                "{x} {actual} {target}"
            )
        };
        for (actual, target) in terms(device.terms).into_iter().zip(terms(reference.terms)) {
            close(actual, target);
        }
        for (g, r) in device
            .ligand_gradients
            .iter()
            .zip(&reference.ligand_gradients)
        {
            close(g.x, r.x);
            close(g.y, r.y);
            close(g.z, r.z);
        }
    }
    assert!(ferrum::evaluate_s0(&gpu, &receptor, &[receptor[0]], &[]).is_err());
}
