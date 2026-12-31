//! CPU-only replacement of a resident candidate pool after one chunk. Excludes
//! input creation, includes destruction of discarded poses, not CUDA or docking.
use fd_core::{Pose, Vec3};
use fd_optim::{
    mc_search::{CandidatePose, LocalTermination, PoseEnergy},
    rmsd::{
        cluster_top_k, cluster_top_k_in_place, cluster_top_k_with_support,
        into_cluster_top_k_with_support, ClusteringConfig,
    },
};
use std::{hint::black_box, time::Instant};
fn pool(n: usize, distinct: usize) -> Vec<CandidatePose> {
    (0..n)
        .map(|i| {
            let energy = ((i * 149) % 227) as f64 / 50.;
            let coords: Vec<_> = (0..40)
                .map(|j| Vec3::new((i % distinct) as f64 * 2., j as f64, 0.))
                .collect();
            CandidatePose {
                candidate_id: i as u64,
                chain_id: i % 1024,
                proposal_index: i / 1024,
                pose: Pose::identity(8),
                energy: PoseEnergy {
                    intermolecular: energy,
                    intramolecular: 0.,
                    box_penalty: 0.,
                    constraint_penalty: 0.,
                    search_objective: energy,
                },
                heavy_coords: coords[..32].to_vec(),
                atom_coords: coords,
                local_termination: LocalTermination::GradientConverged,
                local_truncated: false,
                local_evaluations: 1,
                local_iterations: 0,
                max_box_violation_angstrom: 0.,
                feasible: true,
            }
        })
        .collect()
}
// Both arms drop discarded poses inside the timer. Input materialization and
// equality checks are outside. Spread chain IDs over the full 1024-chain range.
fn final_support() {
    let cfg = ClusteringConfig {
        max_modes: 9,
        rmsd_cutoff: 2.,
        energy_window: None,
        ..Default::default()
    };
    for (n, d) in [(64, 64), (64, 12), (32, 32), (64, 4), (1024, 192)] {
        let mut input = pool(n, d);
        for c in &mut input {
            c.chain_id = c.chain_id * 313 % 1024;
        }
        let expected: (Vec<_>, Vec<_>) = cluster_top_k_with_support(&input, &cfg, 2.)
            .unwrap()
            .into_iter()
            .unzip();
        let iters = 50000 / n;
        for (round, method) in "ABABBABAABABBABAABABBA".chars().enumerate() {
            let mut ns = 0;
            for _ in 0..iters {
                let mut poses = Vec::with_capacity(2048);
                poses.extend_from_slice(black_box(&input));
                let start = Instant::now();
                let got: (Vec<_>, Vec<_>) = if method == 'A' {
                    let res = cluster_top_k_with_support(&poses, &cfg, 2.)
                        .unwrap()
                        .into_iter()
                        .unzip();
                    drop(poses);
                    res
                } else {
                    into_cluster_top_k_with_support(poses, &cfg, 2.).unwrap()
                };
                black_box(&got);
                ns += start.elapsed().as_nanos();
                assert_eq!(got, expected);
            }
            if round >= 2 {
                println!(
                    "{n},{d},{},{},{method},{iters},{ns}",
                    expected.0.len(),
                    round - 2
                );
            }
        }
    }
}
fn main() {
    println!("rows,distinct,retained,round,method,iterations,elapsed_ns");
    if std::env::args().nth(1).as_deref() == Some("--final-support") {
        return final_support();
    }
    let cfg = ClusteringConfig {
        max_modes: 64,
        rmsd_cutoff: 2.,
        energy_window: None,
        ..Default::default()
    };
    for (n, d) in [
        (72, 72),
        (192, 12),
        (192, 96),
        (1088, 12),
        (1088, 192),
        (2112, 192),
    ] {
        let input = pool(n, d);
        let expected = cluster_top_k(&input, &cfg).unwrap();
        let iters = (30000 / n).max(20);
        for (round, method) in "ABABBABAABABBABAABABBA".chars().enumerate() {
            let mut ns = 0;
            for _ in 0..iters {
                let mut poses = black_box(input.clone());
                let start = Instant::now();
                if method == 'A' {
                    poses = cluster_top_k(&poses, &cfg).unwrap();
                } else {
                    cluster_top_k_in_place(&mut poses, &cfg).unwrap();
                }
                black_box(&poses);
                ns += start.elapsed().as_nanos();
                assert_eq!(poses, expected);
            }
            if round >= 2 {
                println!(
                    "{n},{d},{},{},{method},{iters},{ns}",
                    expected.len(),
                    round - 2
                );
            }
        }
    }
}
