//! CPU-only replacement of a resident candidate pool after one chunk. Excludes
//! input creation, includes destruction of discarded poses, not CUDA or docking.
use fd_core::{Pose, Vec3};
use fd_optim::{
    mc_search::{CandidatePose, LocalTermination, PoseEnergy},
    rmsd::{cluster_top_k, cluster_top_k_in_place, ClusteringConfig},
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
fn main() {
    println!("rows,distinct,retained,round,method,iterations,elapsed_ns");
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
