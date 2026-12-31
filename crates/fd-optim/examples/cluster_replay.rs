//! CPU-only clustering comparison. IDs and chain support must agree before timing.
use fd_core::Vec3;
use fd_optim::rmsd::{
    cluster_top_k, cluster_top_k_with_support, AutomorphismGroup, ClusteringConfig,
    DiversePoseCandidate, RmsdMetric,
};
use std::{hint::black_box, time::Instant};

#[derive(Clone)]
struct Candidate(usize, Vec<Vec3>);

impl DiversePoseCandidate for Candidate {
    fn sort_energy(&self) -> f64 {
        (self.0 / 3) as f64 * 0.1
    }
    fn heavy_coords(&self) -> &[Vec3] {
        &self.1
    }
    fn tie_break_key(&self) -> (usize, usize, u64) {
        (self.0 % 8, self.0 / 8, self.0 as u64)
    }
}

fn main() {
    const N: usize = 32;
    let poses: Vec<_> = (0..64)
        .map(|id| {
            let x = (id % 19) as f64 * 2.0;
            Candidate(
                id,
                (0..N)
                    .map(|i| Vec3::new(x, (i ^ (id % 2)) as f64, 0.))
                    .collect(),
            )
        })
        .collect();
    let symmetry = RmsdMetric::SymmetryAware(AutomorphismGroup {
        atom_count: N,
        permutations: (0..256)
            .map(|mask| (0..N).map(|i| i ^ ((mask >> (i / 2)) & 1)).collect())
            .collect(),
        exact: true,
    });
    println!("metric,max_modes,support,iterations,elapsed_ns,identity");
    for metric in [RmsdMetric::DirectAtomOrder, symmetry] {
        for max_modes in [9, 18] {
            let config = ClusteringConfig {
                metric: metric.clone(),
                max_modes,
                rmsd_cutoff: 2.,
                energy_window: None,
            };
            let reps = cluster_top_k(&poses, &config).unwrap();
            let counted = cluster_top_k_with_support(&poses, &config, 2.).unwrap();
            assert_eq!(reps.len(), max_modes);
            assert!(reps
                .iter()
                .map(|c| c.0)
                .eq(counted.iter().map(|(c, _)| c.0)));
            let ids = counted
                .iter()
                .map(|(c, n)| format!("{}:{n}", c.0))
                .collect::<Vec<_>>()
                .join(";");
            for support in [false, true] {
                let iterations = if matches!(metric, RmsdMetric::DirectAtomOrder) {
                    2000
                } else {
                    100
                };
                let run = || {
                    if support {
                        black_box(
                            cluster_top_k_with_support(black_box(&poses), &config, 2.).unwrap(),
                        );
                    } else {
                        black_box(cluster_top_k(black_box(&poses), &config).unwrap());
                    }
                };
                for _ in 0..20 {
                    run();
                }
                let start = Instant::now();
                for _ in 0..iterations {
                    run();
                }
                println!(
                    "{},{max_modes},{support},{iterations},{},{ids}",
                    metric.metric_name(),
                    start.elapsed().as_nanos()
                );
            }
        }
    }
}
