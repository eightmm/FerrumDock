//! CPU-only replacement of a resident candidate pool after one chunk. Excludes
//! input creation, includes destruction of discarded poses, not CUDA or docking.
//!
//! `--order` is a separate experiment on ordering alone: full stable sort against
//! two lazy selections of an ordered prefix. No RMSD work, no production change.
use fd_core::{Pose, Vec3};
use fd_optim::{
    mc_search::{CandidatePose, LocalTermination, PoseEnergy},
    rmsd::{
        cluster_top_k, cluster_top_k_in_place, cluster_top_k_with_support,
        into_cluster_top_k_with_support, ClusteringConfig, DiversePoseCandidate,
    },
};
use std::{
    cmp::{Ordering, Reverse},
    collections::BinaryHeap,
    hint::black_box,
    time::Instant,
};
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
// Same key as the crate-private production sort in `rmsd.rs`; adding 0.0 makes
// -0.0 equal to +0.0.
fn by_key(a: &CandidatePose, b: &CandidatePose) -> Ordering {
    (a.sort_energy() + 0.0)
        .total_cmp(&(b.sort_energy() + 0.0))
        .then_with(|| a.tie_break_key().cmp(&b.tie_break_key()))
}
// All refs come from one slice, so address order is input order. This makes the
// order total and reproduces stable-sort ties without storing an index.
fn by_key_then_input(a: &CandidatePose, b: &CandidatePose) -> Ordering {
    by_key(a, b).then_with(|| std::ptr::from_ref(a).cmp(&std::ptr::from_ref(b)))
}
struct Entry<'a>(&'a CandidatePose);
impl Ord for Entry<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        by_key_then_input(self.0, other.0)
    }
}
impl PartialOrd for Entry<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Entry<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Entry<'_> {}

// Each arm hands `k` refs to `out` in order. The lazy arms never use `k` to size
// their selection, as a greedy consumer does not know where it will stop.
fn full_sort<'a>(input: &'a [CandidatePose], k: usize, out: &mut Vec<&'a CandidatePose>) {
    let mut ordered: Vec<_> = input.iter().collect();
    ordered.sort_by(|a, b| by_key(a, b));
    for item in ordered.into_iter().take(k) {
        out.push(black_box(item));
    }
}
// Select and sort 64, then as many again as already yielded (64, 128, 256, ...).
fn lazy_select<'a>(input: &'a [CandidatePose], k: usize, out: &mut Vec<&'a CandidatePose>) {
    assert!(k <= input.len());
    let mut rest: Vec<_> = input.iter().collect();
    let mut start = 0;
    while out.len() < k {
        let tail = &mut rest[start..];
        let chunk = start.max(64).min(tail.len());
        if chunk < tail.len() {
            tail.select_nth_unstable_by(chunk, |a, b| by_key_then_input(a, b));
        }
        tail[..chunk].sort_unstable_by(|a, b| by_key_then_input(a, b));
        for &item in tail[..chunk].iter().take(k - out.len()) {
            out.push(black_box(item));
        }
        start += chunk;
    }
}
fn lazy_heap<'a>(input: &'a [CandidatePose], k: usize, out: &mut Vec<&'a CandidatePose>) {
    let mut heap: BinaryHeap<_> = input.iter().map(|c| Reverse(Entry(c))).collect();
    while out.len() < k {
        let Some(Reverse(Entry(item))) = heap.pop() else {
            break;
        };
        out.push(black_box(item));
    }
}
fn order_pool(n: usize, scenario: &str) -> Vec<CandidatePose> {
    let mut input = pool(n, 192);
    for (i, c) in input.iter_mut().enumerate() {
        // Scrambled, so input position does not follow the tie key.
        let h = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize;
        c.chain_id = h % 1024;
        c.proposal_index = (h >> 10) % 64;
        c.candidate_id = h as u64;
        let signed_zero = if h & 1 == 0 { 0.0 } else { -0.0 };
        c.energy.search_objective = match scenario {
            "distinct" | "presorted" => h as f64 / 1e6 - 2000.,
            // Few energy levels on both sides of zero; keys break the ties.
            "levels8" | "duplicate_keys" => match h % 8 {
                3 => signed_zero,
                level => level as f64 - 3.,
            },
            "signed_zero" => signed_zero,
            _ => unreachable!(),
        };
        if scenario == "duplicate_keys" {
            // Many rows equal in energy and key: only input order separates them.
            c.chain_id = h % 4;
            c.proposal_index = (h >> 10) % 4;
            c.candidate_id = 0;
        }
    }
    if scenario == "presorted" {
        input.sort_by(by_key);
    }
    input
}
type Arm = for<'a> fn(&'a [CandidatePose], usize, &mut Vec<&'a CandidatePose>);
// Times ref collection, ordering, yielding and freeing scratch space. Excludes
// input creation, output allocation, validation and the equality check.
fn order() {
    println!("rows,scenario,prefix,round,method,iterations,elapsed_ns");
    let arms: [(&str, Arm); 3] = [
        ("full_sort", full_sort),
        ("lazy_select", lazy_select),
        ("lazy_heap", lazy_heap),
    ];
    for n in [1024, 2048] {
        for scenario in [
            "distinct",
            "levels8",
            "duplicate_keys",
            "signed_zero",
            "presorted",
        ] {
            let mut input = order_pool(n, scenario);
            // Not part of any key. Tells rows apart in the production check.
            for (i, c) in input.iter_mut().enumerate() {
                c.local_evaluations = i;
            }
            let mut expected: Vec<_> = input.iter().collect();
            expected.sort_by(|a, b| by_key(a, b));
            // Cutoff 0 rejects nothing, so this returns the whole production order.
            let cfg = ClusteringConfig {
                max_modes: n,
                rmsd_cutoff: 0.,
                energy_window: None,
                ..Default::default()
            };
            let production = cluster_top_k(&input, &cfg).unwrap();
            assert!(production.iter().eq(expected.iter().copied()));
            // 65 and 513 land just past a lazy_select chunk boundary.
            let mut prefixes = vec![64, 65, 128, 256, 512, 513, 1024, n];
            prefixes.dedup();
            for k in prefixes {
                // Three warmups and 21 measured rounds balance all arm positions.
                for round in 0..24 {
                    for offset in 0..arms.len() {
                        let (name, arm) = arms[(round + offset) % arms.len()];
                        let iters = 20;
                        let mut ns = 0;
                        for _ in 0..iters {
                            let mut out = Vec::with_capacity(n);
                            let start = Instant::now();
                            arm(black_box(&input), black_box(k), &mut out);
                            black_box(&out);
                            ns += start.elapsed().as_nanos();
                            assert_eq!(out.len(), k);
                            assert!(out.iter().zip(&expected).all(|(a, b)| std::ptr::eq(*a, *b)));
                        }
                        if round >= 3 {
                            println!("{n},{scenario},{k},{},{name},{iters},{ns}", round - 3);
                        }
                    }
                }
            }
        }
    }
}
fn main() {
    if std::env::args().nth(1).as_deref() == Some("--order") {
        return order();
    }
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
