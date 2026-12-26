//! FD-009 Blackwell Rust CUDA optimizer and receptor-grid benchmark.
//!
//! Zero-dependency `--release` harness over the four prepared real-PDB
//! complexes in `fixtures/pdb_complexes/` (`3ptb`, `1stp`, `1hsg`, `10gs`):
//!
//! * Part A: device receptor-grid build (`CudaSession::build_grid_on_device_rust`,
//!   0.375 A, Vina and Vinardo) vs a single-thread FP64 CPU reference build.
//! * Part B: matched-start batched local optimization (OPT-00..OPT-03) from the
//!   same seeded 64 poses, `max_evaluations = 128`.
//! * Part B.1: `opt01` L-BFGS history sweep on the same starts, each completed
//!   history paired with a CPU FP64 `fd-optim` L-BFGS reference at the same
//!   history (start energy, short-run and full-budget GPU-minus-CPU agreement;
//!   diagnostic only, never a promotion gate).
//! * Part C: end-to-end `ferrumdock dock --backend cuda` (equal evaluation
//!   budget, calibrated equal-GPU-time budget, Vina vs Vinardo) with
//!   receptor-frame heavy-atom RMSD against `crystal_ligand_heavy.json`.
//!
//! Usage:
//!   cargo build --release -p fd-cli --bin ferrumdock -p fd-cuda --example fd009_optimizer_bench
//!   target/release/examples/fd009_optimizer_bench \
//!     --ferrumdock-bin target/release/ferrumdock --json /tmp/fd009-rust-optimizer.json
//!
//! Other options: `--fixtures DIR`, `--max-seconds N` (Part C stops launching
//! runs after this wall time, default 600), `--grid-repeats N` (default 5),
//! `--dock-seed N`, `--dock-seeds 42,43,44` (default 42,43,44),
//! `--lbfgs-history 1,3,5,7,11` (default 1,3,5,7,11; 11 exercises the explicit
//! `FD_LBFGS_MAX_HISTORY` rejection), `--skip-dock`. Use `--box-clamped`
//! with `--skip-dock` for GPU sampling at the CPU's physical box boundary.
//! `--opt01-warp` and `--opt01-normalized-first-trial` compare the same
//! warp solver without and with a capped first trial (history sweep only).
//! `--warp-bfgs-sweep` alone writes CSV for a fixed batch-width experiment
//! on CUDA device 0, without running other parts. Compare identical builds
//! except for the kernel under test. Hashes include all finite pose and work
//! fields in Rust Debug format (same host toolchain and struct layout only).
//! `--first-order --skip-dock` replaces Part B's thread sweep with matched
//! warp BFGS/L-BFGS, FIRE and BB1 controls, with and without RMS scaling.
//! `--budget-diagnostics` with a warp history sweep records budget prefixes
//! and separate 64+64 and boundary-only restarts, outside timed repeats.
//! `--parallel-armijo-probe --skip-dock` also packs eight OPT-00 first-step
//! trials in one ragged CUDA launch, checked against serial backtracking.

use fd_cuda::{
    CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession, GpuLocalOptWorkspace,
    LocalOptOptions, LocalOptPoseF32, LocalOptTermination, LocalOptVariantParams,
    FD_LBFGS_MAX_HISTORY,
};
use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

const RUST_PTX_SOURCE: &str = "rust-bundled";
const RUST_PTX: &str = include_str!("../../../kernels/rust-ptx/fd_cuda_kernels.ptx");
const COMPLEX_IDS: [&str; 4] = ["3ptb", "1stp", "1hsg", "10gs"];
const NUM_POSES: usize = 64;
const POSE_SEED: u64 = 0xFD00_9000;
const LOCAL_EVALS: u32 = 128;
const OPT_REPEATS: usize = 3;
const PROFILES: [CudaScoringProfile; 2] = [CudaScoringProfile::Vina, CudaScoringProfile::Vinardo];
/// Part B/B.1 `(COMPLEX_IDS, PROFILES)` index pairs.
const PART_B_CASES: [(usize, usize); 6] = [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (3, 1)];
/// Part B.1 sweep: 1/3/5 for the history comparison, 7 (the CUDA and `dock`
/// default) as control, 11 to record the explicit device-limit rejection.
const DEFAULT_LBFGS_HISTORIES: [u32; 5] = [1, 3, 5, 7, 11];
/// CPU reference tolerances (kcal/mol): start-energy check as for returned
/// poses, short runs before FP32/FP64 trajectories can separate, and the
/// per-pose full-run bound of the live CR-05 CPU FP64 test.
const CPU_REF_INITIAL_TOL: f64 = 1e-2;
const CPU_REF_SHORT_TOL: f64 = 1e-3;
const CPU_REF_FULL_TOL: f64 = 0.25;
/// Long enough for every history up to `FD_LBFGS_MAX_HISTORY` to fill.
const CPU_REF_SHORT_ITERATIONS: u32 = 8;

#[path = "../test-support/fixture.rs"]
mod fixture;
#[path = "../test-support/optimizer_fixture.rs"]
mod optimizer_fixture;
use optimizer_fixture::*;
#[path = "../test-support/timing.rs"]
mod timing;
use timing::*;
#[path = "../test-support/lbfgs_cpu_reference.rs"]
mod lbfgs_cpu_reference;
use lbfgs_cpu_reference::{energy_agreement, CpuLbfgsReference, EnergyAgreement};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct GraphNodeLabel {
    element_key: u64,
    formal_charge: Option<i8>,
    isotope: Option<u16>,
    aromatic: bool,
    xs_type_id: Option<u32>,
    attached_h_count: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AutomorphismGroup {
    atom_count: usize,
    permutations: Vec<Vec<usize>>,
    exact: bool,
}

impl AutomorphismGroup {
    fn metric_name(&self) -> &'static str {
        if self.exact {
            "automorphism-exact-rmsd"
        } else {
            "automorphism-capped-rmsd"
        }
    }

    fn compute(
        labels: &[GraphNodeLabel],
        bonds: &[(usize, usize, u8)],
        max_automorphisms: usize,
    ) -> Self {
        let n = labels.len();
        assert!(n > 0 && max_automorphisms > 0);
        let mut adj: Vec<BTreeMap<usize, u8>> = vec![BTreeMap::new(); n];
        for &(a, b, tag) in bonds {
            assert!(a < n && b < n && a != b, "invalid bond endpoint");
            assert!(adj[a].insert(b, tag).is_none(), "duplicate bond");
            adj[b].insert(a, tag);
        }

        let signatures: Vec<(GraphNodeLabel, Vec<(u8, GraphNodeLabel)>)> = (0..n)
            .map(|i| {
                let mut neigh: Vec<(u8, GraphNodeLabel)> =
                    adj[i].iter().map(|(&nb, &tag)| (tag, labels[nb])).collect();
                neigh.sort();
                (labels[i], neigh)
            })
            .collect();

        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 0..n {
            for j in 0..n {
                if signatures[i] == signatures[j] {
                    buckets[i].push(j);
                }
            }
            if let Some(pos) = buckets[i].iter().position(|&x| x == i) {
                buckets[i].swap(0, pos);
            }
        }

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (buckets[i].len(), usize::MAX - adj[i].len(), i));

        let mut perm = vec![usize::MAX; n];
        let mut used = vec![false; n];
        let mut permutations = Vec::new();
        let mut truncated = false;

        struct Ctx<'a> {
            order: &'a [usize],
            adj: &'a [BTreeMap<usize, u8>],
            buckets: &'a [Vec<usize>],
            max_automorphisms: usize,
            perm: &'a mut [usize],
            used: &'a mut [bool],
            permutations: &'a mut Vec<Vec<usize>>,
            truncated: &'a mut bool,
        }

        fn dfs(depth: usize, ctx: &mut Ctx<'_>) {
            if *ctx.truncated {
                return;
            }
            if depth == ctx.order.len() {
                if ctx.permutations.len() >= ctx.max_automorphisms {
                    *ctx.truncated = true;
                } else {
                    ctx.permutations.push(ctx.perm.to_vec());
                }
                return;
            }
            let u = ctx.order[depth];
            for &v in &ctx.buckets[u] {
                if ctx.used[v] {
                    continue;
                }
                let ok = ctx.adj[u].iter().all(|(&u_nb, &tag)| {
                    let v_nb = ctx.perm[u_nb];
                    v_nb == usize::MAX || ctx.adj[v].get(&v_nb) == Some(&tag)
                });
                if !ok {
                    continue;
                }
                ctx.perm[u] = v;
                ctx.used[v] = true;
                dfs(depth + 1, ctx);
                ctx.used[v] = false;
                ctx.perm[u] = usize::MAX;
                if *ctx.truncated {
                    return;
                }
            }
        }

        let mut ctx = Ctx {
            order: &order,
            adj: &adj,
            buckets: &buckets,
            max_automorphisms,
            perm: &mut perm,
            used: &mut used,
            permutations: &mut permutations,
            truncated: &mut truncated,
        };
        dfs(0, &mut ctx);

        Self {
            atom_count: n,
            permutations,
            exact: !truncated,
        }
    }
}

fn automorphisms(ligand: &fixture::ParsedLigand) -> AutomorphismGroup {
    let fdmol = &ligand.mol;
    let atoms = &fdmol.atoms;
    let heavy_atom_indices = &ligand.heavy_atom_indices;
    // Heavy-atom graph automorphisms for symmetry-corrected RMSD.
    let mut full_to_heavy = vec![None; atoms.len()];
    for (hi, &full_idx) in heavy_atom_indices.iter().enumerate() {
        full_to_heavy[full_idx] = Some(hi);
    }
    let mut heavy_arom = vec![false; heavy_atom_indices.len()];
    let mut attached_h = vec![0u16; heavy_atom_indices.len()];
    let mut heavy_bonds = Vec::new();
    for b in &fdmol.bonds {
        match (full_to_heavy[b.atom_a], full_to_heavy[b.atom_b]) {
            (Some(ha), Some(hb)) => {
                heavy_arom[ha] |= b.aromatic;
                heavy_arom[hb] |= b.aromatic;
                let order = match b.order {
                    fd_chem::BondOrder::Single => 1,
                    fd_chem::BondOrder::Double => 2,
                    fd_chem::BondOrder::Triple => 3,
                    fd_chem::BondOrder::Aromatic => 4,
                };
                let tag = (order << 1) | u8::from(b.aromatic);
                heavy_bonds.push((ha, hb, tag));
            }
            (Some(ha), None) => attached_h[ha] += 1,
            (None, Some(hb)) => attached_h[hb] += 1,
            (None, None) => {}
        }
    }
    let heavy_labels: Vec<GraphNodeLabel> = heavy_atom_indices
        .iter()
        .enumerate()
        .map(|(hi, &full_idx)| {
            let meta = &atoms[full_idx];
            GraphNodeLabel {
                element_key: meta.element as u64,
                formal_charge: meta.formal_charge,
                isotope: meta.isotope,
                aromatic: heavy_arom[hi],
                xs_type_id: meta.xs_type.map(|t| t as u32),
                attached_h_count: attached_h[hi],
            }
        })
        .collect();
    AutomorphismGroup::compute(&heavy_labels, &heavy_bonds, 1024)
}

fn load_crystal_heavy(dir: &Path) -> Vec<[f64; 3]> {
    let text = fs::read_to_string(dir.join("crystal_ligand_heavy.json")).expect("crystal json");
    let mut coords = Vec::new();
    let mut rest = text.as_str();
    while let Some(pos) = rest.find("\"coords\"") {
        let after = &rest[pos + 8..];
        let lb = after.find('[').expect("[");
        let rb = after[lb + 1..].find(']').expect("]");
        let v: Vec<f64> = after[lb + 1..lb + 1 + rb]
            .split(',')
            .map(|s| s.trim().parse().expect("coord"))
            .collect();
        coords.push([v[0], v[1], v[2]]);
        rest = &after[lb + 1 + rb + 1..];
    }
    coords
}

// ---------------------------------------------------------------------------
// Minimal JSON writer.
// ---------------------------------------------------------------------------

enum J {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

fn obj(items: Vec<(&str, J)>) -> J {
    J::Obj(items.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}
fn s(x: &str) -> J {
    J::Str(x.to_string())
}
fn n(x: f64) -> J {
    J::Num(x)
}
fn i(x: usize) -> J {
    J::Int(x as i64)
}
fn u(x: u64) -> J {
    J::Uint(x)
}
fn stats_json(d: &DistStats) -> J {
    obj(vec![
        ("mean", n(d.mean())),
        ("median", n(d.median)),
        ("min", n(d.min)),
        ("max", n(d.max)),
        ("p95", n(d.p95)),
    ])
}

fn write_json(j: &J, level: usize, out: &mut String) {
    let pad = |l: usize| "  ".repeat(l);
    match j {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Int(v) => {
            let _ = write!(out, "{v}");
        }
        J::Uint(v) => {
            let _ = write!(out, "{v}");
        }
        J::Num(v) if v.is_finite() => {
            let _ = write!(out, "{v}");
        }
        J::Num(_) => out.push_str("null"),
        J::Str(v) => {
            out.push('"');
            for c in v.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    c if (c as u32) < 0x20 => {
                        let _ = write!(out, "\\u{:04x}", c as u32);
                    }
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        J::Arr(items) if items.is_empty() => out.push_str("[]"),
        J::Arr(items) => {
            out.push_str("[\n");
            for (idx, item) in items.iter().enumerate() {
                out.push_str(&pad(level + 1));
                write_json(item, level + 1, out);
                out.push_str(if idx + 1 < items.len() { ",\n" } else { "\n" });
            }
            let _ = write!(out, "{}]", pad(level));
        }
        J::Obj(items) => {
            out.push_str("{\n");
            for (idx, (k, v)) in items.iter().enumerate() {
                let _ = write!(out, "{}\"{k}\": ", pad(level + 1));
                write_json(v, level + 1, out);
                out.push_str(if idx + 1 < items.len() { ",\n" } else { "\n" });
            }
            let _ = write!(out, "{}}}", pad(level));
        }
    }
}

fn profile_name(p: CudaScoringProfile) -> &'static str {
    match p {
        CudaScoringProfile::Vina => "vina",
        CudaScoringProfile::Vinardo => "vinardo",
    }
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

// ---------------------------------------------------------------------------
// Part A: GPU vs CPU FP64 grid build.
// ---------------------------------------------------------------------------

fn run_grid_part(
    session: &CudaSession,
    fx: &Fixture,
    profile: CudaScoringProfile,
    repeats: usize,
    box_clamped: bool,
) -> (J, fd_cuda::GpuReceptorGrid, fd_cuda::PairBatchTiming) {
    let t0 = Instant::now();
    let (header, cpu_values) =
        build_cpu_grid(&fx.receptor_sites, fx.box_center, fx.box_size, profile);
    let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let sites = sites_of(fx, profile);
    let weights = profile.default_weights();
    let build = || {
        if box_clamped {
            session.build_box_clamped_grid(header, &sites, profile)
        } else {
            session.build_grid_on_device_rust(header, &sites, weights, profile)
        }
    };
    // One untimed warm-up build (module JIT, allocator, clocks).
    let _ = build().expect("warm-up grid build");
    let (mut kernel, mut wall, mut htod, mut dtoh) = (vec![], vec![], vec![], vec![]);
    let mut last = None;
    for _ in 0..repeats {
        let t = Instant::now();
        let (grid, timing) = build().expect("grid build");
        wall.push(t.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(timing.ptx_source, RUST_PTX_SOURCE);
        kernel.push(timing.kernel_ms);
        htod.push(timing.htod_ms);
        dtoh.push(timing.dtoh_ms);
        last = Some((grid, timing));
    }
    let (grid, timing) = last.expect("at least one repeat");
    let gpu_values = grid.read_values().expect("read grid");
    assert_eq!(gpu_values.len(), cpu_values.len());
    let (mut max_abs, mut max_rel, mut sum_abs) = (0.0f64, 0.0f64, 0.0f64);
    let mut worst_type = 0usize;
    let node_count = (header.nx * header.ny * header.nz) as usize;
    let mut max_cpu_abs = 0.0f64;
    for (idx, (g, c)) in gpu_values.iter().zip(&cpu_values).enumerate() {
        let (g, c) = (f64::from(*g), f64::from(*c));
        let e = (g - c).abs();
        sum_abs += e;
        max_cpu_abs = max_cpu_abs.max(c.abs());
        if e > max_abs {
            max_abs = e;
            worst_type = idx / node_count;
        }
        max_rel = max_rel.max(e / c.abs().max(1.0));
    }
    let k = mean(&kernel);
    let w = mean(&wall);
    let json = obj(vec![
        ("complex", s(fx.id)),
        ("profile", s(profile_name(profile))),
        ("spacing_angstrom", n(GRID_SPACING)),
        (
            "nodes",
            Obj3(header.nx as usize, header.ny as usize, header.nz as usize),
        ),
        ("grid_values", i(gpu_values.len())),
        ("receptor_pdbqt_atoms", i(fx.receptor_pdbqt_atoms)),
        ("receptor_xs_sites", i(fx.receptor_sites.len())),
        ("cpu_fp64_single_thread_ms", n(cpu_ms)),
        ("gpu_repeats", i(repeats)),
        ("gpu_kernel_ms_mean", n(k)),
        (
            "gpu_kernel_ms_min",
            n(kernel.iter().cloned().fold(f64::MAX, f64::min)),
        ),
        ("gpu_host_wall_ms_mean", n(w)),
        (
            "gpu_host_wall_ms_min",
            n(wall.iter().cloned().fold(f64::MAX, f64::min)),
        ),
        ("gpu_htod_ms_mean", n(mean(&htod))),
        ("gpu_dtoh_validation_readback_ms_mean", n(mean(&dtoh))),
        ("speedup_kernel_only", n(cpu_ms / k)),
        ("speedup_host_wall", n(cpu_ms / w)),
        ("max_abs_error_vs_cpu_fp64_f32", n(max_abs)),
        ("max_abs_error_type_id", i(worst_type)),
        ("max_rel_error_vs_max_abs_cpu_or_1", n(max_rel)),
        ("mean_abs_error", n(sum_abs / gpu_values.len() as f64)),
        ("max_abs_cpu_value", n(max_cpu_abs)),
    ]);
    (json, grid, timing)
}

#[allow(non_snake_case)]
fn Obj3(x: usize, y: usize, z: usize) -> J {
    J::Arr(vec![i(x), i(y), i(z)])
}

// ---------------------------------------------------------------------------
// Part B: matched-start local optimization.
// ---------------------------------------------------------------------------

fn variant_label(v: CudaLocalOptimizerVariant) -> &'static str {
    match v {
        CudaLocalOptimizerVariant::Opt00Bfgs => "opt00",
        CudaLocalOptimizerVariant::Opt01Lbfgs => "opt01",
        CudaLocalOptimizerVariant::Opt02CautiousLbfgs => "opt02",
        CudaLocalOptimizerVariant::Opt03Adadelta => "opt03",
    }
}

fn run_opt_part(
    fx: &Fixture,
    profile: CudaScoringProfile,
    grid: &fd_cuda::GpuReceptorGrid,
    poses: &[LocalOptPoseF32],
    first_order: bool,
) -> J {
    let desc = build_ligand_desc(fx, profile);
    let mut ws =
        GpuLocalOptWorkspace::new_rust(grid, &desc, profile.default_weights(), poses.len())
            .expect("workspace");
    let params = LocalOptVariantParams::default();
    let base = LocalOptOptions {
        max_evaluations: LOCAL_EVALS,
        ..LocalOptOptions::default()
    };
    // Initial energy: one-evaluation solve returns the start state objective.
    let one = ws
        .minimize_batch_with_variant(
            grid,
            CudaLocalOptimizerVariant::Opt00Bfgs,
            poses,
            LocalOptOptions {
                max_evaluations: 1,
                ..base
            },
            params,
        )
        .expect("initial energy");
    let init_ok = one.results.iter().all(|r| r.evaluations == 1);
    let init: Vec<f64> = one
        .results
        .iter()
        .map(|r| f64::from(r.total_energy))
        .collect();
    let mut variants = Vec::new();
    let mut device = None;
    use fd_cuda::FirstOrder::{BarzilaiBorwein, Fire};
    enum Arm {
        Standard(CudaLocalOptimizerVariant),
        Experimental(fd_cuda::FirstOrder, bool),
    }
    let mut arms = Vec::new();
    for variant in CudaLocalOptimizerVariant::ALL {
        let kernel = if first_order {
            match variant {
                CudaLocalOptimizerVariant::Opt00Bfgs => "fd_vina_local_opt_bfgs_warp_f32",
                CudaLocalOptimizerVariant::Opt01Lbfgs => "fd_vina_local_opt_lbfgs_warp_f32",
                _ => continue,
            }
        } else {
            variant.kernel_name()
        };
        arms.push((variant_label(variant), kernel, Arm::Standard(variant)));
    }
    if first_order {
        for (label, method, scaled) in [
            ("fire", Fire, false),
            ("fire-rms", Fire, true),
            ("bb1", BarzilaiBorwein, false),
            ("bb1-rms", BarzilaiBorwein, true),
        ] {
            arms.push((
                label,
                "fd_vina_first_order_warp_f32",
                Arm::Experimental(method, scaled),
            ));
        }
    }
    for (label, kernel_name, arm) in arms {
        let mut solve = || match arm {
            Arm::Standard(variant) if first_order => ws.minimize_batch_with_variant_and_mapping(
                grid,
                variant,
                fd_cuda::GridKernelMapping::WarpPerPose,
                poses,
                base,
                params,
            ),
            Arm::Standard(variant) => {
                ws.minimize_batch_with_variant(grid, variant, poses, base, params)
            }
            Arm::Experimental(method, scaled) => {
                ws.minimize_first_order(grid, poses, base, method, scaled)
            }
        };
        let warm = solve().expect("warm-up batch");
        drop(warm);
        let (mut kernel, mut wall) = (vec![], vec![]);
        let mut first = None;
        let mut deterministic = true;
        for rep in 0..OPT_REPEATS {
            let t = Instant::now();
            let res = solve().expect("timed batch");
            wall.push(t.elapsed().as_secs_f64() * 1000.0);
            kernel.push(res.timing.kernel_ms);
            if rep == 0 {
                first = Some(res);
            } else if let Some(f) = &first {
                deterministic &= f
                    .results
                    .iter()
                    .zip(&res.results)
                    .all(|(a, b)| a.total_energy.to_bits() == b.total_energy.to_bits());
            }
        }
        let res = first.expect("one repeat");
        assert_eq!(res.timing.ptx_source, RUST_PTX_SOURCE);
        device.get_or_insert_with(|| res.timing.clone());
        let energies: Vec<f64> = res
            .results
            .iter()
            .map(|r| f64::from(r.total_energy))
            .collect();
        let evals: Vec<f64> = res
            .results
            .iter()
            .map(|r| f64::from(r.evaluations))
            .collect();
        let iters: Vec<f64> = res
            .results
            .iter()
            .map(|r| f64::from(r.iterations))
            .collect();
        let mut term: BTreeMap<&str, usize> = [
            "gradient-converged",
            "maximum-iterations",
            "maximum-evaluations",
            "line-search-failed",
            "numerical-failure",
            "best-state-not-converged",
        ]
        .into_iter()
        .map(|k| (k, 0))
        .collect();
        for r in &res.results {
            let label = match r.termination {
                LocalOptTermination::GradientConverged => "gradient-converged",
                LocalOptTermination::MaximumIterations => "maximum-iterations",
                LocalOptTermination::MaximumEvaluations => "maximum-evaluations",
                LocalOptTermination::LineSearchFailed => "line-search-failed",
                LocalOptTermination::NumericalFailure => "numerical-failure",
                LocalOptTermination::BestStateNotConverged => "best-state-not-converged",
            };
            *term.get_mut(label).unwrap() += 1;
        }
        let feasible = res.results.iter().filter(|r| r.is_feasible(1e-3)).count();
        let improved = res
            .results
            .iter()
            .zip(&init)
            .filter(|(r, e)| f64::from(r.total_energy) <= **e)
            .count();
        variants.push(obj(vec![
            ("optimizer", s(label)),
            ("kernel", s(kernel_name)),
            (
                "gradient_norm",
                stats_json(&summarize(
                    &res.results
                        .iter()
                        .map(|r| f64::from(r.gradient_norm))
                        .collect::<Vec<_>>(),
                )),
            ),
            ("final_energy", stats_json(&summarize(&energies))),
            ("mean_evaluations", n(mean(&evals))),
            ("mean_iterations", n(mean(&iters))),
            (
                "termination",
                J::Obj(
                    term.into_iter()
                        .map(|(k, v)| (k.to_string(), i(v)))
                        .collect(),
                ),
            ),
            ("feasible_within_1e-3_box", i(feasible)),
            ("final_not_worse_than_initial", i(improved)),
            ("kernel_ms_mean", n(mean(&kernel))),
            (
                "kernel_ms_min",
                n(kernel.iter().cloned().fold(f64::MAX, f64::min)),
            ),
            ("wall_ms_mean", n(mean(&wall))),
            ("timed_repeats", i(OPT_REPEATS)),
            ("bitwise_repeatable_across_repeats", J::Bool(deterministic)),
        ]));
    }
    let d = device.expect("device timing");
    obj(vec![
        ("complex", s(fx.id)),
        ("profile", s(profile_name(profile))),
        ("poses", i(poses.len())),
        ("max_evaluations", i(LOCAL_EVALS as usize)),
        ("ligand_atoms", i(fx.ligand.mol.atoms.len())),
        ("ligand_xs_atoms", i(fx.ligand.heavy_atom_indices.len())),
        ("torsions", i(fx.ligand.mol.branches.len())),
        ("intra_pairs", i(fx.ligand.intra_pairs.len())),
        ("device_name", s(&d.device_name)),
        ("driver_version", i(d.driver_version as usize)),
        (
            "compute_capability",
            s(&format!(
                "{}.{}",
                d.compute_capability.0, d.compute_capability.1
            )),
        ),
        ("ptx_source", s(d.ptx_source)),
        ("initial_energy", stats_json(&summarize(&init))),
        ("initial_energy_one_evaluation_check", J::Bool(init_ok)),
        ("variants", J::Arr(variants)),
    ])
}

// One evaluation initializes the pose. A chart-invalid or unchanged trial
// consumes a line search step but does not enter the objective. Each accepted
// update accounts for exactly one of the evaluated trials.
fn trial_counts(evals: u32, iterations: u32, steps: u32) -> (u32, u32) {
    let evaluated = evals.checked_sub(1).expect("missing initialization");
    (
        evaluated.checked_sub(iterations).expect("unpaid iteration"),
        steps.checked_sub(evaluated).expect("untracked trial"),
    )
}

fn opt01_checkpoint(
    cap: u32,
    starts: &[LocalOptPoseF32],
    results: &[fd_cuda::LocalOptPoseResult],
) -> J {
    let unit = |q: [f32; 4]| {
        let [w, x, y, z] = q.map(f64::from);
        fd_core::UnitQuaternion::new_normalized(w, x, y, z).expect("finite orientation")
    };
    assert_eq!(starts.len(), results.len());
    let rows = results
        .iter()
        .zip(starts)
        .map(|(r, start)| {
            let angle = unit(r.pose.orientation)
                .mul(unit(start.orientation).conjugate())
                .canonicalize()
                .to_rotation_vector()
                .norm();
            assert!(r.evaluations <= cap);
            let (rejected, skipped) =
                trial_counts(r.evaluations, r.iterations, r.line_search_steps);
            obj(vec![
                ("gradient_norm", n(f64::from(r.gradient_norm))),
                ("rotation_from_start_rad", n(angle)),
                ("objective", n(f64::from(r.total_energy))),
                ("box_penalty", n(f64::from(r.box_penalty))),
                ("evaluations", u(r.evaluations.into())),
                ("accepted_updates", u(r.iterations.into())),
                ("evaluated_not_accepted", u(rejected.into())),
                ("unevaluated_trials", u(skipped.into())),
                ("termination", s(&format!("{:?}", r.termination))),
            ])
        })
        .collect();
    obj(vec![
        ("evaluation_cap", u(cap.into())),
        ("starts", J::Arr(rows)),
    ])
}

#[test]
fn trial_counts_distinguish_rejections_from_unchanged_trials() {
    assert_eq!(trial_counts(1, 0, 0), (0, 0));
    assert_eq!(trial_counts(6, 2, 8), (3, 3));
    assert_eq!(trial_counts(128, 127, 127), (0, 0));
}

// Probe only: repeated initial evaluations are physical work, not free.
// Separate ragged configurations share a grid but not optimizer state. No
// L-BFGS history or MC state is advanced by this one-step comparison.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn parallel_armijo_probe(
    session: &CudaSession,
    fx: &Fixture,
    profile: CudaScoringProfile,
    grid: &fd_cuda::GpuReceptorGrid,
    poses: &[LocalOptPoseF32],
) -> J {
    use fd_cuda::cross_ligand::{solve_ragged_on_device, BucketSpec, LigandRequest};
    const WIDTH: usize = 8;
    let ligand = build_ligand_desc(fx, profile);
    let spec = BucketSpec {
        max_atoms: ligand.atoms.len(),
        max_torsions: ligand.joints.len().max(1),
        max_intra_pairs: ligand.intra_pairs.len().max(1),
        max_total_poses: poses.len() * WIDTH,
        max_workspace_bytes: 512 << 20,
    };
    let mut req = LigandRequest {
        task_id: 0,
        profile,
        ligand,
        poses: poses.to_vec(),
        variant: CudaLocalOptimizerVariant::Opt00Bfgs,
        params: Default::default(),
        options: LocalOptOptions {
            max_iterations: 1,
            max_evaluations: 1 + WIDTH as u32,
            max_line_search_steps: WIDTH as u32,
            ..Default::default()
        },
    };
    let solve = |requests: &[LigandRequest]| {
        let report =
            solve_ragged_on_device(session, grid, profile.default_weights(), requests, &spec)
                .expect("Armijo batch");
        assert_eq!(report.timing.launches, 1);
        assert_eq!(report.outcomes.len(), requests.len());
        for (o, q) in report.outcomes.iter().zip(requests) {
            assert_eq!(o.task_id, q.task_id);
            assert!(o.evaluations_complete);
            let r = o.result.as_ref().expect("Armijo result");
            assert_eq!(r.poses.len(), poses.len());
            assert_eq!(r.total_evaluations, o.observed_evaluations);
        }
        report
    };
    let serial = solve(std::slice::from_ref(&req));
    req.options.max_evaluations = 2;
    req.options.max_line_search_steps = 1;
    let mut ladder = Vec::new();
    for j in 0..WIDTH {
        assert!(req.options.initial_step >= req.options.min_step);
        req.task_id = j as u64;
        ladder.push(req.clone());
        req.options.initial_step *= req.options.backtrack_factor;
    }
    let packed = solve(&ladder);
    let mut winners = [0usize; WIDTH + 1];
    let mut consumed = 0u64;
    for (i, reference) in serial.outcomes[0]
        .result
        .as_ref()
        .unwrap()
        .poses
        .iter()
        .enumerate()
    {
        let mut selected = None;
        let mut used = 1;
        for (j, out) in packed.outcomes.iter().enumerate() {
            let r = &out.result.as_ref().unwrap().poses[i];
            assert!((1..=2).contains(&r.evaluations));
            used += r.evaluations - 1;
            if r.iterations == 1 {
                selected = Some((j, r));
                break;
            }
        }
        let (j, r) =
            selected.unwrap_or((WIDTH, &packed.outcomes[0].result.as_ref().unwrap().poses[i]));
        winners[j] += 1;
        assert_eq!(used, reference.evaluations);
        consumed += u64::from(used);
        assert_eq!(r.iterations, reference.iterations);
        assert_eq!(r.pose, reference.pose);
        assert_eq!(r.total_energy, reference.total_energy);
        assert_eq!(r.gradient_norm, reference.gradient_norm);
    }
    assert_eq!(serial.outcomes[0].observed_evaluations, consumed);
    let physical: u64 = packed.outcomes.iter().map(|o| o.observed_evaluations).sum();
    let duplicate_init = ((WIDTH - 1) * poses.len()) as u64;
    obj(vec![
        ("complex", s(fx.id)),
        ("profile", s(profile_name(profile))),
        ("width", i(WIDTH)),
        (
            "first_accepted_or_none",
            J::Arr(winners.into_iter().map(i).collect()),
        ),
        ("physical", u(physical)),
        ("consumed", u(consumed)),
        ("duplicate_initializations", u(duplicate_init)),
        ("unused_trials", u(physical - consumed - duplicate_init)),
        ("serial_kernel_ms", n(serial.timing.kernel_ms)),
        ("packed_kernel_ms", n(packed.timing.kernel_ms)),
    ])
}

#[allow(clippy::too_many_arguments)]
fn run_opt01_history_ablation(
    fx: &Fixture,
    profile: CudaScoringProfile,
    grid: &fd_cuda::GpuReceptorGrid,
    poses: &[LocalOptPoseF32],
    histories: &[u32],
    cpu: &Result<CpuLbfgsReference, String>,
    trial: &str,
    diagnostics: bool,
) -> J {
    let desc = build_ligand_desc(fx, profile);
    let mut ws =
        GpuLocalOptWorkspace::new_rust(grid, &desc, profile.default_weights(), poses.len())
            .expect("workspace");
    let base = LocalOptOptions {
        max_evaluations: LOCAL_EVALS,
        ..LocalOptOptions::default()
    };
    let one = ws
        .minimize_batch_with_variant(
            grid,
            CudaLocalOptimizerVariant::Opt00Bfgs,
            poses,
            LocalOptOptions {
                max_evaluations: 1,
                ..base
            },
            LocalOptVariantParams::default(),
        )
        .expect("initial energy");
    let init: Vec<f64> = one
        .results
        .iter()
        .map(|r| f64::from(r.total_energy))
        .collect();

    let mut rows = Vec::new();
    for &history in histories {
        let params = LocalOptVariantParams {
            lbfgs_history: history,
            ..LocalOptVariantParams::default()
        };
        let mut solve = |poses: &[LocalOptPoseF32], options| {
            if trial == "warp-normalized" {
                ws.minimize_opt01_normalized_first_trial(grid, poses, options, params)
            } else {
                let mapping = if trial == "warp" {
                    fd_cuda::GridKernelMapping::WarpPerPose
                } else {
                    fd_cuda::GridKernelMapping::ThreadPerPose
                };
                ws.minimize_batch_with_variant_and_mapping(
                    grid,
                    CudaLocalOptimizerVariant::Opt01Lbfgs,
                    mapping,
                    poses,
                    options,
                    params,
                )
            }
        };
        let warm = solve(poses, base);
        match warm {
            Err(err) => {
                rows.push(obj(vec![
                    ("lbfgs_history", i(history as usize)),
                    ("status", s("rejected")),
                    ("supported_on_cuda", J::Bool(false)),
                    ("cuda_max_lbfgs_history", i(FD_LBFGS_MAX_HISTORY as usize)),
                    ("error", s(&err.to_string())),
                    ("final_energy", J::Null),
                    ("mean_evaluations", J::Null),
                    ("mean_iterations", J::Null),
                    ("termination", J::Null),
                    ("feasible_within_1e-3_box", J::Null),
                    ("final_not_worse_than_initial", J::Null),
                    ("kernel_ms_mean", J::Null),
                    ("kernel_ms_min", J::Null),
                    ("wall_ms_mean", J::Null),
                    ("timed_repeats", i(0)),
                    ("bitwise_repeatable_across_repeats", J::Null),
                    ("cpu_fp64_reference", J::Null),
                ]));
            }
            Ok(warm_res) => {
                assert_eq!(warm_res.timing.ptx_source, RUST_PTX_SOURCE);
                drop(warm_res);
                let (mut kernel, mut wall) = (vec![], vec![]);
                let mut first = None;
                let mut deterministic = true;
                for rep in 0..OPT_REPEATS {
                    let t = Instant::now();
                    let res = solve(poses, base).expect("timed opt01 history batch");
                    wall.push(t.elapsed().as_secs_f64() * 1000.0);
                    kernel.push(res.timing.kernel_ms);
                    if rep == 0 {
                        first = Some(res);
                    } else if let Some(f) = &first {
                        deterministic &= f
                            .results
                            .iter()
                            .zip(&res.results)
                            .all(|(a, b)| a.total_energy.to_bits() == b.total_energy.to_bits());
                    }
                }
                let res = first.expect("one repeat");
                // Separate same-start reruns, never charged to the timed solve.
                // Keep the iteration cap fixed; change only evaluation budget.
                let mut restart = J::Null;
                let checkpoints = if !diagnostics {
                    J::Null
                } else {
                    J::Arr(
                        [1, 32, 64, LOCAL_EVALS, 256, 512]
                            .into_iter()
                            .map(|cap| {
                                if cap == LOCAL_EVALS {
                                    return opt01_checkpoint(cap, poses, &res.results);
                                }
                                let options = LocalOptOptions {
                                    max_evaluations: cap,
                                    ..base
                                };
                                let prefix =
                                    solve(poses, options).expect("OPT-01 budget diagnostic");
                                if cap == LOCAL_EVALS / 2 {
                                    // Fresh chart, no transported quasi-Newton history. Keep
                                    // the second initialization inside the second half cap.
                                    let origins: Vec<_> =
                                        prefix.results.iter().map(|r| r.pose.clone()).collect();
                                    let second = solve(&origins, options)
                                        .expect("OPT-01 half-budget restart");
                                    restart = opt01_checkpoint(cap, &origins, &second.results);
                                }
                                opt01_checkpoint(cap, poses, &prefix.results)
                            })
                            .collect(),
                    )
                };
                let energies: Vec<f64> = res
                    .results
                    .iter()
                    .map(|r| f64::from(r.total_energy))
                    .collect();
                let evals: Vec<f64> = res
                    .results
                    .iter()
                    .map(|r| f64::from(r.evaluations))
                    .collect();
                let iters: Vec<f64> = res
                    .results
                    .iter()
                    .map(|r| f64::from(r.iterations))
                    .collect();
                let mut term: BTreeMap<&str, usize> = [
                    "gradient-converged",
                    "maximum-iterations",
                    "maximum-evaluations",
                    "line-search-failed",
                    "numerical-failure",
                    "best-state-not-converged",
                ]
                .into_iter()
                .map(|k| (k, 0))
                .collect();
                for r in &res.results {
                    let label = match r.termination {
                        LocalOptTermination::GradientConverged => "gradient-converged",
                        LocalOptTermination::MaximumIterations => "maximum-iterations",
                        LocalOptTermination::MaximumEvaluations => "maximum-evaluations",
                        LocalOptTermination::LineSearchFailed => "line-search-failed",
                        LocalOptTermination::NumericalFailure => "numerical-failure",
                        LocalOptTermination::BestStateNotConverged => "best-state-not-converged",
                    };
                    *term.get_mut(label).unwrap() += 1;
                }
                let feasible = res.results.iter().filter(|r| r.is_feasible(1e-3)).count();
                let improved = res
                    .results
                    .iter()
                    .zip(&init)
                    .filter(|(r, e)| f64::from(r.total_energy) <= **e)
                    .count();
                let cpu_row = match cpu {
                    _ if trial == "warp-normalized" => obj(vec![
                        ("status", s("unavailable")),
                        ("error", s("no matched normalized Armijo CPU oracle")),
                    ]),
                    Err(err) => obj(vec![("status", s("unavailable")), ("error", s(err))]),
                    Ok(reference) => {
                        let short = LocalOptOptions {
                            max_iterations: CPU_REF_SHORT_ITERATIONS.min(base.max_iterations),
                            ..base
                        };
                        let gpu_short = solve(poses, short)
                            .map(|r| {
                                r.results
                                    .iter()
                                    .map(|p| f64::from(p.total_energy))
                                    .collect::<Vec<_>>()
                            })
                            .map_err(|e| e.to_string());
                        cpu_history_reference(
                            reference, poses, history, base, short, &init, &gpu_short, &energies,
                        )
                    }
                };
                let boundary = if diagnostics {
                    let policy = fd_cuda::Opt01Trial {
                        normalize_first: trial == "warp-normalized",
                        rechart: true,
                    };
                    let probe = ws
                        .minimize_opt01_trial(grid, poses, base, params, policy)
                        .expect("boundary-only OPT-01");
                    assert_eq!(probe.results.len(), poses.len());
                    // Unlike serial checkpoints, one evaluation may be a chart
                    // refresh. Do not count it as a rejected Armijo trial.
                    J::Arr(
                        probe
                            .results
                            .iter()
                            .map(|r| {
                                assert!(
                                    r.evaluations <= base.max_evaluations
                                        && r.iterations <= base.max_iterations
                                );
                                obj(vec![
                                    ("objective", n(r.total_energy.into())),
                                    ("gradient_norm", n(r.gradient_norm.into())),
                                    ("evaluations", u(r.evaluations.into())),
                                    ("iterations", u(r.iterations.into())),
                                    ("termination", s(&format!("{:?}", r.termination))),
                                    ("feasible", J::Bool(r.is_feasible(1e-3))),
                                ])
                            })
                            .collect(),
                    )
                } else {
                    J::Null
                };
                rows.push(obj(vec![
                    ("lbfgs_history", i(history as usize)),
                    ("status", s("completed")),
                    ("supported_on_cuda", J::Bool(true)),
                    ("cuda_max_lbfgs_history", i(FD_LBFGS_MAX_HISTORY as usize)),
                    ("error", J::Null),
                    ("final_energy", stats_json(&summarize(&energies))),
                    ("mean_evaluations", n(mean(&evals))),
                    ("mean_iterations", n(mean(&iters))),
                    (
                        "termination",
                        J::Obj(
                            term.into_iter()
                                .map(|(k, v)| (k.to_string(), i(v)))
                                .collect(),
                        ),
                    ),
                    ("feasible_within_1e-3_box", i(feasible)),
                    ("final_not_worse_than_initial", i(improved)),
                    ("kernel_ms_mean", n(mean(&kernel))),
                    (
                        "kernel_ms_min",
                        n(kernel.iter().cloned().fold(f64::MAX, f64::min)),
                    ),
                    ("wall_ms_mean", n(mean(&wall))),
                    ("timed_repeats", i(OPT_REPEATS)),
                    ("bitwise_repeatable_across_repeats", J::Bool(deterministic)),
                    ("cpu_fp64_reference", cpu_row),
                    ("budget_diagnostics", checkpoints),
                    ("restart_second_half", restart),
                    ("boundary_only", boundary),
                    ("gradient_tolerance", n(f64::from(base.gradient_tolerance))),
                    ("iteration_cap", u(base.max_iterations.into())),
                ]));
            }
        }
    }

    obj(vec![
        ("complex", s(fx.id)),
        ("profile", s(profile_name(profile))),
        ("optimizer", s("opt01")),
        ("gpu_trial", s(trial)),
        ("poses", i(poses.len())),
        ("max_evaluations", i(LOCAL_EVALS as usize)),
        ("histories", J::Arr(rows)),
        (
            "rilc_inspired_cpu_comparator",
            rilc_inspired_comparator(cpu, poses, base),
        ),
    ])
}

/// CPU FP64 comparison at matched starts and the same evaluation cap. The
/// normalized-first-step arm is RILC-inspired only, not the published RILC.
fn rilc_inspired_comparator(
    cpu: &Result<CpuLbfgsReference, String>,
    poses: &[LocalOptPoseF32],
    options: LocalOptOptions,
) -> J {
    let reference = match cpu {
        Ok(r) => r,
        Err(e) => return obj(vec![("status", s("unavailable")), ("error", s(e))]),
    };
    let arms = [
        ("armijo_lbfgs_m1", None),
        ("cautious_lbfgs_m1", Some(false)),
        (
            "rilc_inspired_cautious_lbfgs_m1_normalized_first_step",
            Some(true),
        ),
    ];
    let mut rows = Vec::new();
    for (label, cautious) in arms {
        let outcomes: Result<Vec<_>, String> = poses
            .iter()
            .map(|p| match cautious {
                None => reference.minimize(p, 1, &options),
                Some(norm) => reference.minimize_cautious(p, &options, norm),
            })
            .collect();
        match outcomes {
            Err(e) => {
                return obj(vec![
                    ("status", s("error")),
                    ("arm", s(label)),
                    ("error", s(&e)),
                ])
            }
            Ok(o) => {
                let energy: Vec<f64> = o.iter().map(|r| r.energy).collect();
                let evals: Vec<f64> = o.iter().map(|r| r.evaluations as f64).collect();
                rows.push(obj(vec![
                    ("arm", s(label)),
                    ("mean_evaluations", n(mean(&evals))),
                    ("mean_final_energy", n(mean(&energy))),
                    ("final_energy", stats_json(&summarize(&energy))),
                    ("converged", i(o.iter().filter(|r| r.converged).count())),
                ]));
            }
        }
    }
    obj(vec![
        ("status", s("completed")),
        ("label", s("RILC-inspired, not exact RILC")),
        ("poses", i(poses.len())),
        ("max_evaluations", i(options.max_evaluations as usize)),
        ("arms", J::Arr(rows)),
    ])
}

/// One-line console view of a history row's `cpu_fp64_reference`.
fn cpu_reference_summary(row: Option<&J>) -> String {
    fn field<'a>(o: &'a J, k: &str) -> Option<&'a J> {
        match o {
            J::Obj(items) => items.iter().find(|(kk, _)| kk == k).map(|(_, v)| v),
            _ => None,
        }
    }
    let Some(row) = row else {
        return "cpu ref n/a".to_string();
    };
    match field(row, "status") {
        Some(J::Str(st)) if st == "completed" => {}
        Some(J::Str(st)) => return format!("cpu ref {st}"),
        _ => return "cpu ref n/a".to_string(),
    }
    let within = |k: &str| match field(row, k) {
        Some(a) => match (field(a, "within_tolerance"), field(a, "pairs")) {
            (Some(J::Int(w)), Some(J::Int(p))) => format!("{w}/{p}"),
            _ => "n/a".to_string(),
        },
        None => "n/a".to_string(),
    };
    format!(
        "cpu ref within tol: init {} short {} full {}",
        within("initial_energy_agreement"),
        within("short_run_final_energy_agreement"),
        within("full_run_final_energy_agreement")
    )
}

fn agreement_json(a: &EnergyAgreement, tolerance: f64) -> J {
    let finite = |x: f64| if x.is_finite() { n(x) } else { J::Null };
    obj(vec![
        ("tolerance_kcal_mol", n(tolerance)),
        ("pairs", i(a.pairs)),
        ("within_tolerance", i(a.within_tolerance)),
        ("non_finite", i(a.non_finite)),
        ("mean_gpu_minus_cpu", finite(a.mean_delta)),
        ("max_abs_gpu_minus_cpu", finite(a.max_abs_delta)),
    ])
}

/// CPU FP64 `fd-optim` OPT-01 at the same history from the same starts.
/// Diagnostic only: FP32/FP64 line searches can settle on different sides of
/// a grid-cell kink, so agreement counts are reported, never asserted.
#[allow(clippy::too_many_arguments)]
fn cpu_history_reference(
    reference: &CpuLbfgsReference,
    poses: &[LocalOptPoseF32],
    history: u32,
    full: LocalOptOptions,
    short: LocalOptOptions,
    gpu_initial: &[f64],
    gpu_short: &Result<Vec<f64>, String>,
    gpu_final: &[f64],
) -> J {
    let run = |options: &LocalOptOptions| -> Result<Vec<_>, String> {
        poses
            .iter()
            .map(|p| reference.minimize(p, history, options))
            .collect()
    };
    let (cpu_full, cpu_short) = match (run(&full), run(&short)) {
        (Ok(f), Ok(s)) => (f, s),
        (Err(e), _) | (_, Err(e)) => {
            return obj(vec![("status", s("error")), ("error", s(&e))]);
        }
    };
    let cpu_initial: Vec<f64> = cpu_full.iter().map(|o| o.initial_energy).collect();
    let cpu_final: Vec<f64> = cpu_full.iter().map(|o| o.energy).collect();
    let cpu_short_final: Vec<f64> = cpu_short.iter().map(|o| o.energy).collect();
    let evals: Vec<f64> = cpu_full.iter().map(|o| o.evaluations as f64).collect();
    let iters: Vec<f64> = cpu_full.iter().map(|o| o.iterations as f64).collect();
    let mut term: BTreeMap<String, usize> = BTreeMap::new();
    for o in &cpu_full {
        *term.entry(o.termination.clone()).or_default() += 1;
    }
    let short_json = match gpu_short {
        Ok(gpu) => agreement_json(
            &energy_agreement(gpu, &cpu_short_final, CPU_REF_SHORT_TOL),
            CPU_REF_SHORT_TOL,
        ),
        Err(e) => obj(vec![("status", s("gpu-error")), ("error", s(e))]),
    };
    obj(vec![
        ("status", s("completed")),
        ("optimizer", s("fd_optim::minimize_lbfgs (FP64)")),
        ("lbfgs_history", i(history as usize)),
        ("final_energy", stats_json(&summarize(&cpu_final))),
        ("mean_evaluations", n(mean(&evals))),
        ("mean_iterations", n(mean(&iters))),
        (
            "termination",
            J::Obj(term.into_iter().map(|(k, v)| (k, i(v))).collect()),
        ),
        (
            "initial_energy_agreement",
            agreement_json(
                &energy_agreement(gpu_initial, &cpu_initial, CPU_REF_INITIAL_TOL),
                CPU_REF_INITIAL_TOL,
            ),
        ),
        ("short_run_max_iterations", i(short.max_iterations as usize)),
        ("short_run_final_energy_agreement", short_json),
        (
            "full_run_final_energy_agreement",
            agreement_json(
                &energy_agreement(gpu_final, &cpu_final, CPU_REF_FULL_TOL),
                CPU_REF_FULL_TOL,
            ),
        ),
    ])
}

// ---------------------------------------------------------------------------
// Part C: end-to-end `ferrumdock dock`.
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct DockSpec {
    complex: &'static str,
    optimizer: &'static str,
    scoring: &'static str,
    exhaustiveness: u32,
    mc_steps: u32,
    local_evals: u32,
    seed: u64,
}

/// Metrics are `None` until parsed from stdout/poses; unavailable values are
/// serialized as JSON `null`, never as zero.
#[derive(Default, Clone)]
struct DockOut {
    ran: bool,
    error: String,
    best_score: Option<f64>,
    total_evaluations: Option<f64>,
    gpu_kernel_ms: Option<f64>,
    gpu_grid_kernel_ms: Option<f64>,
    grid_build_ms: Option<f64>,
    total_ms: Option<f64>,
    /// `None` when the process never started (spawn failure) or was skipped.
    wall_ms: Option<f64>,
    modes: Option<usize>,
    rmsd_top1: Option<f64>,
    rmsd_min: Option<f64>,
    rmsd_min_rank: Option<usize>,
    sym_rmsd_top1: Option<f64>,
    sym_rmsd_min: Option<f64>,
    sym_rmsd_min_rank: Option<usize>,
    automorphism_count: usize,
    automorphism_exact: bool,
    cuda_device: String,
    /// `ptx=` token of the `cuda_device` line; only `rust-bundled` is accepted.
    ptx_source: Option<String>,
}

impl DockOut {
    /// A run counts as completed only when every required metric is finite.
    fn completed(&self) -> bool {
        let fin = |v: Option<f64>| v.is_some_and(f64::is_finite);
        self.ran
            && self.error.is_empty()
            && fin(self.best_score)
            && fin(self.total_evaluations)
            && fin(self.gpu_kernel_ms)
            && fin(self.total_ms)
            && fin(self.wall_ms)
            && fin(self.rmsd_top1)
            && fin(self.rmsd_min)
            && fin(self.sym_rmsd_top1)
            && fin(self.sym_rmsd_min)
            && self.ptx_source.as_deref() == Some(RUST_PTX_SOURCE)
    }

    fn missing_metrics(&self) -> String {
        let fin = |v: Option<f64>| v.is_some_and(f64::is_finite);
        [
            ("best_reported_score_kcal_mol", fin(self.best_score)),
            ("total_evaluations", fin(self.total_evaluations)),
            ("gpu_kernel_ms", fin(self.gpu_kernel_ms)),
            ("total_ms", fin(self.total_ms)),
            ("process_wall_ms", fin(self.wall_ms)),
            ("rmsd_top1", fin(self.rmsd_top1)),
            ("rmsd_min", fin(self.rmsd_min)),
            ("sym_rmsd_top1", fin(self.sym_rmsd_top1)),
            ("sym_rmsd_min", fin(self.sym_rmsd_min)),
            (
                "ptx_source",
                self.ptx_source.as_deref() == Some(RUST_PTX_SOURCE),
            ),
        ]
        .iter()
        .filter(|(_, ok)| !ok)
        .map(|(k, _)| *k)
        .collect::<Vec<_>>()
        .join(", ")
    }
}

fn variant_params_json(p: &LocalOptVariantParams) -> J {
    obj(vec![
        ("lbfgs_history", i(p.lbfgs_history as usize)),
        ("cautious_eps", n(f64::from(p.cautious_eps))),
        ("curvature_c2", n(f64::from(p.curvature_c2))),
        ("max_step", n(f64::from(p.max_step))),
        ("adadelta_rho", n(f64::from(p.adadelta_rho))),
        ("adadelta_eps", n(f64::from(p.adadelta_eps))),
        (
            "adadelta_max_step_norm",
            n(f64::from(p.adadelta_max_step_norm)),
        ),
    ])
}

/// Effective parameters `ferrumdock dock` hands to the CUDA optimizer: the
/// `fd-optim` defaults (history capped at 7), with `dock` overriding the
/// ADADELTA regularizer and step cap for opt03 only (`dock.rs`).
fn dock_effective_params(optimizer: &str) -> LocalOptVariantParams {
    let mut p = LocalOptVariantParams::default();
    if optimizer == "opt03" {
        p.adadelta_eps = 1e-3;
        p.adadelta_max_step_norm = 0.5;
    }
    p
}

fn opt_n(x: Option<f64>) -> J {
    match x {
        Some(v) if v.is_finite() => n(v),
        _ => J::Null,
    }
}

fn opt_s(x: Option<&str>) -> J {
    x.map_or(J::Null, s)
}

/// Reads the PTX provenance field from the CLI device tuple, independently of
/// the positions of the other fields.
fn parse_cuda_ptx_source(device: &str) -> Option<String> {
    let (_, inner) = device.trim().strip_suffix(')')?.rsplit_once('(')?;
    inner
        .split(',')
        .find_map(|field| field.trim().strip_prefix("ptx="))
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
}

fn opt_i(x: Option<usize>) -> J {
    x.map_or(J::Null, i)
}

fn opt_fmt(x: Option<f64>, width: usize, prec: usize) -> String {
    x.map_or_else(
        || format!("{:>width$}", "n/a"),
        |v| format!("{v:>width$.prec$}"),
    )
}

fn parse_pose_models(path: &Path) -> Result<Vec<Vec<[f64; 3]>>, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut models = Vec::new();
    let mut cur: Vec<[f64; 3]> = Vec::new();
    for line in text.lines() {
        if line.starts_with("MODEL") {
            cur.clear();
        } else if line.starts_with("ENDMDL") {
            models.push(std::mem::take(&mut cur));
        } else if line.starts_with("ATOM") || line.starts_with("HETATM") {
            let ad = line.split_ascii_whitespace().last().unwrap_or("");
            if ad == "H" || ad == "HD" {
                continue;
            }
            let c = |a: usize, b: usize| {
                line.get(a..b)
                    .and_then(|t| t.trim().parse::<f64>().ok())
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("malformed pose coordinate in line: {line}"))
            };
            cur.push([c(30, 38)?, c(38, 46)?, c(46, 54)?]);
        }
    }
    if !cur.is_empty() {
        return Err("truncated poses.pdbqt: MODEL without ENDMDL".to_string());
    }
    Ok(models)
}

fn heavy_rmsd(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(p, q)| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>())
        .sum();
    (sum / a.len() as f64).sqrt()
}

fn sym_heavy_rmsd(a: &[[f64; 3]], b: &[[f64; 3]], group: &AutomorphismGroup) -> f64 {
    assert_eq!(a.len(), group.atom_count);
    assert_eq!(b.len(), group.atom_count);
    let mut best_sq = f64::INFINITY;
    for perm in &group.permutations {
        let mut sum_sq = 0.0;
        for (i, &mapped) in perm.iter().enumerate() {
            let p = a[i];
            let q = b[mapped];
            sum_sq += (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
        }
        if sum_sq < best_sq {
            best_sq = sum_sq;
        }
    }
    (best_sq / a.len() as f64).sqrt()
}

fn run_dock(
    bin: &Path,
    fx: &Fixture,
    spec: &DockSpec,
    crystal: &[[f64; 3]],
    group: &AutomorphismGroup,
    seq: usize,
) -> DockOut {
    let out_dir = env::temp_dir().join(format!("fd009-bench-{}-{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let started = Instant::now();
    let result = Command::new(bin)
        .arg("dock")
        .args(["--receptor"])
        .arg(fx.dir.join("receptor.fdmol"))
        .arg("--ligand")
        .arg(fx.dir.join("ligand.fdmol"))
        .arg("--box-json")
        .arg(fx.dir.join("box.json"))
        .arg("--out-dir")
        .arg(&out_dir)
        .args(["--backend", "cuda", "--optimizer", spec.optimizer])
        .args(["--scoring", spec.scoring])
        .args(["--seed", &spec.seed.to_string()])
        .args(["--exhaustiveness", &spec.exhaustiveness.to_string()])
        .args(["--mc-steps", &spec.mc_steps.to_string()])
        .args(["--local-evals", &spec.local_evals.to_string()])
        .output();
    let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
    let mut out = DockOut {
        wall_ms: result.is_ok().then_some(wall_ms),
        ..DockOut::default()
    };
    match result {
        Err(e) => out.error = format!("spawn failed: {e}"),
        Ok(o) if !o.status.success() => {
            out.error = format!(
                "exit {:?}: {}",
                o.status.code(),
                String::from_utf8_lossy(&o.stderr).trim()
            )
        }
        Ok(o) => {
            out.ran = true;
            let text = String::from_utf8_lossy(&o.stdout);
            for line in text.lines() {
                let Some((k, v)) = line.split_once(" = ") else {
                    continue;
                };
                let num = || {
                    v.split_whitespace()
                        .next()
                        .and_then(|t| t.parse::<f64>().ok())
                };
                match k {
                    "best_reported_score_kcal_mol" => {
                        out.best_score = num().filter(|v| v.is_finite())
                    }
                    "total_evaluations" => out.total_evaluations = num().filter(|v| v.is_finite()),
                    "gpu_kernel_ms" => out.gpu_kernel_ms = num().filter(|v| v.is_finite()),
                    "gpu_grid_kernel_ms" => {
                        out.gpu_grid_kernel_ms = num().filter(|v| v.is_finite())
                    }
                    "grid_build_ms" => out.grid_build_ms = num().filter(|v| v.is_finite()),
                    "total_ms" => out.total_ms = num().filter(|v| v.is_finite()),
                    "modes_written" => out.modes = num().filter(|v| *v >= 0.0).map(|v| v as usize),
                    "cuda_device" => {
                        out.cuda_device = v.to_string();
                        out.ptx_source = parse_cuda_ptx_source(v);
                    }
                    _ => {}
                }
            }
            let models = parse_pose_models(&out_dir.join("poses.pdbqt"));
            if let Err(e) = &models {
                out.error = e.clone();
            }
            let models = models.unwrap_or_default();
            if out.error.is_empty()
                && !models.is_empty()
                && models.iter().all(|m| m.len() == crystal.len())
            {
                out.automorphism_count = group.permutations.len();
                out.automorphism_exact = group.exact;
                let r: Vec<f64> = models.iter().map(|m| heavy_rmsd(crystal, m)).collect();
                out.rmsd_top1 = Some(r[0]).filter(|v| v.is_finite());
                let (idx, min) =
                    r.iter().enumerate().fold(
                        (0, f64::MAX),
                        |a, (k, v)| if *v < a.1 { (k, *v) } else { a },
                    );
                out.rmsd_min = Some(min).filter(|v| v.is_finite());
                out.rmsd_min_rank = Some(idx + 1);

                let sr: Vec<f64> = models
                    .iter()
                    .map(|m| sym_heavy_rmsd(crystal, m, group))
                    .collect();
                out.sym_rmsd_top1 = Some(sr[0]).filter(|v| v.is_finite());
                let (sidx, smin) =
                    sr.iter().enumerate().fold(
                        (0, f64::MAX),
                        |a, (k, v)| if *v < a.1 { (k, *v) } else { a },
                    );
                out.sym_rmsd_min = Some(smin).filter(|v| v.is_finite());
                out.sym_rmsd_min_rank = Some(sidx + 1);
            } else if out.error.is_empty() {
                out.error = "pose heavy-atom count differs from crystal ligand".to_string();
            }
        }
    }
    let _ = fs::remove_dir_all(&out_dir);
    if out.ran && out.error.is_empty() && out.ptx_source.as_deref() != Some(RUST_PTX_SOURCE) {
        out.error = format!(
            "ferrumdock binary must report ptx={RUST_PTX_SOURCE} (got {}); use the Rust CUDA build of ferrumdock from this checkout",
            out.ptx_source.as_deref().unwrap_or("none")
        );
    }
    if out.ran && out.error.is_empty() && !out.completed() {
        out.error = format!("missing or non-finite metrics: {}", out.missing_metrics());
    }
    out
}

fn dock_json(spec: &DockSpec, o: &DockOut) -> J {
    obj(vec![
        ("complex", s(spec.complex)),
        ("optimizer", s(spec.optimizer)),
        ("scoring", s(spec.scoring)),
        ("exhaustiveness", i(spec.exhaustiveness as usize)),
        ("mc_steps", i(spec.mc_steps as usize)),
        ("local_evals", i(spec.local_evals as usize)),
        ("seed", u(spec.seed)),
        ("completed", J::Bool(o.completed())),
        (
            "error",
            if o.error.is_empty() {
                J::Null
            } else {
                s(&o.error)
            },
        ),
        ("best_reported_score_kcal_mol", opt_n(o.best_score)),
        ("rmsd_top1_angstrom", opt_n(o.rmsd_top1)),
        ("rmsd_min_over_modes_angstrom", opt_n(o.rmsd_min)),
        ("rmsd_min_mode_rank", opt_i(o.rmsd_min_rank)),
        ("sym_rmsd_top1_angstrom", opt_n(o.sym_rmsd_top1)),
        ("sym_rmsd_min_over_modes_angstrom", opt_n(o.sym_rmsd_min)),
        ("sym_rmsd_min_mode_rank", opt_i(o.sym_rmsd_min_rank)),
        (
            "automorphism_count",
            if o.automorphism_count > 0 {
                i(o.automorphism_count)
            } else {
                J::Null
            },
        ),
        (
            "automorphism_exact",
            if o.automorphism_count > 0 {
                J::Bool(o.automorphism_exact)
            } else {
                J::Null
            },
        ),
        ("modes_written", opt_i(o.modes)),
        ("total_evaluations", opt_n(o.total_evaluations)),
        ("gpu_grid_kernel_ms", opt_n(o.gpu_grid_kernel_ms)),
        ("gpu_kernel_ms", opt_n(o.gpu_kernel_ms)),
        ("grid_build_ms", opt_n(o.grid_build_ms)),
        ("total_ms", opt_n(o.total_ms)),
        ("process_wall_ms", opt_n(o.wall_ms)),
        (
            "cuda_device",
            opt_s(Some(o.cuda_device.as_str()).filter(|d| !d.is_empty())),
        ),
        ("ptx_source", opt_s(o.ptx_source.as_deref())),
    ])
}

struct DockRunner<'a> {
    bin: &'a Path,
    start: Instant,
    max_seconds: f64,
    seq: usize,
}

impl DockRunner<'_> {
    fn run(
        &mut self,
        fx: &Fixture,
        crystal: &[[f64; 3]],
        group: &AutomorphismGroup,
        spec: &DockSpec,
    ) -> DockOut {
        if self.start.elapsed().as_secs_f64() > self.max_seconds {
            return DockOut {
                error: "skipped: --max-seconds exceeded".to_string(),
                ..DockOut::default()
            };
        }
        self.seq += 1;
        let out = run_dock(self.bin, fx, spec, crystal, group, self.seq);
        println!(
            "  dock {:>4} {:>5} {:>7} s={} ex={} mc={:>3} ev={} -> score {} raw1 {} sym1 {} smin {} gpu {} ms total {} ms{}",
            spec.complex, spec.optimizer, spec.scoring, spec.seed, spec.exhaustiveness, spec.mc_steps,
            spec.local_evals, opt_fmt(out.best_score, 8, 3), opt_fmt(out.rmsd_top1, 6, 2),
            opt_fmt(out.sym_rmsd_top1, 6, 2), opt_fmt(out.sym_rmsd_min, 6, 2),
            opt_fmt(out.gpu_kernel_ms, 8, 1), opt_fmt(out.total_ms, 8, 1),
            if out.error.is_empty() { String::new() } else { format!(" ERROR {}", out.error) }
        );
        out
    }
}

// ---------------------------------------------------------------------------
// Main.
// ---------------------------------------------------------------------------

fn tool_output(cmd: &str, args: &[&str]) -> String {
    Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unavailable".to_string())
}

fn ptx_header(ptx: &str) -> String {
    let mut parts = Vec::new();
    for line in ptx.lines() {
        let l = line.trim();
        if l.starts_with(".version") || l.starts_with(".target") || l.starts_with(".address_size") {
            parts.push(l);
        }
    }
    parts.join("; ")
}

fn parse_csv_u32(raw: &str, flag: &str) -> Vec<u32> {
    let vals: Vec<u32> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<u32>()
                .unwrap_or_else(|_| panic!("{flag}: invalid integer {s:?}"))
        })
        .collect();
    assert!(!vals.is_empty(), "{flag}: must not be empty");
    assert!(
        vals.iter().all(|&v| v >= 1),
        "{flag}: all values must be >= 1"
    );
    vals
}

fn parse_csv_u64(raw: &str, flag: &str) -> Vec<u64> {
    let vals: Vec<u64> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<u64>()
                .unwrap_or_else(|_| panic!("{flag}: invalid unsigned integer {s:?}"))
        })
        .collect();
    assert!(!vals.is_empty(), "{flag}: must not be empty");
    vals
}

fn agg_stats_json(vals: &[f64]) -> J {
    if vals.is_empty() {
        return J::Null;
    }
    let d = summarize(vals);
    obj(vec![
        ("mean", n(d.mean())),
        ("min", n(d.min)),
        ("max", n(d.max)),
    ])
}

#[derive(Clone)]
struct DockRunRecord {
    spec: DockSpec,
    out: DockOut,
}

fn summarize_dock_group(records: &[DockRunRecord], seeds: &[u64], group_by_scoring: bool) -> J {
    let mut keys: Vec<&'static str> = Vec::new();
    for r in records {
        let k = if group_by_scoring {
            r.spec.scoring
        } else {
            r.spec.optimizer
        };
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    let key_name = if group_by_scoring {
        "scoring"
    } else {
        "optimizer"
    };

    let mut per_seed_mean = Vec::new();
    let mut across_seeds = Vec::new();
    let mut per_complex = Vec::new();

    for &key in &keys {
        let mut seed_scores = Vec::new();
        let mut seed_raw1 = Vec::new();
        let mut seed_raw_min = Vec::new();
        let mut seed_sym1 = Vec::new();
        let mut seed_sym_min = Vec::new();
        let mut seed_evals = Vec::new();
        let mut seed_gpu_ms = Vec::new();
        let mut seed_total_ms = Vec::new();

        for &seed in seeds {
            let matching: Vec<&DockRunRecord> = records
                .iter()
                .filter(|r| {
                    let k = if group_by_scoring {
                        r.spec.scoring
                    } else {
                        r.spec.optimizer
                    };
                    r.spec.seed == seed && k == key
                })
                .collect();
            let completed: Vec<&DockRunRecord> = matching
                .iter()
                .copied()
                .filter(|r| r.out.completed())
                .collect();
            let all_ok = !matching.is_empty() && completed.len() == matching.len();
            let avg = |f: fn(&DockOut) -> Option<f64>| -> Option<f64> {
                if !all_ok {
                    return None;
                }
                let vals: Vec<f64> = completed.iter().filter_map(|r| f(&r.out)).collect();
                (vals.len() == completed.len()).then(|| mean(&vals))
            };
            let m_score = avg(|o| o.best_score);
            let m_raw1 = avg(|o| o.rmsd_top1);
            let m_raw_min = avg(|o| o.rmsd_min);
            let m_sym1 = avg(|o| o.sym_rmsd_top1);
            let m_sym_min = avg(|o| o.sym_rmsd_min);
            let m_evals = avg(|o| o.total_evaluations);
            let m_gpu = avg(|o| o.gpu_kernel_ms);
            let m_total = avg(|o| o.total_ms);

            if let (
                Some(sc),
                Some(r1),
                Some(rm),
                Some(s1),
                Some(sm),
                Some(ev),
                Some(gp),
                Some(tt),
            ) = (
                m_score, m_raw1, m_raw_min, m_sym1, m_sym_min, m_evals, m_gpu, m_total,
            ) {
                seed_scores.push(sc);
                seed_raw1.push(r1);
                seed_raw_min.push(rm);
                seed_sym1.push(s1);
                seed_sym_min.push(sm);
                seed_evals.push(ev);
                seed_gpu_ms.push(gp);
                seed_total_ms.push(tt);
            }

            per_seed_mean.push(obj(vec![
                ("seed", u(seed)),
                (key_name, s(key)),
                ("completed_complexes", i(completed.len())),
                ("expected_complexes", i(matching.len())),
                ("mean_score_kcal_mol", opt_n(m_score)),
                ("mean_raw_rmsd_top1_angstrom", opt_n(m_raw1)),
                ("mean_raw_rmsd_min_angstrom", opt_n(m_raw_min)),
                ("mean_sym_rmsd_top1_angstrom", opt_n(m_sym1)),
                ("mean_sym_rmsd_min_angstrom", opt_n(m_sym_min)),
                ("mean_total_evaluations", opt_n(m_evals)),
                ("mean_gpu_kernel_ms", opt_n(m_gpu)),
                ("mean_total_ms", opt_n(m_total)),
            ]));
        }

        across_seeds.push(obj(vec![
            (key_name, s(key)),
            ("complete_seeds", i(seed_scores.len())),
            ("requested_seeds", i(seeds.len())),
            ("score_kcal_mol", agg_stats_json(&seed_scores)),
            ("raw_rmsd_top1_angstrom", agg_stats_json(&seed_raw1)),
            ("raw_rmsd_min_angstrom", agg_stats_json(&seed_raw_min)),
            ("sym_rmsd_top1_angstrom", agg_stats_json(&seed_sym1)),
            ("sym_rmsd_min_angstrom", agg_stats_json(&seed_sym_min)),
            ("total_evaluations", agg_stats_json(&seed_evals)),
            ("gpu_kernel_ms", agg_stats_json(&seed_gpu_ms)),
            ("total_ms", agg_stats_json(&seed_total_ms)),
        ]));

        for &cid in &COMPLEX_IDS {
            let completed: Vec<&DockRunRecord> = records
                .iter()
                .filter(|r| {
                    let k = if group_by_scoring {
                        r.spec.scoring
                    } else {
                        r.spec.optimizer
                    };
                    r.spec.complex == cid && k == key && r.out.completed()
                })
                .collect();
            let get = |f: fn(&DockOut) -> Option<f64>| -> Vec<f64> {
                completed.iter().filter_map(|r| f(&r.out)).collect()
            };
            per_complex.push(obj(vec![
                ("complex", s(cid)),
                (key_name, s(key)),
                ("complete_seeds", i(completed.len())),
                ("score_kcal_mol", agg_stats_json(&get(|o| o.best_score))),
                (
                    "raw_rmsd_top1_angstrom",
                    agg_stats_json(&get(|o| o.rmsd_top1)),
                ),
                (
                    "raw_rmsd_min_angstrom",
                    agg_stats_json(&get(|o| o.rmsd_min)),
                ),
                (
                    "sym_rmsd_top1_angstrom",
                    agg_stats_json(&get(|o| o.sym_rmsd_top1)),
                ),
                (
                    "sym_rmsd_min_angstrom",
                    agg_stats_json(&get(|o| o.sym_rmsd_min)),
                ),
                (
                    "total_evaluations",
                    agg_stats_json(&get(|o| o.total_evaluations)),
                ),
                ("gpu_kernel_ms", agg_stats_json(&get(|o| o.gpu_kernel_ms))),
                ("total_ms", agg_stats_json(&get(|o| o.total_ms))),
            ]));
        }
    }

    obj(vec![
        ("per_seed_mean_over_complexes", J::Arr(per_seed_mean)),
        ("across_seeds_mean", J::Arr(across_seeds)),
        ("per_complex_across_seeds", J::Arr(per_complex)),
    ])
}

fn warp_bfgs_sweep(root: &Path) {
    let session = CudaSession::new(0).expect("CUDA device 0");
    let profile = CudaScoringProfile::Vina;
    let hash = fd_cuda::grid_ptx_sha256();
    println!("ptx,fixture,dof,pairs,width,rep,kernel_ms,wall_ms,evaluations,updates,trials,failed,receipt_sha256");
    for id in COMPLEX_IDS {
        let fx = load_fixture(root, id);
        let desc = build_ligand_desc(&fx, profile);
        let header = grid_layout(fx.box_center, fx.box_size).0;
        let (grid, _) = session
            .build_box_clamped_grid(header, &sites_of(&fx, profile), profile)
            .unwrap();
        let poses = poses_in_box(&fx, &fx, 16384, POSE_SEED);
        let mut ws =
            GpuLocalOptWorkspace::new_rust(&grid, &desc, profile.default_weights(), poses.len())
                .unwrap();
        for width in [64, 1024, 4096, 16384] {
            let mut solve = || {
                ws.minimize_batch_with_variant_and_mapping(
                    &grid,
                    CudaLocalOptimizerVariant::Opt00Bfgs,
                    fd_cuda::GridKernelMapping::WarpPerPose,
                    &poses[..width],
                    LocalOptOptions {
                        max_evaluations: LOCAL_EVALS,
                        ..Default::default()
                    },
                    LocalOptVariantParams::default(),
                )
                .unwrap()
            };
            drop(solve());
            for rep in 0..OPT_REPEATS {
                let t = Instant::now();
                let res = solve();
                let wall = t.elapsed().as_secs_f64() * 1000.;
                let r = &res.results;
                assert_eq!(r.len(), width);
                let evals: u64 = r.iter().map(|v| u64::from(v.evaluations)).sum();
                let updates: u64 = r.iter().map(|v| u64::from(v.iterations)).sum();
                let trials: u64 = r.iter().map(|v| u64::from(v.line_search_steps)).sum();
                let failed = r
                    .iter()
                    .filter(|v| {
                        matches!(
                            v.termination,
                            LocalOptTermination::LineSearchFailed
                                | LocalOptTermination::NumericalFailure
                        )
                    })
                    .count();
                let digest = fd_core::sha256::sha256_hex(format!("{r:?}").as_bytes());
                println!("{hash},{id},{},{},{width},{rep},{},{wall},{evals},{updates},{trials},{failed},{digest}",6+desc.joints.len(),fx.ligand.intra_pairs.len(),res.timing.kernel_ms);
            }
        }
    }
}

fn main() {
    let started = Instant::now();
    let args: Vec<String> = env::args().skip(1).collect();
    let opt = |key: &str| {
        args.iter()
            .position(|a| a == key)
            .and_then(|p| args.get(p + 1).cloned())
    };
    let json_path = opt("--json");
    let fixtures = opt("--fixtures").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/pdb_complexes"
        ))
    });
    if args.iter().any(|a| a == "--warp-bfgs-sweep") {
        assert_eq!(args.len(), 1, "--warp-bfgs-sweep is standalone");
        return warp_bfgs_sweep(&fixtures);
    }
    let max_seconds: f64 =
        opt("--max-seconds").map_or(600.0, |v| v.parse().expect("--max-seconds"));
    let repeats: usize = opt("--grid-repeats").map_or(5, |v| v.parse().expect("--grid-repeats"));
    let dock_seeds: Vec<u64> = if let Some(raw) = opt("--dock-seeds") {
        parse_csv_u64(&raw, "--dock-seeds")
    } else if let Some(raw) = opt("--dock-seed") {
        vec![raw.parse().expect("--dock-seed")]
    } else {
        vec![42, 43, 44]
    };
    let first_order = args.iter().any(|a| a == "--first-order");
    let diagnostics = args.iter().any(|a| a == "--budget-diagnostics");
    let lbfgs_histories: Vec<u32> = opt("--lbfgs-history").map_or_else(
        || DEFAULT_LBFGS_HISTORIES.to_vec(),
        |raw| parse_csv_u32(&raw, "--lbfgs-history"),
    );
    let skip_dock = args.iter().any(|a| a == "--skip-dock");
    if first_order && !skip_dock {
        eprintln!("--first-order requires --skip-dock");
        std::process::exit(2);
    }
    let probe = args.iter().any(|a| a == "--parallel-armijo-probe");
    if probe && (!skip_dock || !cfg!(all(target_os = "linux", target_pointer_width = "64"))) {
        eprintln!("--parallel-armijo-probe requires --skip-dock on Linux x86_64");
        std::process::exit(2);
    }
    let trial = match (
        args.iter().any(|a| a == "--opt01-warp"),
        args.iter().any(|a| a == "--opt01-normalized-first-trial"),
    ) {
        (false, false) => "thread",
        (true, false) if skip_dock => "warp",
        (false, true) if skip_dock => "warp-normalized",
        _ => {
            eprintln!("select one OPT-01 trial with --skip-dock");
            std::process::exit(2);
        }
    };
    let box_clamped = args.iter().any(|a| a == "--box-clamped");
    if diagnostics && trial == "thread" {
        eprintln!("--budget-diagnostics requires an OPT-01 warp trial");
        std::process::exit(2);
    }
    if box_clamped && !skip_dock {
        eprintln!("--box-clamped is a local optimizer control; requires --skip-dock");
        std::process::exit(2);
    }
    let bin = opt("--ferrumdock-bin")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            env::current_exe()
                .expect("current_exe")
                .parent()
                .and_then(Path::parent)
                .expect("target dir")
                .join("ferrumdock")
        });
    if cfg!(debug_assertions) {
        eprintln!("warning: debug build; timings are not meaningful, use --release");
    }

    let session = CudaSession::new(0).expect("CUDA session on device 0 (live GPU required)");
    let fixtures_loaded: Vec<Fixture> = COMPLEX_IDS
        .iter()
        .map(|id| load_fixture(&fixtures, id))
        .collect();
    let groups: Vec<_> = fixtures_loaded
        .iter()
        .map(|fx| automorphisms(&fx.ligand))
        .collect();
    let ligand_automorphisms: Vec<J> = fixtures_loaded
        .iter()
        .zip(&groups)
        .map(|(fx, g)| {
            obj(vec![
                ("complex", s(fx.id)),
                ("heavy_atom_count", i(g.atom_count)),
                ("automorphism_count", i(g.permutations.len())),
                ("exact", J::Bool(g.exact)),
                ("metric_name", s(g.metric_name())),
            ])
        })
        .collect();

    println!("== Part A: GPU vs CPU FP64 receptor grid (0.375 A) ==");
    let mut grid_rows = Vec::new();
    let mut grids: BTreeMap<(usize, usize), fd_cuda::GpuReceptorGrid> = BTreeMap::new();
    let mut device_timing = None;
    for (fi, fx) in fixtures_loaded.iter().enumerate() {
        for (pi, profile) in PROFILES.iter().enumerate() {
            let (row, grid, timing) = run_grid_part(&session, fx, *profile, repeats, box_clamped);
            if let J::Obj(items) = &row {
                let get = |k: &str| match items.iter().find(|(kk, _)| kk == k) {
                    Some((_, J::Num(v))) => *v,
                    _ => f64::NAN,
                };
                println!(
                    "  {:>4} {:>7}: cpu {:>9.1} ms | gpu kernel {:>7.3} ms wall {:>7.3} ms | speedup kernel {:>8.1}x wall {:>8.1}x | max|err| {:.3e}",
                    fx.id, profile_name(*profile), get("cpu_fp64_single_thread_ms"),
                    get("gpu_kernel_ms_mean"), get("gpu_host_wall_ms_mean"),
                    get("speedup_kernel_only"), get("speedup_host_wall"),
                    get("max_abs_error_vs_cpu_fp64_f32")
                );
            }
            grid_rows.push(row);
            grids.insert((fi, pi), grid);
            device_timing.get_or_insert(timing);
        }
    }
    let device = device_timing.expect("device timing");

    println!("== Part B: matched-start local optimization ({NUM_POSES} poses, max_evaluations={LOCAL_EVALS}) ==");
    let mut opt_rows = Vec::new();
    let mut opt01_history_rows = Vec::new();
    let mut armijo_rows: Vec<J> = Vec::new();
    let opt_cases = PART_B_CASES;
    for (fi, pi) in opt_cases {
        let fx = &fixtures_loaded[fi];
        let profile = PROFILES[pi];
        let seed = POSE_SEED ^ (fi as u64).wrapping_mul(0x9e37_79b9);
        let poses = poses_in_box(fx, fx, NUM_POSES, seed);
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        if probe {
            armijo_rows.push(parallel_armijo_probe(
                &session,
                fx,
                profile,
                &grids[&(fi, pi)],
                &poses,
            ));
        }
        let row = run_opt_part(fx, profile, &grids[&(fi, pi)], &poses, first_order);
        if let J::Obj(items) = &row {
            if let Some((_, J::Arr(vs))) = items.iter().find(|(k, _)| k == "variants") {
                for v in vs {
                    if let J::Obj(f) = v {
                        let g = |k: &str| f.iter().find(|(kk, _)| kk == k).map(|(_, v)| v);
                        let num = |k: &str| match g(k) {
                            Some(J::Num(x)) => *x,
                            _ => f64::NAN,
                        };
                        let med = match g("final_energy") {
                            Some(J::Obj(e)) => match e.iter().find(|(k, _)| k == "median") {
                                Some((_, J::Num(x))) => *x,
                                _ => f64::NAN,
                            },
                            _ => f64::NAN,
                        };
                        let name = match g("optimizer") {
                            Some(J::Str(x)) => x.clone(),
                            _ => String::new(),
                        };
                        println!(
                            "  {:>4} {:>7} {}: median final {:>9.3} | mean evals {:>6.1} | kernel {:>7.3} ms wall {:>7.3} ms",
                            fx.id, profile_name(profile), name, med, num("mean_evaluations"),
                            num("kernel_ms_mean"), num("wall_ms_mean")
                        );
                    }
                }
            }
        }
        opt_rows.push(row);

        let h_row = run_opt01_history_ablation(
            fx,
            profile,
            &grids[&(fi, pi)],
            &poses,
            &lbfgs_histories,
            &CpuLbfgsReference::build(fx, profile),
            trial,
            diagnostics,
        );
        if let J::Obj(items) = &h_row {
            if let Some((_, J::Arr(hs))) = items.iter().find(|(k, _)| k == "histories") {
                for h in hs {
                    if let J::Obj(f) = h {
                        let g = |k: &str| f.iter().find(|(kk, _)| kk == k).map(|(_, v)| v);
                        let m = match g("lbfgs_history") {
                            Some(J::Int(x)) => *x,
                            _ => 0,
                        };
                        let status = match g("status") {
                            Some(J::Str(x)) => x.as_str(),
                            _ => "",
                        };
                        if status == "completed" {
                            let med = match g("final_energy") {
                                Some(J::Obj(e)) => match e.iter().find(|(k, _)| k == "median") {
                                    Some((_, J::Num(x))) => *x,
                                    _ => f64::NAN,
                                },
                                _ => f64::NAN,
                            };
                            let evals = match g("mean_evaluations") {
                                Some(J::Num(x)) => *x,
                                _ => f64::NAN,
                            };
                            let kms = match g("kernel_ms_mean") {
                                Some(J::Num(x)) => *x,
                                _ => f64::NAN,
                            };
                            println!(
                                "  {:>4} {:>7} opt01 m={:>2}: median final {:>9.3} | mean evals {:>6.1} | kernel {:>7.3} ms | {}",
                                fx.id, profile_name(profile), m, med, evals, kms,
                                cpu_reference_summary(g("cpu_fp64_reference"))
                            );
                        } else {
                            let err = match g("error") {
                                Some(J::Str(x)) => x.as_str(),
                                _ => "",
                            };
                            println!(
                                "  {:>4} {:>7} opt01 m={:>2}: {} ({})",
                                fx.id,
                                profile_name(profile),
                                m,
                                status,
                                err
                            );
                        }
                    }
                }
            }
        }
        opt01_history_rows.push(h_row);
    }
    drop(grids);

    let mut equal_eval = Vec::new();
    let mut equal_time = Vec::new();
    let mut scoring_rows = Vec::new();
    let mut equal_eval_recs = Vec::new();
    let mut equal_time_recs = Vec::new();
    let mut scoring_recs = Vec::new();
    let mut dock_note = "skipped (--skip-dock)".to_string();
    if !skip_dock {
        let seed_list = dock_seeds
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        dock_note = format!("ferrumdock dock --backend cuda, seeds [{seed_list}], device 0");
        assert!(
            bin.exists(),
            "ferrumdock binary not found: {} (use --ferrumdock-bin)",
            bin.display()
        );
        println!(
            "== Part C: end-to-end ferrumdock dock across seeds [{seed_list}] (cap {max_seconds:.0} s total) =="
        );
        let mut runner = DockRunner {
            bin: &bin,
            start: started,
            max_seconds,
            seq: 0,
        };
        let optimizers = ["opt00", "opt01", "opt02", "opt03"];
        for &dock_seed in &dock_seeds {
            println!("--- Part C seed {dock_seed} ---");
            for (fx, group) in fixtures_loaded.iter().zip(&groups) {
                let crystal = load_crystal_heavy(&fx.dir);
                let mk = |optimizer: &'static str, scoring: &'static str, mc_steps: u32| DockSpec {
                    complex: fx.id,
                    optimizer,
                    scoring,
                    exhaustiveness: 8,
                    mc_steps,
                    local_evals: LOCAL_EVALS,
                    seed: dock_seed,
                };
                println!(
                    " equal-evaluation-budget (exhaustiveness 8, mc_steps 16, local_evals 128):"
                );
                let mut base: Vec<(DockSpec, DockOut)> = Vec::new();
                for o in optimizers {
                    let spec = mk(o, "vina", 16);
                    let out = runner.run(fx, &crystal, group, &spec);
                    equal_eval.push(dock_json(&spec, &out));
                    equal_eval_recs.push(DockRunRecord {
                        spec: spec.clone(),
                        out: out.clone(),
                    });
                    base.push((spec, out));
                }
                println!(" calibrated equal-GPU-kernel-time (opt00 gpu_kernel_ms as target):");
                let t0 = base[0].1.gpu_kernel_ms;
                let mut cal_rows = Vec::with_capacity(4);
                let mut row0 = dock_json(&base[0].0, &base[0].1);
                if let J::Obj(items) = &mut row0 {
                    items.push(("calibration_scale_vs_opt00_kernel_time".to_string(), n(1.0)));
                    items.push(("reused_equal_eval_run".to_string(), J::Bool(true)));
                }
                cal_rows.push(row0);
                equal_time_recs.push(DockRunRecord {
                    spec: base[0].0.clone(),
                    out: base[0].1.clone(),
                });
                for (spec0, out0) in base.iter().skip(1) {
                    let scale = match (t0, out0.gpu_kernel_ms) {
                        (Some(a), Some(b)) if b > 0.0 => a / b,
                        _ => f64::NAN,
                    };
                    let mc = if scale.is_finite() && out0.completed() && base[0].1.completed() {
                        (16.0 * scale).round().clamp(1.0, 512.0) as u32
                    } else {
                        16
                    };
                    let spec = DockSpec {
                        mc_steps: mc,
                        ..spec0.clone()
                    };
                    let out = if mc == 16 {
                        out0.clone()
                    } else {
                        runner.run(fx, &crystal, group, &spec)
                    };
                    let mut row = dock_json(&spec, &out);
                    if let J::Obj(items) = &mut row {
                        items.push((
                            "calibration_scale_vs_opt00_kernel_time".to_string(),
                            n(scale),
                        ));
                        items.push(("reused_equal_eval_run".to_string(), J::Bool(mc == 16)));
                    }
                    cal_rows.push(row);
                    equal_time_recs.push(DockRunRecord { spec, out });
                }
                equal_time.extend(cal_rows);
                println!(" opt00 Vina vs Vinardo:");
                scoring_rows.push(dock_json(&base[0].0, &base[0].1));
                scoring_recs.push(DockRunRecord {
                    spec: base[0].0.clone(),
                    out: base[0].1.clone(),
                });
                let spec = mk("opt00", "vinardo", 16);
                let out = runner.run(fx, &crystal, group, &spec);
                scoring_rows.push(dock_json(&spec, &out));
                scoring_recs.push(DockRunRecord { spec, out });
            }
        }
    }

    let multi_seed_summary = obj(vec![
        ("seeds", J::Arr(dock_seeds.iter().map(|&x| u(x)).collect())),
        (
            "complexes",
            J::Arr(COMPLEX_IDS.iter().map(|c| s(c)).collect()),
        ),
        (
            "equal_eval_budget",
            summarize_dock_group(&equal_eval_recs, &dock_seeds, false),
        ),
        (
            "equal_time_calibrated",
            summarize_dock_group(&equal_time_recs, &dock_seeds, false),
        ),
        (
            "vina_vs_vinardo_opt00",
            summarize_dock_group(&scoring_recs, &dock_seeds, true),
        ),
    ]);

    let rust_ptx_header = ptx_header(RUST_PTX);
    let total_s = started.elapsed().as_secs_f64();
    let manifest = obj(vec![
        ("schema", s("fd009-optimizer-bench-v3")),
        ("task", s("FD-009")),
        (
            "environment",
            obj(vec![
                ("device_name", s(&device.device_name)),
                ("driver_version_cuda_int", i(device.driver_version as usize)),
                (
                    "compute_capability",
                    s(&format!("{}.{}", device.compute_capability.0, device.compute_capability.1)),
                ),
                ("nvidia_smi_driver", s(&tool_output("nvidia-smi", &["--query-gpu=driver_version", "--format=csv,noheader"]))),
                ("ptx_source", s(device.ptx_source)),
                ("rust_ptx_header", s(&rust_ptx_header)),
                ("rust_ptx_sha256", s(&fd_chem::sha256_hex(RUST_PTX.as_bytes()))),
                ("math", s("cuda-oxide LLVM NVPTX bundle, JIT-compiled by the CUDA driver for the target device. Build provenance in kernels/rust-ptx/manifest.json")),
                ("precision", s("FP32 pose/local-opt; FP64 accumulation in grid build (stored FP32)")),
                ("rustc", s(&tool_output("rustc", &["--version"]))),
                ("git_head", s(&tool_output("git", &["rev-parse", "--short=12", "HEAD"]))),
                ("build_profile", s(if cfg!(debug_assertions) { "debug" } else { "release" })),
            ]),
        ),
        (
            "settings",
            obj(vec![
                ("grid_spacing_angstrom", n(GRID_SPACING)),
                ("gpu_grid_projection", s(if box_clamped { "search-box" } else { "lattice" })),
                ("cpu_reference_projection", s("search-box")),
                ("grid_repeats", i(repeats)),
                ("opt_poses_per_complex", i(NUM_POSES)),
                ("opt_pose_seed_base", s(&format!("{POSE_SEED:#x}"))),
                ("opt_max_evaluations", i(LOCAL_EVALS as usize)),
                ("opt_timed_repeats", i(OPT_REPEATS)),
                ("part_b_sweep",s(if first_order {"experimental-warp-first-order-v1"}else{"thread-standard"})),
                (
                    "lbfgs_history_sweep",
                    J::Arr(lbfgs_histories.iter().map(|&m| i(m as usize)).collect()),
                ),
                ("cuda_max_lbfgs_history", i(FD_LBFGS_MAX_HISTORY as usize)),
                ("lbfgs_cpu_reference", obj(vec![
                    ("optimizer", s("fd_optim::minimize_lbfgs FP64 on the same lattice, FP32-rounded inputs, pivot and chart rotation bound")),
                    ("initial_tolerance_kcal_mol", n(CPU_REF_INITIAL_TOL)),
                    ("short_run_max_iterations", i(CPU_REF_SHORT_ITERATIONS as usize)),
                    ("short_run_tolerance_kcal_mol", n(CPU_REF_SHORT_TOL)),
                    ("full_run_tolerance_kcal_mol", n(CPU_REF_FULL_TOL)),
                    ("gating", s("diagnostic only; agreement counts are reported, not asserted")),
                ])),
                (
                    "dock_seeds",
                    J::Arr(dock_seeds.iter().map(|&seed| u(seed)).collect()),
                ),
                ("part_b_variant_params", variant_params_json(&LocalOptVariantParams::default())),
                ("part_c_dock_variant_params", obj(vec![
                    ("opt00", variant_params_json(&dock_effective_params("opt00"))),
                    ("opt01", variant_params_json(&dock_effective_params("opt01"))),
                    ("opt02", variant_params_json(&dock_effective_params("opt02"))),
                    ("opt03", variant_params_json(&dock_effective_params("opt03"))),
                ])),
                ("variant_params_note", s(if first_order {"Warp opt00/01 use default variant params. FIRE dt=0.02 alpha=0.1; BB1 Armijo. Both cap the scaled step norm at 0.5. RMS arms freeze the initial inverse lever with a 1 Angstrom floor."} else {"Part B applies LocalOptVariantParams::default() to every variant, so its opt03 uses adadelta_eps=1e-6 and adadelta_max_step_norm=1.0. Part C runs the ferrumdock dock CLI, which overrides opt03 to adadelta_eps=1e-3 and adadelta_max_step_norm=0.5; opt00-opt02 are identical in both parts. Part B and Part C opt03 results are therefore not the same hyper-parameter set."})),
                ("opt_options", s("LocalOptOptions::default() with max_evaluations=128; LocalOptVariantParams::default()")),
                ("dock", s(&dock_note)),
                ("rmsd", s("both raw atom-order heavy-atom RMSD and symmetry-corrected (heavy-atom graph automorphism) RMSD in the fixed receptor frame vs crystal_ligand_heavy.json")),
                ("total_wall_seconds", n(total_s)),
            ]),
        ),
        ("ligand_automorphisms", J::Arr(ligand_automorphisms)),
        ("part_a_grid_build", J::Arr(grid_rows)),
        ("part_b_matched_start_local_opt", J::Arr(opt_rows)),
        ("part_b_opt01_history_ablation", J::Arr(opt01_history_rows)),
        ("parallel_armijo_first_step", J::Arr(armijo_rows)),
        ("part_c_equal_eval_budget", J::Arr(equal_eval)),
        ("part_c_equal_time_calibrated", J::Arr(equal_time)),
        ("part_c_vina_vs_vinardo_opt00", J::Arr(scoring_rows)),
        ("part_c_multi_seed_summary", multi_seed_summary),
    ]);
    let mut text = String::new();
    write_json(&manifest, 0, &mut text);
    text.push('\n');
    println!("total wall: {total_s:.1} s");
    if let Some(path) = json_path {
        fs::write(&path, text).unwrap_or_else(|e| panic!("write {path}: {e}"));
        println!("manifest written: {path}");
    }
}

#[cfg(test)]
mod ptx_source_tests {
    use super::*;

    fn complete(device: &str) -> DockOut {
        DockOut {
            ran: true,
            best_score: Some(-7.0),
            total_evaluations: Some(1.0),
            gpu_kernel_ms: Some(1.0),
            total_ms: Some(1.0),
            wall_ms: Some(1.0),
            rmsd_top1: Some(1.0),
            rmsd_min: Some(1.0),
            sym_rmsd_top1: Some(1.0),
            sym_rmsd_min: Some(1.0),
            automorphism_count: 2,
            automorphism_exact: true,
            cuda_device: device.to_string(),
            ptx_source: parse_cuda_ptx_source(device),
            ..DockOut::default()
        }
    }

    #[test]
    fn only_rust_bundled_ptx_completes() {
        let dev =
            |p: &str| format!("GPU (sm_120, CC 12.0, driver 13000{p}, mapping=thread-per-pose)");
        let rust = dev(", ptx=rust-bundled");
        assert_eq!(
            parse_cuda_ptx_source(&rust).as_deref(),
            Some("rust-bundled")
        );
        assert!(complete(&rust).completed());
        for old_source in [", ptx=bundled", ", ptx=nvcc"] {
            assert!(!complete(&dev(old_source)).completed());
        }
        assert_eq!(parse_cuda_ptx_source(&dev("")), None);
        let missing = complete(&dev(""));
        assert!(!missing.completed());
        assert!(missing.missing_metrics().contains("ptx_source"));
    }

    #[test]
    fn real_pdb_ligand_automorphisms_and_sym_rmsd() {
        let root = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/pdb_complexes"
        ));
        let expected = [("3ptb", 2usize), ("1stp", 1), ("1hsg", 12), ("10gs", 4)];
        for (id, count) in expected {
            let fx = load_fixture(&root, id);
            let crystal = load_crystal_heavy(&fx.dir);
            assert_eq!(fx.ligand.heavy_atom_indices.len(), crystal.len());
            let group = automorphisms(&fx.ligand);
            assert!(group.exact, "{id}");
            assert_eq!(group.permutations.len(), count, "{id}");
            let r_self = heavy_rmsd(&crystal, &crystal);
            let s_self = sym_heavy_rmsd(&crystal, &crystal, &group);
            assert!(r_self < 1e-12);
            assert!(s_self < 1e-12);
            if count > 1 {
                // Non-identity automorphism has non-zero direct RMSD but 0 sym RMSD.
                let perm = &group.permutations[1];
                let permuted: Vec<[f64; 3]> = perm.iter().map(|&idx| crystal[idx]).collect();
                let direct = heavy_rmsd(&crystal, &permuted);
                let sym = sym_heavy_rmsd(&crystal, &permuted, &group);
                assert!(direct > 0.5, "{id}: direct={direct}");
                assert!(sym < 1e-12, "{id}: sym={sym}");
                assert!(sym <= direct);
            }
        }
    }

    #[test]
    fn automorphism_cap_is_exact_until_exceeded() {
        let label = GraphNodeLabel {
            element_key: 6,
            formal_charge: None,
            isotope: None,
            aromatic: false,
            xs_type_id: None,
            attached_h_count: 0,
        };
        // Three interchangeable unbonded nodes: 3! = 6 automorphisms.
        let full = AutomorphismGroup::compute(&[label; 3], &[], usize::MAX);
        assert_eq!(full.permutations.len(), 6);
        let at_limit = AutomorphismGroup::compute(&[label; 3], &[], 6);
        assert_eq!(at_limit, full);
        assert_eq!(at_limit.metric_name(), "automorphism-exact-rmsd");
        let capped = AutomorphismGroup::compute(&[label; 3], &[], 5);
        assert_eq!(capped.permutations, full.permutations[..5]);
        assert_eq!(capped.metric_name(), "automorphism-capped-rmsd");
    }

    #[test]
    fn csv_cli_flag_parsers_accept_sweeps() {
        assert_eq!(
            parse_csv_u32("3, 5,7,11", "--lbfgs-history"),
            vec![3, 5, 7, 11]
        );
        assert_eq!(parse_csv_u64("42,43, 44", "--dock-seeds"), vec![42, 43, 44]);
    }

    #[test]
    fn default_history_sweep_compares_1_3_5_and_records_device_limit() {
        for m in [1, 3, 5] {
            assert!(DEFAULT_LBFGS_HISTORIES.contains(&m), "m={m}");
            assert!((1..=FD_LBFGS_MAX_HISTORY).contains(&m), "m={m}");
        }
        // The CUDA/`dock` default stays in the sweep as control; the default
        // itself is untouched.
        assert_eq!(
            LocalOptVariantParams::default().lbfgs_history,
            FD_LBFGS_MAX_HISTORY
        );
        assert!(DEFAULT_LBFGS_HISTORIES.contains(&FD_LBFGS_MAX_HISTORY));
        assert!(DEFAULT_LBFGS_HISTORIES
            .iter()
            .any(|&m| m > FD_LBFGS_MAX_HISTORY));
        assert!(CPU_REF_SHORT_ITERATIONS > FD_LBFGS_MAX_HISTORY);
        assert!(CPU_REF_SHORT_ITERATIONS <= LocalOptOptions::default().max_iterations);
    }

    #[test]
    fn energy_agreement_counts_pairs_tolerance_and_non_finite() {
        let a = energy_agreement(&[1.0, 2.5, f64::NAN, -1.0], &[1.0, 2.0, 0.0, -1.2], 0.25);
        assert_eq!(a.pairs, 4);
        assert_eq!(a.non_finite, 1);
        assert_eq!(a.within_tolerance, 2);
        assert!((a.mean_delta - 0.7 / 3.0).abs() < 1e-12, "{}", a.mean_delta);
        assert!((a.max_abs_delta - 0.5).abs() < 1e-12);
        let none = energy_agreement(&[f64::INFINITY], &[0.0], 1.0);
        assert_eq!((none.within_tolerance, none.non_finite), (0, 1));
        assert!(none.mean_delta.is_nan() && none.max_abs_delta.is_nan());
        let J::Obj(items) = agreement_json(&none, 1.0) else {
            panic!("object");
        };
        assert!(items
            .iter()
            .any(|(k, v)| k == "max_abs_gpu_minus_cpu" && matches!(v, J::Null)));
    }

    #[test]
    fn cpu_lbfgs_reference_histories_1_3_5_on_3ptb() {
        let root = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/pdb_complexes"
        ));
        let fx = load_fixture(&root, "3ptb");
        let reference =
            CpuLbfgsReference::build(&fx, CudaScoringProfile::Vina).expect("CPU reference");
        let poses = poses_in_box(&fx, &fx, 6, POSE_SEED);
        let full = LocalOptOptions {
            max_evaluations: LOCAL_EVALS,
            ..LocalOptOptions::default()
        };
        let two = LocalOptOptions {
            max_iterations: 2,
            ..full
        };
        assert!(reference.minimize(&poses[0], 0, &full).is_err());
        let mut differs = false;
        for pose in &poses {
            let initial = reference
                .minimize(pose, 1, &two)
                .expect("start energy")
                .initial_energy;
            assert!(initial.is_finite());
            let mut finals = Vec::new();
            for m in [1, 3, 5] {
                let out = reference.minimize(pose, m, &full).expect("CPU L-BFGS");
                assert_eq!(out.initial_energy.to_bits(), initial.to_bits());
                assert!(out.energy.is_finite() && out.energy <= initial, "m={m}");
                assert!(
                    (1..=LOCAL_EVALS as usize).contains(&out.evaluations),
                    "m={m}"
                );
                assert!(out.iterations <= full.max_iterations as usize, "m={m}");
                finals.push(out.energy);
                // With at most one stored pair every history takes the same steps.
                let short = reference.minimize(pose, m, &two).expect("two iterations");
                let short_m1 = reference.minimize(pose, 1, &two).expect("two iterations");
                assert_eq!(short.energy.to_bits(), short_m1.energy.to_bits(), "m={m}");
                assert_eq!(short.evaluations, short_m1.evaluations, "m={m}");
            }
            differs |= finals[0].to_bits() != finals[2].to_bits();
        }
        assert!(
            differs,
            "history size did not reach the CPU reference optimizer"
        );
        let summary = cpu_reference_summary(Some(&obj(vec![("status", s("unavailable"))])));
        assert_eq!(summary, "cpu ref unavailable");
    }

    #[test]
    fn rilc_inspired_comparator_reports_matched_starts_on_3ptb() {
        let root = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/pdb_complexes"
        ));
        let fx = load_fixture(&root, "3ptb");
        let reference = Ok(CpuLbfgsReference::build(&fx, CudaScoringProfile::Vina).unwrap());
        let poses = poses_in_box(&fx, &fx, 4, POSE_SEED);
        let options = LocalOptOptions {
            max_evaluations: LOCAL_EVALS,
            ..LocalOptOptions::default()
        };
        let J::Obj(top) = rilc_inspired_comparator(&reference, &poses, options) else {
            panic!("object")
        };
        fn get<'a>(o: &'a [(String, J)], k: &str) -> &'a J {
            &o.iter().find(|(kk, _)| kk == k).unwrap().1
        }
        assert!(matches!(get(&top, "status"), J::Str(v) if v == "completed"));
        assert!(matches!(get(&top, "label"), J::Str(v) if v.contains("not exact RILC")));
        assert!(matches!(get(&top, "poses"), J::Int(4)));
        let J::Arr(arms) = get(&top, "arms") else {
            panic!("arms")
        };
        assert_eq!(arms.len(), 3);
        for arm in arms {
            let J::Obj(arm) = arm else { panic!("arm") };
            let J::Num(evals) = get(arm, "mean_evaluations") else {
                panic!("evals")
            };
            assert!((1.0..=LOCAL_EVALS as f64).contains(evals));
            assert!(matches!(get(arm, "mean_final_energy"), J::Num(e) if e.is_finite()));
            assert!(matches!(get(arm, "converged"), J::Int(c) if *c <= 4));
        }
        assert!(matches!(
            rilc_inspired_comparator(&Err("x".into()), &poses, options),
            J::Obj(o) if o.iter().any(|(k, v)| k == "status" && matches!(v, J::Str(s) if s == "unavailable"))
        ));
    }

    /// Every Part B case must get a CPU reference whose torsion tree, typed
    /// sites, intramolecular pairs and lattice match the device descriptor.
    #[test]
    fn cpu_lbfgs_reference_builds_for_every_part_b_case() {
        let root = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/pdb_complexes"
        ));
        for (fi, pi) in PART_B_CASES {
            let fx = load_fixture(&root, COMPLEX_IDS[fi]);
            if let Err(e) = CpuLbfgsReference::build(&fx, PROFILES[pi]) {
                panic!("{e}");
            }
        }
    }
}
