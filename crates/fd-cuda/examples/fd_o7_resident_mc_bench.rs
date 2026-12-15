//! Bounded resident-MC scaling probe for the pinned public 1hsg fixture.
//!
//! Compares one seed (8 chains) with 16 packed seeds (8 chains each). Every
//! chain allows 16 proposals at up to 128 evaluations per local solve, with
//! a total budget that includes the initial local solve. Starts and
//! `ChainInitSpec` identities are derived independently from its seed
//! and task-local chain ID. This is distinct from the CR-08 host-MC comparison.
//! One untimed single-task run warms the resident MC kernel before measurements.
//!
//! Run on an assigned CUDA device with:
//! `cargo run --release -p fd-cuda --example fd_o7_resident_mc_bench`
//! Options are limited to `--device N` and `--reps N` (default 0 and 3).

use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule};
use fd_core::Vec3;
use fd_cuda::{
    ChainInitSpec, CudaScoringProfile, CudaSession, FdAtomSiteF32, FdGridHeaderF32, FdIntraPairU32,
    FdLocalOptAtomF32, GpuMcWorkspace, LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32,
    McChunkOptions, TorsionJointDesc, FD_NO_XS_TYPE, MAX_GRID_VALUES,
};
use fd_optim::mc_search::Pcg64;
use fd_scoring::{SearchBox, VinaPairScorer, XsSiteTemplate, XS_TYPE_COUNT};

const TASK_CHAINS: usize = 8;
const PACKED_TASKS: usize = 16;
const STEPS: u32 = 16;
const EVALS_PER_SOLVE: u32 = 128;
const EVALS_PER_CHAIN: u32 = (STEPS + 1) * EVALS_PER_SOLVE;
const SPACING: f64 = 0.375;
const SEED_BASE: u64 = 42;

struct Fixture {
    system: fd_scoring::MolecularSystem,
    ligand: fd_chem::PreparedMolecule,
    ligand_hash: u64,
    ligand_sha256: String,
    receptor_sha256: String,
}

fn vec3_field(text: &str, key: &str) -> Result<Vec3, String> {
    let marker = format!("\"{key}\"");
    let after = &text[text.find(&marker).ok_or_else(|| format!("missing {key}"))? + marker.len()..];
    let values = after[after.find('[').ok_or_else(|| format!("invalid {key}"))? + 1..]
        .split_once(']')
        .ok_or_else(|| format!("invalid {key}"))?
        .0
        .split(',')
        .map(|s| s.trim().parse::<f64>().map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let [x, y, z] = values.as_slice() else {
        return Err(format!("{key} must contain three values"));
    };
    let out = Vec3::new(*x, *y, *z);
    if !out.is_finite() {
        return Err(format!("{key} must be finite"));
    }
    Ok(out)
}

fn load_fixture(root: &Path) -> Result<Fixture, String> {
    let dir = root.join("1hsg");
    let receptor = load_prepared_molecule(&dir.join("receptor.fdmol"))
        .map_err(|e| format!("receptor.fdmol: {e}"))?;
    let ligand = load_prepared_molecule(&dir.join("ligand.fdmol"))
        .map_err(|e| format!("ligand.fdmol: {e}"))?;
    let box_text = fs::read_to_string(dir.join("box.json")).map_err(|e| e.to_string())?;
    let search_box = SearchBox::new(
        vec3_field(&box_text, "center")?,
        vec3_field(&box_text, "size")?,
    )
    .map_err(|e| e.to_string())?;
    let profile = fd_scoring::ScoringProfileId::Vina;
    let system = build_molecular_system_with_profile(
        &receptor,
        &ligand,
        search_box,
        VinaPairScorer::for_profile(profile),
        profile,
    )
    .map_err(|e| e.to_string())?;
    let sha = ligand.provenance.input_sha256.clone();
    let ligand_hash = u64::from_str_radix(sha.get(..16).ok_or("short ligand SHA-256")?, 16)
        .map_err(|e| e.to_string())?;
    Ok(Fixture {
        system,
        ligand,
        ligand_hash,
        ligand_sha256: sha,
        receptor_sha256: receptor.provenance.input_sha256.clone(),
    })
}

fn grid_header(system: &fd_scoring::MolecularSystem) -> Result<FdGridHeaderF32, String> {
    let size = system.search_box.size;
    let mut nodes = [0usize; 3];
    for (slot, extent) in nodes.iter_mut().zip([size.x, size.y, size.z]) {
        let cells = (extent / SPACING).ceil().max(1.0);
        if cells >= MAX_GRID_VALUES as f64 {
            return Err("grid dimension exceeds the configured value limit".into());
        }
        *slot = cells as usize + 1;
    }
    nodes
        .iter()
        .try_fold(XS_TYPE_COUNT, |n, x| n.checked_mul(*x))
        .filter(|n| *n <= MAX_GRID_VALUES)
        .ok_or("grid exceeds the configured value limit")?;
    let lo = system.search_box.min_corner();
    let hi = system.search_box.max_corner();
    let [ox, oy, oz] = [lo.x as f32, lo.y as f32, lo.z as f32];
    let sp = SPACING as f32;
    let cap = |v: f64, origin: f32, n: usize| (v as f32).min(sp.mul_add((n - 1) as f32, origin));
    Ok(FdGridHeaderF32 {
        origin_x: ox,
        origin_y: oy,
        origin_z: oz,
        spacing: sp,
        nx: nodes[0] as u32,
        ny: nodes[1] as u32,
        nz: nodes[2] as u32,
        num_types: XS_TYPE_COUNT as u32,
        box_min_x: ox,
        box_min_y: oy,
        box_min_z: oz,
        box_max_x: cap(hi.x, ox, nodes[0]),
        box_max_y: cap(hi.y, oy, nodes[1]),
        box_max_z: cap(hi.z, oz, nodes[2]),
        penalty_stiffness: system.search_box.penalty_stiffness as f32,
    })
}

fn ligand_desc(fx: &Fixture) -> Result<LocalOptLigandDesc, String> {
    let atoms = fx
        .ligand
        .atoms
        .iter()
        .enumerate()
        .map(|(idx, atom)| {
            let (radius, type_id, flags) = if let Some(xs) = atom.xs_type {
                let template = XsSiteTemplate::from_type_id_with_profile(
                    idx,
                    xs as u8,
                    fd_scoring::ScoringProfileId::Vina,
                )
                .map_err(|e| e.to_string())?;
                (
                    template.radius_angstrom as f32,
                    u32::from(xs as u8),
                    u32::from(template.hydrophobic)
                        | (u32::from(template.donor) << 1)
                        | (u32::from(template.acceptor) << 2),
                )
            } else {
                (0.0, FD_NO_XS_TYPE, 0)
            };
            let p = atom.raw.position_angstrom;
            Ok(FdLocalOptAtomF32 {
                ref_x: p.x as f32,
                ref_y: p.y as f32,
                ref_z: p.z as f32,
                radius,
                type_id,
                flags,
                _pad0: 0,
                _pad1: 0,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let joints = fx
        .system
        .kinematics
        .joints()
        .iter()
        .map(|j| TorsionJointDesc {
            parent_atom: j.parent_atom as u32,
            child_atom: j.child_atom as u32,
            moving_atoms: j.moving_atoms.iter().map(|&i| i as u32).collect(),
        })
        .collect();
    let intra_pairs = fx
        .system
        .intra_pairs
        .iter()
        .map(|&(a, b)| FdIntraPairU32 {
            atom_a: fx.system.ligand_sites[a].atom_index as u32,
            atom_b: fx.system.ligand_sites[b].atom_index as u32,
        })
        .collect();
    let pivot = fx.system.kinematics.pivot_ref();
    let desc = LocalOptLigandDesc {
        atoms,
        pivot_ref: [pivot.x as f32, pivot.y as f32, pivot.z as f32],
        joints,
        intra_pairs,
    };
    desc.validate().map_err(|e| e.to_string())?;
    Ok(desc)
}

fn receptor_sites(system: &fd_scoring::MolecularSystem) -> Result<Vec<FdAtomSiteF32>, String> {
    system
        .receptor_sites
        .iter()
        .map(|(p, atom)| {
            CudaScoringProfile::Vina
                .xs_site(
                    u32::from(atom.xs_type_id),
                    [p.x as f32, p.y as f32, p.z as f32],
                )
                .ok_or_else(|| "receptor XS type is unsupported by CUDA Vina".to_owned())
        })
        .collect()
}

fn starts(fx: &Fixture, seeds: &[u64]) -> (Vec<LocalOptPoseF32>, Vec<ChainInitSpec>) {
    let nt = fx.system.kinematics.joints().len();
    let delta = fx.system.search_box.center - fx.system.kinematics.pivot_ref();
    let half = fx.system.search_box.size * 0.25;
    let mut poses = Vec::with_capacity(seeds.len() * TASK_CHAINS);
    let mut specs = Vec::with_capacity(seeds.len() * TASK_CHAINS);
    for &seed in seeds {
        for chain in 0..TASK_CHAINS {
            let mut rng = Pcg64::from_splitmix(seed, chain as u64);
            let q = rng
                .uniform_rotation()
                .expect("Pcg64 returns a unit rotation");
            poses.push(LocalOptPoseF32 {
                translation: [
                    (delta.x + rng.uniform_range(-half.x, half.x)) as f32,
                    (delta.y + rng.uniform_range(-half.y, half.y)) as f32,
                    (delta.z + rng.uniform_range(-half.z, half.z)) as f32,
                ],
                orientation: [q.w() as f32, q.x() as f32, q.y() as f32, q.z() as f32],
                torsions: (0..nt)
                    .map(|_| rng.uniform_range(-std::f64::consts::PI, std::f64::consts::PI) as f32)
                    .collect(),
            });
            specs.push(ChainInitSpec {
                seed,
                ligand_identity_hash: fx.ligand_hash,
                logical_chain_id: chain,
                eval_budget: Some(EVALS_PER_CHAIN),
            });
        }
    }
    (poses, specs)
}

#[derive(Default)]
struct Metrics {
    wall_ms: f64,
    event_htod_ms: f64,
    event_ms: f64,
    event_dtoh_ms: f64,
    event_total_ms: f64,
    evaluations: u64,
    digest: u64,
    score_rows: Vec<ChainRow>,
}

#[derive(Clone)]
struct ChainRow {
    seed: u64,
    chain: usize,
    best_score: f32,
    best_origin_proposal: u32,
    evaluations: u32,
    proposals: u32,
    accepted: u32,
    rejected: u32,
    budget_exhausted: u32,
    initialized: u32,
    rejected_local: u32,
    truncated_local: u32,
    remaining_evals: u32,
    translation: [u32; 3],
    orientation: [u32; 4],
    torsions: Vec<u32>,
}

/// Names the first seed/chain whose actual work counters or best-pose bits
/// differ (scores compared by bit pattern), or `None` when all rows match.
fn first_row_difference(a: &[ChainRow], b: &[ChainRow]) -> Option<String> {
    if a.len() != b.len() {
        return Some(format!("chain_count {} vs {}", a.len(), b.len()));
    }
    for (x, y) in a.iter().zip(b) {
        let fields = [
            ("identity", (x.seed, x.chain) != (y.seed, y.chain)),
            (
                "best_score",
                x.best_score.to_bits() != y.best_score.to_bits(),
            ),
            (
                "best_origin_proposal",
                x.best_origin_proposal != y.best_origin_proposal,
            ),
            ("evaluations", x.evaluations != y.evaluations),
            ("proposals", x.proposals != y.proposals),
            ("accepted", x.accepted != y.accepted),
            ("rejected", x.rejected != y.rejected),
            ("budget_exhausted", x.budget_exhausted != y.budget_exhausted),
            ("initialized", x.initialized != y.initialized),
            ("rejected_local", x.rejected_local != y.rejected_local),
            ("truncated_local", x.truncated_local != y.truncated_local),
            ("remaining_evals", x.remaining_evals != y.remaining_evals),
            ("translation", x.translation != y.translation),
            ("orientation", x.orientation != y.orientation),
            ("torsions", x.torsions != y.torsions),
        ];
        let differing: Vec<&str> = fields
            .iter()
            .filter_map(|(name, differs)| differs.then_some(*name))
            .collect();
        if !differing.is_empty() {
            return Some(format!(
                "seed={} chain={} fields={}",
                x.seed,
                x.chain,
                differing.join(",")
            ));
        }
    }
    None
}

fn mix(hash: &mut u64, value: u64) {
    *hash ^= value;
    *hash = hash.wrapping_mul(0x100000001b3);
}

fn run(
    grid: &fd_cuda::GpuReceptorGrid,
    desc: &LocalOptLigandDesc,
    fx: &Fixture,
    seeds: &[u64],
) -> Result<Metrics, String> {
    let (poses, specs) = starts(fx, seeds);
    let t0 = Instant::now();
    let mut workspace = GpuMcWorkspace::new_rust(
        grid,
        desc,
        CudaScoringProfile::Vina.default_weights(),
        poses.len(),
    )
    .map_err(|e| e.to_string())?;
    workspace
        .init_chains_with_specs(&poses, &specs)
        .map_err(|e| e.to_string())?;
    let result = workspace
        .run_chunk(
            grid,
            McChunkOptions {
                chunk_steps: STEPS,
                local_opt: LocalOptOptions {
                    max_iterations: EVALS_PER_SOLVE,
                    max_evaluations: EVALS_PER_SOLVE,
                    ..LocalOptOptions::default()
                },
                ..McChunkOptions::default()
            },
        )
        .map_err(|e| e.to_string())?;
    if result
        .chains
        .iter()
        .all(|chain| chain.state.proposals_attempted == 0)
    {
        return Err("resident-MC workload completed without attempting a proposal".into());
    }
    let mut metrics = Metrics {
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
        event_htod_ms: result.htod_ms,
        event_ms: result.kernel_ms,
        event_dtoh_ms: result.dtoh_ms,
        event_total_ms: result.total_ms,
        evaluations: result.total_evaluations,
        digest: 0xcbf29ce484222325,
        ..Metrics::default()
    };
    for (idx, chain) in result.chains.iter().enumerate() {
        let seed = specs[idx].seed;
        let state = chain.state;
        metrics.score_rows.push(ChainRow {
            seed,
            chain: specs[idx].logical_chain_id,
            best_score: state.best_total_energy,
            best_origin_proposal: state.best_step,
            evaluations: state.total_evaluations,
            proposals: state.proposals_attempted,
            accepted: state.proposals_accepted_mc,
            rejected: state.proposals_rejected_mc,
            budget_exhausted: state.budget_exhausted,
            initialized: state.initialized,
            rejected_local: state.proposals_rejected_local,
            truncated_local: state.proposals_truncated_local,
            remaining_evals: state.remaining_evals,
            translation: chain.best_pose.translation.map(f32::to_bits),
            orientation: chain.best_pose.orientation.map(f32::to_bits),
            torsions: chain
                .best_pose
                .torsions
                .iter()
                .map(|v| v.to_bits())
                .collect(),
        });
        mix(&mut metrics.digest, seed);
        mix(&mut metrics.digest, specs[idx].logical_chain_id as u64);
        mix(
            &mut metrics.digest,
            state.best_total_energy.to_bits() as u64,
        );
        mix(&mut metrics.digest, state.best_step as u64);
        mix(&mut metrics.digest, state.total_evaluations as u64);
        mix(&mut metrics.digest, state.proposals_attempted as u64);
        mix(&mut metrics.digest, state.proposals_accepted_mc as u64);
        mix(&mut metrics.digest, state.proposals_rejected_mc as u64);
        mix(&mut metrics.digest, state.budget_exhausted as u64);
        for value in chain.best_pose.translation {
            mix(&mut metrics.digest, value.to_bits() as u64);
        }
        for value in chain.best_pose.orientation {
            mix(&mut metrics.digest, value.to_bits() as u64);
        }
        for value in &chain.best_pose.torsions {
            mix(&mut metrics.digest, value.to_bits() as u64);
        }
    }
    Ok(metrics)
}

fn report(label: &str, rep: usize, tasks: usize, m: &Metrics) {
    println!(
        "scenario={label} rep={rep} tasks={tasks} chains={} steps_per_chain={STEPS} eval_cap_per_solve={EVALS_PER_SOLVE} eval_cap_per_chain={EVALS_PER_CHAIN} completed_evaluations={} wall_ms={:.3} host_htod_enqueue_ms={:.3} event_kernel_ms={:.3} host_dtoh_ms={:.3} host_chunk_ms={:.3} evaluations_per_sec={:.1} tasks_per_sec={:.3} output_digest={:016x}",
        tasks * TASK_CHAINS,
        m.evaluations,
        m.wall_ms,
        m.event_htod_ms,
        m.event_ms,
        m.event_dtoh_ms,
        m.event_total_ms,
        m.evaluations as f64 / (m.wall_ms / 1000.0),
        tasks as f64 / (m.wall_ms / 1000.0),
        m.digest,
    );
    for row in &m.score_rows {
        println!("  seed={} chain={} best_score={:.7} best_origin_proposal={} evaluations={} proposals={} accepted={} rejected={} budget_exhausted={} initialized={} rejected_local={} truncated_local={} remaining_evals={}", row.seed, row.chain, row.best_score, row.best_origin_proposal, row.evaluations, row.proposals, row.accepted, row.rejected, row.budget_exhausted, row.initialized, row.rejected_local, row.truncated_local, row.remaining_evals);
    }
}

fn main() -> Result<(), String> {
    let mut device = 0i32;
    let mut reps = 3usize;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--device" => {
                device = args
                    .next()
                    .ok_or("--device requires an ordinal")?
                    .parse::<i32>()
                    .ok()
                    .filter(|n| *n >= 0)
                    .ok_or("--device must be a non-negative integer")?;
            }
            "--reps" => {
                reps = args
                    .next()
                    .ok_or("--reps requires a count")?
                    .parse::<usize>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or("--reps must be positive")?;
            }
            "--help" | "-h" => {
                println!(
                    "fd_o7_resident_mc_bench [--device N] [--reps N] (defaults: device 0, 3 reps)"
                );
                return Ok(());
            }
            other => return Err(format!("unknown option {other}")),
        }
    }

    let fixture_root = Path::new("fixtures/pdb_complexes");
    let fx = load_fixture(fixture_root)?;
    let desc = ligand_desc(&fx)?;
    let profile = CudaScoringProfile::Vina;
    let sites = receptor_sites(&fx.system)?;
    let session = CudaSession::new(device).map_err(|e| e.to_string())?;
    let (grid, _) = session
        .build_grid_on_device_rust(
            grid_header(&fx.system)?,
            &sites,
            profile.default_weights(),
            profile,
        )
        .map_err(|e| e.to_string())?;

    let override_value = env::var_os("FD_CUDA_MC_WARPS_PER_BLOCK");
    println!("fixture=fixtures/pdb_complexes/1hsg receptor_input_sha256={} ligand_input_sha256={} scoring=vina spacing_angstrom={SPACING} tasks_packed={PACKED_TASKS} fixed_effort=true requested_mc_warps={}", fx.receptor_sha256, fx.ligand_sha256, override_value.as_deref().and_then(|value| value.to_str()).unwrap_or("default"));
    let _warmup = run(&grid, &desc, &fx, &[SEED_BASE])?;
    let mut first: Option<(Vec<ChainRow>, Vec<ChainRow>)> = None;
    for rep in 1..=reps {
        let one = run(&grid, &desc, &fx, &[SEED_BASE])?;
        report("single", rep, 1, &one);
        let seeds: Vec<u64> = (SEED_BASE..SEED_BASE + PACKED_TASKS as u64).collect();
        let packed = run(&grid, &desc, &fx, &seeds)?;
        report("packed", rep, PACKED_TASKS, &packed);
        if let Some(diff) = first_row_difference(&packed.score_rows[..TASK_CHAINS], &one.score_rows)
        {
            println!("warning=packed_seed_42_outputs_differ_from_single_run rep={rep} first_difference={diff}");
        }
        match &first {
            None => first = Some((one.score_rows, packed.score_rows)),
            Some((first_one, first_packed)) => {
                for (label, first_rows, rows) in [
                    ("single", first_one, &one.score_rows),
                    ("packed", first_packed, &packed.score_rows),
                ] {
                    if let Some(diff) = first_row_difference(first_rows, rows) {
                        println!("warning={label}_outputs_differ_from_first_measured_rep rep={rep} first_difference={diff}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(seed: u64, chain: usize) -> ChainRow {
        ChainRow {
            seed,
            chain,
            best_score: -1.5,
            best_origin_proposal: 3,
            evaluations: 100,
            proposals: 16,
            accepted: 4,
            rejected: 12,
            budget_exhausted: 0,
            initialized: 2,
            rejected_local: 1,
            truncated_local: 0,
            remaining_evals: 28,
            translation: [1, 2, 3],
            orientation: [4, 5, 6, 7],
            torsions: vec![8, 9],
        }
    }

    fn rows() -> Vec<ChainRow> {
        (42..44)
            .flat_map(|seed| (0..2).map(move |chain| row(seed, chain)))
            .collect()
    }

    #[test]
    fn identical_rows_match() {
        assert_eq!(first_row_difference(&rows(), &rows()), None);
    }

    #[test]
    fn hidden_work_and_pose_differences_name_seed_chain_and_field() {
        type Edit = fn(&mut ChainRow);
        let edits: [(&str, Edit); 5] = [
            ("rejected_local", |r| r.rejected_local += 1),
            ("truncated_local", |r| r.truncated_local += 1),
            ("remaining_evals", |r| r.remaining_evals -= 1),
            ("initialized", |r| r.initialized = 1),
            ("torsions", |r| r.torsions[1] ^= 1),
        ];
        for (field, edit) in edits {
            let mut changed = rows();
            edit(&mut changed[3]);
            assert_eq!(
                first_row_difference(&rows(), &changed).as_deref(),
                Some(format!("seed=43 chain=1 fields={field}").as_str())
            );
        }
        let mut pose = rows();
        pose[1].translation[0] ^= 1;
        pose[2].orientation[3] ^= 1;
        assert_eq!(
            first_row_difference(&rows(), &pose).as_deref(),
            Some("seed=42 chain=1 fields=translation")
        );
    }

    #[test]
    fn equal_score_and_evaluations_do_not_hide_pose_or_length() {
        let mut changed = rows();
        changed[0].orientation[0] ^= 1;
        assert!(first_row_difference(&rows(), &changed)
            .unwrap()
            .ends_with("fields=orientation"));
        assert_eq!(
            first_row_difference(&rows(), &rows()[..3]).as_deref(),
            Some("chain_count 4 vs 3")
        );
    }
}
