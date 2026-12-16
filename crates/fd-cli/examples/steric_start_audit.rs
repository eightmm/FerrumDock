//! SC08 control for cooperative search. Isolate the first hard-reference solve
//! from proposals, retries, ranking and changes to the random stream.
//! Set `CUDA_VISIBLE_DEVICES` to the single assigned GPU, then run
//! `cargo run --release -p fd-cli --locked --offline --example steric_start_audit`.
//! The device and PTX digest are reported on stderr.
//! At cap 128 the ordinary backends keep their own solver contracts. CPU
//! opt00 spends the local limit on finite trials, including rotation-chart
//! rejections. CUDA charges changed, in-chart evaluations. CUDA also limits
//! the chart radius to 3.13 and floors the minimum step at 1e-10. Do not
//! interpret equal caps as equal work or compare divergent final poses
//! as if they were single evaluations at the same coordinates.
//! At cap 1, compare the CPU intermolecular term with the box-projected
//! CUDA paths. The lattice paths sample past the physical upper face, so
//! compare them separately with the CPU lattice_inter control. All solves
//! apply penalties at the original coordinates. Distances are in angstroms
//! and energies in kcal/mol. evaluator_calls counts joint solver evaluations
//! or one separate fixed score in packed_physical. That control uses the
//! host transform, rounds coordinates once and applies the CUDA grid scorer.
//! cpu_finite_trials is known at CPU MaximumEvaluations exits. It includes
//! the initial point and any finite trials rejected before evaluator entry.
//! Other exits leave this value unavailable.
//! CUDA line steps include rejected trials. Require all 4 fixtures × 16
//! starts × 2 caps × 5 solver paths plus 64 packed_physical scores at cap 1.
//! Only use the 704-row TSV after successful exit.

#![forbid(unsafe_code)]

use fd_chem::{build_molecular_system, load_prepared_molecule};
use fd_cli::cpu_runtime::{
    base_search_config, configure_local_opt, heavy_atom_indices, shift_pose_to_kinematics,
    CpuGridEvaluator,
};
use fd_cli::cuda_runtime::{
    build_box_clamped_vina_grid, build_cuda_grid, build_cuda_ligand_desc, score_grid_poses,
    solve_cuda_batch,
};
use fd_core::{Pose, Vec3};
use fd_cuda::{CudaSession, GpuLocalOptWorkspace, GridKernelMapping};
use fd_optim::mc_search::{
    optimize_pose_local, LocalTermination, OptimizerVariant, SearchBoxBounds,
};
use fd_optim::stratified_init::HaltonPoseSampler;
use fd_scoring::{ReceptorGrid, ScoringProfileId, SearchBox, VinaPairScorer};
use std::io::{self, Write};
use std::path::Path;

#[path = "common/fixture_json.rs"]
mod fixture_json;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const FIXTURES: [&str; 4] = ["3ptb", "1stp", "1hsg", "10gs"];
const STARTS: usize = 16;
const SEED: u64 = 42;
const SPACING: f64 = 0.375;

fn fixture_box(dir: &Path) -> Result<SearchBox> {
    let text = std::fs::read_to_string(dir.join("box.json"))?;
    Ok(SearchBox::new(
        fixture_json::json_vec3(&text, "center")?,
        fixture_json::json_vec3(&text, "size")?,
    )?)
}

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes")
        .join(name)
}

fn fixture_starts(b: SearchBoxBounds, torsions: usize) -> Result<Vec<Pose>> {
    Ok(HaltonPoseSampler::scrambled(b, torsions, SEED)?.poses(1, STARTS)?)
}

fn lattice_box(b: SearchBox, nodes: [usize; 3]) -> Result<SearchBox> {
    if nodes.iter().any(|&n| n < 2) {
        return Err("invalid lattice dimensions".into());
    }
    let [x, y, z] = nodes.map(|n| (n - 1) as f64 * SPACING);
    let size = Vec3::new(x, y, z);
    let extended = SearchBox::new(b.min_corner() + size * 0.5, size)?;
    if (extended.min_corner() - b.min_corner()).norm() > 1e-12
        || (extended.clamp(b.max_corner()) - b.max_corner()).norm() > 1e-12
    {
        return Err("diagnostic grid does not cover the original box".into());
    }
    Ok(extended)
}

fn max_axis_distance(b: SearchBox, x: Vec3) -> f64 {
    let v = x - b.clamp(x);
    v.x.abs().max(v.y.abs()).max(v.z.abs())
}

fn audit(session: &CudaSession, name: &str, out: &mut impl Write) -> Result<()> {
    let dir = fixture(name);
    let receptor = load_prepared_molecule(&dir.join("receptor.fdmol"))?;
    let ligand = load_prepared_molecule(&dir.join("ligand.fdmol"))?;
    let b = fixture_box(&dir)?;
    let system = build_molecular_system(&receptor, &ligand, b, VinaPairScorer::default())?;
    let bounds = SearchBoxBounds::new(b.center, b.size)?;
    let digest = ligand
        .provenance
        .input_sha256
        .get(..16)
        .ok_or("invalid ligand digest")?;
    let identity = u64::from_str_radix(digest, 16)?;
    let mut cfg = base_search_config(bounds, SEED, identity, STARTS, 1, 9);
    let starts = fixture_starts(bounds, ligand.active_torsion_count)?;
    let profile = ScoringProfileId::Vina;
    let build_grid = |system| {
        ReceptorGrid::build_for_ligand_types(
            system,
            &receptor.provenance.input_sha256,
            &receptor.provenance.typing_policy,
            SPACING,
            profile,
            1,
        )
    };
    let grid = build_grid(&system)?;
    // ReceptorGrid owns its bounds and does not expose a mutable box.
    // Build the extended control without modifying the solver's grid.
    let mut control = system.clone();
    control.search_box = lattice_box(b, grid.node_counts())?;
    let lattice = build_grid(&control)?;
    if lattice.node_counts() != grid.node_counts() {
        return Err(format!("{name}: changed node counts in lattice comparison").into());
    }
    let heavy = heavy_atom_indices(&ligand);
    let cpu = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
    for cap in [1, 128] {
        configure_local_opt(&mut cfg, OptimizerVariant::Opt00Bfgs, cap);
        for (i, start) in starts.iter().enumerate() {
            let v = optimize_pose_local(&cpu, start, &cfg.local_opt, cap)?;
            let active: Vec<_> = system
                .ligand_sites
                .iter()
                .map(|site| v.atom_coords[site.atom_index])
                .collect();
            let l2 = bounds.max_violation(&active);
            if !l2.is_finite() {
                return Err(format!("{name}: invalid final CPU coordinates").into());
            }
            let mut axis = 0.0_f64;
            let mut upper = false;
            let mut probe = 0.0;
            let high = b.max_corner();
            for (site, x) in system.ligand_sites.iter().zip(active) {
                axis = axis.max(max_axis_distance(b, x));
                upper |= x.x > high.x || x.y > high.y || x.z > high.z;
                if cap == 1 {
                    // Probe the same coordinates without adding any box penalty.
                    let y = control.search_box.clamp(x);
                    probe += lattice.evaluate_point(site.xs_type_id, y)?.0;
                }
            }
            let lattice_inter = if cap == 1 {
                probe.to_string()
            } else {
                String::from("NA")
            };
            let finite_trials = if v.termination == LocalTermination::MaximumEvaluations {
                cap.to_string()
            } else {
                String::from("NA")
            };
            writeln!(
                out,
                "{name}\t{SEED}\t{i}\t{cap}\tcpu\t{:?}\t{}\t{}\tNA\t{}\t{}\t{}\t{}\t{}\t{axis}\t{upper}\t{lattice_inter}\t{l2}\t{finite_trials}",
                v.termination,
                v.evaluations,
                v.iterations,
                v.energy.search_objective,
                v.gradient_norm,
                v.energy.intermolecular, v.energy.intramolecular, v.energy.box_penalty
            )?;
        }
    }
    let desc = build_cuda_ligand_desc(&ligand, &system, profile).map_err(|(_, e)| e)?;
    for physical in [false, true] {
        let grid_kind = if physical { "physical" } else { "lattice" };
        let (gpu_grid, nodes, _) = if physical {
            build_box_clamped_vina_grid(session, &system, SPACING)
        } else {
            build_cuda_grid(session, &system, SPACING, profile)
        }
        .map_err(|(_, e)| e)?;
        if nodes != grid.node_counts() {
            return Err(format!("{name}: different CPU and CUDA grid dimensions").into());
        }
        if physical {
            let poses: Vec<_> = starts
                .iter()
                .map(|start| shift_pose_to_kinematics(&system, start))
                .collect();
            let packed = score_grid_poses(&system, &gpu_grid, &poses).map_err(|(_, e)| e)?;
            if packed.outputs.len() != STARTS {
                return Err(format!("{name}: incomplete fixed-coordinate batch").into());
            }
            for (i, value) in packed.outputs.iter().enumerate() {
                let terms = [
                    value.total_energy,
                    value.inter_energy,
                    value.intra_energy,
                    value.box_penalty,
                ];
                if value.status != 0 || !terms.iter().all(|x| x.is_finite()) {
                    return Err(format!("{name}: invalid packed score at slot {i}").into());
                }
                let [total, inter, intra, penalty] = terms.map(f64::from);
                writeln!(out, "{name}\t{SEED}\t{i}\t1\tpacked_physical\tNA\t1\tNA\tNA\t{total}\tNA\t{inter}\t{intra}\t{penalty}\tNA\tNA\tNA\tNA\tNA")?;
            }
        }
        let mut workspace = GpuLocalOptWorkspace::new(
            &gpu_grid,
            &desc,
            gpu_grid.profile().default_weights(),
            STARTS,
        )?;
        for cap in [1, 128] {
            configure_local_opt(&mut cfg, OptimizerVariant::Opt00Bfgs, cap);
            for (path, mapping) in [
                ("thread", GridKernelMapping::ThreadPerPose),
                ("warp", GridKernelMapping::WarpPerPose),
            ] {
                let batch = solve_cuda_batch(
                    &mut workspace,
                    &gpu_grid,
                    &system,
                    mapping,
                    &starts,
                    &cfg.local_opt,
                    cap,
                )?;
                if batch.results.len() != STARTS {
                    return Err(format!("{name}: incomplete {path} batch").into());
                }
                for (i, v) in batch.results.iter().enumerate() {
                    writeln!(
                        out,
                        "{name}\t{SEED}\t{i}\t{cap}\t{grid_kind}_{path}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\tNA\tNA\tNA\tNA",
                        v.termination,
                        v.evaluations,
                        v.iterations,
                        v.line_search_steps,
                        f64::from(v.total_energy),
                        f64::from(v.gradient_norm),
                        f64::from(v.inter_energy),
                        f64::from(v.intra_energy),
                        f64::from(v.box_penalty),
                        f64::from(v.max_box_violation)
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mask = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
    if mask.trim().is_empty() || mask.contains(',') {
        return Err("set CUDA_VISIBLE_DEVICES to the single GPU assigned for this audit".into());
    }
    let session = CudaSession::new(0)?;
    let gpu = session.device_info();
    eprintln!(
        "visible_ordinal={} name={:?} compute={}.{} driver_api={} grid_ptx_sha256={}",
        gpu.ordinal,
        gpu.name,
        gpu.compute_major,
        gpu.compute_minor,
        gpu.driver_version,
        fd_cuda::grid_ptx_sha256()
    );
    let mut out = io::stdout().lock();
    writeln!(out, "fixture\tseed\tslot\tcap\tpath\ttermination\tevaluator_calls\titerations\tline_search_steps\tobjective\tgradient_norm\tinter\tintra\tbox_penalty\tmax_axis_violation\tcpu_above_box\tlattice_inter\tcpu_max_l2_violation\tcpu_finite_trials")?;
    for name in FIXTURES {
        audit(&session, name, &mut out)?;
    }
    Ok(out.flush()?)
}

#[test]
fn fixture_starts_are_distinct_and_complete() -> Result<()> {
    for name in FIXTURES {
        let dir = fixture(name);
        let b = fixture_box(&dir)?;
        let dims = fd_cli::cuda_runtime::grid_node_counts(&b, SPACING).map_err(|(_, e)| e)?;
        let expanded = lattice_box(b, dims)?;
        assert_eq!(
            fd_cli::cuda_runtime::grid_node_counts(&expanded, SPACING).map_err(|(_, e)| e)?,
            dims
        );
        assert!((expanded.min_corner() - b.min_corner()).norm() <= 1e-12);
        let ligand = load_prepared_molecule(&dir.join("ligand.fdmol"))?;
        let starts = fixture_starts(
            SearchBoxBounds::new(b.center, b.size)?,
            ligand.active_torsion_count,
        )?;
        assert_eq!(starts.len(), STARTS);
        for (i, start) in starts.iter().enumerate() {
            start.validate()?;
            assert!(!starts[..i]
                .iter()
                .any(|a| a.translation == start.translation));
        }
    }
    Ok(())
}

#[test]
fn partial_last_cell_does_not_move_the_lower_corner() -> Result<()> {
    let b = SearchBox::new(Vec3::new(-2.0, 1.0, 4.0), Vec3::new(1.0, 0.75, 0.5))?;
    let expanded = lattice_box(b, [4, 3, 3])?;
    // This binary-exact case checks zero drift as well as partial cells.
    assert_eq!(expanded.min_corner(), b.min_corner());
    let outside = b.max_corner() + Vec3::new(0.375, 0.5, 0.0);
    assert_eq!(max_axis_distance(b, outside), 0.5);
    assert_eq!(
        SearchBoxBounds::new(b.center, b.size)?.max_violation(&[outside]),
        0.625
    );
    assert_eq!(expanded.size, Vec3::new(1.125, 0.75, 0.75));
    assert!(lattice_box(b, [3, 3, 3]).is_err());
    assert!(lattice_box(b, [0, 3, 3]).is_err());
    Ok(())
}
