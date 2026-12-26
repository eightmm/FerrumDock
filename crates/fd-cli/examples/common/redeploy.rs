//! Host-directed two-stage CUDA experiment. All arms share one measured prefix.
use super::*;
use fd_cli::cuda_runtime::cuda_pose_geometry;
use fd_cuda::{GpuMcWorkspace, McChunkOptions, McChunkResult, McLocalSolveCounts};
use fd_optim::mc_search::SplitMix64;

const WIDTH: usize = 128;

fn bank(
    result: &McChunkResult,
    system: &MolecularSystem,
    heavy: &[usize],
) -> Result<Vec<Candidate>> {
    let b = system.search_box;
    let bounds = SearchBoxBounds::new(b.center, b.size)?;
    let mut pool = Vec::new();
    for (slot, chain) in result.chains.iter().enumerate() {
        let s = chain.state;
        if s.has_best == 0 || s.best_feasible == 0 {
            continue;
        }
        let (pose, xyz) = cuda_pose_geometry(&chain.best_pose, system)?;
        let coords = heavy_coords(&xyz, heavy);
        let energy = f64::from(s.best_total_energy);
        if !energy.is_finite() || coords.iter().any(|p| !p.is_finite()) {
            return Err("nonfinite chain best".into());
        }
        if bounds.max_violation(&coords) > FEASIBILITY_BOX_TOLERANCE_ANGSTROM {
            continue;
        }
        pool.push(Candidate {
            slot,
            pose,
            heavy: coords,
            grid_objective: energy,
            energy: PoseEnergy {
                search_objective: energy,
                intermolecular: s.best_inter_energy.into(),
                intramolecular: s.best_intra_energy.into(),
                box_penalty: s.best_box_penalty.into(),
                constraint_penalty: 0.,
            },
        });
    }
    Ok(pool)
}

// Only the worst half of suppressed bests, at most one quarter of the walkers.
fn masks(pool: &[Candidate], seed: u64) -> Result<(Vec<usize>, Vec<usize>)> {
    let protected = cluster_top_k(
        pool,
        &ClusteringConfig {
            max_modes: WIDTH,
            rmsd_cutoff: 2.,
            ..Default::default()
        },
    )?;
    let mut duplicates: Vec<_> = pool
        .iter()
        .filter(|c| !protected.iter().any(|p| p.slot == c.slot))
        .collect();
    duplicates.sort_by(|a, b| {
        b.grid_objective
            .total_cmp(&a.grid_objective)
            .then(a.slot.cmp(&b.slot))
    });
    let count = (duplicates.len() / 2).min(WIDTH / 4);
    let mut rng = SplitMix64::new(seed ^ 0x52454445504c4f59);
    let mut random: Vec<_> = pool.iter().map(|c| (rng.next_u64(), c.slot)).collect();
    random.sort_unstable();
    Ok((
        duplicates.iter().take(count).map(|c| c.slot).collect(),
        random.iter().take(count).map(|p| p.1).collect(),
    ))
}

pub(super) fn run(dir: &Path, seed: u64) -> Result<()> {
    let (system, ligand, _) = load_case(dir)?;
    let heavy = heavy_atom_indices(&ligand);
    let session = CudaSession::new(0)?;
    let desc = build_cuda_ligand_desc(&ligand, &system, PROFILE).map_err(|(_, e)| e)?;
    let (grid, _, _) = build_cuda_grid(&session, &system, 0.375, PROFILE).map_err(|(_, e)| e)?;
    let mut ws = GpuMcWorkspace::new_rust(&grid, &desc, grid.profile().default_weights(), WIDTH)?;
    let b = system.search_box;
    let sampler = HaltonPoseSampler::scrambled(
        SearchBoxBounds::new(b.center, b.size)?,
        ligand.active_torsion_count,
        seed,
    )?;
    let starts = sampler
        .poses(1, 2 * WIDTH)?
        .iter()
        .map(|p| cuda_opt_start(p, &system))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let identity = u64::from_str_radix(&ligand.provenance.input_sha256[..16], 16)?;
    let mut opts = McChunkOptions {
        chunk_steps: 15,
        ..Default::default()
    };
    opts.local_opt.max_iterations = 128;
    opts.local_opt.max_evaluations = 128;
    let launch = |ws: &mut GpuMcWorkspace, options| -> Result<McChunkResult> {
        let h = ws.launch_ordered_chunk(&grid, options)?;
        Ok(ws.finish_chunk(h)?)
    };
    ws.init_chains(&starts[..WIDTH], seed, identity, None)?;
    let prefix = launch(&mut ws, opts)?;
    let archive = bank(&prefix, &system, &heavy)?;
    let (duplicates, random) = masks(&archive, seed)?;
    let mut warm = starts[..WIDTH].to_vec();
    for c in &archive {
        warm[c.slot] = prefix.chains[c.slot].best_pose.clone();
    }
    for (name, replace) in [
        ("continue", vec![]),
        ("warm", vec![]),
        ("protected", duplicates),
        ("random", random),
    ] {
        let reset = name != "continue";
        if reset {
            let mut next = warm.clone();
            for &i in &replace {
                next[i] = starts[WIDTH + i].clone();
            }
            ws.init_chains(&next, seed ^ 0x535441474532, identity, None)?;
            opts.chunk_steps = 14; // one fewer proposal pays for a new initialization
        }
        let suffix = launch(&mut ws, opts)?;
        let mut pool = archive.clone();
        for mut c in bank(&suffix, &system, &heavy)? {
            c.slot += WIDTH;
            pool.push(c);
        }
        let modes = cluster_top_k(
            &pool,
            &ClusteringConfig {
                rmsd_cutoff: 2.,
                ..Default::default()
            },
        )?;
        // Continued states are cumulative; independently initialized states are not.
        let states = suffix
            .chains
            .iter()
            .chain(prefix.chains.iter().filter(|_| reset))
            .map(|c| &c.state);
        let counts = McLocalSolveCounts::from_chain_states(states.clone(), opts.max_init_attempts)?;
        let evaluations: u64 = states.clone().map(|s| u64::from(s.total_evaluations)).sum();
        let proposals: u64 = states.map(|s| u64::from(s.proposals_attempted)).sum();
        println!(
            "arm {name} {} {evaluations} {proposals} {} {} {} {} {} {}",
            replace.len(),
            counts.init_attempts,
            counts.failed,
            counts.truncated,
            counts.converged,
            prefix.kernel_ms + suffix.kernel_ms,
            modes.len()
        );
        for c in modes {
            print!("mode {} {}", c.slot, c.grid_objective);
            for (&i, p) in heavy.iter().zip(c.heavy) {
                print!(" {} {} {} {}", ligand.atoms[i].raw.serial, p.x, p.y, p.z);
            }
            println!();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keep_representatives_and_bound_replacements() -> Result<()> {
        let mut pool: Vec<_> = (0..WIDTH)
            .map(|slot| Candidate {
                slot,
                pose: Pose::identity(0),
                heavy: vec![Vec3::new((slot % 2) as f64 * 2., 0., 0.)],
                grid_objective: slot as f64,
                energy: PoseEnergy {
                    search_objective: slot as f64,
                    ..Default::default()
                },
            })
            .collect();
        let (mask, random) = masks(&pool, 42)?;
        assert_eq!(mask.len(), WIDTH / 4);
        assert_eq!(random.len(), mask.len());
        assert!(mask.iter().all(|&i| i >= 96));
        assert_eq!(masks(&pool, 42)?, (mask, random));
        for c in &mut pool {
            c.heavy[0].x = c.slot as f64 * 2.;
        }
        assert!(masks(&pool, 42)?.0.is_empty());
        Ok(())
    }
}
