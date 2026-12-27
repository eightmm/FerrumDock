//! Experimental single-ligand reference probe. Not the production Vina profile.
#[path = "common/fixture_json.rs"]
mod fixture_json;
use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule, Element};
use fd_core::{Pose, Vec3};
use fd_scoring::{
    vina127::{Reference, Stage, SPACING},
    ScoringProfileId, SearchBox, VinaPairScorer,
};
use std::{fs, path::PathBuf};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn check_cuda<'a>(model: Reference<'a>, poses: &[Pose], device: i32) -> Result<Reference<'a>> {
    use fd_cuda::{
        evaluate_poses_grid_gpu, CudaScoringProfile, CudaSession, FdLigandAtomTemplateF32,
        FdVec3F32, GridKernelMapping,
    };
    let sys = model.system();
    let session = CudaSession::new(device)?;
    // Convert to lattice indices once in FP64. Avoid cancellation in
    // (position-origin)/spacing on device, and round within the same cell.
    let mut local = sys.clone();
    local.search_box.size = sys.search_box.size * (1. / SPACING);
    local.search_box.center = local.search_box.size * 0.5;
    let (header, _) = fd_cli::cuda_runtime::cuda_grid_header(&local, 1.).map_err(|(_, e)| e)?;
    let bounds = sys.search_box;
    let to_grid = move |point: Vec3| {
        let v = bounds.clamp(point) - bounds.min_corner();
        let axis = |x: f64| {
            let u = x / SPACING;
            let f = u as f32;
            if f64::from(f).floor() > u.floor() {
                f.next_down()
            } else {
                f
            }
        };
        FdVec3F32 {
            x: axis(v.x),
            y: axis(v.y),
            z: axis(v.z),
            _pad: 0.,
        }
    };
    let derivative = |g: FdVec3F32| Vec3::new(g.x.into(), g.y.into(), g.z.into()) * (1. / SPACING);
    let values: Vec<_> = model.map_values().iter().map(|&x| x as f32).collect();
    let grid = session.upload_grid(header, &values)?;
    let atoms: Vec<_> = sys
        .ligand_sites
        .iter()
        .map(|s| FdLigandAtomTemplateF32 {
            type_id: s.xs_type_id.into(),
            radius: s.radius_angstrom as f32,
            flags: CudaScoringProfile::xs_flags(s.xs_type_id.into()).unwrap(),
            _pad: 0,
        })
        .collect();
    let mut xyz = Vec::new();
    let mut refs = Vec::new();
    let mut grads = Vec::new();
    for p in poses {
        let e = model.evaluate(p, Stage::RawMap)?;
        if e.penalty != 0. {
            return Err("CUDA reference probe outside grid".into());
        }
        refs.push(e.inter);
        for s in &sys.ligand_sites {
            xyz.push(to_grid(e.coords[s.atom_index]));
            grads.push(e.atom_forces[s.atom_index]);
        }
    }
    // Intra pairs are intentionally empty: the normal device intra kernel is
    // analytic, not the reference radial lookup. Compare only the raw map.
    let result = evaluate_poses_grid_gpu(
        &grid,
        &atoms,
        &[],
        CudaScoringProfile::Vina.default_weights(),
        &xyz,
        poses.len(),
        GridKernelMapping::ThreadPerPose,
    )?;
    if result.outputs.len() != poses.len() || result.atom_grads.len() != grads.len() {
        return Err("incomplete CUDA output".into());
    }
    let mut de = 0_f64;
    let mut dg = 0_f64;
    for (r, e) in result.outputs.iter().zip(refs) {
        if r.status != 0
            || !r.inter_energy.is_finite()
            || r.box_penalty != 0.
            || r.intra_energy != 0.
        {
            return Err("invalid CUDA map result".into());
        }
        de = de.max((f64::from(r.inter_energy) - e).abs());
    }
    for (v, g) in result.atom_grads.iter().zip(grads) {
        let err = (derivative(*v) - g).norm();
        if !err.is_finite() {
            return Err("invalid CUDA gradient".into());
        }
        dg = dg.max(err);
    }
    println!("cuda_map_only device={device} poses={} max_energy_error={de:.8} max_atom_gradient_error={dg:.8} ptx={}",poses.len(),grid.ptx_source());
    if de > 0.002 || dg > 0.002 {
        return Err("CUDA interpolation mismatch".into());
    }
    // The regular grid ABI reduces atom energies. For this diagnostic path
    // we need per-atom curl first, so group one-site poses by type. This is
    // deliberately not a throughput path. The grid owns its context lease.
    let mut groups = std::collections::BTreeMap::<u32, Vec<(usize, usize)>>::new();
    for (slot, s) in sys.ligand_sites.iter().enumerate() {
        groups
            .entry(atoms[slot].type_id)
            .or_default()
            .push((slot, s.atom_index));
    }
    let raw: Vec<_> = poses
        .iter()
        .map(|p| model.evaluate(p, Stage::Hunt))
        .collect::<std::result::Result<_, _>>()?;
    let mut batches = Vec::new();
    for group in groups.into_values() {
        let n = group.len();
        let sample = grid.prepare_site_batch(atoms[group[0].0], n)?;
        batches.push((
            group,
            sample,
            vec![FdVec3F32::default(); n],
            vec![fd_cuda::FdPoseEnergyGradOutF32::default(); n],
            vec![FdVec3F32::default(); n],
        ));
    }
    let batches = std::cell::RefCell::new(batches);
    let sampled = model.with_map_sampler(move |coords| {
        let mut samples = vec![(f64::NAN, Vec3::ZERO); atoms.len()];
        for (group, sample, xyz, outputs, grads) in batches.borrow_mut().iter_mut() {
            for (&(_, i), p) in group.iter().zip(xyz.iter_mut()) {
                *p = to_grid(coords[i]);
            }
            sample(xyz, outputs, grads).map_err(|e| {
                eprintln!("{e}");
                fd_core::EvalError::InvalidInput("CUDA reference map evaluation failed")
            })?;
            for ((&(slot, _), o), &g) in group.iter().zip(outputs.iter()).zip(grads.iter()) {
                samples[slot] = (f64::from(o.inter_energy), derivative(g));
            }
        }
        Ok(samples)
    });
    let mut max_diff = 0.0_f64;
    let mut max_grad = 0.0_f64;
    for (p, a) in poses.iter().zip(raw) {
        let b = sampled.evaluate(p, Stage::Hunt)?;
        max_diff = max_diff.max((a.total() - b.total()).abs());
        for (l, r) in a.search_derivative.iter().zip(b.search_derivative) {
            max_grad = max_grad.max((l - r).abs());
        }
    }
    println!("hybrid_hunt max_energy_error={max_diff:.8} max_dof_error={max_grad:.8}");
    if max_diff > 0.002 || max_grad > 0.002 {
        return Err("hybrid evaluation mismatch".into());
    }
    Ok(sampled)
}
#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
fn check_cuda<'a>(_: Reference<'a>, _: &[Pose], _: i32) -> Result<Reference<'a>> {
    Err("CUDA unavailable".into())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path=PathBuf::from(args.next().ok_or("usage: vina127_reference FIXTURE [--chains N] [--steps N] [--seed N] [--seed-count N] [--dock-only] [--vina-finalize] [--grid-threads N] [--cpu-workers N] [--check-cuda DEVICE | --resident-cuda DEVICE [--mapping warp32|pairs256|trials64|combo192] [--also FIXTURE ...] [--mixed-maps] [--best-only]] [--trace-prefix] [--cpp-order | --cpp-search [--audit-maps FILE | --audit-topology]]")?);
    let mut paths = vec![path];
    let mut audit_maps = None;
    let mut mapping = String::from("warp32");
    let mut seed_count = 1usize;
    let mut grid_threads = 1usize;
    let mut cpu_workers = 1usize;
    let mut seen = std::collections::BTreeSet::new();
    let (mut chains, mut steps, mut seed, mut device) = (None, None, 42, None);
    while let Some(flag) = args.next() {
        if flag == "--also" {
            if paths.len() == 16 {
                return Err("at most 16 fixtures per probe".into());
            }
            paths.push(PathBuf::from(args.next().ok_or("missing fixture")?));
            continue;
        }
        if !seen.insert(flag.clone()) {
            return Err("duplicate argument".into());
        }
        if matches!(
            flag.as_str(),
            "--trace-prefix"
                | "--audit-topology"
                | "--mixed-maps"
                | "--best-only"
                | "--cpp-order"
                | "--cpp-search"
                | "--dock-only"
                | "--vina-finalize"
        ) {
            continue;
        }
        let arg = args.next().ok_or("missing argument")?;
        match flag.as_str() {
            "--chains" => chains = Some(arg.parse()?),
            "--steps" => steps = Some(arg.parse()?),
            "--seed" => seed = arg.parse()?,
            "--seed-count" => seed_count = arg.parse()?,
            "--audit-maps" => audit_maps = Some(PathBuf::from(arg)),
            "--mapping" => mapping = arg,
            "--grid-threads" => grid_threads = arg.parse()?,
            "--cpu-workers" => cpu_workers = arg.parse()?,
            "--check-cuda" | "--resident-cuda" => device = Some(arg.parse()?),
            _ => return Err("unknown argument".into()),
        }
    }
    let cpp = seen.contains("--cpp-order");
    let cpp_search = seen.contains("--cpp-search");
    if cpp_search && (device.is_some() || cpp) {
        return Err("--cpp-search requires CPU and excludes --cpp-order".into());
    }
    if cpp && device.is_some() {
        return Err("--cpp-order is CPU-only".into());
    }
    let trace = seen.contains("--trace-prefix");
    use fd_scoring::vina127::{MAX_BATCH_CHAINS, MAX_CHAINS_PER_SEARCH};
    if chains.is_some_and(|n| {
        !(1..=MAX_CHAINS_PER_SEARCH).contains(&n)
            || paths.len().max(seed_count) > MAX_BATCH_CHAINS / n
    }) {
        return Err(format!("expected 1..={MAX_CHAINS_PER_SEARCH} chains per search and at most {MAX_BATCH_CHAINS} total").into());
    }
    if chains.is_none() && (steps.is_some() || trace) {
        return Err("--steps and --trace-prefix require --chains".into());
    }
    let resident = seen.contains("--resident-cuda");
    if resident && (trace || chains.is_none() || seen.contains("--check-cuda")) {
        return Err(
            "--resident-cuda requires --chains and excludes --check-cuda/--trace-prefix".into(),
        );
    }
    if seen.contains("--seed-count")
        && (!(1..=128).contains(&seed_count)
            || paths.len() != 1
            || trace
            || (device.is_some() && !resident)
            || chains.is_none()
            || seed == 0
            || seed > i32::MAX as u64 - (seed_count - 1) as u64)
    {
        return Err("--seed-count requires one fixture, CPU or resident chains, 1..128 valid consecutive seeds, at most 4096 chains and no trace".into());
    }
    if seen.contains("--mapping")
        && (!resident
            || !matches!(
                mapping.as_str(),
                "warp32" | "pairs256" | "trials64" | "combo192"
            ))
    {
        return Err(
            "--mapping requires --resident-cuda and warp32, pairs256, trials64 or combo192".into(),
        );
    }
    let mixed = seen.contains("--mixed-maps");
    let best_only = seen.contains("--best-only");
    if best_only && !resident {
        return Err("--best-only requires --resident-cuda".into());
    }
    if !resident && (mixed || paths.len() > 1) {
        return Err("--also and --mixed-maps require --resident-cuda".into());
    }
    if seen.contains("--cpu-workers")
        && (chains.is_none() || device.is_some() || trace || !(1..=64).contains(&cpu_workers))
    {
        return Err("--cpu-workers requires CPU --chains, 1..64 workers and no trace".into());
    }
    if !(1..=64).contains(&grid_threads) {
        return Err("--grid-threads requires 1..64 workers".into());
    }
    if grid_threads.max(cpu_workers) > std::thread::available_parallelism()?.get() {
        return Err("thread count exceeds CPU allocation".into());
    }
    let vina_finalize = seen.contains("--vina-finalize");
    if vina_finalize && chains.is_none() {
        return Err("--vina-finalize requires --chains".into());
    }
    let dock_only = seen.contains("--dock-only");
    if dock_only && (chains.is_none() || seen.contains("--check-cuda")) {
        return Err("--dock-only requires --chains and excludes --check-cuda".into());
    }
    let start = std::time::Instant::now();
    let mut options = Options {
        dock_only,
        cpu_workers,
        device: device.map(|d| (d, resident)),
        chains,
        steps,
        seed,
        trace,
    };
    let inputs = paths
        .iter()
        .map(|p| {
            let (mut sys, ligand) = load_fixture(p)?;
            if cpp_search {
                let k = &sys.kinematics;
                sys.kinematics = fd_core::MolecularKinematics::new(
                    k.reference_coords().to_vec(),
                    k.pivot_ref(),
                    strict_joints(k),
                )?;
                let mut slots = vec![None; ligand.atoms.len()];
                for (i, site) in sys.ligand_sites.iter().enumerate() {
                    slots[site.atom_index] = Some(i);
                }
                for (a, b) in fd_chem::molecule::triangle_exclusion_candidates(&ligand)? {
                    if let (Some(i), Some(j)) = (slots[a], slots[b]) {
                        sys.intra_pairs.push((i, j));
                    }
                }
                sys.intra_pairs.sort_unstable();
                sys.validate()?;
            }
            Ok((sys, ligand))
        })
        .collect::<Result<Vec<_>>>()?;
    if seen.contains("--audit-topology") {
        if !cpp_search || paths.len() != 1 || seen.len() != 2 {
            return Err("--audit-topology requires only --cpp-search".into());
        }
        let (sys, ligand) = &inputs[0];
        let serial = |i: usize| ligand.atoms[sys.ligand_sites[i].atom_index].raw.serial;
        for (i, site) in sys.ligand_sites.iter().enumerate() {
            println!("atom {} {}", serial(i), site.xs_type_id);
        }
        for &(a, b) in &sys.intra_pairs {
            println!("pair {} {}", serial(a), serial(b));
        }
        return Ok(());
    }
    if let Some(dest) = audit_maps {
        use std::io::{BufWriter, Write};
        if !cpp_search
            || paths.len() != 1
            || seen.iter().any(|k| {
                !matches!(
                    k.as_str(),
                    "--cpp-search" | "--grid-threads" | "--audit-maps"
                )
            })
        {
            return Err(
                "--audit-maps requires only --cpp-search and optional --grid-threads".into(),
            );
        }
        let sys = &inputs[0].0;
        let model = Reference::with_cpp_search(sys, grid_threads)?;
        let active: std::collections::BTreeSet<_> =
            sys.ligand_sites.iter().map(|s| s.xs_type_id).collect();
        let stride = model.map_values().len() / fd_scoring::XS_TYPE_COUNT;
        let file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dest)?;
        let mut out = BufWriter::new(file);
        for ty in &active {
            let start = usize::from(*ty) * stride;
            for value in &model.map_values()[start..start + stride] {
                out.write_all(&value.to_le_bytes())?;
            }
        }
        out.flush()?;
        println!(
            "channels={:?} stride={stride}",
            active.into_iter().collect::<Vec<_>>()
        );
        return Ok(());
    }
    let build = |threads| {
        let mut models = Vec::new();
        let mut values = 0;
        for (sys, _) in &inputs {
            let mut model = if cpp_search {
                println!("numerics=cpp-search-audit");
                Reference::with_cpp_search(sys, threads)?
            } else {
                Reference::with_grid_threads(sys, threads)?
            };
            if vina_finalize {
                model = model.with_vina_finalization();
            }
            let model = if cpp {
                println!("numerics=cpp-order-audit");
                model.with_cpp_order()?
            } else {
                model
            };
            values += model.map_values().len();
            if values > 64 * 1024 * 1024 {
                return Err(fd_core::EvalError::InvalidInput(
                    "fixture batch exceeds reference map limit",
                ));
            }
            let model = if mixed { model.with_f32_maps()? } else { model };
            models.push(model.cpu_worker()?);
        }
        Ok(models)
    };
    // Never send a CUDA context or a sampler between threads. The builder
    // returns factories holding only immutable CPU data; reserve the caller's
    // thread for loading the module when there is parallel CPU capacity.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    let (factories, gpu) = if resident {
        use fd_cuda::vina127::Mapping;
        let policy = match mapping.as_str() {
            "pairs256" => Mapping::Pairs,
            "trials64" => Mapping::Trials,
            "combo192" => Mapping::Combined,
            "warp32" => Mapping::Warp,
            _ => unreachable!(),
        };
        let ordinal = device.ok_or("missing ordinal")?;
        let open = || -> Result<_> {
            let session = fd_cuda::CudaSession::new(ordinal)?;
            policy.preload(&session)?;
            Ok(Some((session, policy)))
        };
        if grid_threads > 1 {
            std::thread::scope(|scope| -> Result<_> {
                let job =
                    std::thread::Builder::new().spawn_scoped(scope, || build(grid_threads - 1))?;
                let gpu = open();
                let maps = job.join().map_err(|_| "CPU map worker failed")??;
                Ok((maps, gpu?))
            })?
        } else {
            (build(grid_threads)?, open()?)
        }
    } else {
        (build(grid_threads)?, None)
    };
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    let factories = build(grid_threads)?;
    let mut models = factories.into_iter().map(|make| make()).collect::<Vec<_>>();
    // Independent runs share the immutable lattice, never their chain banks.
    for _ in 1..seed_count {
        let replica = models[0].cpu_worker()?();
        models.push(replica);
    }
    let fixture = |i: usize| if seed_count > 1 { 0 } else { i };
    let task_seed = |i: usize| {
        if seed_count > 1 {
            seed + i as u64
        } else {
            seed
        }
    };
    let ready = std::time::Instant::now();
    let results = if resident {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            use fd_optim::vina127::{finish_resident, resident_starts, Work};
            let ordinal = device.ok_or("missing ordinal")?;
            let chains = chains.ok_or("missing chains")?;
            let heavy = inputs
                .iter()
                .map(|(_, l)| heavy_atoms(l))
                .collect::<Vec<_>>();
            let starts = models
                .iter()
                .enumerate()
                .map(|(i, m)| resident_starts(m, task_seed(i), chains))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let mut tasks = Vec::new();
            for (i, model) in models.iter().enumerate() {
                let k = &model.system().kinematics;
                let global =
                    fd_optim::vina127::steps(k.reference_coords().len(), k.joints().len())?.0;
                tasks.push(fd_cuda::vina127::Task {
                    model,
                    heavy: &heavy[fixture(i)],
                    starts: &starts[i],
                    steps: steps.unwrap_or(global),
                });
            }
            let (session, policy) = gpu.ok_or("missing resident session")?;
            use fd_cuda::vina127::{search_with_archive, ArchivePolicy};
            let archive = if best_only {
                println!("search_policy=experimental-best-only-v1 reference=false");
                ArchivePolicy::BestOnly
            } else {
                ArchivePolicy::Reference
            };
            let results = search_with_archive(&session, &tasks, mixed, policy, archive)?;
            let r = &results[0];
            println!("resident device={ordinal} ptx={} event_ms={} buffer_bytes={} tasks={} map_precision={} mapping={mapping} grid_threads={grid_threads}",fd_cuda::grid_ptx_sha256(),r.kernel_ms,r.allocated_bytes,tasks.len(),if mixed{"fp32"}else{"fp64"});
            // CUDA is synchronized above. Only immutable CPU data and owned
            // banks enter workers; finish and publish in original task order.
            let mut pending = Vec::with_capacity(tasks.len());
            for (i, (r, t)) in results.into_iter().zip(tasks).enumerate() {
                let rows: usize = r.banks.iter().map(Vec::len).sum();
                if policy.speculative() {
                    println!(
                        "trials task={i} physical={} speculative={} unused={} consumed={}",
                        r.calls,
                        r.speculative,
                        r.unused,
                        r.calls - r.unused
                    );
                }
                println!("validation task={i} first_hunt_max_energy_error={} first_hunt_max_gradient_error={} validation_calls={} archive_rows={rows}",r.max_energy_error,r.max_gradient_error,rows+chains);
                pending.push((
                    t.model.cpu_worker()?,
                    t.heavy,
                    r.banks,
                    Work {
                        proposals: chains * t.steps,
                        accepted: r.accepted,
                        extra_solves: r.extra_solves,
                        search_calls: r.calls,
                        ..Work::default()
                    },
                ));
            }
            std::thread::scope(|scope| -> Result<Vec<_>> {
                let width = pending.len().div_ceil(grid_threads);
                let mut chunks = Vec::new();
                let mut jobs = pending.into_iter();
                while jobs.len() > 0 {
                    let group = jobs.by_ref().take(width).collect::<Vec<_>>();
                    chunks.push(std::thread::Builder::new().spawn_scoped(scope, move || {
                        group
                            .into_iter()
                            .map(|(make, h, banks, work)| {
                                finish_resident(&make(), h, &banks, work).map(Some)
                            })
                            .collect::<std::result::Result<Vec<_>, _>>()
                    })?);
                }
                let mut finished = Vec::new();
                for job in chunks {
                    finished.extend(job.join().map_err(|_| "CPU refinement worker failed")??);
                }
                Ok(finished)
            })?
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        return Err("CUDA unavailable".into());
    } else {
        models.iter().map(|_| None).collect()
    };
    let mut failures = 0;
    for (i, (model, result)) in models.into_iter().zip(results).enumerate() {
        options.seed = task_seed(i);
        if paths.len() > 1 || seed_count > 1 {
            println!("task={i} fixture={:?}", paths[fixture(i)]);
        }
        if let Err(e) = probe(model, &inputs[fixture(i)].1, &options, result) {
            if paths.len() == 1 && seed_count == 1 {
                return Err(e);
            }
            eprintln!("task={i} error={e}");
            failures += 1;
        }
    }
    if dock_only {
        eprintln!(
            "timing setup_s={} dock_and_output_s={}",
            ready.duration_since(start).as_secs_f64(),
            ready.elapsed().as_secs_f64()
        );
    }
    if failures > 0 {
        return Err(format!("{failures} failed fixtures").into());
    }
    Ok(())
}

// Strict CPU search consumes a depth-first torsion vector. At each frame
// sibling branches follow their attachment atom in source order. A stable
// tie keeps multiple branches on one atom in their original declaration order.
fn strict_joints(k: &fd_core::MolecularKinematics) -> Vec<fd_core::TorsionJoint> {
    let mut owner = vec![0; k.reference_coords().len()];
    let mut children = vec![Vec::new(); k.joints().len() + 1];
    for (i, joint) in k.joints().iter().enumerate() {
        children[owner[joint.parent_atom]].push(i);
        for &atom in &joint.moving_atoms {
            owner[atom] = i + 1;
        }
    }
    for group in &mut children {
        group.sort_by_key(|&i| k.joints()[i].parent_atom);
    }
    let mut stack: Vec<_> = children[0].iter().copied().rev().collect();
    let mut ordered = Vec::with_capacity(k.joints().len());
    while let Some(i) = stack.pop() {
        ordered.push(k.joints()[i].clone());
        stack.extend(children[i + 1].iter().copied().rev());
    }
    ordered
}

#[test]
fn strict_branch_order_moves_entire_subtrees_and_keeps_sibling_ties() {
    use fd_core::{MolecularKinematics, TorsionJoint};
    let joint = |parent_atom, child_atom, moving_atoms| TorsionJoint {
        parent_atom,
        child_atom,
        moving_atoms,
    };
    let xyz = (0..8).map(|i| Vec3::new(i as f64, 0., 0.)).collect();
    let k = MolecularKinematics::new(
        xyz,
        Vec3::ZERO,
        vec![
            joint(1, 2, vec![2, 3, 4]),
            joint(3, 4, vec![4]),
            joint(0, 5, vec![5, 6]),
            joint(5, 6, vec![6]),
            joint(0, 7, vec![7]),
        ],
    )
    .unwrap();
    let ordered = strict_joints(&k);
    assert_eq!(
        ordered.iter().map(|j| j.child_atom).collect::<Vec<_>>(),
        [5, 6, 7, 2, 4]
    );
    assert_eq!(k.joints()[0].child_atom, 2);
}

fn load_fixture(
    path: &std::path::Path,
) -> Result<(fd_scoring::MolecularSystem, fd_chem::PreparedMolecule)> {
    let receptor = load_prepared_molecule(&path.join("receptor.fdmol"))?;
    let ligand = load_prepared_molecule(&path.join("ligand.fdmol"))?;
    let text = fs::read_to_string(path.join("box.json"))?;
    let center = fixture_json::json_vec3(&text, "center")?;
    let size = fixture_json::json_vec3(&text, "size")?;
    let span = |v: f64| (v / SPACING).ceil() * SPACING;
    let bounds = SearchBox::new(center, Vec3::new(span(size.x), span(size.y), span(size.z)))?;
    let profile = ScoringProfileId::Vina;
    let mut sys = build_molecular_system_with_profile(
        &receptor,
        &ligand,
        bounds,
        VinaPairScorer::for_profile(profile),
        profile,
    )?;
    // Vina parse_pdbqt.cpp uses the first ROOT atom, unlike the FD centroid.
    let xyz = sys.kinematics.reference_coords();
    let first = *ligand
        .root_atom_indices
        .first()
        .ok_or("missing ROOT atom")?;
    sys.kinematics = fd_core::MolecularKinematics::new(
        xyz.to_vec(),
        xyz[first],
        sys.kinematics.joints().to_vec(),
    )?;
    Ok((sys, ligand))
}

fn heavy_atoms(ligand: &fd_chem::PreparedMolecule) -> Vec<usize> {
    ligand
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(i, a)| (a.element != Element::H).then_some(i))
        .collect()
}
struct Options {
    cpu_workers: usize,
    device: Option<(i32, bool)>,
    chains: Option<usize>,
    steps: Option<usize>,
    seed: u64,
    trace: bool,
    dock_only: bool,
}
fn probe(
    mut model: Reference<'_>,
    ligand: &fd_chem::PreparedMolecule,
    options: &Options,
    resident: Option<(Vec<fd_optim::vina127::Minimum>, fd_optim::vina127::Work)>,
) -> Result<()> {
    let Options {
        cpu_workers,
        device,
        chains,
        steps,
        seed,
        trace,
        dock_only,
    } = *options;
    let pivot = model.system().kinematics.pivot_ref();
    let p = Pose::identity(model.system().kinematics.joints().len());
    let vina_finalize = model.vina_finalization();
    let affinity = |e: &fd_scoring::vina127::Evaluation, mode, evaluation_mode| {
        fd_scoring::report_score(
            &fd_scoring::EnergyBreakdown {
                // Upstream non_cache::eval includes wall energy in the
                // receptor term. Do not change generic FD reporting semantics.
                intermolecular: if vina_finalize && matches!(mode, ReportingMode::Docking { .. }) {
                    e.inter + e.penalty
                } else {
                    e.inter
                },
                intramolecular: e.intra,
                box_penalty: e.penalty,
                constraint_penalty: 0.,
                search_objective: e.total(),
                evaluation_mode,
            },
            mode,
            fd_scoring::TorsionAccounting {
                vina_effective_torsions: ligand.vina_effective_torsions,
                active_torsion_count: ligand.active_torsion_count,
                reported_torsdof: ligand.reported_torsdof,
            },
            fd_scoring::reporting::VINA_ROTATIONAL_WEIGHT,
        )
        .map(|score| score.reported_score)
    };
    use fd_scoring::{EvaluationMode, ReportingMode};
    if let Some((device, false)) = device {
        let mut probes = Vec::new();
        for i in 0..16 {
            let mut q = p.clone();
            let d = f64::from(i) - 7.5;
            q.translation = Vec3::new(0.02341 * d, 0.01923 * d, -0.01607 * d);
            probes.push(q);
        }
        model = check_cuda(model, &probes, device)?;
    }
    // A randomized dock need not start inside the pocket. Score and
    // optimize are separate diagnostics, not prerequisites for MC.
    if !dock_only {
        for stage in [Stage::DirectScore, Stage::MapScore] {
            let e = model.evaluate(&p, stage)?;
            if e.penalty != 0. {
                return Err("score probe outside grid".into());
            }
            println!(
                "{stage:?} inter={:.8} intra={:.8} penalty={} affinity={:.8}",
                e.inter,
                e.intra,
                e.penalty,
                affinity(
                    &e,
                    ReportingMode::ScoreOnly,
                    if matches!(stage, Stage::MapScore) {
                        EvaluationMode::Grid
                    } else {
                        EvaluationMode::Direct
                    }
                )?
            );
        }
        let (opt, calls) = fd_optim::vina127::optimize(&model, p)?;
        println!(
            "Optimize inter={:.8} intra={:.8} affinity={:.8} map_calls={calls}",
            opt.eval.inter,
            opt.eval.intra,
            affinity(&opt.eval, ReportingMode::ScoreOnly, EvaluationMode::Direct)?
        );
    }
    if let Some(chains) = chains {
        let (m, w) = if let Some(result) = resident {
            result
        } else if cpu_workers > 1 {
            println!("cpu_workers={cpu_workers}");
            fd_optim::vina127::search_parallel(
                &model,
                &heavy_atoms(ligand),
                seed,
                chains,
                steps,
                cpu_workers,
            )?
        } else {
            if matches!(device, Some((_, true))) {
                return Err("missing resident result".into());
            }
            let heavy = heavy_atoms(ligand);
            fd_optim::vina127::search_observed(
                &model,
                &heavy,
                seed,
                chains,
                steps,
                |stage, chain, calls, pose, e| {
                    if trace {
                        let t = pose.translation + pivot;
                        let [w, x, y, z] = pose.orientation.as_array();
                        let torsions = pose
                            .torsions
                            .iter()
                            .map(|t| t.to_string())
                            .collect::<Vec<_>>()
                            .join(" ");
                        eprintln!(
                        "{stage} {calls} {e} {} {} {} {w} {x} {y} {z} {torsions} # chain={chain}",
                        t.x, t.y, t.z
                    );
                    }
                },
            )?
        };
        let backend = match device {
            Some((_, true)) => "cuda_resident_mc_host_refine",
            Some((_, false)) => "cuda_map_host_mc",
            None => "cpu_mc",
        };
        println!("{backend} rng=mt19937-boost182-gcc-v1 seed={seed} chains={chains} probe_steps={steps:?} {w:?}");
        let rejected = m.iter().filter(|v| v.eval.penalty > 0.).count();
        if vina_finalize {
            println!("finalization=vina127 margin=0.0001 slope=1000000 energy_range=100 outside={rejected} total={} best_penalty={}",m.len(),m[0].eval.penalty);
        } else if rejected > 0 {
            eprintln!(
                "refinement_failed outside={rejected} total={} best_penalty={} max_penalty={}",
                m.len(),
                m[0].eval.penalty,
                m.iter().map(|v| v.eval.penalty).fold(0., f64::max)
            );
            return Err("refinement left pose outside grid".into());
        }
        let mut best = None;
        for (i, v) in m.iter().enumerate() {
            let e = &v.eval;
            let score = affinity(
                e,
                ReportingMode::Docking {
                    best_pose_intra_energy: m[0].eval.intra,
                },
                EvaluationMode::Direct,
            )?;
            let first = *best.get_or_insert(score);
            // Match the wheel comparator's get_poses(n_poses=9, energy_range=100).
            // Account for every suppressed pose rather than silently dropping it.
            if vina_finalize && score > first + 100. {
                println!(
                    "outside_energy_range={} affinity={score:.8} penalty={}",
                    i + 1,
                    e.penalty
                );
                continue;
            }
            println!(
                "rank={} affinity={:.8} penalty={} coords={:?}",
                i + 1,
                score,
                e.penalty,
                e.coords.iter().map(|p| [p.x, p.y, p.z]).collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires NVIDIA GPU and libcuda"]
    fn live_resident_reference_chain() -> Result<()> {
        use fd_optim::vina127::{finish_resident, resident_starts, search_observed, Work};
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let (sys, ligand) = load_fixture(&path)?;
        let m = Reference::new(&sys)?;
        let heavy: Vec<_> = ligand
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (a.element != Element::H).then_some(i))
            .collect();
        let session = fd_cuda::CudaSession::new(0)?;
        let starts = resident_starts(&m, 42, 8)?;
        let wide = resident_starts(&m, 42, 1024)?;
        assert_eq!(&wide[..starts.len()], &starts);
        assert!(resident_starts(&m, 42, 1025).is_err());
        let one = fd_cuda::vina127::search(&session, &m, &heavy, &wide, 1)?;
        assert_eq!(one.banks.len(), 1024);
        let tail = fd_cuda::vina127::search(&session, &m, &heavy, &wide[1023..], 1)?;
        assert_eq!(one.banks[1023], tail.banks[0]);
        finish_resident(&m, &heavy, &one.banks, Work::default())?;
        let run = |n| fd_cuda::vina127::search(&session, &m, &heavy, &starts, n);
        assert!(run(0).is_err());
        assert!(fd_cuda::vina127::search(&session, &m, &[], &starts, 1).is_err());
        let mut broken = starts.clone();
        broken[0].1 = [0; 624];
        assert!(fd_cuda::vina127::search(&session, &m, &heavy, &broken, 1).is_err());
        let mut trials = Vec::new();
        search_observed(&m, &heavy, 42, 8, Some(1), |stage, _, _, p, _| {
            if stage == "trial" {
                trials.push(p.clone());
            }
        })?;
        let r = run(1)?;
        assert_eq!(
            (r.accepted, r.extra_solves, r.banks.len(), r.trials.len()),
            (8, 8, 8, 8)
        );
        for (cpu, gpu) in trials.iter().zip(&r.trials) {
            assert!(Pose::tangent_displacement(cpu, gpu)?
                .iter()
                .all(|x| x.abs() < 1e-12));
        }
        let mut r = run(128)?;
        let replay = run(128)?;
        assert_eq!(r.calls, replay.calls);
        assert_eq!(r.banks, replay.banks);
        use fd_cuda::vina127::{search_with_archive, ArchivePolicy, Mapping, Task};
        let task = Task {
            model: &m,
            heavy: &heavy,
            starts: &starts,
            steps: 128,
        };
        let best = search_with_archive(
            &session,
            &[task],
            false,
            Mapping::Warp,
            ArchivePolicy::BestOnly,
        )?
        .remove(0);
        assert_eq!(best.trials, r.trials);
        assert!(best.extra_solves < r.extra_solves);
        assert!(best.banks.iter().all(|b| b.len() == 1));
        finish_resident(&m, &heavy, &best.banks, Work::default())?;
        let (poses, _) = finish_resident(&m, &heavy, &r.banks, Work::default())?;
        assert!(!poses.is_empty());
        r.banks[0][0].1 -= 1.;
        assert!(finish_resident(&m, &heavy, &r.banks, Work::default()).is_err());
        Ok(())
    }
    #[test]
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[ignore = "requires NVIDIA GPU and libcuda"]
    fn live_warp_batch_preserves_chain_identity() -> Result<()> {
        use fd_cuda::vina127::{
            search_batch, search_batch_mapped, search_with_archive, ArchivePolicy, Mapping, Task,
        };
        use fd_optim::vina127::resident_starts;
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes");
        let (a, l) = load_fixture(&root.join("3ptb"))?;
        let (b, r) = load_fixture(&root.join("1stp"))?;
        // Exercise the second private archive row in lanes owning two atoms.
        let (c, flex) = load_fixture(&root.join("1hsg"))?;
        let ha = heavy_atoms(&l);
        let hb = heavy_atoms(&r);
        let hc = heavy_atoms(&flex);
        assert!(hc.iter().any(|&i| i >= 32));
        let session = fd_cuda::CudaSession::new(0)?;
        for mixed in [false, true] {
            let mut ma = Reference::new(&a)?;
            let mut mb = Reference::new(&b)?;
            let mut mc = Reference::new(&c)?;
            if mixed {
                ma = ma.with_f32_maps()?;
                mb = mb.with_f32_maps()?;
                mc = mc.with_f32_maps()?;
            }
            let sc = resident_starts(&mc, 42, 1)?;
            let sa = resident_starts(&ma, 7, 3)?;
            let sb = resident_starts(&mb, 42, 2)?;
            let other = resident_starts(&ma, 8, 2)?;
            let shared = ma.cpu_worker()?();
            let tasks = [
                Task {
                    model: &mb,
                    heavy: &hb,
                    steps: 7,
                    starts: &sb,
                },
                Task {
                    model: &ma,
                    heavy: &ha,
                    steps: 11,
                    starts: &sa,
                },
                Task {
                    model: &shared,
                    heavy: &ha,
                    steps: 11,
                    starts: &other,
                },
                Task {
                    model: &mc,
                    heavy: &hc,
                    steps: 8,
                    starts: &sc,
                },
            ];
            if !mixed {
                assert!(search_batch(&session, &tasks, true).is_err());
            }
            let batch = search_batch(&session, &tasks, mixed)?;
            assert_eq!(batch.len(), tasks.len());
            assert_ne!(batch[1].trials[0], batch[2].trials[0]);
            for mode in [
                Mapping::Warp,
                Mapping::Pairs,
                Mapping::Trials,
                Mapping::Combined,
            ] {
                mode.preload(&session)?;
                let compact =
                    search_with_archive(&session, &tasks, mixed, mode, ArchivePolicy::BestOnly)?;
                assert_eq!(compact.len(), tasks.len());
                for ((task, r), reference) in tasks.iter().zip(compact).zip(&batch) {
                    assert_eq!(r.trials, reference.trials);
                    assert!(r.banks.iter().all(|bank| bank.len() == 1));
                    fd_optim::vina127::finish_resident(
                        task.model,
                        task.heavy,
                        &r.banks,
                        Default::default(),
                    )?;
                }
                let mapped = search_batch_mapped(&session, &tasks, mixed, mode)?;
                for ((task, r), reference) in tasks.iter().zip(mapped).zip(&batch) {
                    let solo =
                        search_batch_mapped(&session, std::slice::from_ref(task), mixed, mode)?
                            .remove(0);
                    assert_eq!(r.banks, solo.banks);
                    assert_eq!(r.trials, reference.trials);
                    assert_eq!(
                        (r.calls, r.accepted, r.extra_solves, r.speculative, r.unused),
                        (
                            solo.calls,
                            solo.accepted,
                            solo.extra_solves,
                            solo.speculative,
                            solo.unused
                        )
                    );
                    assert_eq!(mode.speculative(), r.speculative > 0);
                    if mode == Mapping::Trials {
                        assert!(r.unused > 0 && r.unused < r.speculative);
                        assert_eq!(r.calls - r.unused, reference.calls);
                        assert_eq!(r.banks, reference.banks);
                    }
                    fd_optim::vina127::finish_resident(
                        task.model,
                        task.heavy,
                        &r.banks,
                        Default::default(),
                    )?;
                }
            }
        }
        Ok(())
    }
    #[test]
    fn randomized_dock_does_not_require_an_in_box_input_conformer() -> Result<()> {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let (mut sys, ligand) = load_fixture(&path)?;
        let k = &sys.kinematics;
        let shift = Vec3::new(100., 0., 0.);
        sys.kinematics = fd_core::MolecularKinematics::new(
            k.reference_coords().iter().map(|&v| v + shift).collect(),
            k.pivot_ref() + shift,
            k.joints().to_vec(),
        )?;
        let model = Reference::new(&sys)?;
        let mut options = Options {
            cpu_workers: 1,
            device: None,
            chains: Some(2),
            steps: Some(4),
            seed: 42,
            trace: false,
            dock_only: false,
        };
        let diagnostic = probe(model.cpu_worker()?(), &ligand, &options, None).unwrap_err();
        assert_eq!(diagnostic.to_string(), "score probe outside grid");
        options.dock_only = true;
        probe(model, &ligand, &options, None)
    }
    #[test]
    fn penalized_tail_is_only_publishable_in_vina_finalization() -> Result<()> {
        use fd_optim::vina127::{Minimum, Work};
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let (sys, ligand) = load_fixture(&path)?;
        let model = Reference::new(&sys)?;
        let pose = Pose::identity(sys.kinematics.joints().len());
        let best = Minimum {
            eval: model.evaluate(&pose, Stage::DirectScore)?,
            pose,
        };
        let mut tail = best.clone();
        tail.pose.translation.x = 100.;
        tail.eval = model.evaluate(&tail.pose, Stage::DirectScore)?;
        assert!(tail.eval.penalty > 100. && best.eval.penalty == 0.);
        let options = Options {
            cpu_workers: 1,
            device: None,
            chains: Some(1),
            steps: Some(1),
            seed: 42,
            trace: false,
            dock_only: true,
        };
        let results = || Some((vec![best.clone(), tail.clone()], Work::default()));
        let err = probe(model.cpu_worker()?(), &ligand, &options, results()).unwrap_err();
        assert_eq!(err.to_string(), "refinement left pose outside grid");
        let worker = model.with_vina_finalization().cpu_worker()?();
        assert!(worker.vina_finalization());
        probe(worker, &ligand, &options, results())
    }
    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
    fn cpp_search_matches_upstream_grid_and_chain_prefix() -> Result<()> {
        // GCC 13.3 / Vina 1.2.7: cache::populate f64 values by XS, z, y, x;
        // last cumulative call count after 16 proposals, seed 42, CPU=1.
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let (sys, ligand) = load_fixture(&path)?;
        let m = Reference::with_cpp_search(&sys, 2)?.with_vina_finalization();
        let heavy = heavy_atoms(&ligand);
        let grid = m.map_values();
        let n = 55usize.pow(3);
        let mut bytes = Vec::with_capacity(4 * n * 8);
        for ch in [0, 1, 3, 5] {
            for x in &grid[ch * n..(ch + 1) * n] {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        assert_eq!(
            fd_core::sha256::sha256_hex(&bytes),
            "f42081a55afdc295d764705bc76153698b3eb5fae6d14e80f0bfc8431b3a0c2d"
        );
        let mut calls = [0; 8];
        let (a, wa) = fd_optim::vina127::search_observed(
            &m,
            &heavy,
            42,
            8,
            Some(16),
            |_, chain, c, _, _| calls[chain] = c,
        )?;
        assert_eq!(calls, [1006, 689, 887, 1335, 840, 900, 1144, 1111]);
        let (b, wb) = fd_optim::vina127::search_parallel(&m, &heavy, 42, 8, Some(16), 2)?;
        assert_eq!(wa, wb);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.pose, y.pose);
            assert_eq!(x.eval.total(), y.eval.total());
            let replay = m.evaluate(&x.pose, Stage::DirectScore)?;
            assert!(x
                .eval
                .coords
                .iter()
                .zip(replay.coords)
                .all(|(p, q)| (*p - q).norm() < 1e-12));
        }
        Ok(())
    }
    #[test]
    fn upstream_3ptb_and_deterministic_probe() -> Result<()> {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let (sys, ligand) = load_fixture(&path)?;
        let model = Reference::new(&sys)?;
        assert!(Reference::with_grid_threads(&sys, 0).is_err());
        assert_eq!(
            model.map_values(),
            Reference::with_grid_threads(&sys, 3)?.map_values()
        );
        let p = Pose::identity(sys.kinematics.joints().len());
        for (stage, expected) in [(Stage::DirectScore, -6.145), (Stage::MapScore, -5.826)] {
            let e = model.evaluate(&p, stage)?;
            assert!((e.inter - expected).abs() <= 0.0005);
            assert!((e.intra + 0.043).abs() <= 0.0005);
        }
        let mut far = p.clone();
        far.translation = Vec3::new(1e20, -1e20, 1e20);
        let wall = model.evaluate(&far, Stage::Hunt)?;
        assert!(wall.penalty > 1e25 && wall.total().is_finite());
        assert_eq!(wall.intra, model.evaluate(&p, Stage::Hunt)?.intra);
        assert!(wall.search_derivative.iter().all(|x| x.is_finite()));
        let (opt, calls) = fd_optim::vina127::optimize(&model, p.clone())?;
        assert!(calls > 1);
        assert!((opt.eval.inter + 6.180).abs() <= 0.0005);
        let heavy: Vec<_> = ligand
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (a.element != Element::H).then_some(i))
            .collect();
        let run = || fd_optim::vina127::search(&model, &heavy, 42, 2, Some(4));
        let (a, w) = run()?;
        let (b, v) = run()?;
        assert_eq!(w.proposals, 8);
        assert!(w.extra_solves >= 2 && w.refinement_calls > 0);
        assert_eq!(w.search_calls, v.search_calls);
        assert_eq!(w.score_calls, a.len());
        assert_eq!(a[0].eval.coords, b[0].eval.coords);
        let (parallel, effort) =
            fd_optim::vina127::search_parallel(&model, &heavy, 42, 2, Some(4), 2)?;
        assert_eq!(effort, w);
        assert_eq!(a.len(), parallel.len());
        for (x, y) in a.iter().zip(parallel) {
            assert_eq!(x.pose, y.pose);
            assert_eq!(x.eval.total(), y.eval.total());
        }
        let mut reuse = wall;
        assert!(model
            .evaluate_into(&p, Stage::Refine { slope: 0. }, &mut reuse)
            .is_err());
        for stage in [Stage::RawMap, Stage::Save, Stage::DirectScore, Stage::Hunt] {
            let fresh = model.evaluate(&p, stage)?;
            model.evaluate_into(&p, stage, &mut reuse)?;
            assert_eq!(fresh.total(), reuse.total());
            assert_eq!(fresh.coords, reuse.coords);
            assert_eq!(fresh.search_derivative, reuse.search_derivative);
            assert_eq!(fresh.atom_forces, reuse.atom_forces);
        }
        let audit = Reference::new(&sys)?.with_cpp_order()?;
        let mut hunt = None;
        fd_optim::vina127::search_observed(
            &audit,
            &heavy,
            42,
            1,
            Some(4),
            |stage, _, calls, pose, e| {
                if stage == "hunt" && hunt.is_none() {
                    hunt = Some((calls, pose.translation + sys.kinematics.pivot_ref(), e));
                }
            },
        )?;
        // GCC 13.3, Boost 1.82, upstream 1.2.7 instrumented monte_carlo.cpp.
        let (calls, origin, e) = hunt.unwrap();
        assert_eq!(calls, 36);
        assert!(
            (origin - Vec3::new(-4.3030082349723315, 13.514597724273347, 22.637525235223993))
                .norm()
                < 1e-5
        );
        assert!((e - 54.73157419941198).abs() < 1e-6);
        let invalid = model.with_map_sampler(|_| Ok(Vec::new()));
        assert!(invalid.cpu_worker().is_err());
        assert!(invalid.evaluate(&p, Stage::Hunt).is_err());
        assert!(invalid.evaluate(&p, Stage::DirectScore).is_ok());
        Ok(())
    }
}
