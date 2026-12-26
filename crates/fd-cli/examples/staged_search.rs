//! cargo run --release --locked --offline -p fd-cli --example staged_search -- --fixture 3ptb --device 0
//! Analytic Vina-form self-redocking. Energies in kcal/mol, distances in Å.
//! Rank by direct objective. Report relative to the best mode's intra energy.
//! Work counts are evaluator calls (CPU chart rejections do not enter the evaluator).
//! IDs through `starts` are one-based Halton indices; higher IDs are extra seeds.
//! Compare to the prepared crystal coordinates
//! in input heavy-atom order without alignment or symmetry correction.
#![forbid(unsafe_code)]

use fd_chem::{build_molecular_system, load_prepared_molecule, PreparedMolecule};
use fd_cli::cpu_runtime::{
    heavy_atom_indices, shift_pose_to_kinematics, CpuDirectEvaluator, CpuGridEvaluator,
    FEASIBILITY_BOX_TOLERANCE_ANGSTROM,
};
use fd_cli::cuda_runtime::{
    build_cuda_grid, build_cuda_ligand_desc, build_cuda_steric_grid, cuda_opt_options,
    cuda_opt_outcome, cuda_opt_start, score_grid_poses, solve_cuda_batch,
};
use fd_core::{Pose, Vec3};
use fd_cuda::{CudaSession, FdPoseEnergyGradOutF32, GridKernelMapping};
use fd_cuda::{FirstOrder, GpuStericEpoch};
use fd_optim::illumination::{self, Method};
use fd_optim::mc_search::OptimizerVariant;
use fd_optim::mc_search::{
    optimize_pose_local, LocalOptConfig, PoseEnergy, PoseSearchEvaluator, SearchBoxBounds,
};
use fd_optim::rmsd::{
    cluster_top_k, direct_rmsd, validate_pose_geometry, ClusteringConfig, DiversePoseCandidate,
    GeometryCheckConfig,
};
use fd_optim::stratified_init::HaltonPoseSampler;
use fd_scoring::{
    profile_for, report_score, EvaluationMode, MolecularSystem, ReceptorGrid, ReportingMode,
    ScoringProfileId, SearchBox, TorsionAccounting, VinaPairScorer,
};
use std::path::Path;
use std::time::Instant;

#[path = "common/fixture_json.rs"]
mod fixture_json;
#[path = "common/redeploy.rs"]
mod redeploy;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const PROFILE: ScoringProfileId = ScoringProfileId::Vina;
const HELP: &str = "staged_search --replay-pool CASE_DIR (CPU FP64; stdin: serial x y z ... per pose)
  staged_search --redeploy CASE_DIR SEED (ordered CUDA, visible device 0)
  staged_search --audit-bfgs CASE_DIR (paired CPU FP64 grid checkpoints)
  staged_search --audit-precondition opt00|opt01 (paired CPU FP64 Vina grid, four public fixtures)
    CSV on stdout. 64 scrambled Halton starts per fixture, seed 42, independent
    solves at 32/64/96/128 evaluation caps and 128 iterations. Solve time includes
    metric construction and excludes grid setup, initial reference scoring and RMSD.
  staged_search [--fixture 3ptb|1stp|1hsg|10gs] [--device 0] [--seed 42]
  [--starts 4096] [--keep 128] [--refine 16] [--separation 1.5]
  [--gpu-evals 128] [--cpu-evals 64] [--solver opt00|fire|fire-rms|bb1|bb1-rms]
  [--final-solver opt00|opt03] [--selector distance|gpu-cells] [--global off|map|de|combined] [--re8] [--features]
CUDA ordinal is relative to visible devices. Separation in Å applies to start pivots,
then to direct heavy-atom RMSD. TSV modes on stdout, work and settings on stderr.";

fn fixture(name: &str) -> Result<(MolecularSystem, PreparedMolecule, PreparedMolecule)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes")
        .join(name);
    load_case(&dir)
}

fn load_case(dir: &Path) -> Result<(MolecularSystem, PreparedMolecule, PreparedMolecule)> {
    let receptor = load_prepared_molecule(&dir.join("receptor.fdmol"))?;
    let ligand = load_prepared_molecule(&dir.join("ligand.fdmol"))?;
    let text = std::fs::read_to_string(dir.join("box.json"))?;
    let b = SearchBox::new(
        fixture_json::json_vec3(&text, "center")?,
        fixture_json::json_vec3(&text, "size")?,
    )?;
    Ok((
        build_molecular_system(&receptor, &ligand, b, VinaPairScorer::default())?,
        ligand,
        receptor,
    ))
}

// Keep the best start in each neighborhood, irrespective of orientation and torsions.
fn validate_scores(n: usize, scores: &[FdPoseEnergyGradOutF32]) -> Result<()> {
    if n != scores.len() {
        return Err("incomplete CUDA screen".into());
    }
    for (i, s) in scores.iter().enumerate() {
        let terms = [
            s.total_energy,
            s.inter_energy,
            s.intra_energy,
            s.box_penalty,
        ];
        if s.status != 0 || !terms.into_iter().all(f32::is_finite) {
            return Err(format!(
                "invalid CUDA screen at start {}, status {}",
                i + 1,
                s.status
            )
            .into());
        }
    }
    Ok(())
}
fn select(
    starts: &[Pose],
    scores: &[FdPoseEnergyGradOutF32],
    keep: usize,
    separation: f64,
) -> Result<Vec<usize>> {
    validate_scores(starts.len(), scores)?;
    let mut order: Vec<_> = (0..starts.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_energy.total_cmp(&scores[b].total_energy));
    let mut selected: Vec<usize> = Vec::new();
    for i in order {
        if selected.len() == keep {
            break;
        }
        if selected
            .iter()
            .all(|&j| (starts[i].translation - starts[j].translation).norm() >= separation)
        {
            selected.push(i);
        }
    }
    Ok(selected)
}

#[derive(Clone)]
struct Candidate {
    slot: usize,
    pose: Pose,
    heavy: Vec<Vec3>,
    grid_objective: f64,
    energy: PoseEnergy,
}

impl DiversePoseCandidate for Candidate {
    fn sort_energy(&self) -> f64 {
        self.energy.search_objective
    }
    fn heavy_coords(&self) -> &[Vec3] {
        &self.heavy
    }
    fn tie_break_key(&self) -> (usize, usize, u64) {
        (self.slot, 0, 0)
    }
}

fn local_config(cap: usize) -> LocalOptConfig {
    LocalOptConfig {
        max_evaluations: cap,
        max_iterations: cap,
        ..Default::default()
    }
}

fn heavy_coords(coords: &[Vec3], heavy: &[usize]) -> Vec<Vec3> {
    heavy.iter().map(|&i| coords[i]).collect()
}

fn refine_direct(
    system: &MolecularSystem,
    ligand: &PreparedMolecule,
    heavy: &[usize],
    candidates: Vec<Candidate>,
    cap: usize,
    variant: OptimizerVariant,
) -> Result<Vec<Candidate>> {
    let start = Instant::now();
    let direct = CpuDirectEvaluator::new(system, heavy);
    let config = LocalOptConfig {
        variant,
        ..local_config(cap)
    };
    let bonds: Vec<_> = ligand.bonds.iter().map(|b| (b.atom_a, b.atom_b)).collect();
    let geometry = GeometryCheckConfig {
        box_feasibility_tolerance: FEASIBILITY_BOX_TOLERANCE_ANGSTROM,
        ..Default::default()
    };
    let b = system.search_box;
    let mut valid = Vec::new();
    let mut rescored = 0;
    let attempts = candidates.len();
    for mut c in candidates {
        let result = optimize_pose_local(&direct, &c.pose, &config, cap)?;
        if !result.termination.is_eligible() || !result.energy.is_finite() {
            continue;
        }
        let checked = direct.evaluate_pose(&result.pose)?;
        rescored += 1;
        if !checked.energy.is_finite()
            || !validate_pose_geometry(
                Some(&result.pose),
                &checked.atom_coords,
                Some(system.kinematics.reference_coords()),
                &bonds,
                Some((b.center, b.size)),
                &geometry,
            )?
            .valid
        {
            continue;
        }
        c.pose = result.pose;
        c.energy = checked.energy;
        c.heavy = heavy_coords(&checked.atom_coords, heavy);
        valid.push(c);
    }
    eprintln!(
        "cpu_fp64_solves={attempts} cpu_opt_evals={} final_rescores={rescored} valid={} refine_ms={:.3}",
        direct.observed_evaluations.get() - rescored,
        valid.len(), start.elapsed().as_secs_f64()*1000.
    );
    Ok(valid)
}

fn report_features(
    receptor: &PreparedMolecule,
    system: &MolecularSystem,
    ligand: &PreparedMolecule,
    modes: &[Candidate],
) -> Result<()> {
    use fd_scoring::ferrumscore::{self, AtomKind, GraphBond, PreparedSites};
    fn graph(m: &PreparedMolecule) -> Result<(Vec<AtomKind>, Vec<GraphBond>)> {
        let kinds = m
            .atoms
            .iter()
            .map(|a| {
                Ok(match a.raw.ad_type {
                    fd_chem::AdAtomType::HD => AtomKind::PolarHydrogen,
                    fd_chem::AdAtomType::H => AtomKind::OtherHydrogen,
                    _ => AtomKind::Heavy(a.xs_type.ok_or("missing XS type")?.scorer_site_type()),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((
            kinds,
            m.bonds
                .iter()
                .map(|b| GraphBond {
                    atoms: [b.atom_a, b.atom_b],
                    aromatic: b.aromatic,
                })
                .collect(),
        ))
    }
    let rc: Vec<_> = receptor
        .atoms
        .iter()
        .map(|a| a.raw.position_angstrom)
        .collect();
    let (rk, rb) = graph(receptor)?;
    let (lk, lb) = graph(ligand)?;
    let r = PreparedSites {
        coords: &rc,
        kinds: &rk,
        bonds: &rb,
        aromatic_rings: None,
        localized_cations: None,
    };
    let mut coords = vec![Vec3::ZERO; lk.len()];
    for (rank, c) in modes.iter().enumerate() {
        system
            .kinematics
            .apply_pose(&shift_pose_to_kinematics(system, &c.pose), &mut coords)?;
        let l = PreparedSites {
            coords: &coords,
            kinds: &lk,
            bonds: &lb,
            aromatic_rings: None,
            localized_cations: None,
        };
        let f = ferrumscore::evaluate(&r, &l, c.energy.breakdown(EvaluationMode::Direct));
        eprintln!(
            "{} rank={} result={f:?}",
            ferrumscore::FEATURE_SCHEMA,
            rank + 1
        );
    }
    Ok(())
}

fn read_coordinates(ligand: &mut PreparedMolecule, line: &str) -> Result<()> {
    let mut values = line.split_whitespace();
    for atom in &mut ligand.atoms {
        if values.next().ok_or("missing serial")?.parse::<u32>()? != atom.raw.serial {
            return Err("prepared serial mismatch".into());
        }
        let mut next = || -> Result<f64> {
            let x = values.next().ok_or("missing coordinate")?.parse::<f64>()?;
            if !x.is_finite() {
                return Err("nonfinite coordinate".into());
            }
            Ok(x)
        };
        atom.raw.position_angstrom = Vec3::new(next()?, next()?, next()?);
    }
    if values.next().is_some() {
        return Err("extra atoms".into());
    }
    Ok(())
}

// Replay exported poses without inferring torsions from rounded PDBQT coordinates.
// Each line is a new local chart, in prepared atom order (serial x y z ...).
fn replay_pool(dir: &Path) -> Result<()> {
    use std::io::BufRead;
    let receptor = load_prepared_molecule(&dir.join("receptor.fdmol"))?;
    let mut ligand = load_prepared_molecule(&dir.join("ligand.fdmol"))?;
    let text = std::fs::read_to_string(dir.join("box.json"))?;
    let b = SearchBox::new(
        fixture_json::json_vec3(&text, "center")?,
        fixture_json::json_vec3(&text, "size")?,
    )?;
    let heavy = heavy_atom_indices(&ligand);
    let mut system = build_molecular_system(&receptor, &ligand, b, VinaPairScorer::default())?;
    for (slot, line) in std::io::stdin().lock().lines().enumerate() {
        let line = line?;
        read_coordinates(&mut ligand, &line)?;
        system.kinematics = ligand.to_kinematics()?;
        let pose = Pose {
            translation: system.kinematics.pivot_ref(),
            ..Pose::identity(ligand.active_torsion_count)
        };
        let direct = CpuDirectEvaluator::new(&system, &heavy);
        let start = direct.evaluate_pose(&pose)?;
        if !start.energy.is_finite() {
            return Err("invalid objective".into());
        }
        let candidate = Candidate {
            slot,
            pose,
            heavy: heavy_coords(&start.atom_coords, &heavy),
            grid_objective: 0.,
            energy: start.energy,
        };
        for (phase, c) in std::iter::once(("direct", candidate.clone())).chain(
            refine_direct(
                &system,
                &ligand,
                &heavy,
                vec![candidate],
                64,
                OptimizerVariant::Opt00Bfgs,
            )?
            .into_iter()
            .map(|c| ("refined", c)),
        ) {
            print!("{slot} {phase} {}", c.energy.search_objective);
            for (&index, xyz) in heavy.iter().zip(c.heavy) {
                print!(
                    " {} {} {} {}",
                    ligand.atoms[index].raw.serial, xyz.x, xyz.y, xyz.z
                );
            }
            println!();
        }
    }
    Ok(())
}

const AUDIT_SEED: u64 = 42;
const AUDIT_CAPS: [usize; 4] = [32, 64, 96, 128];

fn audit_inputs(
    system: &MolecularSystem,
    ligand: &PreparedMolecule,
    receptor: &PreparedMolecule,
) -> Result<(ReceptorGrid, Vec<usize>, HaltonPoseSampler)> {
    let grid = ReceptorGrid::build_for_ligand_types(
        system,
        &receptor.provenance.input_sha256,
        &receptor.provenance.typing_policy,
        0.375,
        PROFILE,
        1,
    )?;
    let b = system.search_box;
    let sampler = HaltonPoseSampler::scrambled(
        SearchBoxBounds::new(b.center, b.size)?,
        ligand.active_torsion_count,
        AUDIT_SEED,
    )?;
    Ok((grid, heavy_atom_indices(ligand), sampler))
}

// Independent same-start runs, not a resumed trajectory. Keep the iteration cap fixed.
fn audit_bfgs(dir: &Path) -> Result<()> {
    use fd_cli::cpu_runtime::optimize_pose_local_diagonal;
    let (system, ligand, receptor) = load_case(dir)?;
    let (grid, heavy, sampler) = audit_inputs(&system, &ligand, &receptor)?;
    let evaluator = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
    let cfg = LocalOptConfig {
        variant: OptimizerVariant::Opt00Bfgs,
        ..local_config(128)
    };
    println!("start,scaled,cap,calls,updates,termination,objective,penalty,gradient,displacement");
    for (index, pose) in sampler.poses(1, 64)?.iter().enumerate() {
        let mut initial = None;
        for scaled in [false, true] {
            let mut previous = None;
            for cap in std::iter::once(1).chain(AUDIT_CAPS) {
                let result = if scaled {
                    optimize_pose_local_diagonal(&evaluator, &system, pose, &cfg, cap)?
                } else {
                    optimize_pose_local(&evaluator, pose, &cfg, cap)?
                };
                if result.evaluations > cap || !result.energy.is_finite() {
                    return Err("invalid checkpoint".into());
                }
                let energy = result.energy.search_objective;
                if cap == 1 && *initial.get_or_insert(energy) != energy {
                    return Err("different initial energies".into());
                }
                let coords = heavy_coords(&result.atom_coords, &heavy);
                let rmsd = match previous.replace(coords.clone()) {
                    Some(last) => direct_rmsd(&last, &coords)?,
                    None => 0.,
                };
                println!(
                    "{index},{scaled},{cap},{},{},{:?},{energy},{},{},{rmsd}",
                    result.evaluations,
                    result.iterations,
                    result.termination,
                    result.energy.box_penalty,
                    result.gradient_norm
                );
            }
        }
    }
    Ok(())
}

// Each row is one independent solve. The initial score is one shared diagnostic
// evaluation per start, outside both budgets and both timers.
fn audit_precondition(
    out: &mut impl std::io::Write,
    name: &str,
    optimizer: &str,
    starts: usize,
) -> Result<()> {
    let variant = match optimizer {
        "opt00" => OptimizerVariant::Opt00Bfgs,
        "opt01" => OptimizerVariant::Opt01Lbfgs,
        _ => return Err("expected --audit-precondition opt00|opt01".into()),
    };
    let (system, ligand, receptor) = fixture(name)?;
    let (grid, heavy, sampler) = audit_inputs(&system, &ligand, &receptor)?;
    let crystal = heavy_coords(system.kinematics.reference_coords(), &heavy);
    let plain = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
    let diagonal = CpuGridEvaluator::new(&system, &grid, &heavy, 1).with_diagonal_precondition();
    let arms = [("off", &plain), ("on", &diagonal)];
    let mut cfg = LocalOptConfig {
        variant,
        ..local_config(128)
    };
    let mut failures = 0;
    for (index, pose) in sampler.poses(1, starts)?.iter().enumerate() {
        let initial = plain.evaluate_pose(pose)?.energy.search_objective;
        for cap in AUDIT_CAPS {
            cfg.max_evaluations = cap;
            // Counterbalance first-arm effects across consecutive starts.
            for offset in 0..2 {
                let (arm, evaluator) = arms[(index + offset) % 2];
                let before = evaluator.evaluations();
                let timer = Instant::now();
                let mut batch =
                    evaluator.optimize_batch_counted(std::slice::from_ref(pose), &cfg, &[cap])?;
                let elapsed = timer.elapsed().as_nanos();
                let solve = batch.pop().ok_or("missing local solve")?;
                let calls = evaluator.evaluations() - before;
                if calls > cap || solve.work.joint_evaluations != calls || solve.is_indeterminate()
                {
                    return Err("inconsistent local solve work".into());
                }
                let start = index + 1;
                let iterations = cfg.max_iterations;
                write!(out, "{name},{optimizer},{AUDIT_SEED},{start},{cap},{iterations},{arm},{calls},{elapsed},{initial}")?;
                match solve.result {
                    Ok(result) => {
                        if calls != result.evaluations || !result.energy.is_finite() {
                            return Err("invalid local solve result".into());
                        }
                        let coords = heavy_coords(&result.atom_coords, &heavy);
                        let rmsd = direct_rmsd(&crystal, &coords)?;
                        writeln!(
                            out,
                            ",{},{:?},{},{},{rmsd}",
                            result.iterations,
                            result.termination,
                            result.energy.search_objective,
                            result.energy.box_penalty
                        )?;
                    }
                    Err(error) => {
                        failures += 1;
                        eprintln!("{name} start {start} cap {cap} {arm}: {error}");
                        writeln!(out, ",,Error,,,")?;
                    }
                }
            }
        }
    }
    if failures > 0 {
        return Err(format!("{failures} failed local solves for {name}").into());
    }
    Ok(())
}

fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--audit-precondition") {
        let args: Vec<_> = std::env::args().skip(2).collect();
        let [optimizer] = args.as_slice() else {
            return Err("expected --audit-precondition opt00|opt01".into());
        };
        let mut out = std::io::stdout().lock();
        use std::io::Write;
        writeln!(out, "fixture,optimizer,seed,start,eval_cap,iteration_cap,precondition,calls,solve_ns,initial_objective,updates,termination,objective,box_penalty,crystal_heavy_rmsd_angstrom")?;
        for name in ["3ptb", "1stp", "1hsg", "10gs"] {
            audit_precondition(&mut out, name, optimizer, 64)?;
        }
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("--redeploy") {
        let args: Vec<_> = std::env::args().skip(2).collect();
        let [dir, seed] = args.as_slice() else {
            return Err("expected --redeploy CASE_DIR SEED".into());
        };
        return redeploy::run(Path::new(dir), seed.parse()?);
    }
    if std::env::args().nth(1).as_deref() == Some("--audit-bfgs") {
        if std::env::args().len() != 3 {
            return Err("expected --audit-bfgs CASE_DIR".into());
        }
        return audit_bfgs(Path::new(&std::env::args().nth(2).ok_or("missing case")?));
    }
    if std::env::args().nth(1).as_deref() == Some("--replay-pool") {
        if std::env::args().len() != 3 {
            return Err("expected --replay-pool CASE_DIR".into());
        }
        return replay_pool(Path::new(&std::env::args().nth(2).ok_or("missing case")?));
    }
    let (mut name, mut device, mut seed) = ("3ptb".to_string(), 0, 42);
    let (mut starts, mut keep, mut refine) = (4096, 128, 16);
    let (mut gpu_evals, mut cpu_evals, mut separation) = (128, 64, 1.5_f64);
    let mut final_solver = OptimizerVariant::Opt00Bfgs;
    let (mut solver, mut selector, mut global) =
        (String::from("opt00"), String::from("distance"), None);
    let (mut re8, mut features) = (false, false);
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        if matches!(flag.as_str(), "-h" | "--help") {
            println!("{HELP}");
            return Ok(());
        }
        if flag == "--re8" {
            re8 = true;
            continue;
        }
        if flag == "--features" {
            features = true;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--fixture" if matches!(value.as_str(), "3ptb" | "1hsg" | "1stp" | "10gs") => {
                name = value
            }
            "--solver"
                if matches!(
                    value.as_str(),
                    "fire" | "fire-rms" | "bb1" | "bb1-rms" | "opt00"
                ) =>
            {
                solver = value
            }
            "--selector" if matches!(value.as_str(), "distance" | "gpu-cells") => selector = value,
            "--global" => {
                global = match value.as_str() {
                    "off" => None,
                    "map" => Some(Method::MapElites),
                    "de" => Some(Method::DifferentialEvolution),
                    "combined" => Some(Method::Combined),
                    _ => return Err("invalid --global".into()),
                }
            }
            "--device" => device = value.parse()?,
            "--seed" => seed = value.parse()?,
            "--starts" => starts = value.parse()?,
            "--keep" => keep = value.parse()?,
            "--refine" => refine = value.parse()?,
            "--separation" => separation = value.parse()?,
            "--gpu-evals" => gpu_evals = value.parse()?,
            "--cpu-evals" => cpu_evals = value.parse()?,
            "--final-solver" if matches!(value.as_str(), "opt00" | "opt03") => {
                final_solver = value.parse()?
            }
            _ => return Err(format!("invalid option {flag} {value}\n{HELP}").into()),
        }
    }
    if device < 0
        || !separation.is_finite()
        || separation <= 0.0
        || !(1..=65536).contains(&starts)
        || !(1..=starts.min(1024)).contains(&keep)
        || !(1..=keep).contains(&refine)
        || !(1..=65536).contains(&gpu_evals)
        || !(1..=65536).contains(&cpu_evals)
    {
        return Err(
            "require device >= 0, finite separation > 0, 1 <= refine <= keep <= starts \
            <= 65536, keep <= 1024 and eval caps in 1..=65536"
                .into(),
        );
    }
    if selector == "gpu-cells" && (starts > 4096 || keep > 256 || separation < 1e-6) {
        return Err("gpu-cells requires starts<=4096, keep<=256, separation>=1e-6".into());
    }
    eprintln!("solver={solver} final_solver={final_solver} selector={selector} global={global:?} re8={re8}");
    let begin = Instant::now();
    let session = CudaSession::new(device)?;
    let (system, ligand, receptor) = fixture(&name)?;
    let heavy = heavy_atom_indices(&ligand);
    let b = system.search_box;
    let bounds = SearchBoxBounds::new(b.center, b.size)?;
    let desc = build_cuda_ligand_desc(&ligand, &system, PROFILE).map_err(|(_, e)| e)?;
    let (grid, _, timing) =
        build_cuda_grid(&session, &system, 0.375, PROFILE).map_err(|(_, e)| e)?;
    eprintln!(
        "fixture={name} seed={seed} device={device} gpu={:?} grid_ptx_sha256={} \
        spacing=0.375 starts={starts} keep={keep} refine={refine} separation={separation} \
        gpu_cap={gpu_evals} cpu_cap={cpu_evals} grid_kernel_ms={:.3}",
        timing.device_name,
        fd_cuda::grid_ptx_sha256(),
        timing.kernel_ms
    );

    let sampler = HaltonPoseSampler::scrambled(bounds, ligand.active_torsion_count, seed)?;
    let poses = sampler.poses(1, starts)?;
    // Only the fixed grid scorer expects offsets. Both local adapters take world pivots.
    let mut scores = Vec::with_capacity(starts);
    let mut screen_kernel_ms = 0.;
    for chunk in poses.chunks(4096) {
        let shifted: Vec<_> = chunk
            .iter()
            .map(|p| shift_pose_to_kinematics(&system, p))
            .collect();
        let batch = score_grid_poses(&system, &grid, &shifted).map_err(|(_, e)| e)?;
        if batch.outputs.len() != chunk.len() {
            return Err("CUDA screen batch size mismatch".into());
        }
        screen_kernel_ms += batch.timing.kernel_ms;
        scores.extend(batch.outputs);
    }
    let ts = Instant::now();
    let mut slots = if selector == "distance" {
        select(&poses, &scores, keep, separation)?
    } else {
        validate_scores(poses.len(), &scores)?;
        let mut ids = std::collections::BTreeMap::new();
        let cells: Vec<_> = poses
            .iter()
            .map(|p| {
                let d = p.translation - bounds.min_corner();
                let key = [d.x, d.y, d.z].map(|v| (v / separation).floor() as i64);
                let next = ids.len() as u32;
                *ids.entry(key).or_insert(next)
            })
            .collect();
        session
            .shortlist(
                &scores.iter().map(|s| s.total_energy).collect::<Vec<_>>(),
                &cells,
                keep,
            )?
            .into_iter()
            .map(|i| i as usize)
            .collect()
    };
    eprintln!(
        "selected={} selection_ms={:.3}",
        slots.len(),
        ts.elapsed().as_secs_f64() * 1000.
    );
    let mut selected: Vec<_> = slots.iter().map(|&i| poses[i].clone()).collect();
    let mut extra = Vec::new();
    if let Some(method) = global {
        let direct = CpuDirectEvaluator::new(&system, &heavy);
        let cfg = illumination::Config {
            method,
            grid: illumination::Grid {
                bounds,
                reference_anchor: Vec3::ZERO,
                center_bins: 6,
                orientation_bins: 4,
                torsion_bins: 4,
            },
            capacity: 64,
            evaluations: 256,
            seed,
            steps: [1., 0.5, 0.8],
            differential_factor: 0.7,
            crossover: 0.8,
        };
        let run = illumination::run(&cfg, &selected[..selected.len().min(32)], |p| {
            Ok(direct.evaluate_pose(p)?.energy.search_objective)
        })?;
        extra.extend(
            run.archive
                .elites()
                .map(|e| e.pose.clone())
                .filter(|p| !selected.contains(p)),
        );
        eprintln!(
            "global_fp64_evals={} global_new={}",
            direct.observed_evaluations.get(),
            extra.len()
        );
    }
    if re8 {
        if selected.len() < 16 {
            return Err("RE8 needs 16 distinct starts".into());
        }
        let (grids, _, _) = build_cuda_steric_grid(&session, &system, 0.375).map_err(|(_, e)| e)?;
        let init = selected[..16]
            .iter()
            .map(|p| cuda_opt_start(p, &system))
            .collect::<std::result::Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| "RE8 starts")?;
        let mut epoch = GpuStericEpoch::new(
            &grids,
            &desc,
            seed,
            0x535441474544,
            &init,
            [2048; 16],
            cuda_opt_options(&local_config(48), 48)?,
        )?;
        let mut rng = fd_optim::mc_search::Pcg64::from_splitmix(seed, 0x53544147455245);
        let before = extra.len();
        for interval_id in 0..3 {
            let interval = epoch.advance_observed(8)?;
            for obs in interval.observations {
                if GpuStericEpoch::lambda(obs.slot) == Some(1.) {
                    if let Some(r) = obs.into_local_result()? {
                        extra.push(cuda_opt_outcome(r, &system)?.pose);
                    }
                }
            }
            if interval_id == 2 {
                eprintln!(
                    "re8_total_evals={} hard_candidates={}",
                    interval.snapshot.total_evaluations,
                    extra.len() - before
                );
                break;
            }
            let odd = interval_id == 1;
            let x = epoch.exchange(odd, std::array::from_fn(|_| rng.next_f64_open01()))?;
            eprintln!("re8_odd={odd} re8_opt00_cumulative_evals_including_cross={} attempted={} accepted={} invalid={}",x.snapshot.total_evaluations,x.attempted_pairs,x.accepted_pairs,x.invalid_destinations);
        }
    }
    if !extra.is_empty() {
        let shifted: Vec<_> = extra
            .iter()
            .map(|p| shift_pose_to_kinematics(&system, p))
            .collect();
        let more = score_grid_poses(&system, &grid, &shifted).map_err(|(_, e)| e)?;
        validate_scores(extra.len(), &more.outputs)?;
        slots.extend(starts..starts + extra.len());
        scores.extend(more.outputs);
        screen_kernel_ms += more.timing.kernel_ms;
        selected.extend(extra);
    }
    let mut workspace = session.create_local_opt_workspace(
        &grid,
        &desc,
        grid.profile().default_weights(),
        selected.len(),
    )?;
    let batch = if solver == "opt00" {
        solve_cuda_batch(
            &mut workspace,
            &grid,
            &system,
            GridKernelMapping::WarpPerPose,
            &selected,
            &local_config(gpu_evals),
            gpu_evals,
        )?
    } else {
        let inputs = selected
            .iter()
            .map(|p| cuda_opt_start(p, &system))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        workspace.minimize_first_order(
            &grid,
            &inputs,
            cuda_opt_options(&local_config(gpu_evals), gpu_evals)?,
            if solver.starts_with("fire") {
                FirstOrder::Fire
            } else {
                FirstOrder::BarzilaiBorwein
            },
            solver.ends_with("-rms"),
        )?
    };
    if batch.results.len() != selected.len() {
        return Err("incomplete CUDA minimization".into());
    }
    let mut pool = Vec::with_capacity(selected.len());
    let mut evaluations = 0_u64;
    for (slot, result) in slots.into_iter().zip(batch.results) {
        evaluations += u64::from(result.evaluations);
        let local = cuda_opt_outcome(result, &system)?;
        if !local.termination.is_eligible() || !local.energy.is_finite() {
            continue;
        }
        pool.push(Candidate {
            slot,
            pose: local.pose,
            heavy: heavy_coords(&local.atom_coords, &heavy),
            grid_objective: local.energy.search_objective,
            energy: local.energy,
        });
    }
    eprintln!(
        "screen_evals={} gpu_fp32_solves={} gpu_opt_evals={evaluations} eligible={} \
         screen_kernel_ms={screen_kernel_ms:.3} gpu_opt_kernel_ms={:.3}",
        scores.len(),
        selected.len(),
        pool.len(),
        batch.timing.kernel_ms
    );
    let clustering = ClusteringConfig {
        max_modes: refine,
        rmsd_cutoff: separation,
        ..Default::default()
    };
    let promoted = cluster_top_k(&pool, &clustering)?;
    let refined = refine_direct(&system, &ligand, &heavy, promoted, cpu_evals, final_solver)?;
    let modes = cluster_top_k(
        &refined,
        &ClusteringConfig {
            max_modes: 9,
            ..clustering
        },
    )?;
    if features {
        report_features(&receptor, &system, &ligand, &modes)?;
    }
    let best = modes.first().ok_or("no valid final mode")?;
    let reference = heavy_coords(system.kinematics.reference_coords(), &heavy);
    let torsions = TorsionAccounting {
        active_torsion_count: ligand.active_torsion_count,
        reported_torsdof: ligand.reported_torsdof,
        vina_effective_torsions: ligand.vina_effective_torsions,
    };
    println!(
        "fixture\tseed\trank\tstart_id\tscreen\tgrid_opt\tdirect_objective\t\
        inter\tintra\tbox_penalty\tintra_reference\tdivisor\treported_score\tdirect_rmsd_A\thit_2A"
    );
    for (rank, c) in modes.iter().enumerate() {
        let s = report_score(
            &c.energy.breakdown(EvaluationMode::Direct),
            ReportingMode::Docking {
                best_pose_intra_energy: best.energy.intramolecular,
            },
            torsions,
            profile_for(PROFILE).rotor_weight(),
        )?;
        let rmsd = direct_rmsd(&reference, &c.heavy)?;
        println!(
            "{name}\t{seed}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{rmsd}\t{}",
            rank + 1,
            c.slot + 1,
            scores[c.slot].total_energy,
            c.grid_objective,
            s.search_objective,
            s.intermolecular,
            s.intramolecular,
            s.box_penalty,
            s.intramolecular_reference,
            s.conformational_divisor,
            s.reported_score,
            rmsd <= 2.0
        );
    }
    eprintln!(
        "modes={} elapsed_ms={:.3}",
        modes.len(),
        begin.elapsed().as_secs_f64() * 1000.
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precondition_pairs_replay_the_same_starts_and_report_actual_work() -> Result<()> {
        use fd_cli::cpu_runtime::optimize_pose_local_diagonal;

        let (system, ligand, receptor) = fixture("3ptb")?;
        let (grid, heavy, sampler) = audit_inputs(&system, &ligand, &receptor)?;
        let evaluator = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
        let crystal = heavy_coords(system.kinematics.reference_coords(), &heavy);
        for (optimizer, variant) in [
            ("opt00", OptimizerVariant::Opt00Bfgs),
            ("opt01", OptimizerVariant::Opt01Lbfgs),
        ] {
            let mut csv = Vec::new();
            audit_precondition(&mut csv, "3ptb", optimizer, 2)?;
            let text = String::from_utf8(csv)?;
            let mut rows = text.lines();
            for start in 1..=2 {
                let pose = sampler.pose(start)?;
                let initial = evaluator.evaluate_pose(&pose)?.energy.search_objective;
                for cap in AUDIT_CAPS {
                    let cfg = LocalOptConfig {
                        variant,
                        max_evaluations: cap,
                        ..local_config(128)
                    };
                    let order = if start == 1 {
                        ["off", "on"]
                    } else {
                        ["on", "off"]
                    };
                    for arm in order {
                        let fields: Vec<_> = rows.next().unwrap().split(',').collect();
                        assert_eq!(fields.len(), 15);
                        assert_eq!(
                            fields[..7],
                            [
                                "3ptb",
                                optimizer,
                                "42",
                                &start.to_string(),
                                &cap.to_string(),
                                "128",
                                arm
                            ]
                        );
                        let before = evaluator.evaluations();
                        let result = if arm == "on" {
                            optimize_pose_local_diagonal(&evaluator, &system, &pose, &cfg, cap)?
                        } else {
                            optimize_pose_local(&evaluator, &pose, &cfg, cap)?
                        };
                        let calls = evaluator.evaluations() - before;
                        assert!(calls <= cap);
                        assert_eq!(fields[7].parse::<usize>()?, calls);
                        fields[8].parse::<u128>()?;
                        assert_eq!(fields[9].parse::<f64>()?, initial);
                        assert_eq!(fields[10].parse::<usize>()?, result.iterations);
                        assert_eq!(fields[11], format!("{:?}", result.termination));
                        assert_eq!(fields[12].parse::<f64>()?, result.energy.search_objective);
                        assert_eq!(fields[13].parse::<f64>()?, result.energy.box_penalty);
                        let coords = heavy_coords(&result.atom_coords, &heavy);
                        assert_eq!(fields[14].parse::<f64>()?, direct_rmsd(&crystal, &coords)?);
                    }
                }
            }
            assert!(rows.next().is_none());
        }
        assert!(audit_precondition(&mut Vec::new(), "3ptb", "opt03", 1).is_err());
        Ok(())
    }

    #[test]
    fn selection_keeps_best_neighbors_and_breaks_ties_by_start_order() {
        let starts = [0.25, 0., 2., -2., 4.].map(|x| Pose {
            translation: Vec3::new(x, 0., 0.),
            ..Pose::identity(0)
        });
        let scores = [0., -1., 0., 0., 1.].map(|total_energy| FdPoseEnergyGradOutF32 {
            total_energy,
            ..Default::default()
        });
        assert_eq!(select(&starts, &scores, 3, 2.).unwrap(), [1, 2, 3]);
        assert_eq!(select(&starts, &scores, 5, 5.).unwrap(), [1]);
    }

    #[test]
    fn incomplete_or_invalid_screen_is_an_error() {
        let starts = [Pose::identity(0)];
        let mut s = FdPoseEnergyGradOutF32::default();
        assert!(select(&starts, &[], 1, 1.).is_err());
        s.status = 1;
        assert!(select(&starts, &[s], 1, 1.).is_err());
        s.status = 0;
        s.inter_energy = f32::NAN;
        assert!(select(&starts, &[s], 1, 1.).is_err());
    }

    #[test]
    fn replay_requires_exact_prepared_order_and_preserves_translation() -> Result<()> {
        let (system, mut ligand, _) = fixture("3ptb")?;
        let mut fields = Vec::new();
        for atom in &ligand.atoms {
            let p = atom.raw.position_angstrom;
            fields.push(format!("{} {} {} {}", atom.raw.serial, p.x + 1., p.y, p.z));
        }
        let line = fields.join(" ");
        read_coordinates(&mut ligand, &line)?;
        let k = ligand.to_kinematics()?;
        assert!(
            (k.pivot_ref() - system.kinematics.pivot_ref() - Vec3::new(1., 0., 0.)).norm() < 1e-10
        );
        assert!(read_coordinates(&mut ligand, &format!("{line} 0")).is_err());
        assert!(read_coordinates(&mut ligand, &fields[0]).is_err());
        let invalid = format!("{} NaN 0 0", ligand.atoms[0].raw.serial);
        assert!(read_coordinates(&mut ligand, &invalid)
            .unwrap_err()
            .to_string()
            .contains("nonfinite"));
        fields.swap(0, 1);
        assert!(read_coordinates(&mut ligand, &fields.join(" ")).is_err());
        Ok(())
    }

    #[test]
    fn direct_refinement_preserves_world_frame_and_rescores() -> Result<()> {
        let (system, ligand, _) = fixture("3ptb")?;
        let heavy = heavy_atom_indices(&ligand);
        let pose = Pose {
            translation: system.kinematics.pivot_ref(),
            ..Pose::identity(ligand.active_torsion_count)
        };
        let crystal = heavy_coords(system.kinematics.reference_coords(), &heavy);
        let candidate = Candidate {
            slot: 7,
            pose,
            heavy: crystal.clone(),
            grid_objective: 0.,
            energy: PoseEnergy::default(),
        };
        for variant in [OptimizerVariant::Opt00Bfgs, OptimizerVariant::Opt03Adadelta] {
            let refined = refine_direct(
                &system,
                &ligand,
                &heavy,
                vec![candidate.clone()],
                4,
                variant,
            )?;
            assert_eq!(refined.len(), 1);
            let c = &refined[0];
            assert_eq!(c.slot, 7);
            assert!(direct_rmsd(&c.heavy, &crystal)? < 1.);
            let replay = system.evaluate_direct(&shift_pose_to_kinematics(&system, &c.pose))?;
            assert!((replay.breakdown.search_objective - c.energy.search_objective).abs() < 1e-10);
        }
        Ok(())
    }
}
