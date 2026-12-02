//! CR-08 gate: matched head-to-head benchmark of the bundled CUDA C++ kernels
//! and the bundled `cuda-oxide` Rust PTX kernels (`RUST_BUNDLED_PTX`).
//!
//! For every `(case, seed)` of the pinned `fixtures/pdb_complexes/<id>/` set the
//! harness runs BOTH backends with identical `SearchConfig`, seed and effort:
//!
//! * `cpp`:  `build_grid_on_device` + `GpuLocalOptWorkspace::new`
//! * `rust`: `build_grid_on_device_rust` + `GpuLocalOptWorkspace::new_rust`
//!
//! Each backend only ever sees its own grid. Per `(case, seed)` it reports grid
//! build timing, a matched-start local-optimization agreement check (and, for
//! Vina, `evaluate_poses_grid_gpu` vs `evaluate_poses_grid_rust`), and a full
//! `run_mc_search` end-to-end run (after one warm-up launch). `--include-mc-chunk`
//! additionally times the resident `GpuMcWorkspace::new_rust` chunk on the Rust
//! side only; it is supplementary and not part of the matched comparison.
//!
//! Usage:
//!   cargo run --release -p fd-cuda --example cr08_rust_vs_cpp_bench -- \
//!     --cases 3ptb,1stp --seeds 42,43 --json /tmp/cr08.json
//!
//! This is a measurement tool: a run is not a CR-08 pass until its output has
//! been reviewed against the gate criteria in `docs/cuda-rust-migration.md`.
#![allow(clippy::too_many_arguments)]

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use fd_chem::{
    build_molecular_system_with_profile, load_prepared_molecule, Element, PreparedMolecule,
};
use fd_core::{wrap_angle_pi, EvalError, Pose, UnitQuaternion, Vec3};
use fd_cuda::{
    evaluate_poses_grid_gpu, evaluate_poses_grid_rust, CudaLocalOptimizerVariant,
    CudaScoringProfile, CudaSession, FdAtomSiteF32, FdGridHeaderF32, FdIntraPairU32,
    FdLigandAtomTemplateF32, FdLocalOptAtomF32, FdVec3F32, GpuLocalOptWorkspace, GpuMcWorkspace,
    GpuReceptorGrid, GridKernelMapping, LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32,
    LocalOptTermination, LocalOptVariantParams, McChunkOptions, TorsionJointDesc,
    FD_LBFGS_MAX_HISTORY, FD_NO_XS_TYPE, MAX_GRID_VALUES,
};
use fd_optim::mc_search::{
    run_mc_search, LocalOptConfig, LocalOptOutcome, LocalTermination, OptimizerVariant, Pcg64,
    PoseEnergy, PoseEvaluation, PoseSearchEvaluator, SearchBoxBounds, SearchConfig, SearchError,
};
use fd_optim::rmsd::{direct_rmsd, DEFAULT_RMSD_CUTOFF_ANGSTROM};
use fd_optim::MAX_BFGS_DIMENSION;
use fd_scoring::{
    MolecularSystem, ScoringProfileId, SearchBox, VinaPairScorer, XsSiteTemplate, XS_TYPE_COUNT,
};

const DEFAULT_CASES: &str = "3ptb,1stp,1hsg,10gs";
const DEFAULT_SEEDS: &str = "42,43,44";
const MC_TEMP_KCAL_MOL: f64 = 1.2;
const FEASIBILITY_BOX_TOLERANCE_ANGSTROM: f64 = 1e-3;
const SUCCESS_RMSD_ANGSTROM: f64 = 2.0;
const BEST_SYM_NOTE: &str =
    "min direct heavy-atom RMSD over all archived candidates (no symmetry correction)";

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scoring {
    Vina,
    Vinardo,
}

impl Scoring {
    fn as_str(self) -> &'static str {
        match self {
            Self::Vina => "vina",
            Self::Vinardo => "vinardo",
        }
    }
    fn profile(self) -> ScoringProfileId {
        match self {
            Self::Vina => ScoringProfileId::Vina,
            Self::Vinardo => ScoringProfileId::Vinardo,
        }
    }
    fn cuda(self) -> CudaScoringProfile {
        match self {
            Self::Vina => CudaScoringProfile::Vina,
            Self::Vinardo => CudaScoringProfile::Vinardo,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Cli {
    fixtures: PathBuf,
    cases: Vec<String>,
    seeds: Vec<u64>,
    scoring: Scoring,
    optimizer: OptimizerVariant,
    chains: usize,
    steps: usize,
    local_evals: usize,
    spacing: f64,
    device: i32,
    include_mc_chunk: bool,
    json: Option<PathBuf>,
}

#[derive(Debug, PartialEq)]
enum Parsed {
    Help,
    Run(Box<Cli>),
}

fn usage() -> String {
    format!(
        "cr08_rust_vs_cpp_bench: matched CUDA C++ vs cuda-oxide Rust PTX benchmark (CR-08)\n\n\
         Options:\n\
         \x20 --fixtures DIR        fixture root (default fixtures/pdb_complexes)\n\
         \x20 --cases A,B           complex ids (default {DEFAULT_CASES})\n\
         \x20 --seeds N,M           search seeds (default {DEFAULT_SEEDS})\n\
         \x20 --scoring vina|vinardo (default vina)\n\
         \x20 --optimizer opt00|opt01|opt02|opt03 (default opt00)\n\
         \x20 --chains N            MC chains (default 8)\n\
         \x20 --steps N             MC proposals per chain (default 16)\n\
         \x20 --local-evals N       local optimizer evaluation budget (default 128)\n\
         \x20 --spacing F           grid spacing in angstrom (default 0.375)\n\
         \x20 --device N            CUDA device ordinal (default 0)\n\
         \x20 --include-mc-chunk    also time GpuMcWorkspace::new_rust (Rust only, opt00/opt01)\n\
         \x20 --json PATH           write atomic JSON report\n\
         \x20 --help                print this text\n"
    )
}

fn parse_optimizer(raw: &str) -> Result<OptimizerVariant, String> {
    match raw {
        "opt00" => Ok(OptimizerVariant::Opt00Bfgs),
        "opt01" => Ok(OptimizerVariant::Opt01Lbfgs),
        "opt02" => Ok(OptimizerVariant::Opt02CautiousLbfgs),
        "opt03" => Ok(OptimizerVariant::Opt03Adadelta),
        other => Err(format!(
            "unsupported --optimizer '{other}'; choose opt00, opt01, opt02, opt03"
        )),
    }
}

fn parse_list<T>(
    flag: &str,
    raw: &str,
    parse: impl Fn(&str) -> Result<T, String>,
) -> Result<Vec<T>, String>
where
    T: PartialEq,
{
    let mut out: Vec<T> = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(format!("{flag} contains an empty entry"));
        }
        let value = parse(part)?;
        if out.contains(&value) {
            return Err(format!("{flag} contains duplicate '{part}'"));
        }
        out.push(value);
    }
    Ok(out)
}

fn parse_positive(flag: &str, raw: &str) -> Result<usize, String> {
    match raw.parse::<usize>() {
        Ok(v) if v >= 1 => Ok(v),
        _ => Err(format!("{flag} requires a positive integer, got '{raw}'")),
    }
}

fn parse_args(args: &[String]) -> Result<Parsed, String> {
    let mut values: BTreeMap<&str, String> = BTreeMap::new();
    let mut include_mc_chunk = false;
    let valued = [
        "--fixtures",
        "--cases",
        "--seeds",
        "--scoring",
        "--optimizer",
        "--chains",
        "--steps",
        "--local-evals",
        "--spacing",
        "--device",
        "--json",
    ];
    let mut iter = args.iter();
    while let Some(key) = iter.next() {
        match key.as_str() {
            "--help" | "-h" => return Ok(Parsed::Help),
            "--include-mc-chunk" => {
                if std::mem::replace(&mut include_mc_chunk, true) {
                    return Err("duplicate option '--include-mc-chunk'".into());
                }
            }
            k if valued.contains(&k) => {
                let value = iter
                    .next()
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| format!("missing value for '{k}'"))?;
                let key = valued.iter().find(|v| **v == k).copied().unwrap_or("");
                if values.insert(key, value.clone()).is_some() {
                    return Err(format!("duplicate option '{k}'"));
                }
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    let get = |k: &str, default: &str| values.get(k).cloned().unwrap_or_else(|| default.into());

    let cases = parse_list("--cases", &get("--cases", DEFAULT_CASES), |s| {
        if s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            Ok(s.to_owned())
        } else {
            Err(format!("invalid case id '{s}'"))
        }
    })?;
    let seeds = parse_list("--seeds", &get("--seeds", DEFAULT_SEEDS), |s| {
        s.parse::<u64>()
            .map_err(|_| format!("--seeds requires unsigned integers, got '{s}'"))
    })?;
    let scoring = match get("--scoring", "vina").as_str() {
        "vina" => Scoring::Vina,
        "vinardo" => Scoring::Vinardo,
        other => {
            return Err(format!(
                "unsupported --scoring '{other}'; choose vina, vinardo"
            ))
        }
    };
    let optimizer = parse_optimizer(&get("--optimizer", "opt00"))?;
    let chains = parse_positive("--chains", &get("--chains", "8"))?;
    let steps = parse_positive("--steps", &get("--steps", "16"))?;
    let local_evals = parse_positive("--local-evals", &get("--local-evals", "128"))?;
    if u32::try_from(local_evals).is_err() || u32::try_from(chains).is_err() {
        return Err("--chains and --local-evals must fit in u32".into());
    }
    let spacing_raw = get("--spacing", "0.375");
    let spacing: f64 = spacing_raw
        .parse()
        .map_err(|_| format!("--spacing requires a number, got '{spacing_raw}'"))?;
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err("--spacing must be finite and positive".into());
    }
    let device_raw = get("--device", "0");
    let device: i32 =
        device_raw.parse().ok().filter(|d| *d >= 0).ok_or_else(|| {
            format!("--device requires a non-negative integer, got '{device_raw}'")
        })?;
    if include_mc_chunk
        && !matches!(
            optimizer,
            OptimizerVariant::Opt00Bfgs | OptimizerVariant::Opt01Lbfgs
        )
    {
        return Err("--include-mc-chunk supports only --optimizer opt00|opt01".into());
    }
    Ok(Parsed::Run(Box::new(Cli {
        fixtures: PathBuf::from(get("--fixtures", "fixtures/pdb_complexes")),
        cases,
        seeds,
        scoring,
        optimizer,
        chains,
        steps,
        local_evals,
        spacing,
        device,
        include_mc_chunk,
        json: values.get("--json").map(PathBuf::from),
    })))
}

// ---------------------------------------------------------------------------
// Aggregation
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct McMetrics {
    wall_ms: f64,
    kernel_ms: f64,
    evaluations: usize,
    evals_per_sec: f64,
    top1_score: Option<f64>,
    top1_raw_rmsd_a: Option<f64>,
    best_direct_rmsd_a: Option<f64>,
    feasible: bool,
    ptx_source: String,
}

#[derive(Clone, Debug, Default)]
struct Aggregate {
    total_runs: usize,
    paired_runs: usize,
    wall_ratio_geomean: Option<f64>,
    wall_ratio_median: Option<f64>,
    kernel_ratio_geomean: Option<f64>,
    kernel_ratio_median: Option<f64>,
    max_top1_score_delta: Option<f64>,
    cpp_success: usize,
    rust_success: usize,
}

/// `cpp / rust`; defined only for finite positive operands.
fn ratio(cpp: f64, rust: f64) -> Option<f64> {
    (cpp.is_finite() && rust.is_finite() && cpp > 0.0 && rust > 0.0).then(|| cpp / rust)
}

fn geomean(values: &[f64]) -> Option<f64> {
    if values.is_empty() || values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return None;
    }
    Some((values.iter().map(|v| v.ln()).sum::<f64>() / values.len() as f64).exp())
}

fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    Some(if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    })
}

fn is_success(m: &McMetrics) -> bool {
    m.feasible
        && m.top1_raw_rmsd_a
            .is_some_and(|r| r.is_finite() && r <= SUCCESS_RMSD_ANGSTROM)
}

/// Failed runs stay in `total_runs` and never count as successes; ratios use
/// only runs where both backends completed.
fn aggregate(pairs: &[(Option<McMetrics>, Option<McMetrics>)]) -> Aggregate {
    let mut wall = Vec::new();
    let mut kernel = Vec::new();
    let mut max_delta: Option<f64> = None;
    let mut agg = Aggregate {
        total_runs: pairs.len(),
        ..Aggregate::default()
    };
    for (cpp, rust) in pairs {
        agg.cpp_success += usize::from(cpp.as_ref().is_some_and(is_success));
        agg.rust_success += usize::from(rust.as_ref().is_some_and(is_success));
        if let (Some(c), Some(r)) = (cpp, rust) {
            agg.paired_runs += 1;
            wall.extend(ratio(c.wall_ms, r.wall_ms));
            kernel.extend(ratio(c.kernel_ms, r.kernel_ms));
            if let (Some(a), Some(b)) = (c.top1_score, r.top1_score) {
                let d = (a - b).abs();
                max_delta = Some(max_delta.map_or(d, |m| m.max(d)));
            }
        }
    }
    agg.wall_ratio_geomean = geomean(&wall);
    agg.wall_ratio_median = median(&wall);
    agg.kernel_ratio_geomean = geomean(&kernel);
    agg.kernel_ratio_median = median(&kernel);
    agg.max_top1_score_delta = max_delta;
    agg
}

// ---------------------------------------------------------------------------
// Fixture loading and CUDA input construction
// ---------------------------------------------------------------------------

struct Fixture {
    system: MolecularSystem,
    ligand: PreparedMolecule,
    heavy_indices: Vec<usize>,
    crystal_heavy: Vec<Vec3>,
    search_box: SearchBox,
    ligand_hash: u64,
}

fn extract_vec3(text: &str, key: &str) -> Option<Vec3> {
    let after = &text[text.find(&format!("\"{key}\""))? + key.len() + 2..];
    let rest = after[after.find(':')? + 1..]
        .trim_start()
        .strip_prefix('[')?;
    let parts = rest[..rest.find(']')?]
        .split(',')
        .map(|s| s.trim().parse::<f64>().ok())
        .collect::<Option<Vec<_>>>()?;
    let [x, y, z] = parts[..] else {
        return None;
    };
    let v = Vec3::new(x, y, z);
    v.is_finite().then_some(v)
}

fn load_crystal_heavy(path: &Path) -> Result<Vec<Vec3>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    let mut rest = text.as_str();
    while let Some(pos) = rest.find("\"coords\"") {
        let slice = &rest[pos..];
        out.push(
            extract_vec3(slice, "coords")
                .ok_or_else(|| format!("{}: invalid coords entry", path.display()))?,
        );
        rest = &slice["\"coords\"".len()..];
    }
    if out.is_empty() {
        return Err(format!("{}: no coords found", path.display()));
    }
    Ok(out)
}

fn load_fixture(cli: &Cli, id: &str) -> Result<Fixture, String> {
    let dir = cli.fixtures.join(id);
    let receptor = load_prepared_molecule(&dir.join("receptor.fdmol"))
        .map_err(|e| format!("{id}/receptor.fdmol: {e}"))?;
    let ligand = load_prepared_molecule(&dir.join("ligand.fdmol"))
        .map_err(|e| format!("{id}/ligand.fdmol: {e}"))?;
    let box_path = dir.join("box.json");
    let box_text =
        fs::read_to_string(&box_path).map_err(|e| format!("{}: {e}", box_path.display()))?;
    let center = extract_vec3(&box_text, "center").ok_or("box.json: invalid center")?;
    let size = extract_vec3(&box_text, "size").ok_or("box.json: invalid size")?;
    let search_box = SearchBox::new(center, size).map_err(|e| format!("{id}/box.json: {e}"))?;
    let profile = cli.scoring.profile();
    let system = build_molecular_system_with_profile(
        &receptor,
        &ligand,
        search_box,
        VinaPairScorer::for_profile(profile),
        profile,
    )
    .map_err(|e| format!("{id}: cannot build molecular system: {e}"))?;
    if cli.optimizer == OptimizerVariant::Opt00Bfgs
        && 6 + ligand.active_torsion_count > MAX_BFGS_DIMENSION
    {
        return Err(format!(
            "{id}: ligand DOF {} exceeds opt00 limit {MAX_BFGS_DIMENSION}; use --optimizer opt01|opt02|opt03",
            6 + ligand.active_torsion_count
        ));
    }
    let heavy_indices: Vec<usize> = ligand
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element != Element::H)
        .map(|(i, _)| i)
        .collect();
    if heavy_indices.is_empty() {
        return Err(format!("{id}: ligand has no heavy atoms"));
    }
    let crystal_heavy = load_crystal_heavy(&dir.join("crystal_ligand_heavy.json"))?;
    let ligand_hash = u64::from_str_radix(
        ligand
            .provenance
            .input_sha256
            .get(..16)
            .ok_or("short ligand hash")?,
        16,
    )
    .unwrap_or(0);
    Ok(Fixture {
        system,
        ligand,
        heavy_indices,
        crystal_heavy,
        search_box,
        ligand_hash,
    })
}

fn grid_header(system: &MolecularSystem, spacing: f64) -> Result<FdGridHeaderF32, String> {
    system
        .validate()
        .map_err(|e| format!("invalid molecular system: {e}"))?;
    let size = system.search_box.size;
    let mut nodes = [0usize; 3];
    for (slot, extent) in nodes.iter_mut().zip([size.x, size.y, size.z]) {
        let cells = (extent / spacing).ceil().max(1.0);
        if cells >= MAX_GRID_VALUES as f64 {
            return Err("grid exceeds value limit; increase spacing".into());
        }
        *slot = cells as usize + 1;
    }
    nodes
        .iter()
        .try_fold(XS_TYPE_COUNT, |t, &n| t.checked_mul(n))
        .filter(|&t| t <= MAX_GRID_VALUES)
        .ok_or("grid exceeds value limit; increase spacing")?;
    let origin = system.search_box.min_corner();
    let max_corner = system.search_box.max_corner();
    let o = [origin.x as f32, origin.y as f32, origin.z as f32];
    let sp = spacing as f32;
    let clamp_max = |max_val: f64, orig: f32, n: usize| -> f32 {
        let end = sp.mul_add((n - 1) as f32, orig);
        let raw = max_val as f32;
        if raw > end && (raw - end) <= 8.0 * f32::EPSILON * end.abs().max(1.0) {
            end
        } else {
            raw
        }
    };
    Ok(FdGridHeaderF32 {
        origin_x: o[0],
        origin_y: o[1],
        origin_z: o[2],
        spacing: sp,
        nx: nodes[0] as u32,
        ny: nodes[1] as u32,
        nz: nodes[2] as u32,
        num_types: XS_TYPE_COUNT as u32,
        box_min_x: o[0],
        box_min_y: o[1],
        box_min_z: o[2],
        box_max_x: clamp_max(max_corner.x, o[0], nodes[0]),
        box_max_y: clamp_max(max_corner.y, o[1], nodes[1]),
        box_max_z: clamp_max(max_corner.z, o[2], nodes[2]),
        penalty_stiffness: system.search_box.penalty_stiffness as f32,
    })
}

fn receptor_sites(
    system: &MolecularSystem,
    profile: CudaScoringProfile,
) -> Result<Vec<FdAtomSiteF32>, String> {
    system
        .receptor_sites
        .iter()
        .map(|(pos, tmpl)| {
            profile
                .xs_site(
                    u32::from(tmpl.xs_type_id),
                    [pos.x as f32, pos.y as f32, pos.z as f32],
                )
                .ok_or_else(|| "receptor XS type outside the CUDA table".to_owned())
        })
        .collect()
}

fn ligand_desc(fx: &Fixture, scoring: Scoring) -> Result<LocalOptLigandDesc, String> {
    let mut atoms = Vec::with_capacity(fx.ligand.atoms.len());
    for (idx, atom) in fx.ligand.atoms.iter().enumerate() {
        let pos = atom.raw.position_angstrom;
        atoms.push(match atom.xs_type {
            Some(xs) => {
                let type_id = xs as u8;
                let t = XsSiteTemplate::from_type_id_with_profile(idx, type_id, scoring.profile())
                    .map_err(|e| e.to_string())?;
                FdLocalOptAtomF32 {
                    ref_x: pos.x as f32,
                    ref_y: pos.y as f32,
                    ref_z: pos.z as f32,
                    radius: t.radius_angstrom as f32,
                    type_id: u32::from(type_id),
                    flags: u32::from(t.hydrophobic)
                        | (u32::from(t.donor) << 1)
                        | (u32::from(t.acceptor) << 2),
                    _pad0: 0,
                    _pad1: 0,
                }
            }
            None => FdLocalOptAtomF32 {
                ref_x: pos.x as f32,
                ref_y: pos.y as f32,
                ref_z: pos.z as f32,
                radius: 0.0,
                type_id: FD_NO_XS_TYPE,
                flags: 0,
                _pad0: 0,
                _pad1: 0,
            },
        });
    }
    let p = fx.system.kinematics.pivot_ref();
    let joints = fx
        .system
        .kinematics
        .joints()
        .iter()
        .map(|j| TorsionJointDesc {
            parent_atom: j.parent_atom as u32,
            child_atom: j.child_atom as u32,
            moving_atoms: j.moving_atoms.iter().map(|&m| m as u32).collect(),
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
    let desc = LocalOptLigandDesc {
        atoms,
        pivot_ref: [p.x as f32, p.y as f32, p.z as f32],
        joints,
        intra_pairs,
    };
    desc.validate().map_err(|e| e.to_string())?;
    Ok(desc)
}

// ---------------------------------------------------------------------------
// Search configuration and GPU evaluator (matched across backends)
// ---------------------------------------------------------------------------

fn search_config(cli: &Cli, fx: &Fixture, seed: u64) -> Result<SearchConfig, String> {
    let mut bounds = SearchBoxBounds::new(fx.search_box.center, fx.search_box.size)
        .map_err(|e| e.to_string())?;
    bounds.feasibility_tolerance_angstrom = FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
    let mut cfg = SearchConfig::new(bounds);
    cfg.seed = seed;
    cfg.ligand_identity_hash = fx.ligand_hash;
    cfg.num_chains = cli.chains;
    cfg.proposals_per_chain = cli.steps;
    cfg.temperature_energy = MC_TEMP_KCAL_MOL;
    cfg.archive_capacity = 64;
    cfg.archive_rmsd_cutoff = DEFAULT_RMSD_CUTOFF_ANGSTROM;
    cfg.energy_window = None;
    cfg.num_modes = 9;
    cfg.local_opt.variant = cli.optimizer;
    cfg.local_opt.max_evaluations = cli.local_evals;
    cfg.local_opt.max_iterations = cli.local_evals;
    if cli.optimizer == OptimizerVariant::Opt03Adadelta {
        cfg.local_opt.adadelta_eps = 1e-3;
        cfg.local_opt.adadelta_max_step_norm = 0.5;
    }
    cfg.validate().map_err(|e| e.to_string())?;
    Ok(cfg)
}

fn cuda_variant(v: OptimizerVariant) -> CudaLocalOptimizerVariant {
    match v {
        OptimizerVariant::Opt00Bfgs => CudaLocalOptimizerVariant::Opt00Bfgs,
        OptimizerVariant::Opt01Lbfgs => CudaLocalOptimizerVariant::Opt01Lbfgs,
        OptimizerVariant::Opt02CautiousLbfgs => CudaLocalOptimizerVariant::Opt02CautiousLbfgs,
        OptimizerVariant::Opt03Adadelta => CudaLocalOptimizerVariant::Opt03Adadelta,
    }
}

fn variant_params(c: &LocalOptConfig) -> LocalOptVariantParams {
    LocalOptVariantParams {
        lbfgs_history: u32::try_from(c.lbfgs_history)
            .unwrap_or(u32::MAX)
            .min(FD_LBFGS_MAX_HISTORY),
        cautious_eps: c.cautious_eps as f32,
        curvature_c2: c.curvature_c2 as f32,
        max_step: LocalOptVariantParams::default().max_step,
        adadelta_rho: c.adadelta_rho as f32,
        adadelta_eps: c.adadelta_eps as f32,
        adadelta_max_step_norm: c.adadelta_max_step_norm as f32,
    }
}

fn local_opts(c: &LocalOptConfig, budget: usize) -> Result<LocalOptOptions, SearchError> {
    let initial_step = (c.initial_step as f32).max(1e-6);
    let opts = LocalOptOptions {
        max_iterations: u32::try_from(c.max_iterations)
            .map_err(|_| SearchError::InvalidConfig("max_iterations exceeds u32"))?,
        max_evaluations: u32::try_from(budget)
            .map_err(|_| SearchError::InvalidConfig("max_evaluations exceeds u32"))?,
        max_line_search_steps: u32::try_from(c.max_line_search_steps)
            .map_err(|_| SearchError::InvalidConfig("max_line_search_steps exceeds u32"))?,
        gradient_tolerance: (c.gradient_tolerance as f32).max(1e-7),
        initial_step,
        min_step: (c.min_step as f32).max(1e-10).min(initial_step),
        armijo_c1: c.armijo_c1 as f32,
        backtrack_factor: c.backtrack_factor as f32,
        max_chart_rotation_rad: (c.rotation_chart_radius as f32).min(3.13),
    };
    opts.validate()
        .map_err(|_| SearchError::InvalidConfig("CUDA local optimizer options invalid"))?;
    Ok(opts)
}

/// Batched local-solve evaluator over one backend's workspace and grid.
struct GpuEvaluator<'a> {
    system: &'a MolecularSystem,
    grid: &'a GpuReceptorGrid,
    workspace: RefCell<GpuLocalOptWorkspace>,
    heavy_indices: &'a [usize],
    kernel_ms: Cell<f64>,
    evaluations: Cell<usize>,
    ptx_source: RefCell<String>,
    last_error: RefCell<Option<String>>,
}

impl PoseSearchEvaluator for GpuEvaluator<'_> {
    fn active_torsions(&self) -> usize {
        self.system.kinematics.joints().len()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy_indices
    }

    fn evaluate_pose(&self, _pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        Err(EvalError::InvalidInput(
            "GpuEvaluator executes batched local solves via optimize_batch",
        ))
    }

    fn optimize_batch(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        max_evaluations_per_pose: &[usize],
    ) -> Result<Vec<Result<LocalOptOutcome, SearchError>>, SearchError> {
        if starts.len() != max_evaluations_per_pose.len() {
            return Err(SearchError::InvalidConfig(
                "starts and max_evaluations_per_pose lengths must match",
            ));
        }
        let variant = cuda_variant(config.variant);
        let params = variant_params(config);
        let pivot = self.system.kinematics.pivot_ref();
        let num_atoms = self.system.kinematics.reference_coords().len();
        let mut by_budget: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (idx, &b) in max_evaluations_per_pose.iter().enumerate() {
            if b == 0 {
                return Err(SearchError::InvalidConfig(
                    "max_evaluations budget must be positive",
                ));
            }
            by_budget.entry(b).or_default().push(idx);
        }
        let mut outcomes: Vec<Option<Result<LocalOptOutcome, SearchError>>> =
            (0..starts.len()).map(|_| None).collect();
        for (budget, indices) in by_budget {
            let opts = local_opts(config, budget)?;
            let mut gpu_starts = Vec::with_capacity(indices.len());
            for &idx in &indices {
                let s = &starts[idx];
                s.validate()?;
                let off = s.translation - pivot;
                let q = s.orientation.canonicalize();
                gpu_starts.push(LocalOptPoseF32 {
                    translation: [off.x as f32, off.y as f32, off.z as f32],
                    orientation: [q.w() as f32, q.x() as f32, q.y() as f32, q.z() as f32],
                    torsions: s.torsions.iter().map(|&t| t as f32).collect(),
                });
            }
            let res = self
                .workspace
                .borrow_mut()
                .minimize_batch_with_variant(self.grid, variant, &gpu_starts, opts, params)
                .map_err(|e| {
                    *self.last_error.borrow_mut() = Some(e.to_string());
                    SearchError::Evaluation(EvalError::InvalidInput(
                        "CUDA minimize_batch execution failed",
                    ))
                })?;
            self.kernel_ms
                .set(self.kernel_ms.get() + res.timing.kernel_ms);
            *self.ptx_source.borrow_mut() = res.timing.ptx_source.to_owned();
            if res.results.len() != indices.len() {
                return Err(SearchError::EvaluatorMismatch(
                    "CUDA minimize_batch returned mismatched result count",
                ));
            }
            for (orig, out) in indices.into_iter().zip(res.results) {
                self.evaluations
                    .set(self.evaluations.get() + out.evaluations as usize);
                outcomes[orig] = Some((|| -> Result<LocalOptOutcome, SearchError> {
                    let offset = Vec3::new(
                        f64::from(out.pose.translation[0]),
                        f64::from(out.pose.translation[1]),
                        f64::from(out.pose.translation[2]),
                    );
                    let orientation = UnitQuaternion::new_normalized(
                        f64::from(out.pose.orientation[0]),
                        f64::from(out.pose.orientation[1]),
                        f64::from(out.pose.orientation[2]),
                        f64::from(out.pose.orientation[3]),
                    )?
                    .canonicalize();
                    let torsions = out
                        .pose
                        .torsions
                        .iter()
                        .map(|&t| wrap_angle_pi(f64::from(t)))
                        .collect::<Result<Vec<_>, _>>()?;
                    let mut atom_coords = vec![Vec3::ZERO; num_atoms];
                    self.system.kinematics.apply_pose(
                        &Pose {
                            translation: offset,
                            orientation,
                            torsions: torsions.clone(),
                        },
                        &mut atom_coords,
                    )?;
                    let termination = match out.termination {
                        LocalOptTermination::GradientConverged => {
                            LocalTermination::GradientConverged
                        }
                        LocalOptTermination::BestStateNotConverged => {
                            LocalTermination::BestStateNotConverged
                        }
                        LocalOptTermination::MaximumIterations => {
                            LocalTermination::MaximumIterations
                        }
                        LocalOptTermination::MaximumEvaluations => {
                            LocalTermination::MaximumEvaluations
                        }
                        LocalOptTermination::LineSearchFailed
                        | LocalOptTermination::NumericalFailure => {
                            LocalTermination::LineSearchFailed
                        }
                    };
                    Ok(LocalOptOutcome {
                        pose: Pose {
                            translation: offset + pivot,
                            orientation,
                            torsions,
                        },
                        energy: PoseEnergy {
                            intermolecular: f64::from(out.inter_energy),
                            intramolecular: f64::from(out.intra_energy),
                            box_penalty: f64::from(out.box_penalty),
                            constraint_penalty: 0.0,
                            search_objective: f64::from(out.total_energy),
                        },
                        atom_coords,
                        gradient_norm: f64::from(out.gradient_norm),
                        iterations: out.iterations as usize,
                        evaluations: out.evaluations as usize,
                        termination,
                    })
                })());
            }
        }
        Ok(outcomes
            .into_iter()
            .map(|o| o.expect("all batch entries populated"))
            .collect())
    }
}

// ---------------------------------------------------------------------------
// Per-backend measurements
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Cpp,
    Rust,
}

impl Backend {
    fn as_str(self) -> &'static str {
        match self {
            Self::Cpp => "cpp",
            Self::Rust => "rust",
        }
    }
}

#[derive(Clone, Debug)]
struct GridMetrics {
    htod_ms: f64,
    kernel_ms: f64,
    dtoh_ms: f64,
    ptx_source: String,
}

fn build_grid(
    session: &CudaSession,
    backend: Backend,
    header: FdGridHeaderF32,
    sites: &[FdAtomSiteF32],
    profile: CudaScoringProfile,
) -> Result<(GpuReceptorGrid, GridMetrics), String> {
    let weights = profile.default_weights();
    // One untimed warm-up build absorbs JIT/context first-use cost.
    let build = |s: &CudaSession| match backend {
        Backend::Cpp => s.build_grid_on_device(header, sites, weights, profile),
        Backend::Rust => s.build_grid_on_device_rust(header, sites, weights, profile),
    };
    build(session).map_err(|e| format!("{} grid warm-up failed: {e}", backend.as_str()))?;
    let (grid, t) =
        build(session).map_err(|e| format!("{} grid build failed: {e}", backend.as_str()))?;
    Ok((
        grid,
        GridMetrics {
            htod_ms: t.htod_ms,
            kernel_ms: t.kernel_ms,
            dtoh_ms: t.dtoh_ms,
            ptx_source: t.ptx_source.to_owned(),
        },
    ))
}

fn new_workspace(
    backend: Backend,
    grid: &GpuReceptorGrid,
    desc: &LocalOptLigandDesc,
    profile: CudaScoringProfile,
    chains: usize,
) -> Result<GpuLocalOptWorkspace, String> {
    let w = profile.default_weights();
    match backend {
        Backend::Cpp => GpuLocalOptWorkspace::new(grid, desc, w, chains),
        Backend::Rust => GpuLocalOptWorkspace::new_rust(grid, desc, w, chains),
    }
    .map_err(|e| format!("{} workspace failed: {e}", backend.as_str()))
}

fn start_poses(
    system: &MolecularSystem,
    n: usize,
    seed: u64,
) -> Result<Vec<LocalOptPoseF32>, String> {
    let nt = system.kinematics.joints().len();
    let center_delta = system.search_box.center - system.kinematics.pivot_ref();
    let half = system.search_box.size * 0.25;
    (0..n)
        .map(|chain| {
            let mut rng = Pcg64::from_splitmix(seed, chain as u64);
            let t = [
                (center_delta.x + rng.uniform_range(-half.x, half.x)) as f32,
                (center_delta.y + rng.uniform_range(-half.y, half.y)) as f32,
                (center_delta.z + rng.uniform_range(-half.z, half.z)) as f32,
            ];
            let q = rng.uniform_rotation().map_err(|e| e.to_string())?;
            Ok(LocalOptPoseF32 {
                translation: t,
                orientation: [q.w() as f32, q.x() as f32, q.y() as f32, q.z() as f32],
                torsions: (0..nt)
                    .map(|_| rng.uniform_range(-std::f64::consts::PI, std::f64::consts::PI) as f32)
                    .collect(),
            })
        })
        .collect()
}

/// Maximum absolute pose-parameter difference (quaternion sign-invariant,
/// torsions wrapped to `(-pi, pi]`).
fn pose_delta(a: &LocalOptPoseF32, b: &LocalOptPoseF32) -> f64 {
    let mut d = 0.0f64;
    for k in 0..3 {
        d = d.max(f64::from((a.translation[k] - b.translation[k]).abs()));
    }
    let direct: f64 = (0..4)
        .map(|k| f64::from((a.orientation[k] - b.orientation[k]).abs()))
        .fold(0.0, f64::max);
    let flipped: f64 = (0..4)
        .map(|k| f64::from((a.orientation[k] + b.orientation[k]).abs()))
        .fold(0.0, f64::max);
    d = d.max(direct.min(flipped));
    for (x, y) in a.torsions.iter().zip(&b.torsions) {
        let raw = f64::from(x - y);
        let w =
            (raw + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
        d = d.max(w.abs());
    }
    d
}

#[derive(Clone, Debug, Default)]
struct Agreement {
    local_opt_max_energy_delta: f64,
    local_opt_max_pose_delta: f64,
    grid_eval_max_energy_delta: Option<f64>,
}

fn agreement_check(
    cli: &Cli,
    fx: &Fixture,
    seed: u64,
    cfg: &SearchConfig,
    grids: (&GpuReceptorGrid, &GpuReceptorGrid),
    desc: &LocalOptLigandDesc,
) -> Result<Agreement, String> {
    let profile = cli.scoring.cuda();
    let poses = start_poses(&fx.system, cli.chains, seed)?;
    let variant = cuda_variant(cli.optimizer);
    let params = variant_params(&cfg.local_opt);
    let opts = local_opts(&cfg.local_opt, cli.local_evals).map_err(|e| e.to_string())?;
    let mut ws_cpp = new_workspace(Backend::Cpp, grids.0, desc, profile, cli.chains)?;
    let mut ws_rust = new_workspace(Backend::Rust, grids.1, desc, profile, cli.chains)?;
    // Warm-up launch on each backend before the compared launch.
    ws_cpp
        .minimize_batch_with_variant(grids.0, variant, &poses, opts, params)
        .map_err(|e| format!("cpp warm-up failed: {e}"))?;
    ws_rust
        .minimize_batch_with_variant(grids.1, variant, &poses, opts, params)
        .map_err(|e| format!("rust warm-up failed: {e}"))?;
    let cpp = ws_cpp
        .minimize_batch_with_variant(grids.0, variant, &poses, opts, params)
        .map_err(|e| format!("cpp minimize failed: {e}"))?;
    let rust = ws_rust
        .minimize_batch_with_variant(grids.1, variant, &poses, opts, params)
        .map_err(|e| format!("rust minimize failed: {e}"))?;
    let mut ag = Agreement::default();
    for (c, r) in cpp.results.iter().zip(&rust.results) {
        ag.local_opt_max_energy_delta = ag
            .local_opt_max_energy_delta
            .max(f64::from((c.total_energy - r.total_energy).abs()));
        ag.local_opt_max_pose_delta = ag
            .local_opt_max_pose_delta
            .max(pose_delta(&c.pose, &r.pose));
    }

    if cli.scoring == Scoring::Vina {
        let atoms: Vec<FdLigandAtomTemplateF32> = fx
            .system
            .ligand_sites
            .iter()
            .map(|s| FdLigandAtomTemplateF32 {
                type_id: u32::from(s.xs_type_id),
                radius: s.radius_angstrom as f32,
                flags: u32::from(s.hydrophobic)
                    | (u32::from(s.donor) << 1)
                    | (u32::from(s.acceptor) << 2),
                _pad: 0,
            })
            .collect();
        let pairs: Vec<FdIntraPairU32> = fx
            .system
            .intra_pairs
            .iter()
            .map(|&(a, b)| FdIntraPairU32 {
                atom_a: a as u32,
                atom_b: b as u32,
            })
            .collect();
        let num_atoms = fx.system.kinematics.reference_coords().len();
        let mut coords = Vec::with_capacity(poses.len() * atoms.len());
        for p in &poses {
            let pose = Pose {
                translation: Vec3::new(
                    f64::from(p.translation[0]),
                    f64::from(p.translation[1]),
                    f64::from(p.translation[2]),
                ),
                orientation: UnitQuaternion::new_normalized(
                    f64::from(p.orientation[0]),
                    f64::from(p.orientation[1]),
                    f64::from(p.orientation[2]),
                    f64::from(p.orientation[3]),
                )
                .map_err(|e| e.to_string())?,
                torsions: p.torsions.iter().map(|&t| f64::from(t)).collect(),
            };
            let mut all = vec![Vec3::ZERO; num_atoms];
            fx.system
                .kinematics
                .apply_pose(&pose, &mut all)
                .map_err(|e| e.to_string())?;
            for s in &fx.system.ligand_sites {
                let v = all[s.atom_index];
                coords.push(FdVec3F32 {
                    x: v.x as f32,
                    y: v.y as f32,
                    z: v.z as f32,
                    _pad: 0.0,
                });
            }
        }
        let w = profile.default_weights();
        let m = GridKernelMapping::WarpPerPose;
        let c = evaluate_poses_grid_gpu(grids.0, &atoms, &pairs, w, &coords, poses.len(), m)
            .map_err(|e| format!("cpp grid eval failed: {e}"))?;
        let r = evaluate_poses_grid_rust(grids.1, &atoms, &pairs, w, &coords, poses.len(), m)
            .map_err(|e| format!("rust grid eval failed: {e}"))?;
        ag.grid_eval_max_energy_delta = Some(
            c.outputs
                .iter()
                .zip(&r.outputs)
                .map(|(a, b)| f64::from((a.total_energy - b.total_energy).abs()))
                .fold(0.0, f64::max),
        );
    }
    Ok(ag)
}

fn run_mc(
    cli: &Cli,
    fx: &Fixture,
    cfg: &SearchConfig,
    backend: Backend,
    grid: &GpuReceptorGrid,
    desc: &LocalOptLigandDesc,
) -> Result<McMetrics, String> {
    let ws = new_workspace(backend, grid, desc, cli.scoring.cuda(), cli.chains)?;
    let ev = GpuEvaluator {
        system: &fx.system,
        grid,
        workspace: RefCell::new(ws),
        heavy_indices: &fx.heavy_indices,
        kernel_ms: Cell::new(0.0),
        evaluations: Cell::new(0),
        ptx_source: RefCell::new(String::new()),
        last_error: RefCell::new(None),
    };
    let start = Instant::now();
    let result = run_mc_search(&ev, cfg).map_err(|e| {
        let detail = ev.last_error.borrow().clone().unwrap_or_default();
        format!("{} MC search failed: {e} {detail}", backend.as_str())
    })?;
    let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
    let ptx_source = ev.ptx_source.borrow().clone();
    let evaluations = result.accounting.total_joint_evaluations;
    let top = result.candidates.first();
    let rmsd = |c: &fd_optim::mc_search::CandidatePose| {
        direct_rmsd(&c.heavy_coords, &fx.crystal_heavy).ok()
    };
    Ok(McMetrics {
        wall_ms,
        kernel_ms: ev.kernel_ms.get(),
        evaluations,
        evals_per_sec: if wall_ms > 0.0 {
            evaluations as f64 / (wall_ms / 1000.0)
        } else {
            0.0
        },
        top1_score: top.map(|c| c.energy.search_objective),
        top1_raw_rmsd_a: top.and_then(rmsd),
        best_direct_rmsd_a: result
            .candidates
            .iter()
            .filter_map(rmsd)
            .min_by(|a, b| a.total_cmp(b)),
        feasible: top.is_some_and(|c| c.feasible),
        ptx_source,
    })
}

#[derive(Clone, Debug)]
struct McChunkMetrics {
    wall_ms: f64,
    kernel_ms: f64,
    evaluations: u64,
    best_total_energy: Option<f64>,
}

fn run_mc_chunk_rust(
    cli: &Cli,
    fx: &Fixture,
    cfg: &SearchConfig,
    seed: u64,
    grid: &GpuReceptorGrid,
    desc: &LocalOptLigandDesc,
) -> Result<McChunkMetrics, String> {
    let profile = cli.scoring.cuda();
    let mut ws = GpuMcWorkspace::new_rust(grid, desc, profile.default_weights(), cli.chains)
        .map_err(|e| format!("rust MC workspace failed: {e}"))?;
    let poses = start_poses(&fx.system, cli.chains, seed)?;
    let opts = McChunkOptions {
        optimizer: cuda_variant(cli.optimizer),
        local_opt: local_opts(&cfg.local_opt, cli.local_evals).map_err(|e| e.to_string())?,
        local_opt_params: variant_params(&cfg.local_opt),
        chunk_steps: u32::try_from(cli.steps).map_err(|_| "--steps exceeds u32")?,
        temperature_energy: MC_TEMP_KCAL_MOL as f32,
        ..McChunkOptions::default()
    };
    ws.init_chains(&poses, seed, fx.ligand_hash, None)
        .map_err(|e| format!("rust MC warm-up init failed: {e}"))?;
    ws.run_chunk(grid, opts)
        .map_err(|e| format!("rust MC warm-up chunk failed: {e}"))?;
    let init_ms = ws
        .init_chains(&poses, seed, fx.ligand_hash, None)
        .map_err(|e| format!("rust MC init failed: {e}"))?;
    let out = ws
        .run_chunk(grid, opts)
        .map_err(|e| format!("rust MC chunk failed: {e}"))?;
    Ok(McChunkMetrics {
        wall_ms: init_ms + out.total_ms,
        kernel_ms: out.kernel_ms,
        evaluations: out.total_evaluations,
        best_total_energy: out
            .best_feasible_chain
            .map(|i| f64::from(out.chains[i].state.best_total_energy)),
    })
}

// ---------------------------------------------------------------------------
// Orchestration and reporting
// ---------------------------------------------------------------------------

struct CaseGrids {
    cpp: GridMetrics,
    rust: GridMetrics,
}

struct RunRecord {
    case: String,
    seed: u64,
    agreement: Option<Agreement>,
    cpp: Option<McMetrics>,
    rust: Option<McMetrics>,
    mc_chunk: Option<McChunkMetrics>,
    errors: Vec<String>,
}

struct CaseRecord {
    case: String,
    grids: Option<CaseGrids>,
    error: Option<String>,
    runs: Vec<RunRecord>,
}

fn run_case(cli: &Cli, session: &CudaSession, id: &str) -> CaseRecord {
    let mut rec = CaseRecord {
        case: id.to_owned(),
        grids: None,
        error: None,
        runs: Vec::new(),
    };
    let setup = (|| -> Result<_, String> {
        let fx = load_fixture(cli, id)?;
        let header = grid_header(&fx.system, cli.spacing)?;
        let sites = receptor_sites(&fx.system, cli.scoring.cuda())?;
        let desc = ligand_desc(&fx, cli.scoring)?;
        let (g_cpp, m_cpp) = build_grid(session, Backend::Cpp, header, &sites, cli.scoring.cuda())?;
        let (g_rust, m_rust) =
            build_grid(session, Backend::Rust, header, &sites, cli.scoring.cuda())?;
        Ok((fx, desc, g_cpp, g_rust, m_cpp, m_rust))
    })();
    let (fx, desc, g_cpp, g_rust, m_cpp, m_rust) = match setup {
        Ok(v) => v,
        Err(e) => {
            rec.error = Some(e);
            return rec;
        }
    };
    rec.grids = Some(CaseGrids {
        cpp: m_cpp,
        rust: m_rust,
    });
    for &seed in &cli.seeds {
        let mut run = RunRecord {
            case: id.to_owned(),
            seed,
            agreement: None,
            cpp: None,
            rust: None,
            mc_chunk: None,
            errors: Vec::new(),
        };
        match search_config(cli, &fx, seed) {
            Err(e) => run.errors.push(e),
            Ok(cfg) => {
                match agreement_check(cli, &fx, seed, &cfg, (&g_cpp, &g_rust), &desc) {
                    Ok(a) => run.agreement = Some(a),
                    Err(e) => run.errors.push(format!("agreement: {e}")),
                }
                // Warm-up MC launch per backend so JIT/first-use cost is excluded.
                for (backend, grid) in [(Backend::Cpp, &g_cpp), (Backend::Rust, &g_rust)] {
                    if let Err(e) = run_mc(cli, &fx, &cfg, backend, grid, &desc) {
                        run.errors.push(format!("warm-up: {e}"));
                        continue;
                    }
                    match run_mc(cli, &fx, &cfg, backend, grid, &desc) {
                        Ok(m) => match backend {
                            Backend::Cpp => run.cpp = Some(m),
                            Backend::Rust => run.rust = Some(m),
                        },
                        Err(e) => run.errors.push(e),
                    }
                }
                if cli.include_mc_chunk {
                    match run_mc_chunk_rust(cli, &fx, &cfg, seed, &g_rust, &desc) {
                        Ok(m) => run.mc_chunk = Some(m),
                        Err(e) => run.errors.push(e),
                    }
                }
            }
        }
        rec.runs.push(run);
    }
    rec
}

fn fmt_opt(v: Option<f64>, prec: usize) -> String {
    v.map_or_else(|| "n/a".to_owned(), |x| format!("{x:.prec$}"))
}

fn print_report(cli: &Cli, device: &str, cases: &[CaseRecord], agg: &Aggregate) {
    println!(
        "CR-08 cpp vs rust | device={device} scoring={} optimizer={} chains={} steps={} local_evals={} spacing={}",
        cli.scoring.as_str(),
        cli.optimizer.as_str(),
        cli.chains,
        cli.steps,
        cli.local_evals,
        cli.spacing
    );
    for c in cases {
        if let Some(e) = &c.error {
            println!("[{}] FAILED setup: {e}", c.case);
            continue;
        }
        if let Some(g) = &c.grids {
            for (name, m) in [("cpp", &g.cpp), ("rust", &g.rust)] {
                println!(
                    "[{}] grid {name:<4} htod={:.3}ms kernel={:.3}ms dtoh={:.3}ms ptx={}",
                    c.case, m.htod_ms, m.kernel_ms, m.dtoh_ms, m.ptx_source
                );
            }
        }
        for r in &c.runs {
            if let Some(a) = &r.agreement {
                println!(
                    "[{} s{}] agreement: local_opt dE={:.3e} dpose={:.3e} grid_eval dE={}",
                    r.case,
                    r.seed,
                    a.local_opt_max_energy_delta,
                    a.local_opt_max_pose_delta,
                    a.grid_eval_max_energy_delta
                        .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.3e}"))
                );
            }
            for (name, m) in [("cpp", &r.cpp), ("rust", &r.rust)] {
                match m {
                    Some(m) => println!(
                        "[{} s{}] mc {name:<4} wall={:.2}ms kernel={:.2}ms evals={} ({:.0}/s) top1={} rmsd={} best_rmsd={} feasible={} ptx={}",
                        r.case,
                        r.seed,
                        m.wall_ms,
                        m.kernel_ms,
                        m.evaluations,
                        m.evals_per_sec,
                        fmt_opt(m.top1_score, 4),
                        fmt_opt(m.top1_raw_rmsd_a, 3),
                        fmt_opt(m.best_direct_rmsd_a, 3),
                        m.feasible,
                        m.ptx_source
                    ),
                    None => println!("[{} s{}] mc {name}: FAILED", r.case, r.seed),
                }
            }
            if let Some(m) = &r.mc_chunk {
                println!(
                    "[{} s{}] mc-chunk rust-only: wall={:.2}ms kernel={:.2}ms evals={} best_E={}",
                    r.case,
                    r.seed,
                    m.wall_ms,
                    m.kernel_ms,
                    m.evaluations,
                    fmt_opt(m.best_total_energy, 4)
                );
            }
            for e in &r.errors {
                println!("[{} s{}] ERROR: {e}", r.case, r.seed);
            }
        }
    }
    println!(
        "--- aggregate ({} runs, {} paired) ---",
        agg.total_runs, agg.paired_runs
    );
    println!(
        "wall ratio cpp/rust: geomean={} median={}",
        fmt_opt(agg.wall_ratio_geomean, 3),
        fmt_opt(agg.wall_ratio_median, 3)
    );
    println!(
        "kernel ratio cpp/rust: geomean={} median={}",
        fmt_opt(agg.kernel_ratio_geomean, 3),
        fmt_opt(agg.kernel_ratio_median, 3)
    );
    println!(
        "max |top1 score delta|={}  success@{SUCCESS_RMSD_ANGSTROM}A: cpp={}/{} rust={}/{}",
        fmt_opt(agg.max_top1_score_delta, 4),
        agg.cpp_success,
        agg.total_runs,
        agg.rust_success,
        agg.total_runs
    );
    println!(
        "note: ratio > 1 means rust is faster; a run alone does not establish the CR-08 gate."
    );
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_num(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x}"),
        _ => "null".to_owned(),
    }
}

fn json_mc(m: &Option<McMetrics>) -> String {
    match m {
        None => "null".to_owned(),
        Some(m) => format!(
            "{{\"wall_ms\":{},\"kernel_ms\":{},\"evaluations\":{},\"evals_per_sec\":{},\"top1_score\":{},\"top1_raw_rmsd_a\":{},\"best_direct_rmsd_a\":{},\"best_sym_note\":{},\"feasible\":{},\"ptx_source\":{}}}",
            json_num(Some(m.wall_ms)),
            json_num(Some(m.kernel_ms)),
            m.evaluations,
            json_num(Some(m.evals_per_sec)),
            json_num(m.top1_score),
            json_num(m.top1_raw_rmsd_a),
            json_num(m.best_direct_rmsd_a),
            json_str(BEST_SYM_NOTE),
            m.feasible,
            json_str(&m.ptx_source)
        ),
    }
}

fn json_grid(m: &GridMetrics) -> String {
    format!(
        "{{\"htod_ms\":{},\"kernel_ms\":{},\"dtoh_ms\":{},\"ptx_source\":{}}}",
        json_num(Some(m.htod_ms)),
        json_num(Some(m.kernel_ms)),
        json_num(Some(m.dtoh_ms)),
        json_str(&m.ptx_source)
    )
}

fn format_json(cli: &Cli, device: &str, cases: &[CaseRecord], agg: &Aggregate) -> String {
    let mut o = String::new();
    let _ = write!(
        o,
        "{{\"schema\":\"cr08-rust-vs-cpp-v1\",\"device\":{},\"scoring\":{},\"optimizer\":{},\"chains\":{},\"steps\":{},\"local_evals\":{},\"spacing\":{},\"cases\":[",
        json_str(device),
        json_str(cli.scoring.as_str()),
        json_str(cli.optimizer.as_str()),
        cli.chains,
        cli.steps,
        cli.local_evals,
        cli.spacing
    );
    for (ci, c) in cases.iter().enumerate() {
        if ci > 0 {
            o.push(',');
        }
        let _ = write!(
            o,
            "{{\"case\":{},\"error\":{}",
            json_str(&c.case),
            c.error
                .as_deref()
                .map_or_else(|| "null".to_owned(), json_str)
        );
        if let Some(g) = &c.grids {
            let _ = write!(
                o,
                ",\"grid_cpp\":{},\"grid_rust\":{}",
                json_grid(&g.cpp),
                json_grid(&g.rust)
            );
        }
        o.push_str(",\"runs\":[");
        for (ri, r) in c.runs.iter().enumerate() {
            if ri > 0 {
                o.push(',');
            }
            let ag = r.agreement.as_ref().map_or_else(
                || "null".to_owned(),
                |a| {
                    format!(
                        "{{\"local_opt_max_energy_delta\":{},\"local_opt_max_pose_delta\":{},\"grid_eval_max_energy_delta\":{}}}",
                        json_num(Some(a.local_opt_max_energy_delta)),
                        json_num(Some(a.local_opt_max_pose_delta)),
                        json_num(a.grid_eval_max_energy_delta)
                    )
                },
            );
            let chunk = r.mc_chunk.as_ref().map_or_else(
                || "null".to_owned(),
                |m| {
                    format!(
                        "{{\"wall_ms\":{},\"kernel_ms\":{},\"evaluations\":{},\"best_total_energy\":{}}}",
                        json_num(Some(m.wall_ms)),
                        json_num(Some(m.kernel_ms)),
                        m.evaluations,
                        json_num(m.best_total_energy)
                    )
                },
            );
            let errors: Vec<String> = r.errors.iter().map(|e| json_str(e)).collect();
            let _ = write!(
                o,
                "{{\"seed\":{},\"agreement\":{ag},\"cpp\":{},\"rust\":{},\"rust_mc_chunk\":{chunk},\"errors\":[{}]}}",
                r.seed,
                json_mc(&r.cpp),
                json_mc(&r.rust),
                errors.join(",")
            );
        }
        o.push_str("]}");
    }
    let _ = writeln!(
        o,
        "],\"aggregate\":{{\"total_runs\":{},\"paired_runs\":{},\"wall_ratio_geomean\":{},\"wall_ratio_median\":{},\"kernel_ratio_geomean\":{},\"kernel_ratio_median\":{},\"max_top1_score_delta\":{},\"success_rmsd_a\":{},\"cpp_success\":{},\"rust_success\":{}}}}}",
        agg.total_runs,
        agg.paired_runs,
        json_num(agg.wall_ratio_geomean),
        json_num(agg.wall_ratio_median),
        json_num(agg.kernel_ratio_geomean),
        json_num(agg.kernel_ratio_median),
        json_num(agg.max_top1_score_delta),
        SUCCESS_RMSD_ANGSTROM,
        agg.cpp_success,
        agg.rust_success
    );
    o
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("--json path has no file name")?;
    let tmp = path.with_file_name(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&tmp, text).map_err(|e| format!("{}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cli = match parse_args(&args) {
        Ok(Parsed::Help) => {
            print!("{}", usage());
            return;
        }
        Ok(Parsed::Run(c)) => *c,
        Err(e) => {
            eprintln!("error: {e}\n\n{}", usage());
            std::process::exit(2);
        }
    };
    let session = match CudaSession::new(cli.device) {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "error: CUDA session on device {} failed: {e} (no CPU fallback)",
                cli.device
            );
            std::process::exit(1);
        }
    };
    let device = fd_cuda::probe_cuda_devices()
        .ok()
        .and_then(|d| d.into_iter().find(|d| d.ordinal == cli.device))
        .map_or_else(|| format!("ordinal {}", cli.device), |d| d.name);
    let cases: Vec<CaseRecord> = cli
        .cases
        .iter()
        .map(|id| run_case(&cli, &session, id))
        .collect();
    let mut pairs = Vec::new();
    for c in &cases {
        if c.error.is_some() {
            pairs.extend(cli.seeds.iter().map(|_| (None, None)));
        }
        for r in &c.runs {
            pairs.push((r.cpp.clone(), r.rust.clone()));
        }
    }
    let agg = aggregate(&pairs);
    print_report(&cli, &device, &cases, &agg);
    if let Some(path) = &cli.json {
        if let Err(e) = write_atomic(path, &format_json(&cli, &device, &cases, &agg)) {
            eprintln!("error: cannot write JSON: {e}");
            std::process::exit(1);
        }
    }
    let failed = cases
        .iter()
        .any(|c| c.error.is_some() || c.runs.iter().any(|r| !r.errors.is_empty()));
    if failed {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    fn run(list: &[&str]) -> Result<Cli, String> {
        match parse_args(&args(list))? {
            Parsed::Run(c) => Ok(*c),
            Parsed::Help => Err("help".into()),
        }
    }

    fn metrics(wall: f64, kernel: f64, score: f64, rmsd: f64) -> McMetrics {
        McMetrics {
            wall_ms: wall,
            kernel_ms: kernel,
            evaluations: 1,
            evals_per_sec: 1.0,
            top1_score: Some(score),
            top1_raw_rmsd_a: Some(rmsd),
            best_direct_rmsd_a: Some(rmsd),
            feasible: true,
            ptx_source: "x".into(),
        }
    }

    #[test]
    fn defaults() {
        let c = run(&[]).unwrap();
        assert_eq!(c.cases, ["3ptb", "1stp", "1hsg", "10gs"]);
        assert_eq!(c.seeds, [42, 43, 44]);
        assert_eq!(c.scoring, Scoring::Vina);
        assert_eq!(c.optimizer, OptimizerVariant::Opt00Bfgs);
        assert_eq!(
            (c.chains, c.steps, c.local_evals, c.device),
            (8, 16, 128, 0)
        );
        assert_eq!(c.spacing, 0.375);
        assert_eq!(c.fixtures, PathBuf::from("fixtures/pdb_complexes"));
        assert!(!c.include_mc_chunk && c.json.is_none());
    }

    #[test]
    fn overrides() {
        let c = run(&[
            "--cases",
            "3ptb",
            "--seeds",
            "1,2",
            "--scoring",
            "vinardo",
            "--optimizer",
            "opt01",
            "--chains",
            "4",
            "--steps",
            "2",
            "--local-evals",
            "10",
            "--spacing",
            "0.5",
            "--device",
            "1",
            "--include-mc-chunk",
            "--json",
            "/tmp/x.json",
            "--fixtures",
            "f",
        ])
        .unwrap();
        assert_eq!(c.cases, ["3ptb"]);
        assert_eq!(c.seeds, [1, 2]);
        assert_eq!(c.scoring, Scoring::Vinardo);
        assert_eq!(c.optimizer, OptimizerVariant::Opt01Lbfgs);
        assert_eq!((c.chains, c.steps, c.local_evals, c.device), (4, 2, 10, 1));
        assert!(c.include_mc_chunk);
        assert_eq!(c.json, Some(PathBuf::from("/tmp/x.json")));
    }

    #[test]
    fn help_and_validation() {
        assert_eq!(parse_args(&args(&["--help"])), Ok(Parsed::Help));
        for bad in [
            vec!["--bogus"],
            vec!["--chains", "0"],
            vec!["--steps", "x"],
            vec!["--seeds", "1,1"],
            vec!["--seeds", "1,,2"],
            vec!["--cases", "a/b"],
            vec!["--scoring", "gnina"],
            vec!["--optimizer", "opt09"],
            vec!["--spacing", "0"],
            vec!["--spacing", "nan"],
            vec!["--device", "-1"],
            vec!["--local-evals"],
            vec!["--chains", "4", "--chains", "5"],
            vec!["--optimizer", "opt02", "--include-mc-chunk"],
            vec!["--local-evals", "4294967296"],
        ] {
            assert!(run(&bad).is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn ratio_and_stats() {
        assert_eq!(ratio(2.0, 1.0), Some(2.0));
        assert_eq!(ratio(1.0, 0.0), None);
        assert_eq!(ratio(f64::NAN, 1.0), None);
        assert!((geomean(&[1.0, 4.0]).unwrap() - 2.0).abs() < 1e-12);
        assert_eq!(geomean(&[]), None);
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[1.0, 2.0, 3.0, 4.0]), Some(2.5));
    }

    #[test]
    fn aggregate_counts_failures_in_denominator() {
        let pairs = vec![
            (
                Some(metrics(20.0, 10.0, -7.0, 1.0)),
                Some(metrics(10.0, 5.0, -7.5, 1.5)),
            ),
            (
                Some(metrics(10.0, 4.0, -6.0, 3.0)),
                Some(metrics(20.0, 4.0, -6.0, 2.5)),
            ),
            (Some(metrics(5.0, 1.0, -5.0, 1.0)), None),
            (None, None),
        ];
        let a = aggregate(&pairs);
        assert_eq!((a.total_runs, a.paired_runs), (4, 2));
        assert!((a.wall_ratio_geomean.unwrap() - 1.0).abs() < 1e-12);
        assert!((a.wall_ratio_median.unwrap() - 1.25).abs() < 1e-12);
        assert!((a.kernel_ratio_geomean.unwrap() - 2.0_f64.sqrt()).abs() < 1e-12);
        assert!((a.max_top1_score_delta.unwrap() - 0.5).abs() < 1e-12);
        assert_eq!((a.cpp_success, a.rust_success), (2, 1));
    }

    #[test]
    fn pose_delta_wraps_and_ignores_quaternion_sign() {
        let a = LocalOptPoseF32 {
            translation: [0.0; 3],
            orientation: [1.0, 0.0, 0.0, 0.0],
            torsions: vec![3.1],
        };
        let b = LocalOptPoseF32 {
            translation: [0.1, 0.0, 0.0],
            orientation: [-1.0, 0.0, 0.0, 0.0],
            torsions: vec![-3.1],
        };
        let d = pose_delta(&a, &b);
        assert!((d - 0.1).abs() < 1e-6, "{d}");
    }

    #[test]
    fn json_escaping() {
        assert_eq!(json_str("a\"b\\\n"), "\"a\\\"b\\\\\\n\"");
        assert_eq!(json_num(Some(f64::NAN)), "null");
    }
}
