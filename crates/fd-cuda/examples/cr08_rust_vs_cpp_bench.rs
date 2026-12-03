//! CR-08 Rust CUDA Blackwell benchmark. The filename preserves historical links.
//!
//! Runs host Monte Carlo with bundled Rust CUDA local solves and a single-threaded
//! CPU FP64 grid reference. Each pair shares the fixture, scoring profile, raw
//! starts, seed and effort limits. Local convergence and MC trajectories can
//! differ. Grid/session/workspace setup and FP64 rescoring are outside search wall
//! time. GPU event timing covers only local solve kernels during the search.
//! CPU builds ligand-active grid types and CUDA builds all probe types. Rust CUDA
//! grid values and local solves use FP32, with FP64 accumulation at grid build.
//!
//! From the repository root:
//!   export CARGO_TARGET_DIR=/tmp/fd-target-o17 PYTHONDONTWRITEBYTECODE=1
//!   flock /tmp/fd-gpu-bench.lock cargo run --release --locked --offline -p fd-cuda \
//!     --target-dir "$CARGO_TARGET_DIR/cuda-examples" --example cr08_rust_vs_cpp_bench -- \
//!     --cases 3ptb --seeds 42 --chains 2 --steps 2 --local-evals 32 --spacing 1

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
    CudaDeviceInfo, CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession, FdAtomSiteF32,
    FdGridHeaderF32, FdIntraPairU32, FdLocalOptAtomF32, GpuLocalOptWorkspace, GpuReceptorGrid,
    LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32, LocalOptTermination,
    LocalOptVariantParams, TorsionJointDesc, FD_LBFGS_MAX_HISTORY, FD_NO_XS_TYPE, MAX_GRID_VALUES,
};
use fd_optim::mc_search::{
    run_mc_search, LocalOptConfig, LocalOptOutcome, LocalTermination, McSearchResult,
    OptimizerVariant, Pcg64, PoseEnergy, PoseEvaluation, PoseSearchEvaluator, SearchAccounting,
    SearchBoxBounds, SearchConfig, SearchError, SearchStopReason,
};
use fd_optim::rmsd::{direct_rmsd, DEFAULT_RMSD_CUTOFF_ANGSTROM};
use fd_optim::MAX_BFGS_DIMENSION;
use fd_scoring::{
    GridEvalScratch, MolecularSystem, PreparedGridEvaluator, ReceptorGrid, ScoringProfileId,
    SearchBox, VinaPairScorer, XsSiteTemplate, XS_TYPE_COUNT,
};

const DEFAULT_CASES: &str = "3ptb,1stp,1hsg,10gs";
const DEFAULT_SEEDS: &str = "42,43,44";
const MC_TEMP_KCAL_MOL: f64 = 1.2;
const FEASIBILITY_BOX_TOLERANCE_ANGSTROM: f64 = 1e-3;
const SUCCESS_RMSD_ANGSTROM: f64 = 2.0;
const RUST_PTX_SOURCE: &str = "rust-bundled";
const RUST_PTX: &[u8] = include_bytes!("../../../kernels/rust-ptx/fd_cuda_kernels.ptx");
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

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
    json: Option<PathBuf>,
}

#[derive(Debug, PartialEq)]
enum Parsed {
    Help,
    Run(Box<Cli>),
}

fn usage() -> String {
    format!(
        "CR-08 Blackwell benchmark: Rust CUDA host MC vs single-thread CPU FP64 host MC\n\n\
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
        json: values.get("--json").map(PathBuf::from),
    })))
}

struct Fixture {
    system: MolecularSystem,
    ligand: PreparedMolecule,
    heavy_indices: Vec<usize>,
    crystal_heavy: Vec<Vec3>,
    search_box: SearchBox,
    ligand_hash: u64,
    receptor_sha256: String,
    receptor_typing_policy: String,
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
    if crystal_heavy.len() != heavy_indices.len() {
        return Err(format!(
            "{id}: crystal and prepared ligand heavy-atom counts differ"
        ));
    }
    let ligand_hash = u64::from_str_radix(
        ligand
            .provenance
            .input_sha256
            .get(..16)
            .ok_or("short ligand hash")?,
        16,
    )
    .map_err(|e| format!("{id}: invalid ligand hash: {e}"))?;
    Ok(Fixture {
        system,
        ligand,
        heavy_indices,
        crystal_heavy,
        search_box,
        ligand_hash,
        receptor_sha256: receptor.provenance.input_sha256,
        receptor_typing_policy: receptor.provenance.typing_policy,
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

fn search_config(cli: &Cli, fx: &Fixture, seed: u64) -> Result<SearchConfig, String> {
    let mut bounds = SearchBoxBounds::new(fx.search_box.center, fx.search_box.size)
        .map_err(|e| e.to_string())?;
    bounds.feasibility_tolerance_angstrom = FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
    let mut cfg = SearchConfig::new(bounds);
    cfg.seed = seed;
    cfg.ligand_identity_hash = fx.ligand_hash;
    cfg.num_chains = cli.chains;
    cfg.max_init_retries_per_chain = 0;
    cfg.initial_poses = Some(
        (0..cli.chains)
            .map(|chain| {
                let mut rng = Pcg64::from_splitmix(seed ^ fx.ligand_hash, chain as u64);
                let half = fx.search_box.size * 0.25;
                let translation = fx.search_box.center
                    + Vec3::new(
                        rng.uniform_range(-half.x, half.x),
                        rng.uniform_range(-half.y, half.y),
                        rng.uniform_range(-half.z, half.z),
                    );
                Ok(Pose {
                    translation,
                    orientation: rng.uniform_rotation().map_err(|e| e.to_string())?,
                    torsions: fx
                        .system
                        .kinematics
                        .joints()
                        .iter()
                        .map(|_| rng.uniform_range(-std::f64::consts::PI, std::f64::consts::PI))
                        .collect(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?,
    );
    cfg.proposals_per_chain = cli.steps;
    cfg.temperature_energy = MC_TEMP_KCAL_MOL;
    cfg.archive_capacity = 64;
    cfg.archive_rmsd_cutoff = DEFAULT_RMSD_CUTOFF_ANGSTROM;
    cfg.energy_window = None;
    cfg.num_modes = 9;
    cfg.local_opt.variant = cli.optimizer;
    cfg.local_opt.max_evaluations = cli.local_evals;
    cfg.local_opt.max_iterations = cli.local_evals;
    cfg.local_opt.lbfgs_history = FD_LBFGS_MAX_HISTORY as usize;
    cfg.local_opt.rotation_chart_radius = f64::from(3.13_f32);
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
        lbfgs_history: c.lbfgs_history as u32,
        cautious_eps: c.cautious_eps as f32,
        curvature_c2: c.curvature_c2 as f32,
        max_step: LocalOptVariantParams::default().max_step,
        adadelta_rho: c.adadelta_rho as f32,
        adadelta_eps: c.adadelta_eps as f32,
        adadelta_max_step_norm: c.adadelta_max_step_norm as f32,
    }
}

fn local_opts(c: &LocalOptConfig, budget: usize) -> Result<LocalOptOptions, SearchError> {
    let opts = LocalOptOptions {
        max_iterations: u32::try_from(c.max_iterations)
            .map_err(|_| SearchError::InvalidConfig("max_iterations exceeds u32"))?,
        max_evaluations: u32::try_from(budget)
            .map_err(|_| SearchError::InvalidConfig("max_evaluations exceeds u32"))?,
        max_line_search_steps: u32::try_from(c.max_line_search_steps)
            .map_err(|_| SearchError::InvalidConfig("max_line_search_steps exceeds u32"))?,
        gradient_tolerance: c.gradient_tolerance as f32,
        initial_step: c.initial_step as f32,
        min_step: c.min_step as f32,
        armijo_c1: c.armijo_c1 as f32,
        backtrack_factor: c.backtrack_factor as f32,
        max_chart_rotation_rad: c.rotation_chart_radius as f32,
    };
    opts.validate()
        .map_err(|_| SearchError::InvalidConfig("CUDA local optimizer options invalid"))?;
    Ok(opts)
}

/// Batched Rust CUDA local solves for the shared host MC controller.
struct GpuEvaluator<'a> {
    system: &'a MolecularSystem,
    grid: &'a GpuReceptorGrid,
    workspace: RefCell<GpuLocalOptWorkspace>,
    heavy_indices: &'a [usize],
    kernel_ms: Cell<f64>,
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
            if res.timing.ptx_source != RUST_PTX_SOURCE {
                return Err(SearchError::EvaluatorMismatch(
                    "expected bundled Rust CUDA local optimizer",
                ));
            }
            if res.results.len() != indices.len() {
                return Err(SearchError::EvaluatorMismatch(
                    "CUDA minimize_batch returned mismatched result count",
                ));
            }
            for (orig, out) in indices.into_iter().zip(res.results) {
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

struct CpuEvaluator<'a> {
    prepared: PreparedGridEvaluator<'a>,
    heavy_indices: &'a [usize],
    scratch: RefCell<GridEvalScratch>,
}

impl PoseSearchEvaluator for CpuEvaluator<'_> {
    fn active_torsions(&self) -> usize {
        self.prepared.system().kinematics.joints().len()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy_indices
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        // Search stores the absolute pivot position; kinematics takes an offset.
        let mut shifted = pose.clone();
        shifted.translation = pose.translation - self.prepared.system().kinematics.pivot_ref();
        let mut scratch = self.scratch.borrow_mut();
        let view = self
            .prepared
            .evaluate_pose_with_scratch(&shifted, &mut scratch)?;
        let b = view.breakdown;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                intermolecular: b.intermolecular,
                intramolecular: b.intramolecular,
                box_penalty: b.box_penalty,
                constraint_penalty: b.constraint_penalty,
                search_objective: b.search_objective,
            },
            atom_coords: view.atom_coords.to_vec(),
            param_gradient: view.param_gradient.to_vec(),
        })
    }
}

fn build_cpu_grid(fx: &Fixture, spacing: f64) -> Result<ReceptorGrid, String> {
    ReceptorGrid::build_for_ligand_types(
        &fx.system,
        &fx.receptor_sha256,
        &fx.receptor_typing_policy,
        spacing,
        fx.system.scoring_profile(),
        1,
    )
    .map_err(|e| format!("CPU FP64 grid build: {e}"))
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

struct SearchMetrics {
    wall_ms: f64,
    cuda_local_kernel_ms: Option<f64>,
    accounting: SearchAccounting,
    stop_reason: SearchStopReason,
    returned_modes: usize,
    top1_objective: Option<f64>,
    top1_fp64_grid_objective: Option<f64>,
    top1_direct_rmsd_a: Option<f64>,
    best_returned_direct_rmsd_a: Option<f64>,
}

impl SearchMetrics {
    fn success(&self) -> bool {
        self.top1_direct_rmsd_a
            .is_some_and(|rmsd| rmsd <= SUCCESS_RMSD_ANGSTROM)
    }
}

/// Evaluate each backend's top-ranked pose on the same CPU FP64 grid after timing.
fn search_metrics(
    result: McSearchResult,
    wall_ms: f64,
    cuda_local_kernel_ms: Option<f64>,
    cpu: &CpuEvaluator<'_>,
    crystal: &[Vec3],
) -> Result<SearchMetrics, String> {
    let top = result.candidates.first();
    let rmsds = result
        .candidates
        .iter()
        .map(|candidate| direct_rmsd(&candidate.heavy_coords, crystal))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("direct heavy-atom RMSD: {e}"))?;
    let fp64 = top
        .map(|candidate| {
            cpu.evaluate_pose(&candidate.pose)
                .map(|ev| ev.energy.search_objective)
        })
        .transpose()
        .map_err(|e| format!("FP64 grid reevaluation: {e}"))?;
    Ok(SearchMetrics {
        wall_ms,
        cuda_local_kernel_ms,
        accounting: result.accounting,
        stop_reason: result.stop_reason,
        returned_modes: result.candidates.len(),
        top1_objective: top.map(|candidate| candidate.energy.search_objective),
        top1_fp64_grid_objective: fp64,
        top1_direct_rmsd_a: rmsds.first().copied(),
        best_returned_direct_rmsd_a: rmsds.into_iter().min_by(f64::total_cmp),
    })
}

struct RunRecord {
    seed: u64,
    cpu: Result<SearchMetrics, String>,
    cuda: Result<SearchMetrics, String>,
}

struct CaseReport {
    nodes: [usize; 3],
    receptor_input_sha256: String,
    ligand_input_sha256: String,
    cpu_grid_build_wall_ms: f64,
    cuda_grid_build_wall_ms: f64,
    cuda_grid_build_kernel_ms: f64,
    cuda_grid_validation_dtoh_ms: f64,
    cuda_workspace_setup_wall_ms: f64,
    runs: Vec<RunRecord>,
}

fn run_case(cli: &Cli, session: &CudaSession, id: &str) -> Result<CaseReport, String> {
    let fx = load_fixture(cli, id)?;
    let configs = cli
        .seeds
        .iter()
        .map(|&seed| search_config(cli, &fx, seed))
        .collect::<Result<Vec<_>, _>>()?;
    let header = grid_header(&fx.system, cli.spacing)?;
    let profile = cli.scoring.cuda();
    let sites = receptor_sites(&fx.system, profile)?;
    let desc = ligand_desc(&fx, cli.scoring)?;

    let started = Instant::now();
    let cpu_grid = build_cpu_grid(&fx, cli.spacing)?;
    let cpu_grid_build_wall_ms = ms(started);
    let nodes = cpu_grid.node_counts();
    if nodes != [header.nx as usize, header.ny as usize, header.nz as usize] {
        return Err("CPU and CUDA grids have different node counts".into());
    }
    let cpu = CpuEvaluator {
        prepared: PreparedGridEvaluator::new(&fx.system, &cpu_grid).map_err(|e| e.to_string())?,
        heavy_indices: &fx.heavy_indices,
        scratch: RefCell::new(GridEvalScratch::new()),
    };

    let started = Instant::now();
    let (gpu_grid, timing) = session
        .build_grid_on_device_rust(header, &sites, profile.default_weights(), profile)
        .map_err(|e| format!("Rust CUDA grid build: {e}"))?;
    let cuda_grid_build_wall_ms = ms(started);
    if timing.ptx_source != RUST_PTX_SOURCE {
        return Err(format!(
            "expected {RUST_PTX_SOURCE} grid, got {}",
            timing.ptx_source
        ));
    }
    let started = Instant::now();
    let workspace =
        GpuLocalOptWorkspace::new_rust(&gpu_grid, &desc, profile.default_weights(), cli.chains)
            .map_err(|e| format!("Rust CUDA workspace: {e}"))?;
    let cuda_workspace_setup_wall_ms = ms(started);
    let cuda = GpuEvaluator {
        system: &fx.system,
        grid: &gpu_grid,
        workspace: RefCell::new(workspace),
        heavy_indices: &fx.heavy_indices,
        kernel_ms: Cell::new(0.0),
        last_error: RefCell::new(None),
    };

    // One untimed, single-evaluation pose warms each search backend.
    let first = &configs[0];
    let first_pose = &first.initial_poses.as_ref().expect("explicit starts")[0];
    let cuda_error = |e: SearchError| {
        let detail = cuda.last_error.borrow();
        detail
            .as_ref()
            .map_or_else(|| e.to_string(), |detail| format!("{e}: {detail}"))
    };
    for evaluator in [&cpu as &dyn PoseSearchEvaluator, &cuda] {
        evaluator
            .optimize_batch(std::slice::from_ref(first_pose), &first.local_opt, &[1])
            .map_err(cuda_error)?
            .into_iter()
            .next()
            .ok_or("empty warm-up outcome")?
            .map_err(cuda_error)?;
    }

    let runs = configs
        .iter()
        .map(|cfg| {
            let started = Instant::now();
            let result = run_mc_search(&cpu, cfg);
            let cpu_wall = ms(started);

            cuda.kernel_ms.set(0.0);
            cuda.last_error.borrow_mut().take();
            let started = Instant::now();
            let gpu_result = run_mc_search(&cuda, cfg);
            let cuda_wall = ms(started);

            RunRecord {
                seed: cfg.seed,
                cpu: result.map_err(|e| e.to_string()).and_then(|result| {
                    search_metrics(result, cpu_wall, None, &cpu, &fx.crystal_heavy)
                }),
                cuda: gpu_result.map_err(cuda_error).and_then(|result| {
                    search_metrics(
                        result,
                        cuda_wall,
                        Some(cuda.kernel_ms.get()),
                        &cpu,
                        &fx.crystal_heavy,
                    )
                }),
            }
        })
        .collect();

    Ok(CaseReport {
        nodes,
        receptor_input_sha256: fx.receptor_sha256,
        ligand_input_sha256: fx.ligand.provenance.input_sha256,
        cpu_grid_build_wall_ms,
        cuda_grid_build_wall_ms,
        cuda_grid_build_kernel_ms: timing.kernel_ms,
        cuda_grid_validation_dtoh_ms: timing.dtoh_ms,
        cuda_workspace_setup_wall_ms,
        runs,
    })
}

fn json_search(outcome: &Result<SearchMetrics, String>) -> String {
    let m = match outcome {
        Ok(metrics) => metrics,
        Err(error) => return format!("{{\"error\":{}}}", json_str(error)),
    };
    let a = &m.accounting;
    format!(
        concat!(
            "{{\"stop_reason\":\"{:?}\",\"search_wall_ms\":{},\"cuda_local_kernel_ms\":{},",
            "\"chains_initialized\":{},\"init_attempts\":{},\"proposals_attempted\":{},",
            "\"proposals_rejected_local_failure\":{},\"proposals_infeasible\":{},",
            "\"proposals_accepted_mc\":{},\"local_truncations\":{},",
            "\"joint_evaluations\":{},\"energy_only_evaluations\":{},\"local_iterations\":{},",
            "\"returned_modes\":{},\"top1_search_objective_kcal_mol\":{},",
            "\"top1_fp64_grid_objective_kcal_mol\":{},\"top1_direct_rmsd_a\":{},",
            "\"best_returned_direct_rmsd_a\":{},\"top1_success\":{}}}"
        ),
        m.stop_reason,
        m.wall_ms,
        json_num(m.cuda_local_kernel_ms),
        a.chains_initialized,
        a.init_attempts,
        a.proposals_attempted,
        a.proposals_rejected_local_failure,
        a.proposals_infeasible,
        a.proposals_accepted_mc,
        a.proposals_truncated_local,
        a.total_joint_evaluations,
        a.total_energy_only_evaluations,
        a.total_local_iterations,
        m.returned_modes,
        json_num(m.top1_objective),
        json_num(m.top1_fp64_grid_objective),
        json_num(m.top1_direct_rmsd_a),
        json_num(m.best_returned_direct_rmsd_a),
        m.success(),
    )
}

fn json_case(id: &str, case: &Result<CaseReport, String>) -> String {
    let report = match case {
        Ok(report) => report,
        Err(error) => return format!("{{\"id\":{},\"error\":{}}}", json_str(id), json_str(error)),
    };
    let mut json = format!(
        concat!(
            "{{\"id\":{},\"receptor_input_sha256\":{},\"ligand_input_sha256\":{},\"nodes\":{:?},",
            "\"cpu_grid_build_wall_ms\":{},\"cuda_grid_build_wall_ms\":{},",
            "\"cuda_grid_build_kernel_ms\":{},\"cuda_grid_validation_dtoh_ms\":{},",
            "\"cuda_workspace_setup_wall_ms\":{},\"runs\":["
        ),
        json_str(id),
        json_str(&report.receptor_input_sha256),
        json_str(&report.ligand_input_sha256),
        report.nodes,
        report.cpu_grid_build_wall_ms,
        report.cuda_grid_build_wall_ms,
        report.cuda_grid_build_kernel_ms,
        report.cuda_grid_validation_dtoh_ms,
        report.cuda_workspace_setup_wall_ms,
    );
    for (i, run) in report.runs.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        write!(
            json,
            "{{\"seed\":{},\"cpu_fp64\":{},\"rust_cuda\":{}}}",
            run.seed,
            json_search(&run.cpu),
            json_search(&run.cuda),
        )
        .expect("write JSON string");
    }
    json.push_str("]}");
    json
}

fn execute(cli: &Cli) -> Result<(), String> {
    let build_profile = if cfg!(debug_assertions) {
        eprintln!("warning: debug build; use --release for timing measurements");
        "debug"
    } else {
        "release"
    };
    let started = Instant::now();
    let session = CudaSession::new(cli.device)
        .map_err(|e| format!("cannot open CUDA device {}: {e}", cli.device))?;
    let session_setup_ms = ms(started);
    let CudaDeviceInfo {
        name,
        compute_major,
        compute_minor,
        driver_version,
        ..
    } = session.device_info();
    let digest = fd_chem::sha256_hex(RUST_PTX);
    println!(
        "CR-08 Rust CUDA | device={} {name} | CC {compute_major}.{compute_minor} | driver API {driver_version} | PTX SHA-256 {digest}",
        cli.device,
    );
    println!(
        "scoring={} optimizer={} chains={} proposals/chain={} evals/solve={} spacing={} Å",
        cli.scoring.as_str(),
        cli.optimizer,
        cli.chains,
        cli.steps,
        cli.local_evals,
        cli.spacing,
    );
    println!(
        "Search wall includes host MC and archive; CUDA event time covers local solve kernels."
    );
    println!("Setup and FP64 top-pose reevaluation are outside search wall.");
    println!("CPU builds ligand-active grid types and CUDA builds all probe types.");

    let mut json_cases = Vec::new();
    let mut successes = [0, 0];
    let mut errors = 0;
    for id in &cli.cases {
        let case = run_case(cli, &session, id);
        match &case {
            Ok(report) => {
                println!(
                    "{id} grid {:?} | CPU {:.3} ms | CUDA {:.3} ms (kernel {:.3} ms) | workspace {:.3} ms",
                    report.nodes, report.cpu_grid_build_wall_ms, report.cuda_grid_build_wall_ms,
                    report.cuda_grid_build_kernel_ms, report.cuda_workspace_setup_wall_ms,
                );
                for run in &report.runs {
                    for ((backend, outcome), success_count) in
                        [("CPU FP64", &run.cpu), ("Rust CUDA", &run.cuda)]
                            .into_iter()
                            .zip(&mut successes)
                    {
                        match outcome {
                            Ok(m) => {
                                *success_count += usize::from(m.success());
                                println!(
                                    "  seed={} {backend:>9} | {:?} | wall={:.3} ms kernel={} ms | joint_evals={} proposals={} | modes={} top1_rmsd={} Å top1_fp64_grid_obj={}",
                                    run.seed, m.stop_reason, m.wall_ms, json_num(m.cuda_local_kernel_ms),
                                    m.accounting.total_joint_evaluations, m.accounting.proposals_attempted,
                                    m.returned_modes, json_num(m.top1_direct_rmsd_a), json_num(m.top1_fp64_grid_objective),
                                );
                            }
                            Err(e) => {
                                errors += 1;
                                eprintln!("{id} seed={} {backend}: {e}", run.seed);
                            }
                        }
                    }
                }
            }
            Err(e) => {
                errors += 2 * cli.seeds.len();
                eprintln!("{id}: {e}");
            }
        }
        if cli.json.is_some() {
            json_cases.push(json_case(id, &case));
        }
    }

    let attempts = cli.cases.len() * cli.seeds.len();
    let [cpu_success, cuda_success] = successes;
    println!(
        "Top-1 direct heavy-atom RMSD <= {SUCCESS_RMSD_ANGSTROM} Å | CPU {cpu_success}/{attempts} | Rust CUDA {cuda_success}/{attempts} | execution errors {errors}"
    );
    if let Some(path) = &cli.json {
        let json = format!(
            concat!(
                "{{\"schema\":\"cr08-rust-cuda-v1\",\"device\":{{\"ordinal\":{},\"name\":{},",
                "\"compute_capability\":\"{}.{}\",\"driver_version_cuda_int\":{}}},",
                "\"ptx_source\":\"{rust_ptx}\",\"rust_ptx_sha256\":{},\"build_profile\":\"{}\",",
                "\"session_setup_wall_ms\":{},",
                "\"scoring\":\"{}\",\"optimizer\":\"{}\",\"chains\":{},\"steps_per_chain\":{},",
                "\"local_evals_per_solve\":{},\"grid_spacing_angstrom\":{},\"requested_seeds\":{:?},",
                "\"top1_success_rmsd_a\":{},\"runs_per_backend\":{},\"cpu_top1_successes\":{},",
                "\"cuda_top1_successes\":{},\"execution_errors\":{},\"cases\":[{}]}}\n"
            ),
            cli.device, json_str(name), compute_major, compute_minor, driver_version,
            json_str(&digest), build_profile, session_setup_ms, cli.scoring.as_str(), cli.optimizer, cli.chains,
            cli.steps, cli.local_evals, cli.spacing, cli.seeds, SUCCESS_RMSD_ANGSTROM,
            attempts, cpu_success, cuda_success, errors, json_cases.join(",\n"),
            rust_ptx = RUST_PTX_SOURCE,
        );
        write_atomic(path, &json)?;
    }
    if errors > 0 {
        return Err(format!("{errors} backend runs could not be measured"));
    }
    Ok(())
}

fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match parse_args(&args) {
        Ok(Parsed::Help) => print!("{}", usage()),
        Ok(Parsed::Run(cli)) => {
            if let Err(e) = execute(&cli) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("error: {e}\n\n{}", usage());
            std::process::exit(2);
        }
    }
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
        assert!(c.json.is_none());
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
            vec!["--local-evals", "4294967296"],
        ] {
            assert!(run(&bad).is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn fp64_reference_runs_seeded_fixture_for_both_profiles() {
        let mut cli = run(&[
            "--cases",
            "3ptb",
            "--chains",
            "2",
            "--steps",
            "2",
            "--local-evals",
            "32",
            "--spacing",
            "1",
        ])
        .unwrap();
        cli.fixtures =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes");
        for scoring in [Scoring::Vina, Scoring::Vinardo] {
            cli.scoring = scoring;
            let fx = load_fixture(&cli, "3ptb").unwrap();
            let cfg = search_config(&cli, &fx, 42).unwrap();
            assert_eq!(cfg, search_config(&cli, &fx, 42).unwrap());
            assert_ne!(
                cfg.initial_poses,
                search_config(&cli, &fx, 43).unwrap().initial_poses
            );
            let header = grid_header(&fx.system, cli.spacing).unwrap();
            ligand_desc(&fx, scoring).unwrap();
            let grid = build_cpu_grid(&fx, cli.spacing).unwrap();
            assert_eq!(
                grid.node_counts(),
                [header.nx as usize, header.ny as usize, header.nz as usize]
            );
            let cpu = CpuEvaluator {
                prepared: PreparedGridEvaluator::new(&fx.system, &grid).unwrap(),
                heavy_indices: &fx.heavy_indices,
                scratch: RefCell::new(GridEvalScratch::new()),
            };
            let result = run_mc_search(&cpu, &cfg).unwrap();
            let metrics = search_metrics(result, 1.0, None, &cpu, &fx.crystal_heavy).unwrap();
            assert_eq!(metrics.accounting.init_attempts, cli.chains);
            assert!(metrics.accounting.total_joint_evaluations > 0);
            assert_eq!(metrics.cuda_local_kernel_ms, None);
            let top1 = metrics.top1_objective.unwrap();
            let fp64 = metrics.top1_fp64_grid_objective.unwrap();
            assert!((top1 - fp64).abs() < 1e-9);
            assert!(metrics.top1_direct_rmsd_a.unwrap().is_finite());
        }
    }
}
