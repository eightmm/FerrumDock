//! Frozen search-policy comparison with an opt-in resident CUDA CSA arm.
//!
//! Run with `cargo run --release --locked --offline -p fd-cli --example
//! search_policy_bench -- --output results.jsonl`. Use `--help` for a smoke run.
//! This compares complete native policies, with a shared raw-start cohort and a
//! common output-only selection over every eligible local minimum. Selection
//! never feeds back into the native chain, population, or bank. These prepared
//! four-complex CPU measurements cover prepared inputs. The resident CUDA arm
//! reports its final bank and best separately from the CPU observer pool.

use fd_chem::{
    build_molecular_system_with_profile, load_prepared_molecule, sha256_hex, BondOrder, Element,
    PreparedMolecule,
};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use fd_cli::cuda_runtime::{
    build_cuda_grid, build_cuda_ligand_desc, cuda_opt_options, cuda_opt_outcome, cuda_opt_start,
};
use fd_core::{EvalError, Pose, Vec3};
use fd_cuda::CudaSession;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use fd_cuda::{
    population::{
        run_resident_csa, ResidentCsaCandidate, ResidentCsaOptions, ResidentCsaParentSelection,
        ResidentCsaWork,
    },
    GpuReceptorGrid, LocalOptLigandDesc, LocalOptPoseF32, LocalOptPoseResult, LocalOptTermination,
    PairBatchTiming,
};
use fd_optim::csa::{
    run_csa_child_trajectory_counted, CsaChildTrajectoryConfig, CsaChildTrajectoryMode, CsaConfig,
    OperatorWeights,
};
use fd_optim::lga::LgaConfig;
use fd_optim::mc_search::restart::{
    run_checkpoint_mc, run_multi_epoch_mc, CheckpointDiagnostics, CheckpointPolicy,
    MultiEpochConfig, MultiEpochDiagnostics,
};
use fd_optim::mc_search::steric_bank::{run_steric_bank_factorial_with_observer, StericBankCell};
use fd_optim::mc_search::{
    derive_stream_rng, optimize_pose_local_counted, CandidatePose, CountedLocalOptResult,
    LocalOptConfig, LocalOptOutcome, LocalOptWork, OptimizerVariant, PoseEnergy, PoseEvaluation,
    PoseSearchEvaluator, RngPhase, SearchBoxBounds, SearchConfig, SearchError,
};
use fd_optim::rmsd::{
    automorphism_rmsd, cluster_top_k, direct_rmsd, validate_pose_geometry, AutomorphismGroup,
    ClusteringConfig, DiversePoseCandidate, GeometryCheckConfig, GraphNodeLabel, RmsdMetric,
};
use fd_optim::search_strategy::{
    reference_reserve_v2, run_replica_bh_v1, run_replica_bh_v2, run_strategy, ReplicaDiagnostics,
    StrategyConfig, REPLICA_BH_V1, REPLICA_BH_V2, REPLICA_EXCHANGE_INTERVAL_V1, REPLICA_LADDERS_V1,
    REPLICA_LAMBDAS_V2, REPLICA_TEMPERATURES_V1,
};
use fd_scoring::{
    profile_for, report_score, EnergyBreakdown, EvaluationMode, GridEvalScratch, MolecularSystem,
    PreparedGridEvaluator, PreparedStericGridEvaluator, ReceptorGrid, ReportingMode, RepulsionGrid,
    ScoringProfileId, SearchBox, TorsionAccounting, VinaPairScorer,
};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

type AnyResult<T> = Result<T, Box<dyn Error>>;
const STARTS: usize = 16;
const MODES: usize = 9;
const GRID_SPACING: f64 = 0.375;
const BOX_TOLERANCE: f64 = 1e-3;
const CLASH_CUTOFF: f64 = 0.5;
const GEOMETRY: GeometryCheckConfig = GeometryCheckConfig {
    min_interatomic_distance: Some(CLASH_CUTOFF),
    bond_length_tolerance: 1e-4,
    box_feasibility_tolerance: BOX_TOLERANCE,
};
const CLUSTER_CUTOFF: f64 = 2.0;
const SUCCESS_RMSD: f64 = 2.0;
const NATIVE_CSA_CHUNK_ROUNDS: usize = 8;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Arm {
    Mc,
    Checkpoint(CheckpointPolicy),
    Lga,
    Csa,
    NativeCsa,
    RebhNoSwap,
    RebhSwap,
    RebhR2NoSwap,
    RebhR2Swap,
    CsaIndep4,
    CsaShortMc4,
    FactorialH0,
    FactorialH1,
    FactorialS0,
    FactorialS1,
    McMultiEpochE3Csa,
    McMultiEpochE4Csa,
}

const LEGACY_ARMS: [Arm; 3] = [Arm::Mc, Arm::Lga, Arm::Csa];

impl Arm {
    fn from_arg(value: &str) -> AnyResult<Self> {
        match value {
            "mc" => Ok(Self::Mc),
            "mc_checkpoint_continue" => Ok(Self::Checkpoint(CheckpointPolicy::Continue)),
            "mc_checkpoint_fresh" => Ok(Self::Checkpoint(CheckpointPolicy::Fresh)),
            "mc_checkpoint_energy" => Ok(Self::Checkpoint(CheckpointPolicy::Energy)),
            "mc_checkpoint_csa" => Ok(Self::Checkpoint(CheckpointPolicy::Csa)),
            "lga" => Ok(Self::Lga),
            "csa" => Ok(Self::Csa),
            "native_csa" => Ok(Self::NativeCsa),
            "rebh_noswap" => Ok(Self::RebhNoSwap),
            "rebh_swap" => Ok(Self::RebhSwap),
            "rebh_r2_noswap" => Ok(Self::RebhR2NoSwap),
            "rebh_r2_swap" => Ok(Self::RebhR2Swap),
            "mc_adaptive" => Err(
                "T09 budget allocation is deferred until WS19 qualifies and freezes an initialization policy"
                    .into(),
            ),
            "csa_indep4" => Ok(Self::CsaIndep4),
            "csa_short_mc4" => Ok(Self::CsaShortMc4),
            "factorial_h0" => Ok(Self::FactorialH0),
            "factorial_h1" => Ok(Self::FactorialH1),
            "factorial_s0" => Ok(Self::FactorialS0),
            "factorial_s1" => Ok(Self::FactorialS1),
            "mc_multi_epoch_e3_csa" => Ok(Self::McMultiEpochE3Csa),
            "mc_multi_epoch_e4_csa" => Ok(Self::McMultiEpochE4Csa),
            _ => Err(format!("unknown search arm {value:?}").into()),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Mc => "mc-chains-v1",
            Self::Checkpoint(CheckpointPolicy::Continue) => "mc_checkpoint_continue",
            Self::Checkpoint(CheckpointPolicy::Fresh) => "mc_checkpoint_fresh",
            Self::Checkpoint(CheckpointPolicy::Energy) => "mc_checkpoint_energy",
            Self::Checkpoint(CheckpointPolicy::Csa) => "mc_checkpoint_csa",
            Self::Lga => "lga-v1",
            Self::Csa => "csa-v1",
            Self::NativeCsa => "csa-native-cuda-v1",
            Self::RebhNoSwap => "rebh_noswap",
            Self::RebhSwap => "rebh_swap",
            Self::RebhR2NoSwap => "rebh_r2_noswap",
            Self::RebhR2Swap => "rebh_r2_swap",
            Self::CsaIndep4 => "csa-indep4-v1",
            Self::CsaShortMc4 => "csa-short-mc4-v1",
            Self::FactorialH0 => StericBankCell::HardFresh.name(),
            Self::FactorialH1 => StericBankCell::HardBank.name(),
            Self::FactorialS0 => StericBankCell::StericFresh.name(),
            Self::FactorialS1 => StericBankCell::StericBank.name(),
            Self::McMultiEpochE3Csa => "mc-multi-epoch-e3-csa",
            Self::McMultiEpochE4Csa => "mc-multi-epoch-e4-csa",
        }
    }

    fn exchange_enabled(self) -> Option<bool> {
        match self {
            Self::RebhNoSwap | Self::RebhR2NoSwap => Some(false),
            Self::RebhSwap | Self::RebhR2Swap => Some(true),
            _ => None,
        }
    }

    fn is_steric(self) -> bool {
        matches!(
            self,
            Self::RebhR2NoSwap | Self::RebhR2Swap | Self::FactorialS0 | Self::FactorialS1
        )
    }

    fn factorial_cell(self) -> Option<StericBankCell> {
        match self {
            Self::FactorialH0 => Some(StericBankCell::HardFresh),
            Self::FactorialH1 => Some(StericBankCell::HardBank),
            Self::FactorialS0 => Some(StericBankCell::StericFresh),
            Self::FactorialS1 => Some(StericBankCell::StericBank),
            _ => None,
        }
    }
}

struct Options {
    fixtures: PathBuf,
    complexes: Vec<String>,
    seeds: Vec<u64>,
    budgets: Vec<usize>,
    time_budgets_ms: Vec<f64>,
    time_evaluation_cap: usize,
    local_evals: usize,
    repeats: usize,
    arms: Vec<Arm>,
    grid_threads: usize,
    cuda_device_ordinal: Option<i32>,
    matched_lga: bool,
    output: Option<PathBuf>,
    source_revision: String,
}

impl Options {
    fn parse() -> AnyResult<Option<Self>> {
        Self::parse_args(std::env::args().skip(1))
    }

    fn parse_args(mut args: impl Iterator<Item = String>) -> AnyResult<Option<Self>> {
        let mut o = Self {
            fixtures: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/pdb_complexes"),
            complexes: ["3ptb", "1stp", "1hsg", "10gs"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            seeds: vec![42, 43, 44],
            budgets: vec![8192, 32768],
            time_budgets_ms: Vec::new(),
            time_evaluation_cap: 4_194_304,
            local_evals: 128,
            repeats: 3,
            arms: LEGACY_ARMS.to_vec(),
            grid_threads: 1,
            cuda_device_ordinal: None,
            matched_lga: false,
            output: None,
            source_revision: "unspecified".into(),
        };
        let mut explicit_eval_budgets = false;
        let mut explicit_time_cap = false;
        let mut explicit_arms = false;
        while let Some(key) = args.next() {
            if key == "--help" || key == "-h" {
                println!(
                    "Search-policy benchmark, JSONL output\n\
                     --complexes 3ptb,1stp,1hsg,10gs --seeds 42,43,44\n\
                     --budgets 8192,32768 --local-evals 128 --repeats 3\n\
                     OR --time-budgets-ms 500,2000 --time-eval-cap 4194304\n\
                     --fixtures PATH --grid-threads 1 --output FILE\n\
                     --source-revision COMMIT\n\
                     Default arms: mc,lga,csa. Replica comparison:\n\
                     --arms mc,lga,csa,rebh_noswap,rebh_swap,rebh_r2_noswap,rebh_r2_swap\n\
                     CPU MC checkpoint comparison (evaluation or search-time budgets):\n\
                     --arms mc_checkpoint_continue,mc_checkpoint_fresh,mc_checkpoint_energy,mc_checkpoint_csa\n\
                     Standalone steric bank factorial comparison, fixed evaluation budgets only:\n\
                     --arms factorial_h0,factorial_h1,factorial_s0,factorial_s1\n\
                     Native CUDA CSA, fixed evaluation budgets only:\n\
                     --arms native_csa --cuda-device-ordinal 0\n\
                     Matched LGA (CPU, host CUDA, native CUDA):\n\
                     --matched-lga --cuda-device-ordinal 0 --budgets 32768 --local-evals 128\n\
                     Smoke: --complexes 3ptb --seeds 42 --budgets 2048 \
                     --local-evals 32 --repeats 1\n\
                     Evaluation caps must be >= 16 * local-evals. --budgets and\n\
                     --time-budgets-ms are mutually exclusive. Time includes initialization;\n\
                     an incomplete initialization remains a reported failure. Existing output files are rejected."
                );
                return Ok(None);
            }
            if key == "--matched-lga" {
                if std::mem::replace(&mut o.matched_lga, true) {
                    return Err("duplicate --matched-lga".into());
                }
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {key}"))?;
            match key.as_str() {
                "--fixtures" => o.fixtures = value.into(),
                "--complexes" => o.complexes = value.split(',').map(str::to_string).collect(),
                "--seeds" => {
                    o.seeds = value.split(',').map(str::parse).collect::<Result<_, _>>()?
                }
                "--budgets" => {
                    explicit_eval_budgets = true;
                    o.budgets = value.split(',').map(str::parse).collect::<Result<_, _>>()?
                }
                "--time-budgets-ms" => {
                    o.time_budgets_ms =
                        value.split(',').map(str::parse).collect::<Result<_, _>>()?
                }
                "--time-eval-cap" => {
                    explicit_time_cap = true;
                    o.time_evaluation_cap = value.parse()?;
                }
                "--local-evals" => o.local_evals = value.parse()?,
                "--repeats" => o.repeats = value.parse()?,
                "--arms" => {
                    explicit_arms = true;
                    o.arms = value
                        .split(',')
                        .map(Arm::from_arg)
                        .collect::<AnyResult<_>>()?;
                }
                "--grid-threads" => o.grid_threads = value.parse()?,
                "--cuda-device-ordinal" => o.cuda_device_ordinal = Some(value.parse()?),
                "--output" => o.output = Some(value.into()),
                "--source-revision" => o.source_revision = value,
                _ => return Err(format!("unknown argument {key}").into()),
            }
        }
        if o.has_factorial_arms() && !o.time_budgets_ms.is_empty() {
            return Err("steric bank factorial arms require fixed evaluation budgets".into());
        }
        if o.has_factorial_arms() && o.arms.iter().any(|arm| arm.factorial_cell().is_none()) {
            return Err("steric bank factorial arms require a standalone factorial panel".into());
        }
        if explicit_eval_budgets && !o.time_budgets_ms.is_empty() {
            return Err("--budgets and --time-budgets-ms are mutually exclusive".into());
        }
        if explicit_time_cap && o.time_budgets_ms.is_empty() {
            return Err("--time-eval-cap requires --time-budgets-ms".into());
        }
        let arms: BTreeSet<_> = o.arms.iter().copied().collect();
        if arms.len() != o.arms.len() {
            return Err("duplicate search arm".into());
        }
        if o.matched_lga {
            if !cfg!(all(target_os = "linux", target_pointer_width = "64")) {
                return Err("--matched-lga requires 64-bit Linux with NVIDIA CUDA".into());
            }
            if !explicit_eval_budgets {
                o.budgets = vec![32768];
            }
            if o.budgets.as_slice() != [32768]
                || o.local_evals != 128
                || explicit_arms
                || !o.time_budgets_ms.is_empty()
            {
                return Err(
                    "--matched-lga fixes the arms, total budget at 32768, and local cap at 128"
                        .into(),
                );
            }
        } else if arms.contains(&Arm::NativeCsa) {
            if arms.len() != 1 || !o.time_budgets_ms.is_empty() {
                return Err("native_csa requires a standalone fixed-evaluation panel".into());
            }
            if !cfg!(all(target_os = "linux", target_pointer_width = "64")) {
                return Err("native_csa requires 64-bit Linux with NVIDIA CUDA".into());
            }
        } else if o.cuda_device_ordinal.is_some() {
            return Err("--cuda-device-ordinal requires --arms native_csa or --matched-lga".into());
        } else if o.has_checkpoint_arms() {
            if !o.arms.iter().all(|arm| matches!(arm, Arm::Checkpoint(_))) {
                return Err("checkpoint MC arms use a standalone CPU panel".into());
            }
        } else if !o.has_replica_arms()
            && !o.has_csa_trajectory_arms()
            && !o.has_multi_epoch_arms()
            && !o.has_factorial_arms()
        {
            if arms != BTreeSet::from(LEGACY_ARMS) {
                return Err(
                    "the legacy panel uses mc,lga,csa. A custom panel must include a replica arm."
                        .into(),
                );
            }
            o.arms = LEGACY_ARMS.to_vec();
        }
        for &ms in &o.time_budgets_ms {
            if !ms.is_finite()
                || ms <= 0.0
                || ms > 86_400_000.0
                || Duration::from_secs_f64(ms / 1000.0).is_zero()
            {
                return Err("time budgets must be finite, positive, nonzero at clock resolution, and <= 1 day".into());
            }
        }
        if o.local_evals == 0
            || o.local_evals > 1_048_576
            || o.repeats == 0
            || o.grid_threads == 0
            || o.grid_threads > 256
        {
            return Err(
                "positive local-evals <= 1048576, repeats, and grid-threads <= 256 required".into(),
            );
        }
        if o.complexes.is_empty()
            || o.seeds.is_empty()
            || o.budgets.is_empty()
            || o.complexes
                .iter()
                .any(|s| s.is_empty() || s.contains('/') || s.contains('\\'))
            || o.conditions()
                .iter()
                .any(|&(b, _)| b < STARTS * o.local_evals)
        {
            return Err(
                "nonempty fixture/seed/budget lists and budget >= 16 * local-evals required".into(),
            );
        }
        if o.complexes.iter().collect::<BTreeSet<_>>().len() != o.complexes.len()
            || o.seeds.iter().collect::<BTreeSet<_>>().len() != o.seeds.len()
            || o.budgets.iter().collect::<BTreeSet<_>>().len() != o.budgets.len()
            || o.time_budgets_ms
                .iter()
                .map(|v| v.to_bits())
                .collect::<BTreeSet<_>>()
                .len()
                != o.time_budgets_ms.len()
        {
            return Err(
                "duplicate fixture, seed, or budget would create ambiguous paired units".into(),
            );
        }
        Ok(Some(o))
    }

    fn budget_mode(&self) -> &'static str {
        if self.time_budgets_ms.is_empty() {
            "evaluations"
        } else {
            "search_time"
        }
    }

    fn has_replica_arms(&self) -> bool {
        self.arms.iter().any(|arm| arm.exchange_enabled().is_some())
    }

    fn has_checkpoint_arms(&self) -> bool {
        self.arms
            .iter()
            .any(|arm| matches!(arm, Arm::Checkpoint(_)))
    }

    fn has_steric_arms(&self) -> bool {
        self.arms.iter().any(|arm| arm.is_steric())
    }

    fn has_csa_trajectory_arms(&self) -> bool {
        self.arms
            .iter()
            .any(|arm| matches!(arm, Arm::CsaIndep4 | Arm::CsaShortMc4))
    }

    fn has_factorial_arms(&self) -> bool {
        self.arms.iter().any(|arm| arm.factorial_cell().is_some())
    }

    fn has_multi_epoch_arms(&self) -> bool {
        self.arms
            .iter()
            .any(|arm| matches!(arm, Arm::McMultiEpochE3Csa | Arm::McMultiEpochE4Csa))
    }

    fn native_csa(&self) -> bool {
        self.arms.as_slice() == [Arm::NativeCsa]
    }

    fn conditions(&self) -> Vec<(usize, Option<f64>)> {
        if self.time_budgets_ms.is_empty() {
            self.budgets.iter().map(|&cap| (cap, None)).collect()
        } else {
            self.time_budgets_ms
                .iter()
                .map(|&ms| (self.time_evaluation_cap, Some(ms)))
                .collect()
        }
    }
}

// The repository's fixture JSON has fixed numeric-only center/size/coords
// arrays. This deliberately small reader is not a general JSON input gateway.
fn json_value<'a>(text: &'a str, key: &str) -> AnyResult<&'a str> {
    let needle = format!("\"{key}\"");
    let (prefix, rest) = text
        .split_once(&needle)
        .ok_or_else(|| format!("missing {key}"))?;
    let _ = prefix;
    if rest.contains(&needle) {
        return Err(format!("duplicate {key}").into());
    }
    Ok(rest
        .trim_start()
        .strip_prefix(':')
        .ok_or("missing JSON colon")?
        .trim_start())
}

fn json_vec3(text: &str, key: &str) -> AnyResult<Vec3> {
    let rest = json_value(text, key)?
        .strip_prefix('[')
        .ok_or("expected array")?;
    let end = rest.find(']').ok_or("unterminated array")?;
    let values = rest[..end]
        .split(',')
        .map(|s| s.trim().parse::<f64>())
        .collect::<Result<Vec<_>, _>>()?;
    match values.as_slice() {
        &[x, y, z] if Vec3::new(x, y, z).is_finite() => Ok(Vec3::new(x, y, z)),
        _ => Err(format!("{key} requires three finite numbers").into()),
    }
}

fn crystal_reference(
    path: &Path,
    ligand: &PreparedMolecule,
    heavy: &[usize],
) -> AnyResult<Vec<Vec3>> {
    let text = fs::read_to_string(path)?;
    let mut by_serial = BTreeMap::new();
    for record in text.split('{').skip(1) {
        let object = record.split_once('}').ok_or("unterminated crystal atom")?.0;
        let raw_serial = json_value(object, "serial")?;
        let serial: u32 = raw_serial
            .split([',', '\n', '\r'])
            .next()
            .ok_or("missing crystal serial")?
            .trim()
            .parse()?;
        if by_serial
            .insert(serial, json_vec3(object, "coords")?)
            .is_some()
        {
            return Err(format!("duplicate crystal serial {serial}").into());
        }
    }
    if by_serial.len() != heavy.len() {
        return Err("crystal reference heavy-atom count does not match prepared input".into());
    }
    heavy
        .iter()
        .map(|&i| {
            by_serial
                .get(&ligand.atoms[i].raw.serial)
                .copied()
                .ok_or_else(|| {
                    format!("missing crystal serial {}", ligand.atoms[i].raw.serial).into()
                })
        })
        .collect()
}

fn heavy_graph(ligand: &PreparedMolecule, heavy: &[usize]) -> AnyResult<AutomorphismGroup> {
    let mut mapping = vec![None; ligand.atoms.len()];
    for (i, &atom) in heavy.iter().enumerate() {
        mapping[atom] = Some(i);
    }
    let mut aromatic = vec![false; heavy.len()];
    let mut attached_h = vec![0_u32; heavy.len()];
    let mut bonds = Vec::new();
    for b in &ligand.bonds {
        match (mapping[b.atom_a], mapping[b.atom_b]) {
            (Some(a), Some(c)) => {
                aromatic[a] |= b.aromatic;
                aromatic[c] |= b.aromatic;
                let order = match b.order {
                    BondOrder::Single => 1,
                    BondOrder::Double => 2,
                    BondOrder::Triple => 3,
                    BondOrder::Aromatic => 4,
                };
                bonds.push((a, c, (order << 1) | u8::from(b.aromatic)));
            }
            (Some(a), None) => attached_h[a] += 1,
            (None, Some(a)) => attached_h[a] += 1,
            (None, None) => {}
        }
    }
    let labels: Vec<_> = heavy
        .iter()
        .enumerate()
        .map(|(i, &atom)| {
            let a = &ligand.atoms[atom];
            GraphNodeLabel {
                // element_key is an equality label. Include retained attached H
                // count so chemically different retained H states cannot permute.
                element_key: ((a.element as u64) << 32) | u64::from(attached_h[i]),
                formal_charge: a.formal_charge,
                isotope: a.isotope,
                aromatic: aromatic[i],
                xs_type_id: a.xs_type.map(|t| t as u8),
            }
        })
        .collect();
    Ok(AutomorphismGroup::compute(&labels, &bonds, 4096)?)
}

struct Fixture {
    name: String,
    ligand: PreparedMolecule,
    heavy: Vec<usize>,
    crystal: Vec<Vec3>,
    all_reference: Vec<Vec3>,
    geometry: LigandGeometry,
    graph: AutomorphismGroup,
    system: MolecularSystem,
    grid: FixtureGrid,
    repulsion_grid: Option<RepulsionGrid>,
    repulsion_grid_ms: f64,
    bounds: SearchBoxBounds,
    identity: u64,
    input_hashes: String,
    load_ms: f64,
    grid_ms: f64,
    setup_ms: f64,
}

struct LigandGeometry {
    bonds: Vec<(usize, usize)>,
    reference_lengths: Vec<f64>,
}

impl LigandGeometry {
    fn new(ligand: &PreparedMolecule, reference: &[Vec3]) -> Self {
        let bonds: Vec<_> = ligand.bonds.iter().map(|b| (b.atom_a, b.atom_b)).collect();
        let reference_lengths = bonds
            .iter()
            .map(|&(a, b)| (reference[a] - reference[b]).norm())
            .collect();
        Self {
            bonds,
            reference_lengths,
        }
    }
}

enum FixtureGrid {
    Cpu(Box<ReceptorGrid>),
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    Native(Box<NativeFixture>),
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
struct NativeFixture {
    grid: GpuReceptorGrid,
    ligand: LocalOptLigandDesc,
    heavy: Vec<u32>,
    grid_timing: PairBatchTiming,
}

impl Fixture {
    fn load(options: &Options, name: &str, cuda: Option<&CudaSession>) -> AnyResult<Self> {
        let start = Instant::now();
        let dir = options.fixtures.join(name);
        let receptor = load_prepared_molecule(&dir.join("receptor.fdmol"))?;
        let ligand = load_prepared_molecule(&dir.join("ligand.fdmol"))?;
        let raw_box = fs::read_to_string(dir.join("box.json"))?;
        let search_box =
            SearchBox::new(json_vec3(&raw_box, "center")?, json_vec3(&raw_box, "size")?)?;
        let mut bounds = SearchBoxBounds::new(search_box.center, search_box.size)?;
        bounds.feasibility_tolerance_angstrom = BOX_TOLERANCE;
        let heavy: Vec<_> = ligand
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (a.element != Element::H).then_some(i))
            .collect();
        let crystal = crystal_reference(&dir.join("crystal_ligand_heavy.json"), &ligand, &heavy)?;
        let all_reference: Vec<_> = ligand
            .atoms
            .iter()
            .map(|a| a.raw.position_angstrom)
            .collect();
        let graph = heavy_graph(&ligand, &heavy)?;
        let geometry = LigandGeometry::new(&ligand, &all_reference);
        let system = build_molecular_system_with_profile(
            &receptor,
            &ligand,
            search_box,
            VinaPairScorer::for_profile(ScoringProfileId::Vina),
            ScoringProfileId::Vina,
        )?;
        let identity = u64::from_str_radix(&ligand.provenance.input_sha256[..16], 16)?;
        let mut hashes = Json::new();
        for file in [
            "receptor.fdmol",
            "ligand.fdmol",
            "receptor.pdbqt",
            "ligand.pdbqt",
            "box.json",
            "crystal_ligand_heavy.json",
        ] {
            hashes.string(file, &sha256_hex(&fs::read(dir.join(file))?));
        }
        let load_ms = elapsed_ms(start);
        let grid_start = Instant::now();
        let (grid, grid_ms, repulsion_grid, repulsion_grid_ms) = match cuda {
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Some(session) => {
                let (grid, _, grid_timing) =
                    build_cuda_grid(session, &system, GRID_SPACING, ScoringProfileId::Vina)
                        .map_err(|(_, message)| message)?;
                let grid_ms = elapsed_ms(grid_start);
                let desc = build_cuda_ligand_desc(&ligand, &system, ScoringProfileId::Vina)
                    .map_err(|(_, message)| message)?;
                let indices = heavy
                    .iter()
                    .copied()
                    .map(u32::try_from)
                    .collect::<Result<_, _>>()?;
                (
                    FixtureGrid::Native(Box::new(NativeFixture {
                        grid,
                        ligand: desc,
                        heavy: indices,
                        grid_timing,
                    })),
                    grid_ms,
                    None,
                    0.0,
                )
            }
            #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
            Some(_) => return Err("native_csa requires 64-bit Linux with NVIDIA CUDA".into()),
            None => {
                let grid = ReceptorGrid::build_for_ligand_types(
                    &system,
                    &receptor.provenance.input_sha256,
                    &receptor.provenance.typing_policy,
                    GRID_SPACING,
                    ScoringProfileId::Vina,
                    options.grid_threads,
                )?;
                let grid_ms = elapsed_ms(grid_start);
                PreparedGridEvaluator::new(&system, &grid)?;
                let repulsion_start = Instant::now();
                let repulsion_grid = options
                    .has_steric_arms()
                    .then(|| RepulsionGrid::build(&system, &grid, options.grid_threads))
                    .transpose()?;
                let repulsion_grid_ms = if repulsion_grid.is_some() {
                    elapsed_ms(repulsion_start)
                } else {
                    0.0
                };
                (
                    FixtureGrid::Cpu(Box::new(grid)),
                    grid_ms,
                    repulsion_grid,
                    repulsion_grid_ms,
                )
            }
        };
        Ok(Self {
            name: name.into(),
            ligand,
            heavy,
            crystal,
            all_reference,
            geometry,
            graph,
            system,
            grid,
            repulsion_grid,
            repulsion_grid_ms,
            bounds,
            identity,
            input_hashes: hashes.finish(),
            load_ms,
            grid_ms,
            setup_ms: elapsed_ms(start) - repulsion_grid_ms,
        })
    }

    fn cohort(&self, seed: u64) -> AnyResult<Vec<Pose>> {
        let lo = self.bounds.min_corner();
        let hi = self.bounds.max_corner();
        (0..STARTS)
            .map(|slot| {
                let mut rng =
                    derive_stream_rng(seed, self.identity, slot, RngPhase::Initialization, 0, 0);
                Ok(Pose {
                    translation: Vec3::new(
                        rng.uniform_range(lo.x, hi.x),
                        rng.uniform_range(lo.y, hi.y),
                        rng.uniform_range(lo.z, hi.z),
                    ),
                    orientation: rng.uniform_rotation()?,
                    torsions: (0..self.ligand.active_torsion_count)
                        .map(|_| rng.uniform_range(-PI, PI))
                        .collect(),
                })
            })
            .collect()
    }

    fn cohort_digest(&self, poses: &[Pose]) -> String {
        self.ordered_poses_digest(poses.iter())
    }

    fn ordered_poses_digest<'a>(&self, poses: impl ExactSizeIterator<Item = &'a Pose>) -> String {
        // Typed/length-delimited little-endian numeric bytes, with canonical +0.
        // Input content hashes bind graph, atom order, reference frame and box.
        let mut bytes = b"fd-search-cohort-v1\0".to_vec();
        bytes.extend(self.input_hashes.as_bytes());
        bytes.extend((poses.len() as u64).to_le_bytes());
        for p in poses {
            let q = p.orientation;
            bytes.extend((p.torsions.len() as u64).to_le_bytes());
            for value in [
                p.translation.x,
                p.translation.y,
                p.translation.z,
                q.w(),
                q.x(),
                q.y(),
                q.z(),
            ]
            .into_iter()
            .chain(p.torsions.iter().copied())
            {
                bytes.extend((value + 0.0).to_bits().to_le_bytes());
            }
        }
        sha256_hex(&bytes)
    }
}

fn shifted_pose(pose: &Pose, system: &MolecularSystem) -> Pose {
    Pose {
        translation: pose.translation - system.kinematics.pivot_ref(),
        orientation: pose.orientation,
        torsions: pose.torsions.clone(),
    }
}

#[derive(Clone, Copy)]
struct ObjectiveImprovement {
    objective: f64,
    observer_ordinal: usize,
    joint_evaluations: usize,
    elapsed_ms: f64,
}

impl ObjectiveImprovement {
    fn json(self) -> String {
        let mut j = Json::new();
        j.float("reference_objective_kcal_mol", self.objective);
        j.number("observer_ordinal", self.observer_ordinal);
        j.number("joint_evaluations", self.joint_evaluations);
        j.float("search_elapsed_ms", self.elapsed_ms);
        j.finish()
    }
}

#[derive(Default)]
struct ReferenceProgress {
    initial_best: Option<f64>,
    initial_joint_evaluations: Option<usize>,
    first_new_best: Option<ObjectiveImprovement>,
    last_new_best: Option<ObjectiveImprovement>,
}

impl ReferenceProgress {
    fn observe(&mut self, objective: f64, ordinal: usize, calls: usize, start: Instant) {
        if ordinal < STARTS {
            self.initial_best = Some(
                self.initial_best
                    .map_or(objective, |best| best.min(objective)),
            );
        } else if self
            .last_new_best
            .map(|event| event.objective)
            .or(self.initial_best)
            .is_some_and(|best| objective < best)
        {
            let new_best = ObjectiveImprovement {
                objective,
                observer_ordinal: ordinal,
                joint_evaluations: calls,
                elapsed_ms: elapsed_ms(start),
            };
            self.first_new_best.get_or_insert(new_best);
            self.last_new_best = Some(new_best);
        }
    }
}

struct MeasuredEvaluator<'a> {
    fixture: &'a Fixture,
    prepared: PreparedGridEvaluator<'a>,
    steric: Option<PreparedStericGridEvaluator<'a>>,
    refined_protocol: bool,
    factorial_capture: bool,
    checkpoint_geometry: RefCell<Option<BatchGeometry>>,
    local_batches: Cell<usize>,
    promotion_started: Cell<Option<Instant>>,
    promotion_start_calls: Cell<usize>,
    promotion_ms: Cell<f64>,
    scratch: RefCell<BenchmarkScratch>,
    calls: Cell<usize>,
    backend_errors: Cell<usize>,
    prevented_calls: Cell<usize>,
    prevented_deadline_calls: Cell<usize>,
    search_started: Cell<Option<Instant>>,
    deadline: Cell<Option<Instant>>,
    first_deadline_guard_ms: Cell<Option<f64>>,
    deadline_interrupted_solves: Cell<usize>,
    local_calls: Cell<usize>,
    local_errors: Cell<usize>,
    failed_local_calls: Cell<usize>,
    local_ms: Cell<f64>,
    pool: RefCell<Vec<CandidatePose>>,
    reference_progress: Option<RefCell<ReferenceProgress>>,
    initial_observed: RefCell<Vec<Pose>>,
    initial_with_work: Cell<usize>,
    initial_completed: Cell<usize>,
    initial_errors: Cell<usize>,
    initial_deadline_interrupted: Cell<bool>,
    initial_phase_ms: Cell<Option<f64>>,
    terminations: RefCell<BTreeMap<String, usize>>,
    cap: usize,
    cancel: &'a AtomicBool,
}

struct BenchmarkScratch {
    grid: GridEvalScratch,
    shifted: Pose,
}

/// A checkpoint controller receives the local solves after the observer has
/// seen them. Reuse the geometry verdict only for the same pose and complete
/// coordinate array. The cache is bounded by the batch and independent of
/// output retention, candidate IDs and the order in which rows are inspected.
#[derive(Default)]
struct BatchGeometry {
    rows: Vec<(Pose, Vec<Vec3>, bool)>,
    used: usize,
}

impl BatchGeometry {
    fn record(&mut self, pose: &Pose, coords: &[Vec3], valid: bool) {
        if let Some(row) = self.rows.get_mut(self.used) {
            row.0.clone_from(pose);
            row.1.clear();
            row.1.extend_from_slice(coords);
            row.2 = valid;
        } else {
            self.rows.push((pose.clone(), coords.to_vec(), valid));
        }
        self.used += 1;
    }

    fn verdict(&self, candidate: &CandidatePose) -> Option<bool> {
        self.rows[..self.used]
            .iter()
            .find(|(pose, coords, _)| pose == &candidate.pose && coords == &candidate.atom_coords)
            .map(|(_, _, valid)| *valid)
    }
}

impl<'a> MeasuredEvaluator<'a> {
    fn new(fixture: &'a Fixture, cap: usize, cancel: &'a AtomicBool) -> AnyResult<Self> {
        let grid = match &fixture.grid {
            FixtureGrid::Cpu(grid) => grid,
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            FixtureGrid::Native(_) => return Err("CPU evaluator requires a CPU grid".into()),
        };
        Ok(Self {
            fixture,
            prepared: PreparedGridEvaluator::new(&fixture.system, grid)?,
            steric: None,
            refined_protocol: false,
            factorial_capture: false,
            checkpoint_geometry: RefCell::new(None),
            local_batches: Cell::new(0),
            promotion_started: Cell::new(None),
            promotion_start_calls: Cell::new(0),
            promotion_ms: Cell::new(0.0),
            scratch: RefCell::new(BenchmarkScratch {
                grid: GridEvalScratch::new(),
                shifted: Pose::identity(0),
            }),
            calls: Cell::new(0),
            backend_errors: Cell::new(0),
            prevented_calls: Cell::new(0),
            prevented_deadline_calls: Cell::new(0),
            search_started: Cell::new(None),
            deadline: Cell::new(None),
            first_deadline_guard_ms: Cell::new(None),
            deadline_interrupted_solves: Cell::new(0),
            local_calls: Cell::new(0),
            local_errors: Cell::new(0),
            failed_local_calls: Cell::new(0),
            local_ms: Cell::new(0.0),
            pool: RefCell::new(Vec::new()),
            reference_progress: None,
            initial_observed: RefCell::new(Vec::new()),
            initial_with_work: Cell::new(0),
            initial_completed: Cell::new(0),
            initial_errors: Cell::new(0),
            initial_deadline_interrupted: Cell::new(false),
            initial_phase_ms: Cell::new(None),
            terminations: RefCell::new(BTreeMap::new()),
            cap,
            cancel,
        })
    }

    fn begin_search(&self, start: Instant, time_budget_ms: Option<f64>) -> AnyResult<()> {
        self.search_started.set(Some(start));
        if let Some(ms) = time_budget_ms {
            let deadline = start
                .checked_add(Duration::from_secs_f64(ms / 1000.0))
                .ok_or("search deadline overflows the monotonic clock")?;
            self.deadline.set(Some(deadline));
        }
        Ok(())
    }

    fn guard_evaluation(&self) -> Result<(), EvalError> {
        if self.calls.get() >= self.cap {
            self.prevented_calls.set(self.prevented_calls.get() + 1);
            self.cancel.store(true, Ordering::Relaxed);
            return Err(EvalError::InvalidInput(
                "independent benchmark evaluation cap reached",
            ));
        }
        if let Some(deadline) = self.deadline.get() {
            let now = Instant::now();
            if now >= deadline {
                self.prevented_deadline_calls
                    .set(self.prevented_deadline_calls.get() + 1);
                if self.first_deadline_guard_ms.get().is_none() {
                    self.first_deadline_guard_ms.set(
                        self.search_started
                            .get()
                            .map(|start| now.duration_since(start).as_secs_f64() * 1000.0),
                    );
                }
                self.cancel.store(true, Ordering::Relaxed);
                // This is a prevented request, not a backend evaluation error.
                return Err(EvalError::InvalidInput(
                    "benchmark search-time deadline reached",
                ));
            }
        }
        Ok(())
    }

    fn evaluate_into(
        &self,
        pose: &Pose,
        lambda: f64,
        coords: &mut Vec<Vec3>,
        gradient: &mut Vec<f64>,
    ) -> (Result<PoseEnergy, EvalError>, bool) {
        if let Err(error) = self.guard_evaluation() {
            return (Err(error), false);
        }
        self.calls.set(self.calls.get() + 1);
        let mut scratch = self.scratch.borrow_mut();
        let BenchmarkScratch { grid, shifted } = &mut *scratch;
        shifted.translation = pose.translation - self.fixture.system.kinematics.pivot_ref();
        shifted.orientation = pose.orientation;
        shifted.torsions.clone_from(&pose.torsions);
        let result = if lambda == 1.0 {
            self.prepared.evaluate_pose_with_scratch(shifted, grid)
        } else {
            self.steric
                .ok_or(EvalError::InvalidInput("missing benchmark repulsion grid"))
                .and_then(|s| s.evaluate_pose_with_scratch(shifted, lambda, grid))
        };
        let energy = match result {
            Ok(view) => {
                let b = view.breakdown;
                coords.clear();
                coords.extend_from_slice(view.atom_coords);
                gradient.clear();
                gradient.extend_from_slice(view.param_gradient);
                Ok(PoseEnergy {
                    intermolecular: b.intermolecular,
                    intramolecular: b.intramolecular,
                    box_penalty: b.box_penalty,
                    constraint_penalty: b.constraint_penalty,
                    search_objective: b.search_objective,
                })
            }
            Err(error) => {
                self.backend_errors.set(self.backend_errors.get() + 1);
                Err(error)
            }
        };
        (energy, true)
    }

    fn evaluate_owned(
        &self,
        pose: &Pose,
        lambda: f64,
    ) -> (Result<PoseEvaluation, EvalError>, bool) {
        let mut atom_coords = Vec::new();
        let mut param_gradient = Vec::new();
        let (result, counted) =
            self.evaluate_into(pose, lambda, &mut atom_coords, &mut param_gradient);
        (
            result.map(|energy| PoseEvaluation {
                energy,
                atom_coords,
                param_gradient,
            }),
            counted,
        )
    }
}

impl PoseSearchEvaluator for MeasuredEvaluator<'_> {
    fn active_torsions(&self) -> usize {
        self.fixture.ligand.active_torsion_count
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        &self.fixture.heavy
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.evaluate_pose_counted(pose).0
    }

    fn evaluate_pose_counted(&self, pose: &Pose) -> (Result<PoseEvaluation, EvalError>, bool) {
        self.evaluate_owned(pose, 1.0)
    }

    fn evaluate_pose_into_counted(
        &self,
        pose: &Pose,
        coords: &mut Vec<Vec3>,
        gradient: &mut Vec<f64>,
    ) -> (Result<PoseEnergy, EvalError>, bool) {
        self.evaluate_into(pose, 1.0, coords, gradient)
    }

    fn optimize_batch(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        budgets: &[usize],
    ) -> Result<Vec<Result<LocalOptOutcome, SearchError>>, SearchError> {
        Ok(self
            .optimize_batch_counted(starts, config, budgets)?
            .into_iter()
            .map(|counted| counted.result)
            .collect())
    }

    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        budgets: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        self.measured_local_batch(starts, config, budgets, 1.0, false)
    }
}

struct ConditionEvaluator<'a, 'f> {
    measured: &'a MeasuredEvaluator<'f>,
    lambda: f64,
    promotion: bool,
}

impl PoseSearchEvaluator for ConditionEvaluator<'_, '_> {
    fn active_torsions(&self) -> usize {
        self.measured.active_torsions()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.measured.heavy_atom_indices()
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.evaluate_pose_counted(pose).0
    }

    fn evaluate_pose_counted(&self, pose: &Pose) -> (Result<PoseEvaluation, EvalError>, bool) {
        self.measured.evaluate_owned(pose, self.lambda)
    }

    fn evaluate_pose_into_counted(
        &self,
        pose: &Pose,
        coords: &mut Vec<Vec3>,
        gradient: &mut Vec<f64>,
    ) -> (Result<PoseEnergy, EvalError>, bool) {
        self.measured
            .evaluate_into(pose, self.lambda, coords, gradient)
    }

    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        budgets: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        self.measured
            .measured_local_batch(starts, config, budgets, self.lambda, self.promotion)
    }
}

impl MeasuredEvaluator<'_> {
    fn observe_geometry(&self, pose: &Pose, coords: &[Vec3]) -> bool {
        let valid = fixture_geometry_valid(self.fixture, pose, coords);
        if let Some(cache) = self.checkpoint_geometry.borrow_mut().as_mut() {
            cache.record(pose, coords, valid);
        }
        valid
    }

    fn checkpoint_candidate_valid(&self, candidate: &CandidatePose) -> bool {
        self.checkpoint_geometry
            .borrow()
            .as_ref()
            .and_then(|cache| cache.verdict(candidate))
            .unwrap_or_else(|| {
                fixture_geometry_valid(self.fixture, &candidate.pose, &candidate.atom_coords)
            })
    }

    fn measured_local_batch(
        &self,
        starts: &[Pose],
        config: &LocalOptConfig,
        budgets: &[usize],
        lambda: f64,
        promotion: bool,
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        if starts.len() != budgets.len() {
            return Err(SearchError::InvalidConfig("local batch length mismatch"));
        }
        let batch = self.local_batches.get();
        if let Some(cache) = self.checkpoint_geometry.borrow_mut().as_mut() {
            cache.used = 0;
        }
        self.local_batches.set(batch + 1);
        let condition = ConditionEvaluator {
            measured: self,
            lambda,
            promotion,
        };
        let mut results = Vec::with_capacity(starts.len());
        if promotion && self.promotion_started.get().is_none() {
            self.promotion_started.set(Some(Instant::now()));
            self.promotion_start_calls.set(self.calls.get());
        }
        for (pose, &budget) in starts.iter().zip(budgets) {
            let local_id = self.local_calls.get();
            if !promotion && local_id < STARTS {
                self.initial_observed.borrow_mut().push(pose.clone());
            }
            self.local_calls.set(local_id + 1);
            let before = self.calls.get();
            let deadline_before = self.prevented_deadline_calls.get();
            let cap_before = self.prevented_calls.get();
            let start = Instant::now();
            let counted = if lambda == 1.0 {
                optimize_pose_local_counted(self, pose, config, budget)
            } else {
                optimize_pose_local_counted(&condition, pose, config, budget)
            };
            let result = &counted.result;
            self.local_ms.set(self.local_ms.get() + elapsed_ms(start));
            let interrupted = self.prevented_deadline_calls.get() > deadline_before;
            if interrupted {
                self.deadline_interrupted_solves
                    .set(self.deadline_interrupted_solves.get() + 1);
            }
            if !promotion && local_id < STARTS {
                if self.calls.get() > before {
                    self.initial_with_work.set(self.initial_with_work.get() + 1);
                }
                if result.is_ok() {
                    self.initial_completed.set(self.initial_completed.get() + 1);
                } else {
                    self.initial_errors.set(self.initial_errors.get() + 1);
                }
                if interrupted {
                    self.initial_deadline_interrupted.set(true);
                }
                if local_id + 1 == STARTS {
                    self.initial_phase_ms
                        .set(self.search_started.get().map(elapsed_ms));
                    if let Some(progress) = &self.reference_progress {
                        progress.borrow_mut().initial_joint_evaluations = Some(self.calls.get());
                    }
                }
            }
            match result {
                Ok(outcome) => {
                    *self
                        .terminations
                        .borrow_mut()
                        .entry(format!("{:?}", outcome.termination))
                        .or_default() += 1;
                    if self.factorial_capture {
                        results.push(counted);
                        continue;
                    }
                    let heavy: Vec<_> = self
                        .fixture
                        .heavy
                        .iter()
                        .map(|&i| outcome.atom_coords[i])
                        .collect();
                    let violation = self.fixture.bounds.max_violation(&heavy);
                    if lambda == 1.0
                        && outcome.termination.is_eligible()
                        && outcome.energy.is_finite()
                        && outcome.atom_coords.iter().all(|c| c.is_finite())
                        && violation <= BOX_TOLERANCE
                        && (!self.refined_protocol
                            || (!interrupted
                                && self.prevented_calls.get() == cap_before
                                && (!promotion || counted.work.joint_evaluations > 0)
                                && self.observe_geometry(&outcome.pose, &outcome.atom_coords)))
                    {
                        if let (Some(progress), Some(start)) =
                            (&self.reference_progress, self.search_started.get())
                        {
                            progress.borrow_mut().observe(
                                outcome.energy.search_objective,
                                local_id,
                                self.calls.get(),
                                start,
                            );
                        }
                        self.pool.borrow_mut().push(CandidatePose {
                            candidate_id: local_id as u64,
                            chain_id: if self.refined_protocol { batch } else { 0 },
                            proposal_index: local_id,
                            pose: outcome.pose.clone(),
                            energy: outcome.energy,
                            heavy_coords: heavy,
                            atom_coords: outcome.atom_coords.clone(),
                            local_termination: outcome.termination,
                            local_truncated: outcome.termination.is_truncated(),
                            local_evaluations: outcome.evaluations,
                            local_iterations: outcome.iterations,
                            max_box_violation_angstrom: violation,
                            feasible: true,
                        });
                    }
                }
                Err(_) => {
                    self.local_errors.set(self.local_errors.get() + 1);
                    self.failed_local_calls
                        .set(self.failed_local_calls.get() + self.calls.get() - before);
                }
            }
            results.push(counted);
        }
        if let Some(start) = self.promotion_started.get().filter(|_| promotion) {
            self.promotion_ms.set(elapsed_ms(start));
        }
        Ok(results)
    }
}

fn candidate_geometry(
    f: &Fixture,
    pose: &Pose,
    coords: &[Vec3],
) -> Result<fd_optim::rmsd::PoseGeometryReport, fd_optim::rmsd::RmsdError> {
    validate_pose_geometry(
        Some(pose),
        coords,
        Some(&f.all_reference),
        &f.geometry.bonds,
        Some((f.bounds.center, f.bounds.size)),
        &GEOMETRY,
    )
}

fn fixture_geometry_valid(f: &Fixture, pose: &Pose, coords: &[Vec3]) -> bool {
    // Preserve the report's error handling for malformed inputs. Normal grid
    // outcomes always carry one finite coordinate per retained atom.
    if coords.len() != f.all_reference.len() || coords.is_empty() || !pose.translation.is_finite() {
        return candidate_geometry(f, pose, coords).is_ok_and(|g| g.valid);
    }
    let q = pose.orientation;
    let norm = q.w().hypot(q.x()).hypot(q.y()).hypot(q.z());
    if !norm.is_finite()
        || (norm - 1.0).abs() > 1e-12
        || pose.torsions.iter().any(|t| !t.is_finite())
    {
        return false;
    }
    let lo = f.bounds.min_corner();
    let hi = f.bounds.max_corner();
    for &p in coords {
        if !p.is_finite() {
            return false;
        }
        let clamped = Vec3::new(
            p.x.max(lo.x).min(hi.x),
            p.y.max(lo.y).min(hi.y),
            p.z.max(lo.z).min(hi.z),
        );
        if p != clamped && (p - clamped).norm() > GEOMETRY.box_feasibility_tolerance {
            return false;
        }
    }
    for (&(a, b), &reference) in f.geometry.bonds.iter().zip(&f.geometry.reference_lengths) {
        if ((coords[a] - coords[b]).norm() - reference).abs() > GEOMETRY.bond_length_tolerance {
            return false;
        }
    }
    // A single component at the strict cutoff proves the pair cannot clash.
    // For the survivors use the same chained hypot as the detailed report.
    for (i, a) in coords.iter().enumerate() {
        for (j, b) in coords.iter().enumerate().skip(i + 1) {
            let delta = *a - *b;
            if delta.x.abs() < CLASH_CUTOFF
                && delta.y.abs() < CLASH_CUTOFF
                && delta.z.abs() < CLASH_CUTOFF
                && delta.norm() < CLASH_CUTOFF
                && !f
                    .geometry
                    .bonds
                    .iter()
                    .any(|&pair| pair == (i, j) || pair == (j, i))
            {
                return false;
            }
        }
    }
    true
}

struct Quality {
    summary: String,
    candidates: Vec<String>,
}

fn quality(f: &Fixture, candidates: &[CandidatePose], metric: &RmsdMetric) -> AnyResult<Quality> {
    let mut candidate_records = Vec::new();
    let mut direct = Vec::new();
    let mut symmetry = Vec::new();
    let mut valid = Vec::new();
    let mut reported = Vec::new();
    let torsions = TorsionAccounting {
        vina_effective_torsions: f.ligand.vina_effective_torsions,
        active_torsion_count: f.ligand.active_torsion_count,
        reported_torsdof: f.ligand.reported_torsdof,
    };
    for (rank, c) in candidates.iter().enumerate() {
        let d = direct_rmsd(&c.heavy_coords, &f.crystal)?;
        let s = automorphism_rmsd(&c.heavy_coords, &f.crystal, &f.graph.permutations)?;
        // This library checker receives all retained atoms: its clash threshold
        // therefore covers those atoms, despite the report's legacy field name.
        let geometry = candidate_geometry(f, &c.pose, &c.atom_coords)?;
        let score = report_score(
            &EnergyBreakdown {
                intermolecular: c.energy.intermolecular,
                intramolecular: c.energy.intramolecular,
                box_penalty: c.energy.box_penalty,
                constraint_penalty: c.energy.constraint_penalty,
                search_objective: c.energy.search_objective,
                evaluation_mode: EvaluationMode::Grid,
            },
            ReportingMode::Docking {
                best_pose_intra_energy: candidates[0].energy.intramolecular,
            },
            torsions,
            profile_for(ScoringProfileId::Vina).rotor_weight(),
        )?;
        let mut j = Json::new();
        j.number("rank", rank + 1);
        j.number("candidate_id", c.candidate_id);
        j.number("chain_id", c.chain_id);
        j.number("proposal_index", c.proposal_index);
        j.float("search_objective_kcal_mol", c.energy.search_objective);
        j.float("reported_vina_score_kcal_mol", score.reported_score);
        j.float("intermolecular_kcal_mol", c.energy.intermolecular);
        j.float("intramolecular_kcal_mol", c.energy.intramolecular);
        j.float("box_penalty_kcal_mol", c.energy.box_penalty);
        j.float("constraint_penalty_kcal_mol", c.energy.constraint_penalty);
        j.float(
            "intramolecular_reference_kcal_mol",
            score.intramolecular_reference,
        );
        j.float("direct_rmsd_angstrom", d);
        j.float("retained_graph_rmsd_angstrom", s);
        j.boolean("geometry_valid", geometry.valid);
        j.number("geometry_violations", geometry.violations.len());
        j.string(
            "geometry_violation_detail",
            &format!("{:?}", geometry.violations),
        );
        j.float(
            "max_bond_deviation_angstrom",
            geometry.max_bond_deviation_angstrom.unwrap_or(0.0),
        );
        j.float(
            "max_all_atom_box_violation_angstrom",
            geometry.max_box_violation_angstrom,
        );
        j.string("local_termination", &format!("{:?}", c.local_termination));
        j.number("local_joint_evaluations", c.local_evaluations);
        j.raw("pose", pose_json(&c.pose));
        j.raw("atom_coords_angstrom", coords_json(&c.atom_coords));
        candidate_records.push(j.finish());
        direct.push(d);
        symmetry.push(s);
        valid.push(geometry.valid);
        reported.push(score.reported_score);
    }
    let mut j = Json::new();
    j.number("returned_count", candidates.len());
    j.optional_float(
        "top1_objective_kcal_mol",
        candidates.first().map(|c| c.energy.search_objective),
    );
    j.optional_float(
        "top1_reported_vina_score_kcal_mol",
        reported.first().copied(),
    );
    j.optional_float("top1_direct_rmsd_angstrom", direct.first().copied());
    j.optional_float(
        "top1_retained_graph_rmsd_angstrom",
        symmetry.first().copied(),
    );
    j.optional_float(
        "topk_best_direct_rmsd_angstrom",
        direct.iter().copied().reduce(f64::min),
    );
    j.optional_float(
        "topk_best_retained_graph_rmsd_angstrom",
        symmetry.iter().copied().reduce(f64::min),
    );
    let success_rmsd = match metric {
        RmsdMetric::DirectAtomOrder => &direct,
        RmsdMetric::SymmetryAware(_) => &symmetry,
    };
    j.boolean(
        "top1_success_2a",
        success_rmsd.first().is_some_and(|&s| s <= SUCCESS_RMSD),
    );
    j.boolean(
        "topk_success_2a",
        success_rmsd.iter().any(|&s| s <= SUCCESS_RMSD),
    );
    j.boolean(
        "top1_geometry_valid",
        valid.first().copied().unwrap_or(false),
    );
    j.boolean(
        "top1_valid_success_2a",
        valid.first().copied().unwrap_or(false)
            && success_rmsd.first().is_some_and(|&s| s <= SUCCESS_RMSD),
    );
    j.boolean(
        "topk_valid_success_2a",
        success_rmsd
            .iter()
            .zip(&valid)
            .any(|(&s, &v)| v && s <= SUCCESS_RMSD),
    );
    j.number("geometry_valid_count", valid.iter().filter(|&&v| v).count());
    Ok(Quality {
        summary: j.finish(),
        candidates: candidate_records,
    })
}

fn config(
    f: &Fixture,
    cohort: &[Pose],
    seed: u64,
    budget: usize,
    local_evals: usize,
) -> SearchConfig {
    let mut c = SearchConfig::new(f.bounds);
    c.seed = seed;
    c.ligand_identity_hash = f.identity;
    c.num_chains = STARTS;
    // At least one real evaluation per solve bounds useful iterations by cap.
    c.proposals_per_chain = budget;
    c.max_init_retries_per_chain = 0;
    c.initial_poses = Some(cohort.to_vec());
    c.max_total_evaluations = Some(budget);
    c.local_opt.variant = OptimizerVariant::Opt00Bfgs;
    c.local_opt.max_evaluations = local_evals;
    c.local_opt.max_iterations = local_evals;
    c.archive_capacity = 64;
    c.archive_rmsd_cutoff = CLUSTER_CUTOFF;
    c.energy_window = None;
    c.num_modes = MODES;
    c.rmsd_metric = RmsdMetric::SymmetryAware(f.graph.clone());
    c
}

fn legacy_strategy(arm: Arm, budget: usize) -> Option<StrategyConfig> {
    match arm {
        Arm::Mc => Some(StrategyConfig::McChains),
        Arm::Lga => Some(StrategyConfig::Lga(LgaConfig {
            population_size: STARTS,
            generations: budget,
            local_search_rate: 1.0,
            ..Default::default()
        })),
        Arm::Csa | Arm::NativeCsa => Some(StrategyConfig::Csa(CsaConfig {
            bank_size: STARTS,
            rounds: budget,
            ..Default::default()
        })),
        Arm::Checkpoint(_)
        | Arm::RebhNoSwap
        | Arm::RebhSwap
        | Arm::RebhR2NoSwap
        | Arm::RebhR2Swap
        | Arm::CsaIndep4
        | Arm::CsaShortMc4
        | Arm::FactorialH0
        | Arm::FactorialH1
        | Arm::FactorialS0
        | Arm::FactorialS1
        | Arm::McMultiEpochE3Csa
        | Arm::McMultiEpochE4Csa => None,
    }
}

#[derive(Clone, Copy)]
struct CandidateRef<'a>(&'a CandidatePose);

impl DiversePoseCandidate for CandidateRef<'_> {
    fn sort_energy(&self) -> f64 {
        self.0.sort_energy()
    }

    fn heavy_coords(&self) -> &[Vec3] {
        self.0.heavy_coords()
    }

    fn tie_break_key(&self) -> (usize, usize, u64) {
        self.0.tie_break_key()
    }
}

fn reference_diagnostics(
    eval: &MeasuredEvaluator<'_>,
    progress: &ReferenceProgress,
    clustering: &ClusteringConfig,
    search_ms: f64,
) -> AnyResult<String> {
    let start = Instant::now();
    let pool = eval.pool.borrow();
    let candidates: Vec<_> = pool.iter().map(CandidateRef).collect();
    let mut all_basins = clustering.clone();
    all_basins.max_modes = pool.len().max(1);
    let basins = cluster_top_k(&candidates, &all_basins)?;
    let mut j = Json::new();
    j.number("unique_reference_basins", basins.len());
    j.optional_float("initial_best_objective_kcal_mol", progress.initial_best);
    j.raw(
        "initial_joint_evaluations",
        progress
            .initial_joint_evaluations
            .map_or_else(|| "null".into(), |calls| calls.to_string()),
    );
    for (key, event) in [
        ("first_new_best", progress.first_new_best),
        ("last_new_best", progress.last_new_best),
    ] {
        j.raw(
            key,
            event.map_or_else(|| "null".into(), ObjectiveImprovement::json),
        );
    }
    let stagnation_origin = if let Some(last) = progress.last_new_best {
        Some((last.joint_evaluations, last.elapsed_ms))
    } else if progress.initial_best.is_some() {
        progress
            .initial_joint_evaluations
            .zip(eval.initial_phase_ms.get())
    } else {
        None
    };
    j.raw(
        "stagnation_joint_evaluations",
        stagnation_origin.map_or_else(
            || "null".into(),
            |(calls, _)| (eval.calls.get() - calls).to_string(),
        ),
    );
    j.optional_float(
        "stagnation_ms",
        stagnation_origin.map(|(_, elapsed)| search_ms - elapsed),
    );
    j.float("post_search_diagnostics_ms", elapsed_ms(start));
    Ok(j.finish())
}

fn replica_config() -> String {
    let mut j = Json::new();
    j.string("schema", "fd-replica-bh-diagnostics-v1");
    j.string("strategy_id", &REPLICA_BH_V1.to_string());
    j.raw(
        "temperatures_kcal_mol",
        array(REPLICA_TEMPERATURES_V1.into_iter().map(number)),
    );
    j.number("ladders", REPLICA_LADDERS_V1);
    j.number("rounds_between_exchanges", REPLICA_EXCHANGE_INTERVAL_V1);
    j.string("slot_layout", "contiguous_ladders_cold_to_hot");
    j.string(
        "exchange_pair_schedule",
        "ladder_local_alternating_even_odd_adjacent",
    );
    j.string(
        "slot_quota",
        "quotient_plus_remainder_in_flat_slot_order_no_redistribution",
    );
    j.string("walker_round_trip", "cold_to_hot_to_cold");
    j.finish()
}

fn replica_diagnostics(replica: &ReplicaReceipt) -> String {
    let mut j = Json::new();
    j.boolean("exchange_enabled", replica.exchange_enabled);
    let work = replica.work;
    let mut receipt = Json::new();
    receipt.number("known_joint_evaluations", work.joint_evaluations);
    receipt.number(
        "known_energy_only_evaluations",
        work.energy_only_evaluations,
    );
    receipt.number("known_other_evaluations", work.other_evaluations);
    receipt.number("unresolved_evaluations", replica.unresolved);
    receipt.boolean("indeterminate", replica.indeterminate);
    receipt.boolean("exact", !replica.indeterminate && replica.unresolved == 0);
    j.raw("work", receipt.finish());
    let d = &replica.diagnostics;
    let mut exchange = Json::new();
    exchange.string(
        "scope",
        if replica.before_fatal_error {
            "before_fatal_error"
        } else {
            "through_search_return"
        },
    );
    for (key, edges) in [
        ("edge_attempts", d.edge_attempts),
        ("edge_accepts", d.edge_accepts),
    ] {
        exchange.raw(
            key,
            array(
                edges
                    .iter()
                    .map(|row| array(row.iter().map(ToString::to_string))),
            ),
        );
    }
    exchange.raw(
        "walker_round_trips",
        array(d.walker_round_trips.iter().map(ToString::to_string)),
    );
    let mut skipped = Json::new();
    for (key, count) in [
        ("exhausted", d.skipped_exhausted),
        ("failed", d.skipped_failed),
        ("cancelled", d.skipped_cancelled),
        ("partial_round", d.skipped_partial_round),
        ("invalid", d.skipped_invalid),
    ] {
        skipped.number(key, count);
    }
    exchange.raw("skipped_pairs", skipped.finish());
    j.raw("exchange", exchange.finish());
    if let Some(s) = &d.steric {
        let mut steric = Json::new();
        steric.number("cross_joint_evaluations", s.cross_joint_evaluations);
        steric.number("cross_invalid_outcomes", s.cross_invalid_outcomes);
        steric.number("promotion_budget", s.promotion_budget);
        steric.number(
            "promotion_joint_evaluations",
            s.promotion_work.joint_evaluations,
        );
        steric.number("promotion_unresolved_evaluations", s.promotion_unresolved);
        steric.number("soft_queued", s.soft_queued);
        steric.number("soft_infeasible", s.soft_infeasible);
        for (label, counts) in [
            ("promotion_attempts_by_slot", s.promotion_attempts),
            ("promotion_accepts_by_slot", s.promotion_accepts),
            ("promotion_joint_work_by_slot", s.promotion_slot_work),
        ] {
            steric.raw(label, array(counts.into_iter().map(|v| v.to_string())));
        }
        j.raw("steric", steric.finish());
    }
    j.finish()
}

struct RunSpec<'a> {
    seed: u64,
    budget: usize,
    time_budget_ms: Option<f64>,
    repeat: usize,
    order: usize,
    arm: Arm,
    cohort: &'a [Pose],
    cohort_digest: &'a str,
}

struct ReplicaReceipt {
    exchange_enabled: bool,
    work: LocalOptWork,
    unresolved: usize,
    indeterminate: bool,
    before_fatal_error: bool,
    diagnostics: ReplicaDiagnostics,
}

/// Captured at the controller boundary, before any restarted slot runs. Hash
/// the observed pose prefix after search so fingerprinting consumes no deadline.
#[derive(Clone, Copy)]
struct CheckpointObservation {
    elapsed_ms: f64,
    joint_calls: usize,
    pool_len: usize,
}

struct CheckpointReceipt {
    diagnostics: CheckpointDiagnostics,
    observed: Option<CheckpointObservation>,
    work: LocalOptWork,
    unresolved: usize,
    indeterminate: bool,
}

impl CheckpointReceipt {
    fn counters_match(&self, calls: usize) -> bool {
        self.work == LocalOptWork::joint(calls)
            && self.unresolved == 0
            && !self.indeterminate
            && self.diagnostics.work_at_checkpoint
                == self.observed.map(|o| LocalOptWork::joint(o.joint_calls))
    }

    fn json(&self, eval: &MeasuredEvaluator<'_>) -> String {
        let d = &self.diagnostics;
        let mut j = Json::new();
        let at = d.work_at_checkpoint.map(|w| w.joint_evaluations);
        for (key, value) in [
            ("checkpoint_before_proposal", d.checkpoint_before_proposal),
            ("joint_evaluations_at_checkpoint", at),
            (
                "measured_joint_evaluations_at_checkpoint",
                self.observed.map(|o| o.joint_calls),
            ),
            (
                "joint_evaluations_after_checkpoint",
                self.observed.map(|o| eval.calls.get() - o.joint_calls),
            ),
            (
                "observer_candidates_at_checkpoint",
                self.observed.map(|o| o.pool_len),
            ),
        ] {
            j.raw(key, value.map_or_else(|| "null".into(), |v| v.to_string()));
        }
        j.optional_float(
            "elapsed_ms_at_checkpoint",
            self.observed.map(|o| o.elapsed_ms),
        );
        let prefix_hash = self.observed.map(|o| {
            let pool = eval.pool.borrow();
            let poses = pool[..o.pool_len].iter().map(|c| &c.pose);
            quote(&eval.fixture.ordered_poses_digest(poses))
        });
        j.raw(
            "observer_prefix_sha256",
            prefix_hash.unwrap_or_else(|| "null".into()),
        );
        j.number("eligible_candidates", d.eligible_candidates);
        j.number("bank_size", d.bank_size);
        j.raw(
            "parent_ids",
            array(d.parent_ids.iter().map(ToString::to_string)),
        );
        j.number("fresh_attempts", d.fresh_attempts);
        j.number("fresh_installed", d.fresh_installed);
        j.number("bank_installed", d.bank_installed);
        j.number("skipped_slots", d.skipped_slots);
        j.number("known_joint_evaluations", self.work.joint_evaluations);
        j.number(
            "known_energy_only_evaluations",
            self.work.energy_only_evaluations,
        );
        j.number("known_other_evaluations", self.work.other_evaluations);
        j.number("unresolved_evaluations", self.unresolved);
        j.boolean("indeterminate", self.indeterminate);
        j.finish()
    }
}

fn refine_hard_controls(
    eval: &MeasuredEvaluator<'_>,
    cfg: &SearchConfig,
    reserve: usize,
) -> AnyResult<usize> {
    let clustering = ClusteringConfig {
        rmsd_cutoff: CLUSTER_CUTOFF,
        max_modes: 2,
        energy_window: None,
        metric: cfg.rmsd_metric.clone(),
    };
    let before = eval.calls.get();
    let mut cohorts: Vec<_> = eval
        .pool
        .borrow()
        .chunk_by(|a, b| a.chain_id == b.chain_id)
        .map(|cohort| cluster_top_k(cohort, &clustering))
        .collect::<Result<_, _>>()?;
    for cohort in &mut cohorts {
        cohort.reverse();
    }
    for _ in 0..clustering.max_modes {
        for cohort in &mut cohorts {
            if eval.calls.get() - before == reserve || eval.cancel.load(Ordering::Relaxed) {
                return Ok(eval.calls.get() - before);
            }
            if let Some(candidate) = cohort.pop() {
                let quota =
                    (reserve - (eval.calls.get() - before)).min(cfg.local_opt.max_evaluations);
                eval.measured_local_batch(&[candidate.pose], &cfg.local_opt, &[quota], 1.0, true)?;
            }
        }
    }
    Ok(eval.calls.get() - before)
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn packed_cohort_digest(raw_digest: &str, starts: &[LocalOptPoseF32]) -> String {
    let mut bytes = b"fd-search-cuda-cohort-v1\0".to_vec();
    bytes.extend(raw_digest.as_bytes());
    bytes.extend((starts.len() as u64).to_le_bytes());
    for start in starts {
        bytes.extend((start.torsions.len() as u64).to_le_bytes());
        for value in start
            .translation
            .into_iter()
            .chain(start.orientation)
            .chain(start.torsions.iter().copied())
        {
            bytes.extend(value.to_bits().to_le_bytes());
        }
    }
    sha256_hex(&bytes)
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn native_candidate(
    f: &Fixture,
    candidate: ResidentCsaCandidate,
    feasible: bool,
) -> AnyResult<CandidatePose> {
    let s = candidate.summary;
    let termination = match s.status {
        0 => LocalOptTermination::GradientConverged,
        1 => LocalOptTermination::MaximumIterations,
        2 => LocalOptTermination::MaximumEvaluations,
        5 => LocalOptTermination::BestStateNotConverged,
        _ => return Err("native CSA returned ineligible termination".into()),
    };
    let outcome = cuda_opt_outcome(
        LocalOptPoseResult {
            pose: candidate.pose,
            inter_energy: s.inter_energy,
            intra_energy: s.intra_energy,
            box_penalty: s.box_penalty,
            total_energy: s.total_energy,
            gradient_norm: s.gradient_norm,
            max_box_violation: s.max_box_violation,
            iterations: s.iterations,
            evaluations: s.evaluations,
            line_search_steps: s.line_search_steps,
            termination,
        },
        &f.system,
    )?;
    Ok(CandidatePose {
        candidate_id: candidate.candidate_id,
        chain_id: usize::try_from(candidate.chain_id)?,
        proposal_index: usize::try_from(candidate.proposal_index)?,
        pose: outcome.pose,
        energy: outcome.energy,
        heavy_coords: f.heavy.iter().map(|&i| outcome.atom_coords[i]).collect(),
        atom_coords: outcome.atom_coords,
        local_termination: outcome.termination,
        local_truncated: outcome.termination.is_truncated(),
        local_evaluations: outcome.evaluations,
        local_iterations: outcome.iterations,
        max_box_violation_angstrom: candidate.box_violation,
        feasible,
    })
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn native_member_json(candidate: &CandidatePose) -> String {
    let mut j = Json::new();
    j.number("candidate_id", candidate.candidate_id);
    j.number("chain_id", candidate.chain_id);
    j.number("proposal_index", candidate.proposal_index);
    j.float(
        "search_objective_kcal_mol",
        candidate.energy.search_objective,
    );
    j.float(
        "box_violation_angstrom",
        candidate.max_box_violation_angstrom,
    );
    j.boolean("feasible", candidate.feasible);
    j.raw("pose", pose_json(&candidate.pose));
    j.finish()
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn native_work_json(j: &mut Json, work: ResidentCsaWork) {
    j.number("measured_joint_evaluations", work.joint_evaluations);
    j.number(
        "measured_energy_only_evaluations",
        work.energy_only_evaluations,
    );
    j.number("measured_other_evaluations", work.other_evaluations);
    j.number("remaining_evaluation_cap", work.remaining);
    j.number("unresolved_evaluation_reservation", work.unresolved);
    j.boolean(
        "evaluations_complete",
        !work.indeterminate && work.unresolved == 0,
    );
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn run_native_csa(
    out: &mut dyn Write,
    options: &Options,
    f: &Fixture,
    native: &NativeFixture,
    spec: RunSpec<'_>,
) -> AnyResult<()> {
    let pack_start = Instant::now();
    let Some(StrategyConfig::Csa(policy)) = legacy_strategy(spec.arm, spec.budget) else {
        return Err("missing native CSA policy".into());
    };
    let cfg = config(f, spec.cohort, spec.seed, spec.budget, options.local_evals);
    let starts = spec
        .cohort
        .iter()
        .map(|pose| cuda_opt_start(pose, &f.system))
        .collect::<Result<Vec<_>, _>>()?;
    let packed_digest = packed_cohort_digest(spec.cohort_digest, &starts);
    let xyz = |v: Vec3| [v.x, v.y, v.z];
    let cutoff = |round| policy.cutoff_for_round(round);
    let resident = ResidentCsaOptions {
        task_id: spec.seed,
        attempt_id: u64::try_from(spec.repeat)?,
        seed: spec.seed,
        ligand_identity_hash: f.identity,
        local_opt: cuda_opt_options(&cfg.local_opt, options.local_evals)?,
        total_evaluations: u64::try_from(spec.budget)?,
        max_device_bytes: u64::MAX,
        chunk_rounds: NATIVE_CSA_CHUNK_ROUNDS,
        search_min: xyz(f.bounds.min_corner()),
        search_max: xyz(f.bounds.max_corner()),
        feasibility_tolerance: BOX_TOLERANCE,
        rounds: policy.rounds,
        initial_cutoff: policy.initial_cutoff_angstrom,
        cutoff_for_round: &cutoff,
        seeds_per_round: policy.seeds_per_round,
        children_per_seed: policy.children_per_seed,
        parent_selection: match policy.parent_selection {
            fd_optim::csa::ParentSelection::LowestEnergyUnused => {
                ResidentCsaParentSelection::LowestEnergyUnused
            }
            fd_optim::csa::ParentSelection::RandomUnused => {
                ResidentCsaParentSelection::RandomUnused
            }
        },
        mutation_weight: policy.operator_weights.mutation,
        crossover_weight: policy.operator_weights.crossover,
        translation_probability: cfg.mutation_probs.translation,
        rotation_probability: cfg.mutation_probs.rotation,
        torsion_probability: cfg.mutation_probs.torsion,
        translation_step_angstrom: cfg.translation_step_angstrom,
        rotation_step_rad: cfg.rotation_step_rad,
        torsion_step_rad: cfg.torsion_step_rad,
    };
    let pack_ms = elapsed_ms(pack_start);
    let search_start = Instant::now();
    let result = run_resident_csa(
        &native.grid,
        &native.ligand,
        native.grid.profile().default_weights(),
        &starts,
        &native.heavy,
        &resident,
        None,
    );
    let search_ms = elapsed_ms(search_start);
    let name = spec.arm.name();
    let run_id = format!(
        "{}-{}-{}-{}-{name}",
        f.name, spec.seed, spec.budget, spec.repeat
    );
    let mut j = Json::new();
    j.string("record", "run");
    j.string("run_id", &run_id);
    j.string("complex", &f.name);
    j.string("strategy", name);
    j.string("scoring_profile", "vina");
    j.string(
        "bank_rmsd_metric",
        RmsdMetric::DirectAtomOrder.metric_name(),
    );
    j.string("success_metric", RmsdMetric::DirectAtomOrder.metric_name());
    j.string("cuda_local_optimizer_mapping", "thread-per-pose");
    j.number("seed", spec.seed);
    j.number("repeat", spec.repeat);
    j.number("execution_order", spec.order);
    j.string("budget_mode", options.budget_mode());
    j.number("evaluation_cap", spec.budget);
    j.string("cohort_sha256", spec.cohort_digest);
    j.string("packed_initial_cohort_sha256", &packed_digest);
    j.number("initial_starts_submitted", starts.len());
    j.string("resolved_native_policy", &format!("{policy:?}"));
    j.float("pack_cohort_and_config_ms", pack_ms);
    j.float("search_ms", search_ms);
    j.float("shared_fixture_setup_ms", f.setup_ms);
    let device = match result {
        Ok(device) => device,
        Err(failure) => {
            j.string("status", "search_error");
            j.string("error", &failure.to_string());
            if let Some(status) = failure.stage_status {
                j.number("native_stage_status", status);
            }
            native_work_json(&mut j, failure.work);
            writeln!(out, "{}", j.finish())?;
            out.flush()?;
            return Ok(());
        }
    };
    native_work_json(&mut j, device.work);
    j.string("stop_reason", &format!("{:?}", device.stop));
    j.number("native_rounds_completed", device.rounds_completed);
    j.number("native_batches_executed", device.batches_executed);
    j.number("native_device_bytes", device.device_bytes);
    j.number("initial_attempts", device.accounting.init_attempts);
    j.number(
        "initial_slots_initialized",
        device.accounting.chains_initialized,
    );
    j.number("proposals_attempted", device.accounting.proposals_attempted);
    j.number("native_local_failures", device.accounting.local_failures);
    j.number("native_truncated", device.accounting.truncated);
    j.number("native_infeasible", device.accounting.infeasible);
    j.number("native_accepted_children", device.accounting.accepted);
    j.number("native_rejected_children", device.accounting.rejected);
    j.float("cuda_start_upload_ms", device.timing.htod_ms);
    j.float("cuda_round_kernel_intervals_ms", device.timing.kernel_ms);
    j.float("cuda_receipt_and_final_readback_ms", device.timing.dtoh_ms);

    let selection_start = Instant::now();
    let bank = device
        .bank
        .into_iter()
        .map(|candidate| native_candidate(f, candidate, true))
        .collect::<AnyResult<Vec<_>>>()?;
    let best = device
        .best
        .map(|candidate| native_candidate(f, candidate, device.best_feasible))
        .transpose()?;
    let clustering = ClusteringConfig {
        rmsd_cutoff: CLUSTER_CUTOFF,
        max_modes: MODES,
        energy_window: None,
        metric: RmsdMetric::DirectAtomOrder,
    };
    let selected = cluster_top_k(&bank, &clustering)?;
    j.float(
        "final_bank_reconstruction_and_selection_ms",
        elapsed_ms(selection_start),
    );
    let metric_start = Instant::now();
    let top = quality(f, &selected, &clustering.metric)?;
    j.raw("native_bank", array(bank.iter().map(native_member_json)));
    j.raw(
        "native_best",
        best.as_ref()
            .map_or_else(|| "null".into(), native_member_json),
    );
    j.raw("native_output", top.summary);
    j.float("metric_and_bank_serialization_ms", elapsed_ms(metric_start));
    j.string(
        "status",
        if selected.is_empty() {
            "no_native_candidate"
        } else {
            "ok"
        },
    );
    writeln!(out, "{}", j.finish())?;
    for candidate in top.candidates {
        let mut j = Json::new();
        j.string("record", "candidate");
        j.string("run_id", &run_id);
        j.string("selection", "native_bank_top_k");
        j.string("identity_scope", "native_strategy_candidate_lineage");
        j.raw("candidate", candidate);
        writeln!(out, "{}", j.finish())?;
    }
    out.flush()?;
    Ok(())
}

fn run_one(
    out: &mut dyn Write,
    options: &Options,
    f: &Fixture,
    spec: RunSpec<'_>,
) -> AnyResult<()> {
    if spec.arm == Arm::NativeCsa {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            let FixtureGrid::Native(native) = &f.grid else {
                return Err("native_csa requires a CUDA fixture".into());
            };
            return run_native_csa(out, options, f, native, spec);
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        return Err("native_csa requires 64-bit Linux with NVIDIA CUDA".into());
    }
    let name = spec.arm.name();
    let reserve = if options.has_replica_arms() && options.has_steric_arms() {
        reference_reserve_v2(spec.budget)
    } else {
        0
    };
    let policy = legacy_strategy(spec.arm, spec.budget - reserve);
    let cfg = config(
        f,
        spec.cohort,
        spec.seed,
        if spec.arm.is_steric() || spec.arm.factorial_cell().is_some() {
            spec.budget
        } else {
            spec.budget - reserve
        },
        options.local_evals,
    );
    let budget_label = spec
        .time_budget_ms
        .map(|ms| format!("time{ms}ms"))
        .unwrap_or_else(|| spec.budget.to_string());
    let run_id = format!(
        "{}-{}-{}-{}-{}",
        f.name, spec.seed, budget_label, spec.repeat, name
    );
    let cancel = AtomicBool::new(false);
    let mut eval = MeasuredEvaluator::new(f, spec.budget, &cancel)?;
    eval.factorial_capture = spec.arm.factorial_cell().is_some();
    eval.refined_protocol = (options.has_replica_arms() && options.has_steric_arms())
        || options.has_factorial_arms()
        || options.has_checkpoint_arms();
    if options.has_checkpoint_arms() {
        eval.checkpoint_geometry
            .replace(Some(BatchGeometry::default()));
    }
    if spec.arm.is_steric() {
        eval.steric = Some(PreparedStericGridEvaluator::new(
            eval.prepared,
            f.repulsion_grid.as_ref().ok_or("missing steric grid")?,
        )?);
    }
    if options.has_replica_arms() || options.has_checkpoint_arms() {
        eval.reference_progress = Some(RefCell::default());
    }
    let start = Instant::now();
    eval.begin_search(start, spec.time_budget_ms)?;
    let mut checkpoint = None;
    let mut csa_traj_label: Option<&'static str> = None;
    let mut multi_epoch_diag: Option<MultiEpochDiagnostics> = None;
    let mut factorial_diag = None;
    let mut factorial_failure = None;
    let (mut result, mut replica) = if let Some(policy) = &policy {
        (run_strategy(&eval, &cfg, policy, Some(&cancel)), None)
    } else if let Some(cell) = spec.arm.factorial_cell() {
        csa_traj_label = Some(cell.name());
        let conditions = REPLICA_LAMBDAS_V2.map(|lambda| ConditionEvaluator {
            measured: &eval,
            lambda,
            promotion: false,
        });
        let handles = std::array::from_fn(|i| &conditions[i] as &dyn PoseSearchEvaluator);
        let promotion = ConditionEvaluator {
            measured: &eval,
            lambda: 1.0,
            promotion: true,
        };
        match run_steric_bank_factorial_with_observer(
            handles,
            &promotion,
            &cfg,
            cell,
            &|c| fixture_geometry_valid(f, &c.pose, &c.atom_coords),
            &|candidate| {
                if let Some(progress) = &eval.reference_progress {
                    progress.borrow_mut().observe(
                        candidate.energy.search_objective,
                        eval.local_calls.get() - 1,
                        eval.calls.get(),
                        start,
                    );
                }
                eval.pool.borrow_mut().push(candidate.clone());
            },
            Some(&cancel),
        ) {
            Ok((counted, diag)) => {
                factorial_diag = Some(diag);
                (Ok(counted.result), None)
            }
            Err(failed) => {
                let ([work], [unresolved], [indeterminate]) = (
                    failed.task_work.as_slice(),
                    failed.task_unresolved_evaluations.as_slice(),
                    failed.task_indeterminate_evaluations.as_slice(),
                ) else {
                    return Err(
                        "factorial controller returned an invalid single-task receipt".into(),
                    );
                };
                factorial_failure = Some((*work, *unresolved, *indeterminate));
                (Err(failed.error), None)
            }
        }
    } else if matches!(spec.arm, Arm::McMultiEpochE3Csa | Arm::McMultiEpochE4Csa) {
        csa_traj_label = Some(spec.arm.name());
        let num_epochs = match spec.arm {
            Arm::McMultiEpochE3Csa => 3,
            Arm::McMultiEpochE4Csa => 4,
            _ => unreachable!(),
        };
        let multi_cfg = MultiEpochConfig {
            num_epochs,
            ..Default::default()
        };
        let (run, diag) = run_multi_epoch_mc(
            &eval,
            &cfg,
            &multi_cfg,
            &|c| fixture_geometry_valid(f, &c.pose, &c.atom_coords),
            Some(&cancel),
        );
        multi_epoch_diag = Some(diag);
        match run {
            Ok(counted) => (Ok(counted.result), None),
            Err(failed) => (Err(failed.error), None),
        }
    } else if let Arm::Checkpoint(mode) = spec.arm {
        let observed = Cell::new(None);
        let due = |work: LocalOptWork| {
            let elapsed = elapsed_ms(start);
            let reached = match spec.time_budget_ms {
                Some(ms) => elapsed >= ms * (2.0 / 3.0),
                // ceil(2 * cap / 3) without integer overflow
                None => work.joint_evaluations >= spec.budget - spec.budget / 3,
            };
            if reached {
                // The bank is frozen. Only fresh restart slots still need a
                // geometry check, so stop retaining rows for reuse.
                eval.checkpoint_geometry.replace(None);
                observed.set(Some(CheckpointObservation {
                    elapsed_ms: elapsed,
                    joint_calls: eval.calls.get(),
                    pool_len: eval.pool.borrow().len(),
                }));
            }
            reached
        };
        let (run, diagnostics) = run_checkpoint_mc(
            &eval,
            &cfg,
            mode,
            &due,
            &|c| eval.checkpoint_candidate_valid(c),
            Some(&cancel),
        );
        let (result, work, unresolved, indeterminate) = match run {
            Ok(counted) => (Ok(counted.result), counted.work, 0, false),
            Err(failure) => {
                let ([work], [unresolved], [indeterminate]) = (
                    failure.task_work.as_slice(),
                    failure.task_unresolved_evaluations.as_slice(),
                    failure.task_indeterminate_evaluations.as_slice(),
                ) else {
                    return Err("checkpoint MC returned an invalid single-task receipt".into());
                };
                (Err(failure.error), *work, *unresolved, *indeterminate)
            }
        };
        checkpoint = Some(CheckpointReceipt {
            diagnostics,
            observed: observed.get(),
            work,
            unresolved,
            indeterminate,
        });
        (result, None)
    } else if matches!(spec.arm, Arm::CsaIndep4 | Arm::CsaShortMc4) {
        let mode = match spec.arm {
            Arm::CsaIndep4 => CsaChildTrajectoryMode::IndependentChildren,
            Arm::CsaShortMc4 => CsaChildTrajectoryMode::ShortMcTrajectory,
            _ => unreachable!(),
        };
        csa_traj_label = Some(match mode {
            CsaChildTrajectoryMode::IndependentChildren => "csa-indep4-v1",
            CsaChildTrajectoryMode::ShortMcTrajectory => "csa-short-mc4-v1",
        });
        let traj_cfg = CsaChildTrajectoryConfig {
            csa: CsaConfig {
                bank_size: STARTS,
                rounds: spec.budget,
                children_per_seed: 4,
                operator_weights: OperatorWeights {
                    mutation: 1.0,
                    crossover: 0.0,
                },
                ..Default::default()
            },
            mode,
            temperature_kcal_mol: 1.2,
        };
        match run_csa_child_trajectory_counted(&eval, &cfg, &traj_cfg, Some(&cancel)) {
            Ok((counted, _diag)) => (Ok(counted.result), None),
            Err(failed) => (Err(failed.error), None),
        }
    } else {
        let exchange_enabled = spec.arm.exchange_enabled().ok_or("missing replica arm")?;
        let run = if spec.arm.is_steric() {
            let conditions = REPLICA_LAMBDAS_V2.map(|lambda| ConditionEvaluator {
                measured: &eval,
                lambda,
                promotion: false,
            });
            let handles = std::array::from_fn(|i| &conditions[i] as &dyn PoseSearchEvaluator);
            let promotion = ConditionEvaluator {
                measured: &eval,
                lambda: 1.0,
                promotion: true,
            };
            run_replica_bh_v2(
                handles,
                &promotion,
                &cfg,
                exchange_enabled,
                &|c| fixture_geometry_valid(f, &c.pose, &c.atom_coords),
                Some(&cancel),
            )
        } else {
            run_replica_bh_v1(&eval, &cfg, exchange_enabled, Some(&cancel))
        };
        match run {
            Ok((counted, diagnostics)) => (
                Ok(counted.result),
                Some(ReplicaReceipt {
                    exchange_enabled,
                    work: counted.work,
                    unresolved: 0,
                    indeterminate: false,
                    before_fatal_error: false,
                    diagnostics,
                }),
            ),
            Err(failed) => {
                let receipt = failed.failure;
                let ([work], [unresolved], [indeterminate]) = (
                    receipt.task_work.as_slice(),
                    receipt.task_unresolved_evaluations.as_slice(),
                    receipt.task_indeterminate_evaluations.as_slice(),
                ) else {
                    return Err("replica search returned an invalid single-task receipt".into());
                };
                (
                    Err(receipt.error),
                    Some(ReplicaReceipt {
                        exchange_enabled,
                        work: *work,
                        unresolved: *unresolved,
                        indeterminate: *indeterminate,
                        before_fatal_error: true,
                        diagnostics: *failed.diagnostics,
                    }),
                )
            }
        }
    };
    let mut promotion_used = replica
        .as_ref()
        .and_then(|r| r.diagnostics.steric.as_ref())
        .map_or(0, |r| r.promotion_work.joint_evaluations);
    if spec.arm.factorial_cell().is_some() && eval.promotion_started.get().is_some() {
        promotion_used = eval.calls.get() - eval.promotion_start_calls.get();
    }
    if spec.arm.factorial_cell().is_none() && !spec.arm.is_steric() && reserve > 0 {
        if let Ok(r) = &mut result {
            promotion_used = refine_hard_controls(&eval, &cfg, reserve)?;
            r.accounting.total_joint_evaluations += promotion_used;
            if let Some(replica) = &mut replica {
                replica.work.joint_evaluations += promotion_used;
            }
        }
    }
    let search_ms = elapsed_ms(start);
    let extra_grid_ms = if spec.arm.is_steric() {
        f.repulsion_grid_ms
    } else {
        0.0
    };
    let selection_start = Instant::now();
    let clustering = ClusteringConfig {
        rmsd_cutoff: CLUSTER_CUTOFF,
        max_modes: MODES,
        energy_window: None,
        metric: RmsdMetric::SymmetryAware(f.graph.clone()),
    };
    let common = cluster_top_k(&eval.pool.borrow(), &clustering)?;
    let selection_ms = elapsed_ms(selection_start);
    let metric_start = Instant::now();
    let common_quality = quality(f, &common, &clustering.metric)?;
    let native_quality = quality(
        f,
        result
            .as_ref()
            .map(|r| r.candidates.as_slice())
            .unwrap_or(&[]),
        &clustering.metric,
    )?;
    let reference = eval
        .reference_progress
        .as_ref()
        .map(|progress| reference_diagnostics(&eval, &progress.borrow(), &clustering, search_ms))
        .transpose()?;
    let replica_json = replica.as_ref().map(replica_diagnostics);
    let checkpoint_json = checkpoint.as_ref().map(|r| r.json(&eval));
    let metric_ms = elapsed_ms(metric_start);
    let observed = eval.initial_observed.borrow();
    let starts_match = observed.as_slice() == spec.cohort;
    let mut j = Json::new();
    j.string("record", "run");
    j.string("run_id", &run_id);
    j.string("complex", &f.name);
    j.string("strategy", name);
    j.number("seed", spec.seed);
    j.number("repeat", spec.repeat);
    j.number("execution_order", spec.order);
    j.string("budget_mode", options.budget_mode());
    j.optional_float("time_budget_ms", spec.time_budget_ms);
    j.number("evaluation_cap", spec.budget);
    j.string("cohort_sha256", spec.cohort_digest);
    j.string("observed_initial_sha256", &f.cohort_digest(&observed));
    j.number("initial_starts_observed", observed.len());
    j.boolean("initial_starts_match", starts_match);
    j.number(
        "initial_solves_with_backend_work",
        eval.initial_with_work.get(),
    );
    j.number("initial_solves_completed", eval.initial_completed.get());
    j.number("initial_local_errors", eval.initial_errors.get());
    j.optional_float("initial_local_phase_ms", eval.initial_phase_ms.get());
    j.boolean(
        "initialization_interrupted_by_deadline",
        eval.initial_deadline_interrupted.get(),
    );
    j.raw(
        "initialization_completed_before_deadline",
        spec.time_budget_ms
            .map(|limit| {
                (eval.initial_completed.get() == STARTS
                    && eval.initial_phase_ms.get().is_some_and(|ms| ms <= limit))
                .to_string()
            })
            .unwrap_or_else(|| "null".into()),
    );
    j.number("measured_joint_evaluations", eval.calls.get());
    if spec.arm.factorial_cell().is_some()
        || (options.has_replica_arms() && options.has_steric_arms())
    {
        let reference_reserve = if spec.arm.factorial_cell().is_some() {
            reference_reserve_v2(spec.budget)
        } else {
            reserve
        };
        let mut stage = Json::new();
        stage.number("reference_evaluation_reserve", reference_reserve);
        stage.number("reference_joint_evaluations", promotion_used);
        stage.number(
            "search_joint_evaluations",
            eval.calls.get() - promotion_used,
        );
        stage.float("reference_local_stage_ms", eval.promotion_ms.get());
        stage.float(
            "search_and_controller_ms",
            search_ms - eval.promotion_ms.get(),
        );
        stage.float("repulsion_grid_setup_ms", extra_grid_ms);
        j.raw("reference_stage", stage.finish());
    }
    j.number(
        "unused_evaluation_cap",
        spec.budget.saturating_sub(eval.calls.get()),
    );
    j.number("measured_energy_only_evaluations", 0);
    j.number(
        "unknown_evaluation_work",
        factorial_failure.map_or(0, |(_, unresolved, _)| unresolved),
    );
    if let Some((work, unresolved, indeterminate)) = factorial_failure {
        let mut receipt = Json::new();
        receipt.number("known_joint_evaluations", work.joint_evaluations);
        receipt.number(
            "known_energy_only_evaluations",
            work.energy_only_evaluations,
        );
        receipt.number("known_other_evaluations", work.other_evaluations);
        receipt.number("unresolved_evaluations", unresolved);
        receipt.boolean("indeterminate", indeterminate);
        j.raw("factorial_failure_work", receipt.finish());
    }
    j.number("backend_evaluation_errors", eval.backend_errors.get());
    j.number("prevented_calls_at_cap", eval.prevented_calls.get());
    j.number(
        "prevented_calls_at_deadline",
        eval.prevented_deadline_calls.get(),
    );
    j.boolean(
        "deadline_guard_triggered",
        eval.prevented_deadline_calls.get() > 0,
    );
    j.optional_float(
        "first_deadline_guard_elapsed_ms",
        eval.first_deadline_guard_ms.get(),
    );
    j.optional_float(
        "deadline_overshoot_ms",
        spec.time_budget_ms.map(|ms| (search_ms - ms).max(0.0)),
    );
    j.optional_float(
        "deadline_guard_to_search_return_ms",
        eval.first_deadline_guard_ms
            .get()
            .map(|ms| (search_ms - ms).max(0.0)),
    );
    j.number(
        "deadline_interrupted_local_solves",
        eval.deadline_interrupted_solves.get(),
    );
    j.string(
        "budget_termination",
        if eval.prevented_deadline_calls.get() > 0 {
            "search_time_deadline"
        } else if eval.calls.get() >= spec.budget {
            if spec.time_budget_ms.is_some() {
                "evaluation_safety_cap"
            } else {
                "evaluation_cap"
            }
        } else if spec.time_budget_ms.is_some_and(|ms| search_ms >= ms) {
            "time_elapsed_during_native_finalization"
        } else {
            "native_termination"
        },
    );
    j.number("local_solves", eval.local_calls.get());
    j.number("local_errors", eval.local_errors.get());
    j.number(
        "measured_calls_in_failed_solves",
        eval.failed_local_calls.get(),
    );
    j.number("common_pool_count", eval.pool.borrow().len());
    let mut terms = Json::new();
    for (key, &value) in eval.terminations.borrow().iter() {
        terms.number(key, value);
    }
    j.raw("local_terminations", terms.finish());
    j.float("search_ms", search_ms);
    j.float("local_optimization_ms", eval.local_ms.get());
    j.float("common_selection_ms", selection_ms);
    j.float("search_plus_selection_ms", search_ms + selection_ms);
    j.float("metric_and_candidate_serialization_ms", metric_ms);
    j.float("shared_fixture_setup_ms", f.setup_ms);
    let sharing_runs =
        options.seeds.len() * options.conditions().len() * options.repeats * options.arms.len();
    j.float(
        "amortized_prepared_task_ms",
        f.setup_ms / sharing_runs as f64
            + extra_grid_ms
                / if spec.arm.is_steric() {
                    (options.seeds.len()
                        * options.conditions().len()
                        * options.repeats
                        * options.arms.iter().filter(|arm| arm.is_steric()).count())
                        as f64
                } else {
                    1.0
                }
            + search_ms
            + selection_ms
            + metric_ms,
    );
    j.float(
        "standalone_prepared_task_estimate_ms",
        f.setup_ms + extra_grid_ms + search_ms + selection_ms + metric_ms,
    );
    j.string("timing_scope", "CPU search includes initialization, native selection and capture; common selection separate; prepared totals are stage-sum estimates excluding raw preparation, process startup, cohort/config construction and output IO");
    if let Some(policy) = &policy {
        j.string("resolved_native_policy", &format!("{policy:?}"));
    } else if let Some(label) = csa_traj_label {
        j.string("resolved_native_policy", label);
    } else if let Arm::Checkpoint(_) = spec.arm {
        j.string("resolved_native_policy", spec.arm.name());
    } else if let Some(r) = &replica {
        j.string(
            "resolved_native_policy",
            &format!(
                "{} exchange_enabled={}",
                if spec.arm.is_steric() {
                    REPLICA_BH_V2
                } else {
                    REPLICA_BH_V1
                },
                r.exchange_enabled
            ),
        );
    }
    if let Some(reference) = reference {
        j.raw("reference_diagnostics", reference);
    }
    if let Some(replica_json) = replica_json {
        j.raw("replica_bh", replica_json);
    }
    if let Some(diag) = factorial_diag {
        let mut fb = Json::new();
        fb.string("cell", diag.cell.name());
        fb.number("checkpoint_evals", diag.checkpoint_evals);
        fb.number("bank_size_at_checkpoint", diag.bank_size_at_checkpoint);
        fb.number("bank_restarts_applied", diag.bank_restarts_applied);
        fb.number("bank_underfill", diag.bank_underfill);
        fb.number("fresh_restarts_applied", diag.fresh_restarts_applied);
        fb.number("soft_promotions_attempted", diag.soft_promotions_attempted);
        fb.number("soft_promotions_qualified", diag.soft_promotions_qualified);
        fb.number("exchange_attempts", diag.exchange_attempts);
        fb.number("exchange_accepts", diag.exchange_accepts);
        fb.number("promotion_budget", diag.promotion_budget);
        fb.number(
            "search_joint_evaluations",
            diag.search_work.joint_evaluations,
        );
        fb.number(
            "promotion_joint_evaluations",
            diag.promotion_work.joint_evaluations,
        );
        j.raw("factorial_bank", fb.finish());
    }
    if let Some(checkpoint_json) = checkpoint_json {
        j.raw("checkpoint_mc", checkpoint_json);
    }
    if let Some(diag) = &multi_epoch_diag {
        let mut me = Json::new();
        me.number("config_num_epochs", diag.config_num_epochs);
        me.number("triggered_epochs", diag.triggered_epochs.len());
        me.number("total_eligible_candidates", diag.total_eligible_candidates);
        me.number("total_bank_installed", diag.total_bank_installed);
        me.number("total_fresh_attempts", diag.total_fresh_attempts);
        me.number("total_fresh_installed", diag.total_fresh_installed);
        me.number("total_skipped_slots", diag.total_skipped_slots);
        me.number("final_bank_size", diag.final_bank_size);
        j.raw("multi_epoch_mc", me.finish());
    }
    j.raw("common_output", common_quality.summary);
    j.raw("native_output", native_quality.summary);
    match &result {
        Ok(r) => {
            let controller_matches = r.accounting.total_joint_evaluations == eval.calls.get()
                && r.accounting.total_energy_only_evaluations == 0;
            let replica_mismatch = replica.as_ref().is_some_and(|receipt| {
                !controller_matches || receipt.work != LocalOptWork::joint(eval.calls.get())
            });
            let checkpoint_mismatch = checkpoint.as_ref().is_some_and(|receipt| {
                !controller_matches || !receipt.counters_match(eval.calls.get())
            });
            j.string(
                "status",
                if replica_mismatch
                    || checkpoint_mismatch
                    || (spec.arm.factorial_cell().is_some() && !controller_matches)
                {
                    "search_error"
                } else if eval.initial_deadline_interrupted.get() {
                    "initialization_deadline_exhausted"
                } else if common.is_empty() {
                    "no_common_candidate"
                } else {
                    "ok"
                },
            );
            if replica_mismatch {
                j.string(
                    "error",
                    "replica controller work differs from independent evaluation counts",
                );
            }
            if checkpoint_mismatch {
                j.string(
                    "error",
                    "checkpoint MC controller work differs from independent evaluation counts",
                );
            }
            j.string("stop_reason", &format!("{:?}", r.stop_reason));
            j.number(
                "controller_joint_evaluations",
                r.accounting.total_joint_evaluations,
            );
            j.number(
                "controller_energy_only_evaluations",
                r.accounting.total_energy_only_evaluations,
            );
            j.boolean("controller_matches_measured", controller_matches);
            j.string(
                "counter_accounting_status",
                if controller_matches {
                    "controller_and_independent_actual_counters_agree"
                } else {
                    "controller_differs_use_independent_actual_calls_and_inspect_failures"
                },
            );
            j.string("controller_accounting", &format!("{:?}", r.accounting));
            j.number("initial_slots_initialized", r.accounting.chains_initialized);
            j.number(
                "initial_slots_failed",
                r.accounting.chains_failed_initialization,
            );
            j.number("initial_attempts", r.accounting.init_attempts);
            j.number("proposals_attempted", r.accounting.proposals_attempted);
            j.number(
                "proposals_local_failure",
                r.accounting.proposals_rejected_local_failure,
            );
            j.number("proposals_infeasible", r.accounting.proposals_infeasible);
        }
        Err(e) => {
            j.string("status", "search_error");
            j.string("error", &e.to_string());
            j.string(
                "counter_accounting_status",
                if factorial_failure.is_some() {
                    "factorial_failure_work_recorded"
                } else {
                    "controller_unavailable_independent_actual_calls_known"
                },
            );
            j.raw("controller_joint_evaluations", "null".into());
            j.raw("controller_matches_measured", "null".into());
        }
    }
    writeln!(out, "{}", j.finish())?;
    for (selection, records) in [
        ("common", common_quality.candidates),
        ("native", native_quality.candidates),
    ] {
        for candidate in records {
            let mut j = Json::new();
            j.string("record", "candidate");
            j.string("run_id", &run_id);
            j.string("selection", selection);
            j.string(
                "identity_scope",
                if selection == "common" && spec.arm.factorial_cell().is_none() {
                    "observer_capture_ordinal_not_native_lineage"
                } else {
                    "native_strategy_candidate_lineage"
                },
            );
            j.raw("candidate", candidate);
            writeln!(out, "{}", j.finish())?;
        }
    }
    out.flush()?;
    eprintln!("{run_id}: calls={} common={} search={search_ms:.3} ms selection={selection_ms:.3} ms starts_match={starts_match}", eval.calls.get(), common.len());
    Ok(())
}

fn run(options: Options) -> AnyResult<()> {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    if options.matched_lga {
        return matched_lga::run(&options);
    }
    let cuda = if options.native_csa() {
        let start = Instant::now();
        let session = CudaSession::new(options.cuda_device_ordinal.unwrap_or(0))?;
        Some((session, elapsed_ms(start)))
    } else {
        None
    };
    let writer: Box<dyn Write> = match &options.output {
        Some(path) => Box::new(File::options().write(true).create_new(true).open(path)?),
        None => Box::new(std::io::stdout()),
    };
    let mut out = BufWriter::new(writer);
    let mut header = Json::new();
    header.string("record", "protocol");
    header.string(
        "schema",
        if cuda.is_some() {
            "fd-search-policy-native-csa-v1"
        } else if options.has_checkpoint_arms() {
            "fd-search-policy-cpu-checkpoint-v1"
        } else if options.has_replica_arms() && options.has_steric_arms() {
            "fd-search-policy-cpu-v3"
        } else if options.has_replica_arms() {
            "fd-search-policy-cpu-v2"
        } else {
            "fd-search-policy-cpu-v1"
        },
    );
    header.string("budget_mode", options.budget_mode());
    header.string("source_revision", &options.source_revision);
    header.string(
        "harness_source_sha256",
        &sha256_hex(include_bytes!("search_policy_bench.rs")),
    );
    if let Some((session, creation_ms)) = &cuda {
        let device = session.device_info();
        header.string("backend", "native_cuda_csa_fp32_vina_grid");
        header.raw("arms", array([quote(Arm::NativeCsa.name())]));
        header.number("cuda_device_ordinal", device.ordinal);
        header.string("cuda_device_name", &device.name);
        header.raw(
            "cuda_compute_capability",
            array([device.compute_major, device.compute_minor].map(|n| n.to_string())),
        );
        header.number("cuda_driver_version", device.driver_version);
        header.float("cuda_session_creation_ms", *creation_ms);
        header.string("cuda_ptx_source", "rust-bundled");
        header.string("cuda_ptx_sha256", &fd_cuda::grid_ptx_sha256());
        header.string("cuda_grid_kernel", "fd_vina_build_grid_checked_f32");
        header.string(
            "cuda_local_optimizer_kernel",
            "fd_vina_population_solve_bfgs_thread_f32",
        );
        header.string("scoring_profile", "vina");
        header.string("cuda_local_optimizer_mapping", "thread-per-pose");
        header.number("native_chunk_rounds", NATIVE_CSA_CHUNK_ROUNDS);
    } else {
        header.string("backend", "single_thread_cpu_fp64_vina_grid");
    }
    header.string("optimizer", "opt00_bfgs_armijo_frozen_exploratory_baseline");
    header.number("starts", STARTS);
    header.number("local_evaluations", options.local_evals);
    header.number("local_max_iterations", options.local_evals);
    header.number("repeats", options.repeats);
    if cuda.is_none() {
        header.number("grid_threads", options.grid_threads);
    }
    header.float("grid_spacing_angstrom", GRID_SPACING);
    header.number("top_k", MODES);
    header.float("cluster_cutoff_angstrom", CLUSTER_CUTOFF);
    header.float("success_rmsd_angstrom", SUCCESS_RMSD);
    header.number("max_init_retries", 0);
    header.raw(
        "complexes",
        array(options.complexes.iter().map(|v| quote(v))),
    );
    header.raw(
        "seeds",
        array(options.seeds.iter().map(ToString::to_string)),
    );
    header.raw(
        "evaluation_caps",
        if options.time_budgets_ms.is_empty() {
            array(options.budgets.iter().map(ToString::to_string))
        } else {
            array([options.time_evaluation_cap.to_string()])
        },
    );
    header.raw(
        "time_budgets_ms",
        array(options.time_budgets_ms.iter().copied().map(number)),
    );
    header.raw(
        "time_evaluation_cap",
        if options.time_budgets_ms.is_empty() {
            "null".into()
        } else {
            options.time_evaluation_cap.to_string()
        },
    );
    header.number(
        "expected_runs",
        options.complexes.len()
            * options.seeds.len()
            * options.conditions().len()
            * options.repeats
            * options.arms.len(),
    );
    header.string("quality_scope", "receptor-frame direct and retained-graph heavy-atom RMSD; no alignment; reference only used after search");
    header.string(
        "stereo_status",
        "unknown: fdmol-v1 does not provide complete stereo metadata",
    );
    header.string("geometry_scope", "finite pose, unit quaternion, retained all-atom bond drift <=1e-4 A, nonbonded separation >=0.5 A and all-atom box tolerance 1e-3 A; not PoseBusters");
    if cuda.is_some() {
        header.string("native_policy_scope", "frozen CPU CSA proposal and cutoff settings on the exact uploaded cohort; native direct-RMSD bank, fixed global evaluation cap, zero retries");
        header.string("native_output_policy", "direct receptor-frame RMSD 2A clustering, K=9, no energy window, using only the final native bank; the device best is recorded separately");
        header.string("success_metric", "direct-atom-order-rmsd");
        header.string("counter_scope", "device-settled calls include failed solver work; prelaunch caps reserve work and receive unused credits back; a failure can leave unresolved reservations");
        header.string("initial_slot_accounting_scope", "raw CPU cohort and packed FP32 start fingerprints name the submitted inputs; initial_attempts counts admitted rows and initial_slots_initialized is seed-bank occupancy");
        header.string("timing_design", "CUDA session and shared fixture grid build precede search; each repeat packs starts and allocates a fresh workspace; search includes upload, all resident rounds and final device readback; final host reconstruction, clustering, metrics and JSONL output are outside search");
    } else {
        header.string("common_output_policy", if options.has_factorial_arms() { "factorial cells capture eligible position-zero hard minima and qualified terminal hard promotions before native clustering; common output uses objective-sorted retained-graph 2A clustering, K=9, no energy window" } else if options.has_checkpoint_arms() { "geometry-checked hard local outcomes, including Metropolis-rejected proposals; objective-sorted retained-graph 2A clustering, K=9, no energy window; separate from restart banks" } else if options.has_steric_arms() { "geometry-checked hard local outcomes and qualified hard promotions; objective-sorted greedy retained-graph 2A clustering, K=9, no energy window; never feeds back" } else { "all eligible finite feasible local minima, including native-rejected proposals; objective-sorted greedy retained-graph 2A clustering, K=9, no energy window, no pool truncation; never feeds back" });
        header.string("native_policy_scope", if options.has_checkpoint_arms() { "16 hard-objective MC chains with native output retention; fixed restart slots and per-slot evaluation quotas" } else { "complete untuned policies; MC chain quotas, LGA population with local rate 1, CSA bank and default cutoff schedule differ; native retention remains different" });
        header.string("counter_scope", "independent attempted backend energy+gradient calls including failures; hard cap prevents excess calls; no unmeasured evaluator work");
        header.string("initial_slot_accounting_scope", "controller-native initialized/failed slot counts; CSA duplicate minima can reduce accepted bank slots without local-solve errors; observed raw starts and local_errors are recorded independently");
        header.string("timing_design", "rotate arm order across seed/budget/repeat; reused prepared grid; repeats are timing replicates, not independent quality seeds; timed repetitions can stop at different search states; no timed warmup omitted");
        header.string("deadline_scope", "optional monotonic deadline begins immediately before run_strategy and is checked before backend calls; initialization is charged, no grace period; in-flight calls and native finalization may overshoot; common output selection is outside deadline; cancelled local solves are discarded with spent work recorded; no watchdog thread");
        header.string("initial_deadline_scope", "observed raw inputs can include guard-denied solves; real-work, completed-solve and initial-local-error counts are separate; initialization_interrupted_by_deadline sets failure status even if partial candidates exist; native early-empty stop reason may remain AllChainsFailedInitialization");
    }
    header.string(
        "local_config",
        &format!(
            "{:?}",
            LocalOptConfig {
                max_evaluations: options.local_evals,
                max_iterations: options.local_evals,
                ..Default::default()
            }
        ),
    );
    if cuda.is_none() {
        header.string("mc_config", "temperature=1.2 kcal/mol; translation_step=2A; rotation_step=1rad; torsion_step=pi; mutation probabilities=0.35/0.35/0.30; horizon=global cap per chain; native archive=64");
    }
    if options.has_checkpoint_arms() {
        header.string("checkpoint_rule", "first whole-batch proposal boundary at or beyond two thirds of the evaluation cap or search-time budget; initialization included; nullable receipt when the search ends earlier");
        header.string("restart_bank", "hard geometry-qualified stage-one minima, including rejected proposals; energy-only or fixed 2A retained-graph receptor-frame RMSD bank of 16; two lowest-energy available parents installed without repeat minimization");
        header.string("restart_slots", "zero-based 0-11 continue; 12-15 continue in control or draw fresh in fresh arm; energy and CSA install parents into 12-13 and draw fresh in 14-15; fresh solves consume slot quota");
        header.string("observer_prefix_sha256_scope", "ordered geometry-qualified hard poses captured before restart, hashed with the same fixture-bound encoding as the initial cohort; excludes energies, native lineage, and time");
    }
    if options.has_checkpoint_arms()
        || options.has_replica_arms()
        || options.has_csa_trajectory_arms()
        || options.has_factorial_arms()
        || options.has_multi_epoch_arms()
    {
        header.raw(
            "arms",
            array(options.arms.iter().map(|arm| quote(arm.name()))),
        );
    }
    if options.has_replica_arms() {
        header.raw("replica_bh", replica_config());
        header.string(
            "reference_refinement",
            if options.has_steric_arms() {
                "floor_15_percent_of_total_joint_cap_hard_refinement"
            } else {
                "none_search_only_smoke"
            },
        );
        if options.has_steric_arms() {
            let mut r2 = Json::new();
            r2.string("strategy_id", &REPLICA_BH_V2.to_string());
            r2.float("temperature_kcal_mol", 1.2);
            r2.raw("lambdas", array(REPLICA_LAMBDAS_V2.into_iter().map(number)));
            r2.number("promotion_reserve_percent", 15);
            r2.number("promotion_candidates_per_slot_epoch", 2);
            r2.string("walkers", "reference_to_softest_to_reference");
            header.raw("steric_exchange", r2.finish());
        }
        header.string("reference_diagnostics_scope", "The complete captured pool is clustered by objective and retained-graph receptor-frame RMSD at the common output cutoff. Best progress is strict improvement over eligible initialization. Final stagnation is elapsed search and actual joint calls since the most recent improvement or the end of initialization.");
        header.string("reference_diagnostics_timing", "New-best timestamps include capture during search. Full-pool basin counting is outside search and common Top-K selection and included in metric time.");
    }
    writeln!(out, "{}", header.finish())?;
    out.flush()?;
    for complex in &options.complexes {
        eprintln!("preparing {complex}");
        let f = Fixture::load(&options, complex, cuda.as_ref().map(|(session, _)| session))?;
        let mut record = Json::new();
        record.string("record", "fixture");
        record.string("complex", complex);
        record.raw("input_sha256", f.input_hashes.clone());
        record.number("atom_count", f.ligand.atoms.len());
        record.number("heavy_atom_count", f.heavy.len());
        record.number("active_torsions", f.ligand.active_torsion_count);
        record.float("vina_effective_torsions", f.ligand.vina_effective_torsions);
        record.raw(
            "atom_serials",
            array(f.ligand.atoms.iter().map(|a| a.raw.serial.to_string())),
        );
        record.raw(
            "heavy_atom_indices",
            array(f.heavy.iter().map(ToString::to_string)),
        );
        record.raw("reference_heavy_coords_angstrom", coords_json(&f.crystal));
        record.raw(
            "prepared_atom_coords_angstrom",
            coords_json(&f.all_reference),
        );
        record.raw("box_center_angstrom", vec3_json(f.bounds.center));
        record.raw("box_size_angstrom", vec3_json(f.bounds.size));
        record.number("graph_automorphism_count", f.graph.permutations.len());
        record.boolean("retained_graph_automorphisms_exact", f.graph.exact);
        record.raw(
            "graph_automorphisms",
            array(
                f.graph
                    .permutations
                    .iter()
                    .map(|p| array(p.iter().map(ToString::to_string))),
            ),
        );
        record.string("graph_label_scope", "element, formal charge, isotope, aromatic bond context, XS type, retained attached H count; no complete stereo proof");
        record.float("load_graph_and_reference_ms", f.load_ms);
        record.float("grid_build_ms", f.grid_ms);
        if let Some(grid) = &f.repulsion_grid {
            record.float("repulsion_grid_build_ms", f.repulsion_grid_ms);
            record.number("repulsion_grid_bytes", grid.bytes());
        }
        record.float("total_shared_setup_ms", f.setup_ms);
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        if let FixtureGrid::Native(native) = &f.grid {
            record.float("cuda_grid_upload_ms", native.grid_timing.htod_ms);
            record.float("cuda_grid_kernel_ms", native.grid_timing.kernel_ms);
            record.float("cuda_grid_readback_ms", native.grid_timing.dtoh_ms);
        }
        writeln!(out, "{}", record.finish())?;
        out.flush()?;
        for (seed_index, &seed) in options.seeds.iter().enumerate() {
            let cohort = f.cohort(seed)?;
            let digest = f.cohort_digest(&cohort);
            let mut raw = Vec::new();
            for (slot, pose) in cohort.iter().enumerate() {
                let mut coords = vec![Vec3::ZERO; f.ligand.atoms.len()];
                f.system
                    .kinematics
                    .apply_pose(&shifted_pose(pose, &f.system), &mut coords)?;
                let mut j = Json::new();
                j.number("slot", slot);
                j.raw("pose", pose_json(pose));
                j.raw("atom_coords_angstrom", coords_json(&coords));
                raw.push(j.finish());
            }
            let mut record = Json::new();
            record.string("record", "cohort");
            record.string("complex", complex);
            record.number("seed", seed);
            record.string("cohort_sha256", &digest);
            record.string("pose_translation_convention", "absolute root-anchor position in receptor frame; evaluator subtracts kinematics pivot_ref");
            record.string("rng", "derive_stream_rng(seed, first64bits_ligand_input_sha256, slot, Initialization, 0, 0); uniform box/root, Haar rotation, uniform torsions");
            record.raw("raw_starts", array(raw));
            writeln!(out, "{}", record.finish())?;
            for (budget_index, (budget, time_budget_ms)) in
                options.conditions().into_iter().enumerate()
            {
                for repeat in 0..options.repeats {
                    for order in 0..options.arms.len() {
                        run_one(
                            &mut out,
                            &options,
                            &f,
                            RunSpec {
                                seed,
                                budget,
                                time_budget_ms,
                                repeat,
                                order,
                                arm: options.arms[(seed_index + budget_index + repeat + order)
                                    % options.arms.len()],
                                cohort: &cohort,
                                cohort_digest: &digest,
                            },
                        )?;
                    }
                }
            }
        }
    }
    let mut end = Json::new();
    end.string("record", "completion");
    end.boolean("completed", true);
    writeln!(out, "{}", end.finish())?;
    out.flush()?;
    Ok(())
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}
fn number(value: f64) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        "null".into()
    }
}
fn array(values: impl IntoIterator<Item = String>) -> String {
    format!("[{}]", values.into_iter().collect::<Vec<_>>().join(","))
}
fn vec3_json(v: Vec3) -> String {
    array([number(v.x), number(v.y), number(v.z)])
}
fn coords_json(coords: &[Vec3]) -> String {
    array(coords.iter().copied().map(vec3_json))
}
fn pose_json(p: &Pose) -> String {
    let mut j = Json::new();
    j.raw("translation_angstrom", vec3_json(p.translation));
    let q = p.orientation;
    j.raw(
        "quaternion_wxyz",
        array([q.w(), q.x(), q.y(), q.z()].into_iter().map(number)),
    );
    j.raw(
        "torsions_rad",
        array(p.torsions.iter().copied().map(number)),
    );
    j.finish()
}
fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
struct Json(Vec<String>);
impl Json {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn raw(&mut self, key: &str, value: String) {
        self.0.push(format!("{}:{value}", quote(key)));
    }
    fn string(&mut self, key: &str, value: &str) {
        self.raw(key, quote(value));
    }
    fn number(&mut self, key: &str, value: impl std::fmt::Display) {
        self.raw(key, value.to_string());
    }
    fn float(&mut self, key: &str, value: f64) {
        self.raw(key, number(value));
    }
    fn optional_float(&mut self, key: &str, value: Option<f64>) {
        self.raw(key, value.map(number).unwrap_or_else(|| "null".into()));
    }
    fn boolean(&mut self, key: &str, value: bool) {
        self.raw(key, value.to_string());
    }
    fn finish(self) -> String {
        format!("{{{}}}", self.0.join(","))
    }
}

fn main() {
    let result = Options::parse().and_then(|options| match options {
        Some(options) => run(options),
        None => Ok(()),
    });
    if let Err(error) = result {
        eprintln!("search_policy_bench: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t09_budget_allocation_is_deferred() {
        let message = Arm::from_arg("mc_adaptive").unwrap_err().to_string();
        assert!(message.contains("WS19 qualifies and freezes an initialization policy"));
        assert_eq!(Arm::from_arg("mc").unwrap(), LEGACY_ARMS[0]);
    }

    #[test]
    fn factorial_arms_reject_time_budgets_even_in_mixed_panels() {
        for arms in [
            "factorial_h0",
            "mc,factorial_h1",
            "factorial_s0",
            "rebh_swap,factorial_s1",
        ] {
            let error = Options::parse_args(
                ["--arms", arms, "--time-budgets-ms", "500"]
                    .into_iter()
                    .map(String::from),
            )
            .err()
            .unwrap();
            assert_eq!(
                error.to_string(),
                "steric bank factorial arms require fixed evaluation budgets"
            );
        }
    }

    #[test]
    fn factorial_arms_require_a_standalone_panel() {
        for arms in [
            "mc,factorial_h0",
            "factorial_h1,rebh_swap",
            "rebh_r2_swap,factorial_s0",
            "factorial_s1,mc_multi_epoch_e3_csa",
            "mc_checkpoint_fresh,factorial_s1",
            "factorial_h1,csa_short_mc4",
        ] {
            let error = Options::parse_args(["--arms", arms].into_iter().map(String::from))
                .err()
                .unwrap();
            assert_eq!(
                error.to_string(),
                "steric bank factorial arms require a standalone factorial panel"
            );
        }
        assert!(Options::parse_args(
            ["--arms", "factorial_h0,factorial_s1"]
                .into_iter()
                .map(String::from)
        )
        .is_ok());
    }

    fn tiny_fixture() -> Fixture {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let receptor = load_prepared_molecule(&dir.join("mini_receptor.fdmol")).unwrap();
        let ligand = load_prepared_molecule(&dir.join("rigid_ligand.fdmol")).unwrap();
        let search_box = SearchBox::new(Vec3::ZERO, Vec3::new(24.0, 24.0, 24.0)).unwrap();
        let bounds = SearchBoxBounds::new(search_box.center, search_box.size).unwrap();
        let heavy: Vec<_> = ligand
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (a.element != Element::H).then_some(i))
            .collect();
        let all_reference: Vec<_> = ligand
            .atoms
            .iter()
            .map(|a| a.raw.position_angstrom)
            .collect();
        let crystal = heavy.iter().map(|&i| all_reference[i]).collect();
        let graph = heavy_graph(&ligand, &heavy).unwrap();
        let system = build_molecular_system_with_profile(
            &receptor,
            &ligand,
            search_box,
            VinaPairScorer::for_profile(ScoringProfileId::Vina),
            ScoringProfileId::Vina,
        )
        .unwrap();
        let grid = ReceptorGrid::build_for_ligand_types(
            &system,
            &receptor.provenance.input_sha256,
            &receptor.provenance.typing_policy,
            2.0,
            ScoringProfileId::Vina,
            1,
        )
        .unwrap();
        let geometry = LigandGeometry::new(&ligand, &all_reference);
        Fixture {
            name: "synthetic-test".into(),
            ligand,
            heavy,
            crystal,
            all_reference,
            geometry,
            graph,
            system,
            grid: FixtureGrid::Cpu(Box::new(grid)),
            repulsion_grid: None,
            repulsion_grid_ms: 0.0,
            bounds,
            identity: 7,
            input_hashes: "test".into(),
            load_ms: 0.0,
            grid_ms: 0.0,
            setup_ms: 0.0,
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    fn packed_cohort_fingerprint_binds_uploaded_bits_and_order() {
        let f = tiny_fixture();
        let cohort = f.cohort(42).unwrap();
        let digest = f.cohort_digest(&cohort);
        let mut packed = cohort
            .iter()
            .map(|pose| cuda_opt_start(pose, &f.system).unwrap())
            .collect::<Vec<_>>();
        packed[0].translation[0] = 0.0;
        let fingerprint = packed_cohort_digest(&digest, &packed);
        packed[0].translation[0] = -0.0;
        assert_ne!(packed_cohort_digest(&digest, &packed), fingerprint);
        packed[0].translation[0] = 0.0;
        packed.swap(0, 1);
        assert_ne!(packed_cohort_digest(&digest, &packed), fingerprint);
        packed.swap(0, 1);
        assert_eq!(packed_cohort_digest(&digest, &packed), fingerprint);
    }

    #[test]
    fn independent_cap_counts_real_backend_failures_and_prevents_extra_work() {
        let f = tiny_fixture();
        let cancel = AtomicBool::new(false);
        let eval = MeasuredEvaluator::new(&f, 2, &cancel).unwrap();
        let mut malformed = f.cohort(42).unwrap().remove(0);
        malformed.torsions.push(0.0);
        assert!(eval.evaluate_pose(&malformed).is_err());
        assert!(eval.evaluate_pose(&malformed).is_err());
        assert_eq!(eval.calls.get(), 2);
        assert_eq!(eval.backend_errors.get(), 2);
        assert!(eval.evaluate_pose(&malformed).is_err());
        assert_eq!(eval.calls.get(), 2);
        assert_eq!(eval.backend_errors.get(), 2);
        assert_eq!(eval.prevented_calls.get(), 1);
        assert!(cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn geometry_filter_matches_detailed_report_at_clash_bond_and_box_boundaries() {
        let mut f = tiny_fixture();
        f.all_reference = vec![Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0)];
        f.geometry = LigandGeometry {
            bonds: vec![],
            reference_lengths: vec![],
        };
        let pose = Pose::identity(0);
        let compare = |f: &Fixture, p: &Pose, xs: &[Vec3]| {
            assert_eq!(
                fixture_geometry_valid(f, p, xs),
                candidate_geometry(f, p, xs).is_ok_and(|report| report.valid),
                "{xs:?}"
            );
        };
        for bits in CLASH_CUTOFF.to_bits() - 1..=CLASH_CUTOFF.to_bits() + 1 {
            let d = f64::from_bits(bits);
            compare(&f, &pose, &[Vec3::ZERO, Vec3::new(d, 0.0, 0.0)]);
            compare(&f, &pose, &[Vec3::ZERO, Vec3::new(d * 0.6, d * 0.8, 0.0)]);
        }
        let boundary = f.bounds.max_corner().x + BOX_TOLERANCE;
        for bits in boundary.to_bits() - 1..=boundary.to_bits() + 1 {
            compare(
                &f,
                &pose,
                &[Vec3::ZERO, Vec3::new(f64::from_bits(bits), 0.0, 0.0)],
            );
        }
        compare(&f, &pose, &[Vec3::ZERO, Vec3::new(f64::NAN, 0.0, 0.0)]);
        compare(
            &f,
            &Pose {
                translation: Vec3::new(f64::NAN, 0.0, 0.0),
                ..pose.clone()
            },
            &f.all_reference,
        );
        f.geometry = LigandGeometry {
            bonds: vec![(0, 1)],
            reference_lengths: vec![1.0],
        };
        let boundary = 1.0 + GEOMETRY.bond_length_tolerance;
        for bits in boundary.to_bits() - 1..=boundary.to_bits() + 1 {
            compare(
                &f,
                &pose,
                &[Vec3::ZERO, Vec3::new(f64::from_bits(bits), 0.0, 0.0)],
            );
        }
        f.all_reference[1].x = 0.35;
        f.geometry.reference_lengths[0] = 0.35;
        compare(&f, &pose, &f.all_reference);
    }

    #[test]
    fn trial_buffers_match_prepared_grid_views_and_count_denied_calls() {
        let mut f = tiny_fixture();
        let FixtureGrid::Cpu(grid) = &f.grid else {
            unreachable!()
        };
        f.repulsion_grid = Some(RepulsionGrid::build(&f.system, grid, 1).unwrap());
        let cancel = AtomicBool::new(false);
        let mut eval = MeasuredEvaluator::new(&f, 2, &cancel).unwrap();
        let steric =
            PreparedStericGridEvaluator::new(eval.prepared, f.repulsion_grid.as_ref().unwrap())
                .unwrap();
        eval.steric = Some(steric);
        let mut coords = vec![Vec3::ZERO; 128];
        let mut gradient = vec![0.0; 128];
        let addresses = (coords.as_ptr(), gradient.as_ptr());
        let pose = f.cohort(42).unwrap().remove(0);
        let shifted = shifted_pose(&pose, &f.system);
        let mut scratch = GridEvalScratch::new();
        for lambda in [1.0, 0.4] {
            let condition = ConditionEvaluator {
                measured: &eval,
                lambda,
                promotion: false,
            };
            let (energy, counted) =
                condition.evaluate_pose_into_counted(&pose, &mut coords, &mut gradient);
            let oracle = if lambda == 1.0 {
                eval.prepared
                    .evaluate_pose_with_scratch(&shifted, &mut scratch)
                    .unwrap()
            } else {
                steric
                    .evaluate_pose_with_scratch(&shifted, lambda, &mut scratch)
                    .unwrap()
            };
            assert!(counted);
            assert_eq!(
                energy.unwrap().search_objective,
                oracle.breakdown.search_objective
            );
            assert_eq!(coords, oracle.atom_coords);
            assert_eq!(gradient, oracle.param_gradient);
            assert_eq!(addresses, (coords.as_ptr(), gradient.as_ptr()));
        }
        let (denied, counted) = eval.evaluate_pose_into_counted(&pose, &mut coords, &mut gradient);
        assert!(denied.is_err());
        assert!(!counted);
        assert_eq!(eval.calls.get(), 2);
    }

    #[test]
    fn standalone_factorial_arms_report_search_and_promotion_work() {
        let mut fixture = tiny_fixture();
        let FixtureGrid::Cpu(grid) = &fixture.grid else {
            unreachable!()
        };
        fixture.repulsion_grid = Some(RepulsionGrid::build(&fixture.system, grid, 1).unwrap());
        let cohort = fixture.cohort(42).unwrap();
        let digest = fixture.cohort_digest(&cohort);
        for selector in [
            "factorial_h0",
            "factorial_h1",
            "factorial_s0",
            "factorial_s1",
        ] {
            let options = Options::parse_args(
                [
                    "--arms",
                    selector,
                    "--local-evals",
                    "8",
                    "--budgets",
                    "2048",
                ]
                .into_iter()
                .map(String::from),
            )
            .unwrap()
            .unwrap();
            let arm = options.arms[0];
            let mut bytes = Vec::new();
            run_one(
                &mut bytes,
                &options,
                &fixture,
                RunSpec {
                    seed: 42,
                    budget: 2048,
                    time_budget_ms: None,
                    repeat: 0,
                    order: 0,
                    arm,
                    cohort: &cohort,
                    cohort_digest: &digest,
                },
            )
            .unwrap();
            let text = String::from_utf8(bytes).unwrap();
            let run = text.lines().next().unwrap();
            assert!(run.contains(r#""controller_matches_measured":true"#));
            let candidates: Vec<_> = text.lines().skip(1).map(str::to_owned).collect();
            assert!(candidates
                .iter()
                .any(|row| row.contains(r#""selection":"common""#)));
            assert!(
                candidates
                    .iter()
                    .all(|row| row
                        .contains(r#""identity_scope":"native_strategy_candidate_lineage""#))
            );
            let evaluations = |record, key| {
                json_value(record, key)
                    .unwrap()
                    .split([',', '}'])
                    .next()
                    .unwrap()
                    .parse::<usize>()
                    .unwrap()
            };
            let work = evaluations(run, "measured_joint_evaluations");
            assert_eq!(evaluations(run, "initial_starts_observed"), STARTS);
            let stage = json_value(run, "reference_stage")
                .unwrap()
                .split_once('}')
                .unwrap()
                .0;
            let bank = json_value(run, "factorial_bank")
                .unwrap()
                .split_once('}')
                .unwrap()
                .0;
            let search_work = evaluations(stage, "search_joint_evaluations");
            let promotion_work = evaluations(stage, "reference_joint_evaluations");
            let reserve = evaluations(stage, "reference_evaluation_reserve");
            assert_eq!(reserve, 307);
            assert!(promotion_work <= reserve);
            assert_eq!(search_work + promotion_work, work);
            assert_eq!(evaluations(bank, "promotion_budget"), reserve);
            assert_eq!(evaluations(bank, "search_joint_evaluations"), search_work);
            assert_eq!(
                evaluations(bank, "promotion_joint_evaluations"),
                promotion_work
            );
            for key in ["reference_local_stage_ms", "search_and_controller_ms"] {
                let ms = json_value(stage, key)
                    .unwrap()
                    .split(',')
                    .next()
                    .unwrap()
                    .parse::<f64>()
                    .unwrap();
                assert!(ms.is_finite() && ms >= 0.0);
            }
            assert!(evaluations(run, "common_pool_count") > 0);
        }
    }

    #[test]
    fn fixed_evaluation_checkpoint_arms_record_the_same_hard_pose_prefix() {
        let fixture = tiny_fixture();
        let cohort = fixture.cohort(42).unwrap();
        let digest = fixture.cohort_digest(&cohort);
        let selectors = [
            "mc_checkpoint_continue",
            "mc_checkpoint_fresh",
            "mc_checkpoint_energy",
            "mc_checkpoint_csa",
        ];
        let arms = selectors
            .iter()
            .map(|s| Arm::from_arg(s).unwrap())
            .collect();
        let options = Options {
            fixtures: PathBuf::new(),
            complexes: vec![fixture.name.clone()],
            seeds: vec![42],
            budgets: vec![2048],
            time_budgets_ms: vec![],
            time_evaluation_cap: 0,
            local_evals: 8,
            repeats: 1,
            arms,
            grid_threads: 1,
            cuda_device_ordinal: None,
            matched_lga: false,
            output: None,
            source_revision: "test".into(),
        };
        let mut prefixes = BTreeSet::new();
        for (&arm, selector) in options.arms.iter().zip(selectors) {
            let mut bytes = Vec::new();
            run_one(
                &mut bytes,
                &options,
                &fixture,
                RunSpec {
                    seed: 42,
                    budget: 2048,
                    time_budget_ms: None,
                    repeat: 0,
                    order: 0,
                    arm,
                    cohort: &cohort,
                    cohort_digest: &digest,
                },
            )
            .unwrap();
            let text = String::from_utf8(bytes).unwrap();
            let run = text.lines().next().unwrap();
            assert!(run.contains(&format!(r#""strategy":"{selector}""#)));
            assert!(run.contains(r#""status":"ok""#));
            assert!(run.contains(r#""controller_matches_measured":true"#));
            assert!(run.contains(r#""initial_starts_match":true"#));
            let hash = json_value(run, "observer_prefix_sha256")
                .unwrap()
                .strip_prefix('"')
                .unwrap()
                .split_once('"')
                .unwrap()
                .0;
            assert_eq!(hash.len(), 64);
            prefixes.insert(hash.to_owned());
        }
        assert_eq!(prefixes.len(), 1);
    }

    #[test]
    fn expired_deadline_keeps_interrupted_initialization_explicit_for_all_policies() {
        let f = tiny_fixture();
        let cohort = f.cohort(42).unwrap();
        for arm in LEGACY_ARMS {
            let cancel = AtomicBool::new(false);
            let eval = MeasuredEvaluator::new(&f, 128, &cancel).unwrap();
            let start = Instant::now().checked_sub(Duration::from_secs(1)).unwrap();
            eval.begin_search(start, Some(0.001)).unwrap();
            let cfg = config(&f, &cohort, 42, 128, 8);
            let policy = legacy_strategy(arm, 128).unwrap();
            let result = run_strategy(&eval, &cfg, &policy, Some(&cancel)).unwrap();
            if matches!(policy, StrategyConfig::McChains) {
                assert_eq!(result.accounting.total_joint_evaluations, eval.calls.get());
                assert_eq!(
                    result.stop_reason,
                    fd_optim::mc_search::SearchStopReason::Cancelled
                );
            }
            assert!(result.candidates.is_empty());
            assert_eq!(eval.calls.get(), 0);
            assert_eq!(eval.backend_errors.get(), 0);
            assert_eq!(eval.prevented_calls.get(), 0);
            assert_eq!(eval.prevented_deadline_calls.get(), STARTS);
            assert_eq!(eval.initial_observed.borrow().as_slice(), cohort.as_slice());
            assert_eq!(eval.initial_with_work.get(), 0);
            assert_eq!(eval.initial_completed.get(), 0);
            assert_eq!(eval.initial_errors.get(), STARTS);
            assert!(eval.initial_deadline_interrupted.get());
            assert!(eval.first_deadline_guard_ms.get().unwrap() >= 0.001);
            assert!(cancel.load(Ordering::Relaxed));
        }
    }

    #[test]
    fn time_guard_preserves_prior_actual_work_without_counting_denials_as_errors() {
        let f = tiny_fixture();
        let cancel = AtomicBool::new(false);
        let eval = MeasuredEvaluator::new(&f, 8, &cancel).unwrap();
        let pose = Pose {
            translation: f.system.kinematics.pivot_ref(),
            orientation: fd_core::UnitQuaternion::IDENTITY,
            torsions: Vec::new(),
        };
        eval.begin_search(Instant::now(), Some(60_000.0)).unwrap();
        eval.evaluate_pose(&pose).unwrap();
        // Deterministically expire the clock without a flaky sleep or timeout.
        eval.deadline.set(Some(Instant::now()));
        assert!(eval.evaluate_pose(&pose).is_err());
        assert_eq!(eval.calls.get(), 1);
        assert_eq!(eval.backend_errors.get(), 0);
        assert_eq!(eval.prevented_calls.get(), 0);
        assert_eq!(eval.prevented_deadline_calls.get(), 1);
        assert!(cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn mc_counts_actual_work_when_the_independent_cap_interrupts_a_solve() {
        let f = tiny_fixture();
        let mut cohort = f.cohort(42).unwrap();
        cohort[0].translation = f.system.kinematics.pivot_ref();
        let cancel = AtomicBool::new(false);
        let eval = MeasuredEvaluator::new(&f, 2, &cancel).unwrap();
        let cfg = config(&f, &cohort, 42, 128, 8);
        let result = run_strategy(&eval, &cfg, &StrategyConfig::McChains, Some(&cancel)).unwrap();

        assert!(eval.prevented_calls.get() > 0);
        assert_eq!(eval.calls.get(), 2);
        assert_eq!(eval.failed_local_calls.get(), 2);
        assert_eq!(result.accounting.total_joint_evaluations, eval.calls.get());
        assert_eq!(
            result.stop_reason,
            fd_optim::mc_search::SearchStopReason::Cancelled
        );
    }

    #[test]
    fn capture_preserves_raw_start_coordinates_and_returned_local_outcome() {
        let f = tiny_fixture();
        let cancel = AtomicBool::new(false);
        let eval = MeasuredEvaluator::new(&f, 8, &cancel).unwrap();
        let pose = Pose {
            translation: f.system.kinematics.pivot_ref(),
            orientation: fd_core::UnitQuaternion::IDENTITY,
            torsions: Vec::new(),
        };
        let local = LocalOptConfig {
            gradient_tolerance: 1e20,
            max_evaluations: 8,
            ..Default::default()
        };
        let results = eval.optimize_batch(&[pose.clone()], &local, &[8]).unwrap();
        let outcome = results[0].as_ref().unwrap();
        assert_eq!(eval.initial_observed.borrow().as_slice(), &[pose]);
        assert_eq!(eval.calls.get(), outcome.evaluations);
        assert_eq!(eval.local_errors.get(), 0);
        assert_eq!(eval.pool.borrow().len(), 1);
        assert_eq!(eval.pool.borrow()[0].pose, outcome.pose);
        assert_eq!(eval.pool.borrow()[0].energy, outcome.energy);
        assert_eq!(eval.pool.borrow()[0].atom_coords, outcome.atom_coords);
        for (&actual, &reference) in outcome.atom_coords.iter().zip(&f.all_reference) {
            assert!((actual - reference).norm() < 1e-12);
        }
    }

    #[test]
    fn crystal_reference_mapping_is_complete_for_all_declared_fixtures() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes");
        for name in ["3ptb", "1stp", "1hsg", "10gs"] {
            let ligand = load_prepared_molecule(&dir.join(name).join("ligand.fdmol")).unwrap();
            let heavy: Vec<_> = ligand
                .atoms
                .iter()
                .enumerate()
                .filter_map(|(i, a)| (a.element != Element::H).then_some(i))
                .collect();
            let reference = crystal_reference(
                &dir.join(name).join("crystal_ligand_heavy.json"),
                &ligand,
                &heavy,
            )
            .unwrap();
            let prepared: Vec<_> = heavy
                .iter()
                .map(|&i| ligand.atoms[i].raw.position_angstrom)
                .collect();
            assert_eq!(direct_rmsd(&reference, &prepared).unwrap(), 0.0, "{name}");
        }
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod matched_lga {
    use super::*;
    use fd_cli::{cpu_runtime::CpuGridEvaluator, cuda_runtime::solve_cuda_batch};
    use fd_cuda::population::{run_resident_lga, ResidentLgaCandidate, ResidentLgaOptions};
    use fd_cuda::{GpuLocalOptWorkspace, GridKernelMapping};
    use fd_optim::lga::run_lga_search_counted;
    use fd_optim::mc_search::{CountedBatchSearchError, CountedMcSearchResult};

    const CAP: usize = 32768;
    const WARMUP_CAP: usize = 2048;
    const RATE: f64 = 0.25;

    #[derive(Clone, Copy)]
    enum RunArm {
        Cpu,
        HostCuda,
        NativeCuda,
    }

    const ARMS: [RunArm; 3] = [RunArm::Cpu, RunArm::HostCuda, RunArm::NativeCuda];

    impl RunArm {
        fn name(self) -> &'static str {
            match self {
                Self::Cpu => "cpu_lga",
                Self::HostCuda => "host_cuda_lga",
                Self::NativeCuda => "native_cuda_lga",
            }
        }

        fn value_backend(self) -> &'static str {
            match self {
                Self::Cpu => "cpu_fp64_prepared_grid_joint_arithmetic",
                Self::HostCuda => "cuda_fp32_opt00_one_evaluation_joint_arithmetic",
                Self::NativeCuda => "cuda_fp32_resident_value_only",
            }
        }
    }

    #[derive(Default)]
    struct Timing {
        local_ms: f64,
        value_ms: f64,
        htod_ms: f64,
        kernel_ms: f64,
        dtoh_ms: f64,
        launches: usize,
    }

    impl Timing {
        fn dispatch(&mut self, elapsed: f64, value: bool) {
            self.launches += 1;
            if value {
                self.value_ms += elapsed;
            } else {
                self.local_ms += elapsed;
            }
        }

        fn gpu(&mut self, timing: &PairBatchTiming) {
            self.htod_ms += timing.htod_ms;
            self.kernel_ms += timing.kernel_ms;
            self.dtoh_ms += timing.dtoh_ms;
        }

        fn write(&self, row: &mut Json) {
            row.float("controller_local_stage_wall_ms", self.local_ms);
            row.float("controller_value_stage_wall_ms", self.value_ms);
            row.float("cuda_htod_ms", self.htod_ms);
            row.float("cuda_kernel_ms", self.kernel_ms);
            row.float("cuda_dtoh_ms", self.dtoh_ms);
            row.number("cuda_launch_batches", self.launches);
        }
    }

    struct TimedCpu<'a> {
        inner: CpuGridEvaluator<'a>,
        timing: RefCell<Timing>,
    }

    impl PoseSearchEvaluator for TimedCpu<'_> {
        fn active_torsions(&self) -> usize {
            self.inner.active_torsions()
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            self.inner.heavy_atom_indices()
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            let start = Instant::now();
            let value = self.inner.evaluate_pose(pose);
            self.timing.borrow_mut().value_ms += elapsed_ms(start);
            value
        }

        fn optimize_batch_counted(
            &self,
            starts: &[Pose],
            config: &LocalOptConfig,
            caps: &[usize],
        ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
            let start = Instant::now();
            let result = self.inner.optimize_batch_counted(starts, config, caps);
            self.timing.borrow_mut().local_ms += elapsed_ms(start);
            result
        }
    }

    struct HostCuda<'a> {
        fixture: &'a Fixture,
        grid: &'a GpuReceptorGrid,
        workspace: RefCell<GpuLocalOptWorkspace>,
        config: LocalOptConfig,
        timing: RefCell<Timing>,
        joint: Cell<usize>,
        value: Cell<usize>,
        unknown_value: Cell<usize>,
        fatal: RefCell<Option<String>>,
        cancel: AtomicBool,
    }

    impl HostCuda<'_> {
        fn stop(&self, message: String) {
            self.fatal.borrow_mut().get_or_insert(message);
            self.cancel.store(true, Ordering::Relaxed);
        }

        fn batch(
            &self,
            starts: &[Pose],
            config: &LocalOptConfig,
            cap: usize,
            value_only: bool,
        ) -> Result<fd_cuda::LocalOptBatchResult, String> {
            let start = Instant::now();
            let result = solve_cuda_batch(
                &mut self.workspace.borrow_mut(),
                self.grid,
                &self.fixture.system,
                GridKernelMapping::ThreadPerPose,
                starts,
                config,
                cap,
            )
            .and_then(|batch| {
                if batch.results.len() == starts.len() {
                    Ok(batch)
                } else {
                    Err(format!(
                        "CUDA returned {} outcomes for {} starts",
                        batch.results.len(),
                        starts.len()
                    ))
                }
            });
            let mut timing = self.timing.borrow_mut();
            timing.dispatch(elapsed_ms(start), value_only);
            if let Ok(batch) = &result {
                timing.gpu(&batch.timing);
            }
            result
        }
    }

    impl PoseSearchEvaluator for HostCuda<'_> {
        fn active_torsions(&self) -> usize {
            self.fixture.ligand.active_torsion_count
        }

        fn heavy_atom_indices(&self) -> &[usize] {
            &self.fixture.heavy
        }

        fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
            self.evaluate_pose_counted(pose).0
        }

        fn evaluate_pose_counted(&self, pose: &Pose) -> (Result<PoseEvaluation, EvalError>, bool) {
            let denied = || {
                Err(EvalError::InvalidInput(
                    "CUDA value call did not return a score",
                ))
            };
            if self.cancel.load(Ordering::Relaxed)
                || cuda_opt_start(pose, &self.fixture.system).is_err()
            {
                return (denied(), false);
            }
            let mut config = self.config.clone();
            config.max_iterations = 1;
            config.max_evaluations = 1;
            let batch = self.batch(std::slice::from_ref(pose), &config, 1, true);
            let outcome = match batch {
                Ok(mut batch) => batch.results.remove(0),
                Err(error) => {
                    self.unknown_value.set(1);
                    self.stop(error);
                    return (denied(), false);
                }
            };
            let count = outcome.evaluations as usize;
            self.value.set(self.value.get() + count);
            if count > 1
                || (count == 0 && outcome.termination != LocalOptTermination::NumericalFailure)
            {
                self.stop(format!("CUDA value slot reported {count} evaluations"));
                return (denied(), count != 0);
            }
            if outcome.termination == LocalOptTermination::NumericalFailure {
                return (
                    Err(EvalError::NonFinite("CUDA value evaluation failed")),
                    count == 1,
                );
            }
            let result = cuda_opt_outcome(outcome, &self.fixture.system)
                .map(|result| PoseEvaluation {
                    energy: result.energy,
                    atom_coords: result.atom_coords,
                    param_gradient: Vec::new(),
                })
                .map_err(|_| {
                    EvalError::InvalidInput("CUDA value geometry could not be reconstructed")
                });
            (result, true)
        }

        fn optimize_batch_counted(
            &self,
            starts: &[Pose],
            config: &LocalOptConfig,
            caps: &[usize],
        ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
            if starts.len() != caps.len() || caps.contains(&0) {
                return Err(SearchError::InvalidConfig(
                    "invalid CUDA local batch allowance",
                ));
            }
            let mut result = Vec::with_capacity(starts.len());
            while result.len() < caps.len() {
                let first = result.len();
                let cap = caps[first];
                let n = caps[first..]
                    .iter()
                    .take(STARTS)
                    .take_while(|&&next| next == cap)
                    .count();
                if self.cancel.load(Ordering::Relaxed) {
                    result.extend((0..n).map(|_| {
                        CountedLocalOptResult::complete(
                            Err(EvalError::InvalidInput("previous CUDA dispatch failed").into()),
                            LocalOptWork::default(),
                        )
                    }));
                    continue;
                }
                match self.batch(&starts[first..first + n], config, cap, false) {
                    Ok(batch) => {
                        for outcome in batch.results {
                            let count = outcome.evaluations as usize;
                            self.joint.set(self.joint.get() + count);
                            let value = if count > cap {
                                self.stop(format!(
                                    "CUDA local slot reported {count} for allowance {cap}"
                                ));
                                Err(SearchError::EvaluatorMismatch(
                                    "CUDA local allowance exceeded",
                                ))
                            } else if outcome.termination == LocalOptTermination::NumericalFailure {
                                Err(EvalError::NonFinite("CUDA optimizer numerical failure").into())
                            } else {
                                cuda_opt_outcome(outcome, &self.fixture.system)
                            };
                            result.push(CountedLocalOptResult::complete(
                                value,
                                LocalOptWork::joint(count),
                            ));
                        }
                    }
                    Err(error) => {
                        self.stop(error);
                        result.extend((0..n).map(|_| {
                            CountedLocalOptResult::indeterminate(
                                EvalError::InvalidInput("CUDA local work could not be read back")
                                    .into(),
                                LocalOptWork::default(),
                            )
                        }));
                    }
                }
            }
            Ok(result)
        }
    }

    fn record_controller(
        result: Result<CountedMcSearchResult, CountedBatchSearchError>,
        work: &mut ResidentCsaWork,
        row: &mut Json,
    ) -> Result<Vec<CandidatePose>, String> {
        let mut copy = |known: LocalOptWork| {
            work.joint_evaluations = known.joint_evaluations as u64;
            work.energy_only_evaluations = known.energy_only_evaluations as u64;
            work.other_evaluations = known.other_evaluations as u64;
        };
        match result {
            Ok(done) => {
                copy(done.work);
                let result = done.result;
                let acct = result.accounting;
                row.string("stop_reason", &format!("{:?}", result.stop_reason));
                row.number("initial_attempts", acct.init_attempts);
                row.number("initial_slots_initialized", acct.chains_initialized);
                row.number("proposals_attempted", acct.proposals_attempted);
                row.number("proposals_accepted", acct.proposals_accepted_mc);
                row.number("proposals_infeasible", acct.proposals_infeasible);
                row.number("total_local_iterations", acct.total_local_iterations);
                row.raw(
                    "best_search",
                    result
                        .best_search_pose
                        .as_ref()
                        .map_or_else(|| "null".into(), native_member_json),
                );
                Ok(result.candidates)
            }
            Err(failure) => {
                copy(failure.task_work.first().copied().unwrap_or_default());
                work.unresolved = failure
                    .task_unresolved_evaluations
                    .first()
                    .copied()
                    .unwrap_or_default() as u64;
                work.indeterminate = failure
                    .task_indeterminate_evaluations
                    .first()
                    .copied()
                    .unwrap_or(true);
                Err(failure.error.to_string())
            }
        }
    }

    fn lga_candidate(f: &Fixture, candidate: ResidentLgaCandidate) -> AnyResult<CandidatePose> {
        let mut summary = candidate.summary;
        if candidate.value_only {
            summary.status = 5;
            summary.evaluations = 0;
        }
        native_candidate(
            f,
            ResidentCsaCandidate {
                pose: candidate.pose,
                summary,
                chain_id: candidate.chain_id,
                proposal_index: candidate.proposal_index,
                candidate_id: candidate.candidate_id,
                box_violation: candidate.box_violation,
            },
            candidate.feasible,
        )
    }

    struct Pair<'a> {
        complex: &'a str,
        seed: u64,
        repeat: usize,
        cap: usize,
        digest: Option<&'a str>,
        packed_digest: Option<&'a str>,
        phase: &'static str,
        order: usize,
    }

    #[allow(clippy::too_many_arguments)]
    fn arm_run(
        out: &mut dyn Write,
        arm: RunArm,
        pair: &Pair<'_>,
        fixture: &Result<Fixture, String>,
        cuda: &Result<NativeFixture, String>,
        poses: &[Pose],
        packed: &[LocalOptPoseF32],
        local_evals: usize,
    ) -> AnyResult<bool> {
        let mut row = Json::new();
        let pair_id = format!(
            "{}-{}-{}-{}",
            pair.complex, pair.seed, pair.repeat, pair.phase
        );
        row.string("record", "run");
        row.string("run_id", &format!("{pair_id}-{}", arm.name()));
        row.string("pair_id", &pair_id);
        row.string("phase", pair.phase);
        row.string("complex", pair.complex);
        row.string("arm", arm.name());
        row.string("strategy", arm.name());
        row.string("scoring_profile", "vina");
        row.string(
            "cuda_local_optimizer_mapping",
            if matches!(arm, RunArm::Cpu) {
                "not_applicable"
            } else {
                "thread-per-pose"
            },
        );
        row.string("value_backend", arm.value_backend());
        row.string("success_metric", RmsdMetric::DirectAtomOrder.metric_name());
        row.number("seed", pair.seed);
        row.number("repeat", pair.repeat);
        row.number("execution_order", pair.order);
        row.number("evaluation_cap", pair.cap);
        row.float("local_search_rate", RATE);
        row.number("initial_starts_submitted", poses.len());
        if let Some(digest) = pair.digest {
            row.string("cohort_sha256", digest);
        }
        if let Some(digest) = pair.packed_digest {
            row.string("packed_initial_cohort_sha256", digest);
        }
        let mut work = ResidentCsaWork {
            remaining: pair.cap as u64,
            ..Default::default()
        };
        let trial = Instant::now();
        let result = (|| -> AnyResult<Vec<CandidatePose>> {
            let f = fixture.as_ref().map_err(String::as_str)?;
            row.raw("input_sha256", f.input_hashes.clone());
            if poses.len() != STARTS {
                return Err("could not construct exact 16-pose cohort".into());
            }
            let mut cfg = config(f, poses, pair.seed, pair.cap, local_evals);
            cfg.rmsd_metric = RmsdMetric::DirectAtomOrder;
            cfg.num_modes = cfg.archive_capacity;
            let policy = LgaConfig {
                population_size: STARTS,
                generations: pair.cap,
                local_search_rate: RATE,
                ..Default::default()
            };
            match arm {
                RunArm::Cpu => {
                    let FixtureGrid::Cpu(grid) = &f.grid else {
                        return Err("CPU benchmark needs a CPU fixture".into());
                    };
                    let evaluator = TimedCpu {
                        inner: CpuGridEvaluator::new(&f.system, grid, &f.heavy, 1),
                        timing: RefCell::default(),
                    };
                    let started = Instant::now();
                    let result = run_lga_search_counted(&evaluator, &cfg, &policy, None);
                    row.float("controller_search_ms", elapsed_ms(started));
                    evaluator.timing.borrow().write(&mut row);
                    let observed = evaluator.inner.evaluations() as u64;
                    row.number("independent_observed_evaluations", observed);
                    let result = record_controller(result, &mut work, &mut row);
                    if observed != known_total(work) {
                        return Err("CPU observed count disagrees with controller receipt".into());
                    }
                    Ok(result?)
                }
                RunArm::HostCuda => {
                    let cuda = cuda.as_ref().map_err(String::as_str)?;
                    if packed.len() != STARTS {
                        return Err("could not pack exact CUDA cohort".into());
                    }
                    let setup = Instant::now();
                    let workspace = GpuLocalOptWorkspace::new(
                        &cuda.grid,
                        &cuda.ligand,
                        cuda.grid.profile().default_weights(),
                        STARTS,
                    )?;
                    row.float("cuda_workspace_setup_ms", elapsed_ms(setup));
                    let moving_atoms = cuda
                        .ligand
                        .joints
                        .iter()
                        .map(|j| j.moving_atoms.len())
                        .sum();
                    if let Some(bytes) = GpuLocalOptWorkspace::estimate_workspace_device_bytes(
                        STARTS,
                        cuda.ligand.atoms.len(),
                        cuda.ligand.joints.len(),
                        moving_atoms,
                        cuda.ligand.intra_pairs.len(),
                    ) {
                        row.number("host_cuda_solver_device_bytes", bytes);
                    }
                    let evaluator = HostCuda {
                        fixture: f,
                        grid: &cuda.grid,
                        workspace: RefCell::new(workspace),
                        config: cfg.local_opt.clone(),
                        timing: RefCell::default(),
                        joint: Cell::new(0),
                        value: Cell::new(0),
                        unknown_value: Cell::new(0),
                        fatal: RefCell::default(),
                        cancel: AtomicBool::new(false),
                    };
                    let started = Instant::now();
                    let result =
                        run_lga_search_counted(&evaluator, &cfg, &policy, Some(&evaluator.cancel));
                    row.float("controller_search_ms", elapsed_ms(started));
                    evaluator.timing.borrow().write(&mut row);
                    let result = record_controller(result, &mut work, &mut row);
                    let joint = evaluator.joint.get() as u64;
                    let value = evaluator.value.get() as u64;
                    row.number("independent_joint_evaluations", joint);
                    row.number("independent_energy_only_evaluations", value);
                    if evaluator.unknown_value.get() != 0 {
                        work.unresolved += evaluator.unknown_value.get() as u64;
                        work.indeterminate = true;
                    }
                    if let Some(error) = evaluator.fatal.into_inner() {
                        // Completed CUDA slot summaries are independently counted even
                        // when a malformed receipt or failed stage closes the controller.
                        work.joint_evaluations = joint;
                        work.energy_only_evaluations = value;
                        return Err(error.into());
                    }
                    if joint != work.joint_evaluations || value != work.energy_only_evaluations {
                        return Err("CUDA observed work disagrees with controller receipt".into());
                    }
                    Ok(result?)
                }
                RunArm::NativeCuda => {
                    let cuda = cuda.as_ref().map_err(String::as_str)?;
                    if packed.len() != STARTS {
                        return Err("could not pack exact CUDA cohort".into());
                    }
                    let xyz = |p: Vec3| [p.x, p.y, p.z];
                    let options = ResidentLgaOptions {
                        task_id: pair.seed,
                        attempt_id: pair.repeat as u64,
                        seed: pair.seed,
                        ligand_identity_hash: f.identity,
                        local_opt: cuda_opt_options(&cfg.local_opt, local_evals)?,
                        total_evaluations: pair.cap as u64,
                        max_device_bytes: u64::MAX,
                        chunk_rounds: NATIVE_CSA_CHUNK_ROUNDS,
                        search_min: xyz(f.bounds.min_corner()),
                        search_max: xyz(f.bounds.max_corner()),
                        feasibility_tolerance: BOX_TOLERANCE,
                        population_size: policy.population_size,
                        generations: policy.generations,
                        tournament_size: policy.tournament_size,
                        crossover_rate: policy.crossover_rate,
                        mutation_rate: policy.mutation_rate,
                        local_search_rate: policy.local_search_rate,
                        elite_count: policy.elite_count,
                        translation_sigma_angstrom: policy.translation_sigma_angstrom,
                        rotation_sigma_rad: policy.rotation_sigma_rad,
                        torsion_sigma_rad: policy.torsion_sigma_rad,
                        archive_capacity: cfg.archive_capacity,
                        rmsd_cutoff: cfg.archive_rmsd_cutoff,
                        energy_window: cfg.energy_window,
                    };
                    let started = Instant::now();
                    let result = run_resident_lga(
                        &cuda.grid,
                        &cuda.ligand,
                        cuda.grid.profile().default_weights(),
                        packed,
                        &cuda.heavy,
                        &options,
                        None,
                    );
                    row.float("native_search_ms", elapsed_ms(started));
                    let result = match result {
                        Ok(result) => result,
                        Err(failure) => {
                            work = failure.work;
                            if let Some(status) = failure.stage_status {
                                row.number("native_stage_status", status);
                            }
                            return Err(failure.into());
                        }
                    };
                    work = result.work;
                    row.number("initial_attempts", result.accounting.init_attempts);
                    row.number(
                        "initial_slots_initialized",
                        result.accounting.chains_initialized,
                    );
                    row.number("proposals_attempted", result.accounting.proposals_attempted);
                    row.number("proposals_accepted", result.accounting.proposals_accepted);
                    row.number("proposals_infeasible", result.accounting.infeasible);
                    row.number("native_local_failures", result.accounting.local_failures);
                    row.number("native_generations_completed", result.generations_completed);
                    row.number("native_chunks", result.batches_executed);
                    row.number("native_device_bytes", result.device_bytes);
                    row.float("cuda_htod_ms", result.timing.htod_ms);
                    row.float("cuda_kernel_ms", result.timing.kernel_ms);
                    row.float("cuda_dtoh_ms", result.timing.dtoh_ms);
                    row.string("stop_reason", &format!("{:?}", result.stop));
                    let output = Instant::now();
                    let archive = result
                        .archive
                        .into_iter()
                        .map(|candidate| lga_candidate(f, candidate))
                        .collect::<AnyResult<Vec<_>>>()?;
                    let best = result
                        .best
                        .map(|candidate| lga_candidate(f, candidate))
                        .transpose()?;
                    row.raw(
                        "best_search",
                        best.as_ref()
                            .map_or_else(|| "null".into(), native_member_json),
                    );
                    row.float("native_pose_reconstruction_ms", elapsed_ms(output));
                    Ok(archive)
                }
            }
        })();
        let search_ms = elapsed_ms(trial);
        row.float("search_ms", search_ms);
        if !matches!(arm, RunArm::NativeCuda) {
            work.remaining = (pair.cap as u64)
                .saturating_sub(known_total(work))
                .saturating_sub(work.unresolved);
        }
        native_work_json(&mut row, work);
        row.number("measured_total_evaluations", known_total(work));
        let exact = !work.indeterminate
            && work.unresolved == 0
            && work.remaining == 0
            && work.other_evaluations == 0
            && known_total(work) == pair.cap as u64;
        let status = match result {
            Ok(candidates) => {
                let f = fixture.as_ref().map_err(String::as_str)?;
                let select_begin = Instant::now();
                let selected = cluster_top_k(
                    &candidates,
                    &ClusteringConfig {
                        rmsd_cutoff: CLUSTER_CUTOFF,
                        max_modes: MODES,
                        energy_window: None,
                        metric: RmsdMetric::DirectAtomOrder,
                    },
                );
                let final_selection_ms = elapsed_ms(select_begin);
                row.float("final_selection_ms", final_selection_ms);
                row.float("search_plus_selection_ms", search_ms + final_selection_ms);
                let quality_begin = Instant::now();
                let quality = selected
                    .map_err(|error| -> Box<dyn Error> { Box::new(error) })
                    .and_then(|top| {
                        let value_only =
                            array(top.iter().map(|c| (c.local_evaluations == 0).to_string()));
                        row.raw("candidate_value_only", value_only);
                        quality(f, &top, &RmsdMetric::DirectAtomOrder)
                    });
                match quality {
                    Ok(top) => {
                        let selected_count = top.candidates.len();
                        row.raw("final_top9", top.summary);
                        row.raw("candidates", array(top.candidates));
                        row.float("quality_ms", elapsed_ms(quality_begin));
                        if !exact {
                            "budget_mismatch"
                        } else if selected_count == 0 {
                            "empty_archive"
                        } else {
                            "ok"
                        }
                    }
                    Err(error) => {
                        row.string("error", &error.to_string());
                        row.raw("final_top9", "null".into());
                        "quality_error"
                    }
                }
            }
            Err(error) => {
                row.string("error", &error.to_string());
                row.raw("final_top9", "null".into());
                row.raw("final_selection_ms", "null".into());
                row.raw("search_plus_selection_ms", "null".into());
                "search_error"
            }
        };
        row.string("status", status);
        writeln!(out, "{}", row.finish())?;
        out.flush()?;
        Ok(status == "ok")
    }

    fn known_total(work: ResidentCsaWork) -> u64 {
        work.joint_evaluations
            .saturating_add(work.energy_only_evaluations)
            .saturating_add(work.other_evaluations)
    }

    pub(super) fn run(options: &Options) -> AnyResult<()> {
        let writer: Box<dyn Write> = match &options.output {
            Some(path) => Box::new(File::options().write(true).create_new(true).open(path)?),
            None => Box::new(std::io::stdout()),
        };
        let mut out = BufWriter::new(writer);
        let session_started = Instant::now();
        let session = CudaSession::new(options.cuda_device_ordinal.unwrap_or(0));
        let mut header = Json::new();
        header.string("record", "protocol");
        header.string("schema", "fd-search-policy-matched-lga-v1");
        header.string("source_revision", &options.source_revision);
        header.string(
            "harness_source_sha256",
            &sha256_hex(include_bytes!("search_policy_bench.rs")),
        );
        header.raw("arms", array(ARMS.map(|arm| quote(arm.name()))));
        header.raw(
            "complexes",
            array(options.complexes.iter().map(|name| quote(name))),
        );
        header.raw(
            "seeds",
            array(options.seeds.iter().map(ToString::to_string)),
        );
        header.number("evaluation_cap", CAP);
        header.number("local_evaluations", options.local_evals);
        header.number("local_max_iterations", options.local_evals);
        header.number("repeats", options.repeats);
        header.number("starts", STARTS);
        header.number("warmups_per_target_and_arm", 1);
        header.number("warmup_evaluation_cap", WARMUP_CAP);
        header.float("local_search_rate", RATE);
        header.float("grid_spacing_angstrom", GRID_SPACING);
        header.number("cpu_grid_threads", options.grid_threads);
        header.number("cpu_search_threads", 1);
        header.number("archive_capacity", 64);
        header.number("max_modes", MODES);
        header.float("archive_rmsd_cutoff_angstrom", CLUSTER_CUTOFF);
        header.raw("energy_window", "null".into());
        header.number("native_chunk_rounds", NATIVE_CSA_CHUNK_ROUNDS);
        header.string("success_metric", "direct receptor-frame heavy-atom RMSD, cutoff 2 angstroms; retained-graph RMSD also reported");
        header.string("timing_scope", "Per-arm search_ms includes controller/runner setup, native archive extraction, and returned-pose reconstruction. final_selection_ms measures the same output-only Top-9 clustering on every arm. search_plus_selection_ms combines those boundaries; fixture setup, input packing, warmup, and quality measurements are separate.");
        header.string("logical_work_scope", "Joint plus logical value work is capped at 32768 measured evaluations. CPU and host CUDA value calls use joint arithmetic internally. Host CUDA uses scalar one-evaluation OPT-00 with zero optimizer steps; native CUDA uses derivative-free value scoring.");
        header.string("fixture_scope", "Both GPU arms share one FP32 Vina grid; CPU uses one FP64 prepared Vina grid. Hosts use one controller thread. All arms use the same direct-order archive policy and the same ordered raw starts; GPU starts share one FP32 packing.");
        header.string("cuda_ptx_sha256", &fd_cuda::grid_ptx_sha256());
        header.float("cuda_session_creation_ms", elapsed_ms(session_started));
        match &session {
            Ok(session) => {
                let device = session.device_info();
                header.number("cuda_device_ordinal", device.ordinal);
                header.string("cuda_device_name", &device.name);
                header.number("cuda_driver_version", device.driver_version);
                header.raw(
                    "cuda_compute_capability",
                    array(
                        [device.compute_major, device.compute_minor].map(|part| part.to_string()),
                    ),
                );
            }
            Err(error) => header.string("cuda_setup_error", &error.to_string()),
        }
        writeln!(out, "{}", header.finish())?;
        out.flush()?;

        let mut attempted = [0usize; 3];
        let mut ok = [0usize; 3];
        for complex in &options.complexes {
            let fixture = Fixture::load(options, complex, None).map_err(|error| error.to_string());
            let cuda_started = Instant::now();
            let cuda = (|| -> AnyResult<NativeFixture> {
                let f = fixture.as_ref().map_err(String::as_str)?;
                let session = session.as_ref().map_err(|error| error.to_string())?;
                let (grid, _, grid_timing) =
                    build_cuda_grid(session, &f.system, GRID_SPACING, ScoringProfileId::Vina)
                        .map_err(|(_, error)| error)?;
                let ligand = build_cuda_ligand_desc(&f.ligand, &f.system, ScoringProfileId::Vina)
                    .map_err(|(_, error)| error)?;
                let heavy = f
                    .heavy
                    .iter()
                    .copied()
                    .map(u32::try_from)
                    .collect::<Result<_, _>>()?;
                Ok(NativeFixture {
                    grid,
                    ligand,
                    heavy,
                    grid_timing,
                })
            })()
            .map_err(|error| error.to_string());
            let mut record = Json::new();
            record.string("record", "fixture");
            record.string("complex", complex);
            match &fixture {
                Ok(f) => {
                    record.raw("input_sha256", f.input_hashes.clone());
                    record.float("cpu_grid_build_ms", f.grid_ms);
                    record.float("load_graph_and_reference_ms", f.load_ms);
                }
                Err(error) => record.string("fixture_error", error),
            }
            record.float("cuda_fixture_setup_ms", elapsed_ms(cuda_started));
            match &cuda {
                Ok(cuda) => {
                    record.float("cuda_grid_htod_ms", cuda.grid_timing.htod_ms);
                    record.float("cuda_grid_kernel_ms", cuda.grid_timing.kernel_ms);
                    record.float("cuda_grid_dtoh_ms", cuda.grid_timing.dtoh_ms);
                }
                Err(error) => record.string("cuda_setup_error", error),
            }
            writeln!(out, "{}", record.finish())?;
            out.flush()?;

            for (index, &seed) in options.seeds.iter().enumerate() {
                let start = Instant::now();
                let mut digest = None;
                let mut packed_digest = None;
                let mut packed = Vec::new();
                let mut poses = Vec::new();
                let mut cohort = Json::new();
                cohort.string("record", "cohort");
                cohort.string("complex", complex);
                cohort.number("seed", seed);
                if let Ok(f) = &fixture {
                    match f.cohort(seed) {
                        Ok(raw) => {
                            let hash = f.cohort_digest(&raw);
                            cohort.string("cohort_sha256", &hash);
                            cohort.raw("raw_starts", array(raw.iter().map(pose_json)));
                            match raw
                                .iter()
                                .map(|p| cuda_opt_start(p, &f.system))
                                .collect::<Result<Vec<_>, _>>()
                            {
                                Ok(upload) => {
                                    let hash = packed_cohort_digest(&hash, &upload);
                                    cohort.string("packed_initial_cohort_sha256", &hash);
                                    packed_digest = Some(hash);
                                    packed = upload;
                                }
                                Err(error) => cohort.string("cuda_pack_error", &error.to_string()),
                            }
                            digest = Some(hash);
                            poses = raw;
                        }
                        Err(error) => cohort.string("cohort_error", &error.to_string()),
                    }
                }
                cohort.float("cohort_and_pack_ms", elapsed_ms(start));
                writeln!(out, "{}", cohort.finish())?;
                if index == 0 {
                    for (order, arm) in ARMS.into_iter().enumerate() {
                        arm_run(
                            &mut out,
                            arm,
                            &Pair {
                                complex,
                                seed,
                                repeat: 0,
                                cap: WARMUP_CAP,
                                digest: digest.as_deref(),
                                packed_digest: packed_digest.as_deref(),
                                phase: "warmup",
                                order,
                            },
                            &fixture,
                            &cuda,
                            &poses,
                            &packed,
                            options.local_evals,
                        )?;
                    }
                }

                for repeat in 0..options.repeats {
                    for order in 0..ARMS.len() {
                        let slot = (index + repeat + order) % ARMS.len();
                        attempted[slot] += 1;
                        let succeeded = arm_run(
                            &mut out,
                            ARMS[slot],
                            &Pair {
                                complex,
                                seed,
                                repeat,
                                cap: CAP,
                                digest: digest.as_deref(),
                                packed_digest: packed_digest.as_deref(),
                                phase: "measured",
                                order,
                            },
                            &fixture,
                            &cuda,
                            &poses,
                            &packed,
                            options.local_evals,
                        )?;
                        ok[slot] += usize::from(succeeded);
                    }
                }
            }
        }
        let mut done = Json::new();
        done.string("record", "completion");
        done.boolean("completed", true);
        done.raw(
            "measured_denominators",
            array(ARMS.into_iter().enumerate().map(|(slot, arm)| {
                let mut row = Json::new();
                row.string("arm", arm.name());
                row.number("attempted", attempted[slot]);
                row.number("ok", ok[slot]);
                row.number("failed", attempted[slot] - ok[slot]);
                row.finish()
            })),
        );
        writeln!(out, "{}", done.finish())?;
        out.flush()?;
        Ok(())
    }
}
