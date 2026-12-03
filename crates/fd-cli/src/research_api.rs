//! Research Rust docking API (P2 #23): a typed, argv-free entry point to the
//! CPU grid-docking path.
//!
//! [`dock`] takes a [`DockRequest`] and returns a [`DockResult`] or a
//! [`DockError`]. It never parses arguments, prints, exits the process, reads
//! the environment, or writes files; inputs are prepared molecules given by
//! path or by value. The interface is experimental and not a stable ABI.
//!
//! Scope and honesty:
//! * Only the CPU receptor-grid search is implemented. `Backend::Cuda` is
//!   checked for a usable device and then refused: if no device or driver is
//!   usable the error is [`DockError::BackendUnavailable`], otherwise
//!   [`DockError::BackendNotImplemented`]. It never falls back to the CPU.
//! * Direct-mode refinement, run-directory artifacts and manifests belong to
//!   the CLI and are not part of this API.
//! * The scoring, search and grid code is the same library code the CLI uses
//!   (`fd-chem`, `fd-scoring`, `fd-optim`); the small CPU evaluator adapter is
//!   duplicated here because `dock.rs` keeps its own private. Reported scores
//!   follow the CLI's docking-mode rule (`best_pose_intra_energy` from the
//!   top-ranked pose).
//! * With a fixed request on one machine the result is deterministic. Timings
//!   are the only nondeterministic field and are kept apart in
//!   [`DockResult::timings`]. Bitwise agreement across hardware or compiler
//!   versions is not promised.
//! * Pairwise analytic agreement with a profile is not full Vina parity.

use std::cell::Cell;
use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use fd_chem::{
    build_molecular_system_with_profile, load_prepared_molecule, sha256_hex, BondSource, Element,
    HydrogenPolicy, PrepareError, PreparedMolecule,
};
use fd_core::{EvalError, Pose, Vec3};
use fd_cuda::CudaSession;
use fd_optim::mc_search::{
    run_mc_search_with_cancel, OptimizerVariant, PoseEnergy, PoseEvaluation, PoseSearchEvaluator,
    SearchAccounting, SearchBoxBounds, SearchConfig, SearchStopReason,
};
use fd_optim::rmsd::{direct_rmsd, DEFAULT_RMSD_CUTOFF_ANGSTROM};
use fd_optim::MAX_BFGS_DIMENSION;
use fd_scoring::{
    profile_for, report_score, EnergyBreakdown, EvaluationMode, MolecularSystem,
    PreparedGridEvaluator, ReceptorGrid, ReportedScore, ReportingMode, ScoringProfileId, SearchBox,
    TorsionAccounting, VinaPairScorer,
};

const MC_TEMPERATURE_KCAL_MOL: f64 = 1.2;
const FEASIBILITY_BOX_TOLERANCE_ANGSTROM: f64 = 1e-3;
const MAX_EFFORT_FIELD: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    /// Requested device ordinal. Not runnable through this API yet.
    Cuda {
        ordinal: i32,
    },
}

impl Backend {
    fn label(self) -> String {
        match self {
            Self::Cpu => "cpu".into(),
            Self::Cuda { ordinal } => format!("cuda:{ordinal}"),
        }
    }
}

#[derive(Clone, Debug)]
pub enum MoleculeSource {
    /// Path to an `fdmol-v1` manifest next to its PDBQT.
    Manifest(PathBuf),
    Prepared(Box<PreparedMolecule>),
}

/// Axis-aligned search box in the receptor frame (angstroms).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxSpec {
    pub center: Vec3,
    pub size: Vec3,
}

#[derive(Clone, Debug)]
pub struct DockRequest {
    pub receptor: MoleculeSource,
    pub ligand: MoleculeSource,
    pub search_box: BoxSpec,
    pub profile: ScoringProfileId,
    pub backend: Backend,
    pub optimizer: OptimizerVariant,
    pub seed: u64,
    /// Independent MC chains.
    pub exhaustiveness: usize,
    /// Metropolis proposals per chain.
    pub mc_steps: usize,
    /// Per-local-minimization iteration and evaluation cap.
    pub local_evals: usize,
    pub num_modes: usize,
    pub grid_spacing_angstrom: f64,
    /// Optional strict cap on joint evaluations for the whole search.
    pub evaluation_budget: Option<usize>,
}

impl DockRequest {
    /// A small, valid request for the given inputs; every field is public and
    /// meant to be adjusted. `DockRequest::new` keeps explicit fixed defaults
    /// (`mc_steps = 16`, `local_evals = 128`), whereas the CLI defaults to
    /// `auto` (`dof-scaled-v1`).
    pub fn new(receptor: MoleculeSource, ligand: MoleculeSource, search_box: BoxSpec) -> Self {
        Self {
            receptor,
            ligand,
            search_box,
            profile: ScoringProfileId::Vina,
            backend: Backend::Cpu,
            optimizer: OptimizerVariant::Opt00Bfgs,
            seed: 0,
            exhaustiveness: 8,
            mc_steps: 16,
            local_evals: 128,
            num_modes: 9,
            grid_spacing_angstrom: 0.375,
            evaluation_budget: None,
        }
    }

    fn validate(&self) -> Result<SearchBox, DockError> {
        let bad = |m: &str| DockError::InvalidRequest(m.to_string());
        for (v, name) in [
            (self.exhaustiveness, "exhaustiveness"),
            (self.mc_steps, "mc_steps"),
            (self.local_evals, "local_evals"),
            (self.num_modes, "num_modes"),
        ] {
            if v == 0 || v > MAX_EFFORT_FIELD {
                return Err(bad(&format!("{name} must be in 1..={MAX_EFFORT_FIELD}")));
            }
        }
        if self.evaluation_budget == Some(0) {
            return Err(bad("evaluation_budget must be positive when set"));
        }
        let s = self.grid_spacing_angstrom;
        if !s.is_finite() || !(0.05..=4.0).contains(&s) {
            return Err(bad(
                "grid_spacing_angstrom must be finite and within 0.05..=4.0",
            ));
        }
        SearchBox::new(self.search_box.center, self.search_box.size)
            .map_err(|e| DockError::InvalidRequest(format!("invalid search box: {e}")))
    }
}

/// What produced a result. Everything here is a function of the request and
/// the inputs, so equal requests give equal provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct Provenance {
    pub fd_version: &'static str,
    pub scorer_profile: &'static str,
    pub backend: String,
    pub optimizer: String,
    pub seed: u64,
    pub receptor_sha256: String,
    pub ligand_sha256: String,
    pub typing_policy: String,
    pub box_center: [f64; 3],
    pub box_size: [f64; 3],
    pub grid_spacing_angstrom: f64,
    /// SHA-256 of a canonical text of every request field that affects results.
    pub request_digest: String,
    /// PTX digest for GPU runs; always `None` for the CPU path.
    pub kernel_digest: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RankedPose {
    /// 1-based, best first.
    pub rank: usize,
    pub candidate_id: u64,
    pub chain_id: usize,
    pub proposal_index: usize,
    /// All ligand atoms, input order.
    pub coords: Vec<Vec3>,
    pub score: ReportedScore,
    /// Heavy-atom RMSD to the rank-1 pose, receptor frame, direct atom order.
    pub rmsd_from_best: f64,
    pub max_box_violation_angstrom: f64,
    pub feasible: bool,
}

/// Wall times of this call. Not deterministic; never part of equality checks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DockTimings {
    pub prepare_ms: f64,
    pub grid_ms: f64,
    pub search_ms: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DockResult {
    pub poses: Vec<RankedPose>,
    pub stop_reason: SearchStopReason,
    pub accounting: SearchAccounting,
    pub provenance: Provenance,
    pub timings: DockTimings,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DockError {
    InvalidRequest(String),
    /// A molecule could not be loaded or combined into a system.
    Input {
        what: &'static str,
        message: String,
    },
    BackendUnavailable {
        backend: String,
        reason: String,
    },
    /// A usable device exists but this API has no GPU path yet.
    BackendNotImplemented {
        backend: String,
    },
    SearchFailed {
        message: String,
        total_evaluations: usize,
    },
    /// The search finished with no feasible pose inside the box.
    NoFeasiblePose {
        accounting: SearchAccounting,
    },
    /// The cancel flag was observed; work done so far is in `partial`.
    Cancelled {
        partial: Box<DockResult>,
    },
    Report(String),
}

impl fmt::Display for DockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(m) => write!(f, "invalid dock request: {m}"),
            Self::Input { what, message } => write!(f, "{what}: {message}"),
            Self::BackendUnavailable { backend, reason } => {
                write!(f, "backend {backend} is unavailable: {reason}")
            }
            Self::BackendNotImplemented { backend } => {
                write!(f, "backend {backend} is not implemented in this API; no CPU fallback is performed")
            }
            Self::SearchFailed { message, .. } => write!(f, "search failed: {message}"),
            Self::NoFeasiblePose { .. } => {
                f.write_str("search produced no feasible pose in the box")
            }
            Self::Cancelled { .. } => f.write_str("docking was cancelled"),
            Self::Report(m) => write!(f, "scoring report failed: {m}"),
        }
    }
}

impl std::error::Error for DockError {}

// -------------------------------------------------------------- evaluator

struct CpuGridEvaluator<'a> {
    system: &'a MolecularSystem,
    grid: &'a ReceptorGrid,
    /// Validation hoisted out of the per-evaluation path; `None` when the
    /// system or grid is invalid, so evaluation reports the checked error.
    prepared: Option<PreparedGridEvaluator<'a>>,
    heavy: &'a [usize],
    calls: Cell<usize>,
}

impl PoseSearchEvaluator for CpuGridEvaluator<'_> {
    fn active_torsions(&self) -> usize {
        self.system.kinematics.joints().len()
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy
    }
    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.calls.set(self.calls.get().saturating_add(1));
        // The search places `translation` as the root anchor in the receptor
        // frame; kinematics measure it from the pivot.
        let shifted = Pose {
            translation: pose.translation - self.system.kinematics.pivot_ref(),
            orientation: pose.orientation,
            torsions: pose.torsions.clone(),
        };
        let eval = match &self.prepared {
            Some(prepared) => prepared.evaluate_pose(&shifted)?,
            None => self.system.evaluate_grid(self.grid, &shifted)?,
        };
        let b = eval.breakdown;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                intermolecular: b.intermolecular,
                intramolecular: b.intramolecular,
                box_penalty: b.box_penalty,
                constraint_penalty: b.constraint_penalty,
                search_objective: b.search_objective,
            },
            atom_coords: eval.atom_coords,
            param_gradient: eval.param_gradient,
        })
    }
}

// ------------------------------------------------------------------ dock

fn load(source: &MoleculeSource, what: &'static str) -> Result<PreparedMolecule, DockError> {
    match source {
        MoleculeSource::Prepared(m) => Ok((**m).clone()),
        MoleculeSource::Manifest(path) => {
            load_prepared_molecule(Path::new(path)).map_err(|e: PrepareError| DockError::Input {
                what,
                message: format!("{}: {e}", path.display()),
            })
        }
    }
}

fn validate_sha256_prefix(what: &'static str, sha: &str) -> Result<u64, DockError> {
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(DockError::Input {
            what,
            message: format!(
                "provenance input_sha256 must be 64 ASCII hex digits, got length {}",
                sha.len()
            ),
        });
    }
    u64::from_str_radix(&sha[..16], 16).map_err(|e| DockError::Input {
        what,
        message: format!("invalid provenance input_sha256 prefix: {e}"),
    })
}

fn prepared_molecule_digest(mol: &PreparedMolecule) -> String {
    let bits = |v: f64| format!("{:016x}", (v + 0.0).to_bits());
    let hp = match mol.provenance.hydrogen_policy {
        HydrogenPolicy::ExplicitAll => "explicit-all",
        HydrogenPolicy::UnitedNonpolarPolarRetained => "united-nonpolar",
        HydrogenPolicy::Unknown => "unknown",
    };
    let bs = match mol.provenance.bond_source {
        BondSource::AuthoritativeGraph => "authoritative",
        BondSource::Unknown => "unknown",
    };
    let mut text = format!(
        "fd-mol/1\nsha={}\ntyping={}\nhydrogen={hp}\nbonds={bs}\ntors={}\ntorsdof={:?}\nveff={}\n",
        mol.provenance.input_sha256,
        mol.provenance.typing_policy,
        mol.active_torsion_count,
        mol.reported_torsdof,
        bits(mol.vina_effective_torsions),
    );
    for a in &mol.atoms {
        let _ = writeln!(
            text,
            "a:{}:{:?}:{:?}:{:?}:{:?}:{:?}:{}:{},{},{}:{}",
            a.raw.serial,
            a.element,
            a.raw.ad_type,
            a.xs_type,
            a.formal_charge,
            a.isotope,
            a.rigid_fragment,
            bits(a.raw.position_angstrom.x),
            bits(a.raw.position_angstrom.y),
            bits(a.raw.position_angstrom.z),
            bits(a.raw.partial_charge),
        );
    }
    for b in &mol.bonds {
        let _ = writeln!(
            text,
            "b:{}-{}:{:?}:{}:{}",
            b.atom_a, b.atom_b, b.order, b.aromatic, b.rotatable
        );
    }
    for br in &mol.branches {
        let _ = writeln!(
            text,
            "br:{}-{}:{:?}",
            br.parent_atom_index, br.child_atom_index, br.subtree_atom_indices
        );
    }
    let _ = writeln!(text, "roots:{:?}", mol.root_atom_indices);
    for ((i, j), d) in &mol.bonded_exclusions {
        let _ = writeln!(text, "ex:{i}-{j}:{d}");
    }
    sha256_hex(text.as_bytes())
}

fn request_digest(
    req: &DockRequest,
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
) -> String {
    let bits = |v: f64| format!("{:016x}", (v + 0.0).to_bits());
    let b = &req.search_box;
    let receptor_chem = prepared_molecule_digest(receptor);
    let ligand_chem = prepared_molecule_digest(ligand);
    let text = format!(
        "fd-research-api/2\nreceptor={}\nreceptor_chem={receptor_chem}\nligand={}\nligand_chem={ligand_chem}\nprofile={}\nbackend={}\n\
         optimizer={}\nseed={}\nexhaustiveness={}\nmc_steps={}\nlocal_evals={}\nnum_modes={}\n\
         spacing={}\nbudget={}\nbox_center={},{},{}\nbox_size={},{},{}\n",
        receptor.provenance.input_sha256,
        ligand.provenance.input_sha256,
        profile_for(req.profile).tag(),
        req.backend.label(),
        req.optimizer,
        req.seed,
        req.exhaustiveness,
        req.mc_steps,
        req.local_evals,
        req.num_modes,
        bits(req.grid_spacing_angstrom),
        req.evaluation_budget
            .map_or("none".into(), |v| v.to_string()),
        bits(b.center.x),
        bits(b.center.y),
        bits(b.center.z),
        bits(b.size.x),
        bits(b.size.y),
        bits(b.size.z),
    );
    sha256_hex(text.as_bytes())
}

/// Dock one ligand into one receptor box. See the module docs for scope.
pub fn dock(req: &DockRequest, cancel: Option<&AtomicBool>) -> Result<DockResult, DockError> {
    let search_box = req.validate()?;

    match req.backend {
        Backend::Cpu => {}
        Backend::Cuda { ordinal } => {
            let backend = req.backend.label();
            return match CudaSession::new(ordinal) {
                Err(e) => Err(DockError::BackendUnavailable {
                    backend,
                    reason: e.to_string(),
                }),
                Ok(_) => Err(DockError::BackendNotImplemented { backend }),
            };
        }
    }

    let prepare_start = Instant::now();
    let receptor = load(&req.receptor, "receptor")?;
    let ligand = load(&req.ligand, "ligand")?;
    let _receptor_hash =
        validate_sha256_prefix("receptor provenance", &receptor.provenance.input_sha256)?;
    let ligand_identity_hash =
        validate_sha256_prefix("ligand provenance", &ligand.provenance.input_sha256)?;
    let system = build_molecular_system_with_profile(
        &receptor,
        &ligand,
        search_box,
        VinaPairScorer::for_profile(req.profile),
        req.profile,
    )
    .map_err(|e| DockError::Input {
        what: "molecular system",
        message: e.to_string(),
    })?;
    if req.optimizer == OptimizerVariant::Opt00Bfgs
        && 6 + ligand.active_torsion_count > MAX_BFGS_DIMENSION
    {
        return Err(DockError::InvalidRequest(format!(
            "ligand DOF {} exceeds the opt00 full-BFGS limit {MAX_BFGS_DIMENSION}",
            6 + ligand.active_torsion_count
        )));
    }
    let heavy: Vec<usize> = ligand
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element != Element::H)
        .map(|(i, _)| i)
        .collect();
    if heavy.is_empty() {
        return Err(DockError::Input {
            what: "ligand",
            message: "ligand contains no heavy atoms".into(),
        });
    }
    let mut bounds = SearchBoxBounds::new(search_box.center, search_box.size)
        .map_err(|e| DockError::InvalidRequest(format!("invalid search box: {e}")))?;
    bounds.feasibility_tolerance_angstrom = FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
    let mut cfg = SearchConfig::new(bounds);
    cfg.seed = req.seed;
    cfg.ligand_identity_hash = ligand_identity_hash;
    cfg.num_chains = req.exhaustiveness;
    cfg.proposals_per_chain = req.mc_steps;
    cfg.temperature_energy = MC_TEMPERATURE_KCAL_MOL;
    cfg.archive_capacity = req.num_modes.max(64);
    cfg.archive_rmsd_cutoff = DEFAULT_RMSD_CUTOFF_ANGSTROM;
    cfg.energy_window = None;
    cfg.num_modes = req.num_modes;
    cfg.max_total_evaluations = req.evaluation_budget;
    cfg.local_opt.variant = req.optimizer;
    cfg.local_opt.max_evaluations = req.local_evals;
    cfg.local_opt.max_iterations = req.local_evals;
    if req.optimizer == OptimizerVariant::Opt03Adadelta {
        cfg.local_opt.adadelta_eps = 1e-3;
        cfg.local_opt.adadelta_max_step_norm = 0.5;
    }
    let prepare_ms = prepare_start.elapsed().as_secs_f64() * 1000.0;

    let grid_start = Instant::now();
    let grid = ReceptorGrid::build_for_ligand_types(
        &system,
        &receptor.provenance.input_sha256,
        &receptor.provenance.typing_policy,
        req.grid_spacing_angstrom,
        req.profile,
        fd_scoring::default_cpu_threads(),
    )
    .map_err(|e| DockError::Input {
        what: "receptor grid",
        message: e.to_string(),
    })?;
    let grid_ms = grid_start.elapsed().as_secs_f64() * 1000.0;

    let evaluator = CpuGridEvaluator {
        system: &system,
        grid: &grid,
        prepared: PreparedGridEvaluator::new(&system, &grid).ok(),
        heavy: &heavy,
        calls: Cell::new(0),
    };
    let search_start = Instant::now();
    let search = run_mc_search_with_cancel(&evaluator, &cfg, cancel).map_err(|e| {
        DockError::SearchFailed {
            message: e.to_string(),
            total_evaluations: evaluator.calls.get(),
        }
    })?;
    let search_ms = search_start.elapsed().as_secs_f64() * 1000.0;

    let provenance = Provenance {
        fd_version: env!("CARGO_PKG_VERSION"),
        scorer_profile: profile_for(req.profile).tag(),
        backend: req.backend.label(),
        optimizer: req.optimizer.to_string(),
        seed: req.seed,
        receptor_sha256: receptor.provenance.input_sha256.clone(),
        ligand_sha256: ligand.provenance.input_sha256.clone(),
        typing_policy: receptor.provenance.typing_policy.clone(),
        box_center: [
            search_box.center.x,
            search_box.center.y,
            search_box.center.z,
        ],
        box_size: [search_box.size.x, search_box.size.y, search_box.size.z],
        grid_spacing_angstrom: req.grid_spacing_angstrom,
        request_digest: request_digest(req, &receptor, &ligand),
        kernel_digest: None,
    };
    let timings = DockTimings {
        prepare_ms,
        grid_ms,
        search_ms,
    };

    let torsion_acc = TorsionAccounting {
        vina_effective_torsions: ligand.vina_effective_torsions,
        active_torsion_count: ligand.active_torsion_count,
        reported_torsdof: ligand.reported_torsdof,
    };
    let rotor_weight = profile_for(req.profile).rotor_weight();
    let mut poses = Vec::with_capacity(search.candidates.len());
    if let Some(best) = search.candidates.first() {
        let best_intra = best.energy.intramolecular;
        for (idx, c) in search.candidates.iter().enumerate() {
            let breakdown = EnergyBreakdown {
                intermolecular: c.energy.intermolecular,
                intramolecular: c.energy.intramolecular,
                box_penalty: c.energy.box_penalty,
                constraint_penalty: c.energy.constraint_penalty,
                search_objective: c.energy.search_objective,
                evaluation_mode: EvaluationMode::Grid,
            };
            let score = report_score(
                &breakdown,
                ReportingMode::Docking {
                    best_pose_intra_energy: best_intra,
                },
                torsion_acc,
                rotor_weight,
            )
            .map_err(|e| DockError::Report(e.to_string()))?;
            let rmsd_from_best = if idx == 0 {
                0.0
            } else {
                direct_rmsd(&best.heavy_coords, &c.heavy_coords)
                    .map_err(|e| DockError::Report(e.to_string()))?
            };
            poses.push(RankedPose {
                rank: idx + 1,
                candidate_id: c.candidate_id,
                chain_id: c.chain_id,
                proposal_index: c.proposal_index,
                coords: c.atom_coords.clone(),
                score,
                rmsd_from_best,
                max_box_violation_angstrom: c.max_box_violation_angstrom,
                feasible: c.feasible,
            });
        }
    }
    let result = DockResult {
        poses,
        stop_reason: search.stop_reason,
        accounting: search.accounting,
        provenance,
        timings,
    };
    match result.stop_reason {
        SearchStopReason::Cancelled => Err(DockError::Cancelled {
            partial: Box::new(result),
        }),
        SearchStopReason::NoFeasiblePoses | SearchStopReason::AllChainsFailedInitialization => {
            Err(DockError::NoFeasiblePose {
                accounting: result.accounting,
            })
        }
        _ => Ok(result),
    }
}
