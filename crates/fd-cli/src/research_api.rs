//! Typed, argv-free research entry points for prepared grid docking.
//!
//! [`dock`] takes a [`DockRequest`] and returns a [`DockResult`] or a
//! [`DockError`]. It never parses arguments, prints, exits the process, reads
//! the environment, or writes files; inputs are prepared molecules given by
//! path or by value. The interface is experimental and not a stable ABI.
//!
//! Scope and honesty:
//! * [`dock_grid`] supports CPU and explicit CUDA grid Monte Carlo. [`dock`]
//!   preserves its legacy CPU execution and CUDA availability diagnostics.
//! * [`minimize_direct`] refines a supplied pose using CPU AD4 under a joint
//!   evaluation budget.
//! * Post-search refinement of a docking archive and run-directory artifacts
//!   are handled by the CLI. Single-start direct minimization returns an
//!   in-memory result with profile-specific terms.
//! * The scoring, search and grid code is the same library code the CLI uses
//!   (`fd-chem`, `fd-scoring`, `fd-optim`) and the CPU evaluator, heavy-atom
//!   selection and local-optimizer defaults live in [`crate::cpu_runtime`],
//!   shared with the `dock`/`screen` commands. Reported scores
//!   follow the CLI's docking-mode rule (`best_pose_intra_energy` from the
//!   top-ranked pose).
//! * With a fixed request on one machine the result is deterministic. Timings
//!   are the only nondeterministic field and are kept apart in
//!   [`DockResult::timings`]. Bitwise agreement across hardware or compiler
//!   versions is not promised.
//! * Pairwise analytic agreement with a profile is not full Vina parity.

mod direct_minimize;
pub use crate::cpu_runtime::PoseSelectionOptions;
pub use direct_minimize::{minimize_direct, DirectMinimizeProfile, DirectMinimum, DirectScore};

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use crate::capability::{self, ObjectiveMode, Operation};
use crate::cpu_runtime::{
    base_search_config, configure_local_opt, heavy_atom_indices, opt00_dof_exceeds_limit,
    CpuGridEvaluator,
};
use crate::cuda_runtime::{
    build_cuda_grid, build_cuda_ligand_desc, cuda_opt_outcome, solve_cuda_batch,
};
use crate::finalization::{
    finalize_candidates, validate_geometry, ArchiveSummary, CandidateIdentity, CandidateInput,
    FinalizationReceipt, RefinementDisposition, WorkSpent,
};
use crate::scientific_policy::{FieldOrigin, ResolvedScientificConfig};
use fd_chem::{
    build_molecular_system_with_profile, load_prepared_molecule, sha256_hex, BondSource,
    HydrogenPolicy, PrepareError, PreparedMolecule,
};
use fd_core::Vec3;
use fd_cuda::{CudaSession, GpuLocalOptWorkspace, GridKernelMapping};
use fd_optim::mc_search::{
    run_mc_search_mixed_batch, run_mc_search_with_cancel, McTaskLayout, OptimizerVariant,
    SearchAccounting, SearchBoxBounds, SearchError, SearchStopReason,
};
use fd_optim::rmsd::direct_rmsd;
use fd_optim::MAX_BFGS_DIMENSION;
use fd_scoring::{
    profile_for, report_score, EnergyBreakdown, EvaluationMode, MolecularSystem, ReceptorGrid,
    ReportedScore, ReportingMode, ScoringProfileId, SearchBox, TorsionAccounting, VinaPairScorer,
};

const MAX_EFFORT_FIELD: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    /// Requested device ordinal for [`dock_grid`].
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

    /// The shared resolved scientific configuration for this request. Equal
    /// explicit science resolves to the same value and digest as dock/screen.
    pub fn scientific_config(&self) -> Result<ResolvedScientificConfig, DockError> {
        let bad = DockError::InvalidRequest;
        let backend = match self.backend {
            Backend::Cpu => capability::Backend::Cpu,
            Backend::Cuda { .. } => capability::Backend::Cuda,
        };
        let explicit = FieldOrigin::Explicit;
        ResolvedScientificConfig::builder(
            SearchBox::new(self.search_box.center, self.search_box.size)
                .map_err(|e| bad(format!("invalid search box: {e}")))?,
        )
        .backend(backend)
        .profile(self.profile, explicit)
        .search_strategy("mc", explicit)
        .exhaustiveness(self.exhaustiveness, explicit)
        .mc_steps(self.mc_steps, explicit)
        .local_evals(self.local_evals, explicit)
        .optimizer(self.optimizer, explicit)
        .seed(self.seed, explicit)
        .rmsd_metric("direct", explicit)
        .grid_spacing(self.grid_spacing_angstrom, explicit)
        .refine_direct("none", explicit)
        .refine_top_k(None, explicit)
        .num_modes(self.num_modes, explicit)
        .build()
        .map_err(bad)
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
    /// Final receptor-frame heavy-atom diversity threshold.
    pub rmsd_cutoff_angstrom: f64,
    /// Maximum search-objective difference from the best feasible pose.
    pub energy_window_kcal_mol: Option<f64>,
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
    /// Every searched candidate with its refinement disposition. The CPU/CUDA
    /// grid search here requests no refinement, so each is `NotRequested`.
    pub archive: Option<ArchiveSummary>,
    pub finalization: Option<FinalizationReceipt>,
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
    /// A usable CUDA device exists, but the legacy [`dock`] entry point is CPU-only.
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
    selection: PoseSelectionOptions,
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
) -> String {
    let bits = |v: f64| format!("{:016x}", (v + 0.0).to_bits());
    let b = &req.search_box;
    let receptor_chem = prepared_molecule_digest(receptor);
    let ligand_chem = prepared_molecule_digest(ligand);
    let mut text = format!(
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
    if let Some(cutoff) = selection.rmsd_cutoff_angstrom {
        let _ = writeln!(text, "rmsd_cutoff_angstrom={}", bits(cutoff));
    }
    if let Some(window) = selection.energy_window_kcal_mol {
        let _ = writeln!(text, "energy_window_kcal_mol={}", bits(window));
    }
    sha256_hex(text.as_bytes())
}

/// Dock one ligand with the legacy CPU entry point.
pub fn dock(req: &DockRequest, cancel: Option<&AtomicBool>) -> Result<DockResult, DockError> {
    let search_box = validate_capability(req)?;
    let session = open_requested_session(req.backend)?;
    if session.is_some() {
        return Err(DockError::BackendNotImplemented {
            backend: req.backend.label(),
        });
    }
    dock_prepared_grid(
        req,
        PoseSelectionOptions::default(),
        search_box,
        None,
        cancel,
    )
}

/// Dock one ligand on the explicitly selected backend with a thread-owned
/// device session for CUDA. Cancellation is checked at safe MC batch boundaries.
pub fn dock_grid(req: &DockRequest, cancel: Option<&AtomicBool>) -> Result<DockResult, DockError> {
    dock_grid_with_pose_selection(req, PoseSelectionOptions::default(), cancel)
}

/// Dock with explicit final pose selection. The energy window uses the search objective.
pub fn dock_grid_with_pose_selection(
    req: &DockRequest,
    selection: PoseSelectionOptions,
    cancel: Option<&AtomicBool>,
) -> Result<DockResult, DockError> {
    selection.validate().map_err(DockError::InvalidRequest)?;
    let search_box = validate_capability(req)?;
    let session = open_requested_session(req.backend)?;
    dock_prepared_grid(req, selection, search_box, session.as_ref(), cancel)
}

fn validate_capability(req: &DockRequest) -> Result<SearchBox, DockError> {
    let backend = match req.backend {
        Backend::Cpu => capability::Backend::Cpu,
        Backend::Cuda { .. } => capability::Backend::Cuda,
    };
    capability::resolve(capability::Request {
        operation: Operation::ResearchApi,
        mode: ObjectiveMode::Grid,
        backend,
        profile: req.profile.into(),
    })
    .map_err(|error| DockError::InvalidRequest(error.to_string()))?;
    req.validate()
}

fn open_requested_session(backend: Backend) -> Result<Option<CudaSession>, DockError> {
    match backend {
        Backend::Cpu => Ok(None),
        Backend::Cuda { ordinal } => {
            CudaSession::new(ordinal)
                .map(Some)
                .map_err(|error| DockError::BackendUnavailable {
                    backend: backend.label(),
                    reason: error.to_string(),
                })
        }
    }
}

fn dock_prepared_grid(
    req: &DockRequest,
    selection: PoseSelectionOptions,
    search_box: SearchBox,
    session: Option<&CudaSession>,
    cancel: Option<&AtomicBool>,
) -> Result<DockResult, DockError> {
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
    if opt00_dof_exceeds_limit(req.optimizer, ligand.active_torsion_count) {
        return Err(DockError::InvalidRequest(format!(
            "ligand DOF {} exceeds the opt00 full-BFGS limit {MAX_BFGS_DIMENSION}",
            6 + ligand.active_torsion_count
        )));
    }
    let heavy = heavy_atom_indices(&ligand);
    if heavy.is_empty() {
        return Err(DockError::Input {
            what: "ligand",
            message: "ligand contains no heavy atoms".into(),
        });
    }
    let bounds = SearchBoxBounds::new(search_box.center, search_box.size)
        .map_err(|e| DockError::InvalidRequest(format!("invalid search box: {e}")))?;
    let mut cfg = base_search_config(
        bounds,
        req.seed,
        ligand_identity_hash,
        req.exhaustiveness,
        req.mc_steps,
        req.num_modes,
    );
    selection.apply(&mut cfg);
    cfg.max_total_evaluations = req.evaluation_budget;
    configure_local_opt(&mut cfg, req.optimizer, req.local_evals);
    let prepare_ms = prepare_start.elapsed().as_secs_f64() * 1000.0;

    let grid_start = Instant::now();
    let (search, grid_ms, search_ms) = if let Some(session) = session {
        let (grid, _, _) =
            build_cuda_grid(session, &system, req.grid_spacing_angstrom, req.profile).map_err(
                |(_, message)| DockError::Input {
                    what: "CUDA receptor grid",
                    message,
                },
            )?;
        let desc =
            build_cuda_ligand_desc(&ligand, &system, req.profile).map_err(|(_, message)| {
                DockError::Input {
                    what: "CUDA ligand layout",
                    message,
                }
            })?;
        let grid_ms = grid_start.elapsed().as_secs_f64() * 1000.0;
        let search_start = Instant::now();
        let search = run_cuda_mc(&system, &grid, &desc, &heavy, &cfg, cancel)?;
        (
            search,
            grid_ms,
            search_start.elapsed().as_secs_f64() * 1000.0,
        )
    } else {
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
        let evaluator = CpuGridEvaluator::new(&system, &grid, &heavy, 1);
        let search_start = Instant::now();
        let search = run_mc_search_with_cancel(&evaluator, &cfg, cancel).map_err(|e| {
            DockError::SearchFailed {
                message: e.to_string(),
                total_evaluations: evaluator.evaluations(),
            }
        })?;
        (
            search,
            grid_ms,
            search_start.elapsed().as_secs_f64() * 1000.0,
        )
    };

    let final_clustering = cfg.final_clustering();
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
        rmsd_cutoff_angstrom: final_clustering.rmsd_cutoff,
        energy_window_kcal_mol: final_clustering.energy_window,
        request_digest: request_digest(req, selection, &receptor, &ligand),
        kernel_digest: session.map(|_| fd_cuda::grid_ptx_sha256()),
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
    let (archive, finalization) =
        finalize_search_archive(&search.candidates, &ligand, profile_for(req.profile).tag())?;
    let result = DockResult {
        poses,
        stop_reason: search.stop_reason,
        accounting: search.accounting,
        provenance,
        timings,
        archive,
        finalization,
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

/// Record the searched candidates through the shared finalization stage. No
/// refinement is requested, so the returned modes equal the search ranking and
/// the receipt only discloses dispositions, ranks and geometry.
fn finalize_search_archive(
    candidates: &[fd_optim::mc_search::CandidatePose],
    ligand: &PreparedMolecule,
    profile_tag: &str,
) -> Result<(Option<ArchiveSummary>, Option<FinalizationReceipt>), DockError> {
    if candidates.is_empty() {
        return Ok((None, None));
    }
    let bonds: Vec<(usize, usize)> = ligand.bonds.iter().map(|b| (b.atom_a, b.atom_b)).collect();
    let config = fd_optim::rmsd::GeometryCheckConfig::default();
    let reference = format!("{profile_tag}:grid-search-objective");
    let mut inputs = Vec::with_capacity(candidates.len());
    for c in candidates {
        let mut geometry = validate_geometry(&c.atom_coords, None, &bonds, None, &config)
            .map_err(|e| DockError::Report(e.to_string()))?;
        geometry.box_violation = !c.feasible;
        geometry.max_box_violation_angstrom = c.max_box_violation_angstrom;
        let mut identity = CandidateIdentity::new(c.candidate_id);
        identity.chain_id = c.chain_id;
        identity.proposal_index = c.proposal_index;
        inputs.push(CandidateInput {
            identity,
            rank_reference: reference.clone(),
            pre_score: c.energy.search_objective,
            pre_coords: c.heavy_coords.clone(),
            pre_geometry: geometry,
            disposition: RefinementDisposition::NotRequested,
            work: WorkSpent::default(),
            post: None,
        });
    }
    let (_, archive, receipt) = finalize_candidates(&inputs, candidates.len(), None)
        .map_err(|e| DockError::Report(e.to_string()))?;
    Ok((Some(archive), Some(receipt)))
}

fn run_cuda_mc(
    system: &MolecularSystem,
    grid: &fd_cuda::GpuReceptorGrid,
    desc: &fd_cuda::LocalOptLigandDesc,
    heavy: &[usize],
    cfg: &fd_optim::mc_search::SearchConfig,
    cancel: Option<&AtomicBool>,
) -> Result<fd_optim::mc_search::McSearchResult, DockError> {
    let mut evaluations = 0usize;
    let mut device_error = None;
    let capacity = cfg.num_chains.min(32);
    let mut workspace =
        GpuLocalOptWorkspace::new(grid, desc, grid.profile().default_weights(), capacity).map_err(
            |error| DockError::SearchFailed {
                message: error.to_string(),
                total_evaluations: 0,
            },
        )?;
    let results = run_mc_search_mixed_batch(
        std::slice::from_ref(cfg),
        &[McTaskLayout {
            active_torsions: desc.joints.len(),
            heavy_atom_indices: heavy,
        }],
        cancel,
        |_, starts, budgets| {
            let mut by_budget = BTreeMap::<_, Vec<_>>::new();
            for (index, &budget) in budgets.iter().enumerate() {
                by_budget.entry(budget).or_default().push(index);
            }
            let mut outcomes = vec![None; starts.len()];
            for (budget, indices) in by_budget {
                for indices in indices.chunks(capacity) {
                    let batch: Vec<_> =
                        indices.iter().map(|&index| starts[index].clone()).collect();
                    let result = solve_cuda_batch(
                        &mut workspace,
                        grid,
                        system,
                        GridKernelMapping::ThreadPerPose,
                        &batch,
                        &cfg.local_opt,
                        budget,
                    )
                    .map_err(|error| {
                        device_error = Some(error);
                        SearchError::EvaluatorMismatch("CUDA local solver failed")
                    })?;
                    if result.results.len() != batch.len() {
                        return Err(SearchError::EvaluatorMismatch(
                            "CUDA local solver result count mismatch",
                        ));
                    }
                    for (&index, pose) in indices.iter().zip(result.results) {
                        evaluations = evaluations.saturating_add(pose.evaluations as usize);
                        outcomes[index] = Some(cuda_opt_outcome(pose, system));
                    }
                }
            }
            Ok(outcomes
                .into_iter()
                .map(|outcome| outcome.expect("each start was solved"))
                .collect())
        },
    )
    .map_err(|error| DockError::SearchFailed {
        message: device_error.unwrap_or_else(|| error.error.to_string()),
        total_evaluations: evaluations,
    })?;
    Ok(results.into_iter().next().expect("one task was searched"))
}
