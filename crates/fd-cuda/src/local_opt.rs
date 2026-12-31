//! Device batched local optimizers on `GpuReceptorGrid`: OPT-00 BFGS, OPT-01
//! L-BFGS, OPT-02 cautious L-BFGS and OPT-03 ADADELTA (see
//! [`CudaLocalOptimizerVariant`]). Each is a separate experiment; the BFGS
//! baseline remains the default of [`GpuLocalOptWorkspace::minimize_batch`].
//!
//! Operates in a fixed local chart `z = (delta_t, phi, eta)` around each pose's
//! base `(t0, Q0, theta0)`:
//! - `t = t0 + delta_t`
//! - `Q = Exp(phi) * Q0` (scalar-first unit quaternion, world-frame left update)
//! - `theta = theta0 + eta` (unwrapped during chart differences)
//! - `g_phi = J_left(phi)^T * g_omega`
//!
//! Enforces a rotation chart radius strictly below `pi`, positive curvature
//! safeguard `y^T s > 0`, non-finite / singular trial rejection preserving the
//! last accepted state, and explicit per-solve evaluation budgets and distinct
//! termination statuses.
//!
//! The scoring profile is taken from the grid. Ligand XS radii and flags must
//! equal that profile's table, so Vina and Vinardo terms cannot be mixed.

use crate::{
    CudaError, CudaScoringProfile, FdIntraPairU32, FdVec3F32, FdVinaWeightsF32, GpuReceptorGrid,
    PairBatchTiming,
};
use std::collections::BTreeSet;
use std::fmt;

/// Sentinel `type_id` indicating an atom without an XS pair site (e.g. H/HD).
pub const FD_NO_XS_TYPE: u32 = u32::MAX;

/// Prepared ligand atom in reference frame for device local optimization.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdLocalOptAtomF32 {
    pub ref_x: f32,
    pub ref_y: f32,
    pub ref_z: f32,
    pub radius: f32,
    /// XS type ID in `0..19`, or [`FD_NO_XS_TYPE`] for non-XS atoms (such as H/HD).
    pub type_id: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Scalar-first quaternion `(w, x, y, z)` in C layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdVec4F32 {
    pub w: f32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// Flattened parent-before-child torsion joint referencing `moving_atoms`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FdTorsionJointU32 {
    pub parent_atom: u32,
    pub child_atom: u32,
    pub moving_offset: u32,
    pub moving_len: u32,
}

/// Device local optimization parameters and pivot in C layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdLocalOptConfigF32 {
    pub pivot_x: f32,
    pub pivot_y: f32,
    pub pivot_z: f32,
    pub gradient_tolerance: f32,
    pub initial_step: f32,
    pub min_step: f32,
    pub armijo_c1: f32,
    pub backtrack_factor: f32,
    pub max_chart_rotation_rad: f32,
    pub max_iterations: u32,
    pub max_evaluations: u32,
    pub max_line_search_steps: u32,
    /// OPT-01/02 history size in `1..=7`. The cooperative OPT-01 ABI
    /// reserves bit 31 for a normalized first trial, not a larger ring.
    pub lbfgs_history: u32,
    /// [`CudaScoringProfile`] ID; must match the grid.
    pub profile_id: u32,
    pub cautious_eps: f32,
    pub curvature_c2: f32,
    /// OPT-02 upper bound on the expanded step.
    pub max_step: f32,
    pub adadelta_rho: f32,
    pub adadelta_eps: f32,
    pub adadelta_max_step_norm: f32,
}

/// Maximum L-BFGS history held per pose on the device.
pub const FD_LBFGS_MAX_HISTORY: u32 = 7;

/// Per-pose `f32` count of the auxiliary work buffer: the BFGS inverse Hessian
/// or the L-BFGS `s`/`y` ring with `rho` and `alpha`. Must equal the kernel's
/// `FD_LOCAL_OPT_AUX_STRIDE(dim)`.
pub(crate) fn local_opt_aux_stride(dim: usize) -> Option<usize> {
    let ring = 2usize
        .checked_mul(FD_LBFGS_MAX_HISTORY as usize)?
        .checked_mul(dim.checked_add(1)?)?;
    Some(dim.checked_mul(dim)?.max(ring))
}

/// `u32` length of the incident-pair CSR read by the standalone block
/// BFGS/L-BFGS entries: `num_atoms + 1` offsets and `2 * num_pairs` entries.
/// `None` if it cannot be indexed by `u32`, which also bounds every
/// `(pair_index << 1) | side` entry.
pub(crate) fn block_incident_len(num_atoms: usize, num_pairs: usize) -> Option<usize> {
    let len = num_pairs
        .checked_mul(2)?
        .checked_add(num_atoms.checked_add(1)?)?;
    u32::try_from(len).ok()?;
    Some(len)
}

/// Incident-pair CSR of one ligand. The first `num_atoms + 1` words are offsets
/// relative to the entry region that follows them. Each entry is
/// `(pair_index << 1) | side`, where side 0 is `atom_a` and 1 is `atom_b`.
/// Entries of one atom are in ascending pair order.
#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
fn build_block_incident(num_atoms: usize, pairs: &[FdIntraPairU32]) -> Result<Vec<u32>, CudaError> {
    let len = block_incident_len(num_atoms, pairs.len())
        .ok_or(CudaError::InvalidInput("incident pair CSR exceeds u32"))?;
    let mut csr = vec![0u32; len];
    let (offsets, entries) = csr.split_at_mut(num_atoms + 1);
    for pair in pairs {
        let (a, b) = (pair.atom_a as usize, pair.atom_b as usize);
        if a == b || a >= num_atoms || b >= num_atoms {
            return Err(CudaError::InvalidInput("intra pair atom out of range"));
        }
        offsets[a + 1] += 1;
        offsets[b + 1] += 1;
    }
    for atom in 0..num_atoms {
        offsets[atom + 1] += offsets[atom];
    }
    let mut next = offsets[..num_atoms].to_vec();
    for (index, pair) in pairs.iter().enumerate() {
        for (side, atom) in [pair.atom_a, pair.atom_b].into_iter().enumerate() {
            let slot = &mut next[atom as usize];
            entries[*slot as usize] = ((index as u32) << 1) | side as u32;
            *slot += 1;
        }
    }
    Ok(csr)
}

/// Upload the incident-pair CSR of `pairs` into an empty `slot`. The host pairs
/// are read back from the immutable device buffer, so the workspace keeps no
/// host copy. `slot` is filled only after a complete upload.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) fn reserve_block_incident(
    context: &std::sync::Arc<crate::CudaContext>,
    pairs: &crate::CudaBuffer<FdIntraPairU32>,
    num_atoms: usize,
    num_pairs: usize,
    slot: &mut Option<crate::CudaBuffer<u32>>,
) -> Result<(), CudaError> {
    if slot.is_some() {
        return Ok(());
    }
    let mut host = vec![FdIntraPairU32::default(); num_pairs];
    // Without pairs the device buffer holds one element that was never written.
    if !host.is_empty() {
        pairs.copy_to_slice(&mut host)?;
    }
    let csr = build_block_incident(num_atoms, &host)?;
    let buffer = crate::CudaBuffer::alloc(std::sync::Arc::clone(context), csr.len())?;
    buffer.copy_from_slice(&csr)?;
    *slot = Some(buffer);
    Ok(())
}

/// Per-pose summary returned from the local optimization kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FdLocalOptSummaryF32 {
    pub inter_energy: f32,
    pub intra_energy: f32,
    pub box_penalty: f32,
    pub total_energy: f32,
    pub gradient_norm: f32,
    pub max_box_violation: f32,
    pub iterations: u32,
    pub evaluations: u32,
    pub line_search_steps: u32,
    pub status: u32,
}

impl FdLocalOptSummaryF32 {
    pub(crate) fn with_pose(self, pose: LocalOptPoseF32) -> Result<LocalOptPoseResult, CudaError> {
        Ok(LocalOptPoseResult {
            pose,
            inter_energy: self.inter_energy,
            intra_energy: self.intra_energy,
            box_penalty: self.box_penalty,
            total_energy: self.total_energy,
            gradient_norm: self.gradient_norm,
            max_box_violation: self.max_box_violation,
            iterations: self.iterations,
            evaluations: self.evaluations,
            line_search_steps: self.line_search_steps,
            termination: LocalOptTermination::from_status(self.status)?,
        })
    }

    /// Check the shared BFGS output fields before accepting a device receipt.
    pub(crate) fn validate_bfgs(
        &self,
        options: LocalOptOptions,
    ) -> Result<LocalOptTermination, CudaError> {
        if ![
            self.inter_energy,
            self.intra_energy,
            self.box_penalty,
            self.total_energy,
            self.gradient_norm,
            self.max_box_violation,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(CudaError::InvalidInput("nonfinite BFGS local opt output"));
        }
        let search_bound =
            (u64::from(self.iterations) + 1) * u64::from(options.max_line_search_steps);
        if self.evaluations > options.max_evaluations
            || self.iterations > options.max_iterations
            || u64::from(self.line_search_steps) > search_bound
        {
            return Err(CudaError::InvalidInput(
                "BFGS local opt exceeded the per-pose budget",
            ));
        }
        let termination = LocalOptTermination::from_status(self.status)?;
        if termination == LocalOptTermination::BestStateNotConverged {
            return Err(CudaError::InvalidInput(
                "unexpected BFGS termination status",
            ));
        }
        Ok(termination)
    }
}

/// Termination reason for one device local minimization solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalOptTermination {
    GradientConverged,
    MaximumIterations,
    MaximumEvaluations,
    LineSearchFailed,
    NumericalFailure,
    /// OPT-03 only: the final iterate met the gradient tolerance, but the
    /// returned lowest-energy state does not.
    BestStateNotConverged,
}

impl LocalOptTermination {
    pub(crate) fn from_status(code: u32) -> Result<Self, CudaError> {
        match code {
            0 => Ok(Self::GradientConverged),
            1 => Ok(Self::MaximumIterations),
            2 => Ok(Self::MaximumEvaluations),
            3 => Ok(Self::LineSearchFailed),
            4 => Ok(Self::NumericalFailure),
            5 => Ok(Self::BestStateNotConverged),
            _ => Err(CudaError::InvalidInput(
                "unknown local opt termination status",
            )),
        }
    }
}

impl fmt::Display for LocalOptTermination {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::GradientConverged => "gradient-converged",
            Self::MaximumIterations => "maximum-iterations",
            Self::MaximumEvaluations => "maximum-evaluations",
            Self::LineSearchFailed => "line-search-failed",
            Self::NumericalFailure => "numerical-failure",
            Self::BestStateNotConverged => "best-state-not-converged",
        })
    }
}

/// Configuration for fixed-chart BFGS + Armijo backtracking on the GPU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalOptOptions {
    pub max_iterations: u32,
    pub max_evaluations: u32,
    pub max_line_search_steps: u32,
    pub gradient_tolerance: f32,
    pub initial_step: f32,
    pub min_step: f32,
    pub armijo_c1: f32,
    pub backtrack_factor: f32,
    pub max_chart_rotation_rad: f32,
}

impl Default for LocalOptOptions {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            max_evaluations: 4000,
            max_line_search_steps: 40,
            gradient_tolerance: 1e-4,
            initial_step: 1.0,
            min_step: 1e-10,
            armijo_c1: 1e-4,
            backtrack_factor: 0.5,
            max_chart_rotation_rad: 3.1,
        }
    }
}

impl LocalOptOptions {
    /// Validate optimization hyperparameters and chart limits before launch.
    pub fn validate(&self) -> Result<(), CudaError> {
        if self.max_evaluations == 0 {
            return Err(CudaError::InvalidInput("max_evaluations must be positive"));
        }
        if self.max_line_search_steps == 0 {
            return Err(CudaError::InvalidInput(
                "max_line_search_steps must be positive",
            ));
        }
        if !self.gradient_tolerance.is_finite() || self.gradient_tolerance <= 0.0 {
            return Err(CudaError::InvalidInput(
                "gradient_tolerance must be finite and positive",
            ));
        }
        if !self.initial_step.is_finite()
            || self.initial_step <= 0.0
            || !self.min_step.is_finite()
            || self.min_step <= 0.0
            || self.min_step > self.initial_step
        {
            return Err(CudaError::InvalidInput(
                "steps must be finite and 0 < min_step <= initial_step",
            ));
        }
        if !self.armijo_c1.is_finite() || self.armijo_c1 <= 0.0 || self.armijo_c1 >= 1.0 {
            return Err(CudaError::InvalidInput(
                "armijo_c1 must be finite and in (0, 1)",
            ));
        }
        if !self.backtrack_factor.is_finite()
            || self.backtrack_factor <= 0.0
            || self.backtrack_factor >= 1.0
        {
            return Err(CudaError::InvalidInput(
                "backtrack_factor must be finite and in (0, 1)",
            ));
        }
        if !self.max_chart_rotation_rad.is_finite()
            || self.max_chart_rotation_rad <= 0.0
            || self.max_chart_rotation_rad >= std::f32::consts::PI
        {
            return Err(CudaError::InvalidInput(
                "max_chart_rotation_rad must be finite and in (0, pi)",
            ));
        }
        Ok(())
    }
}

/// Device local optimizer. Variants differ only in their update rule and use
/// the same chart, objective, budgets and termination statuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaLocalOptimizerVariant {
    /// Dense inverse-Hessian BFGS with Armijo backtracking (baseline).
    Opt00Bfgs,
    /// L-BFGS (two-loop recursion, `lbfgs_history <= 7`) with Armijo backtracking.
    Opt01Lbfgs,
    /// Cautious L-BFGS with a weak-Wolfe bracketing search and the
    /// lowest-energy Armijo fallback of `fd-optim` OPT-02.
    Opt02CautiousLbfgs,
    /// ADADELTA with a step-norm cap, returning the best valid state.
    Opt03Adadelta,
}

impl CudaLocalOptimizerVariant {
    pub const ALL: [Self; 4] = [
        Self::Opt00Bfgs,
        Self::Opt01Lbfgs,
        Self::Opt02CautiousLbfgs,
        Self::Opt03Adadelta,
    ];

    /// PTX entry point implementing this variant.
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::Opt00Bfgs => "fd_vina_local_opt_bfgs_thread_f32",
            Self::Opt01Lbfgs => "fd_vina_local_opt_lbfgs_thread_f32",
            Self::Opt02CautiousLbfgs => "fd_vina_local_opt_cautious_lbfgs_thread_f32",
            Self::Opt03Adadelta => "fd_vina_local_opt_adadelta_thread_f32",
        }
    }
}

/// Variant-specific settings, kept apart from [`LocalOptOptions`] so existing
/// literal constructions stay valid. Only the selected variant's fields are
/// validated and used. OPT-03 uses no line-search options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalOptVariantParams {
    /// OPT-01/02 history size in `1..=7`.
    pub lbfgs_history: u32,
    /// OPT-02 cautious update threshold, finite and positive.
    pub cautious_eps: f32,
    /// OPT-02 weak-Wolfe constant in `(armijo_c1, 1)`.
    pub curvature_c2: f32,
    /// OPT-02 largest step, finite and `>= initial_step`.
    pub max_step: f32,
    /// OPT-03 decay in `(0, 1)`.
    pub adadelta_rho: f32,
    /// OPT-03 regularizer, finite and positive.
    pub adadelta_eps: f32,
    /// OPT-03 step-norm cap, finite and positive.
    pub adadelta_max_step_norm: f32,
}

impl Default for LocalOptVariantParams {
    /// `fd-optim` defaults, except the history (10 on the CPU) is capped at 7.
    fn default() -> Self {
        Self {
            lbfgs_history: FD_LBFGS_MAX_HISTORY,
            cautious_eps: 1e-6,
            curvature_c2: 0.9,
            max_step: 1e6,
            adadelta_rho: 0.95,
            adadelta_eps: 1e-6,
            adadelta_max_step_norm: 1.0,
        }
    }
}

/// Experimental fixed-chart solvers. Neither mode uses a Hessian or L-BFGS ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirstOrder {
    Fire,
    BarzilaiBorwein,
}

/// Private configuration bits are encoded only after host parameter validation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Opt01Trial {
    pub normalize_first: bool,
    pub rechart: bool,
}
impl Opt01Trial {
    pub(crate) fn flags(self) -> u32 {
        (u32::from(self.normalize_first) << 31) | (u32::from(self.rechart) << 29)
    }
}

impl LocalOptVariantParams {
    /// Validate the fields used by `variant` together with `options`.
    pub fn validate(
        &self,
        variant: CudaLocalOptimizerVariant,
        options: &LocalOptOptions,
    ) -> Result<(), CudaError> {
        use CudaLocalOptimizerVariant::*;
        // Bit 30 is reserved for an internal resident MC launch policy. No
        // public parameter, even an otherwise unused history, may set it.
        if self.lbfgs_history & (1 << 30) != 0 {
            return Err(CudaError::InvalidInput("reserved lbfgs_history flag"));
        }
        if matches!(variant, Opt01Lbfgs | Opt02CautiousLbfgs)
            && !(1..=FD_LBFGS_MAX_HISTORY).contains(&self.lbfgs_history)
        {
            return Err(CudaError::InvalidInput("lbfgs_history must be in 1..=7"));
        }
        if variant == Opt02CautiousLbfgs {
            if !self.cautious_eps.is_finite() || self.cautious_eps <= 0.0 {
                return Err(CudaError::InvalidInput(
                    "cautious_eps must be finite and positive",
                ));
            }
            if !self.curvature_c2.is_finite()
                || self.curvature_c2 <= options.armijo_c1
                || self.curvature_c2 >= 1.0
            {
                return Err(CudaError::InvalidInput(
                    "curvature_c2 must be between armijo_c1 and 1",
                ));
            }
            if !self.max_step.is_finite() || self.max_step < options.initial_step {
                return Err(CudaError::InvalidInput(
                    "max_step must be finite and at least initial_step",
                ));
            }
        }
        if variant == Opt03Adadelta {
            if !self.adadelta_rho.is_finite()
                || self.adadelta_rho <= 0.0
                || self.adadelta_rho >= 1.0
            {
                return Err(CudaError::InvalidInput(
                    "adadelta_rho must be finite and in (0, 1)",
                ));
            }
            if !self.adadelta_eps.is_finite()
                || self.adadelta_eps <= 0.0
                || !self.adadelta_max_step_norm.is_finite()
                || self.adadelta_max_step_norm <= 0.0
            {
                return Err(CudaError::InvalidInput(
                    "adadelta_eps and adadelta_max_step_norm must be finite and positive",
                ));
            }
        }
        Ok(())
    }
}

/// Reject XS atoms whose radius or flags differ from `profile`'s table.
pub(crate) fn validate_ligand_profile(
    ligand: &LocalOptLigandDesc,
    profile: CudaScoringProfile,
) -> Result<(), CudaError> {
    for atom in &ligand.atoms {
        if atom.type_id == FD_NO_XS_TYPE {
            continue;
        }
        if profile.xs_radius(atom.type_id) != Some(atom.radius)
            || CudaScoringProfile::xs_flags(atom.type_id) != Some(atom.flags)
        {
            return Err(CudaError::InvalidInput(
                "ligand XS radius or flags differ from the grid scoring profile",
            ));
        }
    }
    Ok(())
}

/// One directed torsion joint in parent-before-child traversal order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TorsionJointDesc {
    pub parent_atom: u32,
    pub child_atom: u32,
    pub moving_atoms: Vec<u32>,
}

/// Indices below this are tracked in bit masks during ligand validation.
const MASK_BITS: usize = u64::BITS as usize;

fn mask_bit(index: usize) -> Option<u64> {
    (index < MASK_BITS).then(|| 1u64 << index)
}

/// Atom index set: a bit mask for small indices and a sparse tree for the rest.
#[derive(Default, PartialEq)]
struct AtomSet {
    low: u64,
    high: BTreeSet<usize>,
}

impl AtomSet {
    /// Returns `false` if `index` was already present.
    fn insert(&mut self, index: usize) -> bool {
        match mask_bit(index) {
            Some(bit) => {
                let fresh = self.low & bit == 0;
                self.low |= bit;
                fresh
            }
            None => self.high.insert(index),
        }
    }

    fn contains(&self, index: usize) -> bool {
        match mask_bit(index) {
            Some(bit) => self.low & bit != 0,
            None => self.high.contains(&index),
        }
    }

    fn is_subset(&self, other: &Self) -> bool {
        self.low & !other.low == 0 && self.high.is_subset(&other.high)
    }

    fn is_disjoint(&self, other: &Self) -> bool {
        self.low & other.low == 0 && self.high.is_disjoint(&other.high)
    }
}

/// Prepared flexible ligand topology, reference coordinates, and intra pairs.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalOptLigandDesc {
    pub atoms: Vec<FdLocalOptAtomF32>,
    pub pivot_ref: [f32; 3],
    pub joints: Vec<TorsionJointDesc>,
    /// Unique unordered pairs `(atom_a, atom_b)` indexing `atoms` (both XS-active).
    pub intra_pairs: Vec<FdIntraPairU32>,
}

impl LocalOptLigandDesc {
    /// Validate atom templates, torsion tree lamination/order, and intra pairs.
    pub fn validate(&self) -> Result<(), CudaError> {
        let num_atoms = self.atoms.len();
        if num_atoms == 0 || u32::try_from(num_atoms).is_err() {
            return Err(CudaError::InvalidInput(
                "ligand must contain 1..=u32::MAX atoms",
            ));
        }
        if !self.pivot_ref.iter().all(|v| v.is_finite()) {
            return Err(CudaError::InvalidInput("pivot_ref must be finite"));
        }
        let mut active_sites = 0usize;
        for atom in &self.atoms {
            if ![atom.ref_x, atom.ref_y, atom.ref_z, atom.radius]
                .iter()
                .all(|v| v.is_finite())
                || atom._pad0 != 0
                || atom._pad1 != 0
            {
                return Err(CudaError::InvalidInput(
                    "ligand atom coordinates must be finite and padding zero",
                ));
            }
            if atom.type_id == FD_NO_XS_TYPE {
                if atom.radius != 0.0 || atom.flags != 0 {
                    return Err(CudaError::InvalidInput(
                        "non-XS ligand atoms must have zero radius and flags",
                    ));
                }
            } else if atom.type_id < 19 {
                if atom.radius <= 0.0 || atom.flags & !7 != 0 {
                    return Err(CudaError::InvalidInput(
                        "XS ligand atoms must have positive radius and valid flags",
                    ));
                }
                active_sites += 1;
            } else {
                return Err(CudaError::InvalidInput("unknown ligand atom XS type_id"));
            }
        }
        if active_sites == 0 {
            return Err(CudaError::InvalidInput(
                "ligand must have at least one XS-active atom",
            ));
        }

        let num_torsions = self.joints.len();
        if u32::try_from(num_torsions).is_err()
            || 6usize.checked_add(num_torsions).is_none()
            || u32::try_from(6 + num_torsions).is_err()
        {
            return Err(CudaError::InvalidInput("too many torsion joints"));
        }

        let mut total_moving = 0usize;
        let mut subtrees = Vec::with_capacity(num_torsions);
        for joint in &self.joints {
            let p = joint.parent_atom as usize;
            let c = joint.child_atom as usize;
            if p >= num_atoms || c >= num_atoms || p == c {
                return Err(CudaError::InvalidInput(
                    "torsion joint parent/child atom indices invalid",
                ));
            }
            let ap = &self.atoms[p];
            let ac = &self.atoms[c];
            let dx = f64::from(ac.ref_x) - f64::from(ap.ref_x);
            let dy = f64::from(ac.ref_y) - f64::from(ap.ref_y);
            let dz = f64::from(ac.ref_z) - f64::from(ap.ref_z);
            let axis_len = (dx * dx + dy * dy + dz * dz).sqrt();
            if !axis_len.is_finite() || axis_len <= 1e-6 {
                return Err(CudaError::InvalidInput("degenerate torsion axis"));
            }
            let mut set = AtomSet::default();
            for &m in &joint.moving_atoms {
                let idx = m as usize;
                if idx >= num_atoms || idx == p || !set.insert(idx) {
                    return Err(CudaError::InvalidInput(
                        "invalid moving atom index in torsion joint",
                    ));
                }
            }
            total_moving = total_moving
                .checked_add(joint.moving_atoms.len())
                .ok_or(CudaError::InvalidInput("moving atom index overflow"))?;
            set.insert(c);
            subtrees.push(set);
        }
        if u32::try_from(total_moving).is_err() {
            return Err(CudaError::InvalidInput("moving atom array exceeds u32"));
        }
        for i in 0..num_torsions {
            for j in i + 1..num_torsions {
                let a = &subtrees[i];
                let b = &subtrees[j];
                let pi = self.joints[i].parent_atom as usize;
                let ci = self.joints[i].child_atom as usize;
                let pj = self.joints[j].parent_atom as usize;
                let cj = self.joints[j].child_atom as usize;
                let nested = a.contains(pj) || a.contains(cj);
                let reverse = b.contains(pi) || b.contains(ci);
                if reverse
                    || (nested && (!a.contains(pj) || !a.contains(cj) || !b.is_subset(a) || a == b))
                    || (!nested && !a.is_disjoint(b))
                {
                    return Err(CudaError::InvalidInput(
                        "non-laminar or unordered torsion tree",
                    ));
                }
            }
        }

        if u32::try_from(self.intra_pairs.len()).is_err() {
            return Err(CudaError::InvalidInput("too many intra pairs"));
        }
        // Canonical `(low, high)` pairs: fixed rows while both fit, else sparse.
        let mut seen_rows = [0u64; MASK_BITS];
        let mut seen_sparse = BTreeSet::new();
        for pair in &self.intra_pairs {
            let a = pair.atom_a as usize;
            let b = pair.atom_b as usize;
            if a == b || a >= num_atoms || b >= num_atoms {
                return Err(CudaError::InvalidInput("intra pair atom out of range"));
            }
            if self.atoms[a].type_id == FD_NO_XS_TYPE || self.atoms[b].type_id == FD_NO_XS_TYPE {
                return Err(CudaError::InvalidInput(
                    "intra pairs may only reference XS-active atoms",
                ));
            }
            let (low, high) = (a.min(b), a.max(b));
            let fresh = match mask_bit(high) {
                Some(bit) => {
                    // `low < high < MASK_BITS`, so the row exists.
                    let fresh = seen_rows[low] & bit == 0;
                    seen_rows[low] |= bit;
                    fresh
                }
                None => seen_sparse.insert((low, high)),
            };
            if !fresh {
                return Err(CudaError::InvalidInput("duplicate intramolecular pair"));
            }
        }
        Ok(())
    }

    pub(crate) fn flatten_joints(&self) -> (Vec<FdTorsionJointU32>, Vec<u32>) {
        let total_moving: usize = self
            .joints
            .iter()
            .map(|joint| joint.moving_atoms.len())
            .sum();
        let mut joints = Vec::with_capacity(self.joints.len());
        let mut moving = Vec::with_capacity(total_moving);
        for joint in &self.joints {
            let offset = moving.len() as u32;
            let len = joint.moving_atoms.len() as u32;
            joints.push(FdTorsionJointU32 {
                parent_atom: joint.parent_atom,
                child_atom: joint.child_atom,
                moving_offset: offset,
                moving_len: len,
            });
            moving.extend_from_slice(&joint.moving_atoms);
        }
        (joints, moving)
    }
}

/// Host molecular pose for GPU local optimization (`translation`, `orientation`, `torsions`).
#[derive(Debug, Clone, PartialEq)]
pub struct LocalOptPoseF32 {
    pub translation: [f32; 3],
    /// Scalar-first unit quaternion `(w, x, y, z)`.
    pub orientation: [f32; 4],
    pub torsions: Vec<f32>,
}

/// Result of optimizing one pose on the GPU.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalOptPoseResult {
    pub pose: LocalOptPoseF32,
    pub inter_energy: f32,
    pub intra_energy: f32,
    pub box_penalty: f32,
    pub total_energy: f32,
    pub gradient_norm: f32,
    pub max_box_violation: f32,
    pub iterations: u32,
    pub evaluations: u32,
    pub line_search_steps: u32,
    pub termination: LocalOptTermination,
}

impl LocalOptPoseResult {
    /// Whether the solve reached the declared gradient tolerance.
    pub fn converged(&self) -> bool {
        self.termination == LocalOptTermination::GradientConverged
    }

    /// Whether the pose is valid and every XS-active atom lies within `tolerance` of the box.
    pub fn is_feasible(&self, tolerance: f32) -> bool {
        self.termination != LocalOptTermination::NumericalFailure
            && self.max_box_violation.is_finite()
            && tolerance.is_finite()
            && tolerance >= 0.0
            && self.max_box_violation <= tolerance
    }
}

/// Batched GPU local optimization outputs and timing breakdown. Upload, kernel,
/// and download intervals use events on the workspace stream. Total time is wall time.
#[derive(Debug, Clone)]
pub struct LocalOptBatchResult {
    pub results: Vec<LocalOptPoseResult>,
    pub timing: PairBatchTiming,
}

pub(crate) fn validate_weights(weights: FdVinaWeightsF32) -> Result<(), CudaError> {
    if ![
        weights.gauss1,
        weights.gauss2,
        weights.repulsion,
        weights.hydrophobic,
        weights.hydrogen_bond,
        weights.cutoff,
    ]
    .iter()
    .all(|v| v.is_finite())
        || weights.cutoff <= 0.0
    {
        return Err(CudaError::InvalidInput(
            "weights must be finite and cutoff positive",
        ));
    }
    Ok(())
}

pub(crate) fn validate_poses(
    poses: &[LocalOptPoseF32],
    num_torsions: usize,
    num_atoms: usize,
) -> Result<(), CudaError> {
    if poses.is_empty() || u32::try_from(poses.len()).is_err() {
        return Err(CudaError::InvalidInput("pose batch must be 1..=u32::MAX"));
    }
    let dim = 6usize
        .checked_add(num_torsions)
        .ok_or(CudaError::InvalidInput("dimension overflow"))?;
    let atom_work = poses
        .len()
        .checked_mul(num_atoms)
        .ok_or(CudaError::InvalidInput("atom workspace overflow"))?;
    let _ = u32::try_from(atom_work).map_err(|_| CudaError::InvalidInput("atom work > u32"))?;
    let _ = poses
        .len()
        .checked_mul(num_torsions)
        .ok_or(CudaError::InvalidInput("torsion buffer overflow"))?;
    let _ = poses
        .len()
        .checked_mul(8)
        .and_then(|n| n.checked_mul(dim))
        .ok_or(CudaError::InvalidInput("vector workspace overflow"))?;
    let _ = poses
        .len()
        .checked_mul(dim)
        .and_then(|n| n.checked_mul(dim))
        .ok_or(CudaError::InvalidInput("hessian workspace overflow"))?;

    for pose in poses {
        if !pose.translation.iter().all(|v| v.is_finite()) {
            return Err(CudaError::InvalidInput("pose translation must be finite"));
        }
        if !pose.orientation.iter().all(|v| v.is_finite()) {
            return Err(CudaError::InvalidInput("pose orientation must be finite"));
        }
        let qn = pose
            .orientation
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        if !qn.is_finite() || (qn - 1.0).abs() > 1e-3 {
            return Err(CudaError::InvalidInput(
                "pose orientation must be a unit quaternion",
            ));
        }
        if pose.torsions.len() != num_torsions || !pose.torsions.iter().all(|v| v.is_finite()) {
            return Err(CudaError::InvalidInput(
                "pose torsions must match joint count and be finite",
            ));
        }
    }
    Ok(())
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn device_config(
    pivot_ref: [f32; 3],
    profile: CudaScoringProfile,
    options: LocalOptOptions,
    params: LocalOptVariantParams,
) -> FdLocalOptConfigF32 {
    FdLocalOptConfigF32 {
        lbfgs_history: params.lbfgs_history,
        profile_id: profile as u32,
        cautious_eps: params.cautious_eps,
        curvature_c2: params.curvature_c2,
        max_step: params.max_step,
        adadelta_rho: params.adadelta_rho,
        adadelta_eps: params.adadelta_eps,
        adadelta_max_step_norm: params.adadelta_max_step_norm,
        ..chart_config(pivot_ref, options)
    }
}

pub(crate) fn chart_config(pivot_ref: [f32; 3], options: LocalOptOptions) -> FdLocalOptConfigF32 {
    FdLocalOptConfigF32 {
        pivot_x: pivot_ref[0],
        pivot_y: pivot_ref[1],
        pivot_z: pivot_ref[2],
        gradient_tolerance: options.gradient_tolerance,
        initial_step: options.initial_step,
        min_step: options.min_step,
        armijo_c1: options.armijo_c1,
        backtrack_factor: options.backtrack_factor,
        max_chart_rotation_rad: options.max_chart_rotation_rad,
        max_iterations: options.max_iterations,
        max_evaluations: options.max_evaluations,
        max_line_search_steps: options.max_line_search_steps,
        ..Default::default()
    }
}

/// Reusable GPU device workspace for batched local optimization of one prepared
/// ligand against a [`GpuReceptorGrid`].
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub struct GpuLocalOptWorkspace {
    context: std::sync::Arc<crate::CudaContext>,
    cuda: Option<LocalOptCudaResources>,
    profile: CudaScoringProfile,
    weights_host: FdVinaWeightsF32,
    pivot_ref: [f32; 3],
    num_atoms: u32,
    num_torsions: u32,
    num_pairs: u32,
    total_moving: usize,
    max_batch_size: usize,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) struct LocalOptCudaResources {
    /// Indexed like [`CudaLocalOptimizerVariant::ALL`].
    functions: [crate::CudaFunction; 4],
    /// Cooperative warp kernels (`opt00`, `opt01`).
    warp_functions: [crate::CudaFunction; 3],
    block_functions: [crate::CudaFunction; 2],
    pub(crate) stream: crate::CudaStream,
    upload_begin: crate::CudaEvent,
    begin: crate::CudaEvent,
    end: crate::CudaEvent,
    download_end: crate::CudaEvent,
    pub(crate) atoms: crate::CudaBuffer<FdLocalOptAtomF32>,
    pub(crate) joints: crate::CudaBuffer<FdTorsionJointU32>,
    pub(crate) moving_atoms: crate::CudaBuffer<u32>,
    pub(crate) pairs: crate::CudaBuffer<FdIntraPairU32>,
    /// Incident-pair CSR, bound only to the block entries. Uploaded once, on
    /// the first block use of this workspace.
    block_incident: Option<crate::CudaBuffer<u32>>,
    pub(crate) weights: crate::CudaBuffer<FdVinaWeightsF32>,
    config: crate::CudaBuffer<FdLocalOptConfigF32>,
    pub(crate) in_trans: crate::CudaBuffer<FdVec3F32>,
    pub(crate) in_quat: crate::CudaBuffer<FdVec4F32>,
    pub(crate) in_torsions: crate::CudaBuffer<f32>,
    pub(crate) out_trans: crate::CudaBuffer<FdVec3F32>,
    pub(crate) out_quat: crate::CudaBuffer<FdVec4F32>,
    pub(crate) out_torsions: crate::CudaBuffer<f32>,
    pub(crate) out_summary: crate::CudaBuffer<FdLocalOptSummaryF32>,
    pub(crate) work_coords: crate::CudaBuffer<FdVec3F32>,
    work_atom_grads: crate::CudaBuffer<FdVec3F32>,
    work_vecs: crate::CudaBuffer<f32>,
    work_hessian: crate::CudaBuffer<f32>,
    pinned_config: crate::CudaHostPinned<FdLocalOptConfigF32>,
    pinned_in_trans: crate::CudaHostPinned<FdVec3F32>,
    pinned_in_quat: crate::CudaHostPinned<FdVec4F32>,
    pinned_in_torsions: crate::CudaHostPinned<f32>,
    pinned_out_trans: crate::CudaHostPinned<FdVec3F32>,
    pinned_out_quat: crate::CudaHostPinned<FdVec4F32>,
    pinned_out_torsions: crate::CudaHostPinned<f32>,
    pinned_out_summary: crate::CudaHostPinned<FdLocalOptSummaryF32>,
    grid_in_flight: Option<crate::grid::GpuGridBufferLease>,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
struct LocalOptInFlight<'a> {
    stream: &'a crate::CudaStream,
    pending: &'a mut Option<crate::grid::GpuGridBufferLease>,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl LocalOptInFlight<'_> {
    fn complete(self) {
        *self.pending = None;
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl Drop for LocalOptInFlight<'_> {
    fn drop(&mut self) {
        if self.pending.is_some() && self.stream.drain() {
            *self.pending = None;
        }
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl Drop for GpuLocalOptWorkspace {
    fn drop(&mut self) {
        if let Some(cuda) = self.cuda.as_ref() {
            // The driver retires allocations that are still busy if this wait fails.
            cuda.stream.drain();
        }
    }
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
pub struct GpuLocalOptWorkspace {
    _private: (),
}

impl GpuLocalOptWorkspace {
    /// Exact device bytes allocated by [`Self::new`] for the given ligand
    /// dimensions (grid and module excluded). `None` on arithmetic overflow.
    pub fn estimate_workspace_device_bytes(
        max_batch_size: usize,
        num_atoms: usize,
        num_torsions: usize,
        total_moving_atoms: usize,
        num_intra_pairs: usize,
    ) -> Option<u64> {
        use std::mem::size_of;
        let u = |n: usize| u64::try_from(n).ok();
        let batch = u(max_batch_size)?;
        let atoms = u(num_atoms)?;
        let tors = u(num_torsions)?;
        let dim = 6u64.checked_add(tors)?;
        let stride = u(local_opt_aux_stride(usize::try_from(dim).ok()?)?)?;
        let atom_work = batch.checked_mul(atoms)?;
        let tor_work = batch.checked_mul(tors)?.max(1);
        let sz = |n: u64, elem: usize| n.checked_mul(u(elem)?);
        let parts = [
            sz(atoms, size_of::<FdLocalOptAtomF32>())?,
            sz(tors.max(1), size_of::<FdTorsionJointU32>())?,
            sz(u(total_moving_atoms)?.max(1), size_of::<u32>())?,
            sz(u(num_intra_pairs)?.max(1), size_of::<FdIntraPairU32>())?,
            size_of::<FdVinaWeightsF32>() as u64,
            size_of::<FdLocalOptConfigF32>() as u64,
            sz(batch, size_of::<FdVec3F32>())?,
            sz(batch, size_of::<FdVec4F32>())?,
            sz(tor_work, size_of::<f32>())?,
            sz(batch, size_of::<FdVec3F32>())?,
            sz(batch, size_of::<FdVec4F32>())?,
            sz(tor_work, size_of::<f32>())?,
            sz(batch, size_of::<FdLocalOptSummaryF32>())?,
            sz(atom_work, size_of::<FdVec3F32>())?,
            sz(atom_work, size_of::<FdVec3F32>())?,
            sz(batch.checked_mul(8)?.checked_mul(dim)?, size_of::<f32>())?,
            sz(stride.checked_mul(batch)?, size_of::<f32>())?,
        ];
        parts.iter().try_fold(0u64, |a, &b| a.checked_add(b))
    }

    /// [`Self::estimate_workspace_device_bytes`] plus the incident-pair CSR that
    /// [`Self::reserve_block_index`] allocates for block-per-pose mapping.
    pub fn estimate_block_workspace_device_bytes(
        max_batch_size: usize,
        num_atoms: usize,
        num_torsions: usize,
        total_moving_atoms: usize,
        num_intra_pairs: usize,
    ) -> Option<u64> {
        let index = u64::try_from(block_incident_len(num_atoms, num_intra_pairs)?)
            .ok()?
            .checked_mul(std::mem::size_of::<u32>() as u64)?;
        Self::estimate_workspace_device_bytes(
            max_batch_size,
            num_atoms,
            num_torsions,
            total_moving_atoms,
            num_intra_pairs,
        )?
        .checked_add(index)
    }

    /// Upload the incident-pair index read by block-per-pose mapping. The first
    /// block minimization does this itself; call it earlier to surface the
    /// allocation with workspace creation. Repeated calls do nothing, and the
    /// call can be retried after a failure.
    pub fn reserve_block_index(&mut self) -> Result<(), CudaError> {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            let cuda = self.cuda.as_mut().expect("workspace owns CUDA resources");
            reserve_block_incident(
                &self.context,
                &cuda.pairs,
                self.num_atoms as usize,
                self.num_pairs as usize,
                &mut cuda.block_incident,
            )
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            Err(CudaError::DriverLibraryUnavailable)
        }
    }

    /// Allocate reusable device workspace and pinned staging, and upload static
    /// ligand buffers.
    /// The scoring profile is taken from `grid`; ligand XS radii and flags must
    /// match it, and `weights` must equal the grid's build weights when known.
    pub fn new(
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        max_batch_size: usize,
    ) -> Result<Self, CudaError> {
        ligand.validate()?;
        validate_weights(weights)?;
        validate_ligand_profile(ligand, grid.profile())?;
        if max_batch_size == 0 || u32::try_from(max_batch_size).is_err() {
            return Err(CudaError::InvalidInput(
                "max_batch_size must be in 1..=u32::MAX",
            ));
        }
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            Self::allocate_on_device(grid, ligand, weights, max_batch_size)
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            let _ = grid;
            Err(CudaError::DriverLibraryUnavailable)
        }
    }

    /// Alias for [`Self::new`].
    pub fn new_rust(
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        max_batch_size: usize,
    ) -> Result<Self, CudaError> {
        Self::new(grid, ligand, weights, max_batch_size)
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn allocate_on_device(
        grid: &GpuReceptorGrid,
        ligand: &LocalOptLigandDesc,
        weights: FdVinaWeightsF32,
        max_batch_size: usize,
    ) -> Result<Self, CudaError> {
        use std::sync::Arc;
        let profile = grid.profile();
        if grid.build_weights().is_some_and(|w| w != weights) {
            return Err(CudaError::InvalidInput(
                "local opt weights differ from the weights the grid was built with",
            ));
        }
        let num_atoms = ligand.atoms.len();
        let num_torsions = ligand.joints.len();
        let dim = 6usize
            .checked_add(num_torsions)
            .ok_or(CudaError::InvalidInput("dimension overflow"))?;
        let atom_work = max_batch_size
            .checked_mul(num_atoms)
            .ok_or(CudaError::InvalidInput("atom workspace overflow"))?;
        let _ = u32::try_from(atom_work)
            .map_err(|_| CudaError::InvalidInput("atom workspace > u32"))?;
        let tor_work = max_batch_size
            .checked_mul(num_torsions)
            .ok_or(CudaError::InvalidInput("torsion buffer overflow"))?;
        let vec_work = max_batch_size
            .checked_mul(8)
            .and_then(|n| n.checked_mul(dim))
            .ok_or(CudaError::InvalidInput("vector workspace overflow"))?;
        let hess_work = local_opt_aux_stride(dim)
            .and_then(|n| n.checked_mul(max_batch_size))
            .ok_or(CudaError::InvalidInput("hessian workspace overflow"))?;

        let context = Arc::clone(grid.context());
        let stream = crate::CudaStream::create(Arc::clone(&context))?;
        let functions = [
            context.function(CudaLocalOptimizerVariant::ALL[0].kernel_name())?,
            context.function(CudaLocalOptimizerVariant::ALL[1].kernel_name())?,
            context.function(CudaLocalOptimizerVariant::ALL[2].kernel_name())?,
            context.function(CudaLocalOptimizerVariant::ALL[3].kernel_name())?,
        ];
        let block_functions = [
            context.function(crate::CudaFunction::BLOCK_BFGS_ENTRY)?,
            context.function(crate::CudaFunction::BLOCK_LBFGS_ENTRY)?,
        ];
        let warp_functions = [
            context.function("fd_vina_local_opt_bfgs_warp_f32")?,
            context.function("fd_vina_local_opt_lbfgs_warp_f32")?,
            context.function("fd_vina_first_order_warp_f32")?,
        ];
        let (flat_joints, flat_moving) = ligand.flatten_joints();
        let total_moving = flat_moving.len();

        let atoms_buf = crate::CudaBuffer::alloc(Arc::clone(&context), num_atoms)?;
        let joints_buf = crate::CudaBuffer::alloc(Arc::clone(&context), flat_joints.len().max(1))?;
        let moving_buf = crate::CudaBuffer::alloc(Arc::clone(&context), total_moving.max(1))?;
        let pairs_buf =
            crate::CudaBuffer::alloc(Arc::clone(&context), ligand.intra_pairs.len().max(1))?;
        let weights_buf = crate::CudaBuffer::alloc(Arc::clone(&context), 1)?;
        let config_buf = crate::CudaBuffer::alloc(Arc::clone(&context), 1)?;

        atoms_buf.copy_from_slice(&ligand.atoms)?;
        if !flat_joints.is_empty() {
            joints_buf.copy_from_slice(&flat_joints)?;
        }
        if !flat_moving.is_empty() {
            moving_buf.copy_from_slice(&flat_moving)?;
        }
        if !ligand.intra_pairs.is_empty() {
            pairs_buf.copy_from_slice(&ligand.intra_pairs)?;
        }
        weights_buf.copy_from_slice(&[weights])?;

        let in_trans = crate::CudaBuffer::alloc(Arc::clone(&context), max_batch_size)?;
        let in_quat = crate::CudaBuffer::alloc(Arc::clone(&context), max_batch_size)?;
        let in_torsions = crate::CudaBuffer::alloc(Arc::clone(&context), tor_work.max(1))?;
        let out_trans = crate::CudaBuffer::alloc(Arc::clone(&context), max_batch_size)?;
        let out_quat = crate::CudaBuffer::alloc(Arc::clone(&context), max_batch_size)?;
        let out_torsions = crate::CudaBuffer::alloc(Arc::clone(&context), tor_work.max(1))?;
        let out_summary = crate::CudaBuffer::alloc(Arc::clone(&context), max_batch_size)?;
        let work_coords = crate::CudaBuffer::alloc(Arc::clone(&context), atom_work)?;
        let work_atom_grads = crate::CudaBuffer::alloc(Arc::clone(&context), atom_work)?;
        let work_vecs = crate::CudaBuffer::alloc(Arc::clone(&context), vec_work)?;
        let work_hessian = crate::CudaBuffer::alloc(Arc::clone(&context), hess_work)?;

        let cuda = LocalOptCudaResources {
            functions,
            warp_functions,
            block_functions,
            stream,
            begin: crate::CudaEvent::create(Arc::clone(&context))?,
            upload_begin: crate::CudaEvent::create(Arc::clone(&context))?,
            end: crate::CudaEvent::create(Arc::clone(&context))?,
            download_end: crate::CudaEvent::create(Arc::clone(&context))?,
            atoms: atoms_buf,
            joints: joints_buf,
            moving_atoms: moving_buf,
            pairs: pairs_buf,
            block_incident: None,
            weights: weights_buf,
            config: config_buf,
            in_trans,
            in_quat,
            in_torsions,
            out_trans,
            out_quat,
            out_torsions,
            out_summary,
            work_coords,
            work_atom_grads,
            work_vecs,
            work_hessian,
            pinned_config: crate::CudaHostPinned::alloc_zeroed(Arc::clone(&context), 1)?,
            pinned_in_trans: crate::CudaHostPinned::alloc_zeroed(
                Arc::clone(&context),
                max_batch_size,
            )?,
            pinned_in_quat: crate::CudaHostPinned::alloc_zeroed(
                Arc::clone(&context),
                max_batch_size,
            )?,
            pinned_in_torsions: crate::CudaHostPinned::alloc_zeroed(
                Arc::clone(&context),
                tor_work.max(1),
            )?,
            pinned_out_trans: crate::CudaHostPinned::alloc_zeroed(
                Arc::clone(&context),
                max_batch_size,
            )?,
            pinned_out_quat: crate::CudaHostPinned::alloc_zeroed(
                Arc::clone(&context),
                max_batch_size,
            )?,
            pinned_out_torsions: crate::CudaHostPinned::alloc_zeroed(
                Arc::clone(&context),
                tor_work.max(1),
            )?,
            pinned_out_summary: crate::CudaHostPinned::alloc_zeroed(
                Arc::clone(&context),
                max_batch_size,
            )?,
            grid_in_flight: None,
        };
        Ok(Self {
            context,
            cuda: Some(cuda),
            profile,
            weights_host: weights,
            pivot_ref: ligand.pivot_ref,
            num_atoms: num_atoms as u32,
            num_torsions: num_torsions as u32,
            num_pairs: ligand.intra_pairs.len() as u32,
            total_moving,
            max_batch_size,
        })
    }

    /// Maximum poses supported per [`Self::minimize_batch`] call.
    pub fn max_batch_size(&self) -> usize {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            self.max_batch_size
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            0
        }
    }

    /// Initialize OPT-00 parameters once before a resident population run.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub(crate) fn prepare_population(
        &self,
        grid: &GpuReceptorGrid,
        options: LocalOptOptions,
        starts: &[LocalOptPoseF32],
    ) -> Result<&LocalOptCudaResources, CudaError> {
        let params = LocalOptVariantParams::default();
        options.validate()?;
        params.validate(CudaLocalOptimizerVariant::Opt00Bfgs, &options)?;
        if !std::sync::Arc::ptr_eq(&self.context, grid.context())
            || self.profile != grid.profile()
            || grid
                .build_weights()
                .is_some_and(|weights| weights != self.weights_host)
            || starts.len() > self.max_batch_size
        {
            return Err(CudaError::InvalidInput(
                "incompatible resident population workspace",
            ));
        }
        validate_poses(starts, self.num_torsions as usize, self.num_atoms as usize)?;
        self.context.ensure_submissions()?;
        let cuda = self.cuda.as_ref().expect("workspace owns CUDA resources");
        if cuda.grid_in_flight.is_some() {
            return Err(CudaError::InvalidInput("local opt workspace is poisoned"));
        }
        cuda.config.copy_from_slice(&[device_config(
            self.pivot_ref,
            self.profile,
            options,
            params,
        )])?;
        Ok(cuda)
    }

    /// Enqueue the capped solver on the workspace's stream. The checked
    /// launch retains the module, grid, caps and solver buffers until completion.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub(crate) fn enqueue_population_solve(
        &self,
        function: &crate::CudaFunction,
        grid: &GpuReceptorGrid,
        rows: u32,
        caps: &crate::CudaBuffer<u32>,
    ) -> Result<(), CudaError> {
        if rows == 0 || rows as usize > self.max_batch_size {
            return Err(CudaError::InvalidInput(
                "invalid resident population row count",
            ));
        }
        let cuda = self.cuda.as_ref().expect("workspace owns CUDA resources");
        function.launch_local_opt(
            &cuda.stream,
            grid.values(),
            grid.header(),
            &cuda.atoms,
            &cuda.joints,
            &cuda.moving_atoms,
            &cuda.pairs,
            &cuda.weights,
            &cuda.config,
            &cuda.in_trans,
            &cuda.in_quat,
            &cuda.in_torsions,
            &cuda.out_trans,
            &cuda.out_quat,
            &cuda.out_torsions,
            &cuda.out_summary,
            &cuda.work_coords,
            &cuda.work_atom_grads,
            &cuda.work_vecs,
            &cuda.work_hessian,
            self.num_atoms,
            self.num_torsions,
            self.num_pairs,
            rows,
            self.total_moving,
            crate::GridKernelMapping::ThreadPerPose,
            Some(caps),
            None,
        )
    }

    /// Minimize a batch of starting poses against `grid` with OPT-00 BFGS,
    /// reusing device buffers, pinned staging and timing events.
    pub fn minimize_batch(
        &mut self,
        grid: &GpuReceptorGrid,
        poses: &[LocalOptPoseF32],
        options: LocalOptOptions,
    ) -> Result<LocalOptBatchResult, CudaError> {
        self.minimize_batch_with_variant(
            grid,
            CudaLocalOptimizerVariant::Opt00Bfgs,
            poses,
            options,
            LocalOptVariantParams::default(),
        )
    }

    /// Minimize a batch with an explicit optimizer variant. The intramolecular
    /// profile is the grid's and must be the one this workspace was created for.
    pub fn minimize_batch_with_variant(
        &mut self,
        grid: &GpuReceptorGrid,
        variant: CudaLocalOptimizerVariant,
        poses: &[LocalOptPoseF32],
        options: LocalOptOptions,
        params: LocalOptVariantParams,
    ) -> Result<LocalOptBatchResult, CudaError> {
        self.minimize_batch_with_variant_and_mapping(
            grid,
            variant,
            crate::GridKernelMapping::ThreadPerPose,
            poses,
            options,
            params,
        )
    }

    /// Minimize a batch with an explicit optimizer variant and execution mapping
    /// (`ThreadPerPose` vs cooperative `WarpPerPose`).
    pub fn minimize_batch_with_variant_and_mapping(
        &mut self,
        grid: &GpuReceptorGrid,
        variant: CudaLocalOptimizerVariant,
        mapping: crate::GridKernelMapping,
        poses: &[LocalOptPoseF32],
        options: LocalOptOptions,
        params: LocalOptVariantParams,
    ) -> Result<LocalOptBatchResult, CudaError> {
        self.minimize_impl(
            grid,
            variant,
            mapping,
            poses,
            options,
            params,
            Opt01Trial::default(),
            None,
        )
    }

    /// Warp-only first-order optimization, optionally in a fixed RMS-displacement
    /// metric. Returns the lowest evaluated iterate with its own unscaled norm.
    pub fn minimize_first_order(
        &mut self,
        grid: &GpuReceptorGrid,
        poses: &[LocalOptPoseF32],
        options: LocalOptOptions,
        method: FirstOrder,
        scaled: bool,
    ) -> Result<LocalOptBatchResult, CudaError> {
        self.minimize_impl(
            grid,
            CudaLocalOptimizerVariant::Opt00Bfgs,
            crate::GridKernelMapping::WarpPerPose,
            poses,
            options,
            Default::default(),
            Default::default(),
            Some((method, scaled)),
        )
    }

    /// Research control for warp OPT-01. Cap the first proposed chart
    /// displacement at initial_step (subject to min_step). Not full RILC.
    pub fn minimize_opt01_normalized_first_trial(
        &mut self,
        grid: &GpuReceptorGrid,
        poses: &[LocalOptPoseF32],
        options: LocalOptOptions,
        params: LocalOptVariantParams,
    ) -> Result<LocalOptBatchResult, CudaError> {
        self.minimize_opt01_trial(
            grid,
            poses,
            options,
            params,
            Opt01Trial {
                normalize_first: true,
                rechart: false,
            },
        )
    }

    /// Research controls on the warp-only L-BFGS path, with the original budget.
    pub fn minimize_opt01_trial(
        &mut self,
        grid: &GpuReceptorGrid,
        poses: &[LocalOptPoseF32],
        options: LocalOptOptions,
        params: LocalOptVariantParams,
        trial: Opt01Trial,
    ) -> Result<LocalOptBatchResult, CudaError> {
        self.minimize_impl(
            grid,
            CudaLocalOptimizerVariant::Opt01Lbfgs,
            crate::GridKernelMapping::WarpPerPose,
            poses,
            options,
            params,
            trial,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn minimize_impl(
        &mut self,
        grid: &GpuReceptorGrid,
        variant: CudaLocalOptimizerVariant,
        mapping: crate::GridKernelMapping,
        poses: &[LocalOptPoseF32],
        options: LocalOptOptions,
        params: LocalOptVariantParams,
        trial: Opt01Trial,
        first_order: Option<(FirstOrder, bool)>,
    ) -> Result<LocalOptBatchResult, CudaError> {
        if first_order.is_some()
            && (mapping != crate::GridKernelMapping::WarpPerPose || trial.flags() != 0)
        {
            return Err(CudaError::InvalidInput(
                "first-order controls require a separate warp launch",
            ));
        }
        if trial.flags() != 0
            && (variant != CudaLocalOptimizerVariant::Opt01Lbfgs
                || mapping != crate::GridKernelMapping::WarpPerPose)
        {
            return Err(CudaError::InvalidInput("trial flags require warp OPT-01"));
        }
        options.validate()?;
        params.validate(variant, &options)?;
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            use std::{sync::Arc, time::Instant};
            if grid.profile() != self.profile {
                return Err(CudaError::InvalidInput(
                    "grid scoring profile differs from the workspace profile",
                ));
            }
            if grid.build_weights().is_some_and(|w| w != self.weights_host) {
                return Err(CudaError::InvalidInput(
                    "local opt weights differ from the weights the grid was built with",
                ));
            }
            if poses.len() > self.max_batch_size {
                return Err(CudaError::InvalidInput(
                    "pose batch exceeds workspace max_batch_size",
                ));
            }
            if !Arc::ptr_eq(&self.context, grid.context()) {
                return Err(CudaError::InvalidInput(
                    "grid belongs to a different CUDA context than workspace",
                ));
            }
            let nt = self.num_torsions as usize;
            validate_poses(poses, nt, self.num_atoms as usize)?;
            self.context.ensure_submissions()?;
            let cuda = self.cuda.as_mut().expect("workspace owns CUDA resources");
            if cuda.grid_in_flight.is_some() {
                return Err(CudaError::InvalidInput(
                    "local opt workspace is poisoned after a failed stream synchronization",
                ));
            }
            let start = Instant::now();
            let function = match mapping {
                crate::GridKernelMapping::ThreadPerPose => &cuda.functions[variant as usize],
                crate::GridKernelMapping::BlockPerPose => match variant {
                    CudaLocalOptimizerVariant::Opt00Bfgs => &cuda.block_functions[0],
                    CudaLocalOptimizerVariant::Opt01Lbfgs => &cuda.block_functions[1],
                    _ => {
                        return Err(CudaError::InvalidInput(
                            "block-per-pose mapping requires opt00 or opt01",
                        ))
                    }
                },
                crate::GridKernelMapping::WarpPerPose if first_order.is_some() => {
                    &cuda.warp_functions[2]
                }
                crate::GridKernelMapping::WarpPerPose => match variant {
                    CudaLocalOptimizerVariant::Opt00Bfgs => &cuda.warp_functions[0],
                    CudaLocalOptimizerVariant::Opt01Lbfgs => &cuda.warp_functions[1],
                    _ => {
                        return Err(CudaError::InvalidInput(
                            "warp-per-pose mapping is only supported for OPT-00 BFGS and OPT-01 L-BFGS",
                        ));
                    }
                },
            };
            let block_incident = if mapping == crate::GridKernelMapping::BlockPerPose {
                reserve_block_incident(
                    &self.context,
                    &cuda.pairs,
                    self.num_atoms as usize,
                    self.num_pairs as usize,
                    &mut cuda.block_incident,
                )?;
                cuda.block_incident.as_ref()
            } else {
                None
            };

            let n = poses.len();
            let tor_len = n * nt;
            let host_in_trans = &mut cuda.pinned_in_trans.as_mut_slice()?[..n];
            let host_in_quat = &mut cuda.pinned_in_quat.as_mut_slice()?[..n];
            let host_in_torsions = &mut cuda.pinned_in_torsions.as_mut_slice()?[..tor_len];
            for (i, pose) in poses.iter().enumerate() {
                let [x, y, z] = pose.translation;
                host_in_trans[i] = FdVec3F32 { x, y, z, _pad: 0.0 };
                let [w, x, y, z] = pose.orientation;
                host_in_quat[i] = FdVec4F32 { w, x, y, z };
                host_in_torsions[i * nt..(i + 1) * nt].copy_from_slice(&pose.torsions);
            }
            let mut config = device_config(self.pivot_ref, self.profile, options, params);
            if let Some((method, scaled)) = first_order {
                config.lbfgs_history =
                    u32::from(method == FirstOrder::BarzilaiBorwein) | (u32::from(scaled) << 1);
            } else {
                config.lbfgs_history |= trial.flags();
            }
            cuda.pinned_config.as_mut_slice()?[0] = config;

            // Arm before the first enqueue. A driver error can follow earlier
            // successful enqueues. The grid must remain alive even if the caller
            // drops it after an unsuccessful wait.
            cuda.grid_in_flight = Some(grid.buffer_lease());
            let pending = LocalOptInFlight {
                stream: &cuda.stream,
                pending: &mut cuda.grid_in_flight,
            };
            cuda.upload_begin.record(&cuda.stream)?;
            cuda.config
                .copy_from_pinned_async(&cuda.pinned_config, 1, &cuda.stream)?;
            cuda.in_trans
                .copy_from_pinned_async(&cuda.pinned_in_trans, n, &cuda.stream)?;
            cuda.in_quat
                .copy_from_pinned_async(&cuda.pinned_in_quat, n, &cuda.stream)?;
            cuda.in_torsions.copy_from_pinned_async(
                &cuda.pinned_in_torsions,
                tor_len,
                &cuda.stream,
            )?;

            cuda.begin.record(&cuda.stream)?;
            function.launch_local_opt(
                &cuda.stream,
                grid.values(),
                grid.header(),
                &cuda.atoms,
                &cuda.joints,
                &cuda.moving_atoms,
                &cuda.pairs,
                &cuda.weights,
                &cuda.config,
                &cuda.in_trans,
                &cuda.in_quat,
                &cuda.in_torsions,
                &cuda.out_trans,
                &cuda.out_quat,
                &cuda.out_torsions,
                &cuda.out_summary,
                &cuda.work_coords,
                &cuda.work_atom_grads,
                &cuda.work_vecs,
                &cuda.work_hessian,
                self.num_atoms,
                self.num_torsions,
                self.num_pairs,
                n as u32,
                self.total_moving,
                mapping,
                None,
                block_incident,
            )?;
            cuda.end.record(&cuda.stream)?;

            cuda.out_trans
                .copy_to_pinned_async(&mut cuda.pinned_out_trans, n, &cuda.stream)?;
            cuda.out_quat
                .copy_to_pinned_async(&mut cuda.pinned_out_quat, n, &cuda.stream)?;
            cuda.out_torsions.copy_to_pinned_async(
                &mut cuda.pinned_out_torsions,
                tor_len,
                &cuda.stream,
            )?;
            cuda.out_summary
                .copy_to_pinned_async(&mut cuda.pinned_out_summary, n, &cuda.stream)?;
            cuda.download_end.record(&cuda.stream)?;
            cuda.stream.synchronize()?;
            pending.complete();
            let htod_ms = f64::from(cuda.upload_begin.elapsed_ms(&cuda.begin)?);
            let kernel_ms = f64::from(cuda.begin.elapsed_ms(&cuda.end)?);
            let dtoh_ms = f64::from(cuda.end.elapsed_ms(&cuda.download_end)?);

            let host_out_trans = &cuda.pinned_out_trans.as_slice()?[..n];
            let host_out_quat = &cuda.pinned_out_quat.as_slice()?[..n];
            let host_out_torsions = &cuda.pinned_out_torsions.as_slice()?[..tor_len];
            let host_out_summary = &cuda.pinned_out_summary.as_slice()?[..n];

            let mut results = Vec::with_capacity(n);
            for i in 0..n {
                let s = host_out_summary[i];
                let t = host_out_trans[i];
                let q = host_out_quat[i];
                let tor = &host_out_torsions[i * nt..(i + 1) * nt];
                if ![
                    s.inter_energy,
                    s.intra_energy,
                    s.box_penalty,
                    s.total_energy,
                    s.gradient_norm,
                    s.max_box_violation,
                    t.x,
                    t.y,
                    t.z,
                    q.w,
                    q.x,
                    q.y,
                    q.z,
                ]
                .iter()
                .all(|v| v.is_finite())
                    || !tor.iter().all(|v| v.is_finite())
                {
                    return Err(CudaError::InvalidInput("nonfinite local opt output"));
                }
                if first_order.is_some()
                    && (s.evaluations == 0
                        || s.evaluations > options.max_evaluations
                        || s.iterations > options.max_iterations
                        || s.iterations >= s.evaluations
                        || s.line_search_steps < s.evaluations - 1)
                {
                    return Err(CudaError::InvalidInput(
                        "inconsistent first-order solver receipt",
                    ));
                }
                results.push(s.with_pose(LocalOptPoseF32 {
                    translation: [t.x, t.y, t.z],
                    orientation: [q.w, q.x, q.y, q.z],
                    torsions: tor.to_vec(),
                })?);
            }

            let info = grid.info();
            Ok(LocalOptBatchResult {
                results,
                timing: PairBatchTiming {
                    htod_ms,
                    kernel_ms,
                    dtoh_ms,
                    total_ms: start.elapsed().as_secs_f64() * 1000.0,
                    device_name: info.name.clone(),
                    driver_version: info.driver_version,
                    compute_capability: (info.compute_major, info.compute_minor),
                    ptx_source: crate::RUST_PTX_SOURCE,
                },
            })
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            let _ = (grid, mapping, poses, variant);
            Err(CudaError::DriverLibraryUnavailable)
        }
    }
}

/// Minimize a batch of starting poses against `grid` using fixed-chart BFGS +
/// Armijo backtracking on the GPU.
pub fn minimize_poses_grid_gpu(
    grid: &GpuReceptorGrid,
    ligand: &LocalOptLigandDesc,
    poses: &[LocalOptPoseF32],
    weights: FdVinaWeightsF32,
    options: LocalOptOptions,
) -> Result<LocalOptBatchResult, CudaError> {
    options.validate()?;
    ligand.validate()?;
    validate_weights(weights)?;
    validate_poses(poses, ligand.joints.len(), ligand.atoms.len())?;
    let mut workspace = GpuLocalOptWorkspace::new(grid, ligand, weights, poses.len())?;
    workspace.minimize_batch(grid, poses, options)
}

pub(crate) fn opt_workspace(nt: usize) -> Result<(usize, usize), CudaError> {
    let dim = u32::try_from(nt)
        .map_err(|_| CudaError::InvalidInput("chart torsion count exceeds u32"))?
        .checked_add(6)
        .ok_or(CudaError::InvalidInput("chart dimension overflow"))? as usize;
    let vectors = dim
        .checked_mul(8)
        .ok_or(CudaError::InvalidInput("chart vector span overflow"))?;
    let hessian = crate::local_opt::local_opt_aux_stride(dim)
        .filter(|&n| n <= isize::MAX as usize / 4)
        .ok_or(CudaError::InvalidInput("chart Hessian span overflow"))?;
    Ok((vectors, hessian))
}

pub(crate) fn pack_base(pose: &fd_core::Pose) -> Result<(crate::FdVec4F32, Vec<f32>), CudaError> {
    let q = pose.orientation;
    let orientation = crate::FdVec4F32 {
        w: q.w() as f32,
        x: q.x() as f32,
        y: q.y() as f32,
        z: q.z() as f32,
    };
    let torsions = pose
        .torsions
        .iter()
        .map(|&a| {
            fd_core::wrap_angle_pi(a)
                .map(|angle| angle as f32)
                .map_err(|_| CudaError::InvalidInput("invalid chart base torsion"))
        })
        .collect::<Result<_, _>>()?;
    Ok((orientation, torsions))
}

pub(crate) type ChartGeometry = (
    Vec<crate::FdLocalOptAtomF32>,
    Vec<crate::FdTorsionJointU32>,
    Vec<u32>,
    crate::FdLocalOptConfigF32,
);

pub(crate) fn pack_chart(
    kinematics: &fd_core::MolecularKinematics,
    origin: fd_core::Vec3,
    options: LocalOptOptions,
) -> Result<ChartGeometry, CudaError> {
    use crate::atom_rows::local_position;
    let reference = kinematics.reference_coords();
    let nt = kinematics.joints().len();
    let count =
        |n| u32::try_from(n).map_err(|_| CudaError::InvalidInput("chart dimension exceeds u32"));
    count(reference.len())?;
    let atoms = reference
        .iter()
        .map(|&p| {
            let [ref_x, ref_y, ref_z] = local_position(p, origin)?;
            Ok(crate::FdLocalOptAtomF32 {
                ref_x,
                ref_y,
                ref_z,
                ..Default::default()
            })
        })
        .collect::<Result<_, CudaError>>()?;
    let mut moving = Vec::new();
    let mut joints = Vec::with_capacity(nt);
    for j in kinematics.joints() {
        let moving_offset = count(moving.len())?;
        let moving_len = count(j.moving_atoms.len())?;
        moving_offset
            .checked_add(moving_len)
            .ok_or(CudaError::InvalidInput("chart moving span overflow"))?;
        moving.extend(j.moving_atoms.iter().map(|&i| i as u32));
        joints.push(crate::FdTorsionJointU32 {
            parent_atom: count(j.parent_atom)?,
            child_atom: count(j.child_atom)?,
            moving_offset,
            moving_len,
        });
    }
    let config =
        crate::local_opt::chart_config(local_position(kinematics.pivot_ref(), origin)?, options);
    Ok((atoms, joints, moving, config))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{FdAtomSiteF32, FdGridHeaderF32};
    use std::collections::{BTreeMap, BTreeSet, VecDeque};
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn abi_layouts_match_cuda_kernel() {
        assert_eq!(
            (
                size_of::<FdLocalOptAtomF32>(),
                align_of::<FdLocalOptAtomF32>()
            ),
            (32, 4)
        );
        assert_eq!(
            [
                offset_of!(FdLocalOptAtomF32, ref_x),
                offset_of!(FdLocalOptAtomF32, ref_y),
                offset_of!(FdLocalOptAtomF32, ref_z),
                offset_of!(FdLocalOptAtomF32, radius),
                offset_of!(FdLocalOptAtomF32, type_id),
                offset_of!(FdLocalOptAtomF32, flags),
                offset_of!(FdLocalOptAtomF32, _pad0),
                offset_of!(FdLocalOptAtomF32, _pad1),
            ],
            [0, 4, 8, 12, 16, 20, 24, 28]
        );
        assert_eq!((size_of::<FdVec4F32>(), align_of::<FdVec4F32>()), (16, 4));
        assert_eq!(
            [
                offset_of!(FdVec4F32, w),
                offset_of!(FdVec4F32, x),
                offset_of!(FdVec4F32, y),
                offset_of!(FdVec4F32, z),
            ],
            [0, 4, 8, 12]
        );
        assert_eq!(
            (
                size_of::<FdTorsionJointU32>(),
                align_of::<FdTorsionJointU32>()
            ),
            (16, 4)
        );
        assert_eq!(
            [
                offset_of!(FdTorsionJointU32, parent_atom),
                offset_of!(FdTorsionJointU32, child_atom),
                offset_of!(FdTorsionJointU32, moving_offset),
                offset_of!(FdTorsionJointU32, moving_len),
            ],
            [0, 4, 8, 12]
        );
        assert_eq!(
            (
                size_of::<FdLocalOptConfigF32>(),
                align_of::<FdLocalOptConfigF32>()
            ),
            (80, 4)
        );
        assert_eq!(
            [
                offset_of!(FdLocalOptConfigF32, pivot_x),
                offset_of!(FdLocalOptConfigF32, pivot_y),
                offset_of!(FdLocalOptConfigF32, pivot_z),
                offset_of!(FdLocalOptConfigF32, gradient_tolerance),
                offset_of!(FdLocalOptConfigF32, initial_step),
                offset_of!(FdLocalOptConfigF32, min_step),
                offset_of!(FdLocalOptConfigF32, armijo_c1),
                offset_of!(FdLocalOptConfigF32, backtrack_factor),
                offset_of!(FdLocalOptConfigF32, max_chart_rotation_rad),
                offset_of!(FdLocalOptConfigF32, max_iterations),
                offset_of!(FdLocalOptConfigF32, max_evaluations),
                offset_of!(FdLocalOptConfigF32, max_line_search_steps),
                offset_of!(FdLocalOptConfigF32, lbfgs_history),
                offset_of!(FdLocalOptConfigF32, profile_id),
                offset_of!(FdLocalOptConfigF32, cautious_eps),
                offset_of!(FdLocalOptConfigF32, curvature_c2),
                offset_of!(FdLocalOptConfigF32, max_step),
                offset_of!(FdLocalOptConfigF32, adadelta_rho),
                offset_of!(FdLocalOptConfigF32, adadelta_eps),
                offset_of!(FdLocalOptConfigF32, adadelta_max_step_norm),
            ],
            [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76]
        );
        assert_eq!(
            (
                size_of::<FdLocalOptSummaryF32>(),
                align_of::<FdLocalOptSummaryF32>()
            ),
            (40, 4)
        );
        assert_eq!(
            [
                offset_of!(FdLocalOptSummaryF32, inter_energy),
                offset_of!(FdLocalOptSummaryF32, intra_energy),
                offset_of!(FdLocalOptSummaryF32, box_penalty),
                offset_of!(FdLocalOptSummaryF32, total_energy),
                offset_of!(FdLocalOptSummaryF32, gradient_norm),
                offset_of!(FdLocalOptSummaryF32, max_box_violation),
                offset_of!(FdLocalOptSummaryF32, iterations),
                offset_of!(FdLocalOptSummaryF32, evaluations),
                offset_of!(FdLocalOptSummaryF32, line_search_steps),
                offset_of!(FdLocalOptSummaryF32, status),
            ],
            [0, 4, 8, 12, 16, 20, 24, 28, 32, 36]
        );
    }

    #[test]
    fn ptx_has_expected_entry() {
        for variant in CudaLocalOptimizerVariant::ALL {
            let entry = format!(".entry {}(", variant.kernel_name());
            assert!(crate::RUST_BUNDLED_PTX.contains(&entry), "missing {entry}");
        }
        assert!(crate::RUST_BUNDLED_PTX.contains(".target sm_75"));
    }

    #[test]
    fn workspace_byte_estimate_is_checked_and_exact_for_large_batches() {
        let big = GpuLocalOptWorkspace::estimate_workspace_device_bytes(16384, 300, 250, 300, 1000)
            .unwrap();
        // work_hessian alone: max(256^2, 14*257) floats per chain.
        assert!(big > 4 * 1024 * 1024 * 1024);
        assert!(big > 256u64 * 256 * 16384 * 4);
        assert_eq!(
            GpuLocalOptWorkspace::estimate_workspace_device_bytes(usize::MAX, 300, 250, 300, 1000),
            None
        );
    }

    #[test]
    fn block_incident_csr_matches_brute_force_order() {
        // Unsorted pairs in both atom orientations; atoms 3 and 7 have none.
        let pairs: Vec<FdIntraPairU32> = [(5, 0), (2, 6), (0, 2), (6, 5), (1, 0), (4, 2), (0, 6)]
            .into_iter()
            .map(|(atom_a, atom_b)| FdIntraPairU32 { atom_a, atom_b })
            .collect();
        let num_atoms = 8;
        for np in 0..=pairs.len() {
            let pairs = &pairs[..np];
            let mut expected = vec![0u32];
            let mut entries = Vec::new();
            for atom in 0..num_atoms as u32 {
                for (index, pair) in pairs.iter().enumerate() {
                    if pair.atom_a == atom {
                        entries.push((index as u32) << 1);
                    }
                    if pair.atom_b == atom {
                        entries.push((index as u32) << 1 | 1);
                    }
                }
                expected.push(entries.len() as u32);
            }
            expected.extend(entries);
            let csr = build_block_incident(num_atoms, pairs).unwrap();
            assert_eq!(csr, expected, "np={np}");
            assert_eq!(Some(csr.len()), block_incident_len(num_atoms, np));
        }
    }

    #[test]
    fn block_incident_csr_rejects_bad_indices_and_overflow() {
        for (atom_a, atom_b) in [(0, 3), (3, 0), (u32::MAX, 0), (1, 1)] {
            let pairs = [FdIntraPairU32 { atom_a, atom_b }];
            assert!(matches!(
                build_block_incident(3, &pairs),
                Err(CudaError::InvalidInput(_))
            ));
        }
        let max = u32::MAX as usize;
        assert_eq!(block_incident_len(max - 1, 0), Some(max));
        assert_eq!(block_incident_len(max, 0), None);
        assert_eq!(block_incident_len(0, max / 2), Some(max));
        assert_eq!(block_incident_len(1, max / 2), None);
        assert_eq!(block_incident_len(usize::MAX, 0), None);
        assert_eq!(block_incident_len(0, usize::MAX), None);
        assert_eq!(block_incident_len(2, usize::MAX / 2), None);
    }

    #[test]
    fn flatten_joints_preallocates_exact_moving_capacity_and_preserves_order() {
        let mut empty = sample_ligand();
        empty.joints.clear();
        let (joints, moving) = empty.flatten_joints();
        assert!(joints.is_empty() && moving.is_empty());
        assert_eq!((joints.capacity(), moving.capacity()), (0, 0));

        let mut zero_moving = sample_ligand();
        zero_moving.joints = vec![TorsionJointDesc {
            parent_atom: 0,
            child_atom: 1,
            moving_atoms: Vec::new(),
        }];
        let (joints, moving) = zero_moving.flatten_joints();
        assert_eq!(
            joints,
            vec![FdTorsionJointU32 {
                parent_atom: 0,
                child_atom: 1,
                moving_offset: 0,
                moving_len: 0,
            }]
        );
        assert!(moving.is_empty());
        assert_eq!((joints.capacity(), moving.capacity()), (1, 0));

        // 10 joints moving 255 atoms total (unpreallocated growth would reallocate to 312).
        let num_atoms = 40usize;
        let num_joints = 10usize;
        let stride = (num_atoms - 2) / num_joints;
        let mut lig = sample_ligand();
        lig.atoms = (0..num_atoms)
            .map(|i| FdLocalOptAtomF32 {
                ref_x: i as f32 * 1.5,
                ref_y: (i % 3) as f32 * 0.5,
                ref_z: (i % 2) as f32 * 0.25,
                radius: 1.9,
                type_id: 0,
                flags: 1,
                _pad0: 0,
                _pad1: 0,
            })
            .collect();
        lig.joints = (0..num_joints)
            .map(|j| {
                let parent = (j * stride) as u32;
                let child = parent + 1;
                TorsionJointDesc {
                    parent_atom: parent,
                    child_atom: child,
                    moving_atoms: (child..num_atoms as u32).collect(),
                }
            })
            .collect();
        lig.intra_pairs.clear();
        lig.validate().unwrap();

        let (joints, moving) = lig.flatten_joints();
        let expected_moving: Vec<u32> = lig
            .joints
            .iter()
            .flat_map(|j| j.moving_atoms.iter().copied())
            .collect();
        assert_eq!(joints.len(), num_joints);
        assert_eq!(moving, expected_moving);
        assert_eq!(joints.capacity(), joints.len());
        assert_eq!(moving.capacity(), moving.len());
        let mut offset = 0u32;
        for (flat, src) in joints.iter().zip(&lig.joints) {
            assert_eq!(flat.parent_atom, src.parent_atom);
            assert_eq!(flat.child_atom, src.child_atom);
            assert_eq!(flat.moving_offset, offset);
            assert_eq!(flat.moving_len, src.moving_atoms.len() as u32);
            offset += flat.moving_len;
        }
    }

    #[test]
    fn only_the_block_byte_estimate_includes_the_incident_csr() {
        let thread = |atoms, pairs| {
            GpuLocalOptWorkspace::estimate_workspace_device_bytes(2, atoms, 1, 2, pairs).unwrap()
        };
        let block = |atoms, pairs| {
            GpuLocalOptWorkspace::estimate_block_workspace_device_bytes(2, atoms, 1, 2, pairs)
                .unwrap()
        };
        // The pair buffer keeps one element when empty; the CSR adds two words per pair.
        let pair = std::mem::size_of::<FdIntraPairU32>() as u64;
        assert_eq!(thread(5, 1), thread(5, 0));
        assert_eq!(thread(5, 4) - thread(5, 1), 3 * pair);
        for (atoms, pairs) in [(5, 0), (5, 1), (5, 4), (6, 0)] {
            let index = 4 * (atoms + 1 + 2 * pairs) as u64;
            assert_eq!(block(atoms, pairs) - thread(atoms, pairs), index);
        }
        // Atom record and two work vectors per pose, without a CSR offset.
        let atom =
            std::mem::size_of::<FdLocalOptAtomF32>() + 2 * 2 * std::mem::size_of::<FdVec3F32>();
        assert_eq!(thread(6, 0) - thread(5, 0), atom as u64);

        // Only the block layout needs a u32-indexable CSR.
        let pairs = u32::MAX as usize / 2 + 1;
        assert!(GpuLocalOptWorkspace::estimate_workspace_device_bytes(1, 5, 0, 0, pairs).is_some());
        assert_eq!(
            GpuLocalOptWorkspace::estimate_block_workspace_device_bytes(1, 5, 0, 0, pairs),
            None
        );
        assert_eq!(
            GpuLocalOptWorkspace::estimate_block_workspace_device_bytes(usize::MAX, 5, 0, 0, 1),
            None
        );
    }

    #[test]
    fn aux_stride_covers_dense_hessian_and_lbfgs_ring() {
        // dim = 6: 36 < 2 * 7 * 7 = 98, so the ring dominates small ligands.
        assert_eq!(local_opt_aux_stride(6), Some(98));
        // dim = 22 (10GS): 484 > 2 * 7 * 23 = 322.
        assert_eq!(local_opt_aux_stride(22), Some(484));
        assert_eq!(local_opt_aux_stride(usize::MAX), None);
    }

    #[test]
    fn termination_status_codes_round_trip() {
        assert_eq!(
            LocalOptTermination::from_status(5).unwrap(),
            LocalOptTermination::BestStateNotConverged
        );
        assert_eq!(
            LocalOptTermination::BestStateNotConverged.to_string(),
            "best-state-not-converged"
        );
        assert!(LocalOptTermination::from_status(6).is_err());
    }

    #[test]
    fn variant_params_validate_only_selected_fields() {
        use CudaLocalOptimizerVariant::*;
        let options = LocalOptOptions::default();
        let ok = LocalOptVariantParams::default();
        for variant in CudaLocalOptimizerVariant::ALL {
            ok.validate(variant, &options).unwrap();
            let reserved = LocalOptVariantParams {
                lbfgs_history: (1 << 30) | 1,
                ..ok
            };
            assert!(reserved.validate(variant, &options).is_err());
        }
        let bad_history = LocalOptVariantParams {
            lbfgs_history: 8,
            ..ok
        };
        assert!(bad_history.validate(Opt01Lbfgs, &options).is_err());
        assert!(bad_history.validate(Opt02CautiousLbfgs, &options).is_err());
        bad_history.validate(Opt00Bfgs, &options).unwrap();
        bad_history.validate(Opt03Adadelta, &options).unwrap();
        let zero_history = LocalOptVariantParams {
            lbfgs_history: 0,
            ..ok
        };
        assert!(zero_history.validate(Opt01Lbfgs, &options).is_err());
        for bad in [
            LocalOptVariantParams {
                cautious_eps: 0.0,
                ..ok
            },
            LocalOptVariantParams {
                curvature_c2: options.armijo_c1,
                ..ok
            },
            LocalOptVariantParams {
                curvature_c2: 1.0,
                ..ok
            },
            LocalOptVariantParams {
                max_step: 0.5 * options.initial_step,
                ..ok
            },
            LocalOptVariantParams {
                max_step: f32::INFINITY,
                ..ok
            },
        ] {
            assert!(bad.validate(Opt02CautiousLbfgs, &options).is_err());
            bad.validate(Opt01Lbfgs, &options).unwrap();
        }
        for bad in [
            LocalOptVariantParams {
                adadelta_rho: 1.0,
                ..ok
            },
            LocalOptVariantParams {
                adadelta_rho: 0.0,
                ..ok
            },
            LocalOptVariantParams {
                adadelta_eps: 0.0,
                ..ok
            },
            LocalOptVariantParams {
                adadelta_max_step_norm: f32::NAN,
                ..ok
            },
        ] {
            assert!(bad.validate(Opt03Adadelta, &options).is_err());
            bad.validate(Opt02CautiousLbfgs, &options).unwrap();
        }
    }

    #[test]
    fn ligand_profile_validation_rejects_mixed_radii() {
        let vina = sample_ligand();
        validate_ligand_profile(&vina, CudaScoringProfile::Vina).unwrap();
        assert!(validate_ligand_profile(&vina, CudaScoringProfile::Vinardo).is_err());
        let vinardo = ligand_with_profile_radii(&vina, CudaScoringProfile::Vinardo);
        validate_ligand_profile(&vinardo, CudaScoringProfile::Vinardo).unwrap();
        assert!(validate_ligand_profile(&vinardo, CudaScoringProfile::Vina).is_err());
        let mut wrong_flags = vina.clone();
        wrong_flags.atoms[0].flags = 4;
        assert!(validate_ligand_profile(&wrong_flags, CudaScoringProfile::Vina).is_err());
    }

    #[test]
    fn cpu_fp64_vinardo_chart_gradient_matches_finite_differences() {
        let (header, grid_values) = build_synthetic_grid();
        let lig = ligand_with_profile_radii(&sample_ligand(), CudaScoringProfile::Vinardo);
        let weights = CudaScoringProfile::Vinardo.default_weights();
        let t0 = [0.4, -0.3, 0.2];
        let q0 = cpu_quat_normalize([0.9, 0.2, -0.3, 0.2]).unwrap();
        let theta0 = [0.3, -0.4];
        let z = [0.25, -0.15, 0.1, 0.42, -0.31, 0.27, 0.35, -0.22];
        let eval = |z: &[f64]| {
            cpu_eval_chart_pose_profile(
                CudaScoringProfile::Vinardo,
                &header,
                &grid_values,
                &lig,
                &weights,
                t0,
                q0,
                &theta0,
                z,
            )
            .unwrap()
        };
        let e0 = eval(&z);
        assert!(e0.intra != 0.0);
        let h = 1e-6;
        for k in 0..z.len() {
            let (mut zp, mut zm) = (z, z);
            zp[k] += h;
            zm[k] -= h;
            let fd = (eval(&zp).total - eval(&zm).total) / (2.0 * h);
            assert!(
                (fd - e0.grad_z[k]).abs() < 1e-6,
                "param {k}: analytic {} vs fd {fd}",
                e0.grad_z[k]
            );
        }
    }

    /// Copy of `ligand` whose XS atoms use `profile` radii (flags are shared).
    fn ligand_with_profile_radii(
        ligand: &LocalOptLigandDesc,
        profile: CudaScoringProfile,
    ) -> LocalOptLigandDesc {
        let mut out = ligand.clone();
        for atom in &mut out.atoms {
            if atom.type_id != FD_NO_XS_TYPE {
                atom.radius = profile.xs_radius(atom.type_id).unwrap();
            }
        }
        out
    }

    fn default_weights() -> FdVinaWeightsF32 {
        FdVinaWeightsF32 {
            gauss1: -0.035579,
            gauss2: -0.005156,
            repulsion: 0.840245,
            hydrophobic: -0.035069,
            hydrogen_bond: -0.587439,
            cutoff: 8.0,
        }
    }

    fn sample_ligand() -> LocalOptLigandDesc {
        LocalOptLigandDesc {
            atoms: vec![
                FdLocalOptAtomF32 {
                    ref_x: 0.0,
                    ref_y: 0.0,
                    ref_z: 0.0,
                    radius: 1.9,
                    type_id: 0,
                    flags: 1,
                    _pad0: 0,
                    _pad1: 0,
                },
                FdLocalOptAtomF32 {
                    ref_x: 1.5,
                    ref_y: 0.0,
                    ref_z: 0.0,
                    radius: 1.8,
                    type_id: 3,
                    flags: 2,
                    _pad0: 0,
                    _pad1: 0,
                },
                FdLocalOptAtomF32 {
                    ref_x: 2.0,
                    ref_y: 1.4,
                    ref_z: 0.0,
                    radius: 0.0,
                    type_id: FD_NO_XS_TYPE,
                    flags: 0,
                    _pad0: 0,
                    _pad1: 0,
                },
                FdLocalOptAtomF32 {
                    ref_x: 2.5,
                    ref_y: 2.2,
                    ref_z: 0.5,
                    radius: 1.7,
                    type_id: 8,
                    flags: 4,
                    _pad0: 0,
                    _pad1: 0,
                },
                FdLocalOptAtomF32 {
                    ref_x: 3.9,
                    ref_y: 2.4,
                    ref_z: 1.1,
                    radius: 1.9,
                    type_id: 0,
                    flags: 1,
                    _pad0: 0,
                    _pad1: 0,
                },
            ],
            pivot_ref: [0.75, 0.0, 0.0],
            joints: vec![
                TorsionJointDesc {
                    parent_atom: 0,
                    child_atom: 1,
                    moving_atoms: vec![1, 2, 3, 4],
                },
                TorsionJointDesc {
                    parent_atom: 1,
                    child_atom: 3,
                    moving_atoms: vec![3, 4],
                },
            ],
            intra_pairs: vec![FdIntraPairU32 {
                atom_a: 0,
                atom_b: 4,
            }],
        }
    }

    fn identity_pose(num_torsions: usize) -> LocalOptPoseF32 {
        LocalOptPoseF32 {
            translation: [0.0, 0.0, 0.0],
            orientation: [1.0, 0.0, 0.0, 0.0],
            torsions: vec![0.0; num_torsions],
        }
    }

    #[test]
    fn invalid_inputs_are_rejected_before_driver() {
        let base_opt = LocalOptOptions::default();
        assert!(base_opt.validate().is_ok());
        for bad_opt in [
            LocalOptOptions {
                max_evaluations: 0,
                ..base_opt
            },
            LocalOptOptions {
                max_line_search_steps: 0,
                ..base_opt
            },
            LocalOptOptions {
                gradient_tolerance: 0.0,
                ..base_opt
            },
            LocalOptOptions {
                min_step: 2.0,
                initial_step: 1.0,
                ..base_opt
            },
            LocalOptOptions {
                armijo_c1: 1.0,
                ..base_opt
            },
            LocalOptOptions {
                backtrack_factor: 0.0,
                ..base_opt
            },
            LocalOptOptions {
                max_chart_rotation_rad: std::f32::consts::PI,
                ..base_opt
            },
            LocalOptOptions {
                max_chart_rotation_rad: 3.5,
                ..base_opt
            },
            LocalOptOptions {
                max_chart_rotation_rad: 0.0,
                ..base_opt
            },
        ] {
            assert!(matches!(
                bad_opt.validate(),
                Err(CudaError::InvalidInput(_))
            ));
        }

        let lig = sample_ligand();
        assert!(lig.validate().is_ok());

        // Empty atoms
        let mut bad = lig.clone();
        bad.atoms.clear();
        assert!(bad.validate().is_err());

        // Invalid XS type_id
        let mut bad = lig.clone();
        bad.atoms[0].type_id = 19;
        assert!(bad.validate().is_err());

        // Hydrogen with non-zero radius
        let mut bad = lig.clone();
        bad.atoms[2].radius = 1.0;
        assert!(bad.validate().is_err());

        // Hydrogen referenced in intra pair
        let mut bad = lig.clone();
        bad.intra_pairs.push(FdIntraPairU32 {
            atom_a: 0,
            atom_b: 2,
        });
        assert!(bad.validate().is_err());

        // Duplicate intra pair
        let mut bad = lig.clone();
        bad.intra_pairs.push(FdIntraPairU32 {
            atom_a: 4,
            atom_b: 0,
        });
        assert!(bad.validate().is_err());

        // Unordered torsion tree (child before parent)
        let mut bad = lig.clone();
        bad.joints.reverse();
        assert!(bad.validate().is_err());

        // Degenerate torsion axis
        let mut bad = lig.clone();
        bad.atoms[1].ref_x = bad.atoms[0].ref_x;
        assert!(bad.validate().is_err());

        // Invalid poses
        assert!(validate_poses(&[], 2, 5).is_err());
        let mut p = identity_pose(2);
        p.torsions = vec![0.0];
        assert!(validate_poses(&[p], 2, 5).is_err());
        let mut p = identity_pose(2);
        p.orientation = [2.0, 0.0, 0.0, 0.0];
        assert!(validate_poses(&[p], 2, 5).is_err());
        let mut p = identity_pose(2);
        p.translation[0] = f32::NAN;
        assert!(validate_poses(&[p], 2, 5).is_err());
    }

    /// Tree-set reference for the joint and pair checks of
    /// `LocalOptLigandDesc::validate`. Atom templates and counts must be valid.
    fn tree_topology_oracle(lig: &LocalOptLigandDesc) -> Result<(), &'static str> {
        let n = lig.atoms.len();
        let mut subtrees = Vec::new();
        for joint in &lig.joints {
            let p = joint.parent_atom as usize;
            let c = joint.child_atom as usize;
            if p >= n || c >= n || p == c {
                return Err("torsion joint parent/child atom indices invalid");
            }
            if lig.atoms[p].ref_x == lig.atoms[c].ref_x {
                return Err("degenerate torsion axis");
            }
            let mut set = BTreeSet::new();
            for &m in &joint.moving_atoms {
                let idx = m as usize;
                if idx >= n || idx == p || !set.insert(idx) {
                    return Err("invalid moving atom index in torsion joint");
                }
            }
            set.insert(c);
            subtrees.push(set);
        }
        for i in 0..lig.joints.len() {
            for j in i + 1..lig.joints.len() {
                let (a, b) = (&subtrees[i], &subtrees[j]);
                let has = |set: &BTreeSet<usize>, atom: u32| set.contains(&(atom as usize));
                let (first, second) = (&lig.joints[i], &lig.joints[j]);
                let nested = has(a, second.parent_atom) || has(a, second.child_atom);
                let reverse = has(b, first.parent_atom) || has(b, first.child_atom);
                if reverse
                    || (nested
                        && (!has(a, second.parent_atom)
                            || !has(a, second.child_atom)
                            || !b.is_subset(a)
                            || a == b))
                    || (!nested && !a.is_disjoint(b))
                {
                    return Err("non-laminar or unordered torsion tree");
                }
            }
        }
        let mut seen = BTreeSet::new();
        for pair in &lig.intra_pairs {
            let a = pair.atom_a as usize;
            let b = pair.atom_b as usize;
            if a == b || a >= n || b >= n {
                return Err("intra pair atom out of range");
            }
            if lig.atoms[a].type_id == FD_NO_XS_TYPE || lig.atoms[b].type_id == FD_NO_XS_TYPE {
                return Err("intra pairs may only reference XS-active atoms");
            }
            if !seen.insert((a.min(b), a.max(b))) {
                return Err("duplicate intramolecular pair");
            }
        }
        Ok(())
    }

    fn assert_matches_tree_oracle(lig: &LocalOptLigandDesc) -> Result<(), &'static str> {
        let actual = match lig.validate() {
            Ok(()) => Ok(()),
            Err(CudaError::InvalidInput(message)) => Err(message),
            Err(other) => panic!("unexpected error {other:?}"),
        };
        assert_eq!(actual, tree_topology_oracle(lig), "{lig:?}");
        actual
    }

    /// `n` XS-active atoms with distinct x coordinates and no topology.
    fn line_ligand(n: usize) -> LocalOptLigandDesc {
        let mut lig = sample_ligand();
        let template = lig.atoms[0];
        lig.atoms = (0..n)
            .map(|i| FdLocalOptAtomF32 {
                ref_x: i as f32 * 1.5,
                ..template
            })
            .collect();
        lig.joints.clear();
        lig.intra_pairs.clear();
        lig
    }

    fn joint(parent_atom: u32, child_atom: u32, moving_atoms: &[u32]) -> TorsionJointDesc {
        TorsionJointDesc {
            parent_atom,
            child_atom,
            moving_atoms: moving_atoms.to_vec(),
        }
    }

    #[test]
    fn validate_matches_tree_oracle_at_mask_boundaries() {
        let tree = Err("non-laminar or unordered torsion tree");
        let moving = Err("invalid moving atom index in torsion joint");
        let duplicate = Err("duplicate intramolecular pair");
        let range = Err("intra pair atom out of range");
        for n in [64usize, 65, 130] {
            let base = line_ligand(n);
            let last = n as u32 - 1;
            for atom in [62, 63, last] {
                let mut lig = base.clone();
                lig.joints = vec![joint(0, 1, &[atom, atom])];
                assert_eq!(assert_matches_tree_oracle(&lig), moving);

                // Equal subtrees, one through implicit child insertion.
                lig.joints = vec![joint(0, atom, &[]), joint(1, atom, &[atom])];
                assert_eq!(assert_matches_tree_oracle(&lig), tree);

                // Nested through the implicit child.
                lig.joints = vec![joint(0, 1, &[2, atom]), joint(2, atom, &[])];
                assert_eq!(assert_matches_tree_oracle(&lig), Ok(()));
                lig.joints.reverse();
                assert_eq!(assert_matches_tree_oracle(&lig), tree);

                // Overlap without nesting.
                lig.joints = vec![joint(0, 1, &[atom]), joint(2, 3, &[atom])];
                assert_eq!(assert_matches_tree_oracle(&lig), tree);
            }
            for atom in [n as u32, u32::MAX] {
                let mut lig = base.clone();
                lig.joints = vec![joint(0, 1, &[atom])];
                assert_eq!(assert_matches_tree_oracle(&lig), moving);
                lig.joints = vec![joint(0, atom, &[])];
                assert!(assert_matches_tree_oracle(&lig).is_err());
                lig.joints.clear();
                lig.intra_pairs = vec![FdIntraPairU32 {
                    atom_a: atom,
                    atom_b: 0,
                }];
                assert_eq!(assert_matches_tree_oracle(&lig), range);
            }
            for (a, b) in [(0, 63), (62, 63), (63, last), (0, last), (last - 1, last)] {
                if a == b {
                    continue;
                }
                let mut lig = base.clone();
                lig.intra_pairs = vec![FdIntraPairU32 {
                    atom_a: a,
                    atom_b: b,
                }];
                assert_eq!(assert_matches_tree_oracle(&lig), Ok(()));
                lig.intra_pairs.push(FdIntraPairU32 {
                    atom_a: b,
                    atom_b: a,
                });
                assert_eq!(assert_matches_tree_oracle(&lig), duplicate);
            }
        }
    }

    #[test]
    fn validate_matches_tree_oracle_on_random_topologies() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut rand = move |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        let mut seen = BTreeSet::new();
        for case in 0..20_000 {
            let n = [3, 8, 63, 64, 65, 130][case % 6];
            let mut lig = line_ligand(n);
            if rand(8) == 0 {
                let atom = &mut lig.atoms[rand(n)];
                (atom.radius, atom.type_id, atom.flags) = (0.0, FD_NO_XS_TYPE, 0);
            }
            if lig.atoms.iter().all(|a| a.type_id == FD_NO_XS_TYPE) {
                continue;
            }
            // Indices cluster around the mask boundary and go past the end.
            let index = |rand: &mut dyn FnMut(usize) -> usize| match rand(4) {
                0 => (60 + rand(8)) as u32,
                1 => (n - 1 - rand(3)) as u32,
                _ => rand(n) as u32,
            };
            // A valid nested chain, then a few random mutations.
            let mut start = 1;
            while start < n && lig.joints.len() < 4 {
                let moving: Vec<u32> = (start as u32..n as u32).collect();
                lig.joints
                    .push(joint(start as u32 - 1, start as u32, &moving));
                start += 1 + rand(n / 2 + 1);
            }
            for _ in 0..rand(3) {
                let k = rand(lig.joints.len());
                match rand(7) {
                    0 => lig.joints[k].parent_atom = index(&mut rand),
                    1 => lig.joints[k].child_atom = index(&mut rand),
                    2 => lig.joints[k].moving_atoms.push(index(&mut rand)),
                    3 => {
                        let moving = &mut lig.joints[k].moving_atoms;
                        if !moving.is_empty() {
                            moving.remove(rand(moving.len()));
                        }
                    }
                    4 => {
                        let copy = lig.joints[k].clone();
                        lig.joints.push(copy);
                    }
                    5 => {
                        let other = rand(lig.joints.len());
                        lig.joints.swap(k, other);
                    }
                    _ => lig.joints[k].moving_atoms = vec![index(&mut rand)],
                }
            }
            for _ in 0..rand(6) {
                let pair = FdIntraPairU32 {
                    atom_a: index(&mut rand),
                    atom_b: index(&mut rand),
                };
                lig.intra_pairs.push(pair);
                if rand(8) == 0 {
                    lig.intra_pairs.push(FdIntraPairU32 {
                        atom_a: pair.atom_b,
                        atom_b: pair.atom_a,
                    });
                }
            }
            seen.insert(assert_matches_tree_oracle(&lig));
        }
        // Success and every topology and pair error must have been exercised.
        assert_eq!(seen.len(), 7, "{seen:?}");
    }

    // -------------------------------------------------------------------------
    // Standalone FP64 CPU reference for fixed local chart BFGS + fixtures
    // -------------------------------------------------------------------------

    #[derive(Clone, Copy)]
    struct CpuVec3([f64; 3]);

    impl CpuVec3 {
        const ZERO: Self = Self([0.0, 0.0, 0.0]);
        fn add(self, o: Self) -> Self {
            Self([self.0[0] + o.0[0], self.0[1] + o.0[1], self.0[2] + o.0[2]])
        }
        fn sub(self, o: Self) -> Self {
            Self([self.0[0] - o.0[0], self.0[1] - o.0[1], self.0[2] - o.0[2]])
        }
        fn scale(self, s: f64) -> Self {
            Self([self.0[0] * s, self.0[1] * s, self.0[2] * s])
        }
        fn dot(self, o: Self) -> f64 {
            self.0[0] * o.0[0] + self.0[1] * o.0[1] + self.0[2] * o.0[2]
        }
        fn cross(self, o: Self) -> Self {
            Self([
                self.0[1] * o.0[2] - self.0[2] * o.0[1],
                self.0[2] * o.0[0] - self.0[0] * o.0[2],
                self.0[0] * o.0[1] - self.0[1] * o.0[0],
            ])
        }
        fn norm(self) -> f64 {
            self.dot(self).sqrt()
        }
    }

    fn cpu_quat_normalize(q: [f64; 4]) -> Option<[f64; 4]> {
        if !q.iter().all(|v| v.is_finite()) {
            return None;
        }
        let scale = q.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if scale == 0.0 {
            return None;
        }
        let s = q.map(|v| v / scale);
        let n = s.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !n.is_finite() || n == 0.0 {
            return None;
        }
        let mut u = s.map(|v| v / n);
        let sign = if u.iter().find(|&&v| v != 0.0).is_some_and(|&v| v < 0.0) {
            -1.0
        } else {
            1.0
        };
        for v in &mut u {
            *v = *v * sign + 0.0;
        }
        Some(u)
    }

    fn cpu_quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    }

    fn cpu_quat_exp(phi: [f64; 3]) -> Option<[f64; 4]> {
        if !phi.iter().all(|v| v.is_finite()) {
            return None;
        }
        let r = (phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2]).sqrt();
        let (w, s) = if r < 1e-8 {
            let p2 = r * r;
            (
                1.0 - p2 / 8.0 + (p2 * p2) / 384.0,
                0.5 - p2 / 48.0 + (p2 * p2) / 3840.0,
            )
        } else {
            ((0.5 * r).cos(), (0.5 * r).sin() / r)
        };
        cpu_quat_normalize([w, phi[0] * s, phi[1] * s, phi[2] * s])
    }

    fn cpu_rotate_vec(q: [f64; 4], v: CpuVec3) -> CpuVec3 {
        let qv = CpuVec3([q[1], q[2], q[3]]);
        let t = qv.cross(v).scale(2.0);
        v.add(t.scale(q[0])).add(qv.cross(t))
    }

    fn cpu_j_left_t_mul(phi: CpuVec3, g_omega: CpuVec3) -> CpuVec3 {
        let r = phi.norm();
        let (c1, c2) = if r < 1e-4 {
            let r2 = r * r;
            (
                0.5 - r2 / 24.0 + (r2 * r2) / 720.0,
                1.0 / 6.0 - r2 / 120.0 + (r2 * r2) / 5040.0,
            )
        } else {
            let r2 = r * r;
            ((1.0 - r.cos()) / r2, (r - r.sin()) / (r2 * r))
        };
        let kg = phi.cross(g_omega);
        let k2g = phi.cross(kg);
        g_omega.sub(kg.scale(c1)).add(k2g.scale(c2))
    }

    struct CpuEvalOut {
        intra: f64,
        total: f64,
        grad_z: Vec<f64>,
        atom_coords: Vec<[f64; 3]>,
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_eval_chart_pose(
        header: &FdGridHeaderF32,
        grid_values: &[f32],
        ligand: &LocalOptLigandDesc,
        weights: &FdVinaWeightsF32,
        t0: [f64; 3],
        q0: [f64; 4],
        theta0: &[f64],
        z: &[f64],
    ) -> Option<CpuEvalOut> {
        cpu_eval_chart_pose_profile(
            CudaScoringProfile::Vina,
            header,
            grid_values,
            ligand,
            weights,
            t0,
            q0,
            theta0,
            z,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_eval_chart_pose_profile(
        profile: CudaScoringProfile,
        header: &FdGridHeaderF32,
        grid_values: &[f32],
        ligand: &LocalOptLigandDesc,
        weights: &FdVinaWeightsF32,
        t0: [f64; 3],
        q0: [f64; 4],
        theta0: &[f64],
        z: &[f64],
    ) -> Option<CpuEvalOut> {
        let num_atoms = ligand.atoms.len();
        let num_torsions = ligand.joints.len();
        let mut coords: Vec<CpuVec3> = ligand
            .atoms
            .iter()
            .map(|a| CpuVec3([f64::from(a.ref_x), f64::from(a.ref_y), f64::from(a.ref_z)]))
            .collect();

        for (j, joint) in ligand.joints.iter().enumerate() {
            let angle = theta0[j] + z[6 + j];
            if !angle.is_finite() {
                return None;
            }
            if angle != 0.0 {
                let p = coords[joint.parent_atom as usize];
                let c = coords[joint.child_atom as usize];
                let ax = c.sub(p);
                let len = ax.norm();
                if !len.is_finite() || len <= 1e-6 {
                    return None;
                }
                let u = ax.scale(1.0 / len);
                let (s, cc) = angle.sin_cos();
                let omc = 1.0 - cc;
                for &a_u32 in &joint.moving_atoms {
                    let a = a_u32 as usize;
                    let v = coords[a].sub(c);
                    coords[a] = c
                        .add(v.scale(cc))
                        .add(u.cross(v).scale(s))
                        .add(u.scale(u.dot(v) * omc));
                }
            }
        }

        let q_delta = cpu_quat_exp([z[3], z[4], z[5]])?;
        let q = cpu_quat_normalize(cpu_quat_mul(q_delta, q0))?;
        let pivot_ref = CpuVec3(ligand.pivot_ref.map(f64::from));
        let t = CpuVec3([t0[0] + z[0], t0[1] + z[1], t0[2] + z[2]]);
        let pivot_world = pivot_ref.add(t);
        for coord in &mut coords {
            let d = coord.sub(pivot_ref);
            *coord = cpu_rotate_vec(q, d).add(pivot_world);
        }

        let spacing = f64::from(header.spacing);
        let dims = [header.nx as usize, header.ny as usize, header.nz as usize];
        let origins = [
            f64::from(header.origin_x),
            f64::from(header.origin_y),
            f64::from(header.origin_z),
        ];
        let bmin = [
            f64::from(header.box_min_x),
            f64::from(header.box_min_y),
            f64::from(header.box_min_z),
        ];
        let bmax = [
            f64::from(header.box_max_x),
            f64::from(header.box_max_y),
            f64::from(header.box_max_z),
        ];
        let k_pen = f64::from(header.penalty_stiffness);

        let mut atom_grads = vec![CpuVec3::ZERO; num_atoms];
        let mut inter = 0.0f64;
        let mut box_pen = 0.0f64;

        for (i, atom) in ligand.atoms.iter().enumerate() {
            if atom.type_id == FD_NO_XS_TYPE {
                continue;
            }
            let p = coords[i].0;
            let u: [f64; 3] = std::array::from_fn(|axis| {
                ((p[axis] - origins[axis]) / spacing).clamp(0.0, (dims[axis] - 1) as f64)
            });
            let cell: [usize; 3] =
                std::array::from_fn(|axis| (u[axis].floor() as usize).min(dims[axis] - 2));
            let tf: [f64; 3] = std::array::from_fn(|axis| u[axis] - cell[axis] as f64);

            let mut e = 0.0f64;
            let mut dg = [0.0f64; 3];
            for dz in 0..2 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let bits = [dx, dy, dz];
                        let gz = atom.type_id as usize * dims[2] + cell[2] + dz;
                        let gy = gz * dims[1] + cell[1] + dy;
                        let corner = f64::from(grid_values[gy * dims[0] + cell[0] + dx]);
                        let b = [
                            if dx == 0 { 1.0 - tf[0] } else { tf[0] },
                            if dy == 0 { 1.0 - tf[1] } else { tf[1] },
                            if dz == 0 { 1.0 - tf[2] } else { tf[2] },
                        ];
                        e += corner * b[0] * b[1] * b[2];
                        for axis in 0..3 {
                            let upper = origins[axis] + spacing * (dims[axis] - 1) as f64;
                            if p[axis] >= origins[axis] && p[axis] <= upper {
                                dg[axis] += corner
                                    * if bits[axis] == 0 { -1.0 } else { 1.0 }
                                    * b[(axis + 1) % 3]
                                    * b[(axis + 2) % 3];
                            }
                        }
                    }
                }
            }
            let excess: [f64; 3] =
                std::array::from_fn(|axis| p[axis] - p[axis].clamp(bmin[axis], bmax[axis]));
            inter += e;
            box_pen += 0.5 * k_pen * excess.iter().map(|v| v * v).sum::<f64>();
            atom_grads[i] = CpuVec3([
                dg[0] / spacing + k_pen * excess[0],
                dg[1] / spacing + k_pen * excess[1],
                dg[2] / spacing + k_pen * excess[2],
            ]);
        }

        let mut intra = 0.0f64;
        for pair in &ligand.intra_pairs {
            let a = pair.atom_a as usize;
            let b = pair.atom_b as usize;
            let pa = coords[a];
            let pb = coords[b];
            let delta = pa.sub(pb);
            let r = delta.norm();
            if r == 0.0 || !r.is_finite() {
                return None;
            }
            if r < f64::from(weights.cutoff) {
                let d = r - f64::from(ligand.atoms[a].radius) - f64::from(ligand.atoms[b].radius);
                let (e, deriv) = crate::grid::cpu_pair_energy_deriv_f64(
                    profile,
                    d,
                    ligand.atoms[a].flags,
                    ligand.atoms[b].flags,
                    weights,
                );
                intra += e;
                let g = delta.scale(deriv / r);
                atom_grads[a] = atom_grads[a].add(g);
                atom_grads[b] = atom_grads[b].sub(g);
            }
        }

        let mut g_t = CpuVec3::ZERO;
        let mut g_omega = CpuVec3::ZERO;
        for i in 0..num_atoms {
            g_t = g_t.add(atom_grads[i]);
            g_omega = g_omega.add(coords[i].sub(pivot_world).cross(atom_grads[i]));
        }
        let g_phi = cpu_j_left_t_mul(CpuVec3([z[3], z[4], z[5]]), g_omega);
        let mut grad_z = vec![0.0f64; 6 + num_torsions];
        grad_z[0..3].copy_from_slice(&g_t.0);
        grad_z[3..6].copy_from_slice(&g_phi.0);

        for (j, joint) in ligand.joints.iter().enumerate() {
            let p = coords[joint.parent_atom as usize];
            let c = coords[joint.child_atom as usize];
            let ax = c.sub(p);
            let len = ax.norm();
            if !len.is_finite() || len <= 1e-6 {
                return None;
            }
            let u = ax.scale(1.0 / len);
            let mut torque = CpuVec3::ZERO;
            for &a_u32 in &joint.moving_atoms {
                let a = a_u32 as usize;
                torque = torque.add(coords[a].sub(c).cross(atom_grads[a]));
            }
            grad_z[6 + j] = u.dot(torque);
        }

        Some(CpuEvalOut {
            intra,
            total: inter + intra + box_pen,
            grad_z,
            atom_coords: coords.into_iter().map(|c| c.0).collect(),
        })
    }

    struct CpuOptResult {
        total: f64,
        iterations: u32,
        termination: LocalOptTermination,
        atom_coords: Vec<[f64; 3]>,
    }

    fn cpu_fp64_minimize_chart_bfgs(
        header: &FdGridHeaderF32,
        grid_values: &[f32],
        ligand: &LocalOptLigandDesc,
        weights: &FdVinaWeightsF32,
        pose: &LocalOptPoseF32,
        options: LocalOptOptions,
    ) -> CpuOptResult {
        cpu_fp64_minimize_chart_bfgs_profile(
            CudaScoringProfile::Vina,
            header,
            grid_values,
            ligand,
            weights,
            pose,
            options,
        )
    }

    fn cpu_fp64_minimize_chart_bfgs_profile(
        profile: CudaScoringProfile,
        header: &FdGridHeaderF32,
        grid_values: &[f32],
        ligand: &LocalOptLigandDesc,
        weights: &FdVinaWeightsF32,
        pose: &LocalOptPoseF32,
        options: LocalOptOptions,
    ) -> CpuOptResult {
        let dim = 6 + ligand.joints.len();
        let t0 = pose.translation.map(f64::from);
        let q0 = cpu_quat_normalize(pose.orientation.map(f64::from)).unwrap();
        let theta0: Vec<f64> = pose.torsions.iter().map(|&v| f64::from(v)).collect();
        let mut z = vec![0.0f64; dim];
        let mut h = vec![0.0f64; dim * dim];
        for i in 0..dim {
            h[i * dim + i] = 1.0;
        }
        let mut cur = cpu_eval_chart_pose_profile(
            profile,
            header,
            grid_values,
            ligand,
            weights,
            t0,
            q0,
            &theta0,
            &z,
        )
        .expect("initial evaluation must succeed");
        let mut iterations = 0u32;
        let mut evaluations = 1u32;
        let norm_fn = |v: &[f64]| v.iter().fold(0.0f64, |acc, x| acc.hypot(*x));
        let dot_fn = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();

        let termination = loop {
            let gn = norm_fn(&cur.grad_z);
            if gn <= f64::from(options.gradient_tolerance) {
                break LocalOptTermination::GradientConverged;
            }
            if iterations >= options.max_iterations {
                break LocalOptTermination::MaximumIterations;
            }
            if evaluations >= options.max_evaluations {
                break LocalOptTermination::MaximumEvaluations;
            }
            let mut dir = vec![0.0f64; dim];
            for i in 0..dim {
                dir[i] = -dot_fn(&h[i * dim..(i + 1) * dim], &cur.grad_z);
            }
            let mut dd = dot_fn(&cur.grad_z, &dir);
            if !dir.iter().all(|v| v.is_finite()) || !dd.is_finite() || dd >= 0.0 {
                h.fill(0.0);
                for i in 0..dim {
                    h[i * dim + i] = 1.0;
                    dir[i] = -cur.grad_z[i];
                }
                dd = dot_fn(&cur.grad_z, &dir);
            }
            let mut step = f64::from(options.initial_step);
            let mut accepted: Option<(Vec<f64>, CpuEvalOut)> = None;
            for _ in 0..options.max_line_search_steps {
                if step < f64::from(options.min_step) || evaluations >= options.max_evaluations {
                    break;
                }
                let trial: Vec<f64> = z.iter().zip(&dir).map(|(zi, di)| zi + step * di).collect();
                let phi_norm =
                    (trial[3] * trial[3] + trial[4] * trial[4] + trial[5] * trial[5]).sqrt();
                if trial.iter().all(|v| v.is_finite())
                    && trial != z
                    && phi_norm.is_finite()
                    && phi_norm < f64::from(options.max_chart_rotation_rad)
                {
                    evaluations += 1;
                    if let Some(cand) = cpu_eval_chart_pose_profile(
                        profile,
                        header,
                        grid_values,
                        ligand,
                        weights,
                        t0,
                        q0,
                        &theta0,
                        &trial,
                    ) {
                        let bound = cur.total + f64::from(options.armijo_c1) * step * dd;
                        if cand.total <= bound {
                            accepted = Some((trial, cand));
                            break;
                        }
                    }
                }
                step *= f64::from(options.backtrack_factor);
            }
            let Some((z_new, eval_new)) = accepted else {
                break if evaluations >= options.max_evaluations {
                    LocalOptTermination::MaximumEvaluations
                } else {
                    LocalOptTermination::LineSearchFailed
                };
            };
            let s: Vec<f64> = z_new.iter().zip(&z).map(|(a, b)| a - b).collect();
            let y: Vec<f64> = eval_new
                .grad_z
                .iter()
                .zip(&cur.grad_z)
                .map(|(a, b)| a - b)
                .collect();
            let ys = dot_fn(&y, &s);
            let floor = 1e-12 * norm_fn(&s) * norm_fn(&y);
            if !ys.is_finite() || !floor.is_finite() || ys <= floor {
                h.fill(0.0);
                for i in 0..dim {
                    h[i * dim + i] = 1.0;
                }
            } else {
                let mut hy = vec![0.0f64; dim];
                for i in 0..dim {
                    hy[i] = dot_fn(&h[i * dim..(i + 1) * dim], &y);
                }
                let yhy = dot_fn(&y, &hy);
                let coeff = (1.0 + yhy / ys) / ys;
                for i in 0..dim {
                    for j in 0..dim {
                        h[i * dim + j] += coeff * s[i] * s[j] - (hy[i] * s[j] + s[i] * hy[j]) / ys;
                    }
                }
            }
            z = z_new;
            cur = eval_new;
            iterations += 1;
        };

        CpuOptResult {
            total: cur.total,
            iterations,
            termination,
            atom_coords: cur.atom_coords,
        }
    }

    /// FP64 mirror of the OPT-01/02/03 device kernels, structured like the
    /// `fd-optim` references (FP64 curvature floor `1e-12` for OPT-01) and the
    /// device chart domain (`|phi| < max_chart_rotation_rad`).
    #[allow(clippy::too_many_arguments)]
    fn cpu_fp64_minimize_variant(
        profile: CudaScoringProfile,
        variant: CudaLocalOptimizerVariant,
        params: LocalOptVariantParams,
        header: &FdGridHeaderF32,
        grid_values: &[f32],
        ligand: &LocalOptLigandDesc,
        weights: &FdVinaWeightsF32,
        pose: &LocalOptPoseF32,
        options: LocalOptOptions,
    ) -> CpuOptResult {
        let dim = 6 + ligand.joints.len();
        let t0 = pose.translation.map(f64::from);
        let q0 = cpu_quat_normalize(pose.orientation.map(f64::from)).unwrap();
        let theta0: Vec<f64> = pose.torsions.iter().map(|&v| f64::from(v)).collect();
        let eval = |z: &[f64]| {
            cpu_eval_chart_pose_profile(
                profile,
                header,
                grid_values,
                ligand,
                weights,
                t0,
                q0,
                &theta0,
                z,
            )
        };
        let max_phi = f64::from(options.max_chart_rotation_rad);
        let in_chart = |z: &[f64]| {
            let n = (z[3] * z[3] + z[4] * z[4] + z[5] * z[5]).sqrt();
            z.iter().all(|v| v.is_finite()) && n.is_finite() && n < max_phi
        };
        let norm_fn = |v: &[f64]| v.iter().fold(0.0f64, |acc, x| acc.hypot(*x));
        let dot_fn = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let gtol = f64::from(options.gradient_tolerance);

        let mut z = vec![0.0f64; dim];
        let mut cur = eval(&z).expect("initial evaluation must succeed");
        let mut iterations = 0u32;
        let mut evaluations = 1u32;
        let stop = |cur: &CpuEvalOut, it: u32, ev: u32| {
            if norm_fn(&cur.grad_z) <= gtol {
                Some(LocalOptTermination::GradientConverged)
            } else if it >= options.max_iterations {
                Some(LocalOptTermination::MaximumIterations)
            } else if ev >= options.max_evaluations {
                Some(LocalOptTermination::MaximumEvaluations)
            } else {
                None
            }
        };

        let (out, termination) = match variant {
            CudaLocalOptimizerVariant::Opt00Bfgs => {
                return cpu_fp64_minimize_chart_bfgs_profile(
                    profile,
                    header,
                    grid_values,
                    ligand,
                    weights,
                    pose,
                    options,
                );
            }
            CudaLocalOptimizerVariant::Opt01Lbfgs
            | CudaLocalOptimizerVariant::Opt02CautiousLbfgs => {
                let cautious = variant == CudaLocalOptimizerVariant::Opt02CautiousLbfgs;
                let m = params.lbfgs_history as usize;
                let mut hist: VecDeque<(Vec<f64>, Vec<f64>, f64)> = VecDeque::new();
                let termination = loop {
                    if let Some(t) = stop(&cur, iterations, evaluations) {
                        break t;
                    }
                    // Two-loop recursion, oldest pair first in `hist`.
                    let mut q = cur.grad_z.clone();
                    let mut alphas = vec![0.0f64; hist.len()];
                    for (i, (s, y, rho)) in hist.iter().enumerate().rev() {
                        alphas[i] = rho * dot_fn(s, &q);
                        for k in 0..dim {
                            q[k] -= alphas[i] * y[k];
                        }
                    }
                    let gamma = hist
                        .back()
                        .map(|(s, y, _)| dot_fn(s, y) / dot_fn(y, y))
                        .filter(|g| g.is_finite() && *g > 0.0)
                        .unwrap_or(1.0);
                    q.iter_mut().for_each(|v| *v *= gamma);
                    for (i, (s, y, rho)) in hist.iter().enumerate() {
                        let beta = rho * dot_fn(y, &q);
                        for k in 0..dim {
                            q[k] += s[k] * (alphas[i] - beta);
                        }
                    }
                    let mut p: Vec<f64> = q.iter().map(|v| -v).collect();
                    let mut slope = dot_fn(&cur.grad_z, &p);
                    if !p.iter().all(|v| v.is_finite()) || !slope.is_finite() || slope >= 0.0 {
                        hist.clear();
                        p = cur.grad_z.iter().map(|g| -g).collect();
                        slope = dot_fn(&cur.grad_z, &p);
                    }
                    assert!(slope.is_finite() && slope < 0.0);
                    let mut step = f64::from(options.initial_step);
                    let mut lo = 0.0f64;
                    let mut hi: Option<f64> = None;
                    let mut accepted: Option<(Vec<f64>, CpuEvalOut)> = None;
                    let mut best: Option<(Vec<f64>, CpuEvalOut)> = None;
                    for _ in 0..options.max_line_search_steps {
                        if step < f64::from(options.min_step)
                            || evaluations >= options.max_evaluations
                        {
                            break;
                        }
                        let trial: Vec<f64> =
                            z.iter().zip(&p).map(|(zi, di)| zi + step * di).collect();
                        let unchanged = trial == z;
                        let mut armijo = false;
                        if in_chart(&trial) && !unchanged {
                            evaluations += 1;
                            if let Some(cand) = eval(&trial) {
                                let bound = cur.total + f64::from(options.armijo_c1) * step * slope;
                                armijo = cand.total <= bound;
                                if armijo {
                                    if !cautious
                                        || dot_fn(&cand.grad_z, &p)
                                            >= f64::from(params.curvature_c2) * slope
                                    {
                                        accepted = Some((trial, cand));
                                        break;
                                    }
                                    if best.as_ref().is_none_or(|b| cand.total < b.1.total) {
                                        best = Some((trial, cand));
                                    }
                                }
                            }
                        }
                        if !cautious {
                            step *= f64::from(options.backtrack_factor);
                            continue;
                        }
                        if armijo || unchanged {
                            lo = step;
                        } else {
                            hi = Some(step);
                        }
                        let next = match hi {
                            Some(upper) => lo + (upper - lo) * 0.5,
                            None => (step * 2.0).min(f64::from(params.max_step)),
                        };
                        if next == step || hi.is_some_and(|upper| next == lo || next == upper) {
                            break;
                        }
                        step = next;
                    }
                    let Some((z_new, eval_new)) = accepted.or(best) else {
                        break if evaluations >= options.max_evaluations {
                            LocalOptTermination::MaximumEvaluations
                        } else {
                            LocalOptTermination::LineSearchFailed
                        };
                    };
                    let s: Vec<f64> = z_new.iter().zip(&z).map(|(a, b)| a - b).collect();
                    let y: Vec<f64> = eval_new
                        .grad_z
                        .iter()
                        .zip(&cur.grad_z)
                        .map(|(a, b)| a - b)
                        .collect();
                    let sy = dot_fn(&s, &y);
                    let floor = if cautious {
                        f64::from(params.cautious_eps) * norm_fn(&cur.grad_z) * norm_fn(&s).powi(2)
                    } else {
                        1e-12 * norm_fn(&s) * norm_fn(&y)
                    };
                    if sy.is_finite() && floor.is_finite() && sy > floor && (1.0 / sy).is_finite() {
                        if hist.len() == m {
                            hist.pop_front();
                        }
                        hist.push_back((s, y, 1.0 / sy));
                    }
                    z = z_new;
                    cur = eval_new;
                    iterations += 1;
                };
                (cur, termination)
            }
            CudaLocalOptimizerVariant::Opt03Adadelta => {
                let rho = f64::from(params.adadelta_rho);
                let eps = f64::from(params.adadelta_eps);
                let cap = f64::from(params.adadelta_max_step_norm);
                let mut eg = vec![0.0f64; dim];
                let mut edx = vec![0.0f64; dim];
                let mut best_norm = norm_fn(&cur.grad_z);
                let mut best = eval(&z).unwrap();
                let termination = loop {
                    if let Some(t) = stop(&cur, iterations, evaluations) {
                        break t;
                    }
                    let mut delta: Vec<f64> = (0..dim)
                        .map(|k| {
                            eg[k] = rho * eg[k] + (1.0 - rho) * cur.grad_z[k].powi(2);
                            -((edx[k] + eps) / (eg[k] + eps)).sqrt() * cur.grad_z[k]
                        })
                        .collect();
                    let size = norm_fn(&delta);
                    if !size.is_finite() {
                        break LocalOptTermination::LineSearchFailed;
                    }
                    if size > cap {
                        delta.iter_mut().for_each(|d| *d *= cap / size);
                    }
                    let trial: Vec<f64> = z.iter().zip(&delta).map(|(a, b)| a + b).collect();
                    if !in_chart(&trial) || trial == z {
                        break LocalOptTermination::LineSearchFailed;
                    }
                    evaluations += 1;
                    let Some(cand) = eval(&trial) else {
                        break LocalOptTermination::LineSearchFailed;
                    };
                    for k in 0..dim {
                        edx[k] = rho * edx[k] + (1.0 - rho) * delta[k] * delta[k];
                    }
                    z = trial;
                    cur = cand;
                    iterations += 1;
                    let n = norm_fn(&cur.grad_z);
                    if cur.total < best.total || (cur.total == best.total && n < best_norm) {
                        best = eval(&z).unwrap();
                        best_norm = n;
                    }
                };
                let termination =
                    if termination == LocalOptTermination::GradientConverged && best_norm > gtol {
                        LocalOptTermination::BestStateNotConverged
                    } else if best_norm <= gtol {
                        LocalOptTermination::GradientConverged
                    } else {
                        termination
                    };
                (best, termination)
            }
        };

        CpuOptResult {
            total: out.total,
            iterations,
            termination,
            atom_coords: out.atom_coords,
        }
    }

    fn build_synthetic_grid() -> (FdGridHeaderF32, Vec<f32>) {
        let header = FdGridHeaderF32 {
            origin_x: -4.0,
            origin_y: -4.0,
            origin_z: -4.0,
            spacing: 0.5,
            nx: 17,
            ny: 17,
            nz: 17,
            num_types: 19,
            box_min_x: -4.0,
            box_min_y: -4.0,
            box_min_z: -4.0,
            box_max_x: 4.0,
            box_max_y: 4.0,
            box_max_z: 4.0,
            penalty_stiffness: 100.0,
        };
        let node_count = (header.nx * header.ny * header.nz) as usize;
        let mut values = vec![0.0f32; 19 * node_count];
        for t in 0..19usize {
            let w_t = 1.0 + 0.05 * t as f64;
            for k in 0..header.nz as usize {
                let z = f64::from(header.origin_z) + k as f64 * f64::from(header.spacing);
                for j in 0..header.ny as usize {
                    let y = f64::from(header.origin_y) + j as f64 * f64::from(header.spacing);
                    for i in 0..header.nx as usize {
                        let x = f64::from(header.origin_x) + i as f64 * f64::from(header.spacing);
                        // Smooth anisotropic quadratic bowl around (0.3, -0.2, 0.4)
                        let dx = x - 0.3;
                        let dy = y + 0.2;
                        let dz = z - 0.4;
                        let val = w_t * (0.4 * dx * dx + 0.7 * dy * dy + 0.5 * dz * dz) - 1.2;
                        values[t * node_count
                            + (k * header.ny as usize + j) * header.nx as usize
                            + i] = val as f32;
                    }
                }
            }
        }
        (header, values)
    }

    #[test]
    fn cpu_fp64_chart_gradient_matches_finite_differences() {
        let (header, grid_values) = build_synthetic_grid();
        let lig = sample_ligand();
        let weights = default_weights();
        let t0 = [0.4, -0.3, 0.2];
        let q0 = cpu_quat_normalize([0.9, 0.2, -0.3, 0.2]).unwrap();
        let theta0 = [0.3, -0.4];
        // Nonzero phi inside chart tests J_left(phi)^T * g_omega!
        let z = [0.25, -0.15, 0.1, 0.42, -0.31, 0.27, 0.35, -0.22];
        let eval = cpu_eval_chart_pose(&header, &grid_values, &lig, &weights, t0, q0, &theta0, &z)
            .unwrap();
        let h = 1e-6;
        for k in 0..z.len() {
            let mut zp = z;
            let mut zm = z;
            zp[k] += h;
            zm[k] -= h;
            let ep =
                cpu_eval_chart_pose(&header, &grid_values, &lig, &weights, t0, q0, &theta0, &zp)
                    .unwrap()
                    .total;
            let em =
                cpu_eval_chart_pose(&header, &grid_values, &lig, &weights, t0, q0, &theta0, &zm)
                    .unwrap()
                    .total;
            let fd = (ep - em) / (2.0 * h);
            assert!(
                (fd - eval.grad_z[k]).abs() < 1e-6,
                "param {k}: analytic {} vs fd {fd}",
                eval.grad_z[k]
            );
        }
    }

    // Minimal fixture loader for real 3PTB and 10GS complexes (for test comparison)
    fn assign_fixture_xs_types(ad_types: &[&str], bonds: &[(usize, usize)]) -> Vec<Option<u32>> {
        let mut has_hetero = vec![false; ad_types.len()];
        let mut has_hd = vec![false; ad_types.len()];
        for &(a, b) in bonds {
            for (atom, neigh) in [(a, ad_types[b]), (b, ad_types[a])] {
                if !matches!(neigh, "C" | "A" | "H" | "HD") {
                    has_hetero[atom] = true;
                }
                if neigh == "HD" {
                    has_hd[atom] = true;
                }
            }
        }
        ad_types
            .iter()
            .enumerate()
            .map(|(i, &ad)| {
                let d = has_hd[i];
                Some(match ad {
                    "C" | "A" => {
                        if has_hetero[i] {
                            1
                        } else {
                            0
                        }
                    }
                    "N" => {
                        if d {
                            3
                        } else {
                            2
                        }
                    }
                    "NA" => {
                        if d {
                            5
                        } else {
                            4
                        }
                    }
                    "O" => {
                        if d {
                            7
                        } else {
                            6
                        }
                    }
                    "OA" => {
                        if d {
                            9
                        } else {
                            8
                        }
                    }
                    "S" | "SA" => 10,
                    "P" => 11,
                    "F" => 12,
                    "Cl" => 13,
                    "Br" => 14,
                    "I" => 15,
                    "Si" => 16,
                    "At" => 17,
                    "Mg" | "Mn" | "Zn" | "Ca" | "Fe" => 18,
                    "H" | "HD" => return None,
                    other => panic!("unexpected AD type {other}"),
                })
            })
            .collect()
    }

    pub(crate) struct ParsedFixtureComplex {
        pub(crate) header: FdGridHeaderF32,
        pub(crate) grid_values: Vec<f32>,
        pub(crate) ligand: LocalOptLigandDesc,
        pub(crate) receptor_sites: Vec<FdAtomSiteF32>,
    }

    fn parse_pdbqt_atoms(pdbqt: &str) -> Vec<(u32, [f64; 3], &str)> {
        let mut atoms = Vec::new();
        for line in pdbqt.lines() {
            if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
                let serial: u32 = line[6..11].trim().parse().unwrap();
                let x: f64 = line[30..38].trim().parse().unwrap();
                let y: f64 = line[38..46].trim().parse().unwrap();
                let z: f64 = line[46..54].trim().parse().unwrap();
                let ad = line[77..].trim();
                atoms.push((serial, [x, y, z], ad));
            }
        }
        atoms
    }

    fn parse_fdmol_bonds(
        fdmol: &str,
        serial_to_idx: &BTreeMap<u32, usize>,
    ) -> Vec<(usize, usize, bool)> {
        let mut bonds = Vec::new();
        for line in fdmol.lines() {
            if let Some(rest) = line.strip_prefix("bond ") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                let a = serial_to_idx[&parts[0].parse::<u32>().unwrap()];
                let b = serial_to_idx[&parts[1].parse::<u32>().unwrap()];
                let rot = parts.contains(&"rotatable=true");
                bonds.push((a, b, rot));
            }
        }
        bonds
    }

    fn parse_ligand_branches(
        pdbqt: &str,
        serial_to_idx: &BTreeMap<u32, usize>,
    ) -> (Vec<usize>, Vec<TorsionJointDesc>) {
        let mut root_atoms = Vec::new();
        let mut in_root = false;
        let mut stack: Vec<(u32, u32, Vec<u32>)> = Vec::new();
        let mut joints_raw: Vec<(usize, u32, u32, Vec<u32>)> = Vec::new();

        for line in pdbqt.lines() {
            let trimmed = line.trim();
            if trimmed == "ROOT" {
                in_root = true;
            } else if trimmed == "ENDROOT" {
                in_root = false;
            } else if let Some(rest) = trimmed.strip_prefix("BRANCH ") {
                let nums: Vec<u32> = rest
                    .split_whitespace()
                    .map(|s| s.parse().unwrap())
                    .collect();
                let slot = joints_raw.len();
                joints_raw.push((slot, nums[0], nums[1], Vec::new()));
                stack.push((nums[0], nums[1], Vec::new()));
            } else if trimmed.starts_with("ENDBRANCH ") {
                let (_, _, subtree) = stack.pop().unwrap();
                let child_serial = trimmed
                    .split_whitespace()
                    .nth(2)
                    .unwrap()
                    .parse::<u32>()
                    .unwrap();
                if let Some(entry) = joints_raw
                    .iter_mut()
                    .rev()
                    .find(|j| j.2 == child_serial && j.3.is_empty())
                {
                    entry.3 = subtree.clone();
                }
                if let Some(parent) = stack.last_mut() {
                    parent.2.extend(subtree);
                }
            } else if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
                let serial: u32 = line[6..11].trim().parse().unwrap();
                let idx = serial_to_idx[&serial];
                if in_root {
                    root_atoms.push(idx);
                }
                if let Some(top) = stack.last_mut() {
                    top.2.push(idx as u32);
                }
            }
        }
        let joints = joints_raw
            .into_iter()
            .map(|(_, ps, cs, mut moving)| {
                moving.sort_unstable();
                moving.dedup();
                TorsionJointDesc {
                    parent_atom: serial_to_idx[&ps] as u32,
                    child_atom: serial_to_idx[&cs] as u32,
                    moving_atoms: moving,
                }
            })
            .collect();
        (root_atoms, joints)
    }

    /// Parse a fixture complex with `profile` XS radii and build its grid with
    /// [`crate::grid::cpu_build_grid_f64`] (FP64, one FP32 store).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_fixture_complex(
        profile: CudaScoringProfile,
        rec_fdmol: &str,
        rec_pdbqt: &str,
        lig_fdmol: &str,
        lig_pdbqt: &str,
        center: [f64; 3],
        size: [f64; 3],
        spacing: f64,
    ) -> ParsedFixtureComplex {
        // Parse receptor
        let rec_atoms = parse_pdbqt_atoms(rec_pdbqt);
        let rec_map: BTreeMap<u32, usize> = rec_atoms
            .iter()
            .enumerate()
            .map(|(i, (s, _, _))| (*s, i))
            .collect();
        let rec_bonds: Vec<(usize, usize)> = parse_fdmol_bonds(rec_fdmol, &rec_map)
            .into_iter()
            .map(|(a, b, _)| (a, b))
            .collect();
        let rec_ad: Vec<&str> = rec_atoms.iter().map(|a| a.2).collect();
        let rec_xs = assign_fixture_xs_types(&rec_ad, &rec_bonds);
        let receptor_sites: Vec<FdAtomSiteF32> = rec_atoms
            .iter()
            .zip(&rec_xs)
            .filter_map(|((_, pos, _), xs)| {
                xs.map(|t| profile.xs_site(t, pos.map(|v| v as f32)).unwrap())
            })
            .collect();

        // Parse ligand
        let lig_atoms = parse_pdbqt_atoms(lig_pdbqt);
        let lig_map: BTreeMap<u32, usize> = lig_atoms
            .iter()
            .enumerate()
            .map(|(i, (s, _, _))| (*s, i))
            .collect();
        let lig_bonds_full = parse_fdmol_bonds(lig_fdmol, &lig_map);
        let lig_bonds: Vec<(usize, usize)> =
            lig_bonds_full.iter().map(|&(a, b, _)| (a, b)).collect();
        let lig_ad: Vec<&str> = lig_atoms.iter().map(|a| a.2).collect();
        let lig_xs = assign_fixture_xs_types(&lig_ad, &lig_bonds);
        let (root_atoms, joints) = parse_ligand_branches(lig_pdbqt, &lig_map);

        // Build pivot matching PreparedMolecule::to_kinematics
        let mut pivot = [0.0f64; 3];
        for &idx in &root_atoms {
            for (axis, p) in pivot.iter_mut().enumerate() {
                *p += lig_atoms[idx].1[axis];
            }
        }
        for p in &mut pivot {
            *p /= root_atoms.len() as f64;
        }

        // Compute exclusions matching PreparedMolecule::is_excluded_intra_pair
        let n = lig_atoms.len();
        let mut adj = vec![Vec::new(); n];
        let mut rot_set = BTreeSet::new();
        for &(a, b, rot) in &lig_bonds_full {
            adj[a].push(b);
            adj[b].push(a);
            if rot {
                rot_set.insert((a.min(b), a.max(b)));
            }
        }
        // 1-2, 1-3, 1-4 exclusions
        let mut excluded_1_4 = BTreeSet::new();
        for src in 0..n {
            let mut dist = BTreeMap::from([(src, 0u8)]);
            let mut q = VecDeque::from([(src, 0u8)]);
            while let Some((u, d)) = q.pop_front() {
                if d == 3 {
                    continue;
                }
                for &v in &adj[u] {
                    dist.entry(v).or_insert_with(|| {
                        q.push_back((v, d + 1));
                        d + 1
                    });
                }
            }
            for (dst, _) in dist {
                if dst > src {
                    excluded_1_4.insert((src, dst));
                }
            }
        }
        // Rigid fragments
        let mut frag = vec![usize::MAX; n];
        let mut frag_id = 0usize;
        for start in 0..n {
            if frag[start] != usize::MAX {
                continue;
            }
            let mut q = VecDeque::from([start]);
            frag[start] = frag_id;
            while let Some(u) = q.pop_front() {
                for &v in &adj[u] {
                    if !rot_set.contains(&(u.min(v), u.max(v))) && frag[v] == usize::MAX {
                        frag[v] = frag_id;
                        q.push_back(v);
                    }
                }
            }
            frag_id += 1;
        }

        let mut intra_pairs = Vec::new();
        for a in 0..n {
            if lig_xs[a].is_none() {
                continue;
            }
            for b in (a + 1)..n {
                if lig_xs[b].is_none() {
                    continue;
                }
                let is_fixed_dist = !joints.iter().any(|jt| {
                    let moves = |idx: u32| jt.moving_atoms.contains(&idx);
                    let on_axis = |idx: u32| idx == jt.parent_atom || idx == jt.child_atom;
                    moves(a as u32) != moves(b as u32) && !on_axis(a as u32) && !on_axis(b as u32)
                });
                if !excluded_1_4.contains(&(a, b)) && frag[a] != frag[b] && !is_fixed_dist {
                    intra_pairs.push(FdIntraPairU32 {
                        atom_a: a as u32,
                        atom_b: b as u32,
                    });
                }
            }
        }

        let atoms: Vec<FdLocalOptAtomF32> = lig_atoms
            .iter()
            .zip(&lig_xs)
            .map(|((_, pos, _), xs)| match xs {
                Some(t) => {
                    let radius = profile.xs_radius(*t).unwrap();
                    let flags = CudaScoringProfile::xs_flags(*t).unwrap();
                    FdLocalOptAtomF32 {
                        ref_x: pos[0] as f32,
                        ref_y: pos[1] as f32,
                        ref_z: pos[2] as f32,
                        radius,
                        type_id: *t,
                        flags,
                        _pad0: 0,
                        _pad1: 0,
                    }
                }
                None => FdLocalOptAtomF32 {
                    ref_x: pos[0] as f32,
                    ref_y: pos[1] as f32,
                    ref_z: pos[2] as f32,
                    radius: 0.0,
                    type_id: FD_NO_XS_TYPE,
                    flags: 0,
                    _pad0: 0,
                    _pad1: 0,
                },
            })
            .collect();

        let origin = [
            center[0] - 0.5 * size[0],
            center[1] - 0.5 * size[1],
            center[2] - 0.5 * size[2],
        ];
        let nodes = [
            (size[0] / spacing).ceil().max(1.0) as usize + 1,
            (size[1] / spacing).ceil().max(1.0) as usize + 1,
            (size[2] / spacing).ceil().max(1.0) as usize + 1,
        ];
        let header = FdGridHeaderF32 {
            origin_x: origin[0] as f32,
            origin_y: origin[1] as f32,
            origin_z: origin[2] as f32,
            spacing: spacing as f32,
            nx: nodes[0] as u32,
            ny: nodes[1] as u32,
            nz: nodes[2] as u32,
            num_types: 19,
            box_min_x: origin[0] as f32,
            box_min_y: origin[1] as f32,
            box_min_z: origin[2] as f32,
            box_max_x: (origin[0] + size[0]) as f32,
            box_max_y: (origin[1] + size[1]) as f32,
            box_max_z: (origin[2] + size[2]) as f32,
            penalty_stiffness: 1000.0,
        };
        let grid_values: Vec<f32> = crate::grid::cpu_build_grid_f64(
            profile,
            &header,
            &receptor_sites,
            &profile.default_weights(),
        )
        .into_iter()
        .map(|v| v as f32)
        .collect();

        ParsedFixtureComplex {
            header,
            grid_values,
            receptor_sites,
            ligand: LocalOptLigandDesc {
                atoms,
                pivot_ref: pivot.map(|v| v as f32),
                joints,
                intra_pairs,
            },
        }
    }

    fn heavy_atom_rmsd(ligand: &LocalOptLigandDesc, a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
        let mut sq = 0.0f64;
        let mut count = 0usize;
        for (i, atom) in ligand.atoms.iter().enumerate() {
            if atom.type_id != FD_NO_XS_TYPE {
                let d2 = (0..3).map(|k| (a[i][k] - b[i][k]).powi(2)).sum::<f64>();
                sq += d2;
                count += 1;
            }
        }
        (sq / count as f64).sqrt()
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_gpu_local_opt_reuses_staging_across_batch_sizes_and_errors() {
        use crate::GridKernelMapping::{BlockPerPose, ThreadPerPose, WarpPerPose};
        use CudaLocalOptimizerVariant as V;

        let (header, values) = build_synthetic_grid();
        let grid = GpuReceptorGrid::upload(0, header, &values).unwrap();
        let weights = default_weights();
        let params = LocalOptVariantParams::default();
        let options = LocalOptOptions {
            max_iterations: 3,
            ..LocalOptOptions::default()
        };
        let capacity = 9;
        let flexible = sample_ligand();
        let rigid = LocalOptLigandDesc {
            joints: Vec::new(),
            ..flexible.clone()
        };

        for ligand in [&flexible, &rigid] {
            let poses = wave_poses(capacity + 1, ligand.joints.len(), 0.8, 0.3, 0.5);
            let mut workspace =
                GpuLocalOptWorkspace::new(&grid, ligand, weights, capacity).unwrap();
            assert!(matches!(
                workspace.minimize_batch(&grid, &poses, options),
                Err(CudaError::InvalidInput(
                    "pose batch exceeds workspace max_batch_size"
                ))
            ));
            for mapping in [ThreadPerPose, WarpPerPose, BlockPerPose] {
                for variant in V::ALL {
                    let mut run = |batch: &[LocalOptPoseF32]| {
                        workspace.minimize_batch_with_variant_and_mapping(
                            &grid, variant, mapping, batch, options, params,
                        )
                    };
                    if mapping != ThreadPerPose
                        && matches!(variant, V::Opt02CautiousLbfgs | V::Opt03Adadelta)
                    {
                        assert!(matches!(
                            run(&poses[..capacity]),
                            Err(CudaError::InvalidInput(_))
                        ));
                        continue;
                    }
                    let expected = run(&poses[..capacity]).unwrap();
                    assert_eq!(expected.results.len(), capacity);
                    for span in [8..9, 2..7, 0..1, 0..capacity] {
                        let mut invalid = poses[span.start].clone();
                        invalid.torsions.push(0.0);
                        assert!(matches!(
                            run(&[invalid]),
                            Err(CudaError::InvalidInput(
                                "pose torsions must match joint count and be finite"
                            ))
                        ));
                        let actual = run(&poses[span.clone()]).unwrap();
                        assert_eq!(
                            actual.results, expected.results[span],
                            "{variant:?} {mapping:?}"
                        );
                        for ms in [
                            actual.timing.htod_ms,
                            actual.timing.kernel_ms,
                            actual.timing.dtoh_ms,
                            actual.timing.total_ms,
                        ] {
                            assert!(ms.is_finite() && ms >= 0.0);
                        }
                    }
                }
            }
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_gpu_local_opt_allocates_the_block_index_once_on_block_use() {
        use crate::driver::copy_trace::take_activity;
        use crate::GridKernelMapping::{BlockPerPose, ThreadPerPose};

        let (header, values) = build_synthetic_grid();
        let grid = GpuReceptorGrid::upload(0, header, &values).unwrap();
        let ligand = sample_ligand();
        let poses = wave_poses(2, ligand.joints.len(), 0.8, 0.3, 0.5);
        let index_bytes = 4 * (ligand.atoms.len() + 1 + 2 * ligand.intra_pairs.len());

        for reserve in [false, true] {
            let mut workspace =
                GpuLocalOptWorkspace::new(&grid, &ligand, default_weights(), 2).unwrap();
            let run = |workspace: &mut GpuLocalOptWorkspace, mapping| {
                workspace
                    .minimize_batch_with_variant_and_mapping(
                        &grid,
                        CudaLocalOptimizerVariant::Opt00Bfgs,
                        mapping,
                        &poses,
                        LocalOptOptions::default(),
                        LocalOptVariantParams::default(),
                    )
                    .unwrap();
            };
            let _ = take_activity();
            run(&mut workspace, ThreadPerPose);
            assert_eq!(take_activity().device_allocations, 0);

            if reserve {
                workspace.reserve_block_index().unwrap();
            } else {
                run(&mut workspace, BlockPerPose);
            }
            let first = take_activity();
            assert_eq!(
                (first.device_allocations, first.device_bytes),
                (1, index_bytes)
            );

            workspace.reserve_block_index().unwrap();
            run(&mut workspace, BlockPerPose);
            // A reserved index is not bound to the other mappings.
            run(&mut workspace, ThreadPerPose);
            assert_eq!(take_activity().device_allocations, 0);
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_gpu_local_opt_drains_partial_transfer_and_pending_drop() {
        let (header, values) = build_synthetic_grid();
        let grid = GpuReceptorGrid::upload(0, header, &values).unwrap();
        let ligand = sample_ligand();
        let mut workspace =
            GpuLocalOptWorkspace::new(&grid, &ligand, default_weights(), 1).unwrap();
        let cuda = workspace.cuda.as_mut().unwrap();
        let expected = FdVec3F32 {
            x: 1.25,
            y: -0.5,
            z: 0.125,
            _pad: 0.0,
        };
        cuda.pinned_in_trans.as_mut_slice().unwrap()[0] = expected;
        let partial_transfer = (|| {
            cuda.grid_in_flight = Some(grid.buffer_lease());
            let _pending = LocalOptInFlight {
                stream: &cuda.stream,
                pending: &mut cuda.grid_in_flight,
            };
            cuda.in_trans
                .copy_from_pinned_async(&cuda.pinned_in_trans, 1, &cuda.stream)?;
            cuda.in_trans
                .copy_to_pinned_async(&mut cuda.pinned_out_trans, 1, &cuda.stream)?;
            cuda.in_trans
                .copy_to_pinned_async(&mut cuda.pinned_out_trans, 2, &cuda.stream)
        })();
        assert!(matches!(
            partial_transfer,
            Err(CudaError::InvalidInput("copy exceeds buffer"))
        ));
        assert!(cuda.grid_in_flight.is_none());
        assert_eq!(cuda.pinned_out_trans.as_slice().unwrap()[0], expected);

        let poses = wave_poses(1, ligand.joints.len(), 0.8, 0.3, 0.5);
        workspace
            .minimize_batch(&grid, &poses, LocalOptOptions::default())
            .unwrap();
        let cuda = workspace.cuda.as_mut().unwrap();
        cuda.grid_in_flight = Some(grid.buffer_lease());
        cuda.in_trans
            .copy_to_pinned_async(&mut cuda.pinned_out_trans, 1, &cuda.stream)
            .unwrap();
        drop(grid);
        drop(workspace);
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_gpu_local_opt_terminal_session_refuses_new_work_and_can_drain() {
        let (header, values) = build_synthetic_grid();
        let grid = GpuReceptorGrid::upload(0, header, &values).unwrap();
        let ligand = sample_ligand();
        let weights = default_weights();
        let mut workspace = GpuLocalOptWorkspace::new(&grid, &ligand, weights, 1).unwrap();
        let poses = wave_poses(1, ligand.joints.len(), 0.8, 0.3, 0.5);
        let completion = crate::CudaEvent::create(std::sync::Arc::clone(grid.context())).unwrap();
        completion
            .record(&workspace.cuda.as_ref().unwrap().stream)
            .unwrap();
        grid.context().stop_submissions();
        let invalid = "CUDA session is unusable after a failed synchronization";
        assert!(matches!(
            GpuLocalOptWorkspace::new(&grid, &ligand, weights, 1),
            Err(CudaError::InvalidInput(message)) if message == invalid
        ));
        assert!(matches!(
            workspace.minimize_batch(&grid, &poses, LocalOptOptions::default()),
            Err(CudaError::InvalidInput(message)) if message == invalid
        ));
        let cuda = workspace.cuda.as_ref().unwrap();
        assert!(cuda.grid_in_flight.is_none());
        assert!(completion.synchronize().is_ok());
        assert!(cuda.stream.synchronize().is_ok());
        assert!(grid.context().synchronize().is_ok());
    }

    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_gpu_local_opt_normalized_trial_matches_explicit_first_step() {
        let (header, values) = build_synthetic_grid();
        let grid = GpuReceptorGrid::upload(0, header, &values).unwrap();
        let lig = sample_ligand();
        let mut ws = GpuLocalOptWorkspace::new(&grid, &lig, default_weights(), 1).unwrap();
        let poses = wave_poses(1, lig.joints.len(), 24.0, 0.3, 0.5);
        let params = LocalOptVariantParams::default();
        let baseline = |ws: &mut GpuLocalOptWorkspace, options| {
            ws.minimize_batch_with_variant_and_mapping(
                &grid,
                CudaLocalOptimizerVariant::Opt01Lbfgs,
                crate::GridKernelMapping::WarpPerPose,
                &poses,
                options,
                params,
            )
            .unwrap()
            .results
            .remove(0)
        };
        let g = baseline(
            &mut ws,
            LocalOptOptions {
                max_iterations: 0,
                ..Default::default()
            },
        )
        .gradient_norm;
        assert!(g > 1.0);
        for min_step in [1e-12, 0.5] {
            let options = LocalOptOptions {
                max_iterations: 1,
                initial_step: 1.0,
                min_step,
                ..Default::default()
            };
            let expected = baseline(
                &mut ws,
                LocalOptOptions {
                    initial_step: (1.0 / g).max(min_step),
                    ..options
                },
            );
            let actual = ws
                .minimize_opt01_normalized_first_trial(&grid, &poses, options, params)
                .unwrap()
                .results
                .remove(0);
            assert_eq!(actual.total_energy, expected.total_energy);
            assert_eq!(actual.evaluations, expected.evaluations);
            assert_eq!(actual.termination, expected.termination);
        }
        let bad = LocalOptVariantParams {
            lbfgs_history: (1 << 31) | 1,
            ..params
        };
        assert!(ws
            .minimize_opt01_normalized_first_trial(&grid, &poses, Default::default(), bad)
            .is_err());
    }

    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_gpu_local_opt_safeguards_and_terminations() {
        let (header, grid_values) = build_synthetic_grid();
        let grid = GpuReceptorGrid::upload(0, header, &grid_values).unwrap();
        let lig = sample_ligand();
        let weights = default_weights();

        // 1. MaximumIterations = 1 vs MaximumEvaluations = 2 vs LineSearchFailed vs Chart radius
        let pose_start = LocalOptPoseF32 {
            translation: [1.1, -0.8, 0.9],
            orientation: [0.96, 0.12, -0.18, 0.18],
            torsions: vec![0.4, -0.35],
        };

        let r_max_iter = minimize_poses_grid_gpu(
            &grid,
            &lig,
            std::slice::from_ref(&pose_start),
            weights,
            LocalOptOptions {
                max_iterations: 1,
                ..LocalOptOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            r_max_iter.results[0].termination,
            LocalOptTermination::MaximumIterations
        );
        assert_eq!(r_max_iter.results[0].iterations, 1);

        let r_max_eval = minimize_poses_grid_gpu(
            &grid,
            &lig,
            std::slice::from_ref(&pose_start),
            weights,
            LocalOptOptions {
                max_evaluations: 2,
                ..LocalOptOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            r_max_eval.results[0].termination,
            LocalOptTermination::MaximumEvaluations
        );
        assert!(r_max_eval.results[0].evaluations <= 2);

        let r_ls_fail = minimize_poses_grid_gpu(
            &grid,
            &lig,
            std::slice::from_ref(&pose_start),
            weights,
            LocalOptOptions {
                max_line_search_steps: 1,
                initial_step: 100.0,
                min_step: 10.0,
                ..LocalOptOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            r_ls_fail.results[0].termination,
            LocalOptTermination::LineSearchFailed
        );
        assert_eq!(r_ls_fail.results[0].iterations, 0);
        // Preserves initial pose on line search failure!
        assert_eq!(
            r_ls_fail.results[0].pose.translation,
            pose_start.translation
        );

        // 2. Chart radius safeguard: tight radius 0.05 rad forces backtracking rather than jumping > 0.05 rad.
        let r_chart = minimize_poses_grid_gpu(
            &grid,
            &lig,
            std::slice::from_ref(&pose_start),
            weights,
            LocalOptOptions {
                max_chart_rotation_rad: 0.05,
                max_iterations: 3,
                ..LocalOptOptions::default()
            },
        )
        .unwrap();
        assert!(r_chart.results[0].termination != LocalOptTermination::NumericalFailure);
        // Check angular distance from pose_start orientation is strictly <= 0.05 rad (up to FP32).
        let q0 = cpu_quat_normalize(pose_start.orientation.map(f64::from)).unwrap();
        let q1 = cpu_quat_normalize(r_chart.results[0].pose.orientation.map(f64::from)).unwrap();
        let dot_q = (q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3])
            .abs()
            .min(1.0);
        let rot_angle = 2.0 * dot_q.acos();
        assert!(
            rot_angle < 0.051,
            "chart rotation exceeded bound: {rot_angle}"
        );

        // 3. Initial singular intra pair -> NumericalFailure on that pose without affecting good pose!
        let lig_sing = lig.clone();
        // Put atom 4 at exact ref position of atom 0 so identity pose has r=0 singular intra pair.
        let mut bad_lig = LocalOptLigandDesc {
            atoms: lig_sing.atoms.clone(),
            pivot_ref: lig_sing.pivot_ref,
            joints: vec![],
            intra_pairs: vec![FdIntraPairU32 {
                atom_a: 0,
                atom_b: 4,
            }],
        };
        bad_lig.atoms[4].ref_x = bad_lig.atoms[0].ref_x;
        bad_lig.atoms[4].ref_y = bad_lig.atoms[0].ref_y;
        bad_lig.atoms[4].ref_z = bad_lig.atoms[0].ref_z;
        let r_sing = minimize_poses_grid_gpu(
            &grid,
            &bad_lig,
            &[identity_pose(0)],
            weights,
            LocalOptOptions::default(),
        )
        .unwrap();
        assert_eq!(
            r_sing.results[0].termination,
            LocalOptTermination::NumericalFailure
        );
        assert_eq!(r_sing.results[0].evaluations, 1);

        // 4. Smooth C^infinity intra-pair objective on a flat grid -> GradientConverged,
        // and already-converged pose -> GradientConverged in 0 iterations, 1 eval.
        let mut flat_header = header;
        flat_header.nx = 2;
        flat_header.ny = 2;
        flat_header.nz = 2;
        flat_header.spacing = 8.0;
        flat_header.origin_x = -4.0;
        flat_header.origin_y = -4.0;
        flat_header.origin_z = -4.0;
        flat_header.box_min_x = -4.0;
        flat_header.box_min_y = -4.0;
        flat_header.box_min_z = -4.0;
        flat_header.box_max_x = 4.0;
        flat_header.box_max_y = 4.0;
        flat_header.box_max_z = 4.0;
        let flat_grid = GpuReceptorGrid::upload(0, flat_header, &vec![0.0f32; 19 * 8]).unwrap();
        let pair_lig = LocalOptLigandDesc {
            atoms: vec![
                FdLocalOptAtomF32 {
                    ref_x: 0.0,
                    ref_y: 0.0,
                    ref_z: 0.0,
                    radius: 1.9,
                    type_id: 0,
                    flags: 1,
                    _pad0: 0,
                    _pad1: 0,
                },
                FdLocalOptAtomF32 {
                    ref_x: 1.5,
                    ref_y: 0.0,
                    ref_z: 0.0,
                    radius: 1.8,
                    type_id: 3,
                    flags: 2,
                    _pad0: 0,
                    _pad1: 0,
                },
                FdLocalOptAtomF32 {
                    ref_x: 2.5,
                    ref_y: 2.0,
                    ref_z: 0.0,
                    radius: 1.7,
                    type_id: 8,
                    flags: 4,
                    _pad0: 0,
                    _pad1: 0,
                },
            ],
            pivot_ref: [0.75, 0.0, 0.0],
            joints: vec![TorsionJointDesc {
                parent_atom: 0,
                child_atom: 1,
                moving_atoms: vec![1, 2],
            }],
            intra_pairs: vec![FdIntraPairU32 {
                atom_a: 0,
                atom_b: 2,
            }],
        };
        let pair_start = LocalOptPoseF32 {
            translation: [0.1, -0.1, 0.05],
            orientation: cpu_quat_normalize([0.99, 0.05, -0.08, 0.09])
                .unwrap()
                .map(|v| v as f32),
            torsions: vec![0.3],
        };
        let full = minimize_poses_grid_gpu(
            &flat_grid,
            &pair_lig,
            std::slice::from_ref(&pair_start),
            weights,
            LocalOptOptions::default(),
        )
        .unwrap();
        assert!(full.results[0].converged(), "{:?}", full.results[0]);
        let cpu_full = cpu_fp64_minimize_chart_bfgs(
            &flat_header,
            &vec![0.0f32; 19 * 8],
            &pair_lig,
            &weights,
            &pair_start,
            LocalOptOptions::default(),
        );
        assert!(
            (f64::from(full.results[0].total_energy) - cpu_full.total).abs() < 1e-5,
            "smooth intra opt diff: gpu {} vs cpu {}",
            full.results[0].total_energy,
            cpu_full.total
        );
        let already = minimize_poses_grid_gpu(
            &flat_grid,
            &pair_lig,
            std::slice::from_ref(&full.results[0].pose),
            weights,
            LocalOptOptions {
                gradient_tolerance: 5e-4,
                ..LocalOptOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            already.results[0].termination,
            LocalOptTermination::GradientConverged
        );
        assert_eq!(already.results[0].iterations, 0);
        assert_eq!(already.results[0].evaluations, 1);
    }

    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_gpu_local_opt_matches_cpu_fp64_synthetic() {
        let (header, grid_values) = build_synthetic_grid();
        let grid = GpuReceptorGrid::upload(0, header, &grid_values).unwrap();
        let lig = sample_ligand();
        let weights = default_weights();
        let options = LocalOptOptions {
            gradient_tolerance: 1e-4,
            max_iterations: 150,
            max_evaluations: 2000,
            ..LocalOptOptions::default()
        };

        let mut poses = Vec::new();
        for i in 0..32usize {
            let s = i as f32;
            let phi = [
                0.25 * (s * 0.7).sin(),
                0.25 * (s * 1.1).cos(),
                0.25 * (s * 0.5).sin(),
            ];
            let q = cpu_quat_exp(phi.map(f64::from)).unwrap().map(|v| v as f32);
            poses.push(LocalOptPoseF32 {
                translation: [
                    0.8 * (s * 0.6).cos(),
                    0.8 * (s * 0.9).sin(),
                    0.6 * (s * 0.4).cos(),
                ],
                orientation: q,
                torsions: vec![0.4 * (s * 0.8).sin(), -0.35 * (s * 1.3).cos()],
            });
        }

        let mut ws = GpuLocalOptWorkspace::new(&grid, &lig, weights, poses.len()).unwrap();
        let _warmup = ws.minimize_batch(&grid, &poses, options).unwrap();
        let gpu = ws.minimize_batch(&grid, &poses, options).unwrap();

        let short_opts = LocalOptOptions {
            max_iterations: 3,
            ..options
        };
        let gpu_short = ws.minimize_batch(&grid, &poses, short_opts).unwrap();
        let mut max_grid_e_diff_3step = 0.0f64;
        for (idx, (pose, g)) in poses.iter().zip(&gpu_short.results).enumerate() {
            let c = cpu_fp64_minimize_chart_bfgs(
                &header,
                &grid_values,
                &lig,
                &weights,
                pose,
                short_opts,
            );
            let e_diff = (f64::from(g.total_energy) - c.total).abs();
            max_grid_e_diff_3step = max_grid_e_diff_3step.max(e_diff);
            assert!(
                e_diff < 5e-4,
                "3-step pose {idx} diff {e_diff}: gpu {} vs cpu {}",
                g.total_energy,
                c.total
            );
        }

        for (idx, (pose, g)) in poses.iter().zip(&gpu.results).enumerate() {
            let c_init = cpu_eval_chart_pose(
                &header,
                &grid_values,
                &lig,
                &weights,
                pose.translation.map(f64::from),
                cpu_quat_normalize(pose.orientation.map(f64::from)).unwrap(),
                &pose
                    .torsions
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect::<Vec<_>>(),
                &vec![0.0; 6 + lig.joints.len()],
            )
            .unwrap();
            assert!(
                g.termination != LocalOptTermination::NumericalFailure,
                "pose {idx} unexpected termination {:?}",
                g.termination
            );
            assert!(
                f64::from(g.total_energy) <= c_init.total + 1e-4,
                "pose {idx} failed to descend: init {} -> gpu {}",
                c_init.total,
                g.total_energy
            );
            assert!(
                g.is_feasible(1e-3),
                "pose {idx} not feasible: {}",
                g.max_box_violation
            );
        }

        // Also verify full convergence agreement against FP64 on a smooth C^infinity
        // flexible ligand (nested torsions + intra pairs) inside a single grid domain.
        let mut smooth_header = header;
        smooth_header.nx = 2;
        smooth_header.ny = 2;
        smooth_header.nz = 2;
        smooth_header.spacing = 16.0;
        smooth_header.origin_x = -8.0;
        smooth_header.origin_y = -8.0;
        smooth_header.origin_z = -8.0;
        smooth_header.box_min_x = -8.0;
        smooth_header.box_min_y = -8.0;
        smooth_header.box_min_z = -8.0;
        smooth_header.box_max_x = 8.0;
        smooth_header.box_max_y = 8.0;
        smooth_header.box_max_z = 8.0;
        let smooth_grid_vals = vec![0.0f32; 19 * 8];
        let smooth_grid = GpuReceptorGrid::upload(0, smooth_header, &smooth_grid_vals).unwrap();
        let mut smooth_ws =
            GpuLocalOptWorkspace::new(&smooth_grid, &lig, weights, poses.len()).unwrap();
        let smooth_opts = LocalOptOptions {
            max_iterations: 400,
            ..options
        };
        let _warmup_s = smooth_ws
            .minimize_batch(&smooth_grid, &poses, smooth_opts)
            .unwrap();
        let gpu_smooth = smooth_ws
            .minimize_batch(&smooth_grid, &poses, smooth_opts)
            .unwrap();

        let mut max_smooth_e_diff = 0.0f64;
        for (idx, (pose, g)) in poses.iter().zip(&gpu_smooth.results).enumerate() {
            let c = cpu_fp64_minimize_chart_bfgs(
                &smooth_header,
                &smooth_grid_vals,
                &lig,
                &weights,
                pose,
                smooth_opts,
            );
            let e_diff = (f64::from(g.total_energy) - c.total).abs();
            max_smooth_e_diff = max_smooth_e_diff.max(e_diff);
            assert!(
                g.termination != LocalOptTermination::NumericalFailure,
                "smooth pose {idx} unexpected termination {:?}",
                g.termination
            );
            assert!(
                e_diff < 1e-4,
                "smooth pose {idx} energy diff {e_diff}: gpu {} ({:?}) vs cpu {} ({:?})",
                g.total_energy,
                g.termination,
                c.total,
                c.termination
            );
        }
        eprintln!(
            "Synthetic 32 poses: grid 3-step max |dE| = {max_grid_e_diff_3step:.3e}, smooth max |dE| = {max_smooth_e_diff:.3e}, timing = {:?}",
            gpu.timing
        );
    }

    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_gpu_local_opt_matches_cpu_fp64_3ptb_and_10gs() {
        let weights = default_weights();
        let options = LocalOptOptions {
            max_iterations: 150,
            max_evaluations: 2000,
            gradient_tolerance: 1e-4,
            ..LocalOptOptions::default()
        };

        // 1. 3PTB (Trypsin - Benzamidine, 12 PDBQT atoms, 1 active torsion, 2010 receptor atoms)
        let c_3ptb = load_fixture_complex(
            CudaScoringProfile::Vina,
            include_str!("../../../fixtures/pdb_complexes/3ptb/receptor.fdmol"),
            include_str!("../../../fixtures/pdb_complexes/3ptb/receptor.pdbqt"),
            include_str!("../../../fixtures/pdb_complexes/3ptb/ligand.fdmol"),
            include_str!("../../../fixtures/pdb_complexes/3ptb/ligand.pdbqt"),
            [-1.8555, 14.366, 16.748],
            [20.0, 20.0, 20.0],
            0.5,
        );
        let grid_3ptb = GpuReceptorGrid::upload(0, c_3ptb.header, &c_3ptb.grid_values).unwrap();
        let mut poses_3ptb = Vec::new();
        for i in 0..32usize {
            let s = i as f32;
            let phi = [
                0.22 * (s * 0.7).sin(),
                0.22 * (s * 1.1).cos(),
                0.22 * (s * 0.5).sin(),
            ];
            let q = cpu_quat_exp(phi.map(f64::from)).unwrap().map(|v| v as f32);
            poses_3ptb.push(LocalOptPoseF32 {
                translation: [
                    0.5 * (s * 0.9).sin(),
                    0.5 * (s * 1.2).cos(),
                    0.5 * (s * 0.6).sin(),
                ],
                orientation: q,
                torsions: vec![0.4 * (s * 0.8).cos()],
            });
        }
        let mut ws_3ptb =
            GpuLocalOptWorkspace::new(&grid_3ptb, &c_3ptb.ligand, weights, poses_3ptb.len())
                .unwrap();
        let _warmup = ws_3ptb
            .minimize_batch(&grid_3ptb, &poses_3ptb, options)
            .unwrap();
        let gpu_3ptb = ws_3ptb
            .minimize_batch(&grid_3ptb, &poses_3ptb, options)
            .unwrap();

        let short_3ptb = LocalOptOptions {
            max_iterations: 3,
            ..options
        };
        let gpu_3ptb_3 = ws_3ptb
            .minimize_batch(&grid_3ptb, &poses_3ptb, short_3ptb)
            .unwrap();
        for (idx, (start_pose, g)) in poses_3ptb.iter().zip(&gpu_3ptb_3.results).enumerate() {
            let c = cpu_fp64_minimize_chart_bfgs(
                &c_3ptb.header,
                &c_3ptb.grid_values,
                &c_3ptb.ligand,
                &weights,
                start_pose,
                short_3ptb,
            );
            let e_diff = (f64::from(g.total_energy) - c.total).abs();
            assert!(
                e_diff < 1e-3,
                "3ptb 3-step pose {idx}: gpu {} vs cpu {}",
                g.total_energy,
                c.total
            );
        }

        let mut max_e_diff_3ptb = 0.0f64;
        let mut max_rmsd_3ptb = 0.0f64;
        for (idx, (start_pose, g)) in poses_3ptb.iter().zip(&gpu_3ptb.results).enumerate() {
            let c_init = cpu_eval_chart_pose(
                &c_3ptb.header,
                &c_3ptb.grid_values,
                &c_3ptb.ligand,
                &weights,
                start_pose.translation.map(f64::from),
                cpu_quat_normalize(start_pose.orientation.map(f64::from)).unwrap(),
                &start_pose
                    .torsions
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect::<Vec<_>>(),
                &vec![0.0; 6 + c_3ptb.ligand.joints.len()],
            )
            .unwrap();
            let c = cpu_fp64_minimize_chart_bfgs(
                &c_3ptb.header,
                &c_3ptb.grid_values,
                &c_3ptb.ligand,
                &weights,
                start_pose,
                options,
            );
            assert!(
                f64::from(g.total_energy) <= c_init.total + 1e-4,
                "3ptb pose {idx} failed to descend: init {} -> gpu {}",
                c_init.total,
                g.total_energy
            );
            let g_eval = cpu_eval_chart_pose(
                &c_3ptb.header,
                &c_3ptb.grid_values,
                &c_3ptb.ligand,
                &weights,
                g.pose.translation.map(f64::from),
                cpu_quat_normalize(g.pose.orientation.map(f64::from)).unwrap(),
                &g.pose
                    .torsions
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect::<Vec<_>>(),
                &vec![0.0; 6 + c_3ptb.ligand.joints.len()],
            )
            .unwrap();
            let e_diff = (f64::from(g.total_energy) - c.total).abs();
            let rmsd = heavy_atom_rmsd(&c_3ptb.ligand, &g_eval.atom_coords, &c.atom_coords);
            max_e_diff_3ptb = max_e_diff_3ptb.max(e_diff);
            max_rmsd_3ptb = max_rmsd_3ptb.max(rmsd);
            assert!(
                e_diff < 0.25,
                "3ptb pose {idx}: gpu E {} ({:?}, {} iters) vs cpu E {} ({:?}, {} iters)",
                g.total_energy,
                g.termination,
                g.iterations,
                c.total,
                c.termination,
                c.iterations
            );
        }
        eprintln!(
            "3PTB (12 atoms, 1 tor, 32 poses): max |E_gpu - E_cpu| = {max_e_diff_3ptb:.3e}, max RMSD = {max_rmsd_3ptb:.3e} A, timing = {:?}",
            gpu_3ptb.timing
        );

        // 2. 10GS (GST P1-1 - VWW, 39 PDBQT atoms, 16 active torsions, 3972 receptor atoms)
        let c_10gs = load_fixture_complex(
            CudaScoringProfile::Vina,
            include_str!("../../../fixtures/pdb_complexes/10gs/receptor.fdmol"),
            include_str!("../../../fixtures/pdb_complexes/10gs/receptor.pdbqt"),
            include_str!("../../../fixtures/pdb_complexes/10gs/ligand.fdmol"),
            include_str!("../../../fixtures/pdb_complexes/10gs/ligand.pdbqt"),
            [10.414, 6.174, 27.5935],
            [20.328, 20.0, 20.0],
            0.5,
        );
        assert_eq!(c_10gs.ligand.atoms.len(), 39);
        assert_eq!(c_10gs.ligand.joints.len(), 16);
        assert!(!c_10gs.ligand.intra_pairs.is_empty());

        let grid_10gs = GpuReceptorGrid::upload(0, c_10gs.header, &c_10gs.grid_values).unwrap();
        let mut poses_10gs = Vec::new();
        for i in 0..16usize {
            let s = i as f32;
            let phi = [
                0.08 * (s * 0.7).sin(),
                0.08 * (s * 1.1).cos(),
                0.08 * (s * 0.5).sin(),
            ];
            let q = cpu_quat_exp(phi.map(f64::from)).unwrap().map(|v| v as f32);
            let torsions: Vec<f32> = (0..16)
                .map(|j| 0.12 * ((s + 1.0) * (j as f32 + 1.0) * 0.37).sin())
                .collect();
            poses_10gs.push(LocalOptPoseF32 {
                translation: [
                    0.25 * (s * 0.8).sin(),
                    0.25 * (s * 1.3).cos(),
                    0.25 * (s * 0.6).sin(),
                ],
                orientation: q,
                torsions,
            });
        }
        let mut ws_10gs =
            GpuLocalOptWorkspace::new(&grid_10gs, &c_10gs.ligand, weights, poses_10gs.len())
                .unwrap();
        let _warmup = ws_10gs
            .minimize_batch(&grid_10gs, &poses_10gs, options)
            .unwrap();
        let gpu_10gs = ws_10gs
            .minimize_batch(&grid_10gs, &poses_10gs, options)
            .unwrap();

        let mut max_e_diff_10gs = 0.0f64;
        let mut max_rmsd_10gs = 0.0f64;
        for (idx, (start_pose, g)) in poses_10gs.iter().zip(&gpu_10gs.results).enumerate() {
            let c_init = cpu_eval_chart_pose(
                &c_10gs.header,
                &c_10gs.grid_values,
                &c_10gs.ligand,
                &weights,
                start_pose.translation.map(f64::from),
                cpu_quat_normalize(start_pose.orientation.map(f64::from)).unwrap(),
                &start_pose
                    .torsions
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect::<Vec<_>>(),
                &vec![0.0; 6 + c_10gs.ligand.joints.len()],
            )
            .unwrap();
            let c = cpu_fp64_minimize_chart_bfgs(
                &c_10gs.header,
                &c_10gs.grid_values,
                &c_10gs.ligand,
                &weights,
                start_pose,
                options,
            );
            assert!(
                f64::from(g.total_energy) <= c_init.total + 1e-3,
                "10gs pose {idx} failed to descend: init {} -> gpu {}",
                c_init.total,
                g.total_energy
            );
            let g_eval = cpu_eval_chart_pose(
                &c_10gs.header,
                &c_10gs.grid_values,
                &c_10gs.ligand,
                &weights,
                g.pose.translation.map(f64::from),
                cpu_quat_normalize(g.pose.orientation.map(f64::from)).unwrap(),
                &g.pose
                    .torsions
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect::<Vec<_>>(),
                &vec![0.0; 6 + c_10gs.ligand.joints.len()],
            )
            .unwrap();
            let e_diff = (f64::from(g.total_energy) - c.total).abs();
            let rmsd = heavy_atom_rmsd(&c_10gs.ligand, &g_eval.atom_coords, &c.atom_coords);
            max_e_diff_10gs = max_e_diff_10gs.max(e_diff);
            max_rmsd_10gs = max_rmsd_10gs.max(rmsd);
            // Note: on piecewise trilinear grid with 22 DOFs, FP32 vs FP64 trajectories can
            // cross slightly different cell boundaries after ~50-100 BFGS steps, so both
            // should reach similar low-energy basins.
            assert!(
                e_diff < 1.0,
                "10gs pose {idx}: gpu E {} ({:?}, {} iters) vs cpu E {} ({:?}, {} iters)",
                g.total_energy,
                g.termination,
                g.iterations,
                c.total,
                c.termination,
                c.iterations
            );
        }
        eprintln!(
            "10GS (39 atoms, 16 tor, {} intra pairs, 16 poses): max |E_gpu - E_cpu| = {max_e_diff_10gs:.3e}, max RMSD = {max_rmsd_10gs:.3e} A, timing = {:?}",
            c_10gs.ligand.intra_pairs.len(),
            gpu_10gs.timing
        );
    }

    fn wave_poses(
        count: usize,
        num_torsions: usize,
        t_amp: f32,
        r_amp: f32,
        tor_amp: f32,
    ) -> Vec<LocalOptPoseF32> {
        (0..count)
            .map(|i| {
                let s = i as f32;
                let phi = [
                    r_amp * (s * 0.7).sin(),
                    r_amp * (s * 1.1).cos(),
                    r_amp * (s * 0.5).sin(),
                ];
                LocalOptPoseF32 {
                    translation: [
                        t_amp * (s * 0.9).sin(),
                        t_amp * (s * 1.2).cos(),
                        t_amp * (s * 0.6).sin(),
                    ],
                    orientation: cpu_quat_exp(phi.map(f64::from)).unwrap().map(|v| v as f32),
                    torsions: (0..num_torsions)
                        .map(|j| tor_amp * ((s + 1.0) * (j as f32 + 1.0) * 0.37).sin())
                        .collect(),
                }
            })
            .collect()
    }

    fn cpu_eval_pose_total(
        profile: CudaScoringProfile,
        header: &FdGridHeaderF32,
        grid_values: &[f32],
        ligand: &LocalOptLigandDesc,
        weights: &FdVinaWeightsF32,
        pose: &LocalOptPoseF32,
    ) -> CpuEvalOut {
        cpu_eval_chart_pose_profile(
            profile,
            header,
            grid_values,
            ligand,
            weights,
            pose.translation.map(f64::from),
            cpu_quat_normalize(pose.orientation.map(f64::from)).unwrap(),
            &pose
                .torsions
                .iter()
                .map(|&v| f64::from(v))
                .collect::<Vec<_>>(),
            &vec![0.0; 6 + ligand.joints.len()],
        )
        .unwrap()
    }

    /// Per-case tolerances on |E_gpu - E_cpu| (kcal/mol), calibrated on an RTX
    /// PRO 6000 Blackwell (see kernels/README.md) with about 2-3x margin:
    /// `short_tol` after `short_iters` iterations (trajectories still aligned);
    /// after the long run FP32/FP64 line searches may stop at different kinks
    /// of the trilinear grid, so per-pose bounds are loose (`None` = not
    /// asserted) and `mean_tol` bounds how much worse the GPU batch mean may be.
    struct VariantCase<'a> {
        name: &'a str,
        profile: CudaScoringProfile,
        grid: &'a GpuReceptorGrid,
        header: FdGridHeaderF32,
        grid_values: Vec<f32>,
        ligand: LocalOptLigandDesc,
        poses: Vec<LocalOptPoseF32>,
        long: LocalOptOptions,
        short_iters: u32,
        short_tol: f64,
        long_tol_line_search: Option<f64>,
        long_tol_adadelta: f64,
        mean_tol: f64,
    }

    fn check_variant_case(case: &VariantCase<'_>) {
        use CudaLocalOptimizerVariant as V;
        let weights = case.profile.default_weights();
        let params = LocalOptVariantParams::default();
        let mut ws =
            GpuLocalOptWorkspace::new(case.grid, &case.ligand, weights, case.poses.len()).unwrap();
        let starts: Vec<f64> = case
            .poses
            .iter()
            .map(|p| {
                cpu_eval_pose_total(
                    case.profile,
                    &case.header,
                    &case.grid_values,
                    &case.ligand,
                    &weights,
                    p,
                )
                .total
            })
            .collect();
        let short = LocalOptOptions {
            max_iterations: case.short_iters,
            ..case.long
        };
        for variant in V::ALL {
            let cpu = |pose: &LocalOptPoseF32, options| {
                cpu_fp64_minimize_variant(
                    case.profile,
                    variant,
                    params,
                    &case.header,
                    &case.grid_values,
                    &case.ligand,
                    &weights,
                    pose,
                    options,
                )
            };
            // Warm-up launch (module JIT and first-touch), then timed runs.
            ws.minimize_batch_with_variant(case.grid, variant, &case.poses, short, params)
                .unwrap();
            let gpu_short = ws
                .minimize_batch_with_variant(case.grid, variant, &case.poses, short, params)
                .unwrap();
            let gpu_long = ws
                .minimize_batch_with_variant(case.grid, variant, &case.poses, case.long, params)
                .unwrap();
            let mut max_short = 0.0f64;
            for (idx, (pose, g)) in case.poses.iter().zip(&gpu_short.results).enumerate() {
                let c = cpu(pose, short);
                let diff = (f64::from(g.total_energy) - c.total).abs();
                max_short = max_short.max(diff);
                assert!(
                    diff <= case.short_tol,
                    "{} {variant:?} {}-iter pose {idx}: gpu {} ({:?}) vs cpu {} ({:?})",
                    case.name,
                    case.short_iters,
                    g.total_energy,
                    g.termination,
                    c.total,
                    c.termination
                );
            }
            // Reuse the FP64 reference and the fixture's existing tolerance for the
            // four-warp solver. Include both real ligand topologies and both scorers.
            if matches!(variant, V::Opt00Bfgs | V::Opt01Lbfgs) {
                let block = ws
                    .minimize_batch_with_variant_and_mapping(
                        case.grid,
                        variant,
                        crate::GridKernelMapping::BlockPerPose,
                        &case.poses,
                        short,
                        params,
                    )
                    .unwrap();
                for (idx, (start, actual)) in case.poses.iter().zip(&block.results).enumerate() {
                    let reference = cpu(start, short);
                    assert!(
                        (f64::from(actual.total_energy) - reference.total).abs() <= case.short_tol,
                        "{} {variant:?} block pose {idx}: gpu {} vs cpu {}",
                        case.name,
                        actual.total_energy,
                        reference.total
                    );
                    assert_ne!(actual.termination, LocalOptTermination::NumericalFailure);
                    assert!(actual.evaluations <= short.max_evaluations);
                }
            }
            let (mut max_long, mut max_rmsd, mut max_self) = (0.0f64, 0.0f64, 0.0f64);
            let (mut sum_gpu, mut sum_cpu) = (0.0f64, 0.0f64);
            let mut terms: BTreeMap<String, usize> = BTreeMap::new();
            for (idx, ((pose, g), start)) in case
                .poses
                .iter()
                .zip(&gpu_long.results)
                .zip(&starts)
                .enumerate()
            {
                *terms.entry(g.termination.to_string()).or_default() += 1;
                assert_ne!(g.termination, LocalOptTermination::NumericalFailure);
                assert!(
                    [
                        g.inter_energy,
                        g.intra_energy,
                        g.box_penalty,
                        g.total_energy,
                        g.gradient_norm
                    ]
                    .iter()
                    .all(|v| v.is_finite()),
                    "{} {variant:?} pose {idx}: nonfinite summary",
                    case.name
                );
                assert!(g.pose.translation.iter().all(|v| v.is_finite()));
                assert!(g.pose.torsions.iter().all(|v| v.is_finite()));
                let qn = g.pose.orientation.iter().map(|v| v * v).sum::<f32>().sqrt();
                assert!((qn - 1.0).abs() < 1e-4, "quaternion norm {qn}");
                assert!(g.iterations <= case.long.max_iterations);
                assert!(g.evaluations <= case.long.max_evaluations);
                if variant == V::Opt03Adadelta {
                    assert_eq!(g.line_search_steps, 0);
                } else {
                    assert_ne!(g.termination, LocalOptTermination::BestStateNotConverged);
                }
                if g.converged() {
                    assert!(g.gradient_norm <= case.long.gradient_tolerance);
                }
                // OPT-00/01/02 accept only Armijo steps; OPT-03 returns its best state.
                assert!(
                    f64::from(g.total_energy) <= start + 1e-3,
                    "{} {variant:?} pose {idx} rose: start {start} -> gpu {}",
                    case.name,
                    g.total_energy
                );
                // The reported summary must describe the returned pose.
                let re = cpu_eval_pose_total(
                    case.profile,
                    &case.header,
                    &case.grid_values,
                    &case.ligand,
                    &weights,
                    &g.pose,
                );
                max_self = max_self.max((re.total - f64::from(g.total_energy)).abs());
                let c = cpu(pose, case.long);
                let diff = (f64::from(g.total_energy) - c.total).abs();
                max_long = max_long.max(diff);
                max_rmsd = max_rmsd.max(heavy_atom_rmsd(
                    &case.ligand,
                    &re.atom_coords,
                    &c.atom_coords,
                ));
                sum_gpu += f64::from(g.total_energy);
                sum_cpu += c.total;
                let long_tol = if variant == V::Opt03Adadelta {
                    Some(case.long_tol_adadelta)
                } else {
                    case.long_tol_line_search
                };
                assert!(
                    long_tol.is_none_or(|tol| diff <= tol),
                    "{} {variant:?} pose {idx}: gpu {} ({:?}, {} it) vs cpu {} ({:?}, {} it)",
                    case.name,
                    g.total_energy,
                    g.termination,
                    g.iterations,
                    c.total,
                    c.termination,
                    c.iterations
                );
            }
            // FP32 vs FP64 distances can put a pair on either side of the hard
            // 8 A cutoff, where the Vina gauss2 term jumps by about 3.1e-3.
            assert!(
                max_self <= 1e-2,
                "{} {variant:?}: summary vs re-evaluated pose differs by {max_self}",
                case.name
            );
            let n = case.poses.len() as f64;
            assert!(
                sum_gpu / n <= sum_cpu / n + case.mean_tol,
                "{} {variant:?}: GPU mean {} worse than CPU mean {}",
                case.name,
                sum_gpu / n,
                sum_cpu / n
            );
            eprintln!(
                "{} {variant:?}: {}-iter max|dE| {max_short:.3e}; long max|dE| {max_long:.3e} \
                 (tol {:?}), max RMSD {max_rmsd:.3e} A, mean E gpu {:.4} cpu {:.4}, \
                 summary/pose {max_self:.1e}, terms {terms:?}, kernel {:.3} ms (short {:.3} ms)",
                case.name,
                case.short_iters,
                if variant == V::Opt03Adadelta {
                    Some(case.long_tol_adadelta)
                } else {
                    case.long_tol_line_search
                },
                sum_gpu / n,
                sum_cpu / n,
                gpu_long.timing.kernel_ms,
                gpu_short.timing.kernel_ms
            );
        }
    }

    #[test]
    #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
    fn live_gpu_local_opt_variants_opt00_to_opt03_match_cpu_fp64() {
        use CudaLocalOptimizerVariant as V;
        let session = crate::CudaSession::new(0).unwrap();
        let info = &session.info;
        eprintln!(
            "device {} cc {}.{} driver {}",
            info.name, info.compute_major, info.compute_minor, info.driver_version
        );
        let long = LocalOptOptions {
            max_iterations: 150,
            max_evaluations: 2000,
            gradient_tolerance: 1e-4,
            ..LocalOptOptions::default()
        };

        // Synthetic bowl grid, both profiles (the profile changes intra pairs).
        let (syn_header, syn_values) = build_synthetic_grid();
        for profile in [CudaScoringProfile::Vina, CudaScoringProfile::Vinardo] {
            let grid = session
                .upload_grid_with_profile(syn_header, &syn_values, profile)
                .unwrap();
            let ligand = ligand_with_profile_radii(&sample_ligand(), profile);
            check_variant_case(&VariantCase {
                name: &format!("synthetic/{profile:?}"),
                profile,
                grid: &grid,
                header: syn_header,
                grid_values: syn_values.clone(),
                poses: wave_poses(32, ligand.joints.len(), 1.0, 0.3, 0.5),
                ligand,
                long,
                short_iters: 3,
                short_tol: 5e-3,
                long_tol_line_search: None,
                long_tol_adadelta: 5e-2,
                mean_tol: 0.1,
            });
        }

        // 3PTB (D = 7) and 10GS (D = 22) on device-built grids of each profile.
        // The CPU reference reads the same FP32 grid back so only the optimizer differs.
        let fixtures = [
            (
                "3ptb",
                [
                    include_str!("../../../fixtures/pdb_complexes/3ptb/receptor.fdmol"),
                    include_str!("../../../fixtures/pdb_complexes/3ptb/receptor.pdbqt"),
                    include_str!("../../../fixtures/pdb_complexes/3ptb/ligand.fdmol"),
                    include_str!("../../../fixtures/pdb_complexes/3ptb/ligand.pdbqt"),
                ],
                [-1.8555, 14.366, 16.748],
                [20.0, 20.0, 20.0],
            ),
            (
                "10gs",
                [
                    include_str!("../../../fixtures/pdb_complexes/10gs/receptor.fdmol"),
                    include_str!("../../../fixtures/pdb_complexes/10gs/receptor.pdbqt"),
                    include_str!("../../../fixtures/pdb_complexes/10gs/ligand.fdmol"),
                    include_str!("../../../fixtures/pdb_complexes/10gs/ligand.pdbqt"),
                ],
                [10.414, 6.174, 27.5935],
                [20.328, 20.0, 20.0],
            ),
        ];
        for (name, files, center, size) in fixtures {
            for profile in [CudaScoringProfile::Vina, CudaScoringProfile::Vinardo] {
                let c = load_fixture_complex(
                    profile, files[0], files[1], files[2], files[3], center, size, 0.5,
                );
                let (grid, build) = session
                    .build_grid_on_device(
                        c.header,
                        &c.receptor_sites,
                        profile.default_weights(),
                        profile,
                    )
                    .unwrap();
                let grid_values = grid.read_values().unwrap();
                let nt = c.ligand.joints.len();
                let ten = name == "10gs";
                if ten {
                    assert_eq!(6 + nt, 22);
                }
                eprintln!(
                    "{name}/{profile:?}: D = {}, {} intra pairs, grid build kernel {:.3} ms",
                    6 + nt,
                    c.ligand.intra_pairs.len(),
                    build.kernel_ms
                );
                check_variant_case(&VariantCase {
                    name: &format!("{name}/{profile:?}"),
                    profile,
                    grid: &grid,
                    header: c.header,
                    grid_values,
                    poses: if ten {
                        wave_poses(8, nt, 0.25, 0.08, 0.12)
                    } else {
                        wave_poses(32, nt, 0.5, 0.22, 0.4)
                    },
                    ligand: c.ligand,
                    long,
                    short_iters: if ten { 2 } else { 3 },
                    short_tol: 1e-3,
                    long_tol_line_search: Some(if ten { 1.0 } else { 0.25 }),
                    long_tol_adadelta: if ten { 0.25 } else { 1e-2 },
                    mean_tol: 0.1,
                });
            }
        }

        // Safeguards on the synthetic grid.
        let grid = session.upload_grid(syn_header, &syn_values).unwrap();
        let lig = sample_ligand();
        let weights = default_weights();
        let poses = wave_poses(8, lig.joints.len(), 1.0, 0.3, 0.5);
        let mut ws = GpuLocalOptWorkspace::new(&grid, &lig, weights, poses.len()).unwrap();
        let params = LocalOptVariantParams::default();
        for variant in V::ALL {
            let r = ws
                .minimize_batch_with_variant(
                    &grid,
                    variant,
                    &poses,
                    LocalOptOptions {
                        max_evaluations: 2,
                        ..long
                    },
                    params,
                )
                .unwrap();
            for g in &r.results {
                assert!(
                    g.evaluations <= 2,
                    "{variant:?}: {} evaluations",
                    g.evaluations
                );
                assert!(
                    matches!(
                        g.termination,
                        LocalOptTermination::MaximumEvaluations
                            | LocalOptTermination::GradientConverged
                            | LocalOptTermination::LineSearchFailed
                    ),
                    "{variant:?}: {:?}",
                    g.termination
                );
            }
        }
        // ADADELTA step-norm cap: one iteration moves the chart by at most the cap.
        let cap = 1e-3f32;
        let r = ws
            .minimize_batch_with_variant(
                &grid,
                V::Opt03Adadelta,
                &poses,
                LocalOptOptions {
                    max_iterations: 1,
                    ..long
                },
                LocalOptVariantParams {
                    adadelta_max_step_norm: cap,
                    ..params
                },
            )
            .unwrap();
        for (p, g) in poses.iter().zip(&r.results) {
            assert!(g.iterations <= 1);
            let dt = (0..3)
                .map(|k| (g.pose.translation[k] - p.translation[k]).powi(2))
                .sum::<f32>()
                .sqrt();
            assert!(
                dt <= cap * 1.001,
                "ADADELTA translation step {dt} > cap {cap}"
            );
        }
        // Cautious L-BFGS stays inside a tight rotation chart.
        let tight = LocalOptOptions {
            max_chart_rotation_rad: 0.05,
            ..long
        };
        let r = ws
            .minimize_batch_with_variant(&grid, V::Opt02CautiousLbfgs, &poses, tight, params)
            .unwrap();
        for (p, g) in poses.iter().zip(&r.results) {
            let q0 = cpu_quat_normalize(p.orientation.map(f64::from)).unwrap();
            let q1 = g.pose.orientation.map(f64::from);
            let dot = (0..4).map(|k| q0[k] * q1[k]).sum::<f64>().abs().min(1.0);
            assert!(2.0 * dot.acos() < 0.05 + 1e-3, "chart rotation exceeded");
        }

        // Profile mixing is rejected.
        let vinardo_grid = session
            .upload_grid_with_profile(syn_header, &syn_values, CudaScoringProfile::Vinardo)
            .unwrap();
        assert!(GpuLocalOptWorkspace::new(&vinardo_grid, &lig, weights, 1).is_err());
        assert!(ws
            .minimize_batch_with_variant(&vinardo_grid, V::Opt01Lbfgs, &poses, long, params)
            .is_err());
        let site = CudaScoringProfile::Vina
            .xs_site(0, [0.0, 0.0, 0.0])
            .unwrap();
        let (built, _) = session
            .build_grid_on_device(syn_header, &[site], weights, CudaScoringProfile::Vina)
            .unwrap();
        let other = FdVinaWeightsF32 {
            gauss1: -0.03,
            ..weights
        };
        assert!(GpuLocalOptWorkspace::new(&built, &lig, other, 1).is_err());
        let mut ws_built = GpuLocalOptWorkspace::new(&built, &lig, weights, 1).unwrap();
        let (built_other, _) = session
            .build_grid_on_device(syn_header, &[site], other, CudaScoringProfile::Vina)
            .unwrap();
        ws_built
            .minimize_batch_with_variant(&built, V::Opt01Lbfgs, &poses[..1], long, params)
            .unwrap();
        let err = ws_built
            .minimize_batch_with_variant(&built_other, V::Opt01Lbfgs, &poses[..1], long, params)
            .unwrap_err();
        assert!(
            matches!(err, CudaError::InvalidInput(m) if m.contains("weights differ")),
            "reused workspace must reject a grid built with different weights"
        );
        let bad = LocalOptVariantParams {
            lbfgs_history: 0,
            ..params
        };
        assert!(ws
            .minimize_batch_with_variant(&grid, V::Opt01Lbfgs, &poses, long, bad)
            .is_err());
    }
}
