//! Experimental checked boundary for resident direct FerrumScore S0 Monte Carlo.

use fd_core::{MolecularKinematics, Pose};
use fd_scoring::ferrum::{FerrumAtom, IntraPair, PhysicalTerms};
use fd_scoring::molecular::SearchBox;

use crate::{CudaError, LocalOptOptions, LocalOptTermination};

/// Host S0 samples one initial pose and up to four retries per logical chain.
pub const INIT_ATTEMPTS_PER_CHAIN: usize = 5;

const INVALID_OPTIONS: CudaError = CudaError::InvalidInput("invalid resident S0 MC options");
const SPAN_OVERFLOW: CudaError = CudaError::InvalidInput("resident S0 MC workspace span overflow");

/// Relative move weights are in translation, rotation and torsion order.
#[derive(Clone, Copy, Debug)]
pub struct ResidentS0McMoves {
    pub probabilities: [f64; 3],
    pub translation_step_angstrom: f64,
    pub rotation_step_rad: f64,
    pub torsion_step_rad: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct ResidentS0McOptions {
    pub seed: u64,
    pub ligand_identity_hash: u64,
    pub chains: usize,
    pub steps: usize,
    /// The joint-call limit for each solve. One replay is reserved separately.
    pub local_opt: LocalOptOptions,
    pub modes: usize,
    pub moves: ResidentS0McMoves,
    pub temperature_energy: f64,
    pub feasibility_tolerance_angstrom: f64,
    pub max_device_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct ResidentS0McRequest<'a> {
    pub receptor: &'a [FerrumAtom],
    pub ligand: &'a [FerrumAtom],
    pub heavy_atoms: &'a [usize],
    pub pairs: &'a [IntraPair],
    pub kinematics: &'a MolecularKinematics,
    pub search_box: SearchBox,
    pub options: ResidentS0McOptions,
}

/// Element counts for checked workspace planning. Driver-side planning
/// multiplies these lengths by the actual ABI element widths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentS0McSpans {
    pub receipts: usize,
    pub receipt_torsions: usize,
    pub receipt_heavy_coordinates: usize,
    pub chain_torsions: usize,
    pub bank_pool: usize,
    pub bank_ranked: usize,
    pub selected: usize,
    pub maximum_joint_evaluations: u64,
    pub maximum_replay_evaluations: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentS0McWork {
    pub chains_initialized: u64,
    pub initialization_attempts: u64,
    pub proposals_attempted: u64,
    pub proposals_accepted: u64,
    pub joint_evaluations: u64,
    pub replay_evaluations: u64,
    pub local_iterations: u64,
    pub local_failures: u64,
    pub local_truncations: u64,
    pub infeasible: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ResidentS0McTiming {
    pub upload_ms: f64,
    pub search_kernel_ms: f64,
    pub bank_kernel_ms: f64,
    pub download_ms: f64,
}

#[derive(Clone, Debug)]
pub struct ResidentS0McCandidate {
    pub candidate_id: u64,
    pub chain_id: usize,
    pub proposal_index: usize,
    /// Translation is in the same displacement convention as fd_core::Pose.
    pub pose: Pose,
    pub terms: PhysicalTerms,
    pub box_penalty: f64,
    pub max_box_violation_angstrom: f64,
    pub feasible: bool,
    pub termination: LocalOptTermination,
    pub local_iterations: u32,
    pub joint_evaluations: u32,
}

#[derive(Debug)]
pub struct ResidentS0McResult {
    pub stop: ResidentS0McStop,
    pub candidates: Vec<ResidentS0McCandidate>,
    pub best: Option<ResidentS0McCandidate>,
    pub work: ResidentS0McWork,
    pub timing: ResidentS0McTiming,
    pub device_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentS0McStop {
    Completed,
    NoFeasiblePoses,
    AllChainsFailedInitialization,
}

fn span(rows: usize, width: usize, element_size: usize) -> Result<usize, CudaError> {
    rows.checked_mul(width)
        .filter(|&n| n <= isize::MAX as usize / element_size)
        .ok_or(SPAN_OVERFLOW)
}

fn plan(
    options: ResidentS0McOptions,
    heavy_atoms: usize,
    torsions: usize,
) -> Result<ResidentS0McSpans, CudaError> {
    options.local_opt.validate()?;
    let moves = options.moves;
    let [translation, rotation, torsion] = moves.probabilities;
    let weights = translation + rotation + if torsions == 0 { 0.0 } else { torsion };
    if options.chains == 0
        || options.modes == 0
        || options.max_device_bytes == 0
        || heavy_atoms == 0
        || !weights.is_finite()
        || weights <= 0.0
        || moves
            .probabilities
            .into_iter()
            .chain([
                moves.translation_step_angstrom,
                moves.rotation_step_rad,
                moves.torsion_step_rad,
                options.temperature_energy,
                options.feasibility_tolerance_angstrom,
            ])
            .any(|value| !value.is_finite() || value < 0.0)
    {
        return Err(INVALID_OPTIONS);
    }

    for width in [
        options.chains,
        options.steps,
        options.modes,
        heavy_atoms,
        torsions,
    ] {
        u32::try_from(width).map_err(|_| SPAN_OVERFLOW)?;
    }
    let rounds = INIT_ATTEMPTS_PER_CHAIN
        .checked_add(options.steps)
        .ok_or(SPAN_OVERFLOW)?;
    let receipts = span(rounds, options.chains, size_of::<u64>())?;
    let maximum_replay_evaluations = u64::try_from(receipts).map_err(|_| SPAN_OVERFLOW)?;
    let maximum_joint_evaluations = maximum_replay_evaluations
        .checked_mul(options.local_opt.max_evaluations.into())
        .ok_or(SPAN_OVERFLOW)?;
    // The total reservation must cover both categories without wrapping.
    maximum_joint_evaluations
        .checked_add(maximum_replay_evaluations)
        .ok_or(SPAN_OVERFLOW)?;
    let capacity = options.modes.max(64);
    let bank_pool = capacity
        .checked_mul(4)
        .and_then(|n| n.max(options.chains).checked_add(options.chains))
        .ok_or(SPAN_OVERFLOW)?
        .min(receipts);
    Ok(ResidentS0McSpans {
        receipts,
        receipt_torsions: span(receipts, torsions, size_of::<f64>())?,
        receipt_heavy_coordinates: span(receipts, heavy_atoms, size_of::<[f64; 3]>())?,
        chain_torsions: span(options.chains, torsions, size_of::<f64>())?,
        bank_pool,
        bank_ranked: bank_pool.min(capacity),
        selected: options.modes,
        maximum_joint_evaluations,
        maximum_replay_evaluations,
    })
}

impl ResidentS0McRequest<'_> {
    /// Validate controls and return element counts without accessing CUDA.
    pub fn spans(&self) -> Result<ResidentS0McSpans, CudaError> {
        self.search_box.validate().map_err(|_| INVALID_OPTIONS)?;
        if self.receptor.is_empty()
            || self.ligand.len() != self.heavy_atoms.len()
            || self.kinematics.fragment_tree_indices().is_none()
        {
            return Err(INVALID_OPTIONS);
        }
        plan(
            self.options,
            self.heavy_atoms.len(),
            self.kinematics.joints().len(),
        )
    }
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
#[allow(dead_code)] // Device-only offsets share this ABI definition.
#[path = "../../../device/fd-cuda-kernels/src/ferrum_mc_abi.rs"]
pub(crate) mod abi;

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
pub(crate) struct PreparedResidentS0Mc<'a> {
    pub(crate) settings: abi::Settings,
    pub(crate) layout: abi::Layout,
    pub(crate) packed: crate::ferrum::PackedOpt,
    pub(crate) receptor_world: Vec<[f64; 3]>,
    pub(crate) reference_world: Vec<[f64; 3]>,
    pub(crate) axes: Vec<[u32; 2]>,
    pub(crate) enclosing: &'a [u32],
    pub(crate) owners: &'a [u32],
    pub(crate) device_bytes: u64,
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
pub(crate) struct ResidentS0McReadback {
    pub(crate) receipts: Vec<abi::Receipt>,
    pub(crate) torsions: Vec<f64>,
    pub(crate) ids: Vec<u64>,
    pub(crate) selected: Vec<u64>,
    pub(crate) bank: abi::BankReceipt,
    pub(crate) timing: ResidentS0McTiming,
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
fn array(v: fd_core::Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
impl<'a> PreparedResidentS0Mc<'a> {
    fn new(request: &ResidentS0McRequest<'a>) -> Result<Self, CudaError> {
        use crate::ferrum::{pack_opt, S0Opt00Request};

        let spans = request.spans()?;
        let options = request.options;
        let reference = request.kinematics.reference_coords();
        let joints = request.kinematics.joints();
        let (enclosing, owners) = request
            .kinematics
            .fragment_tree_indices()
            .ok_or(INVALID_OPTIONS)?;
        let word = |value| u32::try_from(value).map_err(|_| SPAN_OVERFLOW);
        let packed = pack_opt(&S0Opt00Request {
            receptor: request.receptor,
            ligand: request.ligand,
            heavy_atoms: request.heavy_atoms,
            pairs: request.pairs,
            kinematics: request.kinematics,
            pose: &Pose::identity(joints.len()),
            search_box: Some(request.search_box),
            options: options.local_opt,
        })?;
        let settings = abi::Settings {
            seed: options.seed,
            ligand_identity_hash: options.ligand_identity_hash,
            chains: word(options.chains)?,
            steps: word(options.steps)?,
            modes: word(options.modes)?,
            receptor: word(request.receptor.len())?,
            atoms: word(reference.len())?,
            heavy: word(request.heavy_atoms.len())?,
            torsions: word(joints.len())?,
            hessian: word(packed.hessian)?,
            pivot: array(request.kinematics.pivot_ref()),
            low: array(request.search_box.min_corner()),
            high: array(request.search_box.max_corner()),
            temperature: options.temperature_energy,
            translation_step: options.moves.translation_step_angstrom,
            rotation_step: options.moves.rotation_step_rad,
            torsion_step: options.moves.torsion_step_rad,
            probabilities: options.moves.probabilities,
            feasibility_tolerance: options.feasibility_tolerance_angstrom,
            stiffness: packed.batch.config.stiffness,
            _pad: 0,
        };
        let layout = settings.layout().ok_or(SPAN_OVERFLOW)?;
        if (layout.rows, layout.emitted_torsions, layout.emitted_coords)
            != (
                spans.receipts,
                spans.receipt_torsions,
                spans.receipt_heavy_coordinates,
            )
        {
            return Err(SPAN_OVERFLOW);
        }
        let buffers = [
            (1, size_of::<abi::Settings>()),
            (1, size_of_val(&packed.config)),
            (
                packed.batch.receptor.len(),
                size_of::<crate::ferrum::abi::Site>(),
            ),
            (request.receptor.len(), size_of::<[f64; 3]>()),
            (
                packed.batch.ligand.len(),
                size_of::<crate::ferrum::abi::Site>(),
            ),
            (packed.heavy.len(), size_of::<u32>()),
            (packed.batch.offsets.len(), size_of::<u32>()),
            (
                packed.batch.edges.len(),
                size_of::<crate::ferrum::abi::Neighbor>(),
            ),
            (packed.atoms.len(), size_of::<crate::FdLocalOptAtomF32>()),
            (packed.joints.len(), size_of::<crate::FdTorsionJointU32>()),
            (packed.moving.len(), size_of::<u32>()),
            (reference.len(), size_of::<[f64; 3]>()),
            (joints.len(), size_of::<[u32; 2]>()),
            (enclosing.len(), size_of::<u32>()),
            (owners.len(), size_of::<u32>()),
            (layout.search_words, size_of::<u64>()),
            (layout.bank_words, size_of::<u64>()),
            (layout.rows, size_of::<abi::Receipt>()),
            (layout.emitted_torsions, size_of::<f64>()),
            (layout.emitted_coords, size_of::<[f64; 3]>()),
            (layout.rows, size_of::<u64>()),
            (options.modes, size_of::<u64>()),
            (1, size_of::<abi::BankReceipt>()),
        ];
        let device_bytes = buffers.into_iter().try_fold(0u64, |sum, (count, width)| {
            word(count)?;
            let bytes = span(count.max(1), width, 1)?;
            sum.checked_add(u64::try_from(bytes).map_err(|_| SPAN_OVERFLOW)?)
                .ok_or(SPAN_OVERFLOW)
        })?;
        if device_bytes > options.max_device_bytes {
            return Err(CudaError::InvalidInput(
                "resident S0 MC workspace exceeds device byte budget",
            ));
        }
        Ok(Self {
            settings,
            layout,
            packed,
            receptor_world: request
                .receptor
                .iter()
                .map(|site| array(site.position))
                .collect(),
            reference_world: reference.iter().copied().map(array).collect(),
            axes: joints
                .iter()
                .map(|joint| Ok([word(joint.parent_atom)?, word(joint.child_atom)?]))
                .collect::<Result<_, CudaError>>()?,
            enclosing,
            owners,
            device_bytes,
        })
    }
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
const INVALID_RECEIPT: CudaError =
    CudaError::InvalidInput("invalid resident S0 MC completion receipt");

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
pub(crate) fn decode(
    prepared: &PreparedResidentS0Mc<'_>,
    raw: ResidentS0McReadback,
) -> Result<ResidentS0McResult, CudaError> {
    let settings = &prepared.settings;
    let layout = &prepared.layout;
    let chains = settings.chains as usize;
    let torsions = settings.torsions as usize;
    let selected_count = raw.bank.length as usize;
    let timing = raw.timing;
    if raw.bank.status != 0
        || raw.receipts.len() != layout.rows
        || raw.ids.len() != layout.rows
        || raw.torsions.len() != layout.emitted_torsions
        || selected_count > layout.output_count
        || selected_count > raw.selected.len()
        || raw.selected.len() > settings.modes as usize
        || [
            timing.upload_ms,
            timing.search_kernel_ms,
            timing.bank_kernel_ms,
            timing.download_ms,
        ]
        .into_iter()
        .any(|time| !time.is_finite() || time < 0.0)
    {
        return Err(INVALID_RECEIPT);
    }

    let proposal = |row: usize| (row / chains + 1).saturating_sub(abi::INIT_ATTEMPTS);
    let order = |left: usize, right: usize| {
        let key = |row| (row % chains, proposal(row), raw.ids[row]);
        (raw.receipts[left].objective + 0.0)
            .total_cmp(&(raw.receipts[right].objective + 0.0))
            .then_with(|| key(left).cmp(&key(right)))
    };
    let mut work = ResidentS0McWork::default();
    let mut next_id = 1u64;
    let mut best = None;
    let mut has_feasible = false;
    let mut initialized = vec![false; chains];
    for (index, row) in raw.receipts.iter().enumerate() {
        let chain = index % chains;
        let init = proposal(index) == 0;
        let attempted = row.attempted == 1;
        let eligible = row.eligible == 1;
        if row.error != 0
            || [
                row.attempted,
                row.eligible,
                row.feasible,
                row.accepted,
                row.replay_evaluations,
            ]
            .into_iter()
            .any(|flag| flag > 1)
            || row.evaluations > prepared.packed.config.max_evaluations
            || row.iterations > prepared.packed.config.max_iterations
            || (!eligible && (row.feasible != 0 || row.accepted != 0 || raw.ids[index] != 0))
            || attempted != (initialized[chain] != init)
        {
            return Err(INVALID_RECEIPT);
        }
        if !attempted {
            if eligible
                || row.evaluations != 0
                || row.replay_evaluations != 0
                || row.iterations != 0
            {
                return Err(INVALID_RECEIPT);
            }
            continue;
        }
        let invalid_initial = row.termination == crate::ferrum::abi::INVALID_INITIAL;
        if row.replay_evaluations != u32::from(!invalid_initial) {
            return Err(INVALID_RECEIPT);
        }
        let termination = if invalid_initial {
            LocalOptTermination::NumericalFailure
        } else {
            LocalOptTermination::from_status(row.termination)?
        };
        if eligible
            == matches!(
                termination,
                LocalOptTermination::NumericalFailure | LocalOptTermination::LineSearchFailed
            )
        {
            return Err(INVALID_RECEIPT);
        }
        if eligible {
            let [a, b, c, d, e] = row.terms;
            if raw.ids[index] != next_id
                || !row.objective.is_finite()
                || row.penalty < 0.0
                || row.objective != a + b + c + d + e + row.penalty
                || !row.violation.is_finite()
                || row.violation < 0.0
                || (row.violation <= settings.feasibility_tolerance) != (row.feasible == 1)
                || (init && row.accepted != 1)
            {
                return Err(INVALID_RECEIPT);
            }
            has_feasible |= row.feasible == 1;
            next_id = next_id.checked_add(1).ok_or(INVALID_RECEIPT)?;
            if best.is_none_or(|old| order(index, old).is_lt()) {
                best = Some(index);
            }
        }
        work.joint_evaluations += u64::from(row.evaluations);
        work.replay_evaluations += u64::from(row.replay_evaluations);
        work.local_iterations += u64::from(row.iterations);
        work.local_truncations += u64::from(
            eligible
                && matches!(
                    termination,
                    LocalOptTermination::MaximumIterations
                        | LocalOptTermination::MaximumEvaluations
                ),
        );
        work.infeasible += u64::from(eligible && row.feasible == 0);
        if init {
            work.initialization_attempts += 1;
            if eligible {
                initialized[chain] = true;
                work.chains_initialized += 1;
            }
        } else {
            work.proposals_attempted += 1;
            work.proposals_accepted += u64::from(row.accepted);
            work.local_failures += u64::from(!eligible);
        }
    }
    if has_feasible != (selected_count != 0)
        || raw.bank.best != best.map_or(abi::NO_ROW, |index| index as u64)
        || work.proposals_attempted != work.chains_initialized * u64::from(settings.steps)
    {
        return Err(INVALID_RECEIPT);
    }

    let candidate = |index: usize| -> Result<ResidentS0McCandidate, CudaError> {
        let row = raw.receipts.get(index).ok_or(INVALID_RECEIPT)?;
        if row.eligible != 1
            || row.terms.into_iter().any(|term| !term.is_finite())
            || !row.penalty.is_finite()
            || row.penalty < 0.0
        {
            return Err(INVALID_RECEIPT);
        }
        let [x, y, z] = row.translation;
        let [w, qx, qy, qz] = row.rotation;
        let norm_sq = w * w + qx * qx + qy * qy + qz * qz;
        if !norm_sq.is_finite() || (norm_sq - 1.0).abs() > 32.0 * f64::EPSILON {
            return Err(INVALID_RECEIPT);
        }
        let pose = Pose {
            translation: fd_core::Vec3::new(x, y, z),
            orientation: fd_core::UnitQuaternion::new_normalized(w, qx, qy, qz)
                .map_err(|_| INVALID_RECEIPT)?,
            torsions: raw.torsions[index * torsions..(index + 1) * torsions].to_vec(),
        };
        pose.validate().map_err(|_| INVALID_RECEIPT)?;
        let [inter_lj_repulsive, inter_lj_attractive, inter_steric_barrier, intra_lj_repulsive, intra_lj_attractive] =
            row.terms;
        Ok(ResidentS0McCandidate {
            candidate_id: raw.ids[index],
            chain_id: index % chains,
            proposal_index: proposal(index),
            pose,
            terms: PhysicalTerms {
                inter_lj_repulsive,
                inter_lj_attractive,
                inter_steric_barrier,
                intra_lj_repulsive,
                intra_lj_attractive,
            },
            box_penalty: row.penalty,
            max_box_violation_angstrom: row.violation,
            feasible: row.feasible == 1,
            termination: LocalOptTermination::from_status(row.termination)?,
            local_iterations: row.iterations,
            joint_evaluations: row.evaluations,
        })
    };
    let mut candidates = Vec::with_capacity(selected_count);
    let mut previous = None;
    for &row in &raw.selected[..selected_count] {
        let index = usize::try_from(row).map_err(|_| INVALID_RECEIPT)?;
        let decoded = candidate(index)?;
        if !decoded.feasible || previous.is_some_and(|last| !order(last, index).is_lt()) {
            return Err(INVALID_RECEIPT);
        }
        candidates.push(decoded);
        previous = Some(index);
    }
    let stop = if work.chains_initialized == 0 {
        ResidentS0McStop::AllChainsFailedInitialization
    } else if candidates.is_empty() {
        ResidentS0McStop::NoFeasiblePoses
    } else {
        ResidentS0McStop::Completed
    };
    Ok(ResidentS0McResult {
        stop,
        candidates,
        best: best.map(candidate).transpose()?,
        work,
        timing,
        device_bytes: prepared.device_bytes,
    })
}

/// Run one checked, direct S0 opt00 search and select the ranked poses on the device.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub fn run_resident_s0_mc(
    session: &crate::CudaSession,
    request: &ResidentS0McRequest<'_>,
) -> Result<ResidentS0McResult, CudaError> {
    let prepared = PreparedResidentS0Mc::new(request)?;
    let raw = crate::driver::run_s0_mc(session, &prepared)?;
    decode(&prepared, raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> ResidentS0McOptions {
        ResidentS0McOptions {
            seed: 42,
            ligand_identity_hash: 37,
            chains: 128,
            steps: 30,
            local_opt: LocalOptOptions {
                max_evaluations: 128,
                ..LocalOptOptions::default()
            },
            modes: 9,
            moves: ResidentS0McMoves {
                probabilities: [0.3, 0.3, 0.4],
                translation_step_angstrom: 1.0,
                rotation_step_rad: 0.25,
                torsion_step_rad: 0.35,
            },
            temperature_energy: 1.2,
            feasibility_tolerance_angstrom: 0.1,
            max_device_bytes: 128 * 1024 * 1024,
        }
    }

    #[test]
    fn completion_replays_logical_rows_and_preserves_displacement() {
        let pivot = fd_core::Vec3::new(10.0, 20.0, 30.0);
        let receptor = [FerrumAtom {
            atomic_number: 6,
            position: fd_core::Vec3::new(11.0, 20.0, 30.0),
        }];
        let ligand = [FerrumAtom {
            atomic_number: 6,
            position: pivot,
        }];
        let kinematics = MolecularKinematics::new(vec![pivot], pivot, vec![]).unwrap();
        let mut options = options();
        options.chains = 1;
        options.steps = 1;
        options.modes = 1;
        let request = ResidentS0McRequest {
            receptor: &receptor,
            ligand: &ligand,
            heavy_atoms: &[0],
            pairs: &[],
            kinematics: &kinematics,
            search_box: SearchBox::new(pivot, fd_core::Vec3::new(8.0, 8.0, 8.0)).unwrap(),
            options,
        };
        let prepared = PreparedResidentS0Mc::new(&request).unwrap();
        assert_eq!(prepared.settings.pivot, [10.0, 20.0, 30.0]);
        assert_eq!(prepared.packed.heavy, [0]);
        assert_eq!(prepared.receptor_world, [[11.0, 20.0, 30.0]]);
        assert_eq!(prepared.reference_world, [[10.0, 20.0, 30.0]]);
        assert!(prepared.axes.is_empty());
        assert!(prepared.enclosing.is_empty());
        assert_eq!(prepared.owners, [0]);
        let raw = |selected| {
            let mut receipts = vec![abi::Receipt::default(); 6];
            receipts[0] = abi::Receipt {
                attempted: 1,
                eligible: 1,
                accepted: 1,
                feasible: 1,
                evaluations: 2,
                replay_evaluations: 1,
                rotation: [1.0, 0.0, 0.0, 0.0],
                ..abi::Receipt::default()
            };
            receipts[5] = abi::Receipt {
                accepted: 0,
                translation: [0.125, 0.0, 0.0],
                objective: -1.0,
                terms: [0.0, -1.0, 0.0, 0.0, 0.0],
                ..receipts[0]
            };
            ResidentS0McReadback {
                receipts,
                torsions: vec![],
                ids: vec![1, 0, 0, 0, 0, 2],
                selected: vec![selected],
                bank: abi::BankReceipt {
                    status: 0,
                    length: 1,
                    best: 5,
                },
                timing: ResidentS0McTiming::default(),
            }
        };
        let result = decode(&prepared, raw(5)).unwrap();
        assert_eq!(result.stop, ResidentS0McStop::Completed);
        assert_eq!(result.work.joint_evaluations, 4);
        assert_eq!(result.work.replay_evaluations, 2);
        assert_eq!(result.work.proposals_attempted, 1);
        assert_eq!(result.work.proposals_accepted, 0);
        assert_eq!(result.candidates[0].candidate_id, 2);
        assert_eq!(result.candidates[0].pose.translation.x, 0.125);
        assert!(decode(&prepared, raw(4)).is_err());
        let mut incomplete = raw(5);
        incomplete.receipts[5].attempted = 0;
        assert!(decode(&prepared, incomplete).is_err());
        let failed_proposal = |termination, replay_evaluations| {
            let mut receipt = raw(0);
            receipt.receipts[5] = abi::Receipt {
                attempted: 1,
                evaluations: 2,
                termination,
                replay_evaluations,
                ..abi::Receipt::default()
            };
            receipt.ids[5] = 0;
            receipt.bank.best = 0;
            receipt
        };
        for (termination, replay) in [(3, 1), (4, 1), (crate::ferrum::abi::INVALID_INITIAL, 0)] {
            let result = decode(&prepared, failed_proposal(termination, replay)).unwrap();
            assert_eq!(result.work.local_failures, 1);
            assert_eq!(result.work.replay_evaluations, 1 + u64::from(replay));
            assert!(decode(&prepared, failed_proposal(termination, 1 - replay)).is_err());
        }

        assert!(PreparedResidentS0Mc::new(&ResidentS0McRequest {
            options: ResidentS0McOptions {
                max_device_bytes: prepared.device_bytes - 1,
                ..options
            },
            ..request
        })
        .is_err());
    }

    #[test]
    fn spans_include_all_retry_rows_and_separate_replay_work() {
        let spans = plan(options(), 16, 6).unwrap();
        assert_eq!(spans.receipts, 4480);
        assert_eq!(spans.receipt_torsions, 26_880);
        assert_eq!(spans.receipt_heavy_coordinates, 71_680);
        assert_eq!(spans.chain_torsions, 768);
        assert_eq!(
            (spans.bank_pool, spans.bank_ranked, spans.selected),
            (384, 64, 9)
        );
        assert_eq!(spans.maximum_joint_evaluations, 573_440);
        assert_eq!(spans.maximum_replay_evaluations, 4480);
    }

    #[test]
    fn spans_cover_initialization_and_first_wide_proposal_round() {
        let mut options = options();
        options.chains = 257;
        options.steps = 1;
        assert_eq!(plan(options, 1, 0).unwrap().bank_pool, 514);
    }

    #[test]
    fn spans_reject_overflow_and_unusable_moves() {
        let mut request = options();
        request.chains = u32::MAX as usize;
        request.steps = u32::MAX as usize;
        assert!(matches!(
            plan(request, 16, 6),
            Err(CudaError::InvalidInput(_))
        ));
        let mut request = options();
        request.moves.probabilities = [0.0, 0.0, 1.0];
        assert!(plan(request, 16, 0).is_err());
        assert!(plan(request, 16, 1).is_ok());
        request.temperature_energy = f64::NAN;
        assert!(plan(request, 16, 1).is_err());
    }
}
