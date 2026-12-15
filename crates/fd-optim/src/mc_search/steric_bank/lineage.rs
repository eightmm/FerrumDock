//! Opt-in ancestry trace for hard outputs of the CPU cooperative controller.
//!
//! Candidate IDs are local to a single seeded run. The caller binds each
//! observed ID to its task and run. Tracking uses fixed storage per walker.

use super::{CandidatePose, SearchConfig, SLOTS, WIDTH};

/// How the emitted candidate itself was produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineageEvent {
    Initialization,
    /// Independent Monte Carlo proposal before the checkpoint.
    PrefixMc,
    /// Monte Carlo proposal after the checkpoint restart.
    SuffixMc,
    FreshRestart,
    CheckpointPromotion,
    TerminalPromotion,
}

/// Origin of the walker state the candidate descends from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineageSource {
    Independent,
    Bank,
    Fresh,
    /// Fresh restart used because the hard bank could not supply a donor.
    FreshFallback,
}

/// Ancestry of one eligible hard candidate (IDs are `CandidatePose::candidate_id`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardLineage {
    /// Search seed. Combine it with the task and run identities when exporting.
    pub seed: u64,
    /// Ligand key used with the seed to derive the walker's RNG stream.
    pub ligand_identity_hash: u64,
    /// Slot that produced the candidate.
    pub slot: usize,
    /// Slot of the independent initialization the root belongs to.
    pub original_slot: usize,
    /// Hamiltonian index for the emitted energy. All hard outputs use index 0.
    pub current_level: usize,
    /// Hamiltonian index at the independent root, retained through promotion
    /// and bank donation. Indices follow `REPLICA_LAMBDAS_V2`.
    pub source_level: usize,
    /// Independent initialization (or successful fresh restart) ID.
    pub root_id: u64,
    /// Previous current state for a mutation, the soft queue ID for a
    /// promotion, and `None` for a new independent root.
    pub parent_id: Option<u64>,
    /// Promotions inherit the queued proposal index. Use the emitted
    /// candidate ID to distinguish observations within a run.
    pub proposal_index: usize,
    /// Proposal group of the emitting walker or its queued soft pose.
    /// Initialization and fresh restart events carry no epoch.
    /// The event records the checkpoint phase separately.
    pub source_epoch: Option<usize>,
    /// Number of checkpoint restarts behind the walker state (0 or 1).
    pub restart_generation: usize,
    /// Hard promotions along this ancestry, including a promoted bank donor.
    pub promotion_generation: usize,
    pub event: LineageEvent,
    pub source: LineageSource,
}

#[derive(Clone, Copy)]
struct Walker {
    current: u64,
    root: u64,
    original_slot: usize,
    source: LineageSource,
}

const UNSET: Walker = Walker {
    current: 0,
    root: 0,
    original_slot: 0,
    source: LineageSource::Independent,
};

type Observer<'a> = &'a dyn Fn(&CandidatePose, &HardLineage);

struct Trace<'a> {
    seed: u64,
    ligand_identity_hash: u64,
    observe: Observer<'a>,
    slots: [Walker; SLOTS],
    // All bank donors precede the single restart checkpoint. Earlier fresh
    // restarts can overwrite their slot before another walker uses the donor.
    initial_roots: [u64; SLOTS],
}

pub(super) struct LineageTracker<'a>(Option<Trace<'a>>);

impl<'a> LineageTracker<'a> {
    pub(super) fn off() -> Self {
        Self(None)
    }

    pub(super) fn active(&self) -> bool {
        self.0.is_some()
    }

    pub(super) fn new(search: &SearchConfig, observe: Observer<'a>) -> Self {
        Self(Some(Trace {
            seed: search.seed,
            ligand_identity_hash: search.ligand_identity_hash,
            observe,
            slots: [UNSET; SLOTS],
            initial_roots: [0; SLOTS],
        }))
    }

    /// A successful initialization or fresh restart starts a new independent root.
    pub(super) fn install(&mut self, slot: usize, cand: &CandidatePose, source: LineageSource) {
        if let Some(trace) = &mut self.0 {
            if source == LineageSource::Independent {
                trace.initial_roots[slot] = cand.candidate_id;
            }
            trace.slots[slot] = Walker {
                current: cand.candidate_id,
                root: cand.candidate_id,
                original_slot: slot,
                source,
            };
        }
    }

    /// Metropolis acceptance moves the current ID, whether or not the
    /// candidate was eligible for output.
    pub(super) fn accept(&mut self, slot: usize, id: u64) {
        if let Some(trace) = &mut self.0 {
            trace.slots[slot].current = id;
        }
    }

    /// Donating an existing hard pose consumes no evaluation or candidate ID.
    pub(super) fn bank_restart(&mut self, slot: usize, donor: &CandidatePose) {
        if let Some(trace) = &mut self.0 {
            debug_assert_ne!(trace.initial_roots[donor.chain_id], 0);
            trace.slots[slot] = Walker {
                current: donor.candidate_id,
                root: trace.initial_roots[donor.chain_id],
                original_slot: donor.chain_id,
                source: LineageSource::Bank,
            };
        }
    }

    pub(super) fn emit(
        &self,
        cand: &CandidatePose,
        event: LineageEvent,
        source_epoch: Option<usize>,
        queued_id: Option<u64>,
    ) {
        let Some(trace) = &self.0 else {
            return;
        };
        let w = trace.slots[cand.chain_id];
        debug_assert_ne!(w.root, 0);
        let source_level = w.original_slot % WIDTH;
        let parent_id = match event {
            LineageEvent::PrefixMc | LineageEvent::SuffixMc => Some(w.current),
            LineageEvent::Initialization | LineageEvent::FreshRestart => None,
            LineageEvent::CheckpointPromotion | LineageEvent::TerminalPromotion => queued_id,
        };
        (trace.observe)(
            cand,
            &HardLineage {
                seed: trace.seed,
                ligand_identity_hash: trace.ligand_identity_hash,
                slot: cand.chain_id,
                original_slot: w.original_slot,
                current_level: 0,
                source_level,
                root_id: w.root,
                parent_id,
                proposal_index: cand.proposal_index,
                source_epoch,
                restart_generation: usize::from(w.source != LineageSource::Independent),
                // In v1 a soft root reaches hard output through one promotion.
                promotion_generation: usize::from(source_level != 0),
                event,
                source: w.source,
            },
        );
    }
}
