//! Versioned, validated search-state checkpoint container (P1 #18).
//!
//! This module defines and validates the on-disk state contract only. It does
//! not resume a search: `Pcg64` does not export its state, so the per-chain
//! generator state is carried as caller-supplied opaque words. Until the
//! search loop can restore every field recorded here, a loaded checkpoint
//! must not be used to continue a run (see `docs/cuda-backend-spec.md`:
//! coordinates alone are not sufficient).
//!
//! Orientations are the one non-bit-exact field: `fd-core` has no exact
//! quaternion constructor, so decode renormalizes and may differ by a few ulps
//! (bounded and checked; a larger difference is rejected).
//!
//! Layout, little endian: `magic | schema u32 | run_digest | strategy
//! (len u32, utf8) | strategy_version u32 | seed u64 | accounting (14×u64 +
//! cancelled u8) | chain_count u32 | chains | candidate_count u32 | candidates |
//! sha256(all preceding bytes)`. Floats are stored as raw bit patterns and
//! must be finite.

use crate::cache::{sha256, Digest256, Reader};
use crate::mc_search::{CandidatePose, LocalTermination, PoseEnergy, SearchAccounting};
use fd_core::{Pose, UnitQuaternion, Vec3};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub const CHECKPOINT_SCHEMA_VERSION: u32 = 1;
const MAGIC: &[u8; 8] = b"FDCKPT\0\x01";
const MAX_STRATEGY_BYTES: usize = 256;

/// Everything needed to identify what produced the state. A checkpoint is
/// valid only for the exact `run_digest` (inputs, scorer, grid, search
/// configuration) that the resuming run recomputes.
#[derive(Clone, Debug, PartialEq)]
pub struct SearchCheckpoint {
    pub run_digest: Digest256,
    pub strategy_name: String,
    pub strategy_version: u32,
    pub seed: u64,
    pub accounting: SearchAccounting,
    pub chains: Vec<ChainState>,
    pub candidates: Vec<CandidatePose>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChainState {
    pub chain_id: u64,
    /// Proposals fully accounted for in `accounting`.
    pub next_proposal_index: u64,
    /// Opaque generator state; the caller defines and owns its meaning.
    pub rng_state: [u8; 32],
    pub current_pose: Pose,
    pub current_energy: PoseEnergy,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckpointError {
    Io(String),
    BadMagic,
    Truncated,
    TrailingBytes,
    ChecksumMismatch,
    SchemaMismatch {
        found: u32,
        expected: u32,
    },
    /// The checkpoint belongs to a different run.
    RunMismatch,
    InvalidField(&'static str),
    NonFinite(&'static str),
    /// A claimed element count cannot fit in the bytes present.
    CountExceedsData(&'static str),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid search checkpoint: {self:?}")
    }
}

impl std::error::Error for CheckpointError {}

impl From<io::Error> for CheckpointError {
    fn from(e: io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

struct W(Vec<u8>);

impl W {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn usize(&mut self, v: usize, what: &'static str) -> Result<(), CheckpointError> {
        self.u64(u64::try_from(v).map_err(|_| CheckpointError::InvalidField(what))?);
        Ok(())
    }
    fn f64(&mut self, v: f64, what: &'static str) -> Result<(), CheckpointError> {
        if !v.is_finite() {
            return Err(CheckpointError::NonFinite(what));
        }
        self.u64(v.to_bits());
        Ok(())
    }
    fn vec3(&mut self, v: Vec3, what: &'static str) -> Result<(), CheckpointError> {
        self.f64(v.x, what)?;
        self.f64(v.y, what)?;
        self.f64(v.z, what)
    }
    fn pose(&mut self, p: &Pose) -> Result<(), CheckpointError> {
        self.vec3(p.translation, "translation")?;
        for c in p.orientation.as_array() {
            self.f64(c, "orientation")?;
        }
        self.u32(
            u32::try_from(p.torsions.len())
                .map_err(|_| CheckpointError::InvalidField("torsions"))?,
        );
        for &t in &p.torsions {
            self.f64(t, "torsion")?;
        }
        Ok(())
    }
    fn energy(&mut self, e: &PoseEnergy) -> Result<(), CheckpointError> {
        self.f64(e.intermolecular, "intermolecular")?;
        self.f64(e.intramolecular, "intramolecular")?;
        self.f64(e.box_penalty, "box_penalty")?;
        self.f64(e.constraint_penalty, "constraint_penalty")?;
        self.f64(e.search_objective, "search_objective")
    }
}

fn termination_code(t: LocalTermination) -> u8 {
    match t {
        LocalTermination::GradientConverged => 1,
        LocalTermination::BestStateNotConverged => 2,
        LocalTermination::MaximumIterations => 3,
        LocalTermination::MaximumEvaluations => 4,
        LocalTermination::LineSearchFailed => 5,
    }
}

fn termination_from(code: u8) -> Option<LocalTermination> {
    Some(match code {
        1 => LocalTermination::GradientConverged,
        2 => LocalTermination::BestStateNotConverged,
        3 => LocalTermination::MaximumIterations,
        4 => LocalTermination::MaximumEvaluations,
        5 => LocalTermination::LineSearchFailed,
        _ => return None,
    })
}

struct Rd<'a>(Reader<'a>);

impl Rd<'_> {
    fn tr<T>(r: Result<T, crate::cache::ShortRead>) -> Result<T, CheckpointError> {
        r.map_err(|_| CheckpointError::Truncated)
    }
    fn u8(&mut self) -> Result<u8, CheckpointError> {
        Self::tr(self.0.u8())
    }
    fn u32(&mut self) -> Result<u32, CheckpointError> {
        Self::tr(self.0.u32())
    }
    fn u64(&mut self) -> Result<u64, CheckpointError> {
        Self::tr(self.0.u64())
    }
    fn usize(&mut self, what: &'static str) -> Result<usize, CheckpointError> {
        usize::try_from(self.u64()?).map_err(|_| CheckpointError::InvalidField(what))
    }
    fn f64(&mut self, what: &'static str) -> Result<f64, CheckpointError> {
        let v = Self::tr(self.0.f64())?;
        if v.is_finite() {
            Ok(v)
        } else {
            Err(CheckpointError::NonFinite(what))
        }
    }
    fn vec3(&mut self, what: &'static str) -> Result<Vec3, CheckpointError> {
        Ok(Vec3::new(self.f64(what)?, self.f64(what)?, self.f64(what)?))
    }
    /// Validate a count against the bytes left, using a lower bound on the
    /// size of one element, before any allocation.
    fn count(&mut self, what: &'static str, min_elem: usize) -> Result<usize, CheckpointError> {
        let n = self.u32()? as usize;
        if n.checked_mul(min_elem)
            .is_none_or(|b| b > self.0.remaining())
        {
            return Err(CheckpointError::CountExceedsData(what));
        }
        Ok(n)
    }
    fn pose(&mut self) -> Result<Pose, CheckpointError> {
        let translation = self.vec3("translation")?;
        let q = [
            self.f64("orientation")?,
            self.f64("orientation")?,
            self.f64("orientation")?,
            self.f64("orientation")?,
        ];
        // `new_normalized` renormalizes; require the stored value to be the
        // exact canonical unit quaternion so decode never alters state.
        let orientation = UnitQuaternion::new_normalized(q[0], q[1], q[2], q[3])
            .map_err(|_| CheckpointError::InvalidField("orientation"))?;
        let back = orientation.as_array();
        if back
            .iter()
            .zip(q)
            .any(|(a, b)| (a - b).abs() > 4.0 * f64::EPSILON)
        {
            return Err(CheckpointError::InvalidField("orientation not unit"));
        }
        let n = self.count("torsions", 8)?;
        let mut torsions = Vec::with_capacity(n);
        for _ in 0..n {
            torsions.push(self.f64("torsion")?);
        }
        Ok(Pose {
            translation,
            orientation,
            torsions,
        })
    }
    fn energy(&mut self) -> Result<PoseEnergy, CheckpointError> {
        Ok(PoseEnergy {
            intermolecular: self.f64("intermolecular")?,
            intramolecular: self.f64("intramolecular")?,
            box_penalty: self.f64("box_penalty")?,
            constraint_penalty: self.f64("constraint_penalty")?,
            search_objective: self.f64("search_objective")?,
        })
    }
}

impl SearchCheckpoint {
    pub fn encode(&self) -> Result<Vec<u8>, CheckpointError> {
        if self.strategy_name.is_empty() || self.strategy_name.len() > MAX_STRATEGY_BYTES {
            return Err(CheckpointError::InvalidField("strategy_name"));
        }
        let mut w = W(Vec::new());
        w.0.extend_from_slice(MAGIC);
        w.u32(CHECKPOINT_SCHEMA_VERSION);
        w.0.extend_from_slice(self.run_digest.as_bytes());
        w.u32(self.strategy_name.len() as u32);
        w.0.extend_from_slice(self.strategy_name.as_bytes());
        w.u32(self.strategy_version);
        w.u64(self.seed);
        let a = &self.accounting;
        for (v, what) in [
            (a.chains_requested, "chains_requested"),
            (a.chains_initialized, "chains_initialized"),
            (
                a.chains_failed_initialization,
                "chains_failed_initialization",
            ),
            (a.init_attempts, "init_attempts"),
            (a.proposals_attempted, "proposals_attempted"),
            (a.proposals_accepted_mc, "proposals_accepted_mc"),
            (a.proposals_rejected_mc, "proposals_rejected_mc"),
            (
                a.proposals_rejected_local_failure,
                "proposals_rejected_local_failure",
            ),
            (a.proposals_truncated_local, "proposals_truncated_local"),
            (a.proposals_infeasible, "proposals_infeasible"),
            (a.total_joint_evaluations, "total_joint_evaluations"),
            (
                a.total_energy_only_evaluations,
                "total_energy_only_evaluations",
            ),
            (a.total_local_iterations, "total_local_iterations"),
        ] {
            w.usize(v, what)?;
        }
        w.u8(u8::from(a.cancelled));
        w.u32(
            u32::try_from(self.chains.len())
                .map_err(|_| CheckpointError::InvalidField("chains"))?,
        );
        for c in &self.chains {
            w.u64(c.chain_id);
            w.u64(c.next_proposal_index);
            w.0.extend_from_slice(&c.rng_state);
            w.pose(&c.current_pose)?;
            w.energy(&c.current_energy)?;
        }
        w.u32(
            u32::try_from(self.candidates.len())
                .map_err(|_| CheckpointError::InvalidField("candidates"))?,
        );
        for c in &self.candidates {
            w.u64(c.candidate_id);
            w.usize(c.chain_id, "chain_id")?;
            w.usize(c.proposal_index, "proposal_index")?;
            w.pose(&c.pose)?;
            w.energy(&c.energy)?;
            for coords in [&c.heavy_coords, &c.atom_coords] {
                w.u32(
                    u32::try_from(coords.len())
                        .map_err(|_| CheckpointError::InvalidField("coords"))?,
                );
                for &p in coords {
                    w.vec3(p, "coords")?;
                }
            }
            w.u8(termination_code(c.local_termination));
            w.u8(u8::from(c.local_truncated));
            w.usize(c.local_evaluations, "local_evaluations")?;
            w.usize(c.local_iterations, "local_iterations")?;
            w.f64(c.max_box_violation_angstrom, "max_box_violation")?;
            w.u8(u8::from(c.feasible));
        }
        let digest = sha256(&w.0);
        w.0.extend_from_slice(digest.as_bytes());
        Ok(w.0)
    }

    /// Decode and validate. `expected_run` must be the digest the resuming run
    /// computes from its own inputs; a mismatch is [`CheckpointError::RunMismatch`].
    pub fn decode(bytes: &[u8], expected_run: &Digest256) -> Result<Self, CheckpointError> {
        if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
            return Err(CheckpointError::BadMagic);
        }
        if bytes.len() < MAGIC.len() + 32 {
            return Err(CheckpointError::Truncated);
        }
        let (body, sum) = bytes.split_at(bytes.len() - 32);
        if sha256(body).as_bytes() != sum {
            return Err(CheckpointError::ChecksumMismatch);
        }
        let mut r = Rd(Reader::new(body));
        Rd::tr(r.0.take(MAGIC.len()))?;
        let schema = r.u32()?;
        if schema != CHECKPOINT_SCHEMA_VERSION {
            return Err(CheckpointError::SchemaMismatch {
                found: schema,
                expected: CHECKPOINT_SCHEMA_VERSION,
            });
        }
        let run_digest = Rd::tr(r.0.digest())?;
        if &run_digest != expected_run {
            return Err(CheckpointError::RunMismatch);
        }
        let name_len = r.u32()? as usize;
        if name_len == 0 || name_len > MAX_STRATEGY_BYTES {
            return Err(CheckpointError::InvalidField("strategy_name"));
        }
        let strategy_name = String::from_utf8(Rd::tr(r.0.take(name_len))?.to_vec())
            .map_err(|_| CheckpointError::InvalidField("strategy_name"))?;
        let strategy_version = r.u32()?;
        let seed = r.u64()?;
        let accounting = SearchAccounting {
            chains_requested: r.usize("chains_requested")?,
            chains_initialized: r.usize("chains_initialized")?,
            chains_failed_initialization: r.usize("chains_failed_initialization")?,
            init_attempts: r.usize("init_attempts")?,
            proposals_attempted: r.usize("proposals_attempted")?,
            proposals_accepted_mc: r.usize("proposals_accepted_mc")?,
            proposals_rejected_mc: r.usize("proposals_rejected_mc")?,
            proposals_rejected_local_failure: r.usize("proposals_rejected_local_failure")?,
            proposals_truncated_local: r.usize("proposals_truncated_local")?,
            proposals_infeasible: r.usize("proposals_infeasible")?,
            total_joint_evaluations: r.usize("total_joint_evaluations")?,
            total_energy_only_evaluations: r.usize("total_energy_only_evaluations")?,
            total_local_iterations: r.usize("total_local_iterations")?,
            cancelled: match r.u8()? {
                0 => false,
                1 => true,
                _ => return Err(CheckpointError::InvalidField("cancelled")),
            },
        };
        // Smallest chain: 8+8+32+ (24+32+4) + 40 bytes.
        let n_chains = r.count("chains", 148)?;
        let mut chains = Vec::with_capacity(n_chains);
        for _ in 0..n_chains {
            let chain_id = r.u64()?;
            let next_proposal_index = r.u64()?;
            let rng_state: [u8; 32] = Rd::tr(r.0.take(32))?.try_into().unwrap();
            chains.push(ChainState {
                chain_id,
                next_proposal_index,
                rng_state,
                current_pose: r.pose()?,
                current_energy: r.energy()?,
            });
        }
        let n_cands = r.count("candidates", 8)?;
        let mut candidates = Vec::with_capacity(n_cands);
        for _ in 0..n_cands {
            let candidate_id = r.u64()?;
            let chain_id = r.usize("chain_id")?;
            let proposal_index = r.usize("proposal_index")?;
            let pose = r.pose()?;
            let energy = r.energy()?;
            let mut sets: [Vec<Vec3>; 2] = [Vec::new(), Vec::new()];
            for set in &mut sets {
                let n = r.count("coords", 24)?;
                set.reserve(n);
                for _ in 0..n {
                    set.push(r.vec3("coords")?);
                }
            }
            let [heavy_coords, atom_coords] = sets;
            let local_termination = termination_from(r.u8()?)
                .ok_or(CheckpointError::InvalidField("local_termination"))?;
            let flag = |v: u8, what| match v {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(CheckpointError::InvalidField(what)),
            };
            let local_truncated = flag(r.u8()?, "local_truncated")?;
            let local_evaluations = r.usize("local_evaluations")?;
            let local_iterations = r.usize("local_iterations")?;
            let max_box_violation_angstrom = r.f64("max_box_violation")?;
            let feasible = flag(r.u8()?, "feasible")?;
            candidates.push(CandidatePose {
                candidate_id,
                chain_id,
                proposal_index,
                pose,
                energy,
                heavy_coords,
                atom_coords,
                local_termination,
                local_truncated,
                local_evaluations,
                local_iterations,
                max_box_violation_angstrom,
                feasible,
            });
        }
        if r.0.remaining() != 0 {
            return Err(CheckpointError::TrailingBytes);
        }
        Ok(Self {
            run_digest,
            strategy_name,
            strategy_version,
            seed,
            accounting,
            chains,
            candidates,
        })
    }
}

/// Write atomically: a crash leaves the previous checkpoint or none, never a
/// partial file at `path`. Fails if `path` is not creatable; never overwrites
/// through a symlink target other than by renaming over the path itself.
pub fn write_checkpoint(path: &Path, cp: &SearchCheckpoint) -> Result<(), CheckpointError> {
    let bytes = cp.encode()?;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path
        .file_name()
        .ok_or(CheckpointError::InvalidField("path"))?
        .to_string_lossy()
        .into_owned();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(".{name}.tmp-{}-{nanos}-{seq}", std::process::id()));
    let mut f = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let result = (|| -> Result<(), CheckpointError> {
        f.write_all(&bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)?;
        File::open(dir)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

pub fn read_checkpoint(
    path: &Path,
    expected_run: &Digest256,
) -> Result<SearchCheckpoint, CheckpointError> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    SearchCheckpoint::decode(&bytes, expected_run)
}
