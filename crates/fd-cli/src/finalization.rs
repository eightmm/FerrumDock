//! Shared candidate finalization: refinement dispositions, work accounting,
//! post-minimization reclustering and geometry validation.
//!
//! [`finalize_candidates`] is a pure function. It never evaluates an
//! objective: all work (including failed trials) is reported by the caller in
//! [`WorkSpent`] and only summed here. Inputs that cannot be ranked
//! consistently are rejected with [`FinalizationError`]; nothing is dropped
//! silently and no fallback is implicit (see [`FallbackPolicy`]).
//!
//! The archive (every input candidate, ranked by post-refinement score) is kept
//! distinct from the returned final modes (reclustered top-N).

use std::collections::BTreeSet;
use std::fmt;

use fd_core::Vec3;
use fd_optim::rmsd::{
    cluster_top_k, validate_pose_geometry, AutomorphismGroup, ClusteringConfig,
    DiversePoseCandidate, GeometryCheckConfig, GeometryViolation, PoseGeometryReport, RmsdError,
    RmsdMetric,
};

/// What happens to a candidate whose refinement did not produce a usable result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackPolicy {
    /// The candidate has no post-refinement state and is excluded from final modes.
    None,
    /// The pre-refinement coordinates and score are reported as the final state.
    KeepPreRefinement,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RefinementDisposition {
    NotRequested,
    /// Direct rescoring at unchanged coordinates (requires a post score).
    Rescored,
    /// Local minimization produced new coordinates and score.
    Minimized,
    /// Refinement ran and left the pose and score unchanged.
    Unchanged,
    Rejected {
        reason: String,
        fallback: FallbackPolicy,
    },
    Failed {
        reason: String,
        fallback: FallbackPolicy,
    },
    /// Budget exhausted. A post state is used when supplied, else `fallback`.
    Truncated {
        reason: String,
        fallback: FallbackPolicy,
    },
}

impl RefinementDisposition {
    pub fn label(&self) -> &'static str {
        match self {
            Self::NotRequested => "not-requested",
            Self::Rescored => "rescored",
            Self::Minimized => "minimized",
            Self::Unchanged => "unchanged",
            Self::Rejected { .. } => "rejected",
            Self::Failed { .. } => "failed",
            Self::Truncated { .. } => "truncated",
        }
    }

    fn fallback(&self) -> FallbackPolicy {
        match self {
            Self::Rejected { fallback, .. }
            | Self::Failed { fallback, .. }
            | Self::Truncated { fallback, .. } => *fallback,
            _ => FallbackPolicy::None,
        }
    }
}

/// Objective evaluations spent on one candidate's refinement. Failed or
/// discarded trials are counted separately, never hidden.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkSpent {
    pub accepted_evaluations: u64,
    pub failed_trial_evaluations: u64,
}

impl WorkSpent {
    pub fn total(&self) -> u64 {
        self.accepted_evaluations
            .saturating_add(self.failed_trial_evaluations)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateIdentity {
    pub candidate_id: u64,
    pub chain_id: usize,
    pub proposal_index: usize,
    pub source_seed: Option<u64>,
    pub pocket_id: Option<String>,
    pub member_id: Option<String>,
}

impl CandidateIdentity {
    pub fn new(candidate_id: u64) -> Self {
        Self {
            candidate_id,
            chain_id: 0,
            proposal_index: 0,
            source_seed: None,
            pocket_id: None,
            member_id: None,
        }
    }

    fn tie_break(&self) -> (usize, usize, u64) {
        (self.chain_id, self.proposal_index, self.candidate_id)
    }
}

/// Geometry validation summary of the pose that would be reported.
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryValidation {
    pub all_finite: bool,
    pub steric_clash: bool,
    pub max_box_violation_angstrom: f64,
    pub box_violation: bool,
    pub report: PoseGeometryReport,
}

impl GeometryValidation {
    /// Feasible for final-mode selection: finite, no box violation, no clash.
    pub fn feasible(&self) -> bool {
        self.all_finite && !self.box_violation && !self.steric_clash
    }
}

/// Validate `coords` with the shared `fd-optim` geometry rules. A box violation
/// is reported by `box_violation` when `search_box` is given.
pub fn validate_geometry(
    coords: &[Vec3],
    reference: Option<&[Vec3]>,
    bonds: &[(usize, usize)],
    search_box: Option<(Vec3, Vec3)>,
    config: &GeometryCheckConfig,
) -> Result<GeometryValidation, RmsdError> {
    let report = validate_pose_geometry(None, coords, reference, bonds, search_box, config)?;
    let steric_clash = report
        .violations
        .iter()
        .any(|v| matches!(v, GeometryViolation::InteratomicClash { .. }));
    let box_violation = report
        .violations
        .iter()
        .any(|v| matches!(v, GeometryViolation::OutsideSearchBox { .. }));
    Ok(GeometryValidation {
        all_finite: report.all_finite,
        steric_clash,
        max_box_violation_angstrom: report.max_box_violation_angstrom,
        box_violation,
        report,
    })
}

/// Result of a refinement attempt. `score` is in the candidate's rank reference.
#[derive(Clone, Debug, PartialEq)]
pub struct PostRefinement {
    pub score: f64,
    /// `None` keeps the pre-refinement coordinates (pure rescoring).
    pub coords: Option<Vec<Vec3>>,
    pub geometry: Option<GeometryValidation>,
}

#[derive(Clone, Debug)]
pub struct CandidateInput {
    pub identity: CandidateIdentity,
    /// Declares the scoring function/objective the scores belong to. Raw scores
    /// from different references are never compared.
    pub rank_reference: String,
    pub pre_score: f64,
    /// Coordinates used for clustering, in atom order, before refinement.
    pub pre_coords: Vec<Vec3>,
    pub pre_geometry: GeometryValidation,
    pub disposition: RefinementDisposition,
    pub work: WorkSpent,
    pub post: Option<PostRefinement>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ReclusterMetric {
    DirectRmsd,
    /// Exact or capped automorphism RMSD; the cap status is disclosed.
    SymmetryRmsd(AutomorphismGroup),
}

/// Reclustering of the archive on post-minimization coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct ArchiveReclusterSpec {
    pub metric: ReclusterMetric,
    pub rmsd_cutoff_angstrom: f64,
    pub max_modes: usize,
    pub energy_window: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum FinalizationError {
    Empty,
    MixedRankReference {
        expected: String,
        actual: String,
        candidate_id: u64,
    },
    NonFiniteScore {
        candidate_id: u64,
        what: &'static str,
    },
    NonFiniteCoordinates {
        candidate_id: u64,
    },
    DuplicateCandidate(u64),
    InconsistentDisposition {
        candidate_id: u64,
        message: &'static str,
    },
    Recluster(RmsdError),
}

impl fmt::Display for FinalizationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("finalization requires at least one candidate"),
            Self::MixedRankReference {
                expected,
                actual,
                candidate_id,
            } => write!(
                f,
                "candidate {candidate_id} ranks against `{actual}` but the batch uses `{expected}`"
            ),
            Self::NonFiniteScore { candidate_id, what } => {
                write!(f, "candidate {candidate_id} has a non-finite {what}")
            }
            Self::NonFiniteCoordinates { candidate_id } => {
                write!(f, "candidate {candidate_id} has non-finite coordinates")
            }
            Self::DuplicateCandidate(id) => write!(f, "duplicate candidate id {id}"),
            Self::InconsistentDisposition {
                candidate_id,
                message,
            } => write!(f, "candidate {candidate_id}: {message}"),
            Self::Recluster(e) => write!(f, "reclustering failed: {e}"),
        }
    }
}

impl std::error::Error for FinalizationError {}

#[derive(Clone, Debug, PartialEq)]
pub struct CandidateFinalizationRecord {
    pub identity: CandidateIdentity,
    pub rank_reference: String,
    pub pre_score: f64,
    /// 1-based over the whole archive by pre-refinement score.
    pub pre_rank: usize,
    pub disposition: RefinementDisposition,
    pub work: WorkSpent,
    /// `None` when the candidate has no usable final state.
    pub post_score: Option<f64>,
    /// 1-based over archive members with a final state.
    pub post_rank: Option<usize>,
    pub geometry: GeometryValidation,
    /// 1-based rank among returned modes, `None` for archive-only candidates.
    pub final_rank: Option<usize>,
}

/// A returned mode, in final rank order.
#[derive(Clone, Debug, PartialEq)]
pub struct FinalMode {
    pub rank: usize,
    pub candidate_id: u64,
    pub score: f64,
    pub coords: Vec<Vec3>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArchiveSummary {
    /// Every input candidate, post-rank order (stateless candidates last).
    pub records: Vec<CandidateFinalizationRecord>,
    pub archived: usize,
    pub returned: usize,
    /// Archived candidates with a final state that reclustering or the mode cap
    /// kept out of the returned modes.
    pub not_returned: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FinalizationReceipt {
    pub rank_reference: String,
    pub recluster_metric: Option<&'static str>,
    pub recluster_exact: Option<bool>,
    pub rmsd_cutoff_angstrom: Option<f64>,
    pub max_modes: usize,
    pub total_work: WorkSpent,
    pub dispositions: Vec<(&'static str, usize)>,
    /// True when no geometry-feasible candidate existed and infeasible ones
    /// were ranked instead (the legacy dock rule), disclosed here.
    pub infeasible_fallback: bool,
    /// Always zero: this stage evaluates nothing.
    pub extra_evaluations: u64,
}

struct Final {
    index: usize,
    score: f64,
    coords: Vec<Vec3>,
    geometry: GeometryValidation,
}

#[derive(Clone)]
struct Clusterable {
    index: usize,
    score: f64,
    coords: Vec<Vec3>,
    tie: (usize, usize, u64),
}

impl DiversePoseCandidate for Clusterable {
    fn sort_energy(&self) -> f64 {
        self.score
    }
    fn heavy_coords(&self) -> &[Vec3] {
        &self.coords
    }
    fn tie_break_key(&self) -> (usize, usize, u64) {
        self.tie
    }
}

fn finite_coords(coords: &[Vec3]) -> bool {
    coords.iter().all(|v| v.is_finite())
}

fn resolve_final(input: &CandidateInput, index: usize) -> Result<Option<Final>, FinalizationError> {
    let id = input.identity.candidate_id;
    let bad = |message| FinalizationError::InconsistentDisposition {
        candidate_id: id,
        message,
    };
    let keep_pre = |input: &CandidateInput| Final {
        index,
        score: input.pre_score,
        coords: input.pre_coords.clone(),
        geometry: input.pre_geometry.clone(),
    };
    let from_post = |input: &CandidateInput, post: &PostRefinement| Final {
        index,
        score: post.score,
        coords: post
            .coords
            .clone()
            .unwrap_or_else(|| input.pre_coords.clone()),
        geometry: post
            .geometry
            .clone()
            .unwrap_or_else(|| input.pre_geometry.clone()),
    };
    use RefinementDisposition as D;
    match (&input.disposition, &input.post) {
        (D::NotRequested | D::Unchanged, None) => Ok(Some(keep_pre(input))),
        (D::NotRequested | D::Unchanged, Some(_)) => Err(bad(
            "disposition without refinement must not carry a post state",
        )),
        (D::Rescored, Some(post)) if post.coords.is_none() => Ok(Some(from_post(input, post))),
        (D::Rescored, _) => Err(bad("rescored requires a post score and no new coordinates")),
        (D::Minimized, Some(post)) if post.coords.is_some() => Ok(Some(from_post(input, post))),
        (D::Minimized, _) => Err(bad("minimized requires post coordinates and score")),
        (D::Truncated { .. }, Some(post)) => Ok(Some(from_post(input, post))),
        (D::Rejected { .. } | D::Failed { .. } | D::Truncated { .. }, None) => Ok((input
            .disposition
            .fallback()
            == FallbackPolicy::KeepPreRefinement)
            .then(|| keep_pre(input))),
        (D::Rejected { .. } | D::Failed { .. }, Some(_)) => Err(bad(
            "rejected or failed refinement must not carry a post state",
        )),
    }
}

/// Finalize one batch. Returns the returned modes, the archive and a receipt.
///
/// `recluster = None` keeps the post-score order (feasibility first) truncated
/// to `max_modes` without a diversity filter; `Some` reclusters the archive on
/// post-refinement coordinates.
pub fn finalize_candidates(
    inputs: &[CandidateInput],
    max_modes: usize,
    recluster: Option<&ArchiveReclusterSpec>,
) -> Result<(Vec<FinalMode>, ArchiveSummary, FinalizationReceipt), FinalizationError> {
    let first = inputs.first().ok_or(FinalizationError::Empty)?;
    let reference = first.rank_reference.clone();
    if max_modes == 0 {
        return Err(FinalizationError::Recluster(RmsdError::InvalidInput(
            "max_modes must be positive",
        )));
    }
    let mut seen = BTreeSet::new();
    for input in inputs {
        let id = input.identity.candidate_id;
        if input.rank_reference != reference {
            return Err(FinalizationError::MixedRankReference {
                expected: reference,
                actual: input.rank_reference.clone(),
                candidate_id: id,
            });
        }
        if !seen.insert(id) {
            return Err(FinalizationError::DuplicateCandidate(id));
        }
        if !input.pre_score.is_finite() {
            return Err(FinalizationError::NonFiniteScore {
                candidate_id: id,
                what: "pre-refinement score",
            });
        }
        if !finite_coords(&input.pre_coords) {
            return Err(FinalizationError::NonFiniteCoordinates { candidate_id: id });
        }
        if let Some(post) = &input.post {
            if !post.score.is_finite() {
                return Err(FinalizationError::NonFiniteScore {
                    candidate_id: id,
                    what: "post-refinement score",
                });
            }
            if post.coords.as_deref().is_some_and(|c| !finite_coords(c)) {
                return Err(FinalizationError::NonFiniteCoordinates { candidate_id: id });
            }
        }
    }

    let finals: Vec<Option<Final>> = inputs
        .iter()
        .enumerate()
        .map(|(i, input)| resolve_final(input, i))
        .collect::<Result<_, _>>()?;

    // Pre-refinement ranks over the whole archive.
    let mut pre_order: Vec<usize> = (0..inputs.len()).collect();
    pre_order.sort_by(|&a, &b| {
        (inputs[a].pre_score + 0.0)
            .total_cmp(&(inputs[b].pre_score + 0.0))
            .then_with(|| {
                inputs[a]
                    .identity
                    .tie_break()
                    .cmp(&inputs[b].identity.tie_break())
            })
    });
    let mut pre_rank = vec![0usize; inputs.len()];
    for (rank, &i) in pre_order.iter().enumerate() {
        pre_rank[i] = rank + 1;
    }

    // Post ranks over candidates with a final state.
    let mut post_order: Vec<&Final> = finals.iter().flatten().collect();
    post_order.sort_by(|a, b| {
        (a.score + 0.0).total_cmp(&(b.score + 0.0)).then_with(|| {
            inputs[a.index]
                .identity
                .tie_break()
                .cmp(&inputs[b.index].identity.tie_break())
        })
    });
    let mut post_rank = vec![None; inputs.len()];
    for (rank, f) in post_order.iter().enumerate() {
        post_rank[f.index] = Some(rank + 1);
    }

    // Final-mode pool: feasible candidates first; the legacy fallback to all
    // candidates is disclosed in the receipt.
    let feasible: Vec<&Final> = post_order
        .iter()
        .copied()
        .filter(|f| f.geometry.feasible())
        .collect();
    let infeasible_fallback = feasible.is_empty() && !post_order.is_empty();
    let pool: Vec<&Final> = if infeasible_fallback {
        post_order.clone()
    } else {
        feasible
    };
    let clusterables: Vec<Clusterable> = pool
        .iter()
        .map(|f| Clusterable {
            index: f.index,
            score: f.score,
            coords: f.coords.clone(),
            tie: inputs[f.index].identity.tie_break(),
        })
        .collect();

    let (chosen, metric_name, exact, cutoff) = match recluster {
        Some(spec) => {
            let metric = match &spec.metric {
                ReclusterMetric::DirectRmsd => RmsdMetric::DirectAtomOrder,
                ReclusterMetric::SymmetryRmsd(group) => {
                    group.validate().map_err(FinalizationError::Recluster)?;
                    RmsdMetric::SymmetryAware(group.clone())
                }
            };
            let cfg = ClusteringConfig {
                rmsd_cutoff: spec.rmsd_cutoff_angstrom,
                max_modes: max_modes.min(spec.max_modes.max(1)),
                energy_window: spec.energy_window,
                metric,
            };
            let name = cfg.metric.metric_name();
            let exact = cfg.metric.is_exact();
            let kept = cluster_top_k(&clusterables, &cfg).map_err(FinalizationError::Recluster)?;
            (
                kept,
                Some(name),
                Some(exact),
                Some(spec.rmsd_cutoff_angstrom),
            )
        }
        None => (
            clusterables.into_iter().take(max_modes).collect(),
            None,
            None,
            None,
        ),
    };

    let mut final_rank = vec![None; inputs.len()];
    let mut modes = Vec::with_capacity(chosen.len());
    for (i, c) in chosen.iter().enumerate() {
        final_rank[c.index] = Some(i + 1);
        modes.push(FinalMode {
            rank: i + 1,
            candidate_id: inputs[c.index].identity.candidate_id,
            score: c.score,
            coords: c.coords.clone(),
        });
    }

    let mut records: Vec<CandidateFinalizationRecord> = (0..inputs.len())
        .map(|i| {
            let input = &inputs[i];
            let fin = finals[i].as_ref();
            CandidateFinalizationRecord {
                identity: input.identity.clone(),
                rank_reference: input.rank_reference.clone(),
                pre_score: input.pre_score,
                pre_rank: pre_rank[i],
                disposition: input.disposition.clone(),
                work: input.work,
                post_score: fin.map(|f| f.score),
                post_rank: post_rank[i],
                geometry: fin.map_or_else(|| input.pre_geometry.clone(), |f| f.geometry.clone()),
                final_rank: final_rank[i],
            }
        })
        .collect();
    records.sort_by(|a, b| {
        a.post_rank
            .unwrap_or(usize::MAX)
            .cmp(&b.post_rank.unwrap_or(usize::MAX))
            .then(a.pre_rank.cmp(&b.pre_rank))
    });
    let not_returned = records
        .iter()
        .filter(|r| r.post_rank.is_some() && r.final_rank.is_none())
        .map(|r| r.identity.candidate_id)
        .collect();

    let mut total_work = WorkSpent::default();
    let mut counts: Vec<(&'static str, usize)> = Vec::new();
    for input in inputs {
        total_work.accepted_evaluations = total_work
            .accepted_evaluations
            .saturating_add(input.work.accepted_evaluations);
        total_work.failed_trial_evaluations = total_work
            .failed_trial_evaluations
            .saturating_add(input.work.failed_trial_evaluations);
        let label = input.disposition.label();
        match counts.iter_mut().find(|(l, _)| *l == label) {
            Some((_, n)) => *n += 1,
            None => counts.push((label, 1)),
        }
    }
    counts.sort();

    let receipt = FinalizationReceipt {
        rank_reference: reference,
        recluster_metric: metric_name,
        recluster_exact: exact,
        rmsd_cutoff_angstrom: cutoff,
        max_modes,
        total_work,
        dispositions: counts,
        infeasible_fallback,
        extra_evaluations: 0,
    };
    let summary = ArchiveSummary {
        archived: records.len(),
        returned: modes.len(),
        not_returned,
        records,
    };
    Ok((modes, summary, receipt))
}
