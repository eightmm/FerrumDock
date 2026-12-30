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
    /// Required whenever `coords` supplies a replacement coordinate set.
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
struct Clusterable<'a> {
    index: usize,
    score: f64,
    coords: &'a [Vec3],
    tie: (usize, usize, u64),
}

impl DiversePoseCandidate for Clusterable<'_> {
    fn sort_energy(&self) -> f64 {
        self.score
    }
    fn heavy_coords(&self) -> &[Vec3] {
        self.coords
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

/// How candidates that fail feasibility join the selection pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InfeasiblePool {
    /// Feasible poses only; all poses when none is feasible (strict finalizer
    /// and legacy minimize behavior).
    FeasibleOnly,
    /// Feasible poses first, then infeasible ones, in score order. Only
    /// meaningful without reclustering (legacy `--refine-direct rescore`).
    FeasibleFirst,
    /// Feasible poses only, with no all-infeasible fallback: the selection is
    /// empty when nothing is eligible (strict canonical results).
    StrictFeasible,
}

/// One pose offered to [`select_ranked_poses`]. `feasible` is the caller's
/// qualified eligibility; nothing about geometry is inferred or fabricated.
#[derive(Clone, Copy, Debug)]
pub struct RankedPose<'a> {
    pub score: f64,
    pub feasible: bool,
    pub coords: &'a [Vec3],
    /// Final tie-break key: (chain, proposal, candidate).
    pub tie: (usize, usize, u64),
}

#[derive(Clone, Debug, PartialEq)]
pub struct RankedSelection {
    /// Indices into the offered slice, in final rank order.
    pub indices: Vec<usize>,
    /// No pose was feasible and all were ranked instead.
    pub infeasible_fallback: bool,
    pub metric_name: Option<&'static str>,
    pub metric_exact: Option<bool>,
}

/// Rank (feasible first, then score, then tie key), apply the pool policy and
/// optionally recluster. Scores are not checked for finiteness here; callers
/// that need that guarantee validate before calling.
pub fn select_ranked_poses(
    poses: &[RankedPose<'_>],
    max_modes: usize,
    recluster: Option<&ArchiveReclusterSpec>,
    pool_policy: InfeasiblePool,
) -> Result<RankedSelection, FinalizationError> {
    let any_feasible = poses.iter().any(|p| p.feasible);
    let strict = pool_policy == InfeasiblePool::StrictFeasible;
    let infeasible_fallback = !strict && !any_feasible && !poses.is_empty();
    let keep_all = infeasible_fallback
        || (recluster.is_none() && pool_policy == InfeasiblePool::FeasibleFirst);
    let mut pool: Vec<usize> = if keep_all {
        (0..poses.len()).collect()
    } else {
        poses
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.feasible.then_some(i))
            .collect()
    };
    pool.sort_by(|&a, &b| {
        (!poses[a].feasible)
            .cmp(&!poses[b].feasible)
            .then_with(|| (poses[a].score + 0.0).total_cmp(&(poses[b].score + 0.0)))
            .then_with(|| poses[a].tie.cmp(&poses[b].tie))
    });
    let Some(spec) = recluster else {
        return Ok(RankedSelection {
            indices: pool.into_iter().take(max_modes).collect(),
            infeasible_fallback,
            metric_name: None,
            metric_exact: None,
        });
    };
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
    let clusterables: Vec<Clusterable<'_>> = pool
        .iter()
        .map(|&i| Clusterable {
            index: i,
            score: poses[i].score,
            coords: poses[i].coords,
            tie: poses[i].tie,
        })
        .collect();
    let kept = cluster_top_k(&clusterables, &cfg).map_err(FinalizationError::Recluster)?;
    Ok(RankedSelection {
        indices: kept.iter().map(|c| c.index).collect(),
        infeasible_fallback,
        metric_name: Some(cfg.metric.metric_name()),
        metric_exact: Some(cfg.metric.is_exact()),
    })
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
        if input.pre_coords.is_empty() {
            return Err(FinalizationError::InconsistentDisposition {
                candidate_id: id,
                message: "pre-refinement coordinates must not be empty",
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
            if let Some(coords) = &post.coords {
                if !finite_coords(coords) {
                    return Err(FinalizationError::NonFiniteCoordinates { candidate_id: id });
                }
                if coords.len() != input.pre_coords.len() {
                    return Err(FinalizationError::InconsistentDisposition {
                        candidate_id: id,
                        message: "post-refinement atom count differs from pre-refinement count",
                    });
                }
                if post.geometry.is_none() {
                    return Err(FinalizationError::InconsistentDisposition {
                        candidate_id: id,
                        message: "replacement coordinates require post-refinement geometry",
                    });
                }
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

    // Shared selection: the legacy fallback to all candidates when none is
    // feasible is disclosed in the receipt.
    let ranked: Vec<RankedPose> = post_order
        .iter()
        .map(|f| RankedPose {
            score: f.score,
            feasible: f.geometry.feasible(),
            coords: &f.coords,
            tie: inputs[f.index].identity.tie_break(),
        })
        .collect();
    let selection =
        select_ranked_poses(&ranked, max_modes, recluster, InfeasiblePool::FeasibleOnly)?;
    let infeasible_fallback = selection.infeasible_fallback;
    let chosen: Vec<(usize, f64, Vec<Vec3>)> = selection
        .indices
        .iter()
        .map(|&i| {
            (
                post_order[i].index,
                post_order[i].score,
                post_order[i].coords.clone(),
            )
        })
        .collect();
    let (metric_name, exact, cutoff) = (
        selection.metric_name,
        selection.metric_exact,
        recluster.map(|spec| spec.rmsd_cutoff_angstrom),
    );

    let mut final_rank = vec![None; inputs.len()];
    let mut modes = Vec::with_capacity(chosen.len());
    for (i, (index, score, coords)) in chosen.into_iter().enumerate() {
        final_rank[index] = Some(i + 1);
        modes.push(FinalMode {
            rank: i + 1,
            candidate_id: inputs[index].identity.candidate_id,
            score,
            coords,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn pose(
        score: f64,
        feasible: bool,
        coords: &[Vec3],
        tie: (usize, usize, u64),
    ) -> RankedPose<'_> {
        RankedPose {
            score,
            feasible,
            coords,
            tie,
        }
    }

    #[test]
    fn pool_policies_differ_only_for_infeasible_poses() {
        let at = |x: f64| vec![Vec3::new(x, 0.0, 0.0)];
        let (a, b, c) = (at(0.0), at(5.0), at(10.0));
        let poses = [
            pose(-9.0, false, &a, (0, 0, 0)),
            pose(-1.0, true, &b, (0, 1, 1)),
            pose(-5.0, false, &c, (0, 2, 2)),
        ];
        let pick = |policy| select_ranked_poses(&poses, 3, None, policy).unwrap();
        assert_eq!(pick(InfeasiblePool::FeasibleFirst).indices, [1, 0, 2]);
        assert_eq!(pick(InfeasiblePool::FeasibleOnly).indices, [1]);
        let none_feasible = [poses[0], poses[2]];
        let sel =
            select_ranked_poses(&none_feasible, 3, None, InfeasiblePool::FeasibleOnly).unwrap();
        assert_eq!((sel.indices, sel.infeasible_fallback), (vec![0, 1], true));
    }

    #[test]
    fn ties_follow_chain_proposal_candidate_and_negative_zero() {
        let at = [Vec3::new(0.0, 0.0, 0.0)];
        let poses = [
            pose(0.0, true, &at, (1, 0, 0)),
            pose(-0.0, true, &at, (0, 2, 0)),
            pose(0.0, true, &at, (0, 1, 7)),
        ];
        let sel = select_ranked_poses(&poses, 3, None, InfeasiblePool::FeasibleFirst).unwrap();
        assert_eq!(sel.indices, [2, 1, 0]);
    }

    #[test]
    fn strict_pool_never_falls_back_to_infeasible_poses() {
        let at = [Vec3::new(0.0, 0.0, 0.0)];
        let poses = [
            pose(-9.0, false, &at, (0, 0, 0)),
            pose(-5.0, false, &at, (0, 1, 1)),
        ];
        let sel = select_ranked_poses(&poses, 3, None, InfeasiblePool::StrictFeasible).unwrap();
        assert!(sel.indices.is_empty() && !sel.infeasible_fallback);
        let spec = ArchiveReclusterSpec {
            metric: ReclusterMetric::DirectRmsd,
            rmsd_cutoff_angstrom: 2.0,
            max_modes: 5,
            energy_window: None,
        };
        let sel =
            select_ranked_poses(&poses, 3, Some(&spec), InfeasiblePool::StrictFeasible).unwrap();
        assert!(sel.indices.is_empty());
        let empty = select_ranked_poses(&[], 3, None, InfeasiblePool::StrictFeasible).unwrap();
        assert!(empty.indices.is_empty());
        let mixed = [poses[0], pose(-1.0, true, &at, (0, 2, 2))];
        let sel = select_ranked_poses(&mixed, 3, None, InfeasiblePool::StrictFeasible).unwrap();
        assert_eq!(sel.indices, [1]);
    }

    #[test]
    fn recluster_keeps_best_of_close_poses_and_reports_metric() {
        let at = |x: f64| vec![Vec3::new(x, 0.0, 0.0)];
        let (a, b, c) = (at(0.0), at(0.5), at(9.0));
        let poses = [
            pose(-3.0, true, &b, (0, 1, 1)),
            pose(-4.0, true, &a, (0, 0, 0)),
            pose(-2.0, true, &c, (0, 2, 2)),
        ];
        let spec = ArchiveReclusterSpec {
            metric: ReclusterMetric::DirectRmsd,
            rmsd_cutoff_angstrom: 2.0,
            max_modes: 5,
            energy_window: None,
        };
        let sel =
            select_ranked_poses(&poses, 5, Some(&spec), InfeasiblePool::FeasibleOnly).unwrap();
        assert_eq!(sel.indices, [1, 2]);
        assert_eq!(sel.metric_exact, Some(true));
    }

    #[test]
    fn finalizer_requires_geometry_for_replacement_coordinates() {
        let pre_coords = vec![Vec3::ZERO, Vec3::new(1.5, 0.0, 0.0)];
        let geometry = validate_geometry(
            &pre_coords,
            None,
            &[(0, 1)],
            None,
            &GeometryCheckConfig::default(),
        )
        .unwrap();
        let mut input = CandidateInput {
            identity: CandidateIdentity::new(1),
            rank_reference: "ref".into(),
            pre_score: -1.0,
            pre_coords: pre_coords.clone(),
            pre_geometry: geometry.clone(),
            disposition: RefinementDisposition::Minimized,
            work: WorkSpent::default(),
            post: None,
        };
        let moved = vec![Vec3::new(1.0, 0.0, 0.0), Vec3::new(2.5, 0.0, 0.0)];
        for disposition in [
            RefinementDisposition::Minimized,
            RefinementDisposition::Truncated {
                reason: "budget".into(),
                fallback: FallbackPolicy::None,
            },
        ] {
            input.disposition = disposition;
            input.post = Some(PostRefinement {
                score: -2.0,
                coords: Some(moved.clone()),
                geometry: None,
            });
            assert!(matches!(
                finalize_candidates(&[input.clone()], 1, None),
                Err(FinalizationError::InconsistentDisposition {
                    candidate_id: 1,
                    ..
                })
            ));
            input.post = Some(PostRefinement {
                score: -2.0,
                coords: Some(vec![Vec3::ZERO]),
                geometry: Some(geometry.clone()),
            });
            assert!(matches!(
                finalize_candidates(&[input.clone()], 1, None),
                Err(FinalizationError::InconsistentDisposition {
                    candidate_id: 1,
                    ..
                })
            ));
            let post_geometry = validate_geometry(
                &moved,
                Some(&pre_coords),
                &[(0, 1)],
                None,
                &GeometryCheckConfig::default(),
            )
            .unwrap();
            input.post = Some(PostRefinement {
                score: -2.0,
                coords: Some(moved.clone()),
                geometry: Some(post_geometry),
            });
            let (modes, _, _) = finalize_candidates(&[input.clone()], 1, None).unwrap();
            assert_eq!(modes[0].coords, moved);
        }
        input.disposition = RefinementDisposition::Rescored;
        input.post = Some(PostRefinement {
            score: -3.0,
            coords: None,
            geometry: None,
        });
        let (modes, _, _) = finalize_candidates(&[input.clone()], 1, None).unwrap();
        assert_eq!(modes[0].coords, pre_coords);
        input.pre_coords.clear();
        assert!(matches!(
            finalize_candidates(&[input], 1, None),
            Err(FinalizationError::InconsistentDisposition {
                candidate_id: 1,
                ..
            })
        ));
    }

    #[test]
    fn default_finalizer_still_rejects_duplicate_candidate_ids_across_chains() {
        let geometry = validate_geometry(
            &[Vec3::new(0.0, 0.0, 0.0)],
            None,
            &[],
            None,
            &GeometryCheckConfig::default(),
        )
        .unwrap();
        let input = |chain| {
            let mut identity = CandidateIdentity::new(1);
            identity.chain_id = chain;
            CandidateInput {
                identity,
                rank_reference: "ref".into(),
                pre_score: -1.0,
                pre_coords: vec![Vec3::new(0.0, 0.0, 0.0)],
                pre_geometry: geometry.clone(),
                disposition: RefinementDisposition::NotRequested,
                work: WorkSpent::default(),
                post: None,
            }
        };
        assert_eq!(
            finalize_candidates(&[input(0), input(1)], 2, None).unwrap_err(),
            FinalizationError::DuplicateCandidate(1)
        );
    }
}
