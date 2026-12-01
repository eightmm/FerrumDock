//! Receptor-frame heavy-atom RMSD, optional graph-automorphism symmetry RMSD,
//! energy-sorted Top-K diversity clustering, and pose geometry checks.
//!
//! All RMSD calculations operate directly in the fixed receptor coordinate frame
//! **without** Kabsch / rotational alignment so binding-site translations and
//! orientations are preserved.

use fd_core::{Pose, Vec3};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Default RMSD diversity clustering threshold in angstroms.
pub const DEFAULT_RMSD_CUTOFF_ANGSTROM: f64 = 2.0;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RmsdError {
    EmptyCoordinates,
    LengthMismatch { expected: usize, actual: usize },
    NonFiniteCoordinates,
    InvalidInput(&'static str),
    EmptyAutomorphisms,
    InvalidAutomorphism(&'static str),
}

impl fmt::Display for RmsdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyCoordinates => f.write_str("coordinate list must not be empty"),
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "coordinate length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::NonFiniteCoordinates => f.write_str("coordinates must be finite"),
            Self::InvalidInput(msg) | Self::InvalidAutomorphism(msg) => f.write_str(msg),
            Self::EmptyAutomorphisms => f.write_str("automorphism group must not be empty"),
        }
    }
}

impl std::error::Error for RmsdError {}

fn validate_coord_pair(a: &[Vec3], b: &[Vec3]) -> Result<(), RmsdError> {
    if a.is_empty() {
        return Err(RmsdError::EmptyCoordinates);
    }
    if a.len() != b.len() {
        return Err(RmsdError::LengthMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    if !a.iter().chain(b).all(|v| v.is_finite()) {
        return Err(RmsdError::NonFiniteCoordinates);
    }
    Ok(())
}

/// Compute heavy-atom RMSD in the fixed receptor frame using direct atom order.
pub fn direct_rmsd(a: &[Vec3], b: &[Vec3]) -> Result<f64, RmsdError> {
    validate_coord_pair(a, b)?;
    let sum_sq: f64 = a.iter().zip(b).map(|(&pa, &pb)| (pa - pb).norm_sq()).sum();
    let rmsd = (sum_sq / a.len() as f64).sqrt();
    if !rmsd.is_finite() {
        return Err(RmsdError::NonFiniteCoordinates);
    }
    Ok(rmsd)
}

/// Compute minimum heavy-atom RMSD over an explicit list of valid atom
/// index permutations (`b[perm[i]]` corresponds to `a[i]`).
pub fn automorphism_rmsd(
    a: &[Vec3],
    b: &[Vec3],
    permutations: &[Vec<usize>],
) -> Result<f64, RmsdError> {
    validate_coord_pair(a, b)?;
    if permutations.is_empty() {
        return Err(RmsdError::EmptyAutomorphisms);
    }
    let n = a.len();
    let mut best_sq = f64::INFINITY;
    for perm in permutations {
        if perm.len() != n {
            return Err(RmsdError::InvalidAutomorphism(
                "automorphism permutation length mismatch",
            ));
        }
        let mut seen = vec![false; n];
        let mut sum_sq = 0.0;
        for (i, &mapped) in perm.iter().enumerate() {
            if mapped >= n || seen[mapped] {
                return Err(RmsdError::InvalidAutomorphism(
                    "automorphism is not a valid bijection",
                ));
            }
            seen[mapped] = true;
            sum_sq += (a[i] - b[mapped]).norm_sq();
        }
        if !sum_sq.is_finite() {
            return Err(RmsdError::NonFiniteCoordinates);
        }
        if sum_sq < best_sq {
            best_sq = sum_sq;
        }
    }
    Ok((best_sq / n as f64).sqrt())
}

/// Chemical-graph node attributes that an automorphism must preserve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GraphNodeLabel {
    pub element_key: u64,
    pub formal_charge: Option<i8>,
    pub isotope: Option<u16>,
    pub aromatic: bool,
    pub xs_type_id: Option<u8>,
}

/// Precomputed molecular graph automorphisms over heavy atoms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AutomorphismGroup {
    pub atom_count: usize,
    pub permutations: Vec<Vec<usize>>,
    /// `true` if all graph automorphisms were enumerated within `max_automorphisms`;
    /// `false` if the search hit the cap and the metric is approximate.
    pub exact: bool,
}

impl AutomorphismGroup {
    /// Trivial identity-only automorphism group for `atom_count` heavy atoms.
    pub fn identity(atom_count: usize) -> Result<Self, RmsdError> {
        if atom_count == 0 {
            return Err(RmsdError::EmptyCoordinates);
        }
        Ok(Self {
            atom_count,
            permutations: vec![(0..atom_count).collect()],
            exact: true,
        })
    }

    pub fn metric_name(&self) -> &'static str {
        if self.exact {
            "automorphism-exact-rmsd"
        } else {
            "automorphism-capped-rmsd"
        }
    }

    /// Enumerate graph automorphisms preserving `labels` and undirected typed `bonds`
    /// `(atom_a, atom_b, bond_order_tag)`, stopping at `max_automorphisms`.
    pub fn compute(
        labels: &[GraphNodeLabel],
        bonds: &[(usize, usize, u8)],
        max_automorphisms: usize,
    ) -> Result<Self, RmsdError> {
        let n = labels.len();
        if n == 0 {
            return Err(RmsdError::EmptyCoordinates);
        }
        if max_automorphisms == 0 {
            return Err(RmsdError::InvalidInput(
                "max_automorphisms must be at least 1",
            ));
        }
        let mut adj: Vec<BTreeMap<usize, u8>> = vec![BTreeMap::new(); n];
        for &(a, b, tag) in bonds {
            if a >= n || b >= n || a == b {
                return Err(RmsdError::InvalidInput("invalid bond endpoint in graph"));
            }
            if adj[a].insert(b, tag).is_some() {
                return Err(RmsdError::InvalidInput("duplicate bond in graph"));
            }
            adj[b].insert(a, tag);
        }

        // Compute 1-hop invariant signatures for fast pruning.
        let signatures: Vec<(GraphNodeLabel, Vec<(u8, GraphNodeLabel)>)> = (0..n)
            .map(|i| {
                let mut neigh: Vec<(u8, GraphNodeLabel)> =
                    adj[i].iter().map(|(&nb, &tag)| (tag, labels[nb])).collect();
                neigh.sort();
                (labels[i], neigh)
            })
            .collect();

        // Group candidate targets per signature.
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 0..n {
            for j in 0..n {
                if signatures[i] == signatures[j] {
                    buckets[i].push(j);
                }
            }
            // Put `i` first in its own bucket so the identity permutation is visited first.
            if let Some(pos) = buckets[i].iter().position(|&x| x == i) {
                buckets[i].swap(0, pos);
            }
        }

        // Visit most-constrained vertices first (smallest bucket, then highest degree).
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (buckets[i].len(), usize::MAX - adj[i].len(), i));

        let mut perm = vec![usize::MAX; n];
        let mut used = vec![false; n];
        let mut permutations = Vec::new();
        let mut truncated = false;

        struct Ctx<'a> {
            order: &'a [usize],
            adj: &'a [BTreeMap<usize, u8>],
            buckets: &'a [Vec<usize>],
            max_automorphisms: usize,
            perm: &'a mut [usize],
            used: &'a mut [bool],
            permutations: &'a mut Vec<Vec<usize>>,
            truncated: &'a mut bool,
        }

        fn dfs(depth: usize, ctx: &mut Ctx<'_>) {
            if *ctx.truncated {
                return;
            }
            if depth == ctx.order.len() {
                ctx.permutations.push(ctx.perm.to_vec());
                if ctx.permutations.len() >= ctx.max_automorphisms {
                    *ctx.truncated = true;
                }
                return;
            }
            let u = ctx.order[depth];
            for &v in &ctx.buckets[u] {
                if ctx.used[v] {
                    continue;
                }
                let ok = ctx.adj[u].iter().all(|(&u_nb, &tag)| {
                    let v_nb = ctx.perm[u_nb];
                    v_nb == usize::MAX || ctx.adj[v].get(&v_nb) == Some(&tag)
                });
                if !ok {
                    continue;
                }
                ctx.perm[u] = v;
                ctx.used[v] = true;
                dfs(depth + 1, ctx);
                ctx.used[v] = false;
                ctx.perm[u] = usize::MAX;
                if *ctx.truncated {
                    return;
                }
            }
        }

        let mut ctx = Ctx {
            order: &order,
            adj: &adj,
            buckets: &buckets,
            max_automorphisms,
            perm: &mut perm,
            used: &mut used,
            permutations: &mut permutations,
            truncated: &mut truncated,
        };
        dfs(0, &mut ctx);

        Ok(Self {
            atom_count: n,
            permutations,
            exact: !truncated,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RmsdMetric {
    DirectAtomOrder,
    SymmetryAware(AutomorphismGroup),
}

impl RmsdMetric {
    pub fn metric_name(&self) -> &'static str {
        match self {
            Self::DirectAtomOrder => "direct-atom-order-rmsd",
            Self::SymmetryAware(group) => group.metric_name(),
        }
    }

    pub fn is_exact(&self) -> bool {
        match self {
            Self::DirectAtomOrder => true,
            Self::SymmetryAware(group) => group.exact,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RmsdMeasurement {
    pub rmsd_angstrom: f64,
    pub metric_name: &'static str,
    pub exact: bool,
}

/// Compute heavy-atom RMSD in the fixed receptor frame using the chosen metric.
pub fn compute_rmsd(
    a: &[Vec3],
    b: &[Vec3],
    metric: &RmsdMetric,
) -> Result<RmsdMeasurement, RmsdError> {
    let rmsd_angstrom = match metric {
        RmsdMetric::DirectAtomOrder => direct_rmsd(a, b)?,
        RmsdMetric::SymmetryAware(group) => {
            if a.len() != group.atom_count || b.len() != group.atom_count {
                return Err(RmsdError::LengthMismatch {
                    expected: group.atom_count,
                    actual: a.len().min(b.len()),
                });
            }
            automorphism_rmsd(a, b, &group.permutations)?
        }
    };
    Ok(RmsdMeasurement {
        rmsd_angstrom,
        metric_name: metric.metric_name(),
        exact: metric.is_exact(),
    })
}

/// Candidate interface for energy-sorted Top-K diversity clustering.
pub trait DiversePoseCandidate {
    fn sort_energy(&self) -> f64;
    fn heavy_coords(&self) -> &[Vec3];
    fn tie_break_key(&self) -> (usize, usize, u64);
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClusteringConfig {
    pub rmsd_cutoff: f64,
    pub max_modes: usize,
    pub energy_window: Option<f64>,
    pub metric: RmsdMetric,
}

impl Default for ClusteringConfig {
    fn default() -> Self {
        Self {
            rmsd_cutoff: DEFAULT_RMSD_CUTOFF_ANGSTROM,
            max_modes: 9,
            energy_window: None,
            metric: RmsdMetric::DirectAtomOrder,
        }
    }
}

impl ClusteringConfig {
    pub fn validate(&self) -> Result<(), RmsdError> {
        if !self.rmsd_cutoff.is_finite() || self.rmsd_cutoff < 0.0 {
            return Err(RmsdError::InvalidInput(
                "rmsd_cutoff must be finite and non-negative",
            ));
        }
        if self.max_modes == 0 {
            return Err(RmsdError::InvalidInput("max_modes must be positive"));
        }
        if let Some(window) = self.energy_window {
            if !window.is_finite() || window < 0.0 {
                return Err(RmsdError::InvalidInput(
                    "energy_window must be finite and non-negative",
                ));
            }
        }
        Ok(())
    }
}

fn canonical_f64(value: f64) -> f64 {
    value + 0.0
}

/// Energy-sorted greedy Top-K diversity clustering using receptor-frame RMSD.
///
/// Rejects any candidate with non-finite energy or coordinates, sorts with a
/// strict total order `(canonical_energy, chain_id, proposal_index, candidate_id)`,
/// optionally filters by `energy_window` above the lowest energy, and retains
/// up to `max_modes` poses separated by at least `rmsd_cutoff`.
pub fn cluster_top_k<T: Clone + DiversePoseCandidate>(
    candidates: &[T],
    config: &ClusteringConfig,
) -> Result<Vec<T>, RmsdError> {
    config.validate()?;
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let expected_len = candidates[0].heavy_coords().len();
    if expected_len == 0 {
        return Err(RmsdError::EmptyCoordinates);
    }
    for item in candidates {
        if !item.sort_energy().is_finite() {
            return Err(RmsdError::InvalidInput(
                "candidate energy must be finite before clustering",
            ));
        }
        let coords = item.heavy_coords();
        if coords.len() != expected_len {
            return Err(RmsdError::LengthMismatch {
                expected: expected_len,
                actual: coords.len(),
            });
        }
        if !coords.iter().all(|v| v.is_finite()) {
            return Err(RmsdError::NonFiniteCoordinates);
        }
    }

    let mut ordered: Vec<&T> = candidates.iter().collect();
    ordered.sort_by(|a, b| {
        canonical_f64(a.sort_energy())
            .total_cmp(&canonical_f64(b.sort_energy()))
            .then_with(|| a.tie_break_key().cmp(&b.tie_break_key()))
    });

    let best_energy = ordered[0].sort_energy();
    let mut retained: Vec<T> = Vec::with_capacity(config.max_modes.min(ordered.len()));
    for candidate in ordered {
        if let Some(window) = config.energy_window {
            if candidate.sort_energy() > best_energy + window {
                break;
            }
        }
        let coords = candidate.heavy_coords();
        let mut distinct = true;
        for kept in &retained {
            let dist = compute_rmsd(coords, kept.heavy_coords(), &config.metric)?;
            if dist.rmsd_angstrom < config.rmsd_cutoff {
                distinct = false;
                break;
            }
        }
        if distinct {
            retained.push(candidate.clone());
            if retained.len() == config.max_modes {
                break;
            }
        }
    }
    Ok(retained)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometryCheckConfig {
    /// Reject any non-bonded heavy-atom pair closer than this distance (angstroms).
    pub min_interatomic_distance: Option<f64>,
    /// Maximum allowed deviation from reference bond lengths (angstroms).
    pub bond_length_tolerance: f64,
    /// Allowed out-of-box margin (angstroms).
    pub box_feasibility_tolerance: f64,
}

impl Default for GeometryCheckConfig {
    fn default() -> Self {
        Self {
            min_interatomic_distance: Some(0.5),
            bond_length_tolerance: 1e-4,
            box_feasibility_tolerance: 1e-6,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum GeometryViolation {
    NonFiniteCoordinate {
        atom_index: usize,
    },
    InvalidQuaternion,
    NonFiniteTorsion {
        torsion_index: usize,
    },
    InteratomicClash {
        atom_a: usize,
        atom_b: usize,
        distance: f64,
        min_allowed: f64,
    },
    BondLengthDrift {
        atom_a: usize,
        atom_b: usize,
        actual: f64,
        reference: f64,
        tolerance: f64,
    },
    OutsideSearchBox {
        max_violation_angstrom: f64,
        tolerance: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct PoseGeometryReport {
    pub valid: bool,
    pub all_finite: bool,
    pub min_heavy_distance_angstrom: Option<f64>,
    pub max_bond_deviation_angstrom: Option<f64>,
    pub max_box_violation_angstrom: f64,
    pub violations: Vec<GeometryViolation>,
}

/// Validate pose coordinates, quaternion normalization, bond lengths, steric
/// collapse, and optional search-box feasibility `(center, size)`.
pub fn validate_pose_geometry(
    pose: Option<&Pose>,
    coords: &[Vec3],
    reference_coords: Option<&[Vec3]>,
    bonds: &[(usize, usize)],
    search_box: Option<(Vec3, Vec3)>,
    config: &GeometryCheckConfig,
) -> Result<PoseGeometryReport, RmsdError> {
    if coords.is_empty() {
        return Err(RmsdError::EmptyCoordinates);
    }
    if !config.bond_length_tolerance.is_finite() || config.bond_length_tolerance < 0.0 {
        return Err(RmsdError::InvalidInput(
            "bond_length_tolerance must be finite and non-negative",
        ));
    }
    if !config.box_feasibility_tolerance.is_finite() || config.box_feasibility_tolerance < 0.0 {
        return Err(RmsdError::InvalidInput(
            "box_feasibility_tolerance must be finite and non-negative",
        ));
    }
    if let Some(min_d) = config.min_interatomic_distance {
        if !min_d.is_finite() || min_d < 0.0 {
            return Err(RmsdError::InvalidInput(
                "min_interatomic_distance must be finite and non-negative",
            ));
        }
    }

    let mut violations = Vec::new();
    let mut all_finite = true;
    for (idx, &pos) in coords.iter().enumerate() {
        if !pos.is_finite() {
            all_finite = false;
            violations.push(GeometryViolation::NonFiniteCoordinate { atom_index: idx });
        }
    }

    if let Some(p) = pose {
        if !p.translation.is_finite() {
            all_finite = false;
        }
        for (idx, &t) in p.torsions.iter().enumerate() {
            if !t.is_finite() {
                all_finite = false;
                violations.push(GeometryViolation::NonFiniteTorsion { torsion_index: idx });
            }
        }
        let q = p.orientation;
        let qn = q.w().hypot(q.x()).hypot(q.y()).hypot(q.z());
        if !qn.is_finite() || (qn - 1.0).abs() > 1e-12 {
            violations.push(GeometryViolation::InvalidQuaternion);
        }
    }

    let mut bonded = BTreeSet::new();
    let mut max_bond_deviation: Option<f64> = None;
    for &(a, b) in bonds {
        if a >= coords.len() || b >= coords.len() || a == b {
            return Err(RmsdError::InvalidInput("bond endpoint out of range"));
        }
        let pair = (a.min(b), a.max(b));
        bonded.insert(pair);
        if let Some(ref_coords) = reference_coords {
            if ref_coords.len() != coords.len() {
                return Err(RmsdError::LengthMismatch {
                    expected: coords.len(),
                    actual: ref_coords.len(),
                });
            }
            if coords[a].is_finite()
                && coords[b].is_finite()
                && ref_coords[a].is_finite()
                && ref_coords[b].is_finite()
            {
                let actual = (coords[a] - coords[b]).norm();
                let reference = (ref_coords[a] - ref_coords[b]).norm();
                let dev = (actual - reference).abs();
                max_bond_deviation = Some(max_bond_deviation.map_or(dev, |prev| prev.max(dev)));
                if dev > config.bond_length_tolerance {
                    violations.push(GeometryViolation::BondLengthDrift {
                        atom_a: a,
                        atom_b: b,
                        actual,
                        reference,
                        tolerance: config.bond_length_tolerance,
                    });
                }
            }
        }
    }

    let mut min_dist: Option<f64> = None;
    if all_finite && coords.len() > 1 {
        for i in 0..coords.len() {
            for j in i + 1..coords.len() {
                let d = (coords[i] - coords[j]).norm();
                min_dist = Some(min_dist.map_or(d, |prev| prev.min(d)));
                if !bonded.contains(&(i, j)) {
                    if let Some(min_allowed) = config.min_interatomic_distance {
                        if d < min_allowed {
                            violations.push(GeometryViolation::InteratomicClash {
                                atom_a: i,
                                atom_b: j,
                                distance: d,
                                min_allowed,
                            });
                        }
                    }
                }
            }
        }
    }

    let mut max_box_violation = 0.0_f64;
    if let Some((center, size)) = search_box {
        if !center.is_finite()
            || !size.is_finite()
            || size.x <= 0.0
            || size.y <= 0.0
            || size.z <= 0.0
        {
            return Err(RmsdError::InvalidInput(
                "search box center/size must be finite and positive",
            ));
        }
        let min_c = center - size * 0.5;
        let max_c = center + size * 0.5;
        for &x in coords {
            if !x.is_finite() {
                max_box_violation = f64::INFINITY;
                break;
            }
            let clamped = Vec3::new(
                x.x.max(min_c.x).min(max_c.x),
                x.y.max(min_c.y).min(max_c.y),
                x.z.max(min_c.z).min(max_c.z),
            );
            let violation = (x - clamped).norm();
            if violation > max_box_violation {
                max_box_violation = violation;
            }
        }
        if max_box_violation > config.box_feasibility_tolerance {
            violations.push(GeometryViolation::OutsideSearchBox {
                max_violation_angstrom: max_box_violation,
                tolerance: config.box_feasibility_tolerance,
            });
        }
    }

    Ok(PoseGeometryReport {
        valid: violations.is_empty(),
        all_finite,
        min_heavy_distance_angstrom: min_dist,
        max_bond_deviation_angstrom: max_bond_deviation,
        max_box_violation_angstrom: max_box_violation,
        violations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug)]
    struct DummyCandidate {
        id: u64,
        chain: usize,
        prop: usize,
        energy: f64,
        coords: Vec<Vec3>,
    }

    impl DiversePoseCandidate for DummyCandidate {
        fn sort_energy(&self) -> f64 {
            self.energy
        }
        fn heavy_coords(&self) -> &[Vec3] {
            &self.coords
        }
        fn tie_break_key(&self) -> (usize, usize, u64) {
            (self.chain, self.prop, self.id)
        }
    }

    #[test]
    fn receptor_frame_rmsd_detects_translation_without_kabsch_alignment() {
        let a = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.5, 0.0, 0.0)];
        let b = vec![Vec3::new(10.0, 0.0, 0.0), Vec3::new(11.5, 0.0, 0.0)];
        let r = direct_rmsd(&a, &b).unwrap();
        assert!((r - 10.0).abs() < 1e-12);
    }

    #[test]
    fn symmetry_aware_rmsd_matches_flipped_phenyl_without_swapping_distinct_atoms() {
        let label_c = GraphNodeLabel {
            element_key: 6,
            formal_charge: None,
            isotope: None,
            aromatic: true,
            xs_type_id: Some(0),
        };
        let label_n = GraphNodeLabel {
            element_key: 7,
            formal_charge: None,
            isotope: None,
            aromatic: true,
            xs_type_id: Some(4),
        };
        // 4-atom symmetric diamond 0-1-3 and 0-2-3 where 1 and 2 are identical C,
        // 0 is C (para substituent anchor), 3 is N (distinct element -> no 0<->3 swap).
        let labels = [label_c, label_c, label_c, label_n];
        let bonds = [(0, 1, 4), (0, 2, 4), (1, 3, 4), (2, 3, 4)];
        let group = AutomorphismGroup::compute(&labels, &bonds, 64).unwrap();
        assert!(group.exact);
        assert_eq!(group.permutations.len(), 2);
        assert_eq!(group.metric_name(), "automorphism-exact-rmsd");

        let a = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 1.2, 0.0),
            Vec3::new(1.0, -1.2, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
        ];
        // Flip atoms 1 and 2 cleanly.
        let b = vec![a[0], a[2], a[1], a[3]];
        assert!(direct_rmsd(&a, &b).unwrap() > 1.5);
        let sym = compute_rmsd(&a, &b, &RmsdMetric::SymmetryAware(group.clone())).unwrap();
        assert!(sym.exact);
        assert!(sym.rmsd_angstrom < 1e-12);

        // If atom 2 has a different formal charge, symmetry is broken.
        let mut asym_labels = labels;
        asym_labels[2].formal_charge = Some(1);
        let asym_group = AutomorphismGroup::compute(&asym_labels, &bonds, 64).unwrap();
        assert_eq!(asym_group.permutations.len(), 1);
        let asym = compute_rmsd(&a, &b, &RmsdMetric::SymmetryAware(asym_group)).unwrap();
        assert!(asym.rmsd_angstrom > 1.5);

        // Capping marks metric approximate.
        let capped = AutomorphismGroup::compute(&labels, &bonds, 1).unwrap();
        assert!(!capped.exact);
        assert_eq!(capped.metric_name(), "automorphism-capped-rmsd");
    }

    #[test]
    fn energy_sorted_clustering_respects_cutoff_window_and_tie_breaks() {
        let candidates = vec![
            DummyCandidate {
                id: 1,
                chain: 0,
                prop: 1,
                energy: -8.0,
                coords: vec![Vec3::new(0.0, 0.0, 0.0)],
            },
            DummyCandidate {
                id: 2,
                chain: 0,
                prop: 2,
                energy: -7.5,
                // 1.0 A away -> within default 2.0 A cutoff of #1, pruned.
                coords: vec![Vec3::new(1.0, 0.0, 0.0)],
            },
            DummyCandidate {
                id: 3,
                chain: 1,
                prop: 0,
                energy: -7.0,
                // Exactly 2.0 A away -> admitted (>= cutoff).
                coords: vec![Vec3::new(2.0, 0.0, 0.0)],
            },
            DummyCandidate {
                id: 4,
                chain: 1,
                prop: 1,
                energy: -4.0,
                // Outside 3.0 kcal/mol window from -8.0.
                coords: vec![Vec3::new(10.0, 0.0, 0.0)],
            },
        ];
        let cfg = ClusteringConfig {
            energy_window: Some(3.0),
            max_modes: 5,
            ..ClusteringConfig::default()
        };
        let clustered = cluster_top_k(&candidates, &cfg).unwrap();
        assert_eq!(clustered.len(), 2);
        assert_eq!(clustered[0].id, 1);
        assert_eq!(clustered[1].id, 3);
    }

    #[test]
    fn geometry_validation_checks_bonds_clashes_and_box() {
        let ref_coords = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.5, 0.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
        ];
        let bonds = [(0, 1), (1, 2)];
        let pose = Pose::identity(0);
        let ok = validate_pose_geometry(
            Some(&pose),
            &ref_coords,
            Some(&ref_coords),
            &bonds,
            Some((Vec3::new(1.5, 0.0, 0.0), Vec3::new(4.0, 4.0, 4.0))),
            &GeometryCheckConfig::default(),
        )
        .unwrap();
        assert!(ok.valid);
        assert!(ok.violations.is_empty());

        // Collapse non-bonded atom 2 onto atom 0 -> clash + bond drift.
        let collapsed = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.5, 0.0, 0.0),
            Vec3::new(0.1, 0.0, 0.0),
        ];
        let bad = validate_pose_geometry(
            Some(&pose),
            &collapsed,
            Some(&ref_coords),
            &bonds,
            Some((Vec3::new(1.5, 0.0, 0.0), Vec3::new(4.0, 4.0, 4.0))),
            &GeometryCheckConfig::default(),
        )
        .unwrap();
        assert!(!bad.valid);
        assert!(bad
            .violations
            .iter()
            .any(|v| matches!(v, GeometryViolation::InteratomicClash { .. })));
        assert!(bad
            .violations
            .iter()
            .any(|v| matches!(v, GeometryViolation::BondLengthDrift { .. })));
    }
}
