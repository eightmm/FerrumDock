//! Receptor-frame heavy-atom RMSD, optional graph-automorphism symmetry RMSD,
//! energy-sorted Top-K diversity clustering, and pose geometry checks.
//!
//! All RMSD calculations operate directly in the fixed receptor coordinate frame
//! **without** Kabsch / rotational alignment so binding-site translations and
//! orientations are preserved.

use fd_core::stereo::{induced_permutation_sign, signed_tetra_volume};
use fd_core::{Pose, Vec3};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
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

/// Both lengths must equal `expected`; reports `a`'s if it differs, else `b`'s.
fn check_atom_count(a: &[Vec3], b: &[Vec3], expected: usize) -> Result<(), RmsdError> {
    for actual in [a.len(), b.len()] {
        if actual != expected {
            return Err(RmsdError::LengthMismatch { expected, actual });
        }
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

fn validate_perm_bits(perm: &[usize], n: usize, bits: &mut [u64]) -> Result<(), RmsdError> {
    for &mapped in perm {
        if mapped >= n {
            return Err(RmsdError::InvalidAutomorphism(
                "automorphism is not a valid bijection",
            ));
        }
        let word = mapped >> 6;
        let mask = 1_u64 << (mapped & 63);
        if (bits[word] & mask) != 0 {
            return Err(RmsdError::InvalidAutomorphism(
                "automorphism is not a valid bijection",
            ));
        }
        bits[word] |= mask;
    }
    Ok(())
}

fn validate_permutation_slice(
    perm: &[usize],
    n: usize,
    heap_bits: &mut Vec<u64>,
) -> Result<(), RmsdError> {
    if perm.len() != n {
        return Err(RmsdError::InvalidAutomorphism(
            "automorphism permutation length mismatch",
        ));
    }
    if n <= 64 {
        let mut seen = 0_u64;
        for &mapped in perm {
            if mapped >= n {
                return Err(RmsdError::InvalidAutomorphism(
                    "automorphism is not a valid bijection",
                ));
            }
            let mask = 1_u64 << mapped;
            if (seen & mask) != 0 {
                return Err(RmsdError::InvalidAutomorphism(
                    "automorphism is not a valid bijection",
                ));
            }
            seen |= mask;
        }
        Ok(())
    } else if n <= 256 {
        let mut stack_bits = [0_u64; 4];
        validate_perm_bits(perm, n, &mut stack_bits)
    } else {
        let words = n.div_ceil(64);
        heap_bits.clear();
        heap_bits.resize(words, 0);
        validate_perm_bits(perm, n, heap_bits)
    }
}

fn max_coord_magnitude(a: &[Vec3], b: &[Vec3]) -> f64 {
    a.iter()
        .chain(b)
        .flat_map(|v| [v.x.abs(), v.y.abs(), v.z.abs()])
        .fold(0.0_f64, f64::max)
}

/// Exact smallest non-negative `f64` cutoff `limit_sq` (or `f64::INFINITY`)
/// such that `(sum_sq / count).sqrt() >= threshold` holds iff
/// `sum_sq >= limit_sq` for finite `sum_sq >= 0.0`.
///
/// Monotonicity of IEEE-754 division and square root guarantees an exact single
/// bit-boundary over `0..=f64::MAX`, matching `(sum_sq / count).sqrt() >= threshold`
/// bit-for-bit across subnormals, normals, and threshold ties.
pub(crate) fn exact_threshold_sq_cutoff(threshold: f64, count: f64) -> f64 {
    if threshold <= 0.0 {
        return 0.0;
    }
    if !threshold.is_finite() {
        return f64::INFINITY;
    }
    let max_bits = f64::MAX.to_bits();
    if (f64::MAX / count).sqrt() < threshold {
        return f64::INFINITY;
    }
    let hits = |bits: u64| -> bool { (f64::from_bits(bits) / count).sqrt() >= threshold };
    let approx = threshold * threshold * count;
    if approx.is_finite() {
        let mut bits = approx.to_bits().min(max_bits);
        for _ in 0..16 {
            if bits > 0 && hits(bits - 1) {
                bits -= 1;
            } else {
                break;
            }
        }
        for _ in 0..16 {
            if !hits(bits) && bits < max_bits {
                bits += 1;
            } else {
                break;
            }
        }
        if hits(bits) && (bits == 0 || !hits(bits - 1)) {
            return f64::from_bits(bits);
        }
    }
    let mut lo = 0_u64;
    let mut hi = max_bits;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if hits(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    f64::from_bits(lo)
}

fn coord_magnitude_and_centroid(a: &[Vec3], b: &[Vec3]) -> (f64, Vec3, f64) {
    let mut magnitude = 0.0_f64;
    let mut diff_sum = Vec3::ZERO;
    let mut max_diff_coord = 0.0_f64;
    for (&pa, &pb) in a.iter().zip(b) {
        magnitude = magnitude
            .max(pa.x.abs())
            .max(pa.y.abs())
            .max(pa.z.abs())
            .max(pb.x.abs())
            .max(pb.y.abs())
            .max(pb.z.abs());
        let d = pa - pb;
        diff_sum = diff_sum + d;
        max_diff_coord = max_diff_coord.max(d.x.abs()).max(d.y.abs()).max(d.z.abs());
    }
    (magnitude, diff_sum, max_diff_coord)
}

/// Conservative receptor-frame centroid lower bound. Since every permutation
/// leaves `mean(b)` invariant in exact arithmetic, `RMSD >= ||mean(a - b)||`.
/// Subtracting per-atom first cancels shared pocket translations; a conservative
/// IEEE-754 rounding margin guarantees no near-threshold pose is ever false-rejected.
fn centroid_rejects_from_stats(
    count: f64,
    magnitude: f64,
    diff_sum: Vec3,
    max_diff_coord: f64,
    threshold: f64,
) -> bool {
    // Skip below 1e-150 so `norm_sq()` underflow to +0.0 cannot disagree with linear centroid norms.
    if !threshold.is_finite() || threshold <= 1e-150 {
        return false;
    }
    let sum_bound = 2.0 * count * magnitude;
    if !sum_bound.is_finite() || sum_bound >= 1e150 {
        return false;
    }
    let mean_diff = diff_sum * (1.0 / count);
    if mean_diff
        .x
        .abs()
        .max(mean_diff.y.abs())
        .max(mean_diff.z.abs())
        >= 1e150
    {
        return false;
    }
    let centroid_dist = mean_diff.norm();
    let margin = 128.0 * f64::EPSILON * (count * (count * max_diff_coord + magnitude) + threshold);
    centroid_dist.is_finite() && margin.is_finite() && centroid_dist > threshold + margin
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
    let count = n as f64;
    let magnitude = max_coord_magnitude(a, b);
    let bound = 12.0 * magnitude * magnitude * count;
    let safe_prune = bound.is_finite() && bound < 1e300;
    let mut heap_bits = Vec::new();
    let mut best_sq = f64::INFINITY;
    for perm in permutations {
        validate_permutation_slice(perm, n, &mut heap_bits)?;
        let mut sum_sq = 0.0;
        if safe_prune {
            let mut pruned = false;
            for (i, &mapped) in perm.iter().enumerate() {
                sum_sq += (a[i] - b[mapped]).norm_sq();
                if sum_sq >= best_sq {
                    pruned = true;
                    break;
                }
            }
            if pruned {
                continue;
            }
        } else {
            for (i, &mapped) in perm.iter().enumerate() {
                sum_sq += (a[i] - b[mapped]).norm_sq();
            }
        }
        if !sum_sq.is_finite() {
            return Err(RmsdError::NonFiniteCoordinates);
        }
        if sum_sq < best_sq {
            best_sq = sum_sq;
        }
    }
    Ok((best_sq / count).sqrt())
}

/// `Some(min RMSD)` over `permutations` exactly when that minimum is strictly
/// below `threshold`, otherwise `None`.
///
/// Equivalent to `automorphism_rmsd(..)` followed by an `rmsd < threshold`
/// test, using bit-exact squared threshold comparison, zero-allocation bitset
/// permutation validation, conservative centroid lower-bound rejection, and
/// partial-sum pruning.
/// Coordinates large enough for a squared deviation to approach `f64::MAX`
/// skip pruning and use [`automorphism_rmsd`], keeping its errors.
pub fn automorphism_rmsd_below(
    a: &[Vec3],
    b: &[Vec3],
    permutations: &[Vec<usize>],
    threshold: f64,
) -> Result<Option<f64>, RmsdError> {
    validate_coord_pair(a, b)?;
    if permutations.is_empty() {
        return Err(RmsdError::EmptyAutomorphisms);
    }
    if threshold.is_nan() {
        return Err(RmsdError::InvalidInput("RMSD threshold must not be NaN"));
    }
    let n = a.len();
    let count = n as f64;
    // Squared deviations beyond `f64::MAX` make pruned and full evaluation
    // disagree on errors, so such inputs take the unpruned path.
    let (magnitude, diff_sum, max_diff_coord) = coord_magnitude_and_centroid(a, b);
    let bound = 12.0 * magnitude * magnitude * count;
    if !bound.is_finite() || bound >= 1e300 {
        let full = automorphism_rmsd(a, b, permutations)?;
        return Ok((full < threshold).then_some(full));
    }
    let mut heap_bits = Vec::new();
    for perm in permutations {
        validate_permutation_slice(perm, n, &mut heap_bits)?;
    }
    if threshold <= 0.0
        || centroid_rejects_from_stats(count, magnitude, diff_sum, max_diff_coord, threshold)
    {
        return Ok(None);
    }
    let mut best_sq = f64::INFINITY;
    let mut limit_sq = exact_threshold_sq_cutoff(threshold, count);
    for perm in permutations {
        let mut sum_sq = 0.0;
        let mut pruned = false;
        for (i, &mapped) in perm.iter().enumerate() {
            sum_sq += (a[i] - b[mapped]).norm_sq();
            if sum_sq >= limit_sq {
                pruned = true;
                break;
            }
        }
        if pruned {
            continue;
        }
        best_sq = sum_sq;
        limit_sq = sum_sq;
    }
    Ok(best_sq.is_finite().then(|| (best_sq / count).sqrt()))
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
    /// `true` if all graph automorphisms were enumerated within `max_automorphisms`
    /// (including a count exactly equal to it); `false` if more exist than the cap
    /// and the metric is approximate.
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

    /// Validate that `atom_count > 0`, `permutations` is non-empty, and every
    /// permutation is a valid bijection over `0..atom_count`.
    pub fn validate(&self) -> Result<(), RmsdError> {
        if self.atom_count == 0 {
            return Err(RmsdError::EmptyCoordinates);
        }
        if self.permutations.is_empty() {
            return Err(RmsdError::EmptyAutomorphisms);
        }
        let mut heap_bits = Vec::new();
        for perm in &self.permutations {
            validate_permutation_slice(perm, self.atom_count, &mut heap_bits)?;
        }
        Ok(())
    }

    /// Prevalidate permutations once into a cache-friendly flat representation
    /// for repeated threshold/RMSD queries without per-call validation.
    pub fn to_validated(&self) -> Result<ValidatedAutomorphismGroup, RmsdError> {
        ValidatedAutomorphismGroup::new(self)
    }

    /// Enumerate graph automorphisms preserving `labels` and undirected typed `bonds`
    /// `(atom_a, atom_b, bond_order_tag)`. Stores at most the first
    /// `max_automorphisms` in search order, and stops once one more is found.
    /// Any non-zero cap up to `usize::MAX` is valid.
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
                if ctx.permutations.len() >= ctx.max_automorphisms {
                    *ctx.truncated = true;
                    return;
                }
                ctx.permutations.push(ctx.perm.to_vec());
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

    /// Enumerate graph automorphisms preserving `labels`, undirected typed `bonds`,
    /// and declared stereochemistry/equivalence constraints (`stereo`), stopping once
    /// more than `max_automorphisms` valid permutations exist.
    ///
    /// When `max_automorphisms == 0`, returns the trivial identity group with
    /// [`RmsdSymmetryStatus::RawFallback`].
    pub fn compute_stereo(
        labels: &[GraphNodeLabel],
        bonds: &[(usize, usize, u8)],
        stereo: &StereoConstraints,
        max_automorphisms: usize,
    ) -> Result<(Self, RmsdSymmetryStatus), RmsdError> {
        let n = labels.len();
        if n == 0 {
            return Err(RmsdError::EmptyCoordinates);
        }
        let adj = build_adjacency(n, bonds)?;
        stereo.validate(n)?;
        if max_automorphisms == 0 {
            return Ok((Self::identity(n)?, RmsdSymmetryStatus::RawFallback));
        }

        let mut atom_eq_class: Vec<Option<u32>> = vec![None; n];
        for eq in &stereo.equivalence_classes {
            for &atom in &eq.atom_indices {
                atom_eq_class[atom] = Some(eq.class_id);
            }
        }

        let mut chiral_by_center: Vec<Option<&ChiralCenterConstraint>> = vec![None; n];
        for center in &stereo.tetrahedral_centers {
            chiral_by_center[center.center_atom] = Some(center);
        }

        let mut double_bonds_by_pair: BTreeMap<(usize, usize), &DoubleBondConstraint> =
            BTreeMap::new();
        let mut double_bonds_incident: Vec<Vec<&DoubleBondConstraint>> = vec![Vec::new(); n];
        let mut double_bonds_involved: Vec<Vec<&DoubleBondConstraint>> = vec![Vec::new(); n];
        for db in &stereo.double_bonds {
            let pair = (db.atom_a.min(db.atom_b), db.atom_a.max(db.atom_b));
            double_bonds_by_pair.insert(pair, db);
            double_bonds_incident[db.atom_a].push(db);
            double_bonds_incident[db.atom_b].push(db);
            double_bonds_involved[db.atom_a].push(db);
            double_bonds_involved[db.atom_b].push(db);
            if let Some(ra) = db.ref_a {
                double_bonds_involved[ra].push(db);
            }
            if let Some(rb) = db.ref_b {
                double_bonds_involved[rb].push(db);
            }
        }

        let mut chiral_involved: Vec<Vec<&ChiralCenterConstraint>> = vec![Vec::new(); n];
        for center in &stereo.tetrahedral_centers {
            chiral_involved[center.center_atom].push(center);
            for &nb in &center.neighbors {
                chiral_involved[nb].push(center);
            }
        }

        #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
        struct AtomSig {
            label: GraphNodeLabel,
            eq_class: Option<u32>,
            chiral_sig: Option<(bool, usize, bool)>,
            db_sig: Vec<(u8, bool)>,
            neighbors: Vec<(u8, GraphNodeLabel)>,
        }

        let signatures: Vec<AtomSig> = (0..n)
            .map(|i| {
                let mut neigh: Vec<(u8, GraphNodeLabel)> =
                    adj[i].iter().map(|(&nb, &tag)| (tag, labels[nb])).collect();
                neigh.sort();
                let chiral_sig = chiral_by_center[i].map(|c| {
                    (
                        c.implicit_hydrogen,
                        c.neighbors.len(),
                        c.parity != StereoParity::Unspecified,
                    )
                });
                let mut db_sig: Vec<(u8, bool)> = double_bonds_incident[i]
                    .iter()
                    .map(|db| {
                        let family = match db.stereo {
                            DoubleBondParity::E | DoubleBondParity::Z => 1,
                            DoubleBondParity::Cis | DoubleBondParity::Trans => 2,
                            DoubleBondParity::None => 3,
                            DoubleBondParity::Unspecified => 4,
                        };
                        (family, db.ref_a.is_some() && db.ref_b.is_some())
                    })
                    .collect();
                db_sig.sort();
                AtomSig {
                    label: labels[i],
                    eq_class: atom_eq_class[i],
                    chiral_sig,
                    db_sig,
                    neighbors: neigh,
                }
            })
            .collect();

        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 0..n {
            for j in 0..n {
                if signatures[i] == signatures[j] {
                    buckets[i].push(j);
                }
            }
            if let Some(pos) = buckets[i].iter().position(|&x| x == i) {
                buckets[i].swap(0, pos);
            }
        }

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (buckets[i].len(), usize::MAX - adj[i].len(), i));

        let mut perm = vec![usize::MAX; n];
        let mut used = vec![false; n];
        let mut permutations = Vec::new();
        let mut truncated = false;

        struct StereoCtx<'a> {
            order: &'a [usize],
            adj: &'a [BTreeMap<usize, u8>],
            buckets: &'a [Vec<usize>],
            chiral_by_center: &'a [Option<&'a ChiralCenterConstraint>],
            chiral_involved: &'a [Vec<&'a ChiralCenterConstraint>],
            double_bonds_by_pair: &'a BTreeMap<(usize, usize), &'a DoubleBondConstraint>,
            double_bonds_involved: &'a [Vec<&'a DoubleBondConstraint>],
            max_automorphisms: usize,
            perm: &'a mut [usize],
            used: &'a mut [bool],
            permutations: &'a mut Vec<Vec<usize>>,
            truncated: &'a mut bool,
        }

        fn dfs_stereo(depth: usize, ctx: &mut StereoCtx<'_>) {
            if *ctx.truncated {
                return;
            }
            if depth == ctx.order.len() {
                if ctx.permutations.len() >= ctx.max_automorphisms {
                    *ctx.truncated = true;
                    return;
                }
                ctx.permutations.push(ctx.perm.to_vec());
                return;
            }
            let u = ctx.order[depth];
            for &v in &ctx.buckets[u] {
                if ctx.used[v] {
                    continue;
                }
                let adj_ok = ctx.adj[u].iter().all(|(&u_nb, &tag)| {
                    let v_nb = ctx.perm[u_nb];
                    v_nb == usize::MAX || ctx.adj[v].get(&v_nb) == Some(&tag)
                });
                if !adj_ok {
                    continue;
                }
                ctx.perm[u] = v;
                ctx.used[v] = true;

                let chiral_ok = ctx.chiral_involved[u]
                    .iter()
                    .all(|center| check_chiral_when_ready(ctx.perm, center, ctx.chiral_by_center));
                let db_ok = chiral_ok
                    && ctx.double_bonds_involved[u].iter().all(|db| {
                        check_double_bond_when_ready(ctx.perm, db, ctx.double_bonds_by_pair)
                    });

                if db_ok {
                    dfs_stereo(depth + 1, ctx);
                }

                ctx.used[v] = false;
                ctx.perm[u] = usize::MAX;
                if *ctx.truncated {
                    return;
                }
            }
        }

        let mut ctx = StereoCtx {
            order: &order,
            adj: &adj,
            buckets: &buckets,
            chiral_by_center: &chiral_by_center,
            chiral_involved: &chiral_involved,
            double_bonds_by_pair: &double_bonds_by_pair,
            double_bonds_involved: &double_bonds_involved,
            max_automorphisms,
            perm: &mut perm,
            used: &mut used,
            permutations: &mut permutations,
            truncated: &mut truncated,
        };
        dfs_stereo(0, &mut ctx);

        let status = if truncated {
            RmsdSymmetryStatus::Bounded {
                cap: max_automorphisms,
                truncated: true,
            }
        } else {
            RmsdSymmetryStatus::Exact {
                count: permutations.len(),
            }
        };

        Ok((
            Self {
                atom_count: n,
                permutations,
                exact: !truncated,
            },
            status,
        ))
    }
}

fn build_adjacency(
    n: usize,
    bonds: &[(usize, usize, u8)],
) -> Result<Vec<BTreeMap<usize, u8>>, RmsdError> {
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
    Ok(adj)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StereoParity {
    Cw,
    Ccw,
    #[default]
    Unspecified,
}

impl StereoParity {
    pub const fn flipped(self) -> Self {
        match self {
            Self::Cw => Self::Ccw,
            Self::Ccw => Self::Cw,
            Self::Unspecified => Self::Unspecified,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DoubleBondParity {
    E,
    Z,
    Cis,
    Trans,
    None,
    #[default]
    Unspecified,
}

impl DoubleBondParity {
    pub const fn flipped(self) -> Self {
        match self {
            Self::E => Self::Z,
            Self::Z => Self::E,
            Self::Cis => Self::Trans,
            Self::Trans => Self::Cis,
            Self::None => Self::None,
            Self::Unspecified => Self::Unspecified,
        }
    }

    pub const fn is_directional(self) -> bool {
        matches!(self, Self::E | Self::Z | Self::Cis | Self::Trans)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChiralCenterConstraint {
    pub center_atom: usize,
    pub neighbors: Vec<usize>,
    pub parity: StereoParity,
    pub implicit_hydrogen: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DoubleBondConstraint {
    pub atom_a: usize,
    pub atom_b: usize,
    pub ref_a: Option<usize>,
    pub ref_b: Option<usize>,
    pub stereo: DoubleBondParity,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EquivalenceClassConstraint {
    pub class_id: u32,
    pub atom_indices: Vec<usize>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StereoConstraints {
    pub tetrahedral_centers: Vec<ChiralCenterConstraint>,
    pub double_bonds: Vec<DoubleBondConstraint>,
    pub equivalence_classes: Vec<EquivalenceClassConstraint>,
}

impl StereoConstraints {
    pub fn validate(&self, atom_count: usize) -> Result<(), RmsdError> {
        let mut seen_centers = BTreeSet::new();
        for c in &self.tetrahedral_centers {
            if c.center_atom >= atom_count {
                return Err(RmsdError::InvalidInput("chiral center_atom out of range"));
            }
            if !seen_centers.insert(c.center_atom) {
                return Err(RmsdError::InvalidInput("duplicate chiral center_atom"));
            }
            let expected_deg = if c.implicit_hydrogen { 3 } else { 4 };
            if c.neighbors.len() != expected_deg {
                return Err(RmsdError::InvalidInput(
                    "chiral center neighbor count mismatch",
                ));
            }
            let mut uniq = BTreeSet::new();
            for &nb in &c.neighbors {
                if nb >= atom_count || nb == c.center_atom || !uniq.insert(nb) {
                    return Err(RmsdError::InvalidInput(
                        "invalid or duplicate chiral center neighbor",
                    ));
                }
            }
        }

        let mut seen_bonds = BTreeSet::new();
        for db in &self.double_bonds {
            if db.atom_a >= atom_count || db.atom_b >= atom_count || db.atom_a == db.atom_b {
                return Err(RmsdError::InvalidInput(
                    "double bond endpoint out of range or self-loop",
                ));
            }
            let pair = (db.atom_a.min(db.atom_b), db.atom_a.max(db.atom_b));
            if !seen_bonds.insert(pair) {
                return Err(RmsdError::InvalidInput("duplicate double bond constraint"));
            }
            if let Some(ra) = db.ref_a {
                if ra >= atom_count || ra == db.atom_a || ra == db.atom_b {
                    return Err(RmsdError::InvalidInput(
                        "double bond ref_a out of range or equals endpoint",
                    ));
                }
            }
            if let Some(rb) = db.ref_b {
                if rb >= atom_count || rb == db.atom_a || rb == db.atom_b {
                    return Err(RmsdError::InvalidInput(
                        "double bond ref_b out of range or equals endpoint",
                    ));
                }
            }
            if let (Some(ra), Some(rb)) = (db.ref_a, db.ref_b) {
                if ra == rb {
                    return Err(RmsdError::InvalidInput(
                        "double bond ref_a and ref_b must be distinct",
                    ));
                }
            }
        }

        let mut seen_classes = BTreeSet::new();
        let mut seen_atoms = BTreeSet::new();
        for eq in &self.equivalence_classes {
            if !seen_classes.insert(eq.class_id) {
                return Err(RmsdError::InvalidInput("duplicate equivalence class_id"));
            }
            if eq.atom_indices.is_empty() {
                return Err(RmsdError::InvalidInput(
                    "equivalence class atom_indices must not be empty",
                ));
            }
            for &atom in &eq.atom_indices {
                if atom >= atom_count {
                    return Err(RmsdError::InvalidInput(
                        "equivalence class atom index out of range",
                    ));
                }
                if !seen_atoms.insert(atom) {
                    return Err(RmsdError::InvalidInput(
                        "atom appears in multiple equivalence classes or twice in one class",
                    ));
                }
            }
        }

        Ok(())
    }

    fn canonicalize(&self) -> Self {
        let mut tetrahedral_centers = self.tetrahedral_centers.clone();
        tetrahedral_centers.sort_by_key(|c| c.center_atom);

        let mut double_bonds = self.double_bonds.clone();
        double_bonds.sort_by_key(|db| (db.atom_a.min(db.atom_b), db.atom_a.max(db.atom_b)));

        let mut equivalence_classes: Vec<EquivalenceClassConstraint> = self
            .equivalence_classes
            .iter()
            .map(|eq| {
                let mut atoms = eq.atom_indices.clone();
                atoms.sort_unstable();
                EquivalenceClassConstraint {
                    class_id: eq.class_id,
                    atom_indices: atoms,
                }
            })
            .collect();
        equivalence_classes.sort_by_key(|eq| eq.class_id);

        Self {
            tetrahedral_centers,
            double_bonds,
            equivalence_classes,
        }
    }
}

/// Prune a partial atom mapping if it contradicts a validated chiral center.
/// `usize::MAX` denotes an unassigned atom: defer the parity check until ready.
pub fn check_chiral_when_ready(
    perm: &[usize],
    src: &ChiralCenterConstraint,
    chiral_by_center: &[Option<&ChiralCenterConstraint>],
) -> bool {
    let Some(&dst_atom) = perm.get(src.center_atom) else {
        return false;
    };
    if dst_atom == usize::MAX {
        return true;
    }
    let Some(Some(dst)) = chiral_by_center.get(dst_atom) else {
        return false;
    };
    if src.implicit_hydrogen != dst.implicit_hydrogen || src.neighbors.len() != dst.neighbors.len()
    {
        return false;
    }
    let mut mapped = [0usize; 4];
    let k = src.neighbors.len();
    if k > mapped.len() {
        return false;
    }
    for (i, &nb) in src.neighbors.iter().enumerate() {
        let Some(&m) = perm.get(nb) else {
            return false;
        };
        if m == usize::MAX {
            return true;
        }
        mapped[i] = m;
    }
    let Some(sign) = induced_permutation_sign(&mapped[..k], &dst.neighbors) else {
        return false;
    };
    match (src.parity, dst.parity) {
        (StereoParity::Unspecified, StereoParity::Unspecified) => true,
        (StereoParity::Unspecified, _) | (_, StereoParity::Unspecified) => false,
        (a, b) if a == b => sign == 1,
        _ => sign == -1,
    }
}

/// Check a validated double bond against a partial atom mapping. A destination
/// pair is keyed by increasing atom index; `usize::MAX` means unassigned.
pub fn check_double_bond_when_ready(
    perm: &[usize],
    src: &DoubleBondConstraint,
    double_bonds_by_pair: &BTreeMap<(usize, usize), &DoubleBondConstraint>,
) -> bool {
    let (Some(&a_prime), Some(&b_prime)) = (perm.get(src.atom_a), perm.get(src.atom_b)) else {
        return false;
    };
    if a_prime == usize::MAX || b_prime == usize::MAX {
        return true;
    }
    let key = (a_prime.min(b_prime), a_prime.max(b_prime));
    let Some(&dst) = double_bonds_by_pair.get(&key) else {
        return false;
    };
    if !src.stereo.is_directional() {
        return dst.stereo == src.stereo;
    }
    let (target_ref_a, target_ref_b) = if a_prime == dst.atom_a && b_prime == dst.atom_b {
        (dst.ref_a, dst.ref_b)
    } else {
        (dst.ref_b, dst.ref_a)
    };
    match (src.ref_a, src.ref_b, target_ref_a, target_ref_b) {
        (Some(sra), Some(srb), Some(dra), Some(drb)) => {
            let (Some(&mra), Some(&mrb)) = (perm.get(sra), perm.get(srb)) else {
                return false;
            };
            if mra == usize::MAX || mrb == usize::MAX {
                return true;
            }
            let flipped = (mra != dra) ^ (mrb != drb);
            let expected = if flipped {
                src.stereo.flipped()
            } else {
                src.stereo
            };
            dst.stereo == expected
        }
        (None, None, None, None) => dst.stereo == src.stereo,
        _ => false,
    }
}

/// Symmetry enumeration completeness and fallback status for stereo-aware RMSD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RmsdSymmetryStatus {
    Exact { count: usize },
    Bounded { cap: usize, truncated: bool },
    RawFallback,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StereoRmsdMeasurement {
    pub rmsd_angstrom: f64,
    pub status: RmsdSymmetryStatus,
    pub best_permutation: Vec<usize>,
    pub cache_hit: bool,
    pub metric_name: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct AutomorphismCacheKey {
    labels: Vec<GraphNodeLabel>,
    bonds: Vec<(usize, usize, u8)>,
    stereo: StereoConstraints,
    max_automorphisms: usize,
}

impl AutomorphismCacheKey {
    fn from_parts(
        labels: &[GraphNodeLabel],
        bonds: &[(usize, usize, u8)],
        stereo: &StereoConstraints,
        max_automorphisms: usize,
    ) -> Self {
        let mut canon_bonds: Vec<(usize, usize, u8)> = bonds
            .iter()
            .map(|&(a, b, tag)| (a.min(b), a.max(b), tag))
            .collect();
        canon_bonds.sort_unstable();
        Self {
            labels: labels.to_vec(),
            bonds: canon_bonds,
            stereo: stereo.canonicalize(),
            max_automorphisms,
        }
    }
}

#[derive(Clone, Debug)]
struct CachedAutomorphisms {
    group: AutomorphismGroup,
    status: RmsdSymmetryStatus,
}

/// Deterministic bounded LRU cache for stereo-aware molecular graph automorphisms.
#[derive(Clone, Debug)]
pub struct AutomorphismCache {
    max_entries: usize,
    entries: BTreeMap<AutomorphismCacheKey, CachedAutomorphisms>,
    lru_order: VecDeque<AutomorphismCacheKey>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl Default for AutomorphismCache {
    fn default() -> Self {
        Self {
            max_entries: 128,
            entries: BTreeMap::new(),
            lru_order: VecDeque::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }
}

impl AutomorphismCache {
    pub fn new(max_entries: usize) -> Result<Self, RmsdError> {
        if max_entries == 0 {
            return Err(RmsdError::InvalidInput(
                "automorphism cache max_entries must be at least 1",
            ));
        }
        Ok(Self {
            max_entries,
            entries: BTreeMap::new(),
            lru_order: VecDeque::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        })
    }

    pub fn capacity(&self) -> usize {
        self.max_entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru_order.clear();
    }

    fn touch_lru(&mut self, key: &AutomorphismCacheKey) {
        if let Some(pos) = self.lru_order.iter().position(|k| k == key) {
            self.lru_order.remove(pos);
        }
        self.lru_order.push_back(key.clone());
    }

    pub fn get_or_compute(
        &mut self,
        labels: &[GraphNodeLabel],
        bonds: &[(usize, usize, u8)],
        stereo: &StereoConstraints,
        max_automorphisms: usize,
    ) -> Result<(AutomorphismGroup, RmsdSymmetryStatus, bool), RmsdError> {
        let key = AutomorphismCacheKey::from_parts(labels, bonds, stereo, max_automorphisms);
        if let Some(found) = self.entries.get(&key).cloned() {
            self.hits += 1;
            self.touch_lru(&key);
            return Ok((found.group, found.status, true));
        }
        self.misses += 1;
        let (group, status) =
            AutomorphismGroup::compute_stereo(labels, bonds, stereo, max_automorphisms)?;
        if self.entries.len() >= self.max_entries {
            if let Some(evicted) = self.lru_order.pop_front() {
                self.entries.remove(&evicted);
                self.evictions += 1;
            }
        }
        self.lru_order.push_back(key.clone());
        self.entries.insert(
            key,
            CachedAutomorphisms {
                group: group.clone(),
                status,
            },
        );
        Ok((group, status, false))
    }
}

/// Compute receptor-frame heavy-atom RMSD over stereo-preserving graph automorphisms.
///
/// Rejects any candidate atom permutation that violates chiral center parity
/// (permutation parity flip or 3D signed-volume inversion), double-bond E/Z
/// stereochemistry, or chemical equivalence class membership.
///
/// Setting `max_automorphisms == 0` disables automorphism search and explicitly
/// returns [`RmsdSymmetryStatus::RawFallback`] using direct atom order.
pub fn sym_rmsd_stereo(
    a: &[Vec3],
    b: &[Vec3],
    labels: &[GraphNodeLabel],
    bonds: &[(usize, usize, u8)],
    stereo: &StereoConstraints,
    max_automorphisms: usize,
    cache: Option<&mut AutomorphismCache>,
) -> Result<StereoRmsdMeasurement, RmsdError> {
    validate_coord_pair(a, b)?;
    let n = a.len();
    if labels.len() != n {
        return Err(RmsdError::LengthMismatch {
            expected: n,
            actual: labels.len(),
        });
    }
    if max_automorphisms == 0 {
        build_adjacency(n, bonds)?;
        stereo.validate(n)?;
        return Ok(StereoRmsdMeasurement {
            rmsd_angstrom: direct_rmsd(a, b)?,
            status: RmsdSymmetryStatus::RawFallback,
            best_permutation: (0..n).collect(),
            cache_hit: false,
            metric_name: "direct-atom-order-raw-fallback",
        });
    }

    let (group, mut status, cache_hit) = match cache {
        Some(c) => c.get_or_compute(labels, bonds, stereo, max_automorphisms)?,
        None => {
            let (g, s) =
                AutomorphismGroup::compute_stereo(labels, bonds, stereo, max_automorphisms)?;
            (g, s, false)
        }
    };

    const VOL_EPS: f64 = 1e-6;
    let mut best_sq = f64::INFINITY;
    let mut best_perm: Option<Vec<usize>> = None;
    let mut valid_3d_count = 0usize;

    for perm in &group.permutations {
        let vol_ok = stereo.tetrahedral_centers.iter().all(|src| {
            if src.parity == StereoParity::Unspecified {
                return true;
            }
            let v_src =
                signed_tetra_volume(a, src.center_atom, &src.neighbors, src.implicit_hydrogen)
                    .expect("validated tetrahedral center");
            if v_src.abs() <= VOL_EPS {
                return true;
            }
            let dst_atom = perm[src.center_atom];
            let mapped_neighbors: Vec<usize> = src.neighbors.iter().map(|&nb| perm[nb]).collect();
            let v_dst = signed_tetra_volume(a, dst_atom, &mapped_neighbors, src.implicit_hydrogen)
                .expect("permutation of validated tetrahedral center");
            v_dst.abs() <= VOL_EPS || v_src.signum() == v_dst.signum()
        });
        if !vol_ok {
            continue;
        }
        valid_3d_count += 1;
        let sum_sq: f64 = (0..n).map(|i| (a[i] - b[perm[i]]).norm_sq()).sum();
        if !sum_sq.is_finite() {
            return Err(RmsdError::NonFiniteCoordinates);
        }
        if sum_sq < best_sq {
            best_sq = sum_sq;
            best_perm = Some(perm.clone());
        }
    }

    let Some(best_permutation) = best_perm else {
        return Err(RmsdError::EmptyAutomorphisms);
    };

    if let RmsdSymmetryStatus::Exact { .. } = status {
        status = RmsdSymmetryStatus::Exact {
            count: valid_3d_count,
        };
    }

    let metric_name = match status {
        RmsdSymmetryStatus::Exact { .. } => "stereo-automorphism-exact-rmsd",
        RmsdSymmetryStatus::Bounded { .. } => "stereo-automorphism-bounded-rmsd",
        RmsdSymmetryStatus::RawFallback => "direct-atom-order-raw-fallback",
    };

    Ok(StereoRmsdMeasurement {
        rmsd_angstrom: (best_sq / n as f64).sqrt(),
        status,
        best_permutation,
        cache_hit,
        metric_name,
    })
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

/// Prevalidated, contiguous storage of an [`AutomorphismGroup`] so repeated
/// RMSD / clustering queries skip per-call permutation validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedAutomorphismGroup {
    atom_count: usize,
    exact: bool,
    flat_perms: Vec<usize>,
}

impl ValidatedAutomorphismGroup {
    pub fn new(group: &AutomorphismGroup) -> Result<Self, RmsdError> {
        group.validate()?;
        let mut flat_perms = Vec::with_capacity(group.permutations.len() * group.atom_count);
        for perm in &group.permutations {
            flat_perms.extend_from_slice(perm);
        }
        Ok(Self {
            atom_count: group.atom_count,
            exact: group.exact,
            flat_perms,
        })
    }

    pub fn atom_count(&self) -> usize {
        self.atom_count
    }

    pub fn permutation_count(&self) -> usize {
        self.flat_perms.len() / self.atom_count
    }

    pub fn is_exact(&self) -> bool {
        self.exact
    }

    pub fn metric_name(&self) -> &'static str {
        if self.exact {
            "automorphism-exact-rmsd"
        } else {
            "automorphism-capped-rmsd"
        }
    }

    fn check_coords(&self, a: &[Vec3], b: &[Vec3]) -> Result<(), RmsdError> {
        check_atom_count(a, b, self.atom_count)?;
        validate_coord_pair(a, b)
    }

    pub fn rmsd(&self, a: &[Vec3], b: &[Vec3]) -> Result<f64, RmsdError> {
        self.check_coords(a, b)?;
        let count = self.atom_count as f64;
        let magnitude = max_coord_magnitude(a, b);
        let bound = 12.0 * magnitude * magnitude * count;
        let safe_prune = bound.is_finite() && bound < 1e300;
        let mut best_sq = f64::INFINITY;
        for perm in self.flat_perms.chunks_exact(self.atom_count) {
            let mut sum_sq = 0.0;
            if safe_prune {
                let mut pruned = false;
                for (i, &mapped) in perm.iter().enumerate() {
                    sum_sq += (a[i] - b[mapped]).norm_sq();
                    if sum_sq >= best_sq {
                        pruned = true;
                        break;
                    }
                }
                if pruned {
                    continue;
                }
            } else {
                for (i, &mapped) in perm.iter().enumerate() {
                    sum_sq += (a[i] - b[mapped]).norm_sq();
                }
            }
            if !sum_sq.is_finite() {
                return Err(RmsdError::NonFiniteCoordinates);
            }
            if sum_sq < best_sq {
                best_sq = sum_sq;
            }
        }
        Ok((best_sq / count).sqrt())
    }

    pub fn rmsd_below(
        &self,
        a: &[Vec3],
        b: &[Vec3],
        threshold: f64,
    ) -> Result<Option<f64>, RmsdError> {
        self.check_coords(a, b)?;
        if threshold.is_nan() {
            return Err(RmsdError::InvalidInput("RMSD threshold must not be NaN"));
        }
        let count = self.atom_count as f64;
        let (magnitude, diff_sum, max_diff_coord) = coord_magnitude_and_centroid(a, b);
        let bound = 12.0 * magnitude * magnitude * count;
        if !bound.is_finite() || bound >= 1e300 {
            let full = self.rmsd(a, b)?;
            return Ok((full < threshold).then_some(full));
        }
        if threshold <= 0.0
            || centroid_rejects_from_stats(count, magnitude, diff_sum, max_diff_coord, threshold)
        {
            return Ok(None);
        }
        let mut best_sq = f64::INFINITY;
        let mut limit_sq = exact_threshold_sq_cutoff(threshold, count);
        for perm in self.flat_perms.chunks_exact(self.atom_count) {
            let mut sum_sq = 0.0;
            let mut pruned = false;
            for (i, &mapped) in perm.iter().enumerate() {
                sum_sq += (a[i] - b[mapped]).norm_sq();
                if sum_sq >= limit_sq {
                    pruned = true;
                    break;
                }
            }
            if pruned {
                continue;
            }
            best_sq = sum_sq;
            limit_sq = sum_sq;
        }
        Ok(best_sq.is_finite().then(|| (best_sq / count).sqrt()))
    }

    pub fn is_below(&self, a: &[Vec3], b: &[Vec3], threshold: f64) -> Result<bool, RmsdError> {
        Ok(self.rmsd_below(a, b, threshold)?.is_some())
    }
}

/// `compute_rmsd(..).rmsd_angstrom < cutoff` without computing more than the
/// comparison needs for symmetry-aware metrics.
pub fn rmsd_is_below(
    a: &[Vec3],
    b: &[Vec3],
    metric: &RmsdMetric,
    cutoff: f64,
) -> Result<bool, RmsdError> {
    match metric {
        RmsdMetric::DirectAtomOrder => Ok(direct_rmsd(a, b)? < cutoff),
        RmsdMetric::SymmetryAware(group) => {
            check_atom_count(a, b, group.atom_count)?;
            Ok(automorphism_rmsd_below(a, b, &group.permutations, cutoff)?.is_some())
        }
    }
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
            check_atom_count(a, b, group.atom_count)?;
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

pub(crate) fn canonical_f64(value: f64) -> f64 {
    value + 0.0
}

pub(crate) fn ordered_for_clustering<'a, T: DiversePoseCandidate>(
    candidates: &'a [T],
    config: &ClusteringConfig,
) -> Result<Vec<&'a T>, RmsdError> {
    Ok(ordered_for_clustering_checked(candidates, config)?.0)
}

const MAX_BOUNDS_ATOMS: usize = 1_000_000;
const ORDINARY_COORD_BOUND: f64 = 1e100;

#[inline]
fn is_ordinary_slice(coords: &[Vec3]) -> bool {
    // Comparing |coord| <= 1e100 is false for NaN, +inf, and -inf as well.
    // Bitwise `&` avoids per-coordinate branches so normal ligands stream cleanly.
    let mut ok = true;
    for v in coords {
        ok &= (v.x.abs() <= ORDINARY_COORD_BOUND)
            & (v.y.abs() <= ORDINARY_COORD_BOUND)
            & (v.z.abs() <= ORDINARY_COORD_BOUND);
    }
    ok
}

#[derive(Clone, Copy)]
struct CentroidBound {
    cx: f64,
    cy: f64,
    cz: f64,
    /// Conservative absolute error bound on each centroid coordinate plus the
    /// Minkowski subtraction error. `f64::INFINITY` safely disables pruning.
    err: f64,
}

impl CentroidBound {
    const DISABLED: Self = Self {
        cx: 0.0,
        cy: 0.0,
        cz: 0.0,
        err: f64::INFINITY,
    };

    #[inline]
    fn from_coords(coords: &[Vec3]) -> Self {
        let n = coords.len();
        if n == 0 || n > MAX_BOUNDS_ATOMS {
            return Self::DISABLED;
        }
        let (mut sx, mut sy, mut sz, mut max_abs) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for p in coords {
            sx += p.x;
            sy += p.y;
            sz += p.z;
            max_abs = max_abs.max(p.x.abs()).max(p.y.abs()).max(p.z.abs());
        }
        let n_f = n as f64;
        let scaled_max = n_f * max_abs;
        if !max_abs.is_finite()
            || max_abs > ORDINARY_COORD_BOUND
            || !scaled_max.is_finite()
            || scaled_max >= 1e140
        {
            return Self::DISABLED;
        }
        let inv_n = 1.0 / n_f;
        let cx = sx * inv_n;
        let cy = sy * inv_n;
        let cz = sz * inv_n;
        let err = 16.0 * f64::EPSILON * n_f * max_abs;
        Self { cx, cy, cz, err }
    }

    #[inline(always)]
    fn rejects(&self, other: &Self, cutoff: f64) -> bool {
        let dx = self.cx - other.cx;
        let dy = self.cy - other.cy;
        let dz = self.cz - other.cz;
        let d_sq = dx * dx + dy * dy + dz * dz;
        let th = cutoff + 4.0 * (self.err + other.err);
        d_sq * (1.0 - 32.0 * f64::EPSILON) > th * th
    }
}

#[derive(Clone, Copy)]
struct PoseBounds {
    centroid: CentroidBound,
    /// `sqrt(sum_i ||a_i - c||^2)` and conservative absolute error bound.
    radius: f64,
    r_err: f64,
}

impl PoseBounds {
    #[inline]
    fn from_coords(coords: &[Vec3], with_radius: bool) -> Self {
        let centroid = CentroidBound::from_coords(coords);
        if !with_radius || !centroid.err.is_finite() {
            return Self {
                centroid,
                radius: 0.0,
                r_err: f64::INFINITY,
            };
        }
        let c = Vec3::new(centroid.cx, centroid.cy, centroid.cz);
        let mut sum_sq = 0.0_f64;
        let mut max_abs = 0.0_f64;
        for p in coords {
            let d = *p - c;
            sum_sq += d.norm_sq();
            max_abs = max_abs.max(p.x.abs()).max(p.y.abs()).max(p.z.abs());
        }
        let n_f = coords.len() as f64;
        if !sum_sq.is_finite() {
            return Self {
                centroid,
                radius: 0.0,
                r_err: f64::INFINITY,
            };
        }
        let radius = sum_sq.sqrt();
        // Minkowski + summation bound on the centered radius norm.
        let r_err = 8.0 * n_f * f64::EPSILON * (max_abs + radius) + 4.0 * n_f * centroid.err;
        Self {
            centroid,
            radius,
            r_err,
        }
    }

    /// Permutation-invariant lower bound:
    /// `sum_i ||a_i - b_{p(i)}||^2 >= n * ||c_a - c_b||^2 + (||a'|| - ||b'||)^2`.
    #[inline(always)]
    fn rejects_sym(&self, other: &Self, cutoff: f64, n_f: f64, limit: f64) -> bool {
        if self.centroid.rejects(&other.centroid, cutoff) {
            return true;
        }
        if !self.r_err.is_finite() || !other.r_err.is_finite() {
            return false;
        }
        let dx = self.centroid.cx - other.centroid.cx;
        let dy = self.centroid.cy - other.centroid.cy;
        let dz = self.centroid.cz - other.centroid.cz;
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        let dc = (d - 4.0 * (self.centroid.err + other.centroid.err)).max(0.0);
        let dr = ((self.radius - other.radius).abs() - (self.r_err + other.r_err)).max(0.0);
        let lb = n_f * dc * dc + dr * dr;
        lb * (1.0 - 32.0 * f64::EPSILON) > limit
    }
}

fn ordered_for_clustering_checked<'a, T: DiversePoseCandidate>(
    candidates: &'a [T],
    config: &ClusteringConfig,
) -> Result<(Vec<&'a T>, bool), RmsdError> {
    config.validate()?;
    if candidates.is_empty() {
        return Ok((Vec::new(), true));
    }
    let expected_len = candidates[0].heavy_coords().len();
    if expected_len == 0 {
        return Err(RmsdError::EmptyCoordinates);
    }
    let mut best = f64::INFINITY;
    let mut all_ordinary = true;
    for item in candidates {
        let energy = item.sort_energy();
        if !energy.is_finite() {
            return Err(RmsdError::InvalidInput(
                "candidate energy must be finite before clustering",
            ));
        }
        best = best.min(energy);
        let coords = item.heavy_coords();
        if coords.len() != expected_len {
            return Err(RmsdError::LengthMismatch {
                expected: expected_len,
                actual: coords.len(),
            });
        }
        if !is_ordinary_slice(coords) {
            if !coords.iter().all(|v| v.is_finite()) {
                return Err(RmsdError::NonFiniteCoordinates);
            }
            all_ordinary = false;
        }
    }

    // Only sort the survivors of the inclusive energy window. Validate every
    // input first, including rejected rows. Keep the original order for ties.
    let mut ordered: Vec<&T> = Vec::with_capacity(candidates.len());
    if let Some(window) = config.energy_window {
        let limit = best + window;
        ordered.extend(candidates.iter().filter(|c| c.sort_energy() <= limit));
    } else {
        ordered.extend(candidates);
    }
    ordered.sort_by(|a, b| {
        canonical_f64(a.sort_energy())
            .total_cmp(&canonical_f64(b.sort_energy()))
            .then_with(|| a.tie_break_key().cmp(&b.tie_break_key()))
    });

    Ok((ordered, all_ordinary))
}

/// At this component bound, every accumulated squared deviation stays finite
/// even for usize::MAX atoms. Other finite coordinates use checked RMSD paths.
pub(crate) fn ordinary_rmsd_coords(coords: &[Vec3]) -> bool {
    is_ordinary_slice(coords)
}

// All terms are nonnegative and accumulated in the reference atom order.
// A partial sum reaching the exact strict cutoff cannot become smaller.
#[inline]
fn sum_below_limit_direct(a: &[Vec3], b: &[Vec3], limit: f64) -> bool {
    let n = a.len().min(b.len());
    let mut sum = 0.0;
    let mut i = 0;
    while i + 4 <= n {
        let d0 = (a[i] - b[i]).norm_sq();
        let d1 = (a[i + 1] - b[i + 1]).norm_sq();
        let d2 = (a[i + 2] - b[i + 2]).norm_sq();
        let d3 = (a[i + 3] - b[i + 3]).norm_sq();
        sum += d0;
        sum += d1;
        sum += d2;
        sum += d3;
        if sum >= limit {
            return false;
        }
        i += 4;
    }
    while i < n {
        sum += (a[i] - b[i]).norm_sq();
        if sum >= limit {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
fn sum_below_limit_perm(a: &[Vec3], b: &[Vec3], perm: &[usize], limit: f64) -> bool {
    let n = a.len().min(perm.len());
    let mut sum = 0.0;
    let mut i = 0;
    while i + 4 <= n {
        let d0 = (a[i] - b[perm[i]]).norm_sq();
        let d1 = (a[i + 1] - b[perm[i + 1]]).norm_sq();
        let d2 = (a[i + 2] - b[perm[i + 2]]).norm_sq();
        let d3 = (a[i + 3] - b[perm[i + 3]]).norm_sq();
        sum += d0;
        sum += d1;
        sum += d2;
        sum += d3;
        if sum >= limit {
            return false;
        }
        i += 4;
    }
    while i < n {
        sum += (a[i] - b[perm[i]]).norm_sq();
        if sum >= limit {
            return false;
        }
        i += 1;
    }
    true
}

#[derive(Clone, Copy)]
struct PairThreshold {
    cutoff: f64,
    n_f: f64,
    limit: f64,
    use_bounds: bool,
}

#[inline]
fn ordinary_cluster_pair_below_bounded(
    a: &[Vec3],
    b: &[Vec3],
    a_bounds: &PoseBounds,
    b_bounds: &PoseBounds,
    group: Option<&AutomorphismGroup>,
    thresh: PairThreshold,
) -> bool {
    let Some(group) = group else {
        if thresh.use_bounds && a_bounds.centroid.rejects(&b_bounds.centroid, thresh.cutoff) {
            return false;
        }
        return sum_below_limit_direct(a, b, thresh.limit);
    };
    if thresh.use_bounds && a_bounds.rejects_sym(b_bounds, thresh.cutoff, thresh.n_f, thresh.limit)
    {
        return false;
    }
    for perm in &group.permutations {
        if sum_below_limit_perm(a, b, perm, thresh.limit) {
            return true;
        }
    }
    false
}

// Validate once per clustering call and borrow the permutations in their original order.
fn clustering_group(
    metric: &RmsdMetric,
    atoms: usize,
) -> Result<Option<&AutomorphismGroup>, RmsdError> {
    let RmsdMetric::SymmetryAware(group) = metric else {
        return Ok(None);
    };
    if atoms != group.atom_count {
        return Err(RmsdError::LengthMismatch {
            expected: group.atom_count,
            actual: atoms,
        });
    }
    group.validate()?;
    Ok(Some(group))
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
    Ok(cluster_representatives(candidates, config)?
        .into_iter()
        .cloned()
        .collect())
}

fn cluster_representatives<'a, T: DiversePoseCandidate>(
    candidates: &'a [T],
    config: &ClusteringConfig,
) -> Result<Vec<&'a T>, RmsdError> {
    let (mut ordered, all_ordinary) = ordered_for_clustering_checked(candidates, config)?;
    if ordered.len() < 2 || config.max_modes == 1 {
        ordered.truncate(1);
        return Ok(ordered);
    }
    let atoms = ordered[0].heavy_coords().len();
    let validated_group = clustering_group(&config.metric, atoms)?;
    let retained =
        cluster_top_k_inner(ordered, all_ordinary, atoms, config, validated_group, false)?;
    Ok(retained.refs)
}

/// Same representatives and order as [`cluster_top_k`], without cloning pose
/// payloads. Validation completes before the first mutation. Retains capacity.
pub fn cluster_top_k_in_place<T: DiversePoseCandidate>(
    candidates: &mut Vec<T>,
    config: &ClusteringConfig,
) -> Result<(), RmsdError> {
    let reps = cluster_representatives(candidates, config)?;
    let k = reps.len();
    if size_of::<T>() == 0 {
        candidates.truncate(k);
        return Ok(());
    }
    let selected: Vec<_> = reps
        .into_iter()
        .map(|item| {
            candidates
                .as_slice()
                .element_offset(item)
                .expect("representative belongs to input")
        })
        .collect();
    move_selected_to_front(candidates, &selected);
    Ok(())
}

fn move_selected_to_front<T>(items: &mut Vec<T>, selected: &[usize]) {
    let k = selected.len();
    // Only prefix elements can be displaced before their turn. Each suffix
    // source is used once. Track both directions for the still-live prefix.
    let mut positions: Vec<_> = (0..k).map(|i| (i, i)).collect();
    for (dest, &original) in selected.iter().enumerate() {
        let src = if original < k {
            positions[original].0
        } else {
            original
        };
        items.swap(dest, src);
        let displaced = positions[dest].1;
        positions[displaced].0 = src;
        if src < k {
            positions[src].1 = displaced;
        }
    }
    items.truncate(k);
}

struct RetainedCluster<'a, T> {
    refs: Vec<&'a T>,
    coords: Vec<&'a [Vec3]>,
    bounds: Vec<PoseBounds>,
}

fn cluster_top_k_inner<'a, T: DiversePoseCandidate>(
    mut ordered: Vec<&'a T>,
    all_ordinary: bool,
    atoms: usize,
    config: &ClusteringConfig,
    validated_group: Option<&AutomorphismGroup>,
    want_bounds: bool,
) -> Result<RetainedCluster<'a, T>, RmsdError> {
    let n_f = atoms as f64;
    let limit = exact_threshold_sq_cutoff(config.rmsd_cutoff, n_f);
    let with_radius = validated_group.is_some();
    let use_bounds = config.rmsd_cutoff.is_finite() && config.rmsd_cutoff > 1e-150;
    // Direct comparisons only consult centroid bounds beyond the first 16 poses.
    const DIRECT_LAZY_BOUNDS_THRESHOLD: usize = 16;
    let cap = config.max_modes.min(ordered.len());
    let active_bounds =
        use_bounds && all_ordinary && (with_radius || cap > DIRECT_LAZY_BOUNDS_THRESHOLD);
    let store_bounds = active_bounds || want_bounds;
    let mut retained_coords: Vec<&[Vec3]> = Vec::with_capacity(cap);
    let mut retained_bounds: Vec<PoseBounds> = if store_bounds {
        Vec::with_capacity(cap)
    } else {
        Vec::new()
    };
    let mut ordinary_retained = true;
    // Compact retained references into the consumed prefix of the sorted input.
    for i in 0..ordered.len() {
        let candidate = ordered[i];
        let coords = candidate.heavy_coords();
        let ordinary = all_ordinary || (ordinary_retained && ordinary_rmsd_coords(coords));
        let mut cand_bounds: Option<PoseBounds> = None;
        let mut distinct = true;
        if ordinary {
            if let Some(group) = validated_group {
                if active_bounds {
                    let cb = PoseBounds::from_coords(coords, with_radius);
                    cand_bounds = Some(cb);
                    let thresh = PairThreshold {
                        cutoff: config.rmsd_cutoff,
                        n_f,
                        limit,
                        use_bounds: true,
                    };
                    for (&other, other_bounds) in retained_coords.iter().zip(&retained_bounds) {
                        if ordinary_cluster_pair_below_bounded(
                            coords,
                            other,
                            &cb,
                            other_bounds,
                            Some(group),
                            thresh,
                        ) {
                            distinct = false;
                            break;
                        }
                    }
                } else {
                    for &other in &retained_coords {
                        let mut matched = false;
                        for perm in &group.permutations {
                            if sum_below_limit_perm(coords, other, perm, limit) {
                                matched = true;
                                break;
                            }
                        }
                        if matched {
                            distinct = false;
                            break;
                        }
                    }
                }
            } else if active_bounds {
                let direct_head = retained_coords.len().min(DIRECT_LAZY_BOUNDS_THRESHOLD);
                for &other in &retained_coords[..direct_head] {
                    if sum_below_limit_direct(coords, other, limit) {
                        distinct = false;
                        break;
                    }
                }
                if distinct && retained_coords.len() > direct_head {
                    let cb = PoseBounds::from_coords(coords, false);
                    cand_bounds = Some(cb);
                    for (&other, other_bounds) in
                        retained_coords[direct_head..].iter().zip(&retained_bounds)
                    {
                        if cb
                            .centroid
                            .rejects(&other_bounds.centroid, config.rmsd_cutoff)
                        {
                            continue;
                        }
                        if sum_below_limit_direct(coords, other, limit) {
                            distinct = false;
                            break;
                        }
                    }
                }
            } else {
                for &other in &retained_coords {
                    if sum_below_limit_direct(coords, other, limit) {
                        distinct = false;
                        break;
                    }
                }
            }
        } else {
            for &other in &retained_coords {
                if rmsd_is_below(coords, other, &config.metric, config.rmsd_cutoff)? {
                    distinct = false;
                    break;
                }
            }
        }
        if distinct {
            ordered[retained_coords.len()] = candidate;
            retained_coords.push(coords);
            // Direct checks never consult the first 16 centroids, even for
            // larger archives. Their bounds vector starts at index 16.
            if store_bounds && (with_radius || retained_coords.len() > DIRECT_LAZY_BOUNDS_THRESHOLD)
            {
                let cb = match cand_bounds {
                    Some(cb) => cb,
                    None if ordinary => PoseBounds::from_coords(coords, with_radius),
                    None => PoseBounds {
                        centroid: CentroidBound::DISABLED,
                        radius: 0.0,
                        r_err: f64::INFINITY,
                    },
                };
                retained_bounds.push(cb);
            }
            ordinary_retained &= ordinary;
            if retained_coords.len() == config.max_modes {
                break;
            }
        }
    }
    ordered.truncate(retained_coords.len());
    Ok(RetainedCluster {
        refs: ordered,
        coords: retained_coords,
        bounds: retained_bounds,
    })
}

/// Like [`cluster_top_k`], returning each retained representative alongside
/// `n_unique_chains`: the number of distinct `chain_id`s (`tie_break_key().0`)
/// among `candidates` within `support_rmsd_cutoff` Å of that representative.
///
/// The retained representatives and their ordering are guaranteed identical to
/// [`cluster_top_k`].
pub fn cluster_top_k_with_support<T: Clone + DiversePoseCandidate>(
    candidates: &[T],
    config: &ClusteringConfig,
    support_rmsd_cutoff: f64,
) -> Result<Vec<(T, usize)>, RmsdError> {
    representative_supports(candidates, config, support_rmsd_cutoff, T::clone)
}

/// Like [`cluster_top_k_with_support`], consuming a finished archive and
/// moving each selected pose instead of cloning its coordinate buffers.
/// Support is still counted against the full input before compaction.
/// The result requests a shrink to the retained size. Errors drop the input
/// too; only use this for terminal selection, not a retryable archive.
pub fn into_cluster_top_k_with_support<T: DiversePoseCandidate>(
    mut candidates: Vec<T>,
    config: &ClusteringConfig,
    support_rmsd_cutoff: f64,
) -> Result<(Vec<T>, Vec<usize>), RmsdError> {
    let reps = representative_supports(&candidates, config, support_rmsd_cutoff, |r| r)?;
    let mut supports = Vec::with_capacity(reps.len());
    let mut selected = Vec::with_capacity(reps.len());
    for (rep, count) in reps {
        supports.push(count);
        if size_of::<T>() != 0 {
            selected.push(
                candidates
                    .as_slice()
                    .element_offset(rep)
                    .expect("representative belongs to input"),
            );
        }
    }
    if size_of::<T>() == 0 {
        candidates.truncate(supports.len());
    } else {
        move_selected_to_front(&mut candidates, &selected);
    }
    // Don't retain a many-chain pool behind a handful of result modes.
    candidates.shrink_to_fit();
    Ok((candidates, supports))
}

fn representative_supports<'a, T: DiversePoseCandidate, U>(
    candidates: &'a [T],
    config: &ClusteringConfig,
    support_rmsd_cutoff: f64,
    take: impl Fn(&'a T) -> U,
) -> Result<Vec<(U, usize)>, RmsdError> {
    if !support_rmsd_cutoff.is_finite() || support_rmsd_cutoff < 0.0 {
        return Err(RmsdError::InvalidInput(
            "support_rmsd_cutoff must be finite and non-negative",
        ));
    }
    let (ordered, all_ordinary) = ordered_for_clustering_checked(candidates, config)?;
    if ordered.is_empty() {
        return Ok(Vec::new());
    }
    let atoms = ordered[0].heavy_coords().len();
    let validated_group = clustering_group(&config.metric, atoms)?;
    let n_f = atoms as f64;
    let use_support_bounds = validated_group.is_some()
        && support_rmsd_cutoff.is_finite()
        && support_rmsd_cutoff > 1e-150;
    let with_radius = validated_group.is_some();
    let RetainedCluster {
        refs: kept,
        coords: rep_coords,
        bounds: mut rep_bounds,
    } = if ordered.len() < 2 || config.max_modes == 1 {
        let mut ordered = ordered;
        ordered.truncate(1);
        let rep = ordered[0];
        let bounds = if use_support_bounds && all_ordinary {
            vec![PoseBounds::from_coords(rep.heavy_coords(), with_radius)]
        } else {
            Vec::new()
        };
        RetainedCluster {
            refs: ordered,
            coords: vec![rep.heavy_coords()],
            bounds,
        }
    } else {
        cluster_top_k_inner(
            ordered,
            all_ordinary,
            atoms,
            config,
            validated_group,
            use_support_bounds && all_ordinary,
        )?
    };
    if kept.is_empty() {
        return Ok(Vec::new());
    }
    if use_support_bounds && all_ordinary && rep_bounds.len() != kept.len() {
        rep_bounds = kept
            .iter()
            .map(|rep| PoseBounds::from_coords(rep.heavy_coords(), with_radius))
            .collect();
    }
    let limit = exact_threshold_sq_cutoff(support_rmsd_cutoff, n_f);
    // Fast bitmask path when all reps fit in a u64 and chain_ids are dense.
    const MAX_DENSE_CHAIN_ID: usize = 65_536;
    if kept.len() <= 64 {
        let max_cid = candidates
            .iter()
            .map(|c| c.tie_break_key().0)
            .chain(kept.iter().map(|r| r.tie_break_key().0))
            .max()
            .unwrap_or(0);
        if max_cid < MAX_DENSE_CHAIN_ID {
            let all_reps_mask: u64 = if kept.len() == 64 {
                u64::MAX
            } else {
                (1u64 << kept.len()) - 1
            };
            let mut small = [0u64; 64];
            let mut large;
            let seen_mask = if max_cid < small.len() {
                &mut small[..]
            } else {
                large = vec![0u64; max_cid + 1];
                &mut large[..]
            };
            let mut counts = [0usize; 64];
            for (ri, rep) in kept.iter().enumerate() {
                let cid = rep.tie_break_key().0;
                let bit = 1u64 << ri;
                if (seen_mask[cid] & bit) == 0 {
                    seen_mask[cid] |= bit;
                    counts[ri] += 1;
                }
            }
            let disabled = PoseBounds {
                centroid: CentroidBound::DISABLED,
                radius: 0.0,
                r_err: f64::INFINITY,
            };
            let thresh = PairThreshold {
                cutoff: support_rmsd_cutoff,
                n_f,
                limit,
                use_bounds: use_support_bounds && all_ordinary,
            };
            for cand in candidates {
                let cid = cand.tie_break_key().0;
                let mut missing = all_reps_mask & !seen_mask[cid];
                if missing == 0 {
                    continue;
                }
                let c_coords = cand.heavy_coords();
                let c_ord = all_ordinary || ordinary_rmsd_coords(c_coords);
                let c_bounds = if use_support_bounds && all_ordinary {
                    PoseBounds::from_coords(c_coords, with_radius)
                } else {
                    disabled
                };
                while missing != 0 {
                    let ri = missing.trailing_zeros() as usize;
                    missing &= missing - 1;
                    let r_coords = rep_coords[ri];
                    let below = if c_ord && (all_ordinary || ordinary_rmsd_coords(r_coords)) {
                        let rb = rep_bounds.get(ri).unwrap_or(&disabled);
                        ordinary_cluster_pair_below_bounded(
                            c_coords,
                            r_coords,
                            &c_bounds,
                            rb,
                            validated_group,
                            thresh,
                        )
                    } else {
                        rmsd_is_below(c_coords, r_coords, &config.metric, support_rmsd_cutoff)?
                    };
                    if below {
                        seen_mask[cid] |= 1u64 << ri;
                        counts[ri] += 1;
                    }
                }
            }
            return Ok(kept
                .into_iter()
                .map(&take)
                .zip(counts.iter().copied())
                .collect());
        }
    }
    let mut chain_set = std::collections::BTreeSet::new();
    let mut out = Vec::with_capacity(kept.len());
    let disabled = PoseBounds {
        centroid: CentroidBound::DISABLED,
        radius: 0.0,
        r_err: f64::INFINITY,
    };
    let thresh = PairThreshold {
        cutoff: support_rmsd_cutoff,
        n_f,
        limit,
        use_bounds: use_support_bounds && all_ordinary,
    };
    for (ri, rep) in kept.into_iter().enumerate() {
        chain_set.clear();
        chain_set.insert(rep.tie_break_key().0);
        let rep_coords = rep_coords[ri];
        let rep_ord = all_ordinary || ordinary_rmsd_coords(rep_coords);
        let rb = rep_bounds.get(ri).unwrap_or(&disabled);
        for cand in candidates {
            let cid = cand.tie_break_key().0;
            if chain_set.contains(&cid) {
                continue;
            }
            let c_coords = cand.heavy_coords();
            let below = if rep_ord && (all_ordinary || ordinary_rmsd_coords(c_coords)) {
                let cb = if use_support_bounds && all_ordinary {
                    PoseBounds::from_coords(c_coords, with_radius)
                } else {
                    disabled
                };
                ordinary_cluster_pair_below_bounded(
                    c_coords,
                    rep_coords,
                    &cb,
                    rb,
                    validated_group,
                    thresh,
                )
            } else {
                rmsd_is_below(c_coords, rep_coords, &config.metric, support_rmsd_cutoff)?
            };
            if below {
                chain_set.insert(cid);
            }
        }
        out.push((take(rep), chain_set.len()));
    }
    Ok(out)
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
/// A supplied reference must have the same atom count and finite coordinates,
/// even when no bonds are supplied. Non-finite derived distances or box bounds
/// are input errors rather than successful geometry reports.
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
    if let Some(reference) = reference_coords {
        if reference.len() != coords.len() {
            return Err(RmsdError::LengthMismatch {
                expected: coords.len(),
                actual: reference.len(),
            });
        }
        if !reference.iter().all(|pos| pos.is_finite()) {
            return Err(RmsdError::NonFiniteCoordinates);
        }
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
            if coords[a].is_finite() && coords[b].is_finite() {
                let actual = (coords[a] - coords[b]).norm();
                let reference = (ref_coords[a] - ref_coords[b]).norm();
                if !actual.is_finite() || !reference.is_finite() {
                    return Err(RmsdError::InvalidInput(
                        "non-finite bond distance in pose geometry",
                    ));
                }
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
                if !d.is_finite() {
                    return Err(RmsdError::InvalidInput(
                        "non-finite atom-pair distance in pose geometry",
                    ));
                }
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
        if !min_c.is_finite() || !max_c.is_finite() {
            return Err(RmsdError::InvalidInput("search box bounds must be finite"));
        }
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
            if !violation.is_finite() {
                return Err(RmsdError::InvalidInput(
                    "non-finite search box violation in pose geometry",
                ));
            }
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
    fn in_place_clustering_validates_before_moving_or_discarding() {
        let mut cfg = ClusteringConfig {
            max_modes: 1,
            energy_window: Some(1.),
            ..Default::default()
        };
        let mut poses = Vec::new();
        cluster_top_k_in_place::<DummyCandidate>(&mut poses, &cfg).unwrap();
        for id in [3, 1, 2] {
            poses.push(DummyCandidate {
                id,
                chain: 0,
                prop: 0,
                energy: id as f64,
                coords: vec![Vec3::new(id as f64 * 3., 0., 0.)],
            });
        }
        // The first pose is outside the window, but must still be validated.
        poses[0].coords[0].x = f64::INFINITY;
        let identity = |items: &[DummyCandidate]| {
            items
                .iter()
                .map(|p| (p.id, p.coords.as_ptr(), p.coords[0].x.to_bits()))
                .collect::<Vec<_>>()
        };
        let original = identity(&poses);
        assert_eq!(
            cluster_top_k_in_place(&mut poses, &cfg),
            Err(RmsdError::NonFiniteCoordinates)
        );
        assert_eq!(identity(&poses), original);
        poses[0].coords[0].x = 9.;
        let mut single = poses.clone();
        cluster_top_k_in_place(&mut single, &cfg).unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].id, 1);
        cfg.max_modes = 3;
        cluster_top_k_in_place(&mut poses, &cfg).unwrap();
        assert_eq!(poses.iter().map(|p| p.id).collect::<Vec<_>>(), [1, 2]);
    }

    #[test]
    fn in_place_clustering_supports_zero_sized_non_clone_candidates() {
        struct Z;
        impl DiversePoseCandidate for Z {
            fn sort_energy(&self) -> f64 {
                0.
            }
            fn heavy_coords(&self) -> &[Vec3] {
                &[Vec3 {
                    x: 0.,
                    y: 0.,
                    z: 0.,
                }]
            }
            fn tie_break_key(&self) -> (usize, usize, u64) {
                (0, 0, 0)
            }
        }
        let (kept, counts) =
            into_cluster_top_k_with_support(vec![Z, Z, Z], &ClusteringConfig::default(), 2.)
                .unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(counts, [1]);
        let mut poses = vec![Z, Z, Z];
        cluster_top_k_in_place(&mut poses, &ClusteringConfig::default()).unwrap();
        assert_eq!(poses.len(), 1);
    }

    #[test]
    fn in_place_selection_preserves_every_ordered_subset() {
        fn check(order: &mut [usize], n: usize) {
            let mut actual: Vec<_> = (0..order.len()).collect();
            move_selected_to_front(&mut actual, &order[..n]);
            assert_eq!(actual, order[..n]);
            for i in n..order.len() {
                order.swap(i, n);
                check(order, n + 1);
                order.swap(i, n);
            }
        }
        check(&mut [0, 1, 2, 3, 4, 5, 6], 0);
    }

    #[test]
    fn clustering_preserves_stable_ties_and_ordered_sum_at_strict_cutoff() {
        let pose = |chain, energy, xs: [f64; 5]| DummyCandidate {
            id: 0,
            chain,
            prop: 0,
            energy,
            coords: xs.into_iter().map(|x| Vec3::new(x, 0.0, 0.0)).collect(),
        };
        let small = 2.0_f64.powi(-27);
        let first = pose(0, 0.0, [0.0, 0.0, 0.0, 2.0, -2.0]);
        let swapped = pose(0, -0.0, [0.0, 0.0, 0.0, -2.0, 2.0]);
        let near = pose(1, -0.0, [1.0, small, small, -2.0 + small, 2.0 + small]);
        let far = pose(2, 0.0, [4.0; 5]);
        let candidates = [far, near, first, swapped];
        let group = AutomorphismGroup {
            atom_count: 5,
            permutations: vec![vec![0, 1, 2, 3, 4], vec![0, 1, 2, 4, 3]],
            exact: true,
        };
        // Each of the four 2^-54 terms rounds away when added individually to 1.
        let cutoff = (1.0_f64 / 5.0).sqrt();
        assert_eq!(cutoff.next_up(), (1.0_f64.next_up() / 5.0).sqrt());
        let mut cfg = ClusteringConfig {
            metric: RmsdMetric::SymmetryAware(group),
            ..Default::default()
        };
        assert_eq!(
            compute_rmsd(&candidates[1].coords, &candidates[2].coords, &cfg.metric)
                .unwrap()
                .rmsd_angstrom
                .to_bits(),
            cutoff.to_bits()
        );
        for (threshold, expected) in [
            (cutoff.next_down(), vec![(0, 1), (1, 1), (2, 1)]),
            (cutoff, vec![(0, 1), (1, 1), (2, 1)]),
            (cutoff.next_up(), vec![(0, 2), (2, 1)]),
        ] {
            cfg.rmsd_cutoff = threshold;
            let plain = cluster_top_k(&candidates, &cfg).unwrap();
            let mut owned = candidates.to_vec();
            let first_coords = owned[2].coords.as_ptr();
            let capacity = owned.capacity();
            cluster_top_k_in_place(&mut owned, &cfg).unwrap();
            assert_eq!(owned.capacity(), capacity);
            assert_eq!(owned[0].coords.as_ptr(), first_coords);
            assert_eq!(owned.len(), plain.len());
            for (got, reference) in owned.iter().zip(&plain) {
                assert_eq!(got.coords, reference.coords);
                assert_eq!(got.energy.to_bits(), reference.energy.to_bits());
                assert_eq!(got.tie_break_key(), reference.tie_break_key());
            }
            let supported = cluster_top_k_with_support(&candidates, &cfg, threshold).unwrap();
            assert_eq!(plain[0].coords, candidates[2].coords);
            assert_eq!(supported[0].0.coords, candidates[2].coords);
            assert_eq!(plain[0].energy.to_bits(), 0.0_f64.to_bits());
            assert_eq!(
                supported
                    .iter()
                    .map(|(c, n)| (c.chain, *n))
                    .collect::<Vec<_>>(),
                expected
            );
            assert_eq!(
                plain.iter().map(|c| c.chain).collect::<Vec<_>>(),
                expected.iter().map(|(chain, _)| *chain).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn direct_bounds_start_at_seventeenth_representative() {
        let candidates: Vec<_> = (0..20)
            .map(|id| DummyCandidate {
                id,
                chain: id as usize,
                prop: 0,
                energy: id as f64,
                coords: vec![Vec3::new(
                    match id {
                        17 => 32.5, // Too close to the first bounded representative.
                        19 => 36.5, // Too close to the second bounded representative.
                        _ => 2.0 * id as f64,
                    },
                    0.,
                    0.,
                )],
            })
            .collect();
        let cfg = ClusteringConfig {
            max_modes: 20,
            rmsd_cutoff: 2.,
            energy_window: None,
            metric: RmsdMetric::DirectAtomOrder,
        };
        let reps = cluster_top_k(&candidates, &cfg).unwrap();
        assert_eq!(
            reps.iter().map(|c| c.id).collect::<Vec<_>>(),
            (0..=16).chain([18]).collect::<Vec<_>>()
        );
        let counted = cluster_top_k_with_support(&candidates, &cfg, 2.).unwrap();
        assert_eq!(counted.len(), 18);
        assert_eq!(counted[16].1, 2);
        assert_eq!(counted[17].1, 2);
    }

    #[test]
    fn cluster_predicate_matches_full_rmsd_at_strict_boundaries_and_extremes() {
        let coords = |x: f64, y: f64| vec![Vec3::new(x, 0.0, 0.0), Vec3::new(y, 0.0, 0.0)];
        let sym = RmsdMetric::SymmetryAware(AutomorphismGroup {
            atom_count: 2,
            permutations: vec![vec![0, 1], vec![1, 0]],
            exact: true,
        });
        for metric in [RmsdMetric::DirectAtomOrder, sym] {
            for (a, b) in [
                (coords(0.0, 0.0), coords(2.0, 2.0)),        // exactly at cutoff
                (coords(0.0, 4.0), coords(4.0, 0.0)),        // only second permutation matches
                (coords(0.0, 0.0), coords(1e-200, -1e-200)), // squared underflow
                (coords(0.0, 0.0), coords(1e-160, -1e-160)), // subnormal squared sum
                (coords(1e101, 2e101), coords(1e101, 2e101)), // large but finite
                (coords(1e308, -1e308), coords(1e308, -1e308)), // later permutation overflows
                (coords(0.0, 0.0), coords(1e308, 0.0)),      // direct pair overflows
            ] {
                let reference = compute_rmsd(&a, &b, &metric).map(|r| r.rmsd_angstrom);
                let rmsd = reference.clone().unwrap_or(0.0);
                let pairs = [a, b]
                    .into_iter()
                    .enumerate()
                    .map(|(id, coords)| DummyCandidate {
                        id: id as u64,
                        chain: 0,
                        prop: id,
                        energy: id as f64,
                        coords,
                    })
                    .collect::<Vec<_>>();
                for cutoff in [
                    0.0,
                    f64::from_bits(rmsd.to_bits().saturating_sub(1)),
                    rmsd,
                    f64::from_bits(rmsd.to_bits() + 1),
                    f64::MAX,
                ] {
                    let cfg = ClusteringConfig {
                        max_modes: 2,
                        rmsd_cutoff: cutoff,
                        energy_window: None,
                        metric: metric.clone(),
                    };
                    let expected =
                        reference
                            .clone()
                            .map(|r| if r < cutoff { vec![0] } else { vec![0, 1] });
                    assert_eq!(
                        cluster_top_k(&pairs, &cfg)
                            .map(|m| m.iter().map(|x| x.id).collect::<Vec<_>>()),
                        expected
                    );
                }
            }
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
    fn symmetry_length_mismatch_reports_the_first_mismatching_length() {
        let group = AutomorphismGroup::identity(2).unwrap();
        let validated = group.to_validated().unwrap();
        let metric = RmsdMetric::SymmetryAware(group);
        let coords = [Vec3::ZERO; 3];
        for (a_len, b_len, actual) in [(3, 2, 3), (2, 3, 3), (3, 1, 3), (1, 3, 1)] {
            let (a, b) = (&coords[..a_len], &coords[..b_len]);
            let error = RmsdError::LengthMismatch {
                expected: 2,
                actual,
            };
            assert_eq!(compute_rmsd(a, b, &metric).unwrap_err(), error);
            assert_eq!(rmsd_is_below(a, b, &metric, 1.0).unwrap_err(), error);
            assert_eq!(validated.rmsd(a, b).unwrap_err(), error);
            assert_eq!(validated.rmsd_below(a, b, 1.0).unwrap_err(), error);
            assert_eq!(validated.is_below(a, b, 1.0).unwrap_err(), error);
        }
    }

    #[test]
    fn enumeration_is_exact_when_the_cap_equals_the_group_size() {
        let label = |element_key| GraphNodeLabel {
            element_key,
            formal_charge: None,
            isotope: None,
            aromatic: false,
            xs_type_id: None,
        };
        // A distinct center with three identical leaves: 3! automorphisms.
        let labels = [label(7), label(6), label(6), label(6)];
        let bonds = [(0, 1, 1), (0, 2, 1), (0, 3, 1)];
        let full = AutomorphismGroup::compute(&labels, &bonds, usize::MAX).unwrap();
        assert!(full.exact);
        assert_eq!(full.permutations.len(), 6);
        for (cap, exact) in [(5, false), (6, true), (7, true)] {
            let group = AutomorphismGroup::compute(&labels, &bonds, cap).unwrap();
            assert_eq!(group.exact, exact, "cap {cap}");
            assert_eq!(group.permutations, full.permutations[..cap.min(6)]);
        }
        let (stereo, status) =
            AutomorphismGroup::compute_stereo(&labels, &bonds, &StereoConstraints::default(), 6)
                .unwrap();
        assert_eq!(status, RmsdSymmetryStatus::Exact { count: 6 });
        assert_eq!(
            AutomorphismGroup::compute(&labels, &bonds, 6).unwrap(),
            stereo
        );
    }

    #[test]
    fn prefiltered_order_matches_sort_then_window_and_validates_discarded_rows() {
        let mut rows: Vec<_> = (0..1024)
            .map(|i| DummyCandidate {
                id: (i % 11) as u64,
                chain: i % 4,
                prop: i % 3,
                energy: [3.0, 3.0_f64.next_up(), -0.0, 0.0, f64::MAX][i % 5],
                coords: vec![Vec3::new(i as f64, 0., 0.)],
            })
            .collect();
        for window in [None, Some(0.), Some(3.), Some(f64::MAX)] {
            let cfg = ClusteringConfig {
                energy_window: window,
                ..Default::default()
            };
            let mut reference: Vec<_> = rows.iter().collect();
            reference.sort_by(|a, b| {
                a.energy
                    .partial_cmp(&b.energy)
                    .unwrap()
                    .then_with(|| a.tie_break_key().cmp(&b.tie_break_key()))
            });
            if let Some(w) = window {
                let limit = reference[0].energy + w;
                reference.retain(|r| r.energy <= limit);
            }
            let ordered = ordered_for_clustering(&rows, &cfg).unwrap();
            assert_eq!(ordered.len(), reference.len());
            assert!(ordered
                .into_iter()
                .zip(reference)
                .all(|(a, b)| std::ptr::eq(a, b)));
        }
        rows[4].coords[0].x = f64::NAN;
        assert!(matches!(
            ordered_for_clustering(&rows, &ClusteringConfig::default()),
            Err(RmsdError::NonFiniteCoordinates)
        ));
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
        let mut boundary = cfg;
        boundary.rmsd_cutoff = 1.0;
        boundary.energy_window = Some(0.5);
        let ids = |cfg: &ClusteringConfig| {
            cluster_top_k(&candidates, cfg)
                .unwrap()
                .iter()
                .map(|c| c.id)
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&boundary), [1, 2]);
        boundary.energy_window = Some(0.0);
        assert_eq!(ids(&boundary), [1]);
    }

    #[test]
    fn three_angstrom_refinement_shortlist_skips_nearby_rank_and_fills_top_k() {
        // Independent deterministic pose pool: sorted rank 3 is close to
        // rank 2 but distinct at the 2 A search cutoff. Rank 4 is exactly 3 A
        // from rank 2 and must fill the third refinement slot.
        let make = |id, x, y, energy| DummyCandidate {
            id,
            chain: 0,
            prop: id as usize,
            energy,
            coords: vec![Vec3::new(x, y, 0.0)],
        };
        let candidates = vec![
            make(4, 4.0, -3.0, -5.0),
            make(2, 4.0, 0.0, -7.0),
            make(3, 4.0, 2.5, -6.0),
            make(1, 0.0, 0.0, -8.0),
        ];
        let search = cluster_top_k(
            &candidates,
            &ClusteringConfig {
                rmsd_cutoff: 2.0,
                max_modes: 8,
                ..ClusteringConfig::default()
            },
        )
        .unwrap();
        assert_eq!(
            search.iter().map(|p| p.id).collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
        let shortlist = cluster_top_k(
            &search,
            &ClusteringConfig {
                rmsd_cutoff: 3.0,
                max_modes: 3,
                ..ClusteringConfig::default()
            },
        )
        .unwrap();
        assert_eq!(
            shortlist.iter().map(|p| p.id).collect::<Vec<_>>(),
            vec![1, 2, 4]
        );
    }

    #[test]
    fn geometry_validation_rejects_bad_reference_even_without_bonds() {
        let coords = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.5, 0.0, 0.0)];
        let config = GeometryCheckConfig::default();
        assert_eq!(
            validate_pose_geometry(None, &coords, Some(&coords[..1]), &[], None, &config),
            Err(RmsdError::LengthMismatch {
                expected: 2,
                actual: 1,
            })
        );
        let bad_reference = [coords[0], Vec3::new(f64::NAN, 0.0, 0.0)];
        for bonds in [&[][..], &[(0, 1)][..]] {
            assert_eq!(
                validate_pose_geometry(None, &coords, Some(&bad_reference), bonds, None, &config),
                Err(RmsdError::NonFiniteCoordinates)
            );
        }
        let report =
            validate_pose_geometry(None, &coords, Some(&coords), &[], None, &config).unwrap();
        assert!(report.valid);
    }

    #[test]
    fn geometry_validation_rejects_non_finite_derived_distances() {
        let negative = Vec3::new(-f64::MAX, 0.0, 0.0);
        let positive = Vec3::new(f64::MAX, 0.0, 0.0);
        let coords = [negative, positive];
        let normal = [Vec3::ZERO, Vec3::new(1.5, 0.0, 0.0)];
        let config = GeometryCheckConfig::default();
        let pairs = [(&coords, &coords), (&normal, &coords), (&coords, &normal)];
        for (pose, reference) in pairs {
            assert_eq!(
                validate_pose_geometry(None, pose, Some(reference), &[(0, 1)], None, &config),
                Err(RmsdError::InvalidInput(
                    "non-finite bond distance in pose geometry"
                ))
            );
        }
        assert_eq!(
            validate_pose_geometry(None, &coords, None, &[], None, &config),
            Err(RmsdError::InvalidInput(
                "non-finite atom-pair distance in pose geometry"
            ))
        );
    }

    #[test]
    fn geometry_validation_rejects_overflowing_box_bounds_and_violation() {
        let config = GeometryCheckConfig::default();
        let origin = Vec3::new(0.0, 0.0, 0.0);
        // Vec3::norm uses hypot: one large finite component is not enough
        // to overflow a distance. Two near-MAX components are.
        let extreme = Vec3::new(f64::MAX, f64::MAX, 0.0);
        assert_eq!(
            validate_pose_geometry(
                None,
                &[origin],
                None,
                &[],
                Some((extreme, Vec3::new(f64::MAX, 2.0, 2.0))),
                &config,
            ),
            Err(RmsdError::InvalidInput("search box bounds must be finite"))
        );
        assert_eq!(
            validate_pose_geometry(
                None,
                &[extreme],
                None,
                &[],
                Some((origin, Vec3::new(2.0, 2.0, 2.0))),
                &config,
            ),
            Err(RmsdError::InvalidInput(
                "non-finite search box violation in pose geometry"
            ))
        );
    }

    #[test]
    fn geometry_validation_preserves_non_finite_pose_diagnostics() {
        let reference = [Vec3::new(0.0, 0.0, 0.0)];
        let coords = [Vec3::new(f64::NAN, 0.0, 0.0)];
        let report = validate_pose_geometry(
            None,
            &coords,
            Some(&reference),
            &[],
            None,
            &GeometryCheckConfig::default(),
        )
        .unwrap();
        assert!(!report.valid);
        assert!(!report.all_finite);
        assert_eq!(
            report.violations,
            vec![GeometryViolation::NonFiniteCoordinate { atom_index: 0 }]
        );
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

    struct Lcg(u64);
    impl Lcg {
        fn unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn coords(&mut self, n: usize, spread: f64) -> Vec<Vec3> {
            (0..n)
                .map(|_| {
                    Vec3::new(
                        self.unit() * spread,
                        self.unit() * spread,
                        self.unit() * spread,
                    )
                })
                .collect()
        }
    }

    /// Cyclic shifts plus the identity: a valid, non-trivial permutation set.
    fn shifts(n: usize) -> Vec<Vec<usize>> {
        (0..n)
            .map(|k| (0..n).map(|i| (i + k) % n).collect())
            .collect()
    }

    #[test]
    fn pruned_automorphism_rmsd_matches_the_full_minimum_exactly() {
        let mut rng = Lcg(21);
        for case in 0..400 {
            let n = 2 + case % 9;
            let a = rng.coords(n, 6.0);
            let perms = shifts(n);
            // Half the cases are perturbed copies so the minimum is small.
            let b: Vec<Vec3> = if case % 2 == 0 {
                rng.coords(n, 6.0)
            } else {
                perms[case % n]
                    .iter()
                    .map(|&m| a[m] + Vec3::new(0.05, -0.04, 0.03) * rng.unit())
                    .collect()
            };
            let full = automorphism_rmsd(&a, &b, &perms).unwrap();
            for threshold in [
                0.0,
                full * 0.5,
                full,
                f64::from_bits(full.to_bits() + 1),
                full * 2.0,
                1e9,
            ] {
                let pruned = automorphism_rmsd_below(&a, &b, &perms, threshold).unwrap();
                if full < threshold {
                    assert_eq!(
                        pruned.map(f64::to_bits),
                        Some(full.to_bits()),
                        "case {case}"
                    );
                } else {
                    assert_eq!(pruned, None, "case {case} threshold {threshold}");
                }
            }
        }
    }

    #[test]
    fn pruned_rmsd_keeps_validation_and_boundary_semantics() {
        let a = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)];
        let b = a.clone();
        let ok = vec![vec![0, 1]];
        assert_eq!(
            automorphism_rmsd_below(&a, &b, &ok, 1e-12).unwrap(),
            Some(0.0)
        );
        // Strictly below: a zero threshold never matches.
        assert_eq!(automorphism_rmsd_below(&a, &b, &ok, 0.0).unwrap(), None);
        // An invalid permutation is rejected even after a perfect match.
        let bad = vec![vec![0, 1], vec![0, 0]];
        assert!(automorphism_rmsd_below(&a, &b, &bad, 1.0).is_err());
        assert!(automorphism_rmsd(&a, &b, &bad).is_err());
        assert!(automorphism_rmsd_below(&a, &b, &[], 1.0).is_err());
        assert!(automorphism_rmsd_below(&a, &b, &ok, f64::NAN).is_err());
        let short = vec![vec![0]];
        assert!(automorphism_rmsd_below(&a, &b, &short, 1.0).is_err());
    }

    #[test]
    fn symmetry_clustering_with_early_exit_matches_the_unpruned_greedy_result() {
        let mut rng = Lcg(77);
        let n = 8;
        let group = AutomorphismGroup {
            atom_count: n,
            permutations: shifts(n),
            exact: true,
        };
        let candidates: Vec<DummyCandidate> = (0..60)
            .map(|id| {
                let coords: Vec<Vec3> = if id % 3 == 0 {
                    rng.coords(n, 5.0)
                } else {
                    // Rotated-order copies of earlier shapes create symmetry duplicates.
                    let base = rng.coords(n, 5.0);
                    let shift = id as usize % n;
                    (0..n)
                        .map(|i| base[(i + shift) % n] + Vec3::new(0.2, 0.1, 0.0) * rng.unit())
                        .collect()
                };
                DummyCandidate {
                    id,
                    chain: 0,
                    prop: id as usize,
                    energy: -(id as f64) * 0.01 - rng.unit(),
                    coords,
                }
            })
            .collect();
        for cutoff in [0.5, 2.0, 3.0, 5.0] {
            let config = ClusteringConfig {
                rmsd_cutoff: cutoff,
                max_modes: 20,
                energy_window: None,
                metric: RmsdMetric::SymmetryAware(group.clone()),
            };
            let pruned = cluster_top_k(&candidates, &config).unwrap();
            // Reference: the same greedy loop with the full minimum RMSD.
            let mut ordered: Vec<&DummyCandidate> = candidates.iter().collect();
            ordered.sort_by(|x, y| {
                canonical_f64(x.energy)
                    .total_cmp(&canonical_f64(y.energy))
                    .then_with(|| x.tie_break_key().cmp(&y.tie_break_key()))
            });
            let mut reference: Vec<&DummyCandidate> = Vec::new();
            for c in ordered {
                let distinct = reference.iter().all(|k| {
                    automorphism_rmsd(&c.coords, &k.coords, &group.permutations).unwrap() >= cutoff
                });
                if distinct {
                    reference.push(c);
                    if reference.len() == config.max_modes {
                        break;
                    }
                }
            }
            let ids = |v: Vec<u64>| v;
            assert_eq!(
                ids(pruned.iter().map(|c| c.id).collect()),
                ids(reference.iter().map(|c| c.id).collect()),
                "cutoff {cutoff}"
            );
        }
    }

    #[test]
    fn extreme_coordinates_keep_the_unpruned_error_behavior() {
        let a = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)];
        let b = vec![Vec3::new(1.5e154, 0.0, 0.0), Vec3::new(-1.5e154, 0.0, 0.0)];
        let perms = vec![vec![0, 1], vec![1, 0]];
        let full = automorphism_rmsd(&a, &b, &perms);
        let pruned = automorphism_rmsd_below(&a, &b, &perms, 1.0);
        assert_eq!(full.is_err(), pruned.is_err());
        if let (Ok(f), Ok(p)) = (full, pruned) {
            assert_eq!(p.is_some(), f < 1.0);
        }
        // A single huge atom against its mirror image: the squared deviation
        // overflows, so the pruned API must report what the full one reports.
        let (p, q) = (
            vec![Vec3::new(1e200, 0.0, 0.0)],
            vec![Vec3::new(-1e200, 0.0, 0.0)],
        );
        let identity = vec![vec![0]];
        assert_eq!(
            automorphism_rmsd(&p, &q, &identity).is_err(),
            automorphism_rmsd_below(&p, &q, &identity, 2.0).is_err()
        );
        let same = automorphism_rmsd_below(&p, &p, &identity, 2.0).unwrap();
        assert_eq!(same, Some(0.0));
        let huge = vec![Vec3::new(1e200, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0)];
        assert_eq!(
            automorphism_rmsd(&a, &huge, &perms).is_err(),
            automorphism_rmsd_below(&a, &huge, &perms, 1.0).is_err()
        );
    }

    /// Naive unoptimized reference corresponding to pre-O2 full permutation scan
    /// without centroid lower-bound rejection, sqrt-free shortcut, or early exit.
    fn oracle_automorphism_rmsd_unoptimized(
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

    fn oracle_automorphism_rmsd_below_unoptimized(
        a: &[Vec3],
        b: &[Vec3],
        permutations: &[Vec<usize>],
        threshold: f64,
    ) -> Result<Option<f64>, RmsdError> {
        if permutations.is_empty() {
            return Err(RmsdError::EmptyAutomorphisms);
        }
        if threshold.is_nan() {
            return Err(RmsdError::InvalidInput("RMSD threshold must not be NaN"));
        }
        let full = oracle_automorphism_rmsd_unoptimized(a, b, permutations)?;
        Ok((full < threshold).then_some(full))
    }

    /// Generate direct-product symmetry permutations (e.g. multiple phenyl/t-butyl rotors).
    fn multi_rotor_perms(group_sizes: &[usize]) -> (usize, Vec<Vec<usize>>) {
        let n: usize = group_sizes.iter().sum();
        let mut perms = vec![(0..n).collect::<Vec<usize>>()];
        let mut offset = 0usize;
        for &g in group_sizes {
            let mut next = Vec::with_capacity(perms.len() * g);
            for p in &perms {
                for shift in 0..g {
                    let mut q = p.clone();
                    for i in 0..g {
                        q[offset + i] = offset + ((i + shift) % g);
                    }
                    next.push(q);
                }
            }
            perms = next;
            offset += g;
        }
        (n, perms)
    }

    #[test]
    fn optimized_rmsd_matches_unoptimized_oracle_on_random_symmetric_and_edge_cases() {
        let mut rng = Lcg(0x005e_ed02);
        // 1. Symmetric multi-rotor ligands, threshold ties, sub-ULP boundaries, and pocket offsets.
        for case in 0..600 {
            let rotor_spec: &[usize] = match case % 5 {
                0 => &[1, 2, 2],
                1 => &[3, 2, 2],
                2 => &[6, 2],
                3 => &[2, 2, 2, 2],
                _ => &[1, 4, 2],
            };
            let (n, perms) = multi_rotor_perms(rotor_spec);
            let pocket_offset = if case % 4 == 0 {
                Vec3::new(500.0, -300.0, 200.0)
            } else if case % 4 == 1 {
                Vec3::new(1e5, -2e5, 3e5)
            } else {
                Vec3::ZERO
            };
            let a_local = rng.coords(n, 4.0);
            let a: Vec<Vec3> = a_local.iter().map(|&v| v + pocket_offset).collect();
            let chosen = &perms[(case * 17) % perms.len()];
            let b: Vec<Vec3> = match case % 6 {
                // Pure translation right near 2.0 A to stress centroid tie boundary!
                0 => {
                    let shift = Vec3::new(
                        2.0 / 3.0_f64.sqrt(),
                        2.0 / 3.0_f64.sqrt(),
                        2.0 / 3.0_f64.sqrt(),
                    );
                    a.iter()
                        .enumerate()
                        .map(|(i, _)| a[chosen[i]] + shift)
                        .collect()
                }
                // Small internal noise + symmetry perm.
                1 | 2 => a_local
                    .iter()
                    .enumerate()
                    .map(|(i, _)| {
                        a[chosen[i]]
                            + Vec3::new(rng.unit() - 0.5, rng.unit() - 0.5, rng.unit() - 0.5) * 1.2
                    })
                    .collect(),
                // Coincident atoms!
                3 => vec![a[0]; n],
                // Far-apart poses triggering centroid fast-reject.
                4 => a.iter().map(|&v| v + Vec3::new(5.5, -2.1, 1.3)).collect(),
                // Random poses.
                _ => rng
                    .coords(n, 5.0)
                    .into_iter()
                    .map(|v| v + pocket_offset)
                    .collect(),
            };

            let oracle_full = oracle_automorphism_rmsd_unoptimized(&a, &b, &perms).unwrap();
            let fast_full = automorphism_rmsd(&a, &b, &perms).unwrap();
            assert_eq!(
                fast_full.to_bits(),
                oracle_full.to_bits(),
                "full rmsd mismatch case {case}"
            );

            let group = AutomorphismGroup {
                atom_count: n,
                permutations: perms.clone(),
                exact: true,
            };
            let validated = ValidatedAutomorphismGroup::new(&group).unwrap();
            assert_eq!(
                validated.rmsd(&a, &b).unwrap().to_bits(),
                oracle_full.to_bits(),
                "validated full rmsd mismatch case {case}"
            );

            let full_bits = oracle_full.to_bits();
            let mut thresholds = vec![
                -1.0,
                -0.0,
                0.0,
                f64::MIN_POSITIVE,
                oracle_full * 0.5,
                oracle_full,
                f64::from_bits(full_bits.saturating_add(1)),
                f64::from_bits(full_bits.saturating_add(2)),
                oracle_full * 1.5,
                2.0,
                f64::INFINITY,
            ];
            if full_bits > 0 {
                thresholds.push(f64::from_bits(full_bits - 1));
                thresholds.push(f64::from_bits(full_bits.saturating_sub(2)));
            }
            for th in thresholds {
                let oracle_below =
                    oracle_automorphism_rmsd_below_unoptimized(&a, &b, &perms, th).unwrap();
                let fast_below = automorphism_rmsd_below(&a, &b, &perms, th).unwrap();
                let val_below = validated.rmsd_below(&a, &b, th).unwrap();
                assert_eq!(
                    fast_below.map(f64::to_bits),
                    oracle_below.map(f64::to_bits),
                    "below mismatch case {case} th={th:e}"
                );
                assert_eq!(
                    val_below.map(f64::to_bits),
                    oracle_below.map(f64::to_bits),
                    "validated below mismatch case {case} th={th:e}"
                );
                assert_eq!(
                    validated.is_below(&a, &b, th).unwrap(),
                    oracle_below.is_some(),
                    "is_below mismatch case {case} th={th:e}"
                );
            }
        }

        // 2. Large ligand > 256 atoms (heap-bitset fallback path) + coincident atoms + non-finite/NaN rejections.
        let big_n = 265;
        let big_perms = vec![
            (0..big_n).collect::<Vec<_>>(),
            (0..big_n).map(|i| (i + 1) % big_n).collect(),
        ];
        let big_a = rng.coords(big_n, 4.0);
        let big_b: Vec<Vec3> = big_a
            .iter()
            .map(|&v| v + Vec3::new(0.05, 0.0, 0.0))
            .collect();
        let big_oracle = oracle_automorphism_rmsd_unoptimized(&big_a, &big_b, &big_perms).unwrap();
        assert_eq!(
            automorphism_rmsd(&big_a, &big_b, &big_perms)
                .unwrap()
                .to_bits(),
            big_oracle.to_bits()
        );
        assert_eq!(
            automorphism_rmsd_below(&big_a, &big_b, &big_perms, big_oracle).unwrap(),
            None
        );
        assert_eq!(
            automorphism_rmsd_below(
                &big_a,
                &big_b,
                &big_perms,
                f64::from_bits(big_oracle.to_bits() + 1)
            )
            .unwrap()
            .map(f64::to_bits),
            Some(big_oracle.to_bits())
        );

        let same_pts = vec![Vec3::new(1.0, 2.0, 3.0); 4];
        let shifted_same = vec![Vec3::new(3.0, 2.0, 3.0); 4];
        let small_perms = vec![vec![0, 1, 2, 3], vec![3, 2, 1, 0]];
        assert_eq!(
            automorphism_rmsd_below(&same_pts, &shifted_same, &small_perms, 2.0).unwrap(),
            oracle_automorphism_rmsd_below_unoptimized(&same_pts, &shifted_same, &small_perms, 2.0)
                .unwrap()
        );
        assert_eq!(
            automorphism_rmsd_below(
                &same_pts,
                &shifted_same,
                &small_perms,
                f64::from_bits(2.0_f64.to_bits() + 1)
            )
            .unwrap()
            .map(f64::to_bits),
            oracle_automorphism_rmsd_below_unoptimized(
                &same_pts,
                &shifted_same,
                &small_perms,
                f64::from_bits(2.0_f64.to_bits() + 1)
            )
            .unwrap()
            .map(f64::to_bits)
        );

        let mut nan_coords = same_pts.clone();
        nan_coords[2].y = f64::NAN;
        assert_eq!(
            automorphism_rmsd_below(&nan_coords, &shifted_same, &small_perms, 10.0),
            oracle_automorphism_rmsd_below_unoptimized(
                &nan_coords,
                &shifted_same,
                &small_perms,
                10.0
            )
        );
        let mut inf_coords = same_pts.clone();
        inf_coords[1].z = f64::INFINITY;
        assert_eq!(
            automorphism_rmsd_below(&same_pts, &inf_coords, &small_perms, 10.0),
            oracle_automorphism_rmsd_below_unoptimized(&same_pts, &inf_coords, &small_perms, 10.0)
        );
        // Subnormal exactness check for exact_threshold_sq_cutoff.
        let tiny_a = vec![Vec3::ZERO, Vec3::ZERO];
        let tiny_b = vec![Vec3::new(f64::from_bits(10), 0.0, 0.0), Vec3::ZERO];
        let tiny_p = vec![vec![0, 1], vec![1, 0]];
        let tiny_full = oracle_automorphism_rmsd_unoptimized(&tiny_a, &tiny_b, &tiny_p).unwrap();
        for bits in [
            tiny_full.to_bits().saturating_sub(1),
            tiny_full.to_bits(),
            tiny_full.to_bits() + 1,
        ] {
            let th = f64::from_bits(bits);
            assert_eq!(
                automorphism_rmsd_below(&tiny_a, &tiny_b, &tiny_p, th)
                    .unwrap()
                    .map(f64::to_bits),
                oracle_automorphism_rmsd_below_unoptimized(&tiny_a, &tiny_b, &tiny_p, th)
                    .unwrap()
                    .map(f64::to_bits)
            );
        }
        // Invalid group rejected by ValidatedAutomorphismGroup::new and cluster_top_k.
        let invalid_group = AutomorphismGroup {
            atom_count: 2,
            permutations: vec![vec![0, 1], vec![0, 0]],
            exact: true,
        };
        assert!(ValidatedAutomorphismGroup::new(&invalid_group).is_err());

        // High-symmetry cluster_top_k parity against unoptimized oracle.
        let (sym_n, sym_perms) = multi_rotor_perms(&[3, 2, 2, 2]);
        let sym_group = AutomorphismGroup {
            atom_count: sym_n,
            permutations: sym_perms.clone(),
            exact: true,
        };
        let cands: Vec<DummyCandidate> = (0..120)
            .map(|id| {
                let pocket = if id % 4 == 0 {
                    Vec3::new(12.0, -4.0, 2.0)
                } else {
                    Vec3::ZERO
                };
                let perm = &sym_perms[(id as usize) % sym_perms.len()];
                let base = rng.coords(sym_n, 4.0);
                let coords = (0..sym_n)
                    .map(|i| base[perm[i]] + pocket + Vec3::new(0.15, -0.1, 0.05) * rng.unit())
                    .collect();
                DummyCandidate {
                    id,
                    chain: (id as usize) % 4,
                    prop: id as usize,
                    energy: -5.0 - 0.1 * (id as f64) - 0.5 * rng.unit(),
                    coords,
                }
            })
            .collect();
        let cfg = ClusteringConfig {
            rmsd_cutoff: 2.0,
            max_modes: 16,
            energy_window: None,
            metric: RmsdMetric::SymmetryAware(sym_group),
        };
        let got = cluster_top_k(&cands, &cfg).unwrap();
        let ordered = ordered_for_clustering(&cands, &cfg).unwrap();
        let mut oracle_kept: Vec<DummyCandidate> = Vec::new();
        for c in ordered {
            let distinct = oracle_kept.iter().all(|k| {
                oracle_automorphism_rmsd_below_unoptimized(
                    &c.coords,
                    &k.coords,
                    &sym_perms,
                    cfg.rmsd_cutoff,
                )
                .unwrap()
                .is_none()
            });
            if distinct {
                oracle_kept.push(c.clone());
                if oracle_kept.len() == cfg.max_modes {
                    break;
                }
            }
        }
        assert_eq!(
            got.iter().map(|c| c.id).collect::<Vec<_>>(),
            oracle_kept.iter().map(|c| c.id).collect::<Vec<_>>()
        );

        // Edge transitions flagged during audit: n=64/65/256/257 bitset boundaries,
        // binary-search cutoff fallback when threshold^2 * count overflows, sum_bound >= 1e150,
        // and max_modes == 1 invalid-group preservation.
        for edge_n in [64usize, 65, 256, 257] {
            let ea = vec![Vec3::ZERO; edge_n];
            let eb = vec![Vec3::new(0.1, 0.0, 0.0); edge_n];
            let mut dup = (0..edge_n).collect::<Vec<_>>();
            dup[edge_n - 1] = 0;
            let mut oob = (0..edge_n).collect::<Vec<_>>();
            oob[edge_n - 1] = edge_n;
            assert!(automorphism_rmsd_below(&ea, &eb, &[dup.clone()], 1.0).is_err());
            assert!(automorphism_rmsd_below(&ea, &eb, &[oob.clone()], 1.0).is_err());
            assert!(automorphism_rmsd(&ea, &eb, &[dup]).is_err());
            assert!(automorphism_rmsd(&ea, &eb, &[oob]).is_err());
        }
        // threshold^2 * count overflows (> f64::MAX) while bound < 1e300 exercises binary search.
        let a_huge_th = vec![Vec3::ZERO, Vec3::ZERO];
        let b_huge_th = vec![Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO];
        let p2 = vec![vec![0, 1], vec![1, 0]];
        let huge_th = 1e200_f64;
        assert_eq!(
            automorphism_rmsd_below(&a_huge_th, &b_huge_th, &p2, huge_th)
                .unwrap()
                .map(f64::to_bits),
            oracle_automorphism_rmsd_below_unoptimized(&a_huge_th, &b_huge_th, &p2, huge_th)
                .unwrap()
                .map(f64::to_bits)
        );
        // sum_bound = 2*count*magnitude >= 1e150 fails centroid open cleanly while keeping exact result.
        let a_big = vec![Vec3::new(1e148, 0.0, 0.0); 20];
        let b_big = vec![Vec3::new(-1e148, 0.0, 0.0); 20];
        let id20 = vec![(0..20).collect::<Vec<_>>()];
        assert_eq!(
            automorphism_rmsd_below(&a_big, &b_big, &id20, 1.0).unwrap(),
            oracle_automorphism_rmsd_below_unoptimized(&a_big, &b_big, &id20, 1.0).unwrap()
        );
        // max_modes == 1 with ordered.len() > 1 preserves legacy skip without touching group.
        let single_cfg = ClusteringConfig {
            rmsd_cutoff: 2.0,
            max_modes: 1,
            energy_window: None,
            metric: RmsdMetric::SymmetryAware(invalid_group),
        };
        let two_cands = &cands[..2];
        assert_eq!(cluster_top_k(two_cands, &single_cfg).unwrap().len(), 1);
    }

    #[test]
    #[ignore = "timing benchmark run explicitly in --release"]
    fn bench_o2_automorphism_pruning_before_vs_after() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut rng = Lcg(0x0202_0202);
        // 15 heavy atoms, 96 distinct automorphisms (no duplicate permutations).
        let (n, perms_ext) = multi_rotor_perms(&[1, 6, 2, 2, 2, 2]);
        let a_ref = rng.coords(n, 4.5);
        // 160 candidates: 80% separated > 2.0 A, 20% near-duplicates.
        let candidates: Vec<DummyCandidate> = (0..160)
            .map(|id| {
                let offset = if id % 5 == 0 {
                    Vec3::ZERO
                } else {
                    Vec3::new((id as f64 % 7.0) * 1.6, -2.5, 1.8)
                };
                let p = &perms_ext[(id as usize) % perms_ext.len()];
                let coords = (0..n)
                    .map(|i| a_ref[p[i]] + offset + Vec3::new(0.2, 0.1, -0.1) * rng.unit())
                    .collect();
                DummyCandidate {
                    id,
                    chain: 0,
                    prop: id as usize,
                    energy: -10.0 + 0.05 * (id as f64),
                    coords,
                }
            })
            .collect();
        let group = AutomorphismGroup {
            atom_count: n,
            permutations: perms_ext.clone(),
            exact: true,
        };
        let cfg = ClusteringConfig {
            rmsd_cutoff: 2.0,
            max_modes: 12,
            energy_window: None,
            metric: RmsdMetric::SymmetryAware(group.clone()),
        };

        let iters = 200;
        let t0 = Instant::now();
        let mut oracle_count = 0usize;
        for _ in 0..iters {
            let ordered = ordered_for_clustering(&candidates, &cfg).unwrap();
            let mut kept: Vec<&DummyCandidate> = Vec::new();
            for c in ordered {
                let distinct = kept.iter().all(|k| {
                    oracle_automorphism_rmsd_below_unoptimized(
                        &c.coords,
                        &k.coords,
                        &perms_ext,
                        cfg.rmsd_cutoff,
                    )
                    .unwrap()
                    .is_none()
                });
                if distinct {
                    kept.push(c);
                    if kept.len() == cfg.max_modes {
                        break;
                    }
                }
            }
            oracle_count += black_box(kept.len());
        }
        let oracle_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut fast_count = 0usize;
        for _ in 0..iters {
            let kept = cluster_top_k(&candidates, &cfg).unwrap();
            fast_count += black_box(kept.len());
        }
        let fast_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(oracle_count, fast_count);

        // Also time direct pair threshold queries: unoptimized vs automorphism_rmsd_below vs ValidatedAutomorphismGroup.
        let far_a = &candidates[0].coords;
        let far_b = &candidates[1].coords;
        let near_b: Vec<Vec3> = far_a
            .iter()
            .map(|&v| v + Vec3::new(0.4, 0.0, 0.0))
            .collect();
        let validated = ValidatedAutomorphismGroup::new(&group).unwrap();
        let pair_iters = 5_000;
        let tp0 = Instant::now();
        let mut hits0 = 0usize;
        for i in 0..pair_iters {
            let b = if i % 2 == 0 { far_b } else { &near_b };
            if oracle_automorphism_rmsd_below_unoptimized(far_a, b, &perms_ext, 2.0)
                .unwrap()
                .is_some()
            {
                hits0 += 1;
            }
        }
        let pair_oracle_ms = tp0.elapsed().as_secs_f64() * 1000.0;

        let tp1 = Instant::now();
        let mut hits1 = 0usize;
        for i in 0..pair_iters {
            let b = if i % 2 == 0 { far_b } else { &near_b };
            if automorphism_rmsd_below(far_a, b, &perms_ext, 2.0)
                .unwrap()
                .is_some()
            {
                hits1 += 1;
            }
        }
        let pair_slice_ms = tp1.elapsed().as_secs_f64() * 1000.0;

        let tp2 = Instant::now();
        let mut hits2 = 0usize;
        for i in 0..pair_iters {
            let b = if i % 2 == 0 { far_b } else { &near_b };
            if validated.is_below(far_a, b, 2.0).unwrap() {
                hits2 += 1;
            }
        }
        let pair_val_ms = tp2.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(hits0, hits1);
        assert_eq!(hits0, hits2);

        println!(
            "O2_BENCH cluster_top_k(200x160x64perms): before_oracle={oracle_ms:.2}ms after={fast_ms:.2}ms speedup={:.2}x | pair_below(5000x64perms): before={pair_oracle_ms:.2}ms slice={pair_slice_ms:.2}ms validated={pair_val_ms:.2}ms speedup_validated={:.2}x",
            oracle_ms / fast_ms.max(1e-9),
            pair_oracle_ms / pair_val_ms.max(1e-9)
        );
    }

    #[test]
    fn cluster_top_k_with_support_matches_reps_and_counts_unique_chains() {
        #[derive(Clone, Debug, PartialEq)]
        struct TestCand {
            energy: f64,
            coords: Vec<Vec3>,
            chain: usize,
            prop: usize,
            id: u64,
        }
        impl DiversePoseCandidate for TestCand {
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
        let mk = |energy: f64, x: f64, chain: usize, prop: usize, id: u64| TestCand {
            energy,
            coords: vec![Vec3::new(x, 0.0, 0.0), Vec3::new(x + 1.0, 0.0, 0.0)],
            chain,
            prop,
            id,
        };
        // Cluster A around x=0.0 has 3 distinct chains (0, 1, 2) within 2.0 A, plus a duplicate from chain 0.
        // At fine cutoff 1.25 A, x=1.5 is a separate fine representative, yet both x=0.0 and x=1.5
        // sit within 2.0 A of each other, so x=0.0 sees chains {0, 1, 2} = 3 unique chains.
        // Cluster B around x=10.0 has 1 unique chain (chain 5).
        let candidates = vec![
            mk(-9.0, 0.0, 0, 1, 0),
            mk(-8.8, 0.4, 0, 2, 1),  // duplicate chain 0
            mk(-8.5, 0.5, 1, 1, 2),  // chain 1 within 2.0 A of x=0.0
            mk(-8.0, 1.5, 2, 1, 3),  // chain 2: >= 1.25 A from x=0.0, < 2.0 A from x=0.0
            mk(-7.0, 10.0, 5, 1, 4), // isolated cluster B, chain 5 only
        ];
        let cfg = ClusteringConfig {
            rmsd_cutoff: 1.25,
            max_modes: 10,
            energy_window: Some(5.0),
            metric: RmsdMetric::DirectAtomOrder,
        };
        let plain = cluster_top_k(&candidates, &cfg).unwrap();
        let with_sup = cluster_top_k_with_support(&candidates, &cfg, 2.0).unwrap();
        assert_eq!(plain.len(), with_sup.len());
        assert_eq!(plain.len(), 3);
        for (a, (b, _)) in plain.iter().zip(with_sup.iter()) {
            assert_eq!(a, b);
        }
        // x=0.0 has chains {0, 1, 2} within 2.0 A -> 3 unique chains
        assert_eq!(with_sup[0].1, 3);
        // x=1.5 has chains {0, 1, 2} within 2.0 A -> 3 unique chains
        assert_eq!(with_sup[1].1, 3);
        // x=10.0 has chain {5} only -> 1 unique chain
        assert_eq!(with_sup[2].1, 1);
    }

    #[test]
    fn bounded_clustering_and_support_match_naive_oracle() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_f64 = || -> f64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / ((1_u64 << 53) as f64)
        };
        let n_atoms = 12usize;
        let mut make_cands = |count: usize, chain_mod: usize, chain_offset: usize| {
            (0..count)
                .map(|id| {
                    let cx = (next_f64() - 0.5) * 12.0;
                    let cy = (next_f64() - 0.5) * 12.0;
                    let cz = (next_f64() - 0.5) * 12.0;
                    let scale = if id % 7 == 0 { 1.8 } else { 1.0 };
                    let coords = (0..n_atoms)
                        .map(|a| {
                            Vec3::new(
                                cx + scale * ((a % 3) as f64 - 1.0 + (next_f64() - 0.5) * 0.8),
                                cy + scale * (((a / 3) % 2) as f64 + (next_f64() - 0.5) * 0.8),
                                cz + scale * ((a / 6) as f64 + (next_f64() - 0.5) * 0.8),
                            )
                        })
                        .collect();
                    DummyCandidate {
                        id: id as u64,
                        chain: chain_offset + (id % chain_mod),
                        prop: id / chain_mod,
                        energy: -10.0 + next_f64() * 8.0,
                        coords,
                    }
                })
                .collect::<Vec<_>>()
        };
        let sym = RmsdMetric::SymmetryAware(AutomorphismGroup {
            atom_count: n_atoms,
            permutations: vec![
                (0..n_atoms).collect(),
                {
                    let mut p: Vec<usize> = (0..n_atoms).collect();
                    p.swap(0, 1);
                    p
                },
                {
                    let mut p: Vec<usize> = (0..n_atoms).collect();
                    p.swap(2, 3);
                    p.swap(4, 5);
                    p
                },
            ],
            exact: true,
        });
        let naive_cluster = |cands: &[DummyCandidate], cfg: &ClusteringConfig| {
            let mut order: Vec<&DummyCandidate> = cands.iter().collect();
            order.sort_by(|a, b| {
                canonical_f64(a.energy)
                    .total_cmp(&canonical_f64(b.energy))
                    .then_with(|| a.tie_break_key().cmp(&b.tie_break_key()))
            });
            let mut kept: Vec<DummyCandidate> = Vec::new();
            for c in order {
                let mut distinct = true;
                for k in &kept {
                    let r = compute_rmsd(&c.coords, &k.coords, &cfg.metric)
                        .unwrap()
                        .rmsd_angstrom;
                    if r < cfg.rmsd_cutoff {
                        distinct = false;
                        break;
                    }
                }
                if distinct {
                    kept.push(c.clone());
                    if kept.len() == cfg.max_modes {
                        break;
                    }
                }
            }
            kept
        };
        let naive_support = |cands: &[DummyCandidate],
                             kept: &[DummyCandidate],
                             metric: &RmsdMetric,
                             sup_cut: f64| {
            kept.iter()
                .map(|rep| {
                    let mut chains = BTreeSet::new();
                    chains.insert(rep.chain);
                    for c in cands {
                        if compute_rmsd(&c.coords, &rep.coords, metric)
                            .unwrap()
                            .rmsd_angstrom
                            < sup_cut
                        {
                            chains.insert(c.chain);
                        }
                    }
                    chains.len()
                })
                .collect::<Vec<_>>()
        };

        for (label, cands) in [
            ("dense", make_cands(90, 17, 0)),
            ("sparse", make_cands(40, 11, 70_000)),
        ] {
            let exact_pair = compute_rmsd(
                &cands[0].coords,
                &cands[1].coords,
                &RmsdMetric::DirectAtomOrder,
            )
            .unwrap()
            .rmsd_angstrom;
            for metric in [RmsdMetric::DirectAtomOrder, sym.clone()] {
                for max_modes in [9, 64, 65] {
                    for cutoff in [
                        0.0,
                        2.0,
                        exact_pair,
                        f64::from_bits(exact_pair.to_bits() + 1),
                    ] {
                        let cfg = ClusteringConfig {
                            rmsd_cutoff: cutoff,
                            max_modes,
                            energy_window: None,
                            metric: metric.clone(),
                        };
                        let want = naive_cluster(&cands, &cfg);
                        let got = cluster_top_k(&cands, &cfg).unwrap();
                        assert_eq!(
                            got.iter().map(|c| c.id).collect::<Vec<_>>(),
                            want.iter().map(|c| c.id).collect::<Vec<_>>(),
                            "{label} max_modes={max_modes} cutoff={cutoff}"
                        );
                        let want_sup = naive_support(&cands, &want, &metric, 2.0);
                        let got_sup = cluster_top_k_with_support(&cands, &cfg, 2.0).unwrap();
                        assert_eq!(
                            got_sup.iter().map(|(c, s)| (c.id, *s)).collect::<Vec<_>>(),
                            want.iter()
                                .zip(want_sup)
                                .map(|(c, s)| (c.id, s))
                                .collect::<Vec<_>>(),
                            "{label} support max_modes={max_modes} cutoff={cutoff}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn support_counting_preserves_ids_and_counts_across_chain_mask_tiers_and_edges() {
        let sym = RmsdMetric::SymmetryAware(AutomorphismGroup {
            atom_count: 2,
            permutations: vec![vec![0, 1], vec![1, 0]],
            exact: true,
        });
        let pose = |id: u64, chain: usize, energy: f64, x0: f64, x1: f64| DummyCandidate {
            id,
            chain,
            prop: id as usize,
            energy,
            coords: vec![Vec3::new(x0, 0.0, 0.0), Vec3::new(x1, 0.0, 0.0)],
        };
        let naive_support = |cands: &[DummyCandidate],
                             kept: &[DummyCandidate],
                             metric: &RmsdMetric,
                             sup_cut: f64| {
            kept.iter()
                .map(|rep| {
                    let mut chains = BTreeSet::new();
                    chains.insert(rep.chain);
                    for c in cands {
                        if compute_rmsd(&c.coords, &rep.coords, metric)
                            .unwrap()
                            .rmsd_angstrom
                            < sup_cut
                        {
                            chains.insert(c.chain);
                        }
                    }
                    chains.len()
                })
                .collect::<Vec<_>>()
        };

        // Exercise every seen_mask storage boundary:
        //   0, 63 -> 64-entry stack tier
        //   64 through 65_535 -> dense heap Vec tier
        //   65_536 -> BTreeSet fallback tier
        for max_cid in [0usize, 63, 64, 1023, 1024, 65_535, 65_536] {
            let other_cid = max_cid.saturating_sub(1);
            let cands = vec![
                pose(10, max_cid, -5.0, 0.0, 4.0),
                pose(11, other_cid, -4.5, 4.5, 0.2), // symmetry-near pose 10, direct-far
                pose(12, max_cid, -4.0, 0.3, 4.1),   // duplicate chain of pose 10
                pose(13, 0, -3.0, 10.0, 14.0),       // distinct cluster
            ];
            for metric in [RmsdMetric::DirectAtomOrder, sym.clone()] {
                for (max_modes, rmsd_cutoff) in [(1, 2.0), (9, 2.0), (9, 0.0)] {
                    let cfg = ClusteringConfig {
                        rmsd_cutoff,
                        max_modes,
                        energy_window: None,
                        metric: metric.clone(),
                    };
                    let plain = cluster_top_k(&cands, &cfg).unwrap();
                    let sup = cluster_top_k_with_support(&cands, &cfg, 2.0).unwrap();
                    let want_sup = naive_support(&cands, &plain, &metric, 2.0);
                    let owned = cands.clone();
                    let buffers: Vec<_> = owned.iter().map(|c| (c.id, c.coords.as_ptr())).collect();
                    let (moved, counts) = into_cluster_top_k_with_support(owned, &cfg, 2.).unwrap();
                    assert_eq!(counts, want_sup);
                    assert_eq!(moved.len(), plain.len());
                    for (rep, expected) in moved.iter().zip(&plain) {
                        assert_eq!(rep.id, expected.id);
                        assert!(buffers.contains(&(rep.id, rep.coords.as_ptr())));
                    }
                    assert_eq!(
                        sup.iter().map(|(c, n)| (c.id, *n)).collect::<Vec<_>>(),
                        plain
                            .iter()
                            .zip(want_sup)
                            .map(|(c, n)| (c.id, n))
                            .collect::<Vec<_>>(),
                        "max_cid={max_cid} metric={} max_modes={max_modes} rmsd_cutoff={rmsd_cutoff}",
                        metric.metric_name()
                    );
                }
            }
        }

        // Single-candidate input and non-ordinary (> 1e100) coordinates.
        let single = vec![pose(7, 42, -1.0, 0.0, 1.0)];
        let single_cfg = ClusteringConfig {
            rmsd_cutoff: 2.0,
            max_modes: 9,
            energy_window: None,
            metric: sym.clone(),
        };
        let single_sup = cluster_top_k_with_support(&single, &single_cfg, 2.0).unwrap();
        assert_eq!(single_sup.len(), 1);
        assert_eq!((single_sup[0].0.id, single_sup[0].1), (7, 1));

        let extreme = vec![
            pose(0, 10, -2.0, 1e120, 1e120),
            pose(1, 11, -1.5, 1e120, 1e120),
            pose(2, 12, -1.0, -1e120, -1e120),
        ];
        let ext_cfg = ClusteringConfig {
            rmsd_cutoff: 2.0,
            max_modes: 9,
            energy_window: None,
            metric: RmsdMetric::DirectAtomOrder,
        };
        let ext_plain = cluster_top_k(&extreme, &ext_cfg).unwrap();
        let ext_sup = cluster_top_k_with_support(&extreme, &ext_cfg, 2.0).unwrap();
        assert_eq!(
            ext_sup.iter().map(|(c, n)| (c.id, *n)).collect::<Vec<_>>(),
            vec![(0, 2), (2, 1)]
        );
        assert_eq!(
            ext_plain.iter().map(|c| c.id).collect::<Vec<_>>(),
            vec![0, 2]
        );
    }
}
