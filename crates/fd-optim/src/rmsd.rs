//! Receptor-frame heavy-atom RMSD, optional graph-automorphism symmetry RMSD,
//! energy-sorted Top-K diversity clustering, and pose geometry checks.
//!
//! All RMSD calculations operate directly in the fixed receptor coordinate frame
//! **without** Kabsch / rotational alignment so binding-site translations and
//! orientations are preserved.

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

/// `Some(min RMSD)` over `permutations` exactly when that minimum is strictly
/// below `threshold`, otherwise `None`.
///
/// Equivalent to `automorphism_rmsd(..)` followed by an `rmsd < threshold`
/// test, but each permutation stops accumulating once its partial sum cannot
/// beat the best sum so far or the threshold. Partial sums of non-negative
/// terms only grow, and the test evaluates the same `sqrt(sum / n)` expression,
/// so pruning never changes the answer. Every permutation is still validated.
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
    let magnitude = a
        .iter()
        .chain(b)
        .flat_map(|v| [v.x.abs(), v.y.abs(), v.z.abs()])
        .fold(0.0_f64, f64::max);
    let bound = 12.0 * magnitude * magnitude * count;
    if !bound.is_finite() || bound >= 1e300 {
        let full = automorphism_rmsd(a, b, permutations)?;
        return Ok((full < threshold).then_some(full));
    }
    let mut best_sq = f64::INFINITY;
    let mut seen = vec![false; n];
    for perm in permutations {
        if perm.len() != n {
            return Err(RmsdError::InvalidAutomorphism(
                "automorphism permutation length mismatch",
            ));
        }
        seen.iter_mut().for_each(|s| *s = false);
        for &mapped in perm {
            if mapped >= n || seen[mapped] {
                return Err(RmsdError::InvalidAutomorphism(
                    "automorphism is not a valid bijection",
                ));
            }
            seen[mapped] = true;
        }
        let mut sum_sq = 0.0;
        let mut pruned = false;
        for (i, &mapped) in perm.iter().enumerate() {
            sum_sq += (a[i] - b[mapped]).norm_sq();
            if sum_sq >= best_sq || (sum_sq / count).sqrt() >= threshold {
                pruned = true;
                break;
            }
        }
        if pruned {
            continue;
        }
        if !sum_sq.is_finite() {
            return Err(RmsdError::NonFiniteCoordinates);
        }
        best_sq = sum_sq;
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

fn induced_perm_sign(mapped: &[usize], target: &[usize]) -> Option<i8> {
    let k = mapped.len();
    if k != target.len() || k > 4 {
        return None;
    }
    let mut pos = [0usize; 4];
    let mut used = [false; 4];
    for (i, &val) in mapped.iter().enumerate() {
        let j = target.iter().position(|&t| t == val)?;
        if used[j] {
            return None;
        }
        used[j] = true;
        pos[i] = j;
    }
    let mut inversions = 0usize;
    for i in 0..k {
        for j in (i + 1)..k {
            if pos[i] > pos[j] {
                inversions += 1;
            }
        }
    }
    Some(if inversions % 2 == 0 { 1 } else { -1 })
}

fn check_chiral_when_ready(
    perm: &[usize],
    src: &ChiralCenterConstraint,
    chiral_by_center: &[Option<&ChiralCenterConstraint>],
) -> bool {
    let dst_atom = perm[src.center_atom];
    if dst_atom == usize::MAX {
        return true;
    }
    let Some(dst) = chiral_by_center[dst_atom] else {
        return false;
    };
    if src.implicit_hydrogen != dst.implicit_hydrogen || src.neighbors.len() != dst.neighbors.len()
    {
        return false;
    }
    let mut mapped = [0usize; 4];
    let k = src.neighbors.len();
    for (i, &nb) in src.neighbors.iter().enumerate() {
        let m = perm[nb];
        if m == usize::MAX {
            return true;
        }
        mapped[i] = m;
    }
    let Some(sign) = induced_perm_sign(&mapped[..k], &dst.neighbors) else {
        return false;
    };
    match (src.parity, dst.parity) {
        (StereoParity::Unspecified, StereoParity::Unspecified) => true,
        (StereoParity::Unspecified, _) | (_, StereoParity::Unspecified) => false,
        (a, b) if a == b => sign == 1,
        _ => sign == -1,
    }
}

fn check_double_bond_when_ready(
    perm: &[usize],
    src: &DoubleBondConstraint,
    double_bonds_by_pair: &BTreeMap<(usize, usize), &DoubleBondConstraint>,
) -> bool {
    let a_prime = perm[src.atom_a];
    let b_prime = perm[src.atom_b];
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
            let mra = perm[sra];
            let mrb = perm[srb];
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

fn signed_tetra_volume(
    coords: &[Vec3],
    center: usize,
    neighbors: &[usize],
    implicit_h: bool,
) -> f64 {
    if implicit_h {
        if neighbors.len() != 3 {
            return 0.0;
        }
        let c = coords[center];
        let v0 = coords[neighbors[0]] - c;
        let v1 = coords[neighbors[1]] - c;
        let v2 = coords[neighbors[2]] - c;
        v0.dot(v1.cross(v2))
    } else {
        if neighbors.len() != 4 {
            return 0.0;
        }
        let p0 = coords[neighbors[0]];
        let v1 = coords[neighbors[1]] - p0;
        let v2 = coords[neighbors[2]] - p0;
        let v3 = coords[neighbors[3]] - p0;
        v1.dot(v2.cross(v3))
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
                signed_tetra_volume(a, src.center_atom, &src.neighbors, src.implicit_hydrogen);
            if v_src.abs() <= VOL_EPS {
                return true;
            }
            let dst_atom = perm[src.center_atom];
            let mapped_neighbors: Vec<usize> = src.neighbors.iter().map(|&nb| perm[nb]).collect();
            let v_dst = signed_tetra_volume(a, dst_atom, &mapped_neighbors, src.implicit_hydrogen);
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
            if a.len() != group.atom_count || b.len() != group.atom_count {
                return Err(RmsdError::LengthMismatch {
                    expected: group.atom_count,
                    actual: a.len().min(b.len()),
                });
            }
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

pub(crate) fn ordered_for_clustering<'a, T: DiversePoseCandidate>(
    candidates: &'a [T],
    config: &ClusteringConfig,
) -> Result<Vec<&'a T>, RmsdError> {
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

    if let Some(window) = config.energy_window {
        let limit = ordered[0].sort_energy() + window;
        ordered.truncate(ordered.partition_point(|pose| pose.sort_energy() <= limit));
    }
    Ok(ordered)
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
    let ordered = ordered_for_clustering(candidates, config)?;
    let mut retained: Vec<T> = Vec::with_capacity(config.max_modes.min(ordered.len()));
    for candidate in ordered {
        let coords = candidate.heavy_coords();
        let mut distinct = true;
        for kept in &retained {
            if rmsd_is_below(
                coords,
                kept.heavy_coords(),
                &config.metric,
                config.rmsd_cutoff,
            )? {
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
}
