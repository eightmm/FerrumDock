//! WS29-B foundation: deterministic torsion-space conformer sampling, proper
//! (no-reflection) aligned RMSD, and an isolated Cartesian internal-geometry
//! objective.
//!
//! **What the objective is.** [`GeometryModel`] is an *internal geometry
//! restraint model*: harmonic bond stretch and angle bend, periodic torsion,
//! out-of-plane (planarity) and 12-6 Lennard-Jones plus Coulomb non-bonded
//! terms, with explicit 1-2/1-3 exclusion and 1-4 scaling. Every parameter is
//! supplied by the caller (or derived from a reference geometry by
//! [`GeometryModel::restraints_from_reference`]); nothing is looked up or
//! invented. It is **not** UFF or MMFF, makes no parity claim with either, and
//! there is no independent oracle for such a claim yet. Units: angstrom,
//! radian, kcal/mol; gradients are `dE/dx` (not forces).
//!
//! **What the sampler is.** Torsion candidates over a
//! [`fd_core::MolecularKinematics`] keep every bond length, bond angle, ring
//! geometry, stereocenter and the atom order of the input conformer. They do
//! not explore ring puckering or rigid-fragment motion. Candidate `k` is a pure
//! function of `(seed, k)`, so the retained set does not depend on the order in
//! which candidates arrive.
//!
//! Isolated conformers carry no docking pose: translation and orientation are
//! never searched, and the isolated aligned RMSD here must not be confused with
//! the receptor-frame docking RMSD of [`crate::rmsd`].
// Small fixed-size matrix and pair loops read clearest indexed.
#![allow(clippy::needless_range_loop)]

use crate::rmsd::{automorphism_rmsd, RmsdError};
use crate::{
    minimize, minimize_lbfgs, BfgsOptions, LbfgsOptions, OptimizeError, Termination,
    MAX_BFGS_DIMENSION,
};
use fd_core::{EvalError, MolecularKinematics, Objective, Pose, Vec3};
use fd_scoring::bonded;
use std::cell::Cell;
use std::collections::BTreeSet;
use std::fmt;

/// Identity label of the objective; never "UFF" or "MMFF".
pub const MODEL_ID: &str = "fd-internal-geometry-restraint-v1";

/// Upper bound on atoms of one model: the exclusion/pair lists are `O(N^2)`.
pub const MAX_MODEL_ATOMS: usize = 512;

/// Coulomb constant in kcal angstrom / (mol e^2).
pub const COULOMB_KCAL_ANGSTROM: f64 = 332.0637;

#[derive(Clone, Debug, PartialEq)]
pub enum ConformerError {
    /// An input violates a documented rule.
    Invalid(String),
    /// A required parameter is absent; the model refuses to guess it.
    MissingParameter(String),
    NonFinite(&'static str),
    Rmsd(RmsdError),
    Optimize(String),
}

impl fmt::Display for ConformerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(m) => write!(f, "invalid conformer input: {m}"),
            Self::MissingParameter(m) => write!(f, "missing parameter: {m}"),
            Self::NonFinite(w) => write!(f, "non-finite value in {w}"),
            Self::Rmsd(e) => write!(f, "{e}"),
            Self::Optimize(m) => write!(f, "geometry minimization failed: {m}"),
        }
    }
}

impl std::error::Error for ConformerError {}

impl From<RmsdError> for ConformerError {
    fn from(e: RmsdError) -> Self {
        Self::Rmsd(e)
    }
}

fn invalid<T>(message: impl Into<String>) -> Result<T, ConformerError> {
    Err(ConformerError::Invalid(message.into()))
}

// ------------------------------------------------------------------ topology

/// Covalent graph of one molecule in atom order. Bond order, aromaticity and
/// stereo are not needed here: the graph defines exclusions and valid angles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MolecularTopology {
    atom_count: usize,
    bonds: Vec<(usize, usize)>,
    adjacency: Vec<Vec<usize>>,
}

impl MolecularTopology {
    /// Bonds are undirected; self bonds, out-of-range atoms and duplicates are
    /// rejected. The stored bonds are sorted `(a < b)`.
    pub fn new(atom_count: usize, bonds: &[(usize, usize)]) -> Result<Self, ConformerError> {
        if atom_count == 0 || atom_count > MAX_MODEL_ATOMS {
            return invalid(format!("atom count must be in 1..={MAX_MODEL_ATOMS}"));
        }
        let mut seen = BTreeSet::new();
        let mut adjacency = vec![Vec::new(); atom_count];
        for &(a, b) in bonds {
            if a >= atom_count || b >= atom_count || a == b {
                return invalid("bond index out of range or self-bond");
            }
            let key = (a.min(b), a.max(b));
            if !seen.insert(key) {
                return invalid("duplicate undirected bond");
            }
            adjacency[a].push(b);
            adjacency[b].push(a);
        }
        for list in &mut adjacency {
            list.sort_unstable();
        }
        Ok(Self {
            atom_count,
            bonds: seen.into_iter().collect(),
            adjacency,
        })
    }

    pub fn atom_count(&self) -> usize {
        self.atom_count
    }

    pub fn bonds(&self) -> &[(usize, usize)] {
        &self.bonds
    }

    pub fn neighbors(&self, atom: usize) -> &[usize] {
        &self.adjacency[atom]
    }

    /// Bond-path distances from every atom, `None` when disconnected.
    pub fn distances(&self) -> Vec<Vec<Option<usize>>> {
        (0..self.atom_count)
            .map(|start| {
                let mut dist = vec![None; self.atom_count];
                dist[start] = Some(0);
                let mut frontier = vec![start];
                while !frontier.is_empty() {
                    let mut next = Vec::new();
                    for atom in frontier {
                        for &n in &self.adjacency[atom] {
                            if dist[n].is_none() {
                                dist[n] = Some(dist[atom].unwrap() + 1);
                                next.push(n);
                            }
                        }
                    }
                    frontier = next;
                }
                dist
            })
            .collect()
    }

    /// All angles `(a, vertex, c)` with `a < c`, in lexicographic order.
    pub fn angles(&self) -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        for b in 0..self.atom_count {
            let n = &self.adjacency[b];
            for (i, &a) in n.iter().enumerate() {
                for &c in &n[i + 1..] {
                    out.push((a, b, c));
                }
            }
        }
        out
    }
}

// ------------------------------------------------------- aligned proper RMSD

/// Optimal superposition of `b` onto `a` by a proper rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Alignment {
    pub rmsd: f64,
    /// Row-major rotation `R` with `det R = +1`: `R (b_i - centroid_b) +
    /// centroid_a` approximates `a_i`.
    pub rotation: [[f64; 3]; 3],
}

fn centroid(points: &[Vec3]) -> Vec3 {
    let mut sum = Vec3::ZERO;
    for p in points {
        sum = sum + *p;
    }
    sum * (1.0 / points.len() as f64)
}

/// Eigen-decomposition of a symmetric 4x4 matrix by cyclic Jacobi sweeps;
/// returns the eigenvector of the largest eigenvalue and that eigenvalue.
fn largest_eigenpair(mut m: [[f64; 4]; 4]) -> ([f64; 4], f64) {
    let mut v = [[0.0; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..64 {
        let mut off = 0.0;
        for i in 0..4 {
            for j in i + 1..4 {
                off += m[i][j] * m[i][j];
            }
        }
        if off < 1e-30 {
            break;
        }
        for p in 0..3 {
            for q in p + 1..4 {
                if m[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..4 {
                    let (mkp, mkq) = (m[k][p], m[k][q]);
                    m[k][p] = c * mkp - s * mkq;
                    m[k][q] = s * mkp + c * mkq;
                }
                for k in 0..4 {
                    let (mpk, mqk) = (m[p][k], m[q][k]);
                    m[p][k] = c * mpk - s * mqk;
                    m[q][k] = s * mpk + c * mqk;
                }
                for row in v.iter_mut() {
                    let (vp, vq) = (row[p], row[q]);
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
    }
    let mut best = 0;
    for i in 1..4 {
        if m[i][i] > m[best][best] {
            best = i;
        }
    }
    (
        [v[0][best], v[1][best], v[2][best], v[3][best]],
        m[best][best],
    )
}

/// Kabsch/Horn superposition of `b` onto `a`. The rotation comes from a unit
/// quaternion, so it is always proper (`det = +1`): a mirror image is **not**
/// superposed onto its enantiomer, and a chiral pair has a non-zero RMSD.
pub fn kabsch_align(a: &[Vec3], b: &[Vec3]) -> Result<Alignment, ConformerError> {
    if a.is_empty() {
        return Err(RmsdError::EmptyCoordinates.into());
    }
    if a.len() != b.len() {
        return Err(RmsdError::LengthMismatch {
            expected: a.len(),
            actual: b.len(),
        }
        .into());
    }
    if !a.iter().chain(b).all(|p| p.is_finite()) {
        return Err(RmsdError::NonFiniteCoordinates.into());
    }
    let (ca, cb) = (centroid(a), centroid(b));
    // Cross-covariance S = sum (b - cb)(a - ca)^T and the squared norms.
    let mut s = [[0.0; 3]; 3];
    for (pa, pb) in a.iter().zip(b) {
        let (x, y) = (*pb - cb, *pa - ca);
        let (xv, yv) = ([x.x, x.y, x.z], [y.x, y.y, y.z]);
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += xv[i] * yv[j];
            }
        }
    }
    let n = [
        [
            s[0][0] + s[1][1] + s[2][2],
            s[1][2] - s[2][1],
            s[2][0] - s[0][2],
            s[0][1] - s[1][0],
        ],
        [
            s[1][2] - s[2][1],
            s[0][0] - s[1][1] - s[2][2],
            s[0][1] + s[1][0],
            s[2][0] + s[0][2],
        ],
        [
            s[2][0] - s[0][2],
            s[0][1] + s[1][0],
            -s[0][0] + s[1][1] - s[2][2],
            s[1][2] + s[2][1],
        ],
        [
            s[0][1] - s[1][0],
            s[2][0] + s[0][2],
            s[1][2] + s[2][1],
            -s[0][0] - s[1][1] + s[2][2],
        ],
    ];
    let (q, _) = largest_eigenpair(n);
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let (w, x, y, z) = (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm);
    let rotation = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    // The Horn bound can undershoot zero by roundoff; the geometric value is
    // recomputed from the rotation for a numerically honest RMSD.
    let mut sum_sq = 0.0;
    for (pa, pb) in a.iter().zip(b) {
        let v = *pb - cb;
        let r = Vec3::new(
            rotation[0][0] * v.x + rotation[0][1] * v.y + rotation[0][2] * v.z,
            rotation[1][0] * v.x + rotation[1][1] * v.y + rotation[1][2] * v.z,
            rotation[2][0] * v.x + rotation[2][1] * v.y + rotation[2][2] * v.z,
        );
        sum_sq += (*pa - ca - r).norm_sq();
    }
    let rmsd = (sum_sq / a.len() as f64).sqrt();
    if !rmsd.is_finite() {
        return Err(ConformerError::NonFinite("aligned rmsd"));
    }
    Ok(Alignment { rmsd, rotation })
}

/// Aligned RMSD by a proper rotation, atom `i` of `a` against atom `i` of `b`.
pub fn aligned_rmsd(a: &[Vec3], b: &[Vec3]) -> Result<f64, ConformerError> {
    Ok(kabsch_align(a, b)?.rmsd)
}

/// Minimum over `permutations` (graph automorphisms: `b[perm[i]]` pairs with
/// `a[i]`) of the proper-rotation aligned RMSD. Each permutation is validated as
/// a bijection.
pub fn symmetry_aligned_rmsd(
    a: &[Vec3],
    b: &[Vec3],
    permutations: &[Vec<usize>],
) -> Result<f64, ConformerError> {
    if permutations.is_empty() {
        return Err(RmsdError::EmptyAutomorphisms.into());
    }
    // Reuse the receptor-frame routine's permutation validation (it checks
    // lengths, bijections and finiteness) before aligning.
    automorphism_rmsd(a, b, permutations)?;
    let mut best = f64::INFINITY;
    for perm in permutations {
        let permuted: Vec<Vec3> = perm.iter().map(|&j| b[j]).collect();
        best = best.min(kabsch_align(a, &permuted)?.rmsd);
    }
    Ok(best)
}

// ------------------------------------------------------------ geometry model

/// `E = k/2 (r - r0)^2`, `k` in kcal/(mol angstrom^2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondTerm {
    pub a: usize,
    pub b: usize,
    pub r0: f64,
    pub k: f64,
}

/// `E = k/2 (theta - theta0)^2` at vertex `b`, `k` in kcal/(mol rad^2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleTerm {
    pub a: usize,
    pub b: usize,
    pub c: usize,
    pub theta0: f64,
    pub k: f64,
}

/// `E = v/2 (1 + cos(n phi - phase))` for the dihedral `a-b-c-d`, `v` in kcal/mol.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorsionTerm {
    pub a: usize,
    pub b: usize,
    pub c: usize,
    pub d: usize,
    pub periodicity: u32,
    pub phase: f64,
    pub v: f64,
}

/// Out-of-plane restraint `E = k/2 h^2`, `h` the signed distance of `center`
/// from the plane through `a`, `b`, `c` (angstrom; `k` in kcal/(mol angstrom^2)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarityTerm {
    pub center: usize,
    pub a: usize,
    pub b: usize,
    pub c: usize,
    pub k: f64,
}

/// Per-atom non-bonded parameters. `rmin_half` is half the 12-6 minimum
/// distance (angstrom), `epsilon` the well depth (kcal/mol), `charge` in e.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NonbondedAtom {
    pub rmin_half: f64,
    pub epsilon: f64,
    pub charge: f64,
}

/// Explicit non-bonded policy. 1-2 and 1-3 pairs are always excluded; 1-4 pairs
/// are scaled; 1-5 and farther pairs (and disconnected pairs) are full.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NonbondedPolicy {
    pub vdw_14_scale: f64,
    pub electrostatic_14_scale: f64,
    /// Relative permittivity of the constant dielectric.
    pub dielectric: f64,
}

/// Term-by-term energies in kcal/mol.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ModelTerms {
    pub bond: f64,
    pub angle: f64,
    pub torsion: f64,
    pub planarity: f64,
    pub vdw: f64,
    pub electrostatic: f64,
}

impl ModelTerms {
    pub fn total(&self) -> f64 {
        self.bond + self.angle + self.torsion + self.planarity + self.vdw + self.electrostatic
    }
}

/// One `3 * N` gradient per term, interleaved x, y, z.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ComponentGradients {
    pub bond: Vec<f64>,
    pub angle: Vec<f64>,
    pub torsion: Vec<f64>,
    pub planarity: Vec<f64>,
    pub vdw: Vec<f64>,
    pub electrostatic: Vec<f64>,
}

impl ComponentGradients {
    fn reset(&mut self, n: usize) {
        for g in [
            &mut self.bond,
            &mut self.angle,
            &mut self.torsion,
            &mut self.planarity,
            &mut self.vdw,
            &mut self.electrostatic,
        ] {
            g.clear();
            g.resize(n, 0.0);
        }
    }

    pub fn total(&self) -> Vec<f64> {
        (0..self.bond.len())
            .map(|i| {
                self.bond[i]
                    + self.angle[i]
                    + self.torsion[i]
                    + self.planarity[i]
                    + self.vdw[i]
                    + self.electrostatic[i]
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Pair {
    a: usize,
    b: usize,
    vdw_scale: f64,
    elec_scale: f64,
}

/// A validated, immutable isolated geometry objective over `3 * N` Cartesian
/// coordinates. See the module documentation for what it is not.
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryModel {
    topology: MolecularTopology,
    atoms: Vec<NonbondedAtom>,
    policy: NonbondedPolicy,
    bonds: Vec<BondTerm>,
    angles: Vec<AngleTerm>,
    torsions: Vec<TorsionTerm>,
    planarity: Vec<PlanarityTerm>,
    pairs: Vec<Pair>,
}

/// Distances below this make a non-bonded pair singular.
const SINGULAR: f64 = bonded::SINGULAR_DISTANCE;

fn finite_positive(value: f64, what: &str) -> Result<(), ConformerError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        invalid(format!("{what} must be finite and positive"))
    }
}

fn finite_nonnegative(value: f64, what: &str) -> Result<(), ConformerError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        invalid(format!("{what} must be finite and non-negative"))
    }
}

impl GeometryModel {
    /// Validate and build. Every bond of `topology` needs exactly one
    /// [`BondTerm`] and every angle exactly one [`AngleTerm`]
    /// ([`ConformerError::MissingParameter`] otherwise). Torsion and planarity
    /// terms are an explicit list: the model never infers a torsion barrier.
    pub fn new(
        topology: MolecularTopology,
        atoms: Vec<NonbondedAtom>,
        policy: NonbondedPolicy,
        bonds: Vec<BondTerm>,
        angles: Vec<AngleTerm>,
        torsions: Vec<TorsionTerm>,
        planarity: Vec<PlanarityTerm>,
    ) -> Result<Self, ConformerError> {
        let n = topology.atom_count();
        if atoms.len() != n {
            return invalid("one non-bonded parameter set per atom is required");
        }
        for a in &atoms {
            finite_positive(a.rmin_half, "rmin_half")?;
            finite_nonnegative(a.epsilon, "epsilon")?;
            if !a.charge.is_finite() {
                return Err(ConformerError::NonFinite("partial charge"));
            }
        }
        for (what, v) in [
            ("vdw_14_scale", policy.vdw_14_scale),
            ("electrostatic_14_scale", policy.electrostatic_14_scale),
        ] {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                return invalid(format!("{what} must be in [0, 1]"));
            }
        }
        finite_positive(policy.dielectric, "dielectric")?;

        let bonded: BTreeSet<(usize, usize)> = topology.bonds().iter().copied().collect();
        let mut seen = BTreeSet::new();
        for t in &bonds {
            finite_positive(t.r0, "bond r0")?;
            finite_positive(t.k, "bond k")?;
            let key = (t.a.min(t.b), t.a.max(t.b));
            if !bonded.contains(&key) {
                return invalid("a bond term on atoms that are not bonded");
            }
            if !seen.insert(key) {
                return invalid("duplicate bond term");
            }
        }
        if let Some(missing) = bonded.difference(&seen).next() {
            return Err(ConformerError::MissingParameter(format!(
                "bond term for atoms {missing:?}"
            )));
        }
        let angle_set: BTreeSet<(usize, usize, usize)> = topology.angles().into_iter().collect();
        let mut seen = BTreeSet::new();
        for t in &angles {
            finite_positive(t.k, "angle k")?;
            if !(t.theta0.is_finite() && t.theta0 > 0.0 && t.theta0 < std::f64::consts::PI) {
                return invalid("angle theta0 must be in (0, pi)");
            }
            let key = (t.a.min(t.c), t.b, t.a.max(t.c));
            if !angle_set.contains(&key) {
                return invalid("an angle term on atoms that are not an angle of the graph");
            }
            if !seen.insert(key) {
                return invalid("duplicate angle term");
            }
        }
        if let Some(missing) = angle_set.difference(&seen).next() {
            return Err(ConformerError::MissingParameter(format!(
                "angle term for atoms {missing:?}"
            )));
        }
        let mut seen = BTreeSet::new();
        for t in &torsions {
            let chain = [t.a, t.b, t.c, t.d];
            let ok = bonded.contains(&(t.a.min(t.b), t.a.max(t.b)))
                && bonded.contains(&(t.b.min(t.c), t.b.max(t.c)))
                && bonded.contains(&(t.c.min(t.d), t.c.max(t.d)))
                && chain.iter().collect::<BTreeSet<_>>().len() == 4;
            if !ok {
                return invalid("a torsion term must follow three bonds over four distinct atoms");
            }
            if t.periodicity == 0 || t.periodicity > bonded::MAX_TORSION_PERIODICITY {
                return invalid("torsion periodicity must be in 1..=12");
            }
            if !t.phase.is_finite() || !t.v.is_finite() {
                return Err(ConformerError::NonFinite("torsion parameters"));
            }
            let key = if (t.a, t.b) <= (t.d, t.c) {
                (t.a, t.b, t.c, t.d, t.periodicity)
            } else {
                (t.d, t.c, t.b, t.a, t.periodicity)
            };
            if !seen.insert(key) {
                return invalid("duplicate torsion term");
            }
        }
        for t in &planarity {
            finite_positive(t.k, "planarity k")?;
            let atoms4 = [t.center, t.a, t.b, t.c];
            if atoms4.iter().any(|&i| i >= n) || atoms4.iter().collect::<BTreeSet<_>>().len() != 4 {
                return invalid("planarity atoms must be four distinct in-range atoms");
            }
        }

        let dist = topology.distances();
        let mut pairs = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                let (vdw_scale, elec_scale) = match dist[a][b] {
                    Some(1 | 2) => continue,
                    Some(3) => (policy.vdw_14_scale, policy.electrostatic_14_scale),
                    _ => (1.0, 1.0),
                };
                pairs.push(Pair {
                    a,
                    b,
                    vdw_scale,
                    elec_scale,
                });
            }
        }
        Ok(Self {
            topology,
            atoms,
            policy,
            bonds,
            angles,
            torsions,
            planarity,
            pairs,
        })
    }

    /// A complete restraint model whose minimum is the reference geometry for
    /// the bonded terms: `r0` and `theta0` are measured on `reference`, every
    /// bond and angle gets the stated force constant, each listed torsion gets
    /// the barrier `v` with `phase` set so that the reference dihedral is a
    /// minimum, and each planarity center restrains the reference plane
    /// distance to zero. Non-bonded parameters stay explicit. Not a force
    /// field: the constants are the caller's.
    pub fn restraints_from_reference(
        topology: MolecularTopology,
        reference: &[Vec3],
        atoms: Vec<NonbondedAtom>,
        policy: NonbondedPolicy,
        constants: RestraintConstants,
        torsion_chains: &[(usize, usize, usize, usize)],
        planar_centers: &[PlanarityTerm],
    ) -> Result<Self, ConformerError> {
        if reference.len() != topology.atom_count() {
            return invalid("reference geometry length differs from the atom count");
        }
        if !reference.iter().all(|p| p.is_finite()) {
            return Err(ConformerError::NonFinite("reference geometry"));
        }
        finite_positive(constants.bond_k, "bond_k")?;
        finite_positive(constants.angle_k, "angle_k")?;
        let bonds = topology
            .bonds()
            .iter()
            .map(|&(a, b)| BondTerm {
                a,
                b,
                r0: (reference[a] - reference[b]).norm(),
                k: constants.bond_k,
            })
            .collect();
        let angles = topology
            .angles()
            .into_iter()
            .map(|(a, b, c)| {
                let (u, w) = (reference[a] - reference[b], reference[c] - reference[b]);
                let cos = (u.dot(w) / (u.norm() * w.norm())).clamp(-1.0, 1.0);
                AngleTerm {
                    a,
                    b,
                    c,
                    theta0: cos.acos(),
                    k: constants.angle_k,
                }
            })
            .collect();
        let mut torsions = Vec::new();
        for &(a, b, c, d) in torsion_chains {
            if [a, b, c, d].iter().any(|&i| i >= reference.len()) {
                return invalid("torsion atom out of range");
            }
            let phi =
                dihedral(reference[a], reference[b], reference[c], reference[d]).map_err(|e| {
                    match e {
                        EvalError::NonFinite(w) => ConformerError::NonFinite(w),
                        _ => ConformerError::Invalid("singular reference dihedral".into()),
                    }
                })?;
            torsions.push(TorsionTerm {
                a,
                b,
                c,
                d,
                periodicity: 1,
                // 1 + cos(phi - phase) is minimal at phi = phase + pi.
                phase: phi - std::f64::consts::PI,
                v: constants.torsion_v,
            });
        }
        Self::new(
            topology,
            atoms,
            policy,
            bonds,
            angles,
            torsions,
            planar_centers.to_vec(),
        )
    }

    pub fn topology(&self) -> &MolecularTopology {
        &self.topology
    }

    pub fn atom_count(&self) -> usize {
        self.topology.atom_count()
    }

    /// Number of non-bonded pairs after exclusions.
    pub fn pair_count(&self) -> usize {
        self.pairs.len()
    }

    /// Whether `(a, b)` is a non-bonded pair of this model, and its 1-4 scales.
    pub fn pair_scales(&self, a: usize, b: usize) -> Option<(f64, f64)> {
        let (a, b) = (a.min(b), a.max(b));
        self.pairs
            .iter()
            .find(|p| p.a == a && p.b == b)
            .map(|p| (p.vdw_scale, p.elec_scale))
    }

    /// Energies by term and, when `gradients` is given, one gradient per term.
    /// Errors (never a silent clamp) on a wrong length, non-finite coordinates,
    /// coincident atoms, collinear angles/dihedral axes or a degenerate plane.
    pub fn evaluate_terms(
        &self,
        coords: &[f64],
        gradients: Option<&mut ComponentGradients>,
    ) -> Result<ModelTerms, EvalError> {
        let n = self.atom_count();
        if coords.len() != 3 * n {
            return Err(EvalError::Dimension {
                expected: 3 * n,
                actual: coords.len(),
            });
        }
        if !coords.iter().all(|c| c.is_finite()) {
            return Err(EvalError::NonFinite("geometry coordinates"));
        }
        let x = |i: usize| Vec3::new(coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]);
        let mut scratch = ComponentGradients::default();
        let g: &mut ComponentGradients = match gradients {
            Some(g) => g,
            None => &mut scratch,
        };
        g.reset(3 * n);
        let mut terms = ModelTerms::default();
        for t in &self.bonds {
            let e = bonded::bond_stretch(x(t.a), x(t.b), t.r0, t.k)?;
            terms.bond += e.energy;
            add(&mut g.bond, t.a, e.grad_a);
            add(&mut g.bond, t.b, -e.grad_a);
        }
        for t in &self.angles {
            let e = bonded::angle_bend(x(t.a), x(t.b), x(t.c), t.theta0, t.k)?;
            terms.angle += e.energy;
            add(&mut g.angle, t.a, e.grad_a);
            add(&mut g.angle, t.c, e.grad_c);
            add(&mut g.angle, t.b, e.grad_vertex());
        }
        for t in &self.torsions {
            let e = bonded::periodic_torsion(
                x(t.a),
                x(t.b),
                x(t.c),
                x(t.d),
                t.periodicity,
                t.phase,
                t.v,
            )?;
            terms.torsion += e.energy;
            for (atom, gp) in [t.a, t.b, t.c, t.d].into_iter().zip(e.grads) {
                add(&mut g.torsion, atom, gp);
            }
        }
        for t in &self.planarity {
            let e = bonded::plane_height(x(t.center), x(t.a), x(t.b), x(t.c), t.k)?;
            terms.planarity += e.energy;
            add(&mut g.planarity, t.center, e.grad_center);
            add(&mut g.planarity, t.b, e.grad_b);
            add(&mut g.planarity, t.c, e.grad_c);
            add(&mut g.planarity, t.a, e.grad_a);
        }
        for p in &self.pairs {
            let (ai, bi) = (&self.atoms[p.a], &self.atoms[p.b]);
            let d = x(p.a) - x(p.b);
            let r = d.norm();
            if r < SINGULAR {
                return Err(EvalError::SingularGeometry("coincident non-bonded atoms"));
            }
            let rmin = ai.rmin_half + bi.rmin_half;
            let eps = (ai.epsilon * bi.epsilon).sqrt() * p.vdw_scale;
            let s6 = (rmin / r).powi(6);
            terms.vdw += eps * (s6 * s6 - 2.0 * s6);
            // d/dr of eps (s^12 - 2 s^6) = 12 eps (s^6 - s^12) / r
            let f_vdw = d * (12.0 * eps * (s6 - s6 * s6) / (r * r));
            add(&mut g.vdw, p.a, f_vdw);
            add(&mut g.vdw, p.b, -f_vdw);
            let k = COULOMB_KCAL_ANGSTROM * ai.charge * bi.charge * p.elec_scale
                / self.policy.dielectric;
            terms.electrostatic += k / r;
            let f_el = d * (-k / (r * r * r));
            add(&mut g.electrostatic, p.a, f_el);
            add(&mut g.electrostatic, p.b, -f_el);
        }
        if !terms.total().is_finite() || !g.total().iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("geometry model"));
        }
        Ok(terms)
    }
}

/// Force constants of [`GeometryModel::restraints_from_reference`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestraintConstants {
    pub bond_k: f64,
    pub angle_k: f64,
    pub torsion_v: f64,
}

impl Objective for GeometryModel {
    fn dimension(&self) -> usize {
        3 * self.atom_count()
    }

    /// Total energy and its gradient over interleaved Cartesian coordinates.
    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        fd_core::validate_buffers(point, gradient, self.dimension())?;
        let mut parts = ComponentGradients::default();
        let terms = self.evaluate_terms(point, Some(&mut parts))?;
        gradient.copy_from_slice(&parts.total());
        Ok(terms.total())
    }
}

fn add(target: &mut [f64], atom: usize, v: Vec3) {
    target[3 * atom] += v.x;
    target[3 * atom + 1] += v.y;
    target[3 * atom + 2] += v.z;
}

/// Signed dihedral of `a-b-c-d` in `[-pi, pi]` (IUPAC sign).
pub fn dihedral(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Result<f64, EvalError> {
    bonded::dihedral(a, b, c, d)
}

/// Net force and net torque (about the origin) of a Cartesian gradient: both
/// vanish for an energy that depends only on internal coordinates, which is the
/// translation/rotation gauge of [`GeometryModel`]. Returns `(|sum g|, |sum x
/// cross g|)`.
pub fn gauge_residual(coords: &[f64], gradient: &[f64]) -> (f64, f64) {
    let mut force = Vec3::ZERO;
    let mut torque = Vec3::ZERO;
    for (p, g) in coords
        .as_chunks::<3>()
        .0
        .iter()
        .zip(gradient.as_chunks::<3>().0)
    {
        let (p, g) = (Vec3::new(p[0], p[1], p[2]), Vec3::new(g[0], g[1], g[2]));
        force = force + g;
        torque = torque + p.cross(g);
    }
    (force.norm(), torque.norm())
}

/// Result of [`minimize_geometry`].
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryMinimum {
    pub coordinates: Vec<f64>,
    pub energy: f64,
    pub terms: ModelTerms,
    pub termination: Termination,
    pub evaluations: usize,
    /// Distance the centroid moved. The model has no translation null mode in
    /// its gradient, so this stays at roundoff for quasi-Newton steps.
    pub centroid_drift: f64,
}

/// Relax `start` with the existing L-BFGS reference. The gradient has no
/// component along the six rigid-body null modes, so the solver stays in the
/// internal-coordinate subspace; [`GeometryMinimum::centroid_drift`] reports it.
/// Budget truncation is returned as a [`Termination`], not hidden.
pub fn minimize_geometry(
    model: &GeometryModel,
    start: &[Vec3],
    options: &LbfgsOptions,
) -> Result<GeometryMinimum, ConformerError> {
    if start.len() != model.atom_count() {
        return invalid("start geometry length differs from the atom count");
    }
    let flat: Vec<f64> = start.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
    let result = minimize_lbfgs(model, &flat, options).map_err(|e| match e {
        OptimizeError::Evaluation(e) => ConformerError::Optimize(format!("{e}")),
        other => ConformerError::Optimize(format!("{other}")),
    })?;
    let terms = model
        .evaluate_terms(&result.point, None)
        .map_err(|e| ConformerError::Optimize(format!("{e}")))?;
    let end: Vec<Vec3> = result
        .point
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| Vec3::new(c[0], c[1], c[2]))
        .collect();
    Ok(GeometryMinimum {
        energy: result.energy,
        terms,
        termination: result.termination,
        evaluations: result.evaluations,
        centroid_drift: (centroid(&end) - centroid(start)).norm(),
        coordinates: result.point,
    })
}

/// Result of [`minimize_geometry_fixed`].
#[derive(Clone, Debug, PartialEq)]
pub struct FixedAtomMinimum {
    /// All `3 * N` coordinates; fixed atoms are bit-identical to the input.
    pub coordinates: Vec<f64>,
    pub energy: f64,
    /// Term replay at `coordinates`; see `replay_evaluations`.
    pub terms: ModelTerms,
    pub termination: Termination,
    /// Accepted BFGS updates.
    pub iterations: usize,
    /// Objective callbacks made by the solver, including rejected trials and
    /// callbacks that returned an error.
    pub objective_calls: usize,
    /// Subset of `objective_calls` that returned an error.
    pub failed_calls: usize,
    /// Extra model evaluations for `terms`, not counted in `objective_calls`.
    pub replay_evaluations: usize,
    /// Norm of the gradient over the free coordinates only.
    pub projected_gradient_norm: f64,
}

/// A failed [`minimize_geometry_fixed`] with the work done before the failure.
#[derive(Clone, Debug, PartialEq)]
pub struct FixedMinimizeFailure {
    pub error: ConformerError,
    pub objective_calls: usize,
    pub failed_calls: usize,
    /// Final term replays attempted before the failure (0 or 1).
    pub replay_evaluations: usize,
}

impl fmt::Display for FixedMinimizeFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (after {} objective calls, {} failed, {} replays)",
            self.error, self.objective_calls, self.failed_calls, self.replay_evaluations
        )
    }
}

impl std::error::Error for FixedMinimizeFailure {}

/// [`GeometryModel`] restricted to the coordinates of the free atoms. Fixed
/// atoms stay in the full-model evaluation, so every coupling term is kept;
/// only their gradient components are dropped.
struct FixedProjection<'a> {
    model: &'a GeometryModel,
    base: Vec<f64>,
    free: Vec<usize>,
    calls: Cell<usize>,
    failed: Cell<usize>,
}

impl Objective for FixedProjection<'_> {
    fn dimension(&self) -> usize {
        3 * self.free.len()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        self.calls.set(self.calls.get() + 1);
        let result = (|| {
            fd_core::validate_buffers(point, gradient, self.dimension())?;
            let mut full = self.base.clone();
            for (slot, &atom) in self.free.iter().enumerate() {
                full[3 * atom..3 * atom + 3].copy_from_slice(&point[3 * slot..3 * slot + 3]);
            }
            let mut parts = ComponentGradients::default();
            let terms = self.model.evaluate_terms(&full, Some(&mut parts));
            // The shared solver backtracks on NonFinite/OutOfDomain only. A
            // singular Armijo trial is a rejected step, not a failed run; the
            // initial point (call 1) keeps its explicit singular error.
            let terms = match terms {
                Err(EvalError::SingularGeometry(_)) if self.calls.get() > 1 => {
                    return Err(EvalError::OutOfDomain("singular trial geometry"));
                }
                other => other?,
            };
            let total = parts.total();
            for (slot, &atom) in self.free.iter().enumerate() {
                gradient[3 * slot..3 * slot + 3].copy_from_slice(&total[3 * atom..3 * atom + 3]);
            }
            Ok(terms.total())
        })();
        if result.is_err() {
            self.failed.set(self.failed.get() + 1);
        }
        result
    }
}

/// Relax `start` with the `opt00` BFGS+Armijo reference over the Cartesian
/// coordinates of every atom not listed in `fixed`. The objective is the full
/// [`GeometryModel`] (fixed atoms still contribute to every term); only the
/// free atoms' analytic gradient components are optimized. `fixed` must be
/// unique, in range and leave at least one atom free; the free coordinates must
/// fit [`MAX_BFGS_DIMENSION`] (at most 85 free atoms). Fixed coordinates are
/// returned bit-identical. Unlike [`minimize_geometry`], rigid-body null modes
/// are not preserved implicitly: fix atoms to remove them if required.
pub fn minimize_geometry_fixed(
    model: &GeometryModel,
    start: &[Vec3],
    fixed: &[usize],
    options: &BfgsOptions,
) -> Result<FixedAtomMinimum, FixedMinimizeFailure> {
    let early = |error: ConformerError| FixedMinimizeFailure {
        error,
        objective_calls: 0,
        failed_calls: 0,
        replay_evaluations: 0,
    };
    let n = model.atom_count();
    if start.len() != n {
        return Err(early(ConformerError::Invalid(
            "start geometry length differs from the atom count".into(),
        )));
    }
    let mut is_fixed = vec![false; n];
    for &atom in fixed {
        if atom >= n {
            return Err(early(ConformerError::Invalid(format!(
                "fixed atom {atom} is outside 0..{n}"
            ))));
        }
        if std::mem::replace(&mut is_fixed[atom], true) {
            return Err(early(ConformerError::Invalid(format!(
                "fixed atom {atom} is listed more than once"
            ))));
        }
    }
    let free: Vec<usize> = (0..n).filter(|&i| !is_fixed[i]).collect();
    if free.is_empty() || 3 * free.len() > MAX_BFGS_DIMENSION {
        return Err(early(ConformerError::Invalid(format!(
            "{} free coordinates are outside 1..={MAX_BFGS_DIMENSION}",
            3 * free.len()
        ))));
    }
    let base: Vec<f64> = start.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
    if !base.iter().all(|c| c.is_finite()) {
        return Err(early(ConformerError::NonFinite("start geometry")));
    }
    let initial: Vec<f64> = free
        .iter()
        .flat_map(|&i| [base[3 * i], base[3 * i + 1], base[3 * i + 2]])
        .collect();
    let objective = FixedProjection {
        model,
        base,
        free,
        calls: Cell::new(0),
        failed: Cell::new(0),
    };
    let fail = |error: ConformerError, replay_evaluations: usize| FixedMinimizeFailure {
        error,
        objective_calls: objective.calls.get(),
        failed_calls: objective.failed.get(),
        replay_evaluations,
    };
    let result = minimize(&objective, &initial, options)
        .map_err(|e: OptimizeError| fail(ConformerError::Optimize(format!("{e}")), 0))?;
    let mut coordinates = objective.base.clone();
    for (slot, &atom) in objective.free.iter().enumerate() {
        coordinates[3 * atom..3 * atom + 3].copy_from_slice(&result.point[3 * slot..3 * slot + 3]);
    }
    let terms = model.evaluate_terms(&coordinates, None).map_err(|e| {
        fail(
            ConformerError::Optimize(format!("final term replay: {e}")),
            1,
        )
    })?;
    Ok(FixedAtomMinimum {
        coordinates,
        energy: result.energy,
        terms,
        termination: result.termination,
        iterations: result.iterations,
        objective_calls: objective.calls.get(),
        failed_calls: objective.failed.get(),
        replay_evaluations: 1,
        projected_gradient_norm: result.gradient_norm,
    })
}

// ------------------------------------------------------------ torsion sampler

/// Most torsions the radical-inverse sampler supports (the kinematics limit).
pub const MAX_SAMPLED_TORSIONS: usize = 64;

fn primes(count: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(count);
    let mut candidate = 2u64;
    while out.len() < count {
        if out.iter().all(|p| !candidate.is_multiple_of(*p)) {
            out.push(candidate);
        }
        candidate += 1;
    }
    out
}

fn radical_inverse(mut index: u64, base: u64) -> f64 {
    let (mut result, mut fraction) = (0.0, 1.0 / base as f64);
    while index > 0 {
        result += (index % base) as f64 * fraction;
        index /= base;
        fraction /= base as f64;
    }
    result
}

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Torsion angles of candidate `index >= 1`: a scrambled (Cranley-Patterson
/// shifted) Halton point per torsion mapped to `(-pi, pi]`. A pure function of
/// `(seed, index, torsion count)`, so it is independent of arrival order and of
/// any other candidate.
pub fn candidate_torsions(
    seed: u64,
    index: u64,
    torsion_count: usize,
) -> Result<Vec<f64>, ConformerError> {
    if index == 0 {
        return invalid("candidate 0 is the input conformer, not a sample");
    }
    if torsion_count > MAX_SAMPLED_TORSIONS {
        return invalid(format!(
            "at most {MAX_SAMPLED_TORSIONS} torsions are sampled"
        ));
    }
    let bases = primes(torsion_count);
    Ok(bases
        .iter()
        .enumerate()
        .map(|(j, &base)| {
            let shift =
                (splitmix64(seed ^ splitmix64(j as u64 + 1)) >> 11) as f64 / (1u64 << 53) as f64;
            let u = (radical_inverse(index, base) + shift).fract();
            // u in [0, 1) maps to an angle in (-pi, pi].
            std::f64::consts::PI - 2.0 * std::f64::consts::PI * u
        })
        .collect())
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConformerConfig {
    pub seed: u64,
    /// Candidates generated, including the input conformer as candidate 0.
    pub max_attempts: u64,
    /// Retention target; fewer retained is reported as a shortfall.
    pub target_count: usize,
    /// A candidate is a duplicate of a retained one below this symmetry-aware
    /// aligned RMSD (angstrom).
    pub rmsd_cutoff: f64,
    /// Pairs at least 3 bonds apart closer than this (angstrom) are clashes.
    pub min_nonbonded_distance: f64,
    /// Keep candidates within this many kcal/mol of the best valid candidate;
    /// `None` disables the filter. Needs a model.
    pub energy_window: Option<f64>,
    /// Graph automorphisms (see [`crate::rmsd::AutomorphismGroup`]); empty means
    /// identity only. Indices refer to `rmsd_atoms` positions when set.
    pub symmetry: Vec<Vec<usize>>,
    /// Atoms compared by the RMSD (e.g. heavy atoms); `None` is all atoms.
    pub rmsd_atoms: Option<Vec<usize>>,
}

impl Default for ConformerConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            max_attempts: 256,
            target_count: 16,
            rmsd_cutoff: 0.5,
            min_nonbonded_distance: 2.0,
            energy_window: None,
            symmetry: Vec::new(),
            rmsd_atoms: None,
        }
    }
}

impl ConformerConfig {
    pub fn validate(&self) -> Result<(), ConformerError> {
        if self.max_attempts == 0 || self.target_count == 0 {
            return invalid("max_attempts and target_count must be positive");
        }
        if !(self.rmsd_cutoff.is_finite() && self.rmsd_cutoff > 0.0) {
            return invalid("rmsd_cutoff must be finite and positive");
        }
        if !(self.min_nonbonded_distance.is_finite() && self.min_nonbonded_distance >= 0.0) {
            return invalid("min_nonbonded_distance must be finite and non-negative");
        }
        if self
            .energy_window
            .is_some_and(|w| !(w.is_finite() && w >= 0.0))
        {
            return invalid("energy_window must be finite and non-negative");
        }
        Ok(())
    }
}

/// One generated candidate. `index` is its identity; `coordinates` are in the
/// atom order of the input conformer.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub index: u64,
    pub torsions: Vec<f64>,
    pub coordinates: Vec<Vec3>,
    /// Model energy in kcal/mol when a model was supplied.
    pub energy: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingTermination {
    TargetReached,
    AttemptsExhausted,
}

/// Where every generated candidate went.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConformerReport {
    pub attempted: u64,
    pub invalid_non_finite: u64,
    pub invalid_clash: u64,
    /// Model evaluation failed (singular geometry); the candidate is dropped
    /// and counted, never repaired.
    pub model_failures: u64,
    pub rejected_energy: u64,
    pub duplicates: u64,
    pub retained: usize,
    /// Valid candidates that were never compared because the target had been
    /// reached; counted so that no attempted candidate is unaccounted for.
    pub skipped_after_target: u64,
    /// `target_count - retained`, zero when the target was reached.
    pub shortfall: usize,
    pub input_retained: bool,
    pub termination: SamplingTermination,
}

impl ConformerReport {
    /// Sum of every fate; always equals `attempted`.
    pub fn accounted(&self) -> u64 {
        self.invalid_non_finite
            + self.invalid_clash
            + self.model_failures
            + self.rejected_energy
            + self.duplicates
            + self.retained as u64
            + self.skipped_after_target
    }
}

/// The lowest model energy observed among the valid candidates of one call:
/// a sample-relative anchor, not a global optimum. Ties go to the lowest
/// candidate `index`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConformerReference {
    pub index: u64,
    /// Absolute [`MODEL_ID`] energy in kcal/mol.
    pub energy: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConformerSet {
    pub conformers: Vec<Candidate>,
    pub report: ConformerReport,
    /// Present only when a model was supplied and at least one valid candidate
    /// was evaluated. It may name a candidate that was not retained.
    pub reference: Option<ConformerReference>,
}

impl ConformerSet {
    /// Energy of the retained candidate `index` above [`Self::reference`], in
    /// kcal/mol. `None` without a reference, for a candidate that was not
    /// retained, or when the difference is not finite.
    pub fn relative_energy(&self, index: u64) -> Option<f64> {
        let reference = self.reference?;
        let energy = self.conformers.iter().find(|c| c.index == index)?.energy?;
        let relative = energy - reference.energy;
        relative.is_finite().then_some(relative)
    }
}

/// Every torsion joint must be a rotatable acyclic bridge of `topology`: the
/// bond `parent-child` exists, the atoms it moves are exactly one side of the
/// graph, and no other bond joins the moved and the fixed atoms. A joint on a
/// ring bond, or whose moving set cuts any other bond, would stretch bonds and
/// is rejected.
pub fn validate_joints(
    kinematics: &MolecularKinematics,
    topology: &MolecularTopology,
) -> Result<(), ConformerError> {
    let n = topology.atom_count();
    if kinematics.reference_coords().len() != n {
        return invalid("topology atom count differs from the kinematics");
    }
    for (k, joint) in kinematics.joints().iter().enumerate() {
        let (u, v) = (joint.parent_atom, joint.child_atom);
        if u >= n || v >= n || !topology.bonds().contains(&(u.min(v), u.max(v))) {
            return invalid(format!("torsion joint {k} is not a bond of the topology"));
        }
        let mut moved = vec![false; n];
        moved[v] = true;
        for &a in &joint.moving_atoms {
            if a >= n {
                return invalid(format!("torsion joint {k} moves an out-of-range atom"));
            }
            moved[a] = true;
        }
        if moved[u] {
            return invalid(format!("torsion joint {k} moves its own parent atom"));
        }
        for &(a, b) in topology.bonds() {
            let crosses = moved[a] != moved[b];
            let is_axis = (a, b) == (u.min(v), u.max(v));
            if crosses && !is_axis {
                return invalid(format!(
                    "torsion joint {k} would stretch bond {a}-{b} (a ring bond or an incomplete moving set)"
                ));
            }
            if is_axis && !crosses {
                return invalid(format!("torsion joint {k} is not a bridge"));
            }
        }
    }
    Ok(())
}

fn check_model(
    model: Option<&GeometryModel>,
    topology: &MolecularTopology,
) -> Result<(), ConformerError> {
    if let Some(m) = model {
        if m.topology() != topology {
            return invalid("the geometry model was built for a different bond graph");
        }
    }
    Ok(())
}

fn check_symmetry(
    atoms: &[usize],
    symmetry: &[Vec<usize>],
    n: usize,
) -> Result<(), ConformerError> {
    if atoms.is_empty() || atoms.iter().any(|&i| i >= n) {
        return invalid("rmsd_atoms is empty or out of range");
    }
    let mut seen = BTreeSet::new();
    if !atoms.iter().all(|a| seen.insert(*a)) {
        return invalid("rmsd_atoms repeats an atom");
    }
    for perm in symmetry {
        if perm.len() != atoms.len() {
            return invalid("a symmetry permutation has the wrong length");
        }
        let mut hit = vec![false; atoms.len()];
        for &j in perm {
            if j >= atoms.len() || std::mem::replace(&mut hit[j], true) {
                return invalid("a symmetry permutation is not a bijection");
            }
        }
    }
    Ok(())
}

/// Evaluate the torsion candidates `0..max_attempts` of `kinematics` (candidate
/// 0 is the unchanged input conformer) and retain a diverse valid subset.
///
/// The result is a pure function of the inputs. [`retain_diverse`] is the
/// order-independent selection stage; it is exposed so candidates computed
/// elsewhere, in any arrival order, give the same set.
pub fn sample_conformers(
    kinematics: &MolecularKinematics,
    topology: &MolecularTopology,
    model: Option<&GeometryModel>,
    config: &ConformerConfig,
) -> Result<ConformerSet, ConformerError> {
    config.validate()?;
    let n = kinematics.reference_coords().len();
    if topology.atom_count() != n {
        return invalid("topology atom count differs from the kinematics");
    }
    if model.is_some_and(|m| m.atom_count() != n) {
        return invalid("model atom count differs from the kinematics");
    }
    check_model(model, topology)?;
    validate_joints(kinematics, topology)?;
    if config.energy_window.is_some() && model.is_none() {
        return invalid("an energy window needs a geometry model");
    }
    let torsions = kinematics.joints().len();
    let mut candidates = Vec::new();
    for index in 0..config.max_attempts {
        let angles = if index == 0 {
            vec![0.0; torsions]
        } else {
            candidate_torsions(config.seed, index, torsions)?
        };
        let pose = Pose {
            translation: Vec3::ZERO,
            orientation: fd_core::UnitQuaternion::IDENTITY,
            torsions: angles.clone(),
        };
        let mut coordinates = vec![Vec3::ZERO; n];
        let applied = kinematics.apply_pose(&pose, &mut coordinates);
        candidates.push(Candidate {
            index,
            torsions: angles,
            coordinates: if applied.is_ok() {
                coordinates
            } else {
                Vec::new()
            },
            energy: None,
        });
    }
    retain_diverse(candidates, topology, model, config)
}

/// Validity, optional energy window and greedy diverse retention over
/// `candidates` in **any** order: they are processed by ascending `index`, so
/// the retained set is independent of arrival order. A duplicate index is an
/// error. An empty `coordinates` marks a candidate whose geometry could not be
/// built (counted as non-finite).
pub fn retain_diverse(
    mut candidates: Vec<Candidate>,
    topology: &MolecularTopology,
    model: Option<&GeometryModel>,
    config: &ConformerConfig,
) -> Result<ConformerSet, ConformerError> {
    config.validate()?;
    let n = topology.atom_count();
    // Everything that can reject the call is checked before any early exit.
    check_model(model, topology)?;
    if model.is_some_and(|m| m.atom_count() != n) {
        return invalid("model atom count differs from the topology");
    }
    if config.energy_window.is_some() && model.is_none() {
        return invalid("an energy window needs a geometry model");
    }
    let atoms: Vec<usize> = match &config.rmsd_atoms {
        Some(a) => a.clone(),
        None => (0..n).collect(),
    };
    let identity: Vec<Vec<usize>>;
    let symmetry: &[Vec<usize>] = if config.symmetry.is_empty() {
        identity = vec![(0..atoms.len()).collect()];
        &identity
    } else {
        &config.symmetry
    };
    check_symmetry(&atoms, symmetry, n)?;
    candidates.sort_by_key(|c| c.index);
    if candidates.windows(2).any(|w| w[0].index == w[1].index) {
        return invalid("duplicate candidate index");
    }
    let dist = topology.distances();
    let mut report = ConformerReport {
        attempted: candidates.len() as u64,
        invalid_non_finite: 0,
        invalid_clash: 0,
        model_failures: 0,
        rejected_energy: 0,
        duplicates: 0,
        retained: 0,
        skipped_after_target: 0,
        shortfall: 0,
        input_retained: false,
        termination: SamplingTermination::AttemptsExhausted,
    };
    // Validity first; energies for the survivors (same state, comparable).
    let mut valid = Vec::new();
    for mut c in candidates {
        // An incoming energy is never trusted: it is recomputed from the
        // coordinates by the model, or discarded when there is no model.
        c.energy = None;
        if c.coordinates.len() != n || !c.coordinates.iter().all(|p| p.is_finite()) {
            report.invalid_non_finite += 1;
            continue;
        }
        let mut clash = false;
        'pairs: for a in 0..n {
            for b in a + 1..n {
                let far = dist[a][b].is_none_or(|d| d >= 3);
                if far
                    && (c.coordinates[a] - c.coordinates[b]).norm() < config.min_nonbonded_distance
                {
                    clash = true;
                    break 'pairs;
                }
            }
        }
        if clash {
            report.invalid_clash += 1;
            continue;
        }
        if let Some(m) = model {
            let flat: Vec<f64> = c.coordinates.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
            match m.evaluate_terms(&flat, None) {
                Ok(t) => c.energy = Some(t.total()),
                Err(_) => {
                    report.model_failures += 1;
                    continue;
                }
            }
        }
        valid.push(c);
    }
    // `valid` is in ascending index order, so a strict `<` keeps the lowest
    // index on an exact tie.
    let mut reference: Option<ConformerReference> = None;
    for c in &valid {
        if let Some(energy) = c.energy {
            if reference.is_none_or(|r| energy < r.energy) {
                reference = Some(ConformerReference {
                    index: c.index,
                    energy,
                });
            }
        }
    }
    let best = reference.map_or(f64::INFINITY, |r| r.energy);
    let mut retained: Vec<Candidate> = Vec::new();
    let mut retained_points: Vec<Vec<Vec3>> = Vec::new();
    let valid_count = valid.len();
    for (position, c) in valid.into_iter().enumerate() {
        if retained.len() >= config.target_count {
            report.termination = SamplingTermination::TargetReached;
            report.skipped_after_target = (valid_count - position) as u64;
            break;
        }
        if let (Some(window), Some(e)) = (config.energy_window, c.energy) {
            if e > best + window {
                report.rejected_energy += 1;
                continue;
            }
        }
        let points: Vec<Vec3> = atoms.iter().map(|&i| c.coordinates[i]).collect();
        let mut duplicate = false;
        for kept in &retained_points {
            if symmetry_aligned_rmsd(kept, &points, symmetry)? < config.rmsd_cutoff {
                duplicate = true;
                break;
            }
        }
        if duplicate {
            report.duplicates += 1;
            continue;
        }
        if c.index == 0 {
            report.input_retained = true;
        }
        retained_points.push(points);
        retained.push(c);
    }
    if retained.len() >= config.target_count {
        report.termination = SamplingTermination::TargetReached;
    }
    report.retained = retained.len();
    report.shortfall = config.target_count.saturating_sub(retained.len());
    Ok(ConformerSet {
        conformers: retained,
        report,
        reference,
    })
}
