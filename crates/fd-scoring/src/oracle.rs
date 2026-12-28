//! Independent scoring differential oracle and diagnostic checks.
//!
//! This module provides step-by-step verification across four independent
//! axes without depending on `fd-chem` or external crates:
//! 1. Per-atom XS typing/feature snapshots and shortest-path intramolecular
//!    exclusion verification against declared bond/torsion graphs.
//! 2. Per-pair and per-term (`gauss1`, `gauss2`, `repulsion`, `hydrophobic`,
//!    `hydrogen_bond`, `total`) differential comparison against an independent
//!    analytic reference implementation.
//! 3. Central finite-difference Cartesian, `Pose::retract`, and `LocalChart`
//!    gradient verification with explicit nonsmooth boundary detection.
//! 4. Receptor grid node, trilinear interpolation, and hard 8 A cutoff
//!    residual statistics ([`ErrorDistribution`]).

use crate::{
    AtomSite, EvaluationMode, FixedChartObjective, MolecularSystem, PairTerms, PoseObjective,
    ReceptorGrid, ScorerSiteType, ScoringProfileId, VinaPairScorer, VinaWeights, XsSiteTemplate,
    XS_TYPE_COUNT,
};
use fd_core::{EvalError, Objective, Pose, Vec3};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::str::FromStr;

const HARD_CUTOFF_ANGSTROM: f64 = 8.0;

/// Residual summary statistics over a finite sample set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorDistribution {
    pub count: usize,
    pub max_abs_err: f64,
    pub rmse: f64,
    pub p95_abs_err: f64,
    pub worst_index: Option<usize>,
}

impl ErrorDistribution {
    /// Summarize absolute magnitudes of signed residuals `actual - expected`.
    pub fn from_residuals(residuals: &[f64]) -> Result<Self, EvalError> {
        if !residuals.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("residual sample"));
        }
        if residuals.is_empty() {
            return Ok(Self {
                count: 0,
                max_abs_err: 0.0,
                rmse: 0.0,
                p95_abs_err: 0.0,
                worst_index: None,
            });
        }
        let count = residuals.len();
        let mut abs_errors = Vec::with_capacity(count);
        let mut max_abs_err = -1.0_f64;
        let mut worst_index = 0_usize;
        let mut sum_sq = 0.0_f64;
        for (idx, &res) in residuals.iter().enumerate() {
            let abs = res.abs();
            abs_errors.push(abs);
            sum_sq += abs * abs;
            if abs > max_abs_err {
                max_abs_err = abs;
                worst_index = idx;
            }
        }
        abs_errors.sort_by(f64::total_cmp);
        let p95_rank = ((count as f64) * 0.95).ceil() as usize;
        let p95_abs_err = abs_errors[p95_rank.saturating_sub(1).min(count - 1)];
        let rmse = (sum_sq / count as f64).sqrt();
        if !max_abs_err.is_finite() || !rmse.is_finite() || !p95_abs_err.is_finite() {
            return Err(EvalError::NonFinite("error distribution statistic"));
        }
        Ok(Self {
            count,
            max_abs_err,
            rmse,
            p95_abs_err,
            worst_index: Some(worst_index),
        })
    }

    /// Summarize `actual[i] - expected[i]` elementwise.
    pub fn from_pairs(actual: &[f64], expected: &[f64]) -> Result<Self, EvalError> {
        if actual.len() != expected.len() {
            return Err(EvalError::Dimension {
                expected: expected.len(),
                actual: actual.len(),
            });
        }
        let residuals: Vec<f64> = actual.iter().zip(expected).map(|(a, b)| a - b).collect();
        Self::from_residuals(&residuals)
    }
}

/// Supported AutoDock 4 raw atom labels used by the oracle's independent typing
/// check (case-sensitive).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OracleAdLabel {
    C,
    A,
    N,
    O,
    P,
    S,
    H,
    F,
    I,
    NA,
    OA,
    SA,
    HD,
    Mg,
    Mn,
    Zn,
    Ca,
    Fe,
    Cl,
    Br,
    Si,
    At,
}

impl OracleAdLabel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::C => "C",
            Self::A => "A",
            Self::N => "N",
            Self::O => "O",
            Self::P => "P",
            Self::S => "S",
            Self::H => "H",
            Self::F => "F",
            Self::I => "I",
            Self::NA => "NA",
            Self::OA => "OA",
            Self::SA => "SA",
            Self::HD => "HD",
            Self::Mg => "Mg",
            Self::Mn => "Mn",
            Self::Zn => "Zn",
            Self::Ca => "Ca",
            Self::Fe => "Fe",
            Self::Cl => "Cl",
            Self::Br => "Br",
            Self::Si => "Si",
            Self::At => "At",
        }
    }

    pub const fn is_hydrogen(self) -> bool {
        matches!(self, Self::H | Self::HD)
    }

    pub const fn is_donor_hydrogen(self) -> bool {
        matches!(self, Self::HD)
    }

    /// Any element other than C and H is a heteroatom under `vina-xs-bb64e5e-v1`.
    pub const fn is_heteroatom(self) -> bool {
        !matches!(self, Self::C | Self::A | Self::H | Self::HD)
    }
}

impl FromStr for OracleAdLabel {
    type Err = EvalError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "C" => Ok(Self::C),
            "A" => Ok(Self::A),
            "N" => Ok(Self::N),
            "O" => Ok(Self::O),
            "P" => Ok(Self::P),
            "S" => Ok(Self::S),
            "H" => Ok(Self::H),
            "F" => Ok(Self::F),
            "I" => Ok(Self::I),
            "NA" => Ok(Self::NA),
            "OA" => Ok(Self::OA),
            "SA" => Ok(Self::SA),
            "HD" => Ok(Self::HD),
            "Mg" => Ok(Self::Mg),
            "Mn" => Ok(Self::Mn),
            "Zn" => Ok(Self::Zn),
            "Ca" => Ok(Self::Ca),
            "Fe" => Ok(Self::Fe),
            "Cl" => Ok(Self::Cl),
            "Br" => Ok(Self::Br),
            "Si" => Ok(Self::Si),
            "At" => Ok(Self::At),
            _ => Err(EvalError::InvalidInput("unsupported AD4 atom label")),
        }
    }
}

/// Independent atom declaration for typing and graph verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeclaredAtom {
    pub atom_index: usize,
    pub ad_label: OracleAdLabel,
}

/// Independent covalent bond declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeclaredBond {
    pub atom_a: usize,
    pub atom_b: usize,
    pub rotatable: bool,
}

/// Per-atom typing and feature snapshot comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct AtomTypingSnapshot {
    pub atom_index: usize,
    pub ad_label: OracleAdLabel,
    pub expected_xs: Option<ScorerSiteType>,
    pub actual_xs: Option<ScorerSiteType>,
    pub expected_radius: Option<f64>,
    pub actual_radius: Option<f64>,
    pub expected_hydrophobic: bool,
    pub actual_hydrophobic: bool,
    pub expected_donor: bool,
    pub actual_donor: bool,
    pub expected_acceptor: bool,
    pub actual_acceptor: bool,
    pub matches: bool,
    pub mismatch_reason: Option<String>,
}

/// Summary of per-atom XS typing and parameter verification against a declared
/// covalent bond graph.
#[derive(Clone, Debug, PartialEq)]
pub struct AtomTypingReport {
    pub profile: ScoringProfileId,
    pub total_atoms: usize,
    pub expected_active_sites: usize,
    pub actual_active_sites: usize,
    pub hydrogen_atoms: usize,
    pub snapshots: Vec<AtomTypingSnapshot>,
    pub mismatch_count: usize,
    pub passed: bool,
}

/// Independently derive the XS type from an AD4 label and bonded neighbor labels.
pub fn derive_expected_xs_type(
    ad_label: OracleAdLabel,
    neighbor_labels: &[OracleAdLabel],
) -> Option<ScorerSiteType> {
    let has_hetero = neighbor_labels.iter().any(|n| n.is_heteroatom());
    let has_hd = neighbor_labels.iter().any(|n| n.is_donor_hydrogen());
    Some(match ad_label {
        OracleAdLabel::C | OracleAdLabel::A => {
            if has_hetero {
                ScorerSiteType::CP
            } else {
                ScorerSiteType::CH
            }
        }
        OracleAdLabel::N => {
            if has_hd {
                ScorerSiteType::ND
            } else {
                ScorerSiteType::NP
            }
        }
        OracleAdLabel::NA => {
            if has_hd {
                ScorerSiteType::NDA
            } else {
                ScorerSiteType::NA
            }
        }
        OracleAdLabel::O => {
            if has_hd {
                ScorerSiteType::OD
            } else {
                ScorerSiteType::OP
            }
        }
        OracleAdLabel::OA => {
            if has_hd {
                ScorerSiteType::ODA
            } else {
                ScorerSiteType::OA
            }
        }
        OracleAdLabel::S | OracleAdLabel::SA => ScorerSiteType::SP,
        OracleAdLabel::P => ScorerSiteType::PP,
        OracleAdLabel::F => ScorerSiteType::FH,
        OracleAdLabel::Cl => ScorerSiteType::ClH,
        OracleAdLabel::Br => ScorerSiteType::BrH,
        OracleAdLabel::I => ScorerSiteType::IH,
        OracleAdLabel::Si => ScorerSiteType::Si,
        OracleAdLabel::At => ScorerSiteType::At,
        OracleAdLabel::Mg
        | OracleAdLabel::Mn
        | OracleAdLabel::Zn
        | OracleAdLabel::Ca
        | OracleAdLabel::Fe => ScorerSiteType::MetD,
        OracleAdLabel::H | OracleAdLabel::HD => return None,
    })
}

/// Independent profile parameter table: `(radius_angstrom, hydrophobic, donor, acceptor)`.
pub fn oracle_probe_parameters(
    profile: ScoringProfileId,
    site_type: ScorerSiteType,
) -> (f64, bool, bool, bool) {
    use crate::ScorerProfileId::{Vina, Vinardo};
    use ScorerSiteType as T;
    let radius = match (profile, site_type) {
        (Vina, T::CH | T::CP) => 1.9,
        (Vinardo, T::CH | T::CP) => 2.0,
        (Vina, T::NP | T::ND | T::NA | T::NDA) => 1.8,
        (Vinardo, T::NP | T::ND | T::NA | T::NDA) => 1.7,
        (Vina, T::OP | T::OD | T::OA | T::ODA) => 1.7,
        (Vinardo, T::OP | T::OD | T::OA | T::ODA) => 1.6,
        (_, T::SP | T::BrH) => 2.0,
        (_, T::PP) => 2.1,
        (_, T::FH) => 1.5,
        (_, T::ClH) => 1.8,
        (_, T::IH | T::Si) => 2.2,
        (_, T::At) => 2.3,
        (_, T::MetD) => 1.2,
    };
    let hydrophobic = matches!(site_type, T::CH | T::FH | T::ClH | T::BrH | T::IH);
    let donor = matches!(site_type, T::ND | T::NDA | T::OD | T::ODA | T::MetD);
    let acceptor = matches!(site_type, T::NA | T::NDA | T::OA | T::ODA);
    (radius, hydrophobic, donor, acceptor)
}

type GraphIndexAndAdjacency = (BTreeMap<usize, usize>, Vec<Vec<(usize, bool)>>);

fn build_validated_graph(
    atoms: &[DeclaredAtom],
    bonds: &[DeclaredBond],
) -> Result<GraphIndexAndAdjacency, EvalError> {
    if atoms.is_empty() {
        return Err(EvalError::InvalidInput(
            "declared atom list must not be empty",
        ));
    }
    let mut index_to_slot = BTreeMap::new();
    for (slot, atom) in atoms.iter().enumerate() {
        if index_to_slot.insert(atom.atom_index, slot).is_some() {
            return Err(EvalError::InvalidInput("duplicate declared atom index"));
        }
    }
    let mut adjacency = vec![Vec::new(); atoms.len()];
    let mut seen_bonds = BTreeSet::new();
    for bond in bonds {
        let Some(&slot_a) = index_to_slot.get(&bond.atom_a) else {
            return Err(EvalError::InvalidInput(
                "bond references unknown atom index",
            ));
        };
        let Some(&slot_b) = index_to_slot.get(&bond.atom_b) else {
            return Err(EvalError::InvalidInput(
                "bond references unknown atom index",
            ));
        };
        if slot_a == slot_b {
            return Err(EvalError::InvalidInput("self-bond in declared bond graph"));
        }
        let ordered = (slot_a.min(slot_b), slot_a.max(slot_b));
        if !seen_bonds.insert(ordered) {
            return Err(EvalError::InvalidInput("duplicate bond in declared graph"));
        }
        adjacency[slot_a].push((slot_b, bond.rotatable));
        adjacency[slot_b].push((slot_a, bond.rotatable));
    }
    Ok((index_to_slot, adjacency))
}

/// Verify every atom's derived XS type, radius, hydrophobicity, donor, and
/// acceptor flags against a slice of `XsSiteTemplate`s produced by preparation.
pub fn verify_atom_typing_snapshots(
    profile: ScoringProfileId,
    atoms: &[DeclaredAtom],
    bonds: &[DeclaredBond],
    sites: &[XsSiteTemplate],
) -> Result<AtomTypingReport, EvalError> {
    let (index_to_slot, adjacency) = build_validated_graph(atoms, bonds)?;
    let mut site_by_atom = BTreeMap::new();
    let mut site_order = Vec::with_capacity(sites.len());
    for (pos, site) in sites.iter().enumerate() {
        if !index_to_slot.contains_key(&site.atom_index) {
            return Err(EvalError::InvalidInput(
                "XS site references unknown atom index",
            ));
        }
        if site_by_atom.insert(site.atom_index, (pos, site)).is_some() {
            return Err(EvalError::InvalidInput("duplicate atom index in XS sites"));
        }
        site_order.push(site.atom_index);
    }

    let mut snapshots = Vec::with_capacity(atoms.len());
    let mut expected_active_order = Vec::new();
    let mut hydrogen_atoms = 0_usize;
    let mut mismatch_count = 0_usize;

    for (slot, atom) in atoms.iter().enumerate() {
        let neighbor_labels: Vec<OracleAdLabel> = adjacency[slot]
            .iter()
            .map(|&(nbr_slot, _)| atoms[nbr_slot].ad_label)
            .collect();
        let expected_xs = derive_expected_xs_type(atom.ad_label, &neighbor_labels);
        if atom.ad_label.is_hydrogen() {
            hydrogen_atoms += 1;
        }
        if expected_xs.is_some() {
            expected_active_order.push(atom.atom_index);
        }
        let expected_params = expected_xs.map(|xs| oracle_probe_parameters(profile, xs));

        let actual_entry = site_by_atom.get(&atom.atom_index).copied();
        let actual_xs = actual_entry
            .and_then(|(_, s)| ScorerSiteType::ALL.get(usize::from(s.xs_type_id)).copied());
        let actual_radius = actual_entry.map(|(_, s)| s.radius_angstrom);
        let actual_hydrophobic = actual_entry.is_some_and(|(_, s)| s.hydrophobic);
        let actual_donor = actual_entry.is_some_and(|(_, s)| s.donor);
        let actual_acceptor = actual_entry.is_some_and(|(_, s)| s.acceptor);

        let mismatch_reason = match (expected_params, actual_entry) {
            (None, None) => None,
            (None, Some(_)) => Some("hydrogen atom should not have an XS pair site".to_owned()),
            (Some(_), None) => Some("missing XS site for non-hydrogen atom".to_owned()),
            (Some((exp_r, exp_h, exp_d, exp_a)), Some((_, s))) => {
                if actual_xs != expected_xs {
                    Some(format!(
                        "XS type mismatch: expected {:?}, got {:?} (id={})",
                        expected_xs, actual_xs, s.xs_type_id
                    ))
                } else if !s.radius_angstrom.is_finite()
                    || (s.radius_angstrom - exp_r).abs() > 1e-12
                {
                    Some(format!(
                        "radius mismatch: expected {exp_r}, got {}",
                        s.radius_angstrom
                    ))
                } else if s.hydrophobic != exp_h || s.donor != exp_d || s.acceptor != exp_a {
                    Some(format!(
                        "feature flag mismatch: expected (h={exp_h}, d={exp_d}, a={exp_a}), got (h={}, d={}, a={})",
                        s.hydrophobic, s.donor, s.acceptor
                    ))
                } else {
                    None
                }
            }
        };
        let matches = mismatch_reason.is_none();
        if !matches {
            mismatch_count += 1;
        }
        snapshots.push(AtomTypingSnapshot {
            atom_index: atom.atom_index,
            ad_label: atom.ad_label,
            expected_xs,
            actual_xs,
            expected_radius: expected_params.map(|p| p.0),
            actual_radius,
            expected_hydrophobic: expected_params.is_some_and(|p| p.1),
            actual_hydrophobic,
            expected_donor: expected_params.is_some_and(|p| p.2),
            actual_donor,
            expected_acceptor: expected_params.is_some_and(|p| p.3),
            actual_acceptor,
            matches,
            mismatch_reason,
        });
    }

    let order_matches = expected_active_order == site_order;
    let passed = mismatch_count == 0 && order_matches;
    Ok(AtomTypingReport {
        profile,
        total_atoms: atoms.len(),
        expected_active_sites: expected_active_order.len(),
        actual_active_sites: sites.len(),
        hydrogen_atoms,
        snapshots,
        mismatch_count,
        passed,
    })
}

/// Diagnostic record for one intramolecular XS-site pair `(site_a, site_b)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntraPairDiagnostic {
    pub site_pair: (usize, usize),
    pub atom_pair: (usize, usize),
    pub shortest_path: Option<usize>,
    pub within_14: bool,
    pub same_rigid_fragment: bool,
    pub fixed_distance_torsion_axis: bool,
    pub expected_included: bool,
    pub actual_included: bool,
}

/// Verification of `MolecularSystem::intra_pairs` against independent shortest-path
/// (1-2, 1-3, 1-4), rigid-fragment, and torsion-axis fixed-distance rules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntraExclusionReport {
    pub total_site_pairs: usize,
    pub expected_included_count: usize,
    pub actual_included_count: usize,
    pub excluded_12_13_14_count: usize,
    pub excluded_same_fragment_count: usize,
    pub excluded_fixed_axis_count: usize,
    pub missing_pairs: Vec<(usize, usize)>,
    pub unexpected_pairs: Vec<(usize, usize)>,
    pub pair_diagnostics: Vec<IntraPairDiagnostic>,
    pub passed: bool,
}

/// Verify `system.intra_pairs` against the declared covalent bond graph and
/// torsion joints in `system.kinematics`.
pub fn verify_intra_exclusions(
    atoms: &[DeclaredAtom],
    bonds: &[DeclaredBond],
    system: &MolecularSystem,
) -> Result<IntraExclusionReport, EvalError> {
    system.validate()?;
    let (index_to_slot, adjacency) = build_validated_graph(atoms, bonds)?;
    for site in &system.ligand_sites {
        if !index_to_slot.contains_key(&site.atom_index) {
            return Err(EvalError::InvalidInput(
                "ligand site references unknown atom index",
            ));
        }
    }

    let n = atoms.len();
    // All-pairs shortest bond path distances by BFS.
    let mut dist = vec![vec![None; n]; n];
    for (start, row) in dist.iter_mut().enumerate() {
        let mut queue = VecDeque::new();
        row[start] = Some(0);
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            let d = row[u].unwrap_or(0);
            for &(v, _) in &adjacency[u] {
                if row[v].is_none() {
                    row[v] = Some(d + 1);
                    queue.push_back(v);
                }
            }
        }
    }

    // Rigid fragment connected components (removing rotatable bonds).
    let mut fragment = vec![None; n];
    let mut next_frag = 0_usize;
    for start in 0..n {
        if fragment[start].is_some() {
            continue;
        }
        let mut stack = vec![start];
        fragment[start] = Some(next_frag);
        while let Some(u) = stack.pop() {
            for &(v, rotatable) in &adjacency[u] {
                if !rotatable && fragment[v].is_none() {
                    fragment[v] = Some(next_frag);
                    stack.push(v);
                }
            }
        }
        next_frag += 1;
    }

    let actual_set: BTreeSet<(usize, usize)> = system.intra_pairs.iter().copied().collect();
    let joints = system.kinematics.joints();
    let mut pair_diagnostics = Vec::new();
    let mut missing_pairs = Vec::new();
    let mut unexpected_pairs = Vec::new();
    let mut expected_included_count = 0_usize;
    let mut excluded_12_13_14_count = 0_usize;
    let mut excluded_same_fragment_count = 0_usize;
    let mut excluded_fixed_axis_count = 0_usize;

    let site_count = system.ligand_sites.len();
    for a in 0..site_count {
        let atom_a = system.ligand_sites[a].atom_index;
        let slot_a = index_to_slot[&atom_a];
        for (b, site_b) in system.ligand_sites.iter().enumerate().skip(a + 1) {
            let atom_b = site_b.atom_index;
            let slot_b = index_to_slot[&atom_b];
            let shortest_path = dist[slot_a][slot_b];
            let within_14 = shortest_path.is_some_and(|d| d <= 3);
            let same_rigid_fragment = fragment[slot_a] == fragment[slot_b];
            let movable = joints.iter().any(|j| {
                let ma = j.moving_atoms.contains(&atom_a);
                let mb = j.moving_atoms.contains(&atom_b);
                let on_a = atom_a == j.parent_atom || atom_a == j.child_atom;
                let on_b = atom_b == j.parent_atom || atom_b == j.child_atom;
                ma != mb && !on_a && !on_b
            });
            let fixed_distance_torsion_axis = !movable;
            let expected_included =
                !within_14 && !same_rigid_fragment && !fixed_distance_torsion_axis;
            let actual_included = actual_set.contains(&(a, b));

            if within_14 {
                excluded_12_13_14_count += 1;
            }
            if same_rigid_fragment {
                excluded_same_fragment_count += 1;
            }
            if fixed_distance_torsion_axis {
                excluded_fixed_axis_count += 1;
            }
            if expected_included {
                expected_included_count += 1;
            }
            if expected_included && !actual_included {
                missing_pairs.push((a, b));
            } else if !expected_included && actual_included {
                unexpected_pairs.push((a, b));
            }

            pair_diagnostics.push(IntraPairDiagnostic {
                site_pair: (a, b),
                atom_pair: (atom_a, atom_b),
                shortest_path,
                within_14,
                same_rigid_fragment,
                fixed_distance_torsion_axis,
                expected_included,
                actual_included,
            });
        }
    }

    let passed = missing_pairs.is_empty() && unexpected_pairs.is_empty();
    Ok(IntraExclusionReport {
        total_site_pairs: pair_diagnostics.len(),
        expected_included_count,
        actual_included_count: system.intra_pairs.len(),
        excluded_12_13_14_count,
        excluded_same_fragment_count,
        excluded_fixed_axis_count,
        missing_pairs,
        unexpected_pairs,
        pair_diagnostics,
        passed,
    })
}

/// Whether a pair belongs to receptor-ligand or intramolecular ligand scoring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairInteractionKind {
    Intermolecular,
    Intramolecular,
}

/// Five empirical pair terms plus total energy (either values, weighted sums,
/// or differences).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TermDecompositionDiff {
    pub gauss1: f64,
    pub gauss2: f64,
    pub repulsion: f64,
    pub hydrophobic: f64,
    pub hydrogen_bond: f64,
    pub total: f64,
}

impl TermDecompositionDiff {
    fn from_terms(terms: PairTerms, total: f64) -> Self {
        Self {
            gauss1: terms.gauss1,
            gauss2: terms.gauss2,
            repulsion: terms.repulsion,
            hydrophobic: terms.hydrophobic,
            hydrogen_bond: terms.hydrogen_bond,
            total,
        }
    }

    fn weighted(terms: PairTerms, w: VinaWeights) -> Self {
        let weighted = PairTerms {
            gauss1: terms.gauss1 * w.gauss1,
            gauss2: terms.gauss2 * w.gauss2,
            repulsion: terms.repulsion * w.repulsion,
            hydrophobic: terms.hydrophobic * w.hydrophobic,
            hydrogen_bond: terms.hydrogen_bond * w.hydrogen_bond,
        };
        let total = weighted.gauss1
            + weighted.gauss2
            + weighted.repulsion
            + weighted.hydrophobic
            + weighted.hydrogen_bond;
        Self::from_terms(weighted, total)
    }

    fn diff(scorer: Self, oracle: Self) -> Self {
        Self {
            gauss1: scorer.gauss1 - oracle.gauss1,
            gauss2: scorer.gauss2 - oracle.gauss2,
            repulsion: scorer.repulsion - oracle.repulsion,
            hydrophobic: scorer.hydrophobic - oracle.hydrophobic,
            hydrogen_bond: scorer.hydrogen_bond - oracle.hydrogen_bond,
            total: scorer.total - oracle.total,
        }
    }

    fn add(self, other: Self) -> Self {
        Self {
            gauss1: self.gauss1 + other.gauss1,
            gauss2: self.gauss2 + other.gauss2,
            repulsion: self.repulsion + other.repulsion,
            hydrophobic: self.hydrophobic + other.hydrophobic,
            hydrogen_bond: self.hydrogen_bond + other.hydrogen_bond,
            total: self.total + other.total,
        }
    }

    fn max_abs(self, other: Self) -> Self {
        Self {
            gauss1: self.gauss1.max(other.gauss1.abs()),
            gauss2: self.gauss2.max(other.gauss2.abs()),
            repulsion: self.repulsion.max(other.repulsion.abs()),
            hydrophobic: self.hydrophobic.max(other.hydrophobic.abs()),
            hydrogen_bond: self.hydrogen_bond.max(other.hydrogen_bond.abs()),
            total: self.total.max(other.total.abs()),
        }
    }
}

/// Per-pair differential record comparing [`VinaPairScorer`] against the
/// independent oracle equations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairDiffRecord {
    pub kind: PairInteractionKind,
    pub left_atom_index: usize,
    pub right_atom_index: usize,
    pub center_distance: f64,
    pub surface_distance: f64,
    pub within_cutoff: bool,
    pub scorer_terms: PairTerms,
    pub oracle_terms: PairTerms,
    pub scorer_weighted: TermDecompositionDiff,
    pub oracle_weighted: TermDecompositionDiff,
    pub unweighted_diff: TermDecompositionDiff,
    pub weighted_diff: TermDecompositionDiff,
    pub gradient_left_err: f64,
    pub gradient_right_err: f64,
}

#[derive(Clone, Copy, Debug)]
struct OraclePairEval {
    center_distance: f64,
    surface_distance: f64,
    within_cutoff: bool,
    terms: PairTerms,
    energy: f64,
    gradient_left: Vec3,
    gradient_right: Vec3,
}

fn oracle_ramp(d: f64, full: f64, zero: f64) -> (f64, f64) {
    if d <= full {
        (1.0, 0.0)
    } else if d >= zero {
        (0.0, 0.0)
    } else {
        let span = zero - full;
        ((zero - d) / span, -1.0 / span)
    }
}

fn oracle_evaluate_pair_at(
    profile: ScoringProfileId,
    weights: VinaWeights,
    left: &AtomSite,
    right: &AtomSite,
) -> Result<OraclePairEval, EvalError> {
    left.validate()?;
    right.validate()?;
    if ![
        weights.gauss1,
        weights.gauss2,
        weights.repulsion,
        weights.hydrophobic,
        weights.hydrogen_bond,
    ]
    .iter()
    .all(|w| w.is_finite())
    {
        return Err(EvalError::NonFinite("pair weights"));
    }
    let delta = left.position - right.position;
    let r = (delta.x * delta.x + delta.y * delta.y + delta.z * delta.z).sqrt();
    if !r.is_finite() {
        return Err(EvalError::NonFinite("pair distance"));
    }
    if r == 0.0 {
        return Err(EvalError::SingularGeometry(
            "coincident atom centers have no defined radial gradient",
        ));
    }
    let d = r - left.radius_angstrom - right.radius_angstrom;
    if r >= HARD_CUTOFF_ANGSTROM {
        return Ok(OraclePairEval {
            center_distance: r,
            surface_distance: d,
            within_cutoff: false,
            terms: PairTerms::default(),
            energy: 0.0,
            gradient_left: Vec3::ZERO,
            gradient_right: Vec3::ZERO,
        });
    }

    let (g1_w, g2_present, hy_full, hy_zero, hb_full, hb_zero) = match profile {
        ScoringProfileId::Vina => (0.5, true, 0.5, 1.5, -0.7, 0.0),
        ScoringProfileId::Vinardo => (0.8, false, 0.0, 2.5, -0.6, 0.0),
    };

    let gauss1 = (-(d / g1_w).powi(2)).exp();
    let d_gauss1 = -2.0 * d / (g1_w * g1_w) * gauss1;

    let (gauss2, d_gauss2) = if g2_present {
        let x2 = d - 3.0;
        let g2 = (-(x2 / 2.0).powi(2)).exp();
        (g2, -2.0 * x2 / 4.0 * g2)
    } else {
        (0.0, 0.0)
    };

    let (repulsion, d_repulsion) = if d < 0.0 {
        (d * d, 2.0 * d)
    } else {
        (0.0, 0.0)
    };

    let (hydrophobic, d_hydrophobic) = if left.hydrophobic && right.hydrophobic {
        oracle_ramp(d, hy_full, hy_zero)
    } else {
        (0.0, 0.0)
    };

    let (hydrogen_bond, d_hydrogen_bond) =
        if (left.donor && right.acceptor) || (right.donor && left.acceptor) {
            oracle_ramp(d, hb_full, hb_zero)
        } else {
            (0.0, 0.0)
        };

    let terms = PairTerms {
        gauss1,
        gauss2,
        repulsion,
        hydrophobic,
        hydrogen_bond,
    };
    let energy = gauss1 * weights.gauss1
        + gauss2 * weights.gauss2
        + repulsion * weights.repulsion
        + hydrophobic * weights.hydrophobic
        + hydrogen_bond * weights.hydrogen_bond;
    let d_energy_dr = d_gauss1 * weights.gauss1
        + d_gauss2 * weights.gauss2
        + d_repulsion * weights.repulsion
        + d_hydrophobic * weights.hydrophobic
        + d_hydrogen_bond * weights.hydrogen_bond;
    let unit = Vec3::new(delta.x / r, delta.y / r, delta.z / r);
    let gradient_left = unit * d_energy_dr;
    if !energy.is_finite() || !gradient_left.is_finite() {
        return Err(EvalError::NonFinite("oracle pair energy or gradient"));
    }
    Ok(OraclePairEval {
        center_distance: r,
        surface_distance: d,
        within_cutoff: true,
        terms,
        energy,
        gradient_left,
        gradient_right: -gradient_left,
    })
}

fn oracle_energy_at_distance(
    profile: ScoringProfileId,
    weights: VinaWeights,
    r: f64,
    left: &AtomSite,
    right: &AtomSite,
) -> Result<f64, EvalError> {
    if !r.is_finite() || r < 0.0 {
        return Err(EvalError::InvalidInput(
            "distance must be finite and non-negative",
        ));
    }
    if r >= HARD_CUTOFF_ANGSTROM {
        return Ok(0.0);
    }
    let d = r - left.radius_angstrom - right.radius_angstrom;
    let (g1_w, g2_present, hy_full, hy_zero, hb_full, hb_zero) = match profile {
        ScoringProfileId::Vina => (0.5, true, 0.5, 1.5, -0.7, 0.0),
        ScoringProfileId::Vinardo => (0.8, false, 0.0, 2.5, -0.6, 0.0),
    };
    let gauss1 = (-(d / g1_w).powi(2)).exp();
    let gauss2 = if g2_present {
        (-((d - 3.0) / 2.0).powi(2)).exp()
    } else {
        0.0
    };
    let repulsion = if d < 0.0 { d * d } else { 0.0 };
    let hydrophobic = if left.hydrophobic && right.hydrophobic {
        oracle_ramp(d, hy_full, hy_zero).0
    } else {
        0.0
    };
    let hydrogen_bond = if (left.donor && right.acceptor) || (right.donor && left.acceptor) {
        oracle_ramp(d, hb_full, hb_zero).0
    } else {
        0.0
    };
    Ok(gauss1 * weights.gauss1
        + gauss2 * weights.gauss2
        + repulsion * weights.repulsion
        + hydrophobic * weights.hydrophobic
        + hydrogen_bond * weights.hydrogen_bond)
}

/// Compare [`VinaPairScorer`] on a single pair against the independent oracle.
pub fn compare_pair_decomposition(
    scorer: &VinaPairScorer,
    kind: PairInteractionKind,
    left_atom_index: usize,
    left: &AtomSite,
    right_atom_index: usize,
    right: &AtomSite,
) -> Result<PairDiffRecord, EvalError> {
    let profile = scorer.profile();
    let actual = scorer.evaluate_profile_pair(profile, left, right)?;
    let oracle = oracle_evaluate_pair_at(profile, scorer.weights, left, right)?;
    let scorer_weighted = TermDecompositionDiff::weighted(actual.terms, scorer.weights);
    let oracle_weighted = TermDecompositionDiff::weighted(oracle.terms, scorer.weights);
    let unweighted_diff = TermDecompositionDiff::diff(
        TermDecompositionDiff::from_terms(actual.terms, actual.energy),
        TermDecompositionDiff::from_terms(oracle.terms, oracle.energy),
    );
    let weighted_diff = TermDecompositionDiff::diff(scorer_weighted, oracle_weighted);
    Ok(PairDiffRecord {
        kind,
        left_atom_index,
        right_atom_index,
        center_distance: oracle.center_distance,
        surface_distance: oracle.surface_distance,
        within_cutoff: oracle.within_cutoff,
        scorer_terms: actual.terms,
        oracle_terms: oracle.terms,
        scorer_weighted,
        oracle_weighted,
        unweighted_diff,
        weighted_diff,
        gradient_left_err: (actual.gradient_left - oracle.gradient_left).norm(),
        gradient_right_err: (actual.gradient_right - oracle.gradient_right).norm(),
    })
}

/// Full molecular per-pair and per-term differential comparison at one `Pose`.
#[derive(Clone, Debug, PartialEq)]
pub struct SystemDecompositionDiff {
    pub profile: ScoringProfileId,
    pub total_inter_pairs: usize,
    pub active_inter_pairs: usize,
    pub total_intra_pairs: usize,
    pub active_intra_pairs: usize,
    pub inter_scorer_total: f64,
    pub inter_oracle_total: f64,
    pub intra_scorer_total: f64,
    pub intra_oracle_total: f64,
    pub box_penalty_scorer: f64,
    pub box_penalty_oracle: f64,
    pub objective_scorer: f64,
    pub objective_oracle: f64,
    /// Scorer-side sums before weighting, including terms with zero weights.
    pub inter_raw_terms: PairTerms,
    pub intra_raw_terms: PairTerms,
    pub inter_weighted_terms_oracle: TermDecompositionDiff,
    pub intra_weighted_terms_oracle: TermDecompositionDiff,
    pub max_unweighted_term_abs_err: TermDecompositionDiff,
    pub max_weighted_term_abs_err: TermDecompositionDiff,
    pub pair_energy_error: ErrorDistribution,
    pub pair_gradient_error: ErrorDistribution,
    pub atom_gradient_error: ErrorDistribution,
    pub worst_pair: Option<PairDiffRecord>,
}

/// Compare every intermolecular and intramolecular pair, per-term breakdown,
/// box penalty, objective total, and atom gradients of `system.evaluate_direct`
/// against the independent oracle.
pub fn compare_system_decomposition(
    system: &MolecularSystem,
    pose: &Pose,
) -> Result<SystemDecompositionDiff, EvalError> {
    let eval = system.evaluate_direct(pose)?;
    let atom_count = system.kinematics.reference_coords().len();
    let mut coords = vec![Vec3::ZERO; atom_count];
    system.kinematics.apply_pose(pose, &mut coords)?;

    let mut oracle_atom_gradients = vec![Vec3::ZERO; atom_count];
    let mut inter_oracle_total = 0.0_f64;
    let mut intra_oracle_total = 0.0_f64;
    let mut box_penalty_oracle = 0.0_f64;
    let mut inter_raw_terms = PairTerms::default();
    let mut intra_raw_terms = PairTerms::default();
    let accumulate = |sum: &mut PairTerms, t: PairTerms| {
        sum.gauss1 += t.gauss1;
        sum.gauss2 += t.gauss2;
        sum.repulsion += t.repulsion;
        sum.hydrophobic += t.hydrophobic;
        sum.hydrogen_bond += t.hydrogen_bond;
    };
    let mut inter_weighted_terms = TermDecompositionDiff::default();
    let mut intra_weighted_terms = TermDecompositionDiff::default();
    let mut max_unweighted = TermDecompositionDiff::default();
    let mut max_weighted = TermDecompositionDiff::default();

    let mut pair_energy_residuals = Vec::new();
    let mut pair_grad_residuals = Vec::new();
    let mut worst_pair: Option<PairDiffRecord> = None;
    let mut worst_pair_err = -1.0_f64;

    let mut total_inter_pairs = 0_usize;
    let mut active_inter_pairs = 0_usize;
    let mut total_intra_pairs = 0_usize;
    let mut active_intra_pairs = 0_usize;

    for ligand in &system.ligand_sites {
        let pos = coords[ligand.atom_index];
        let left = ligand.site_at(pos);
        for (rec_pos, receptor) in &system.receptor_sites {
            total_inter_pairs += 1;
            let right = receptor.site_at(*rec_pos);
            let record = compare_pair_decomposition(
                &system.scorer,
                PairInteractionKind::Intermolecular,
                ligand.atom_index,
                &left,
                receptor.atom_index,
                &right,
            )?;
            if record.within_cutoff {
                active_inter_pairs += 1;
            }
            accumulate(&mut inter_raw_terms, record.scorer_terms);
            inter_oracle_total += record.oracle_weighted.total;
            inter_weighted_terms = inter_weighted_terms.add(record.oracle_weighted);
            max_unweighted = max_unweighted.max_abs(record.unweighted_diff);
            max_weighted = max_weighted.max_abs(record.weighted_diff);
            pair_energy_residuals.push(record.weighted_diff.total);
            let grad_err = record.gradient_left_err.max(record.gradient_right_err);
            pair_grad_residuals.push(grad_err);
            if record.weighted_diff.total.abs() > worst_pair_err {
                worst_pair_err = record.weighted_diff.total.abs();
                worst_pair = Some(record);
            }
            let oracle_pair = oracle_evaluate_pair_at(
                system.scoring_profile(),
                system.scorer.weights,
                &left,
                &right,
            )?;
            oracle_atom_gradients[ligand.atom_index] =
                oracle_atom_gradients[ligand.atom_index] + oracle_pair.gradient_left;
        }
        let (box_e, box_g) = system.search_box.penalty(pos);
        box_penalty_oracle += box_e;
        oracle_atom_gradients[ligand.atom_index] = oracle_atom_gradients[ligand.atom_index] + box_g;
    }

    for &(a, b) in &system.intra_pairs {
        total_intra_pairs += 1;
        let left_tmpl = &system.ligand_sites[a];
        let right_tmpl = &system.ligand_sites[b];
        let left = left_tmpl.site_at(coords[left_tmpl.atom_index]);
        let right = right_tmpl.site_at(coords[right_tmpl.atom_index]);
        let record = compare_pair_decomposition(
            &system.scorer,
            PairInteractionKind::Intramolecular,
            left_tmpl.atom_index,
            &left,
            right_tmpl.atom_index,
            &right,
        )?;
        if record.within_cutoff {
            active_intra_pairs += 1;
        }
        accumulate(&mut intra_raw_terms, record.scorer_terms);
        intra_oracle_total += record.oracle_weighted.total;
        intra_weighted_terms = intra_weighted_terms.add(record.oracle_weighted);
        max_unweighted = max_unweighted.max_abs(record.unweighted_diff);
        max_weighted = max_weighted.max_abs(record.weighted_diff);
        pair_energy_residuals.push(record.weighted_diff.total);
        let grad_err = record.gradient_left_err.max(record.gradient_right_err);
        pair_grad_residuals.push(grad_err);
        if record.weighted_diff.total.abs() > worst_pair_err {
            worst_pair_err = record.weighted_diff.total.abs();
            worst_pair = Some(record);
        }
        let oracle_pair = oracle_evaluate_pair_at(
            system.scoring_profile(),
            system.scorer.weights,
            &left,
            &right,
        )?;
        oracle_atom_gradients[left_tmpl.atom_index] =
            oracle_atom_gradients[left_tmpl.atom_index] + oracle_pair.gradient_left;
        oracle_atom_gradients[right_tmpl.atom_index] =
            oracle_atom_gradients[right_tmpl.atom_index] + oracle_pair.gradient_right;
    }

    let atom_grad_residuals: Vec<f64> = eval
        .atom_gradients
        .iter()
        .zip(&oracle_atom_gradients)
        .map(|(&a, &b)| (a - b).norm())
        .collect();

    Ok(SystemDecompositionDiff {
        profile: system.scoring_profile(),
        total_inter_pairs,
        active_inter_pairs,
        total_intra_pairs,
        active_intra_pairs,
        inter_scorer_total: eval.breakdown.intermolecular,
        inter_oracle_total,
        intra_scorer_total: eval.breakdown.intramolecular,
        intra_oracle_total,
        box_penalty_scorer: eval.breakdown.box_penalty,
        box_penalty_oracle,
        objective_scorer: eval.breakdown.search_objective,
        objective_oracle: inter_oracle_total + intra_oracle_total + box_penalty_oracle,
        inter_raw_terms,
        intra_raw_terms,
        inter_weighted_terms_oracle: inter_weighted_terms,
        intra_weighted_terms_oracle: intra_weighted_terms,
        max_unweighted_term_abs_err: max_unweighted,
        max_weighted_term_abs_err: max_weighted,
        pair_energy_error: ErrorDistribution::from_residuals(&pair_energy_residuals)?,
        pair_gradient_error: ErrorDistribution::from_residuals(&pair_grad_residuals)?,
        atom_gradient_error: ErrorDistribution::from_residuals(&atom_grad_residuals)?,
        worst_pair,
    })
}

/// Nonsmooth boundary encountered within a finite-difference stencil.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NonsmoothReason {
    CoincidentCenters { pair: (usize, usize) },
    CutoffBoundary { pair: (usize, usize), r: f64 },
    RepulsionKnot { pair: (usize, usize), d: f64 },
    HydrophobicKnot { pair: (usize, usize), d: f64 },
    HydrogenBondKnot { pair: (usize, usize), d: f64 },
    BoxFaceBoundary { atom_index: usize, axis: usize },
    GridCellFaceBoundary { atom_index: usize, axis: usize },
}

/// Verification status of one gradient component.
#[derive(Clone, Debug, PartialEq)]
pub struct GradientComponentCheck {
    pub index: usize,
    pub label: String,
    pub analytic: f64,
    pub numerical: Option<f64>,
    pub abs_err: Option<f64>,
    pub skipped_reasons: Vec<NonsmoothReason>,
}

/// Finite-difference gradient check summary over Cartesian, `Pose::retract`, or
/// `LocalChart` coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct GradientOracleReport {
    pub fd_eps: f64,
    pub tolerance: f64,
    pub evaluation_mode: EvaluationMode,
    pub total_components: usize,
    pub checked_count: usize,
    pub skipped_count: usize,
    pub error_distribution: ErrorDistribution,
    pub components: Vec<GradientComponentCheck>,
    pub passed: bool,
}

fn pair_boundaries_in_step(
    profile: ScoringProfileId,
    pair: (usize, usize),
    left: &AtomSite,
    right: &AtomSite,
    step: f64,
) -> Vec<NonsmoothReason> {
    let r = (left.position - right.position).norm();
    let d = r - left.radius_angstrom - right.radius_angstrom;
    let slack = 4.0 * f64::EPSILON * r.abs().max(d.abs()).max(HARD_CUTOFF_ANGSTROM).max(step);
    let tol = step + slack;
    let mut hits = Vec::new();
    if r <= tol {
        hits.push(NonsmoothReason::CoincidentCenters { pair });
    }
    if (r - HARD_CUTOFF_ANGSTROM).abs() <= tol {
        hits.push(NonsmoothReason::CutoffBoundary {
            pair,
            r: HARD_CUTOFF_ANGSTROM,
        });
    } else if r > HARD_CUTOFF_ANGSTROM + tol {
        return hits;
    }
    if d.abs() <= tol {
        hits.push(NonsmoothReason::RepulsionKnot { pair, d: 0.0 });
    }
    let (hy_full, hy_zero, hb_full, hb_zero) = match profile {
        ScoringProfileId::Vina => (0.5, 1.5, -0.7, 0.0),
        ScoringProfileId::Vinardo => (0.0, 2.5, -0.6, 0.0),
    };
    if left.hydrophobic && right.hydrophobic {
        for knot in [hy_full, hy_zero] {
            if (d - knot).abs() <= tol {
                hits.push(NonsmoothReason::HydrophobicKnot { pair, d: knot });
            }
        }
    }
    if (left.donor && right.acceptor) || (right.donor && left.acceptor) {
        for knot in [hb_full, hb_zero] {
            if (d - knot).abs() <= tol {
                hits.push(NonsmoothReason::HydrogenBondKnot { pair, d: knot });
            }
        }
    }
    hits
}

fn pair_boundaries_across_interval(
    profile: ScoringProfileId,
    pair: (usize, usize),
    left_minus: &AtomSite,
    right_minus: &AtomSite,
    left_plus: &AtomSite,
    right_plus: &AtomSite,
    curv_slack: f64,
) -> Vec<NonsmoothReason> {
    let r_m = (left_minus.position - right_minus.position).norm();
    let r_p = (left_plus.position - right_plus.position).norm();
    let r_lo = r_m.min(r_p);
    let r_hi = r_m.max(r_p);
    let d_m = r_m - left_minus.radius_angstrom - right_minus.radius_angstrom;
    let d_p = r_p - left_plus.radius_angstrom - right_plus.radius_angstrom;
    let d_lo = d_m.min(d_p);
    let d_hi = d_m.max(d_p);
    let slack = curv_slack
        + 4.0
            * f64::EPSILON
            * r_hi
                .abs()
                .max(d_lo.abs())
                .max(d_hi.abs())
                .max(HARD_CUTOFF_ANGSTROM);
    let crosses = |lo: f64, hi: f64, knot: f64| lo - slack <= knot && knot <= hi + slack;

    let mut hits = Vec::new();
    if r_lo <= slack {
        hits.push(NonsmoothReason::CoincidentCenters { pair });
    }
    if crosses(r_lo, r_hi, HARD_CUTOFF_ANGSTROM) {
        hits.push(NonsmoothReason::CutoffBoundary {
            pair,
            r: HARD_CUTOFF_ANGSTROM,
        });
    } else if r_lo > HARD_CUTOFF_ANGSTROM + slack {
        return hits;
    }
    if crosses(d_lo, d_hi, 0.0) {
        hits.push(NonsmoothReason::RepulsionKnot { pair, d: 0.0 });
    }
    let (hy_full, hy_zero, hb_full, hb_zero) = match profile {
        ScoringProfileId::Vina => (0.5, 1.5, -0.7, 0.0),
        ScoringProfileId::Vinardo => (0.0, 2.5, -0.6, 0.0),
    };
    if left_minus.hydrophobic && right_minus.hydrophobic {
        for knot in [hy_full, hy_zero] {
            if crosses(d_lo, d_hi, knot) {
                hits.push(NonsmoothReason::HydrophobicKnot { pair, d: knot });
            }
        }
    }
    if (left_minus.donor && right_minus.acceptor) || (right_minus.donor && left_minus.acceptor) {
        for knot in [hb_full, hb_zero] {
            if crosses(d_lo, d_hi, knot) {
                hits.push(NonsmoothReason::HydrogenBondKnot { pair, d: knot });
            }
        }
    }
    hits
}

fn axis_coord(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

fn shift_axis(v: Vec3, axis: usize, delta: f64) -> Vec3 {
    match axis {
        0 => Vec3::new(v.x + delta, v.y, v.z),
        1 => Vec3::new(v.x, v.y + delta, v.z),
        _ => Vec3::new(v.x, v.y, v.z + delta),
    }
}

fn check_box_and_grid_interval(
    system: &MolecularSystem,
    grid: Option<&ReceptorGrid>,
    atom_index: usize,
    pos_minus: Vec3,
    pos_plus: Vec3,
    curv_slack: f64,
    hits: &mut Vec<NonsmoothReason>,
) {
    let min_c = system.search_box.min_corner();
    let max_c = system.search_box.max_corner();
    for axis in 0..3 {
        let a = axis_coord(pos_minus, axis);
        let b = axis_coord(pos_plus, axis);
        let lo = a.min(b);
        let hi = a.max(b);
        let slack = curv_slack + 4.0 * f64::EPSILON * lo.abs().max(hi.abs()).max(1.0);
        let bmin = axis_coord(min_c, axis);
        let bmax = axis_coord(max_c, axis);
        if (lo - slack <= bmin && bmin <= hi + slack) || (lo - slack <= bmax && bmax <= hi + slack)
        {
            hits.push(NonsmoothReason::BoxFaceBoundary { atom_index, axis });
        }
        if let Some(grid) = grid {
            let h = grid.key().spacing_angstrom;
            let [nx, ny, nz] = grid.node_counts();
            let max_cell = match axis {
                0 => nx - 1,
                1 => ny - 1,
                _ => nz - 1,
            };
            // Check grid cell planes inside [bmin, bmax].
            if hi >= bmin && lo <= bmax {
                let clamped_lo = lo.max(bmin);
                let clamped_hi = hi.min(bmax);
                let plane_lo = ((clamped_lo - bmin - slack) / h).ceil().max(0.0) as isize;
                let plane_hi = ((clamped_hi - bmin + slack) / h).floor() as isize;
                if plane_lo <= plane_hi && plane_hi >= 0 && (plane_lo as usize) <= max_cell {
                    hits.push(NonsmoothReason::GridCellFaceBoundary { atom_index, axis });
                }
            }
        }
    }
}

fn validate_fd_params(fd_eps: f64, tolerance: f64) -> Result<(), EvalError> {
    if !fd_eps.is_finite() || fd_eps <= 0.0 {
        return Err(EvalError::InvalidInput(
            "finite-difference epsilon must be finite and positive",
        ));
    }
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(EvalError::InvalidInput(
            "tolerance must be finite and non-negative",
        ));
    }
    Ok(())
}

fn build_gradient_report(
    fd_eps: f64,
    tolerance: f64,
    evaluation_mode: EvaluationMode,
    components: Vec<GradientComponentCheck>,
) -> Result<GradientOracleReport, EvalError> {
    let checked_errors: Vec<f64> = components.iter().filter_map(|c| c.abs_err).collect();
    let checked_count = checked_errors.len();
    let total_components = components.len();
    let skipped_count = total_components - checked_count;
    let error_distribution = ErrorDistribution::from_residuals(&checked_errors)?;
    let passed = checked_count > 0 && error_distribution.max_abs_err <= tolerance;
    Ok(GradientOracleReport {
        fd_eps,
        tolerance,
        evaluation_mode,
        total_components,
        checked_count,
        skipped_count,
        error_distribution,
        components,
        passed,
    })
}

/// Verify all Cartesian atom gradients `eval.atom_gradients` (`3 * N_atoms`
/// components) against central finite differences using `fd_eps` and
/// `tolerance`.
pub fn verify_cartesian_gradient_fd(
    system: &MolecularSystem,
    grid: Option<&ReceptorGrid>,
    pose: &Pose,
    fd_eps: f64,
    tolerance: f64,
) -> Result<GradientOracleReport, EvalError> {
    validate_fd_params(fd_eps, tolerance)?;
    let eval = match grid {
        Some(g) => system.evaluate_grid(g, pose)?,
        None => system.evaluate_direct(pose)?,
    };
    let profile = system.scoring_profile();
    let mut site_by_atom: BTreeMap<usize, usize> = BTreeMap::new();
    for (site_idx, site) in system.ligand_sites.iter().enumerate() {
        site_by_atom.insert(site.atom_index, site_idx);
    }

    let axis_names = ["x", "y", "z"];
    let mut components = Vec::with_capacity(eval.atom_coords.len() * 3);

    for (atom_index, &coord) in eval.atom_coords.iter().enumerate() {
        let site_opt = site_by_atom.get(&atom_index).copied();
        let incident_intra: Vec<(usize, usize)> = site_opt
            .map(|site_idx| {
                system
                    .intra_pairs
                    .iter()
                    .copied()
                    .filter(|&(a, b)| a == site_idx || b == site_idx)
                    .collect()
            })
            .unwrap_or_default();

        for (axis, axis_name) in axis_names.iter().enumerate() {
            let comp_idx = atom_index * 3 + axis;
            let label = format!("atom[{atom_index}].{axis_name}");
            let analytic = axis_coord(eval.atom_gradients[atom_index], axis);

            let Some(site_idx) = site_opt else {
                // Hydrogens / non-XS atoms have no site energy; FD is identically 0.
                let abs_err = analytic.abs();
                components.push(GradientComponentCheck {
                    index: comp_idx,
                    label,
                    analytic,
                    numerical: Some(0.0),
                    abs_err: Some(abs_err),
                    skipped_reasons: Vec::new(),
                });
                continue;
            };

            let site_tmpl = &system.ligand_sites[site_idx];
            let left_site = site_tmpl.site_at(coord);
            let mut hits = Vec::new();

            if grid.is_none() {
                for (rec_pos, rec_tmpl) in &system.receptor_sites {
                    let right = rec_tmpl.site_at(*rec_pos);
                    hits.extend(pair_boundaries_in_step(
                        profile,
                        (atom_index, rec_tmpl.atom_index),
                        &left_site,
                        &right,
                        fd_eps,
                    ));
                }
            }
            for &(a, b) in &incident_intra {
                let other_site_idx = if a == site_idx { b } else { a };
                let other_tmpl = &system.ligand_sites[other_site_idx];
                let right = other_tmpl.site_at(eval.atom_coords[other_tmpl.atom_index]);
                hits.extend(pair_boundaries_in_step(
                    profile,
                    (atom_index, other_tmpl.atom_index),
                    &left_site,
                    &right,
                    fd_eps,
                ));
            }
            let pos_minus = shift_axis(coord, axis, -fd_eps);
            let pos_plus = shift_axis(coord, axis, fd_eps);
            check_box_and_grid_interval(
                system, grid, atom_index, pos_minus, pos_plus, 0.0, &mut hits,
            );
            // Only the perturbed axis can cross a box or grid plane.
            hits.retain(|r| match r {
                NonsmoothReason::BoxFaceBoundary { axis: a, .. }
                | NonsmoothReason::GridCellFaceBoundary { axis: a, .. } => *a == axis,
                _ => true,
            });

            if !hits.is_empty() {
                components.push(GradientComponentCheck {
                    index: comp_idx,
                    label,
                    analytic,
                    numerical: None,
                    abs_err: None,
                    skipped_reasons: hits,
                });
                continue;
            }

            let local_energy = |pos: Vec3| -> Result<f64, EvalError> {
                let moved = site_tmpl.site_at(pos);
                let mut e = match grid {
                    Some(g) => g.evaluate_point(site_tmpl.xs_type_id, pos)?.0,
                    None => {
                        let mut inter = 0.0;
                        for (rec_pos, rec_tmpl) in &system.receptor_sites {
                            inter += system
                                .scorer
                                .evaluate_profile_pair(
                                    profile,
                                    &moved,
                                    &rec_tmpl.site_at(*rec_pos),
                                )?
                                .energy;
                        }
                        inter + system.search_box.penalty(pos).0
                    }
                };
                for &(a, b) in &incident_intra {
                    let other_site_idx = if a == site_idx { b } else { a };
                    let other_tmpl = &system.ligand_sites[other_site_idx];
                    let right = other_tmpl.site_at(eval.atom_coords[other_tmpl.atom_index]);
                    e += system
                        .scorer
                        .evaluate_profile_pair(profile, &moved, &right)?
                        .energy;
                }
                Ok(e)
            };

            let e_plus = local_energy(pos_plus)?;
            let e_minus = local_energy(pos_minus)?;
            let denom = axis_coord(pos_plus, axis) - axis_coord(pos_minus, axis);
            let numerical = (e_plus - e_minus) / denom;
            if !numerical.is_finite() {
                return Err(EvalError::NonFinite("Cartesian finite difference"));
            }
            let abs_err = (analytic - numerical).abs();
            components.push(GradientComponentCheck {
                index: comp_idx,
                label,
                analytic,
                numerical: Some(numerical),
                abs_err: Some(abs_err),
                skipped_reasons: Vec::new(),
            });
        }
    }

    build_gradient_report(
        fd_eps,
        tolerance,
        eval.breakdown.evaluation_mode,
        components,
    )
}

fn pose_interval_boundaries(
    system: &MolecularSystem,
    grid: Option<&ReceptorGrid>,
    coords_minus: &[Vec3],
    coords_plus: &[Vec3],
    curv_slack: f64,
) -> Vec<NonsmoothReason> {
    let profile = system.scoring_profile();
    let mut hits = Vec::new();
    for ligand in &system.ligand_sites {
        let pm = coords_minus[ligand.atom_index];
        let pp = coords_plus[ligand.atom_index];
        check_box_and_grid_interval(
            system,
            grid,
            ligand.atom_index,
            pm,
            pp,
            curv_slack,
            &mut hits,
        );
        if grid.is_none() {
            let lm = ligand.site_at(pm);
            let lp = ligand.site_at(pp);
            for (rec_pos, rec_tmpl) in &system.receptor_sites {
                let r = rec_tmpl.site_at(*rec_pos);
                hits.extend(pair_boundaries_across_interval(
                    profile,
                    (ligand.atom_index, rec_tmpl.atom_index),
                    &lm,
                    &r,
                    &lp,
                    &r,
                    curv_slack,
                ));
            }
        }
    }
    for &(a, b) in &system.intra_pairs {
        let la = &system.ligand_sites[a];
        let rb = &system.ligand_sites[b];
        hits.extend(pair_boundaries_across_interval(
            profile,
            (la.atom_index, rb.atom_index),
            &la.site_at(coords_minus[la.atom_index]),
            &rb.site_at(coords_minus[rb.atom_index]),
            &la.site_at(coords_plus[la.atom_index]),
            &rb.site_at(coords_plus[rb.atom_index]),
            curv_slack,
        ));
    }
    hits
}

fn max_atom_lever(coords: &[Vec3], anchor: Vec3) -> f64 {
    coords
        .iter()
        .map(|&c| (c - anchor).norm())
        .fold(0.0_f64, f64::max)
}

/// Verify pose-parameter gradients (`PoseObjective::evaluate_pose`, layout
/// `[dt(3), domega(3), dtheta(T)]`) against central finite differences using
/// `Pose::retract`.
pub fn verify_pose_gradient_fd(
    system: &MolecularSystem,
    grid: Option<&ReceptorGrid>,
    pose: &Pose,
    fd_eps: f64,
    tolerance: f64,
) -> Result<GradientOracleReport, EvalError> {
    validate_fd_params(fd_eps, tolerance)?;
    let obj = match grid {
        Some(g) => PoseObjective::grid(system, g),
        None => PoseObjective::direct(system),
    };
    let dof = pose.dof();
    let mut analytic_grad = vec![0.0; dof];
    let _ = obj.evaluate_pose(pose, &mut analytic_grad)?;

    let mut base_coords = vec![Vec3::ZERO; system.kinematics.reference_coords().len()];
    system.kinematics.apply_pose(pose, &mut base_coords)?;
    let anchor = system.kinematics.pivot_ref() + pose.translation;
    let lever = max_atom_lever(&base_coords, anchor);
    let curv_slack = if lever > 0.0 {
        0.5 * lever * fd_eps * fd_eps
    } else {
        0.0
    };

    let mut components = Vec::with_capacity(dof);
    for k in 0..dof {
        let label = match k {
            0 => "pose.tx".to_owned(),
            1 => "pose.ty".to_owned(),
            2 => "pose.tz".to_owned(),
            3 => "pose.rx".to_owned(),
            4 => "pose.ry".to_owned(),
            5 => "pose.rz".to_owned(),
            t => format!("pose.torsion[{}]", t - 6),
        };
        let mut delta_plus = vec![0.0; dof];
        let mut delta_minus = vec![0.0; dof];
        delta_plus[k] = fd_eps;
        delta_minus[k] = -fd_eps;
        let pose_plus = pose.retract(&delta_plus)?;
        let pose_minus = pose.retract(&delta_minus)?;
        let eval_plus = match grid {
            Some(g) => system.evaluate_grid(g, &pose_plus)?,
            None => system.evaluate_direct(&pose_plus)?,
        };
        let eval_minus = match grid {
            Some(g) => system.evaluate_grid(g, &pose_minus)?,
            None => system.evaluate_direct(&pose_minus)?,
        };
        let hits = pose_interval_boundaries(
            system,
            grid,
            &eval_minus.atom_coords,
            &eval_plus.atom_coords,
            if k < 3 { 0.0 } else { curv_slack },
        );
        let analytic = analytic_grad[k];
        if !hits.is_empty() {
            components.push(GradientComponentCheck {
                index: k,
                label,
                analytic,
                numerical: None,
                abs_err: None,
                skipped_reasons: hits,
            });
        } else {
            let numerical = (eval_plus.breakdown.search_objective
                - eval_minus.breakdown.search_objective)
                / (2.0 * fd_eps);
            if !numerical.is_finite() {
                return Err(EvalError::NonFinite("pose finite difference"));
            }
            components.push(GradientComponentCheck {
                index: k,
                label,
                analytic,
                numerical: Some(numerical),
                abs_err: Some((analytic - numerical).abs()),
                skipped_reasons: Vec::new(),
            });
        }
    }

    let mode = if grid.is_some() {
        EvaluationMode::Grid
    } else {
        EvaluationMode::Direct
    };
    build_gradient_report(fd_eps, tolerance, mode, components)
}

/// Verify fixed-chart Euclidean gradients (`FixedChartObjective::evaluate`,
/// including `J_left(phi)^T` pullback for `||phi|| > 0`) against central
/// finite differences in chart coordinates.
pub fn verify_fixed_chart_gradient_fd(
    system: &MolecularSystem,
    grid: Option<&ReceptorGrid>,
    objective: &FixedChartObjective<'_>,
    point: &[f64],
    fd_eps: f64,
    tolerance: f64,
) -> Result<GradientOracleReport, EvalError> {
    validate_fd_params(fd_eps, tolerance)?;
    let dof = objective.dimension();
    if point.len() != dof {
        return Err(EvalError::Dimension {
            expected: dof,
            actual: point.len(),
        });
    }
    let mut analytic_grad = vec![0.0; dof];
    let _ = objective.evaluate(point, &mut analytic_grad)?;

    let base_pose = objective.chart().pose_at(point)?;
    let mut base_coords = vec![Vec3::ZERO; system.kinematics.reference_coords().len()];
    system.kinematics.apply_pose(&base_pose, &mut base_coords)?;
    let anchor = system.kinematics.pivot_ref() + base_pose.translation;
    let curv_slack = 0.5 * max_atom_lever(&base_coords, anchor) * fd_eps * fd_eps;

    let mut scratch_grad = vec![0.0; dof];
    let mut components = Vec::with_capacity(dof);
    for k in 0..dof {
        let label = match k {
            0 => "chart.tx".to_owned(),
            1 => "chart.ty".to_owned(),
            2 => "chart.tz".to_owned(),
            3 => "chart.phi_x".to_owned(),
            4 => "chart.phi_y".to_owned(),
            5 => "chart.phi_z".to_owned(),
            t => format!("chart.eta[{}]", t - 6),
        };
        let mut p_plus = point.to_vec();
        let mut p_minus = point.to_vec();
        p_plus[k] += fd_eps;
        p_minus[k] -= fd_eps;
        let pose_plus = objective.chart().pose_at(&p_plus)?;
        let pose_minus = objective.chart().pose_at(&p_minus)?;
        let mut coords_plus = vec![Vec3::ZERO; base_coords.len()];
        let mut coords_minus = vec![Vec3::ZERO; base_coords.len()];
        system.kinematics.apply_pose(&pose_plus, &mut coords_plus)?;
        system
            .kinematics
            .apply_pose(&pose_minus, &mut coords_minus)?;
        let hits = pose_interval_boundaries(
            system,
            grid,
            &coords_minus,
            &coords_plus,
            if k < 3 { 0.0 } else { curv_slack },
        );
        let analytic = analytic_grad[k];
        if !hits.is_empty() {
            components.push(GradientComponentCheck {
                index: k,
                label,
                analytic,
                numerical: None,
                abs_err: None,
                skipped_reasons: hits,
            });
        } else {
            let e_plus = objective.evaluate(&p_plus, &mut scratch_grad)?;
            let e_minus = objective.evaluate(&p_minus, &mut scratch_grad)?;
            let denom = p_plus[k] - p_minus[k];
            let numerical = (e_plus - e_minus) / denom;
            if !numerical.is_finite() {
                return Err(EvalError::NonFinite("chart finite difference"));
            }
            components.push(GradientComponentCheck {
                index: k,
                label,
                analytic,
                numerical: Some(numerical),
                abs_err: Some((analytic - numerical).abs()),
                skipped_reasons: Vec::new(),
            });
        }
    }

    let mode = if grid.is_some() {
        EvaluationMode::Grid
    } else {
        EvaluationMode::Direct
    };
    build_gradient_report(fd_eps, tolerance, mode, components)
}

/// Receptor grid node, trilinear interpolation, and hard 8 A cutoff residual
/// statistics.
#[derive(Clone, Debug, PartialEq)]
pub struct GridDifferentialReport {
    pub spacing_angstrom: f64,
    pub node_counts: [usize; 3],
    pub probe_types_checked: usize,
    pub node_error: ErrorDistribution,
    pub trilinear_consistency_error: ErrorDistribution,
    pub interior_interpolation_error: ErrorDistribution,
    pub cutoff_shell_interpolation_error: ErrorDistribution,
    pub all_interpolation_error: ErrorDistribution,
    pub grid_vs_direct_gradient_error: ErrorDistribution,
    pub grid_fd_gradient_error: ErrorDistribution,
    pub cutoff_step_discontinuity: ErrorDistribution,
    pub beyond_cutoff_direct_max_abs: f64,
    pub beyond_cutoff_grid_leak_error: ErrorDistribution,
}

fn direct_receptor_energy_and_grad(
    system: &MolecularSystem,
    xs_type_id: u8,
    pos: Vec3,
) -> Result<(f64, Vec3), EvalError> {
    let profile = system.scoring_profile();
    let probe = XsSiteTemplate::from_type_id_with_profile(0, xs_type_id, profile)?.site_at(pos);
    let mut energy = 0.0_f64;
    let mut grad = Vec3::ZERO;
    for (rec_pos, rec_tmpl) in &system.receptor_sites {
        let r = (pos - *rec_pos).norm();
        if r == 0.0 {
            energy += oracle_energy_at_distance(
                profile,
                system.scorer.weights,
                0.0,
                &probe,
                &rec_tmpl.site_at(*rec_pos),
            )?;
        } else {
            let pair = oracle_evaluate_pair_at(
                profile,
                system.scorer.weights,
                &probe,
                &rec_tmpl.site_at(*rec_pos),
            )?;
            energy += pair.energy;
            grad = grad + pair.gradient_left;
        }
    }
    let (box_e, box_g) = system.search_box.penalty(pos);
    Ok((energy + box_e, grad + box_g))
}

fn direct_receptor_site_energy(
    system: &MolecularSystem,
    xs_type_id: u8,
    pos: Vec3,
) -> Result<f64, EvalError> {
    let profile = system.scoring_profile();
    let probe = XsSiteTemplate::from_type_id_with_profile(0, xs_type_id, profile)?.site_at(pos);
    let mut energy = 0.0_f64;
    for (rec_pos, rec_tmpl) in &system.receptor_sites {
        let r = (pos - *rec_pos).norm();
        if r < HARD_CUTOFF_ANGSTROM {
            energy += oracle_energy_at_distance(
                profile,
                system.scorer.weights,
                r,
                &probe,
                &rec_tmpl.site_at(*rec_pos),
            )?;
        }
    }
    Ok(energy)
}

fn direct_receptor_energy_only(
    system: &MolecularSystem,
    xs_type_id: u8,
    pos: Vec3,
) -> Result<f64, EvalError> {
    Ok(direct_receptor_site_energy(system, xs_type_id, pos)? + system.search_box.penalty(pos).0)
}

fn strided_indices(limit: usize, stride: usize) -> Vec<usize> {
    let mut out: Vec<usize> = (0..limit).step_by(stride.max(1)).collect();
    if limit > 0 && out.last().copied() != Some(limit - 1) {
        out.push(limit - 1);
    }
    out
}

/// Evaluate receptor grid node accuracy, trilinear consistency, interior vs
/// cutoff-shell interpolation residuals, grid finite-difference consistency,
/// and hard 8.0 A cutoff discontinuity statistics.
pub fn verify_grid_and_cutoff(
    system: &MolecularSystem,
    grid: &ReceptorGrid,
    probe_xs_types: &[u8],
    node_stride: usize,
    interior_samples_per_axis: usize,
    fd_eps: f64,
) -> Result<GridDifferentialReport, EvalError> {
    system.validate()?;
    grid.check_matches(system)?;
    if probe_xs_types.is_empty() || interior_samples_per_axis == 0 {
        return Err(EvalError::InvalidInput(
            "probe list and interior sample count must be non-empty",
        ));
    }
    validate_fd_params(fd_eps, 1.0)?;
    for &id in probe_xs_types {
        if usize::from(id) >= XS_TYPE_COUNT {
            return Err(EvalError::InvalidInput("unknown XS type ID"));
        }
    }

    let h = grid.key().spacing_angstrom;
    let origin = system.search_box.min_corner();
    let max_c = system.search_box.max_corner();
    let [nx, ny, nz] = grid.node_counts();

    // 1. In-box lattice node accuracy against independent direct receptor sum.
    let in_box_count =
        |extent: f64, n: usize| -> usize { ((extent / h).floor() as usize + 1).min(n) };
    let ix_list = strided_indices(in_box_count(system.search_box.size.x, nx), node_stride);
    let iy_list = strided_indices(in_box_count(system.search_box.size.y, ny), node_stride);
    let iz_list = strided_indices(in_box_count(system.search_box.size.z, nz), node_stride);

    let mut node_residuals = Vec::new();
    for &type_id in probe_xs_types {
        for &k in &iz_list {
            for &j in &iy_list {
                for &i in &ix_list {
                    let pos = origin + Vec3::new(i as f64, j as f64, k as f64) * h;
                    let (e_grid, _) = grid.evaluate_point(type_id, pos)?;
                    let e_direct = direct_receptor_energy_only(system, type_id, pos)?;
                    node_residuals.push(e_grid - e_direct);
                }
            }
        }
    }

    // 2. Off-node trilinear interpolation vs direct analytic + cutoff shell split.
    let mut trilin_residuals = Vec::new();
    let mut interior_residuals = Vec::new();
    let mut cutoff_shell_residuals = Vec::new();
    let mut all_interp_residuals = Vec::new();
    let mut grad_vs_direct_residuals = Vec::new();
    let mut grid_fd_residuals = Vec::new();
    let mut beyond_cutoff_leak_residuals = Vec::new();

    let margin = (0.05 * system.search_box.size.x)
        .min(0.05 * system.search_box.size.y)
        .min(0.05 * system.search_box.size.z)
        .max(2.0 * fd_eps);
    let axis_samples = |min_v: f64, max_v: f64, count: usize| -> Vec<f64> {
        let lo = min_v + margin;
        let hi = max_v - margin;
        if count == 1 || hi <= lo {
            return vec![0.5 * (min_v + max_v)];
        }
        (0..count)
            .map(|idx| {
                let frac = (idx as f64 + 0.37) / count as f64;
                let mut v = lo + frac * (hi - lo);
                // Nudge slightly if landing directly on a grid plane so FD is well-defined.
                let cell_pos = (v - min_v) / h;
                if (cell_pos - cell_pos.round()).abs() * h < 4.0 * fd_eps {
                    v += 5.0 * fd_eps;
                }
                v.clamp(min_v + 2.0 * fd_eps, max_v - 2.0 * fd_eps)
            })
            .collect()
    };
    let xs = axis_samples(origin.x, max_c.x, interior_samples_per_axis);
    let ys = axis_samples(origin.y, max_c.y, interior_samples_per_axis);
    let zs = axis_samples(origin.z, max_c.z, interior_samples_per_axis);

    for &type_id in probe_xs_types {
        for &z in &zs {
            for &y in &ys {
                for &x in &xs {
                    let pos = Vec3::new(x, y, z);
                    let (e_grid, g_grid) = grid.evaluate_point(type_id, pos)?;
                    let (e_direct, g_direct) =
                        direct_receptor_energy_and_grad(system, type_id, pos)?;

                    // Independent trilinear formula from the 8 cell corners.
                    let local_x = (pos.x - origin.x) / h;
                    let local_y = (pos.y - origin.y) / h;
                    let local_z = (pos.z - origin.z) / h;
                    let ci = (local_x.floor().max(0.0) as usize).min(nx - 2);
                    let cj = (local_y.floor().max(0.0) as usize).min(ny - 2);
                    let ck = (local_z.floor().max(0.0) as usize).min(nz - 2);
                    let u = (local_x - ci as f64).clamp(0.0, 1.0);
                    let v = (local_y - cj as f64).clamp(0.0, 1.0);
                    let w = (local_z - ck as f64).clamp(0.0, 1.0);
                    let bx = [1.0 - u, u];
                    let by = [1.0 - v, v];
                    let bz = [1.0 - w, w];

                    let mut corners = [Vec3::ZERO; 8];
                    let mut e_trilin = 0.0_f64;
                    let mut idx = 0_usize;
                    for (dc, &wz) in bz.iter().enumerate() {
                        for (db, &wy) in by.iter().enumerate() {
                            for (da, &wx) in bx.iter().enumerate() {
                                let cpos = origin
                                    + Vec3::new(
                                        (ci + da) as f64,
                                        (cj + db) as f64,
                                        (ck + dc) as f64,
                                    ) * h;
                                corners[idx] = cpos;
                                idx += 1;
                                // Node values in `ReceptorGrid` omit box penalty; add box penalty separately.
                                let node_e = direct_receptor_site_energy(system, type_id, cpos)?;
                                e_trilin += wx * wy * wz * node_e;
                            }
                        }
                    }
                    e_trilin += system.search_box.penalty(pos).0;
                    trilin_residuals.push(e_grid - e_trilin);

                    let interp_res = e_grid - e_direct;
                    all_interp_residuals.push(interp_res);
                    grad_vs_direct_residuals.push((g_grid - g_direct).norm());

                    // Check whether any receptor site crosses the 8.0 A cutoff within this cell.
                    let mut straddles_cutoff = false;
                    let mut min_rec_dist = f64::INFINITY;
                    for (rec_pos, _) in &system.receptor_sites {
                        let d_point = (pos - *rec_pos).norm();
                        min_rec_dist = min_rec_dist.min(d_point);
                        if !straddles_cutoff && d_point < HARD_CUTOFF_ANGSTROM + 2.0 * h {
                            let mut any_in = false;
                            let mut any_out = false;
                            for cpos in &corners {
                                if (*cpos - *rec_pos).norm() < HARD_CUTOFF_ANGSTROM {
                                    any_in = true;
                                } else {
                                    any_out = true;
                                }
                                if any_in && any_out {
                                    straddles_cutoff = true;
                                    break;
                                }
                            }
                        }
                    }
                    if straddles_cutoff {
                        cutoff_shell_residuals.push(interp_res);
                    } else {
                        interior_residuals.push(interp_res);
                    }
                    if min_rec_dist >= HARD_CUTOFF_ANGSTROM {
                        beyond_cutoff_leak_residuals
                            .push(e_grid - system.search_box.penalty(pos).0);
                    }

                    // Check grid finite difference when away from cell planes.
                    let near_plane = [local_x, local_y, local_z]
                        .iter()
                        .any(|&q| (q - q.round()).abs() * h <= fd_eps * 1.1);
                    if !near_plane {
                        let fd_grad = Vec3::new(
                            (grid
                                .evaluate_point(type_id, pos + Vec3::new(fd_eps, 0.0, 0.0))?
                                .0
                                - grid
                                    .evaluate_point(type_id, pos - Vec3::new(fd_eps, 0.0, 0.0))?
                                    .0)
                                / (2.0 * fd_eps),
                            (grid
                                .evaluate_point(type_id, pos + Vec3::new(0.0, fd_eps, 0.0))?
                                .0
                                - grid
                                    .evaluate_point(type_id, pos - Vec3::new(0.0, fd_eps, 0.0))?
                                    .0)
                                / (2.0 * fd_eps),
                            (grid
                                .evaluate_point(type_id, pos + Vec3::new(0.0, 0.0, fd_eps))?
                                .0
                                - grid
                                    .evaluate_point(type_id, pos - Vec3::new(0.0, 0.0, fd_eps))?
                                    .0)
                                / (2.0 * fd_eps),
                        );
                        grid_fd_residuals.push((g_grid - fd_grad).norm());
                    }
                }
            }
        }
    }

    // 3. Hard 8.0 A cutoff step discontinuity statistics across receptor sites.
    let mut cutoff_jumps = Vec::new();
    let mut beyond_cutoff_direct_max_abs = 0.0_f64;
    let rec_stride = (system.receptor_sites.len() / 64).max(1);
    let profile = system.scoring_profile();
    for &type_id in probe_xs_types {
        let probe =
            XsSiteTemplate::from_type_id_with_profile(0, type_id, profile)?.site_at(Vec3::ZERO);
        for (rec_pos, rec_tmpl) in system.receptor_sites.iter().step_by(rec_stride) {
            let right = rec_tmpl.site_at(*rec_pos);
            let e_inside = system.scorer.evaluate_profile_energy_at_distance(
                profile,
                HARD_CUTOFF_ANGSTROM - 1e-9,
                &probe,
                &right,
            )?;
            let e_at = system.scorer.evaluate_profile_energy_at_distance(
                profile,
                HARD_CUTOFF_ANGSTROM,
                &probe,
                &right,
            )?;
            let e_outside = system.scorer.evaluate_profile_energy_at_distance(
                profile,
                HARD_CUTOFF_ANGSTROM + 1e-3,
                &probe,
                &right,
            )?;
            cutoff_jumps.push(e_inside - e_at);
            beyond_cutoff_direct_max_abs = beyond_cutoff_direct_max_abs
                .max(e_at.abs())
                .max(e_outside.abs());
        }
    }

    Ok(GridDifferentialReport {
        spacing_angstrom: h,
        node_counts: grid.node_counts(),
        probe_types_checked: probe_xs_types.len(),
        node_error: ErrorDistribution::from_residuals(&node_residuals)?,
        trilinear_consistency_error: ErrorDistribution::from_residuals(&trilin_residuals)?,
        interior_interpolation_error: ErrorDistribution::from_residuals(&interior_residuals)?,
        cutoff_shell_interpolation_error: ErrorDistribution::from_residuals(
            &cutoff_shell_residuals,
        )?,
        all_interpolation_error: ErrorDistribution::from_residuals(&all_interp_residuals)?,
        grid_vs_direct_gradient_error: ErrorDistribution::from_residuals(
            &grad_vs_direct_residuals,
        )?,
        grid_fd_gradient_error: ErrorDistribution::from_residuals(&grid_fd_residuals)?,
        cutoff_step_discontinuity: ErrorDistribution::from_residuals(&cutoff_jumps)?,
        beyond_cutoff_direct_max_abs,
        beyond_cutoff_grid_leak_error: ErrorDistribution::from_residuals(
            &beyond_cutoff_leak_residuals,
        )?,
    })
}

/// Grid-vs-direct differential comparison across a batch of molecular poses.
#[derive(Clone, Debug, PartialEq)]
pub struct GridPoseComparisonReport {
    pub pose_count: usize,
    pub intermolecular_error: ErrorDistribution,
    pub objective_error: ErrorDistribution,
    pub param_gradient_norm_error: ErrorDistribution,
    pub intramolecular_max_diff: f64,
    pub box_penalty_max_diff: f64,
}

/// Compare [`MolecularSystem::evaluate_grid`] against
/// [`MolecularSystem::evaluate_direct`] across `poses`.
pub fn compare_grid_vs_direct_poses(
    system: &MolecularSystem,
    grid: &ReceptorGrid,
    poses: &[Pose],
) -> Result<GridPoseComparisonReport, EvalError> {
    if poses.is_empty() {
        return Err(EvalError::InvalidInput("pose list must not be empty"));
    }
    let mut inter_residuals = Vec::with_capacity(poses.len());
    let mut obj_residuals = Vec::with_capacity(poses.len());
    let mut grad_residuals = Vec::with_capacity(poses.len());
    let mut intramolecular_max_diff = 0.0_f64;
    let mut box_penalty_max_diff = 0.0_f64;

    for pose in poses {
        let direct = system.evaluate_direct(pose)?;
        let gridded = system.evaluate_grid(grid, pose)?;
        inter_residuals.push(gridded.breakdown.intermolecular - direct.breakdown.intermolecular);
        obj_residuals.push(gridded.breakdown.search_objective - direct.breakdown.search_objective);
        intramolecular_max_diff = intramolecular_max_diff
            .max((gridded.breakdown.intramolecular - direct.breakdown.intramolecular).abs());
        box_penalty_max_diff = box_penalty_max_diff
            .max((gridded.breakdown.box_penalty - direct.breakdown.box_penalty).abs());
        let g_norm = gridded
            .param_gradient
            .iter()
            .zip(&direct.param_gradient)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        grad_residuals.push(g_norm);
    }

    Ok(GridPoseComparisonReport {
        pose_count: poses.len(),
        intermolecular_error: ErrorDistribution::from_residuals(&inter_residuals)?,
        objective_error: ErrorDistribution::from_residuals(&obj_residuals)?,
        param_gradient_norm_error: ErrorDistribution::from_residuals(&grad_residuals)?,
        intramolecular_max_diff,
        box_penalty_max_diff,
    })
}
