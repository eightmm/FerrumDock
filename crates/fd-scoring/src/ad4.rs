//! Analytic radial pair reference using the AutoDock 4.2.6 User Guide's
//! `AD4.1_bound.dat` parameters and Huey et al. (doi:10.1002/jcc.20634).
//! Explicitly typed atoms and partial charges are supplied by the caller.
//! Pair energies are in kcal/mol and Cartesian derivatives in kcal/(mol Å).
//! Hydrogen bonds use the radial term with angular factor 1. AutoGrid
//! smoothing, grid interpolation, topology-dependent exclusions, and
//! unbound-state corrections are outside this pair model.

use fd_core::{EvalError, Vec3};
use std::str::FromStr;

/// Chemical atom types from the 4.2.6 parameter table. Covalent-map and
/// ring-closure pseudoatoms require separate scoring rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ad4AtomType {
    H,
    HD,
    HS,
    C,
    A,
    N,
    NA,
    NS,
    OA,
    OS,
    F,
    Mg,
    P,
    SA,
    S,
    Cl,
    Ca,
    Mn,
    Fe,
    Zn,
    Br,
    I,
}

impl FromStr for Ad4AtomType {
    type Err = EvalError;

    fn from_str(label: &str) -> Result<Self, EvalError> {
        Ok(match label {
            "H" => Self::H,
            "HD" => Self::HD,
            "HS" => Self::HS,
            "C" => Self::C,
            "A" => Self::A,
            "N" => Self::N,
            "NA" => Self::NA,
            "NS" => Self::NS,
            "OA" => Self::OA,
            "OS" => Self::OS,
            "F" => Self::F,
            "Mg" | "MG" => Self::Mg,
            "P" => Self::P,
            "SA" => Self::SA,
            "S" => Self::S,
            "Cl" | "CL" => Self::Cl,
            "Ca" | "CA" => Self::Ca,
            "Mn" | "MN" => Self::Mn,
            "Fe" | "FE" => Self::Fe,
            "Zn" | "ZN" => Self::Zn,
            "Br" | "BR" => Self::Br,
            "I" => Self::I,
            _ => return Err(EvalError::InvalidInput("unsupported AD4 atom type")),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ad4AtomParameters {
    /// Like-atom van der Waals well distance in angstroms.
    pub rii: f64,
    /// Like-atom van der Waals well depth in kcal/mol.
    pub epsii: f64,
    pub volume: f64,
    pub solpar: f64,
    pub donor: bool,
    /// Acceptor parameters (H-bond well distance and depth), when applicable.
    pub acceptor: Option<(f64, f64)>,
}

impl Ad4AtomParameters {
    const fn new(rii: f64, epsii: f64, volume: f64, solpar: f64) -> Self {
        Self {
            rii,
            epsii,
            volume,
            solpar,
            donor: false,
            acceptor: None,
        }
    }

    const fn with_donor(mut self) -> Self {
        self.donor = true;
        self
    }

    const fn with_acceptor(mut self, distance: f64, depth: f64) -> Self {
        self.acceptor = Some((distance, depth));
        self
    }
}

impl Ad4AtomType {
    /// Canonical AutoGrid affinity-map channel spelling for this AD4 type.
    pub const fn code(self) -> &'static str {
        match self {
            Self::H => "H",
            Self::HD => "HD",
            Self::HS => "HS",
            Self::C => "C",
            Self::A => "A",
            Self::N => "N",
            Self::NA => "NA",
            Self::NS => "NS",
            Self::OA => "OA",
            Self::OS => "OS",
            Self::F => "F",
            Self::Mg => "Mg",
            Self::P => "P",
            Self::SA => "SA",
            Self::S => "S",
            Self::Cl => "Cl",
            Self::Ca => "Ca",
            Self::Mn => "Mn",
            Self::Fe => "Fe",
            Self::Zn => "Zn",
            Self::Br => "Br",
            Self::I => "I",
        }
    }

    pub const fn parameters(self) -> Ad4AtomParameters {
        use Ad4AtomParameters as P;
        match self {
            Self::H => P::new(2.00, 0.020, 0.0000, 0.00051),
            Self::HD | Self::HS => Self::H.parameters().with_donor(),
            Self::C => P::new(4.00, 0.150, 33.5103, -0.00143),
            Self::A => P::new(4.00, 0.150, 33.5103, -0.00052),
            Self::N => P::new(3.50, 0.160, 22.4493, -0.00162),
            Self::NA | Self::NS => Self::N.parameters().with_acceptor(1.9, 5.0),
            Self::OA | Self::OS => P::new(3.20, 0.200, 17.1573, -0.00251).with_acceptor(1.9, 5.0),
            Self::F => P::new(3.09, 0.080, 15.4480, -0.00110),
            Self::Mg => P::new(1.30, 0.875, 1.5600, -0.00110),
            Self::P => P::new(4.20, 0.200, 38.7924, -0.00110),
            Self::S => P::new(4.00, 0.200, 33.5103, -0.00214),
            Self::SA => Self::S.parameters().with_acceptor(2.5, 1.0),
            Self::Cl => P::new(4.09, 0.276, 35.8235, -0.00110),
            Self::Ca => P::new(1.98, 0.550, 2.7700, -0.00110),
            Self::Mn => P::new(1.30, 0.875, 2.1400, -0.00110),
            Self::Fe => P::new(1.30, 0.010, 1.8400, -0.00110),
            Self::Zn => P::new(1.48, 0.550, 1.7000, -0.00110),
            Self::Br => P::new(4.33, 0.389, 42.5661, -0.00110),
            Self::I => P::new(4.72, 0.550, 55.0585, -0.00110),
        }
    }
}

#[cfg(test)]
mod atom_type_tests {
    use super::Ad4AtomType;
    use std::str::FromStr;

    #[test]
    fn canonical_codes_cover_every_type_and_keep_aliases() {
        for (canonical, aliases) in [
            ("H", &["H"][..]),
            ("HD", &["HD"][..]),
            ("HS", &["HS"][..]),
            ("C", &["C"][..]),
            ("A", &["A"][..]),
            ("N", &["N"][..]),
            ("NA", &["NA"][..]),
            ("NS", &["NS"][..]),
            ("OA", &["OA"][..]),
            ("OS", &["OS"][..]),
            ("F", &["F"][..]),
            ("Mg", &["Mg", "MG"][..]),
            ("P", &["P"][..]),
            ("SA", &["SA"][..]),
            ("S", &["S"][..]),
            ("Cl", &["Cl", "CL"][..]),
            ("Ca", &["Ca", "CA"][..]),
            ("Mn", &["Mn", "MN"][..]),
            ("Fe", &["Fe", "FE"][..]),
            ("Zn", &["Zn", "ZN"][..]),
            ("Br", &["Br", "BR"][..]),
            ("I", &["I"][..]),
        ] {
            let kind = Ad4AtomType::from_str(canonical).unwrap();
            assert_eq!(kind.code(), canonical);
            for alias in aliases {
                assert_eq!(Ad4AtomType::from_str(alias).unwrap(), kind);
            }
        }
        assert!(Ad4AtomType::from_str("mg").is_err());
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ad4Site {
    pub position: Vec3,
    pub atom_type: Ad4AtomType,
    /// Partial charge in units of elementary charge.
    pub charge: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ad4Weights {
    pub vdw: f64,
    pub hbond: f64,
    pub elec: f64,
    pub desolv: f64,
    pub tors: f64,
}

impl Default for Ad4Weights {
    fn default() -> Self {
        Self {
            vdw: 0.1662,
            hbond: 0.1209,
            elec: 0.1406,
            desolv: 0.1322,
            tors: 0.2983,
        }
    }
}

impl Ad4Weights {
    /// AD4 coefficients must be finite and non-negative.
    pub fn validate(self) -> Result<(), EvalError> {
        let weights = [self.vdw, self.hbond, self.elec, self.desolv, self.tors];
        if !weights.into_iter().all(f64::is_finite) {
            return Err(EvalError::NonFinite("AD4 weights"));
        }
        if weights.into_iter().any(|weight| weight < 0.0) {
            return Err(EvalError::InvalidInput("AD4 weights must be non-negative"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ad4Terms<T = f64> {
    pub vdw: T,
    pub hbond: T,
    pub elec: T,
    pub desolv: T,
}

impl<T> Ad4Terms<T> {
    fn map<U>(self, f: impl Fn(T) -> U) -> Ad4Terms<U> {
        Ad4Terms {
            vdw: f(self.vdw),
            hbond: f(self.hbond),
            elec: f(self.elec),
            desolv: f(self.desolv),
        }
    }
}

impl Ad4Terms {
    fn weighted_sum(self, weights: Ad4Weights) -> f64 {
        self.vdw * weights.vdw
            + self.hbond * weights.hbond
            + self.elec * weights.elec
            + self.desolv * weights.desolv
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ad4PairEvaluation {
    pub energy: f64,
    pub d_energy_dr: f64,
    pub gradient_left: Vec3,
    pub gradient_right: Vec3,
    /// Unweighted energies and their Cartesian derivatives in input atom order.
    pub terms: Ad4Terms,
    pub term_gradients: [Ad4Terms<Vec3>; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ad4ReportedScore {
    pub pair_energy: f64,
    pub n_torsions: usize,
    pub torsional_penalty: f64,
    pub reported_score: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ad4Profile {
    weights: Ad4Weights,
    cutoff: f64,
}

impl Default for Ad4Profile {
    fn default() -> Self {
        Self {
            weights: Ad4Weights::default(),
            cutoff: Self::DEFAULT_CUTOFF_ANGSTROM,
        }
    }
}

impl Ad4Profile {
    /// Reference setting for this radial model. The same cutoff applies to
    /// every term, including electrostatics.
    pub const DEFAULT_CUTOFF_ANGSTROM: f64 = 8.0;

    pub fn new(weights: Ad4Weights, cutoff: f64) -> Result<Self, EvalError> {
        weights.validate()?;
        validate_cutoff(cutoff)?;
        Ok(Self { weights, cutoff })
    }

    pub fn weights(&self) -> Ad4Weights {
        self.weights
    }

    pub fn cutoff_angstrom(&self) -> f64 {
        self.cutoff
    }

    /// Hard center-distance cutoff: all terms and gradients are zero at and
    /// beyond the cutoff. Coincident centers are outside the domain.
    /// Compatible donor/acceptor pairs use 12-10 in place of 12-6.
    pub fn evaluate(
        &self,
        left: &Ad4Site,
        right: &Ad4Site,
    ) -> Result<Ad4PairEvaluation, EvalError> {
        if !left.charge.is_finite() || !right.charge.is_finite() {
            return Err(EvalError::NonFinite("AD4 partial charge"));
        }
        let (distance, direction) = pair_geometry(left.position, right.position)?;
        if distance >= self.cutoff {
            return Ok(Ad4PairEvaluation::default());
        }
        let a = left.atom_type.parameters();
        let b = right.atom_type.parameters();
        let acceptor = if a.donor {
            b.acceptor
        } else if b.donor {
            a.acceptor
        } else {
            None
        };
        let (vdw, hbond) = if let Some((minimum, depth)) = acceptor {
            let ratio = minimum / distance;
            let repulsive = 5.0 * ratio.powi(12);
            let attractive = 6.0 * ratio.powi(10);
            (
                (0.0, 0.0),
                (
                    depth * (repulsive - attractive),
                    depth * (10.0 * attractive - 12.0 * repulsive) / distance,
                ),
            )
        } else {
            (lj12_6(distance, a, b), (0.0, 0.0))
        };
        let radial = Ad4Terms {
            vdw,
            hbond,
            elec: electrostatic(distance, left.charge, right.charge),
            desolv: desolvation(distance, a, b, left.charge, right.charge),
        };
        let terms = radial.map(|(energy, _)| energy);
        let energy = terms.weighted_sum(self.weights);
        let d_energy_dr = radial
            .map(|(_, derivative)| derivative)
            .weighted_sum(self.weights);
        if !energy.is_finite() || !d_energy_dr.is_finite() {
            return Err(EvalError::NonFinite("AD4 pair energy or derivative"));
        }
        let gradient_left = direction * d_energy_dr;
        let term_gradients = [
            radial.map(|(_, derivative)| direction * derivative),
            radial.map(|(_, derivative)| -direction * derivative),
        ];
        Ok(Ad4PairEvaluation {
            energy,
            d_energy_dr,
            gradient_left,
            gradient_right: -gradient_left,
            terms,
            term_gradients,
        })
    }

    /// Add the torsional contribution once, using the caller's AD4 torsion
    /// count and sum of the intended weighted pair contributions.
    pub fn report_score(
        &self,
        pair_energy: f64,
        n_torsions: usize,
    ) -> Result<Ad4ReportedScore, EvalError> {
        let torsional_penalty = n_torsions as f64 * self.weights.tors;
        let reported_score = pair_energy + torsional_penalty;
        if !torsional_penalty.is_finite() || !reported_score.is_finite() {
            return Err(EvalError::NonFinite("AD4 reported score"));
        }
        Ok(Ad4ReportedScore {
            pair_energy,
            n_torsions,
            torsional_penalty,
            reported_score,
        })
    }
}

pub(crate) fn validate_cutoff(cutoff: f64) -> Result<(), EvalError> {
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(EvalError::InvalidInput(
            "cutoff must be finite and positive",
        ));
    }
    Ok(())
}

pub(crate) fn pair_geometry(left: Vec3, right: Vec3) -> Result<(f64, Vec3), EvalError> {
    let delta = left - right;
    let distance = delta.norm();
    if !distance.is_finite() {
        return Err(EvalError::NonFinite("atom coordinates or pair distance"));
    }
    if distance == 0.0 {
        return Err(EvalError::SingularGeometry("coincident atom centers"));
    }
    Ok((distance, delta.try_normalize(0.0)?))
}

pub(crate) fn lj12_6(
    distance: f64,
    left: Ad4AtomParameters,
    right: Ad4AtomParameters,
) -> (f64, f64) {
    let minimum = (left.rii + right.rii) * 0.5;
    let depth = (left.epsii * right.epsii).sqrt();
    let attractive = (minimum / distance).powi(6);
    let repulsive = attractive * attractive;
    (
        depth * (repulsive - 2.0 * attractive),
        12.0 * depth * (attractive - repulsive) / distance,
    )
}

pub(crate) fn electrostatic(distance: f64, left_charge: f64, right_charge: f64) -> (f64, f64) {
    const A: f64 = -8.5525;
    const B: f64 = 78.4 - A;
    const RATE: f64 = 0.003627 * B;
    const K: f64 = 7.7839;
    // Convert elementary-charge products at angstrom distances to kcal/mol.
    const COULOMB: f64 = 332.06363;
    let exponential = K * (-RATE * distance).exp();
    let denominator = 1.0 + exponential;
    let dielectric = A + B / denominator;
    let dielectric_derivative = B * RATE * exponential / denominator.powi(2);
    let energy = (left_charge * right_charge) * COULOMB / dielectric / distance;
    let derivative = -energy * (distance.recip() + dielectric_derivative / dielectric);
    (energy, derivative)
}

pub(crate) fn desolvation(
    distance: f64,
    left: Ad4AtomParameters,
    right: Ad4AtomParameters,
    left_charge: f64,
    right_charge: f64,
) -> (f64, f64) {
    const SIGMA: f64 = 3.5;
    const CHARGE_SOLVATION: f64 = 0.01097;
    let left_solvation = left.solpar + CHARGE_SOLVATION * left_charge.abs();
    let right_solvation = right.solpar + CHARGE_SOLVATION * right_charge.abs();
    let energy = (left_solvation * right.volume + right_solvation * left.volume)
        * (-0.5 * (distance / SIGMA).powi(2)).exp();
    (energy, -energy * (distance / (SIGMA * SIGMA)))
}
