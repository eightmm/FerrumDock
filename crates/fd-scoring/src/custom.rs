//! CPU analytical sums over caller-selected atom pairs. Surface terms use
//! Vina XS radii and flags. The other terms use AD4 parameters or explicitly
//! provided partial charges, as required by each term.

use crate::ad4::{desolvation, electrostatic, lj12_6, pair_geometry, validate_cutoff, Ad4AtomType};
use crate::profiles::{profile_for, ScorerProfileId, ScorerSiteType};
use fd_core::{EvalError, Vec3};
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CustomTerm {
    Gauss {
        offset: f64,
        width: f64,
    },
    Repulsion {
        offset: f64,
    },
    Hydrophobic {
        full: f64,
        zero: f64,
    },
    HBond {
        full: f64,
        zero: f64,
    },
    /// Uses the AD4 12-6 potential for every selected pair.
    Lj12_6,
    Electrostatic,
    Desolvation,
}

impl CustomTerm {
    fn validate(self) -> Result<(), EvalError> {
        let valid = match self {
            Self::Gauss { offset, width } => offset.is_finite() && width.is_finite() && width > 0.0,
            Self::Repulsion { offset } => offset.is_finite(),
            Self::Hydrophobic { full, zero } | Self::HBond { full, zero } => {
                let span = zero - full;
                span.is_finite() && span > 0.0
            }
            Self::Lj12_6 | Self::Electrostatic | Self::Desolvation => true,
        };
        if !valid {
            return Err(EvalError::InvalidInput("invalid custom term shape"));
        }
        Ok(())
    }

    fn evaluate(self, a: &CustomSite, b: &CustomSite, r: f64) -> Result<(f64, f64), EvalError> {
        let xs = || {
            a.xs_type.zip(b.xs_type).ok_or(EvalError::InvalidInput(
                "custom surface terms require XS types",
            ))
        };
        let surface = |left, right| {
            let vina = profile_for(ScorerProfileId::Vina);
            r - (vina.radius_angstrom(left) + vina.radius_angstrom(right))
        };
        let ad4 = || {
            a.ad4_type
                .zip(b.ad4_type)
                .map(|(left, right)| (left.parameters(), right.parameters()))
                .ok_or(EvalError::InvalidInput("custom term requires AD4 types"))
        };
        let charges = || {
            a.charge.zip(b.charge).ok_or(EvalError::InvalidInput(
                "custom term requires partial charges",
            ))
        };

        Ok(match self {
            Self::Gauss { offset, width } => {
                let (left, right) = xs()?;
                let scaled = (surface(left, right) - offset) / width;
                let value = (-scaled.powi(2)).exp();
                let derivative = if value == 0.0 {
                    0.0
                } else {
                    -2.0 * scaled * value / width
                };
                (value, derivative)
            }
            Self::Repulsion { offset } => {
                let (left, right) = xs()?;
                let overlap = (surface(left, right) - offset).min(0.0);
                (overlap * overlap, 2.0 * overlap)
            }
            Self::Hydrophobic { full, zero } => {
                let (left, right) = xs()?;
                if left.hydrophobic() && right.hydrophobic() {
                    crate::descending_ramp(surface(left, right), full, zero)
                } else {
                    (0.0, 0.0)
                }
            }
            Self::HBond { full, zero } => {
                let (left, right) = xs()?;
                if (left.donor() && right.acceptor()) || (right.donor() && left.acceptor()) {
                    crate::descending_ramp(surface(left, right), full, zero)
                } else {
                    (0.0, 0.0)
                }
            }
            Self::Lj12_6 => {
                let (left, right) = ad4()?;
                lj12_6(r, left, right)
            }
            Self::Electrostatic => {
                let (left, right) = charges()?;
                electrostatic(r, left, right)
            }
            Self::Desolvation => {
                let (left, right) = ad4()?;
                let (left_charge, right_charge) = charges()?;
                desolvation(r, left, right, left_charge, right_charge)
            }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CustomSite {
    pub position: Vec3,
    pub xs_type: Option<ScorerSiteType>,
    pub ad4_type: Option<Ad4AtomType>,
    /// Partial charge in units of elementary charge, when supplied.
    pub charge: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CustomProfile {
    terms: Vec<(CustomTerm, f64)>,
    cutoff: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CustomEvaluation {
    pub energy: f64,
    /// Derivatives of the total with respect to positions, in input atom order.
    pub gradients: Vec<Vec3>,
}

impl CustomProfile {
    /// Terms are summed in the given order. Signed finite weights are allowed.
    /// Zero-weight entries are validated and contribute no data requirements.
    pub fn new(mut terms: Vec<(CustomTerm, f64)>, cutoff: f64) -> Result<Self, EvalError> {
        validate_cutoff(cutoff)?;
        for &(term, weight) in &terms {
            term.validate()?;
            if !weight.is_finite() {
                return Err(EvalError::NonFinite("custom term weight"));
            }
        }
        terms.retain(|&(_, weight)| weight != 0.0);
        Ok(Self { terms, cutoff })
    }

    /// Pairs must be unique, regardless of order. At and beyond the hard
    /// center-distance cutoff a pair contributes zero. At a ramp endpoint the
    /// radial derivative is defined as zero. Coincident centers are rejected.
    /// Nonzero terms require their corresponding site data for in-range pairs.
    pub fn evaluate(
        &self,
        atoms: &[CustomSite],
        pairs: &[(usize, usize)],
    ) -> Result<CustomEvaluation, EvalError> {
        for atom in atoms {
            if !atom.position.is_finite() || atom.charge.is_some_and(|q| !q.is_finite()) {
                return Err(EvalError::NonFinite("custom site coordinates or charge"));
            }
        }
        let mut energy = 0.0;
        let mut gradients = vec![Vec3::ZERO; atoms.len()];
        let mut seen = HashSet::with_capacity(pairs.len());
        for &(left, right) in pairs {
            let (a, b) = atoms
                .get(left)
                .zip(atoms.get(right))
                .ok_or(EvalError::InvalidInput("custom pair index out of bounds"))?;
            if !seen.insert((left.min(right), left.max(right))) {
                return Err(EvalError::InvalidInput("duplicate custom pair"));
            }
            let (distance, direction) = pair_geometry(a.position, b.position)?;
            if distance >= self.cutoff {
                continue;
            }
            let mut radial = 0.0;
            for &(term, weight) in &self.terms {
                let (value, derivative) = term.evaluate(a, b, distance)?;
                energy += weight * value;
                radial += weight * derivative;
            }
            let gradient = direction * radial;
            gradients[left] = gradients[left] + gradient;
            gradients[right] = gradients[right] - gradient;
        }
        if !energy.is_finite() || gradients.iter().any(|gradient| !gradient.is_finite()) {
            return Err(EvalError::NonFinite("custom energy or derivative"));
        }
        Ok(CustomEvaluation { energy, gradients })
    }
}

/// Version of [`element_vdw_radius`]'s table. Bump on any value change.
pub const ELEMENT_VDW_TABLE_VERSION: &str = "element-vdw-rdkit-style-v1";

/// Van der Waals radius in angstroms by atomic number (RDKit/Bondi-style
/// values). Unlisted elements are rejected rather than guessed.
pub fn element_vdw_radius(atomic_number: u8) -> Result<f64, EvalError> {
    Ok(match atomic_number {
        1 => 1.20,
        5 => 1.92,
        6 => 1.70,
        7 => 1.55,
        8 => 1.52,
        9 => 1.47,
        14 => 2.10,
        15 => 1.80,
        16 => 1.80,
        17 => 1.75,
        34 => 1.90,
        35 => 1.85,
        53 => 1.98,
        _ => {
            return Err(EvalError::InvalidInput(
                "unsupported atomic number for element vdW table",
            ))
        }
    })
}

/// C2-smooth quintic cutoff: 1 up to `r_on`, 0 from `r_off`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuinticSwitch {
    r_on: f64,
    r_off: f64,
}

impl QuinticSwitch {
    pub fn new(r_on: f64, r_off: f64) -> Result<Self, EvalError> {
        if !(r_on.is_finite() && r_off.is_finite() && r_on >= 0.0 && r_on < r_off) {
            return Err(EvalError::InvalidInput(
                "switch requires finite 0 <= r_on < r_off",
            ));
        }
        Ok(Self { r_on, r_off })
    }

    pub fn r_on(&self) -> f64 {
        self.r_on
    }

    pub fn r_off(&self) -> f64 {
        self.r_off
    }

    /// Returns `(S(r), dS/dr)`.
    pub fn value_and_derivative(&self, r: f64) -> (f64, f64) {
        if r <= self.r_on {
            return (1.0, 0.0);
        }
        if r >= self.r_off {
            return (0.0, 0.0);
        }
        let width = self.r_off - self.r_on;
        let u = (r - self.r_on) / width;
        let value = 1.0 - 10.0 * u.powi(3) + 15.0 * u.powi(4) - 6.0 * u.powi(5);
        let derivative = (-30.0 * u.powi(2) + 60.0 * u.powi(3) - 30.0 * u.powi(4)) / width;
        (value, derivative)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElementSite {
    pub position: Vec3,
    pub atomic_number: u8,
}

/// Experimental element-radius radial profile (F0). Energies are in
/// arbitrary research units, never kcal/mol Vina affinity.
#[derive(Clone, Debug, PartialEq)]
pub struct ElementRadialProfile {
    k_rep: f64,
    k_att: f64,
    d0: f64,
    sigma: f64,
    switch: QuinticSwitch,
    units: String,
    description: String,
}

impl ElementRadialProfile {
    /// `U0 = k_rep * min(d, 0)^2 - k_att * exp(-((d - d0) / sigma)^2)` with
    /// `d = r - R_i - R_j`, multiplied by `switch(r)`.
    pub fn new(
        k_rep: f64,
        k_att: f64,
        d0: f64,
        sigma: f64,
        switch: QuinticSwitch,
    ) -> Result<Self, EvalError> {
        if !(k_rep.is_finite() && k_rep >= 0.0 && k_att.is_finite() && k_att >= 0.0) {
            return Err(EvalError::InvalidInput(
                "element radial k_rep and k_att must be finite and nonnegative",
            ));
        }
        if !d0.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
            return Err(EvalError::InvalidInput(
                "element radial d0 must be finite and sigma positive",
            ));
        }
        Ok(Self {
            k_rep,
            k_att,
            d0,
            sigma,
            switch,
            units: "arbitrary research units (not kcal/mol)".to_owned(),
            description: String::new(),
        })
    }

    pub fn with_metadata(
        mut self,
        units: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        self.units = units.into();
        self.description = description.into();
        self
    }

    pub fn units(&self) -> &str {
        &self.units
    }

    pub fn description(&self) -> &str {
        &self.description
    }

    /// Returns `(U, dU/dr)` for center distance `r` and surface gap `d`.
    fn radial(&self, r: f64, d: f64) -> (f64, f64) {
        let (s, ds) = self.switch.value_and_derivative(r);
        let overlap = d.min(0.0);
        let z = (d - self.d0) / self.sigma;
        let gauss = (-z * z).exp();
        let u0 = self.k_rep * overlap * overlap - self.k_att * gauss;
        let du0 = 2.0 * self.k_rep * overlap + self.k_att * 2.0 * z / self.sigma * gauss;
        (s * u0, ds * u0 + s * du0)
    }

    pub fn evaluate(
        &self,
        atoms: &[ElementSite],
        pairs: &[(usize, usize)],
    ) -> Result<CustomEvaluation, EvalError> {
        let sites: Vec<_> = atoms
            .iter()
            .map(|a| (a.position, a.atomic_number))
            .collect();
        pair_sum(
            &sites,
            pairs,
            |a, b, r, d| {
                let _ = (a, b);
                Ok(self.radial(r, d))
            },
            self.switch.r_off(),
        )
    }
}

/// Explicit chemistry flags supplied by a validated typing step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ElementFeatures {
    pub hydrophobic: bool,
    pub donor: bool,
    pub acceptor: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElementFeatureSite {
    pub position: Vec3,
    pub atomic_number: u8,
    pub features: Option<ElementFeatures>,
}

/// Experimental element+feature score (F1): retains F0's steric + radial
/// contact potential and adds `w * exp(-((d - d0)/sigma)^2) * S(r)` for
/// hydrophobic-hydrophobic and donor-acceptor pairs, in arbitrary research
/// units.
#[derive(Clone, Debug, PartialEq)]
pub struct ElementFeatureProfile {
    radial: ElementRadialProfile,
    hydrophobic: (f64, f64, f64),
    hbond: (f64, f64, f64),
}

impl ElementFeatureProfile {
    /// Compose feature terms on top of an F0 `radial` baseline. Each feature
    /// tuple is `(weight, d0, sigma)`.
    pub fn new(
        radial: ElementRadialProfile,
        hydrophobic: (f64, f64, f64),
        hbond: (f64, f64, f64),
    ) -> Result<Self, EvalError> {
        for (w, d0, sigma) in [hydrophobic, hbond] {
            if !w.is_finite() || !d0.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
                return Err(EvalError::InvalidInput("invalid element feature term"));
            }
        }
        Ok(Self {
            radial,
            hydrophobic,
            hbond,
        })
    }

    pub fn radial(&self) -> &ElementRadialProfile {
        &self.radial
    }

    pub fn evaluate(
        &self,
        atoms: &[ElementFeatureSite],
        pairs: &[(usize, usize)],
    ) -> Result<CustomEvaluation, EvalError> {
        let need = self.hydrophobic.0 != 0.0 || self.hbond.0 != 0.0;
        if need {
            for &(l, r) in pairs {
                for i in [l, r] {
                    if atoms.get(i).is_some_and(|a| a.features.is_none()) {
                        return Err(EvalError::InvalidInput(
                            "element feature terms require site features",
                        ));
                    }
                }
            }
        }
        let sites: Vec<_> = atoms
            .iter()
            .map(|a| (a.position, a.atomic_number))
            .collect();
        let gauss = |(w, d0, sigma): (f64, f64, f64), d: f64| {
            let z = (d - d0) / sigma;
            let g = (-z * z).exp();
            (w * g, -2.0 * w * z / sigma * g)
        };
        pair_sum(
            &sites,
            pairs,
            |a, b, r, d| {
                let (mut energy, mut radial_grad) = self.radial.radial(r, d);
                if let (Some(fa), Some(fb)) = (atoms[a].features, atoms[b].features) {
                    let (s, ds) = self.radial.switch.value_and_derivative(r);
                    let (mut u, mut du) = (0.0, 0.0);
                    if fa.hydrophobic && fb.hydrophobic {
                        let (v, dv) = gauss(self.hydrophobic, d);
                        u += v;
                        du += dv;
                    }
                    if (fa.donor && fb.acceptor) || (fa.acceptor && fb.donor) {
                        let (v, dv) = gauss(self.hbond, d);
                        u += v;
                        du += dv;
                    }
                    energy += s * u;
                    radial_grad += ds * u + s * du;
                }
                Ok((energy, radial_grad))
            },
            self.radial.switch.r_off(),
        )
    }
}

/// Shared pair loop: `term(left, right, r, gap)` returns `(U, dU/dr)`.
fn pair_sum(
    sites: &[(Vec3, u8)],
    pairs: &[(usize, usize)],
    term: impl Fn(usize, usize, f64, f64) -> Result<(f64, f64), EvalError>,
    r_off: f64,
) -> Result<CustomEvaluation, EvalError> {
    if sites.iter().any(|(p, _)| !p.is_finite()) {
        return Err(EvalError::NonFinite("element site coordinates"));
    }
    let mut seen = HashSet::with_capacity(pairs.len());
    for &(left, right) in pairs {
        if left >= sites.len() || right >= sites.len() {
            return Err(EvalError::InvalidInput("element pair index out of bounds"));
        }
        if !seen.insert((left.min(right), left.max(right))) {
            return Err(EvalError::InvalidInput("duplicate element pair"));
        }
        element_vdw_radius(sites[left].1)?;
        element_vdw_radius(sites[right].1)?;
    }
    let mut energy = 0.0;
    let mut gradients = vec![Vec3::ZERO; sites.len()];
    for &(left, right) in pairs {
        let (distance, direction) = pair_geometry(sites[left].0, sites[right].0)?;
        if distance >= r_off {
            continue;
        }
        let gap =
            distance - element_vdw_radius(sites[left].1)? - element_vdw_radius(sites[right].1)?;
        let (value, radial) = term(left, right, distance, gap)?;
        energy += value;
        let gradient = direction * radial;
        gradients[left] = gradients[left] + gradient;
        gradients[right] = gradients[right] - gradient;
    }
    if !energy.is_finite() || gradients.iter().any(|g| !g.is_finite()) {
        return Err(EvalError::NonFinite("element energy or derivative"));
    }
    Ok(CustomEvaluation { energy, gradients })
}
