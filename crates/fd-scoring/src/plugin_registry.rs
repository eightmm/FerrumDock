//! Named registry of empirical scoring profiles: the built-in Vina, Vinardo and
//! AD4 profiles plus user-configured weighted sums of [`CustomTerm`]s.
//!
//! Empirical energies stay separate from machine-learned predictions. An
//! external prediction may be recorded on a profile only with a finite
//! calibration to the empirical energy scale; it is never added into the
//! empirical energy computed here and is exposed separately.

use crate::custom::{CustomEvaluation, CustomProfile, CustomSite, CustomTerm};
use fd_core::EvalError;
use std::collections::BTreeMap;

pub const BUILTIN_NAMES: [&str; 3] = ["vina", "vinardo", "ad4"];

/// Linear map `empirical_units = scale * raw + offset` for an external
/// prediction. `scale` must be finite and nonzero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibration {
    pub scale: f64,
    pub offset: f64,
}

/// An external (e.g. ML) prediction attached to a profile. Without a valid
/// calibration it is rejected rather than mixed with empirical terms.
#[derive(Clone, Debug, PartialEq)]
pub struct ExternalTerm {
    pub source: String,
    pub weight: f64,
    pub calibration: Option<Calibration>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CustomProfileSpec {
    pub id: String,
    pub terms: Vec<(CustomTerm, f64)>,
    pub cutoff: f64,
    pub external: Vec<ExternalTerm>,
}

#[derive(Clone, Debug)]
pub struct RegisteredCustom {
    spec: CustomProfileSpec,
    profile: CustomProfile,
}

impl RegisteredCustom {
    pub fn spec(&self) -> &CustomProfileSpec {
        &self.spec
    }

    /// Empirical energy only; external terms are not included.
    pub fn evaluate(
        &self,
        atoms: &[CustomSite],
        pairs: &[(usize, usize)],
    ) -> Result<CustomEvaluation, EvalError> {
        self.profile.evaluate(atoms, pairs)
    }

    /// Calibrated external terms, reported separately from the empirical energy.
    pub fn external_terms(&self) -> &[ExternalTerm] {
        &self.spec.external
    }
}

#[derive(Clone, Debug)]
pub enum ProfileEntry {
    Builtin(&'static str),
    Custom(RegisteredCustom),
}

#[derive(Clone, Debug)]
pub struct ProfileRegistry {
    custom: BTreeMap<String, RegisteredCustom>,
}

impl Default for ProfileRegistry {
    fn default() -> Self {
        Self::new()
    }
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

impl ProfileRegistry {
    pub fn new() -> Self {
        Self {
            custom: BTreeMap::new(),
        }
    }

    /// Validates and registers a custom profile. Rejects invalid or duplicate
    /// ids (including built-in names), non-finite parameters, and external
    /// predictions lacking a finite nonzero-scale calibration.
    pub fn register(&mut self, spec: CustomProfileSpec) -> Result<(), EvalError> {
        if !valid_id(&spec.id) {
            return Err(EvalError::InvalidInput(
                "profile id must be 1-64 chars of [a-z0-9_-]",
            ));
        }
        if BUILTIN_NAMES.contains(&spec.id.as_str()) || self.custom.contains_key(&spec.id) {
            return Err(EvalError::InvalidInput("duplicate profile id"));
        }
        for ext in &spec.external {
            if !ext.weight.is_finite() {
                return Err(EvalError::NonFinite("external term weight"));
            }
            match ext.calibration {
                Some(c) if c.scale.is_finite() && c.offset.is_finite() && c.scale != 0.0 => {}
                _ => {
                    return Err(EvalError::InvalidInput(
                        "external prediction requires finite nonzero-scale calibration",
                    ))
                }
            }
        }
        let profile = CustomProfile::new(spec.terms.clone(), spec.cutoff)?;
        self.custom
            .insert(spec.id.clone(), RegisteredCustom { spec, profile });
        Ok(())
    }

    /// Exact, case-sensitive lookup. Unknown names are an error.
    pub fn lookup(&self, name: &str) -> Result<ProfileEntry, EvalError> {
        if let Some(builtin) = BUILTIN_NAMES.iter().find(|&&n| n == name) {
            return Ok(ProfileEntry::Builtin(builtin));
        }
        self.custom
            .get(name)
            .cloned()
            .map(ProfileEntry::Custom)
            .ok_or(EvalError::InvalidInput("unknown scoring profile name"))
    }

    /// Built-ins first, then custom ids in sorted order.
    pub fn names(&self) -> Vec<String> {
        BUILTIN_NAMES
            .iter()
            .map(|n| n.to_string())
            .chain(self.custom.keys().cloned())
            .collect()
    }
}
