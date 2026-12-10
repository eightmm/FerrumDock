use super::topology::{template, SUPPORTED_NAMES};
use super::{angular_distance_sq, label, wrap, Digest, RotamerError};
use std::cmp::Ordering;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_3, PI};

const HEURISTIC_VERSION: &str = "fd-heuristic-rotamer-priors-v1";
const MAX_BINS: usize = 2_048;
const MAX_PRIORS: usize = 32_768;
const MAX_PER_BIN: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BackboneAngles {
    pub phi: f64,
    pub psi: f64,
}

impl BackboneAngles {
    fn values(self) -> [f64; 2] {
        [self.phi, self.psi]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RotamerPrior {
    pub chi: Vec<f64>,
    pub probability: f64,
}

/// A residue-specific prior. Conditioned bins use nearest periodic phi/psi
/// distance. An unconditional bin is usable when the residue has no conditioned
/// bins, and a missing residue has no implicit prior.
#[derive(Clone, Debug, PartialEq)]
pub struct RotamerBin {
    pub residue_name: String,
    pub backbone_center: Option<BackboneAngles>,
    pub rotamers: Vec<RotamerPrior>,
}

/// Dimensionless sum of negative log prior probabilities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StatisticalPenalty(pub f64);

#[derive(Debug)]
pub struct RotamerTable {
    version: String,
    bins: Vec<RotamerBin>,
    sha256: String,
}

impl RotamerTable {
    /// Use caller-supplied radians in `[-π, π]` and positive probabilities
    /// summing to one per bin (absolute tolerance 1e-8).
    pub fn new(version: &str, mut bins: Vec<RotamerBin>) -> Result<Self, RotamerError> {
        if !label(version, 128) || bins.is_empty() || bins.len() > MAX_BINS {
            return Err(RotamerError::InvalidTable("invalid version or bin count"));
        }
        let mut total_priors = 0;
        for bin in &mut bins {
            let n_chi = template(&bin.residue_name)
                .ok_or(RotamerError::InvalidTable("unsupported residue in table"))?
                .chis
                .len();
            if bin.rotamers.is_empty() || bin.rotamers.len() > MAX_PER_BIN {
                return Err(RotamerError::InvalidTable("invalid rotamer count in bin"));
            }
            total_priors += bin.rotamers.len();
            if total_priors > MAX_PRIORS {
                return Err(RotamerError::InvalidTable("too many total rotamers"));
            }
            if let Some(center) = &mut bin.backbone_center {
                center.phi = canonical(center.phi)?;
                center.psi = canonical(center.psi)?;
            }
            for prior in &mut bin.rotamers {
                if prior.chi.len() != n_chi
                    || !(prior.probability > 0.0 && prior.probability <= 1.0)
                {
                    return Err(RotamerError::InvalidTable(
                        "invalid chi count or probability",
                    ));
                }
                for angle in &mut prior.chi {
                    *angle = canonical(*angle)?;
                }
            }
            bin.rotamers
                .sort_unstable_by(|a, b| compare(&a.chi, &b.chi));
            let sum: f64 = bin.rotamers.iter().map(|prior| prior.probability).sum();
            if (sum - 1.0).abs() > 1e-8 {
                return Err(RotamerError::InvalidTable("probabilities must sum to one"));
            }
            for i in 0..bin.rotamers.len() {
                let prior = &bin.rotamers[i];
                if bin.rotamers[..i]
                    .iter()
                    .any(|earlier| angular_distance_sq(&earlier.chi, &prior.chi) <= 1e-24)
                {
                    return Err(RotamerError::InvalidTable("duplicate periodic chi prior"));
                }
                bin.rotamers[i].probability /= sum;
                if bin.rotamers[i].probability == 0.0 {
                    return Err(RotamerError::InvalidTable("probability underflow"));
                }
            }
        }
        bins.sort_unstable_by(|a, b| {
            a.residue_name.cmp(&b.residue_name).then_with(|| {
                match (a.backbone_center, b.backbone_center) {
                    (Some(left), Some(right)) => compare(&left.values(), &right.values()),
                    (None, None) => Ordering::Equal,
                    (None, Some(_)) => Ordering::Less,
                    (Some(_), None) => Ordering::Greater,
                }
            })
        });
        if bins.windows(2).any(|pair| {
            pair[0].residue_name == pair[1].residue_name
                && pair[0].backbone_center == pair[1].backbone_center
        }) {
            return Err(RotamerError::InvalidTable(
                "duplicate periodic backbone bin",
            ));
        }
        let mut digest = Digest::new("fd-rotamer-table-v1");
        digest.text(version);
        digest.u64(bins.len() as u64);
        for bin in &bins {
            digest.text(&bin.residue_name);
            digest.u64(u64::from(bin.backbone_center.is_some()));
            if let Some(center) = bin.backbone_center {
                digest.float(center.phi);
                digest.float(center.psi);
            }
            digest.u64(bin.rotamers.len() as u64);
            for prior in &bin.rotamers {
                for &angle in &prior.chi {
                    digest.float(angle);
                }
                digest.float(prior.probability);
            }
        }
        Ok(Self {
            version: version.to_owned(),
            bins,
            sha256: digest.finish(),
        })
    }

    /// Equal-weight prior over idealized staggered modes and quadrantal
    /// terminal planar modes. This table contains no empirical distributions.
    pub fn heuristic() -> Self {
        let bins = SUPPORTED_NAMES
            .iter()
            .map(|&name| {
                let template = template(name).expect("supported residue");
                let mut combinations = vec![Vec::new()];
                for i in 0..template.chis.len() {
                    let modes: &[f64] = if template.terminal_planar && i + 1 == template.chis.len()
                    {
                        &[-FRAC_PI_2, 0.0, FRAC_PI_2, PI]
                    } else {
                        &[-FRAC_PI_3, FRAC_PI_3, PI]
                    };
                    combinations = combinations
                        .into_iter()
                        .flat_map(|prefix| {
                            modes.iter().map(move |&angle| {
                                let mut chi = prefix.clone();
                                chi.push(angle);
                                chi
                            })
                        })
                        .collect();
                }
                let probability = 1.0 / combinations.len() as f64;
                RotamerBin {
                    residue_name: name.to_owned(),
                    backbone_center: None,
                    rotamers: combinations
                        .into_iter()
                        .map(|chi| RotamerPrior { chi, probability })
                        .collect(),
                }
            })
            .collect();
        Self::new(HEURISTIC_VERSION, bins).expect("built-in rotamer table")
    }

    pub fn version(&self) -> &str {
        &self.version
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    pub fn query(
        &self,
        residue_name: &str,
        backbone: BackboneAngles,
    ) -> Result<Option<&[RotamerPrior]>, RotamerError> {
        if !backbone.phi.is_finite() || !backbone.psi.is_finite() {
            return Err(RotamerError::InvalidInput("nonfinite backbone angles"));
        }
        let angles = backbone.values().map(wrap);
        Ok(self
            .bins
            .iter()
            .filter(|bin| bin.residue_name == residue_name)
            .min_by(|a, b| {
                let distance = |bin: &RotamerBin| {
                    bin.backbone_center.map_or(f64::INFINITY, |center| {
                        angular_distance_sq(&center.values(), &angles)
                    })
                };
                distance(a).total_cmp(&distance(b))
            })
            .map(|bin| bin.rotamers.as_slice()))
    }
}

fn canonical(angle: f64) -> Result<f64, RotamerError> {
    if !(-PI..=PI).contains(&angle) {
        return Err(RotamerError::InvalidTable("angle outside [-pi, pi]"));
    }
    Ok(wrap(angle))
}

fn compare(left: &[f64], right: &[f64]) -> Ordering {
    left.iter()
        .zip(right)
        .map(|(a, b)| a.total_cmp(b))
        .find(|&order| order != Ordering::Equal)
        .unwrap_or(Ordering::Equal)
}
