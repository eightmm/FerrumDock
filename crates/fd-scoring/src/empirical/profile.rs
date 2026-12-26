//! Versioned empirical scoring profile schema, validation, and canonical hash.

use crate::profiles::ScorerProfileId;
use fd_core::sha256::Sha256;
use fd_core::{EvalError, ScoreDirection};

pub const EMPIRICAL_PROFILE_SCHEMA: &str = "fd-empirical-profile-v1";

/// Explicit score unit; never falsely claims `kcal/mol` without calibration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EmpiricalScoreUnit {
    DimensionlessEmpirical,
    CalibratedKcalMol,
}

impl EmpiricalScoreUnit {
    pub const fn label(self) -> &'static str {
        match self {
            Self::DimensionlessEmpirical => "empirical-units",
            Self::CalibratedKcalMol => "kcal/mol",
        }
    }
}

/// Linear weights applied to raw interaction terms (lower total is better).
/// Convention: favorable interaction terms are NEGATIVE (e.g. `hbond < 0`),
/// penalty terms are POSITIVE (e.g. `torsion_strain > 0`, `buried_polar > 0`).
/// So all physical weights are normally non-negative.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmpiricalTermWeights {
    pub base_inter: f64,
    pub base_intra: f64,
    /// Optional Vinardo intermolecular blend weight (used by Panel-v2-promoted `core_v2`).
    pub vinardo_inter: f64,
    /// Optional Vinardo intramolecular blend weight (used by Panel-v2-promoted `core_v2`).
    pub vinardo_intra: f64,
    pub hbond: f64,
    pub pi_parallel: f64,
    pub pi_tshaped: f64,
    pub cation_pi: f64,
    pub ionic_attract: f64,
    pub ionic_repulse: f64,
    pub hydrophobic_sat: f64,
    pub torsion_strain: f64,
    pub electrostatic: f64,
    pub vdw: f64,
    pub buried_polar: f64,
    pub halogen_bond: f64,
    /// R2 PoseBusters Pauli hard-wall clash penalty (`gamma = 0.76`, `>= 0`).
    pub pb_wall: f64,
    /// R3 saturated first-shell metal coordination (`<= 0`, inert on non-metal receptors).
    pub metal_coord: f64,
    /// R4a one-sided flexible-OH cone-max Vina H-bond geometric cancellation residual (`>= 0`).
    pub hbond_geom_resid: f64,
    /// R4a permutation-invariant torsion strain hinge `max(0, E_strain - 2.0)` (`>= 0`).
    pub torsion_strain_hinge: f64,
}

impl Default for EmpiricalTermWeights {
    fn default() -> Self {
        Self {
            base_inter: 0.0,
            base_intra: 0.0,
            vinardo_inter: 0.0,
            vinardo_intra: 0.0,
            hbond: 0.0,
            pi_parallel: 0.0,
            pi_tshaped: 0.0,
            cation_pi: 0.0,
            ionic_attract: 0.0,
            ionic_repulse: 0.0,
            hydrophobic_sat: 0.0,
            torsion_strain: 0.0,
            electrostatic: 0.0,
            vdw: 0.0,
            buried_polar: 0.0,
            halogen_bond: 0.0,
            pb_wall: 0.0,
            metal_coord: 0.0,
            hbond_geom_resid: 0.0,
            torsion_strain_hinge: 0.0,
        }
    }
}

impl EmpiricalTermWeights {
    pub fn iter(&self) -> [f64; 20] {
        [
            self.base_inter,
            self.base_intra,
            self.hbond,
            self.pi_parallel,
            self.pi_tshaped,
            self.cation_pi,
            self.ionic_attract,
            self.ionic_repulse,
            self.hydrophobic_sat,
            self.torsion_strain,
            self.electrostatic,
            self.vdw,
            self.buried_polar,
            self.halogen_bond,
            self.pb_wall,
            self.metal_coord,
            self.hbond_geom_resid,
            self.torsion_strain_hinge,
            self.vinardo_inter,
            self.vinardo_intra,
        ]
    }
}

/// Physical distance, angular, screening, and saturation parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmpiricalTermParams {
    pub cutoff: f64,
    // H-bond explicit H-A radial window (A)
    pub hb_exp_start: f64,
    pub hb_exp_lo: f64,
    pub hb_exp_hi: f64,
    pub hb_exp_end: f64,
    // H-bond virtual D-A radial window (A)
    pub hb_virt_start: f64,
    pub hb_virt_lo: f64,
    pub hb_virt_hi: f64,
    pub hb_virt_end: f64,
    // H-bond angle/role modifiers
    pub hb_cos_lo: f64,
    pub hb_cos_hi: f64,
    pub hb_charged_mult: f64,
    pub hb_backbone_mult: f64,
    pub hb_use_saturation: bool,
    // Aromatic pi-stacking
    pub pi_axial_start: f64,
    pub pi_axial_lo: f64,
    pub pi_axial_hi: f64,
    pub pi_axial_end: f64,
    pub pi_lat_sigma: f64,
    pub pi_t_start: f64,
    pub pi_t_lo: f64,
    pub pi_t_hi: f64,
    pub pi_t_end: f64,
    // Cation-pi
    pub catpi_start: f64,
    pub catpi_lo: f64,
    pub catpi_hi: f64,
    pub catpi_end: f64,
    // Ionic / salt bridge
    pub ionic_softcore: f64,
    pub ionic_kappa: f64,
    pub ionic_switch_on: f64,
    pub ionic_switch_off: f64,
    pub ionic_sat_gamma: f64,
    // Hydrophobic contact
    pub hydro_full: f64,
    pub hydro_zero: f64,
    pub hydro_use_saturation: bool,
    pub hydro_size_bias_alpha: f64,
    // Optional electrostatics (partial charges) & soft-core vdW
    pub elec_softcore: f64,
    pub elec_switch_on: f64,
    pub elec_switch_off: f64,
    pub vdw_softcore: f64,
    pub vdw_switch_on: f64,
    pub vdw_switch_off: f64,
    // Buried polar
    pub buried_r_on: f64,
    pub buried_r_off: f64,
    pub buried_thresh: f64,
    pub buried_width: f64,
    // Halogen bond
    pub halo_start: f64,
    pub halo_lo: f64,
    pub halo_hi: f64,
    pub halo_end: f64,
}

impl Default for EmpiricalTermParams {
    fn default() -> Self {
        Self {
            cutoff: 8.0,
            hb_exp_start: 1.2,
            hb_exp_lo: 1.7,
            hb_exp_hi: 2.2,
            hb_exp_end: 3.2,
            hb_virt_start: 2.2,
            hb_virt_lo: 2.6,
            hb_virt_hi: 3.1,
            hb_virt_end: 3.8,
            hb_cos_lo: 0.0,
            hb_cos_hi: 0.85,
            hb_charged_mult: 1.25,
            hb_backbone_mult: 1.05,
            hb_use_saturation: true,
            pi_axial_start: 2.6,
            pi_axial_lo: 3.2,
            pi_axial_hi: 4.0,
            pi_axial_end: 4.8,
            pi_lat_sigma: 1.6,
            pi_t_start: 3.6,
            pi_t_lo: 4.3,
            pi_t_hi: 5.2,
            pi_t_end: 6.2,
            catpi_start: 2.5,
            catpi_lo: 3.2,
            catpi_hi: 4.5,
            catpi_end: 6.0,
            ionic_softcore: 1.5,
            ionic_kappa: 0.127,
            ionic_switch_on: 5.0,
            ionic_switch_off: 8.0,
            ionic_sat_gamma: 0.65,
            hydro_full: 0.0,
            hydro_zero: 2.5,
            hydro_use_saturation: true,
            hydro_size_bias_alpha: 0.0,
            elec_softcore: 1.5,
            elec_switch_on: 6.0,
            elec_switch_off: 8.0,
            vdw_softcore: 0.75,
            vdw_switch_on: 6.0,
            vdw_switch_off: 8.0,
            buried_r_on: 3.5,
            buried_r_off: 4.5,
            buried_thresh: 8.0,
            buried_width: 2.0,
            halo_start: 2.5,
            halo_lo: 2.8,
            halo_hi: 3.4,
            halo_end: 4.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EmpiricalScoringProfile {
    pub profile_id: String,
    pub schema_version: String,
    pub parameter_version: String,
    pub base_profile: Option<ScorerProfileId>,
    pub include_base_intra: bool,
    pub allow_vdw_with_base: bool,
    pub weights: EmpiricalTermWeights,
    pub params: EmpiricalTermParams,
    pub score_unit: EmpiricalScoreUnit,
    pub score_direction: ScoreDirection,
    pub cpu_supported: bool,
    pub gpu_supported: bool,
    pub provenance: String,
}

impl EmpiricalScoringProfile {
    /// Exploratory unfitted reranking profile layered on direct Vina.
    /// Trial biophysical weights (NOT fitted to any benchmark panel).
    pub fn rank_v1() -> Self {
        Self {
            profile_id: "empirical-rank-v1".to_owned(),
            schema_version: EMPIRICAL_PROFILE_SCHEMA.to_owned(),
            parameter_version: "0.1.0-unfitted".to_owned(),
            base_profile: Some(ScorerProfileId::Vina),
            include_base_intra: true,
            allow_vdw_with_base: false,
            weights: EmpiricalTermWeights {
                base_inter: 1.0,
                base_intra: 1.0,
                hbond: 0.6,
                pi_parallel: 0.5,
                pi_tshaped: 0.35,
                cation_pi: 0.5,
                ionic_attract: 0.6,
                ionic_repulse: 0.4,
                hydrophobic_sat: 0.15,
                torsion_strain: 0.25,
                electrostatic: 0.0,
                vdw: 0.0,
                buried_polar: 0.15,
                halogen_bond: 0.3,
                ..EmpiricalTermWeights::default()
            },
            params: EmpiricalTermParams::default(),
            score_unit: EmpiricalScoreUnit::DimensionlessEmpirical,
            score_direction: ScoreDirection::LowerIsBetter,
            cpu_supported: true,
            gpu_supported: false,
            provenance: "Clean-room FerrumDock biophysical trial weights v0.1.0 (unfitted); no external GPL parameters.".to_owned(),
        }
    }

    /// Sparse zero-loss biophysical core layered on direct Vina (`ionic + hydro_sat + halogen`).
    /// Excludes noisy H-bond/aromatic terms that degraded held-out ranking in P3/P4.
    pub fn core_v1() -> Self {
        Self {
            profile_id: "empirical-core-v1".to_owned(),
            schema_version: EMPIRICAL_PROFILE_SCHEMA.to_owned(),
            parameter_version: "0.1.0-sparse-core".to_owned(),
            base_profile: Some(ScorerProfileId::Vina),
            include_base_intra: true,
            allow_vdw_with_base: false,
            weights: EmpiricalTermWeights {
                base_inter: 1.0,
                base_intra: 1.0,
                ionic_attract: 0.6,
                ionic_repulse: 0.4,
                hydrophobic_sat: 0.15,
                halogen_bond: 0.3,
                ..EmpiricalTermWeights::default()
            },
            params: EmpiricalTermParams::default(),
            score_unit: EmpiricalScoreUnit::DimensionlessEmpirical,
            score_direction: ScoreDirection::LowerIsBetter,
            cpu_supported: true,
            gpu_supported: false,
            provenance: "Clean-room FerrumDock sparse core v0.1.0 (unfitted {ionic, hydro_sat, halogen} over direct Vina sum); zero regression losses on P3/P4 held-out and PB2.".to_owned(),
        }
    }

    /// Returns `true` when this profile includes an explicit Vinardo blend
    /// (`vinardo_inter != 0.0 || vinardo_intra != 0.0`) alongside a Vina base.
    pub fn uses_vinardo_blend(&self) -> bool {
        self.weights.vinardo_inter != 0.0
            || (self.include_base_intra && self.weights.vinardo_intra != 0.0)
    }

    /// Panel-v2 gate-promoted `empirical-core-v2` (`A8_promoted_combined`):
    /// `0.75 * (vina_inter + vina_intra) + 0.25 * (vinardo_inter + vinardo_intra)`
    /// `+ (core_v1 - vina_sum) + 1.0 * pb_wall(0.76)`.
    ///
    /// Preserves exact `core_v1` extra weights (`ionic_attract=0.6`,
    /// `ionic_repulse=0.4`, `hydrophobic_sat=0.15`, `halogen_bond=0.3`),
    /// adds the R2 PoseBusters 0.6.5 Pauli hard-wall (`pb_wall=1.0`), and
    /// blends 25% Vinardo into the Vina base (zero PB2 fitting).
    pub fn core_v2() -> Self {
        Self {
            profile_id: "empirical-core-v2".to_owned(),
            schema_version: EMPIRICAL_PROFILE_SCHEMA.to_owned(),
            parameter_version: "0.2.1-panel-v2-promoted".to_owned(),
            base_profile: Some(ScorerProfileId::Vina),
            include_base_intra: true,
            allow_vdw_with_base: false,
            weights: EmpiricalTermWeights {
                base_inter: 0.75,
                base_intra: 0.75,
                vinardo_inter: 0.25,
                vinardo_intra: 0.25,
                ionic_attract: 0.6,
                ionic_repulse: 0.4,
                hydrophobic_sat: 0.15,
                halogen_bond: 0.3,
                pb_wall: 1.0,
                ..EmpiricalTermWeights::default()
            },
            params: EmpiricalTermParams::default(),
            score_unit: EmpiricalScoreUnit::DimensionlessEmpirical,
            score_direction: ScoreDirection::LowerIsBetter,
            cpu_supported: true,
            gpu_supported: false,
            provenance: "Clean-room FerrumDock core-v2 v0.2.1 (Panel v2 gate-promoted A8_promoted_combined: 0.75*Vina + 0.25*Vinardo + core_v1 extras + R2 pb_wall(0.76)); zero PB2 fitting.".to_owned(),
        }
    }

    /// Deployable P4 fitted ranking profile (5-fold target-grouped CV on Panel v2 dev).
    /// Zero Python or external ML dependency: loads embedded key=value artifact.
    pub fn rank_v2_fitted() -> Result<Self, EvalError> {
        Self::from_kv_artifact(include_str!("weights_rank_v2.kv"))
    }

    /// Exploratory Vina-free empirical profile (`D01`).
    pub fn pure_v1() -> Self {
        Self {
            profile_id: "empirical-pure-v1".to_owned(),
            schema_version: EMPIRICAL_PROFILE_SCHEMA.to_owned(),
            parameter_version: "0.1.0-unfitted".to_owned(),
            base_profile: None,
            include_base_intra: false,
            allow_vdw_with_base: false,
            weights: EmpiricalTermWeights {
                base_inter: 0.0,
                base_intra: 0.0,
                hbond: 1.2,
                pi_parallel: 0.8,
                pi_tshaped: 0.5,
                cation_pi: 0.9,
                ionic_attract: 1.0,
                ionic_repulse: 0.6,
                hydrophobic_sat: 0.45,
                torsion_strain: 0.3,
                electrostatic: 0.5,
                vdw: 0.35,
                buried_polar: 0.25,
                halogen_bond: 0.4,
                ..EmpiricalTermWeights::default()
            },
            params: EmpiricalTermParams::default(),
            score_unit: EmpiricalScoreUnit::DimensionlessEmpirical,
            score_direction: ScoreDirection::LowerIsBetter,
            cpu_supported: true,
            gpu_supported: false,
            provenance: "Clean-room FerrumDock Vina-free empirical profile v0.1.0 (unfitted); soft-core vdW + distance-dependent electrostatics.".to_owned(),
        }
    }

    pub fn validate(&self) -> Result<(), EvalError> {
        if self.profile_id.is_empty() || self.schema_version != EMPIRICAL_PROFILE_SCHEMA {
            return Err(EvalError::InvalidInput(
                "invalid empirical profile schema or id",
            ));
        }
        if self.weights.iter().iter().any(|w| !w.is_finite()) {
            return Err(EvalError::NonFinite("empirical profile weight"));
        }
        if self.base_profile == Some(ScorerProfileId::Vinardo) && self.uses_vinardo_blend() {
            return Err(EvalError::InvalidInput(
                "vinardo blend weights cannot be combined with base_profile = vinardo",
            ));
        }
        let p = &self.params;
        let check_pos = |v: f64, msg| {
            if !v.is_finite() || v <= 0.0 {
                Err(EvalError::InvalidInput(msg))
            } else {
                Ok(())
            }
        };
        let check_window = |a: f64, b: f64, c: f64, d: f64, msg| {
            if !(a.is_finite()
                && b.is_finite()
                && c.is_finite()
                && d.is_finite()
                && a < b
                && b <= c
                && c < d)
            {
                Err(EvalError::InvalidInput(msg))
            } else {
                Ok(())
            }
        };
        check_pos(p.cutoff, "cutoff must be finite and positive")?;
        check_window(
            p.hb_exp_start,
            p.hb_exp_lo,
            p.hb_exp_hi,
            p.hb_exp_end,
            "invalid explicit hbond radial window",
        )?;
        check_window(
            p.hb_virt_start,
            p.hb_virt_lo,
            p.hb_virt_hi,
            p.hb_virt_end,
            "invalid virtual hbond radial window",
        )?;
        check_window(
            p.pi_axial_start,
            p.pi_axial_lo,
            p.pi_axial_hi,
            p.pi_axial_end,
            "invalid pi axial window",
        )?;
        check_window(
            p.pi_t_start,
            p.pi_t_lo,
            p.pi_t_hi,
            p.pi_t_end,
            "invalid pi T-shaped window",
        )?;
        check_window(
            p.catpi_start,
            p.catpi_lo,
            p.catpi_hi,
            p.catpi_end,
            "invalid cation-pi window",
        )?;
        check_window(
            p.halo_start,
            p.halo_lo,
            p.halo_hi,
            p.halo_end,
            "invalid halogen bond window",
        )?;
        if !(p.hb_cos_lo.is_finite() && p.hb_cos_hi.is_finite() && p.hb_cos_lo < p.hb_cos_hi) {
            return Err(EvalError::InvalidInput("invalid hbond cosine window"));
        }
        check_pos(p.pi_lat_sigma, "pi_lat_sigma must be positive")?;
        check_pos(p.ionic_softcore, "ionic_softcore must be positive")?;
        check_pos(p.elec_softcore, "elec_softcore must be positive")?;
        check_pos(p.vdw_softcore, "vdw_softcore must be positive")?;
        check_pos(p.buried_width, "buried_width must be positive")?;
        if !(p.ionic_switch_on < p.ionic_switch_off && p.ionic_switch_off <= p.cutoff) {
            return Err(EvalError::InvalidInput("invalid ionic switch range"));
        }
        if !(p.elec_switch_on < p.elec_switch_off && p.elec_switch_off <= p.cutoff) {
            return Err(EvalError::InvalidInput(
                "invalid electrostatic switch range",
            ));
        }
        if !(p.vdw_switch_on < p.vdw_switch_off && p.vdw_switch_off <= p.cutoff) {
            return Err(EvalError::InvalidInput("invalid vdw switch range"));
        }
        if !(p.buried_r_on < p.buried_r_off && p.buried_r_off <= p.cutoff) {
            return Err(EvalError::InvalidInput("invalid buried polar switch range"));
        }
        if !(p.hydro_full < p.hydro_zero && p.hydro_size_bias_alpha >= 0.0) {
            return Err(EvalError::InvalidInput("invalid hydrophobic parameters"));
        }
        if !self.allow_vdw_with_base && self.base_profile.is_some() && self.weights.vdw != 0.0 {
            return Err(EvalError::InvalidInput(
                "cannot combine non-zero vdw weight with Vina/Vinardo base without allow_vdw_with_base",
            ));
        }
        if self.params.hb_exp_end > p.cutoff || self.params.hb_virt_end > p.cutoff {
            return Err(EvalError::InvalidInput("hbond window exceeds cutoff"));
        }
        if self.params.pi_t_end > p.cutoff || self.params.catpi_end > p.cutoff {
            return Err(EvalError::InvalidInput("aromatic window exceeds cutoff"));
        }
        Ok(())
    }

    /// Deterministic SHA-256 hex digest over canonical schema, base, weights, and params.
    pub fn parameter_hash(&self) -> String {
        let mut h = Sha256::new();
        h.update(self.schema_version.as_bytes());
        h.update(b"\n");
        h.update(self.profile_id.as_bytes());
        h.update(b"\n");
        h.update(self.parameter_version.as_bytes());
        h.update(b"\n");
        let base_label = match self.base_profile {
            Some(ScorerProfileId::Vina) => b"vina".as_slice(),
            Some(ScorerProfileId::Vinardo) => b"vinardo".as_slice(),
            None => b"none".as_slice(),
        };
        h.update(base_label);
        h.update(&[
            u8::from(self.include_base_intra),
            u8::from(self.allow_vdw_with_base),
        ]);
        for w in self.weights.iter() {
            h.update(&(w + 0.0).to_bits().to_le_bytes());
        }
        let p = &self.params;
        for v in [
            p.cutoff,
            p.hb_exp_start,
            p.hb_exp_lo,
            p.hb_exp_hi,
            p.hb_exp_end,
            p.hb_virt_start,
            p.hb_virt_lo,
            p.hb_virt_hi,
            p.hb_virt_end,
            p.hb_cos_lo,
            p.hb_cos_hi,
            p.hb_charged_mult,
            p.hb_backbone_mult,
            p.pi_axial_start,
            p.pi_axial_lo,
            p.pi_axial_hi,
            p.pi_axial_end,
            p.pi_lat_sigma,
            p.pi_t_start,
            p.pi_t_lo,
            p.pi_t_hi,
            p.pi_t_end,
            p.catpi_start,
            p.catpi_lo,
            p.catpi_hi,
            p.catpi_end,
            p.ionic_softcore,
            p.ionic_kappa,
            p.ionic_switch_on,
            p.ionic_switch_off,
            p.ionic_sat_gamma,
            p.hydro_full,
            p.hydro_zero,
            p.hydro_size_bias_alpha,
            p.elec_softcore,
            p.elec_switch_on,
            p.elec_switch_off,
            p.vdw_softcore,
            p.vdw_switch_on,
            p.vdw_switch_off,
            p.buried_r_on,
            p.buried_r_off,
            p.buried_thresh,
            p.buried_width,
            p.halo_start,
            p.halo_lo,
            p.halo_hi,
            p.halo_end,
        ] {
            h.update(&(v + 0.0).to_bits().to_le_bytes());
        }
        h.update(&[
            u8::from(p.hb_use_saturation),
            u8::from(p.hydro_use_saturation),
        ]);
        let bytes = h.finish();
        let mut s = String::with_capacity(64);
        for b in bytes {
            s.push(nibble_hex(b >> 4));
            s.push(nibble_hex(b & 0x0f));
        }
        s
    }

    /// Strict line-based (`key = value`) parameter artifact loader with unknown-key rejection.
    /// Avoids pulling serde/json dependencies into `fd-scoring`.
    pub fn from_kv_artifact(text: &str) -> Result<Self, EvalError> {
        let mut profile = Self::rank_v1();
        profile.weights = EmpiricalTermWeights::default();
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (k, v) = line
                .split_once('=')
                .ok_or(EvalError::InvalidInput("malformed profile artifact line"))?;
            let key = k.trim();
            let val = v.trim();
            let parse_f64 = || -> Result<f64, EvalError> {
                val.parse::<f64>()
                    .map_err(|_| EvalError::InvalidInput("invalid float in profile artifact"))
            };
            match key {
                "schema_version" => profile.schema_version = val.to_owned(),
                "profile_id" => profile.profile_id = val.to_owned(),
                "parameter_version" => profile.parameter_version = val.to_owned(),
                "provenance" => profile.provenance = val.to_owned(),
                "base_profile" => {
                    profile.base_profile = match val {
                        "vina" => Some(ScorerProfileId::Vina),
                        "vinardo" => Some(ScorerProfileId::Vinardo),
                        "none" => None,
                        _ => return Err(EvalError::InvalidInput("unknown base_profile")),
                    };
                }
                "include_base_intra" => {
                    profile.include_base_intra = val
                        .parse()
                        .map_err(|_| EvalError::InvalidInput("invalid bool"))?;
                }
                "allow_vdw_with_base" => {
                    profile.allow_vdw_with_base = val
                        .parse()
                        .map_err(|_| EvalError::InvalidInput("invalid bool"))?;
                }
                "w_base_inter" => profile.weights.base_inter = parse_f64()?,
                "w_base_intra" => profile.weights.base_intra = parse_f64()?,
                "w_vinardo_inter" => profile.weights.vinardo_inter = parse_f64()?,
                "w_vinardo_intra" => profile.weights.vinardo_intra = parse_f64()?,
                "w_hbond" => profile.weights.hbond = parse_f64()?,
                "w_pi_parallel" => profile.weights.pi_parallel = parse_f64()?,
                "w_pi_tshaped" => profile.weights.pi_tshaped = parse_f64()?,
                "w_cation_pi" => profile.weights.cation_pi = parse_f64()?,
                "w_ionic_attract" => profile.weights.ionic_attract = parse_f64()?,
                "w_ionic_repulse" => profile.weights.ionic_repulse = parse_f64()?,
                "w_hydrophobic_sat" => profile.weights.hydrophobic_sat = parse_f64()?,
                "w_torsion_strain" => profile.weights.torsion_strain = parse_f64()?,
                "w_electrostatic" => profile.weights.electrostatic = parse_f64()?,
                "w_vdw" => profile.weights.vdw = parse_f64()?,
                "w_buried_polar" => profile.weights.buried_polar = parse_f64()?,
                "w_halogen_bond" => profile.weights.halogen_bond = parse_f64()?,
                "w_pb_wall" => profile.weights.pb_wall = parse_f64()?,
                "w_metal_coord" => profile.weights.metal_coord = parse_f64()?,
                "w_hbond_geom_resid" => profile.weights.hbond_geom_resid = parse_f64()?,
                "w_torsion_strain_hinge" => profile.weights.torsion_strain_hinge = parse_f64()?,
                "hb_use_saturation" => {
                    profile.params.hb_use_saturation = val
                        .parse()
                        .map_err(|_| EvalError::InvalidInput("invalid bool"))?;
                }
                "hydro_use_saturation" => {
                    profile.params.hydro_use_saturation = val
                        .parse()
                        .map_err(|_| EvalError::InvalidInput("invalid bool"))?;
                }
                "hydro_size_bias_alpha" => profile.params.hydro_size_bias_alpha = parse_f64()?,
                _ => return Err(EvalError::InvalidInput("unknown empirical profile key")),
            }
        }
        profile.validate()?;
        Ok(profile)
    }
}

fn nibble_hex(n: u8) -> char {
    match n {
        0..=9 => (b'0' + n) as char,
        10..=15 => (b'a' + (n - 10)) as char,
        _ => unreachable!(),
    }
}
