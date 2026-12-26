//! Shared resolved scientific configuration for dock, screen, ensemble and the
//! research API. Callers resolve their own inputs (CLI flags, task rows, request
//! structs) into one value so identical explicit science yields identical
//! configuration and digest, and unsupported combinations fail before allocation.

use std::collections::BTreeMap;

use fd_chem::sha256_hex;
use fd_core::Vec3;
use fd_optim::mc_search::OptimizerVariant;
use fd_optim::search_strategy::{REPLICA_LADDERS_V1, REPLICA_LAMBDAS_V2};
use fd_scoring::{profile_for, ScoringProfileId, SearchBox};

use crate::capability::Backend;
use crate::cpu_runtime::PoseSelectionOptions;

const DIGEST_SCHEMA: &str = "fd-resolved-scientific-config/1";

/// Walker layout of the versioned CPU controller, with no replica exchanges.
pub const STERIC_COOPERATIVE_WALKERS: usize = REPLICA_LADDERS_V1 * REPLICA_LAMBDAS_V2.len();

/// Provenance of a resolved field. Ordering is precedence: `Explicit` wins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FieldOrigin {
    Default,
    Preset,
    Explicit,
}

impl FieldOrigin {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Preset => "preset",
            Self::Explicit => "explicit",
        }
    }
}

/// Scientific fields tracked for origin.
pub const FIELDS: [&str; 13] = [
    "profile",
    "search_strategy",
    "exhaustiveness",
    "mc_steps",
    "local_evals",
    "optimizer",
    "seed",
    "rmsd_metric",
    "search_box",
    "grid_spacing",
    "refine_direct",
    "refine_top_k",
    "num_modes",
];

/// Resolved science. Operation capability constraints stay with the caller.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedScientificConfig {
    pub profile: ScoringProfileId,
    pub backend: Backend,
    pub search_strategy: &'static str,
    pub exhaustiveness: usize,
    pub mc_steps: usize,
    pub local_evals: usize,
    pub optimizer: OptimizerVariant,
    pub seed: u64,
    pub rmsd_metric: &'static str,
    pub search_box: SearchBox,
    pub grid_spacing_angstrom: f64,
    pub refine_direct: &'static str,
    pub refine_top_k: Option<usize>,
    pub num_modes: usize,
    pub pose_selection: PoseSelectionOptions,
    origins: BTreeMap<&'static str, FieldOrigin>,
}

impl ResolvedScientificConfig {
    /// Start from the unambiguous defaults; every field but the caller-supplied
    /// box is `Default`-origin.
    pub fn builder(search_box: SearchBox) -> ScientificConfigBuilder {
        ScientificConfigBuilder {
            cfg: Self {
                profile: ScoringProfileId::Vina,
                backend: Backend::Cpu,
                search_strategy: "mc",
                exhaustiveness: 8,
                mc_steps: 16,
                local_evals: 128,
                optimizer: OptimizerVariant::Opt00Bfgs,
                seed: 0,
                rmsd_metric: "direct",
                search_box,
                grid_spacing_angstrom: 0.375,
                refine_direct: "none",
                refine_top_k: None,
                num_modes: 9,
                pose_selection: Default::default(),
                origins: FIELDS
                    .iter()
                    .map(|f| {
                        // The box is always supplied by the caller.
                        let origin = if *f == "search_box" {
                            FieldOrigin::Explicit
                        } else {
                            FieldOrigin::Default
                        };
                        (*f, origin)
                    })
                    .collect(),
            },
        }
    }

    pub fn origin(&self, field: &str) -> Option<FieldOrigin> {
        match field {
            "rmsd_cutoff_angstrom" => self
                .pose_selection
                .rmsd_cutoff_angstrom
                .map(|_| FieldOrigin::Explicit),
            "energy_window_kcal_mol" => self
                .pose_selection
                .energy_window_kcal_mol
                .map(|_| FieldOrigin::Explicit),
            _ => self.origins.get(field).copied(),
        }
    }

    /// Deterministic digest of the scientific values; origins are excluded so
    /// the same science from a preset or flags hashes identically.
    pub fn digest(&self) -> String {
        let bits = |v: f64| format!("{:016x}", (v + 0.0).to_bits());
        let b = &self.search_box;
        let mut canonical = format!(
            "{DIGEST_SCHEMA}\nprofile={}\nbackend={}\nsearch_strategy={}\nexhaustiveness={}\n\
                 mc_steps={}\nlocal_evals={}\noptimizer={}\nseed={}\nrmsd_metric={}\n\
                 box_center={},{},{}\nbox_size={},{},{}\nspacing={}\nrefine_direct={}\n\
                 refine_top_k={}\nnum_modes={}\n",
            profile_for(self.profile).tag(),
            self.backend.label(),
            self.search_strategy,
            self.exhaustiveness,
            self.mc_steps,
            self.local_evals,
            self.optimizer.as_str(),
            self.seed,
            self.rmsd_metric,
            bits(b.center.x),
            bits(b.center.y),
            bits(b.center.z),
            bits(b.size.x),
            bits(b.size.y),
            bits(b.size.z),
            bits(self.grid_spacing_angstrom),
            self.refine_direct,
            self.refine_top_k.map_or("none".into(), |v| v.to_string()),
            self.num_modes,
        );
        if let Some(cutoff) = self
            .pose_selection
            .rmsd_cutoff_angstrom
            .filter(|&v| v != fd_optim::rmsd::DEFAULT_RMSD_CUTOFF_ANGSTROM)
        {
            canonical.push_str(&format!("rmsd_cutoff_angstrom={}\n", bits(cutoff)));
        }
        if let Some(window) = self.pose_selection.energy_window_kcal_mol {
            canonical.push_str(&format!("energy_window_kcal_mol={}\n", bits(window)));
        }
        sha256_hex(canonical.as_bytes())
    }

    /// Fail-closed checks that need no inputs or devices.
    pub fn validate(&self) -> Result<(), String> {
        self.pose_selection.validate()?;
        for (v, name) in [
            (self.exhaustiveness, "exhaustiveness"),
            (self.mc_steps, "mc_steps"),
            (self.local_evals, "local_evals"),
            (self.num_modes, "num_modes"),
        ] {
            if v == 0 {
                return Err(format!("{name} must be positive"));
            }
        }
        if self.refine_top_k == Some(0) {
            return Err("refine_top_k must be positive when set".into());
        }
        if self.refine_top_k.is_some() && self.refine_direct == "none" {
            return Err("refine_top_k requires refine_direct rescore or minimize".into());
        }
        let s = self.grid_spacing_angstrom;
        if !s.is_finite() || !(0.05..=4.0).contains(&s) {
            return Err("grid_spacing_angstrom must be finite and within 0.05..=4.0".into());
        }
        if self.backend == Backend::Cuda && u32::try_from(self.local_evals).is_err() {
            return Err(format!(
                "local_evals {} exceeds the CUDA backend limit of {}",
                self.local_evals,
                u32::MAX
            ));
        }
        Ok(())
    }

    /// Structured provenance: every field with its value and origin, the
    /// optional preset label and the science digest.
    pub fn provenance(&self, preset: Option<PolicyPreset>) -> Provenance {
        let b = &self.search_box;
        let value = |f: &str| match f {
            "profile" => profile_for(self.profile).tag().to_string(),
            "search_strategy" => self.search_strategy.to_string(),
            "exhaustiveness" => self.exhaustiveness.to_string(),
            "mc_steps" => self.mc_steps.to_string(),
            "local_evals" => self.local_evals.to_string(),
            "optimizer" => self.optimizer.as_str().to_string(),
            "seed" => self.seed.to_string(),
            "rmsd_metric" => self.rmsd_metric.to_string(),
            "search_box" => format!(
                "center={},{},{};size={},{},{}",
                b.center.x, b.center.y, b.center.z, b.size.x, b.size.y, b.size.z
            ),
            "grid_spacing" => self.grid_spacing_angstrom.to_string(),
            "refine_direct" => self.refine_direct.to_string(),
            "refine_top_k" => self.refine_top_k.map_or("none".into(), |v| v.to_string()),
            "num_modes" => self.num_modes.to_string(),
            "rmsd_cutoff_angstrom" => self
                .pose_selection
                .rmsd_cutoff_angstrom
                .unwrap()
                .to_string(),
            "energy_window_kcal_mol" => self
                .pose_selection
                .canonical_energy_window()
                .unwrap()
                .to_string(),
            _ => unreachable!("tracked field"),
        };
        Provenance {
            preset: preset.map(PolicyPreset::id),
            digest: self.digest(),
            fields: self
                .tracked_fields()
                .map(|f| (*f, value(f), self.origin(f).expect("tracked field")))
                .collect(),
        }
    }

    fn tracked_fields(&self) -> impl Iterator<Item = &&'static str> {
        FIELDS.iter().chain(
            ["rmsd_cutoff_angstrom", "energy_window_kcal_mol"]
                .iter()
                .filter(|f| self.origin(f).is_some()),
        )
    }

    /// One-line `field=origin` summary for diagnostics and tests.
    pub fn origin_summary(&self) -> String {
        self.tracked_fields()
            .map(|f| format!("{f}={}", self.origin(f).expect("tracked field").label()))
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// Versioned, named bundle of scientific defaults. Preset values carry
/// `FieldOrigin::Preset`, so any explicit field still wins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyPreset {
    /// Established defaults; budgets stay with the caller's resolution.
    LegacyV1,
    /// CUDA resident MC with wide populations and shallow chains.
    ResidentWideV1,
    /// CUDA resident MC with DOF-adaptive chain depth and local evals (`R5`).
    ResidentDofV2,
    /// Opt-in single-seed Vina with a fixed cooperative recipe.
    StericCooperativeV1,
}

impl PolicyPreset {
    pub const fn id(self) -> &'static str {
        match self {
            Self::LegacyV1 => "legacy@1",
            Self::ResidentWideV1 => "resident-wide@1",
            Self::ResidentDofV2 => "resident-dof-v2",
            Self::StericCooperativeV1 => fd_optim::STERIC_COOPERATIVE_V1,
        }
    }

    /// Fail-closed parse: unknown names are rejected.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "legacy@1" => Ok(Self::LegacyV1),
            "resident-wide@1" => Ok(Self::ResidentWideV1),
            "resident-dof-v2" => Ok(Self::ResidentDofV2),
            fd_optim::STERIC_COOPERATIVE_V1 => Ok(Self::StericCooperativeV1),
            other => Err(format!(
                "unsupported policy preset '{other}'; choose legacy@1, resident-wide@1, resident-dof-v2, {}",
                fd_optim::STERIC_COOPERATIVE_V1
            )),
        }
    }

    /// Reject incompatible operation/backend/strategy/profile combinations
    /// before any input is read or device is probed.
    pub fn check_compatible(
        self,
        backend: Backend,
        search_strategy: &str,
        profile: ScoringProfileId,
    ) -> Result<(), String> {
        if self == Self::StericCooperativeV1
            && (search_strategy != "mc" || profile != ScoringProfileId::Vina)
        {
            return Err(format!(
                "{} requires --search-strategy mc and --scoring vina",
                self.id()
            ));
        }
        if self == Self::StericCooperativeV1
            && backend == Backend::Cuda
            && !cfg!(all(target_os = "linux", target_pointer_width = "64"))
        {
            return Err(format!("{} on CUDA requires 64-bit Linux", self.id()));
        }
        if matches!(self, Self::ResidentWideV1 | Self::ResidentDofV2) {
            if backend != Backend::Cuda {
                return Err(format!("{} requires --backend cuda", self.id()));
            }
            if search_strategy != "mc" {
                return Err(format!("{} requires --search-strategy mc", self.id()));
            }
            if !matches!(profile, ScoringProfileId::Vina | ScoringProfileId::Vinardo) {
                return Err(format!(
                    "{} supports only the vina and vinardo scoring profiles",
                    self.id()
                ));
            }
        }
        Ok(())
    }

    /// Apply preset-level defaults with `Preset` origin. `LegacyV1` leaves
    /// budgets to the caller (the dof-scaled resolution lives with the
    /// operation); `ResidentWideV1` sets the wide population and budgets;
    /// `ResidentDofV2` scales MC steps and local evals smoothly with torsions.
    pub fn apply(
        self,
        builder: ScientificConfigBuilder,
        num_torsions: usize,
        _ligand_heavy_atoms: usize,
    ) -> ScientificConfigBuilder {
        match self {
            Self::LegacyV1 => builder,
            Self::StericCooperativeV1 => builder
                .search_strategy(self.id(), FieldOrigin::Preset)
                .exhaustiveness(STERIC_COOPERATIVE_WALKERS, FieldOrigin::Preset),
            Self::ResidentWideV1 => builder
                .exhaustiveness(256, FieldOrigin::Preset)
                .mc_steps(
                    if num_torsions <= 12 { 30 } else { 60 },
                    FieldOrigin::Preset,
                )
                .local_evals(128, FieldOrigin::Preset),
            Self::ResidentDofV2 => builder
                .exhaustiveness(256, FieldOrigin::Preset)
                .mc_steps(
                    24usize
                        .saturating_add(num_torsions.saturating_mul(4))
                        .clamp(30, 160),
                    FieldOrigin::Preset,
                )
                .local_evals(
                    96usize
                        .saturating_add(num_torsions.saturating_mul(8))
                        .clamp(128, 256),
                    FieldOrigin::Preset,
                ),
        }
    }
}

/// Resolved fields as `(name, value, origin)` plus preset label and digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    pub preset: Option<&'static str>,
    pub digest: String,
    pub fields: Vec<(&'static str, String, FieldOrigin)>,
}

impl Provenance {
    /// Compact JSON object for manifests.
    pub fn to_json(&self) -> String {
        let fields = self
            .fields
            .iter()
            .map(|(f, v, o)| {
                format!(
                    "\"{f}\":{{\"value\":\"{}\",\"origin\":\"{}\"}}",
                    v.replace('\\', "\\\\").replace('"', "\\\""),
                    o.label()
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let preset = self
            .preset
            .map_or("null".to_string(), |p| format!("\"{p}\""));
        format!(
            "{{\"preset\":{preset},\"digest\":\"{}\",\"fields\":{{{fields}}}}}",
            self.digest
        )
    }
}

/// Applies values by precedence: a lower-origin write never replaces a higher one.
pub struct ScientificConfigBuilder {
    cfg: ResolvedScientificConfig,
}

macro_rules! setter {
    ($name:ident, $key:literal, $field:ident, $ty:ty) => {
        pub fn $name(mut self, value: $ty, origin: FieldOrigin) -> Self {
            if self.take($key, origin) {
                self.cfg.$field = value;
            }
            self
        }
    };
}

impl ScientificConfigBuilder {
    fn take(&mut self, field: &'static str, origin: FieldOrigin) -> bool {
        let slot = self.cfg.origins.get_mut(field).expect("tracked field");
        if origin >= *slot {
            *slot = origin;
            true
        } else {
            false
        }
    }

    setter!(profile, "profile", profile, ScoringProfileId);
    setter!(
        search_strategy,
        "search_strategy",
        search_strategy,
        &'static str
    );
    setter!(exhaustiveness, "exhaustiveness", exhaustiveness, usize);
    setter!(mc_steps, "mc_steps", mc_steps, usize);
    setter!(local_evals, "local_evals", local_evals, usize);
    setter!(optimizer, "optimizer", optimizer, OptimizerVariant);
    setter!(seed, "seed", seed, u64);
    setter!(rmsd_metric, "rmsd_metric", rmsd_metric, &'static str);
    setter!(grid_spacing, "grid_spacing", grid_spacing_angstrom, f64);
    setter!(refine_direct, "refine_direct", refine_direct, &'static str);
    setter!(refine_top_k, "refine_top_k", refine_top_k, Option<usize>);
    setter!(num_modes, "num_modes", num_modes, usize);

    pub fn pose_selection(mut self, selection: PoseSelectionOptions) -> Self {
        self.cfg.pose_selection = selection;
        self
    }

    /// Backend is a capability constraint rather than tracked science.
    pub fn backend(mut self, backend: Backend) -> Self {
        self.cfg.backend = backend;
        self
    }

    pub fn search_box(
        mut self,
        center: Vec3,
        size: Vec3,
        origin: FieldOrigin,
    ) -> Result<Self, String> {
        let search_box =
            SearchBox::new(center, size).map_err(|e| format!("invalid search box: {e}"))?;
        if self.take("search_box", origin) {
            self.cfg.search_box = search_box;
        }
        Ok(self)
    }

    pub fn build(self) -> Result<ResolvedScientificConfig, String> {
        self.cfg.validate()?;
        Ok(self.cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use FieldOrigin::*;

    fn bx() -> SearchBox {
        SearchBox::new(Vec3::new(1.0, 2.0, 3.0), Vec3::new(10.0, 10.0, 10.0)).unwrap()
    }

    #[test]
    fn precedence_explicit_over_preset_over_default() {
        let cfg = ResolvedScientificConfig::builder(bx())
            .mc_steps(32, Explicit)
            .mc_steps(64, Preset)
            .local_evals(200, Preset)
            .local_evals(300, Default)
            .build()
            .unwrap();
        assert_eq!((cfg.mc_steps, cfg.local_evals), (32, 200));
        assert_eq!(cfg.origin("mc_steps"), Some(Explicit));
        assert_eq!(cfg.origin("local_evals"), Some(Preset));
        assert_eq!(cfg.origin("seed"), Some(Default));
    }

    #[test]
    fn digest_ignores_origin_but_not_science() {
        let a = ResolvedScientificConfig::builder(bx())
            .seed(7, Explicit)
            .build()
            .unwrap();
        let b = ResolvedScientificConfig::builder(bx())
            .seed(7, Preset)
            .build()
            .unwrap();
        let c = ResolvedScientificConfig::builder(bx())
            .seed(8, Explicit)
            .build()
            .unwrap();
        assert_eq!(a.digest(), b.digest());
        assert_ne!(a.digest(), c.digest());
        assert_eq!(a.digest().len(), 64);
    }

    #[test]
    fn rejects_unsupported_combinations() {
        let base = || ResolvedScientificConfig::builder(bx());
        assert!(base().exhaustiveness(0, Explicit).build().is_err());
        assert!(base().refine_top_k(Some(2), Explicit).build().is_err());
        assert!(base().grid_spacing(f64::NAN, Explicit).build().is_err());
        assert!(base()
            .backend(Backend::Cuda)
            .local_evals(u32::MAX as usize + 1, Explicit)
            .build()
            .is_err());
        assert!(base()
            .refine_direct("rescore", Explicit)
            .refine_top_k(Some(2), Explicit)
            .build()
            .is_ok());
        assert!(base()
            .search_box(Vec3::ZERO, Vec3::new(0.0, 1.0, 1.0), Explicit)
            .is_err());
    }

    fn builder() -> ScientificConfigBuilder {
        ResolvedScientificConfig::builder(bx()).backend(Backend::Cuda)
    }

    #[test]
    fn preset_and_explicit_flags_resolve_identically() {
        let from_flags = builder()
            .exhaustiveness(256, Explicit)
            .mc_steps(30, Explicit)
            .local_evals(128, Explicit)
            .build()
            .unwrap();
        let from_preset = PolicyPreset::ResidentWideV1
            .apply(builder(), 9, 30)
            .build()
            .unwrap();
        assert_eq!(from_flags.digest(), from_preset.digest());
        assert_eq!(from_flags.origin("mc_steps"), Some(Explicit));
        assert_eq!(from_preset.origin("mc_steps"), Some(Preset));
        let p = from_preset.provenance(Some(PolicyPreset::ResidentWideV1));
        assert_eq!(p.preset, Some("resident-wide@1"));
        assert_eq!(p.digest, from_preset.digest());
        assert_eq!(p.fields.len(), FIELDS.len());
        assert!(p
            .to_json()
            .contains("\"mc_steps\":{\"value\":\"30\",\"origin\":\"preset\"}"));
    }

    #[test]
    fn explicit_beats_preset_beats_default_in_any_order() {
        let explicit_first = builder()
            .exhaustiveness(64, Explicit)
            .mc_steps(10, Explicit)
            .seed(7, Explicit);
        let cfg = PolicyPreset::ResidentWideV1
            .apply(explicit_first, 20, 40)
            .build()
            .unwrap();
        assert_eq!((cfg.exhaustiveness, cfg.mc_steps, cfg.seed), (64, 10, 7));
        assert_eq!(cfg.origin("exhaustiveness"), Some(Explicit));
        assert_eq!(cfg.origin("mc_steps"), Some(Explicit));
        assert_eq!(cfg.origin("seed"), Some(Explicit));
        // Preset fills the unset field; torsions > 12 deepen chains.
        assert_eq!(cfg.local_evals, 128);
        assert_eq!(cfg.origin("local_evals"), Some(Preset));
        let deep = PolicyPreset::ResidentWideV1
            .apply(builder(), 13, 40)
            .build()
            .unwrap();
        assert_eq!(deep.mc_steps, 60);
        assert_eq!(deep.origin("seed"), Some(Default));
    }

    #[test]
    fn preset_parse_and_compatibility_fail_closed() {
        let vina = ScoringProfileId::Vina;
        assert_eq!(PolicyPreset::parse("legacy@1").unwrap().id(), "legacy@1");
        assert!(PolicyPreset::parse("legacy@2").is_err());
        let wide = PolicyPreset::ResidentWideV1;
        assert!(wide.check_compatible(Backend::Cuda, "mc", vina).is_ok());
        assert!(wide.check_compatible(Backend::Cpu, "mc", vina).is_err());
        assert!(wide.check_compatible(Backend::Cuda, "lga", vina).is_err());
        let coop = PolicyPreset::parse(fd_optim::STERIC_COOPERATIVE_V1).unwrap();
        let resolved = coop
            .apply(builder().backend(Backend::Cpu), 7, 20)
            .build()
            .unwrap();
        assert_eq!(resolved.exhaustiveness, 16);
        assert_eq!(resolved.search_strategy, fd_optim::STERIC_COOPERATIVE_V1);
        assert_eq!(resolved.origin("exhaustiveness"), Some(Preset));
        assert!(coop.check_compatible(Backend::Cpu, "mc", vina).is_ok());
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        assert!(coop.check_compatible(Backend::Cuda, "mc", vina).is_ok());
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        assert!(coop.check_compatible(Backend::Cuda, "mc", vina).is_err());
        assert!(coop.check_compatible(Backend::Cuda, "csa", vina).is_err());
        assert!(coop
            .check_compatible(Backend::Cuda, "mc", ScoringProfileId::Vinardo)
            .is_err());
        assert!(coop.check_compatible(Backend::Cpu, "csa", vina).is_err());
        assert!(coop
            .check_compatible(Backend::Cpu, "mc", ScoringProfileId::Vinardo)
            .is_err());
    }
}
