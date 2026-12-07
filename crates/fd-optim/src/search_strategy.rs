//! Versioned search-strategy selection at the launch boundary (P1 #20).
//!
//! `mc-chains` v1 is the existing Metropolis search and is dispatched to
//! `run_mc_search_with_cancel` unchanged, so its results are bit-identical to
//! calling that function directly. `csa` v1 is the conformational space
//! annealing strategy in [`crate::csa`]. A strategy is identified by
//! `(name, version)`; an unknown name, an unsupported version, or invalid
//! weights are explicit errors, never a fallback to another strategy.

pub use crate::mc_search::replica::{
    reference_reserve_v2, run_replica_bh_v1, run_replica_bh_v2, ReplicaDiagnostics,
    ReplicaSearchFailure, StericReplicaDiagnostics, REPLICA_EXCHANGE_INTERVAL_V1,
    REPLICA_LADDERS_V1, REPLICA_LAMBDAS_V2, REPLICA_TEMPERATURES_V1,
};

use crate::csa::{run_csa_search, CsaConfig};
use crate::lga::{run_lga_search, LgaConfig};
use crate::mc_search::{
    run_mc_search_with_cancel, McSearchResult, PoseSearchEvaluator, SearchConfig, SearchError,
};
use std::fmt;
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StrategyId {
    pub name: &'static str,
    pub version: u32,
}

/// Experimental temperature-exchange research entry point [`run_replica_bh_v1`].
pub const REPLICA_BH_V1: StrategyId = StrategyId {
    name: "replica-bh",
    version: 1,
};

/// Experimental steric Hamiltonian research entry point [`run_replica_bh_v2`].
pub const REPLICA_BH_V2: StrategyId = StrategyId {
    name: "replica-bh",
    version: 2,
};

pub const MC_CHAINS_V1: StrategyId = StrategyId {
    name: "mc-chains",
    version: 1,
};
pub const CSA_V1: StrategyId = StrategyId {
    name: "csa",
    version: 1,
};

pub const LGA_V1: StrategyId = StrategyId {
    name: "lga",
    version: 1,
};

impl fmt::Display for StrategyId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.name, self.version)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StrategyError {
    UnknownStrategy(String),
    UnsupportedVersion {
        name: &'static str,
        requested: u32,
        supported: u32,
    },
    /// `name@version` text was not of that form.
    MalformedId(String),
    /// CSA parameters were supplied for `mc-chains`, or omitted for `csa`.
    ConfigMismatch(&'static str),
}

impl fmt::Display for StrategyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid search strategy: {self:?}")
    }
}

impl std::error::Error for StrategyError {}

/// A fully specified strategy. The default is `mc-chains` v1.
#[derive(Clone, Debug, PartialEq)]
pub enum StrategyConfig {
    McChains,
    Csa(CsaConfig),
    Lga(LgaConfig),
}

impl Default for StrategyConfig {
    fn default() -> Self {
        Self::McChains
    }
}

impl StrategyConfig {
    pub fn id(&self) -> StrategyId {
        match self {
            Self::McChains => MC_CHAINS_V1,
            Self::Csa(_) => CSA_V1,
            Self::Lga(_) => LGA_V1,
        }
    }

    /// Resolve `name` and `version` for strategies configured by at most a CSA
    /// parameter set. `lga` needs [`Self::from_parts_lga`] and is rejected here.
    /// `csa` is required for the `csa` name and forbidden for `mc-chains`, so a
    /// stray parameter set is never ignored.
    pub fn from_parts(
        name: &str,
        version: u32,
        csa: Option<CsaConfig>,
    ) -> Result<Self, StrategyError> {
        Self::from_parts_lga(name, version, csa, None)
    }

    /// Like [`Self::from_parts`] with an optional LGA parameter set, required
    /// for `lga` and forbidden for every other strategy.
    pub fn from_parts_lga(
        name: &str,
        version: u32,
        csa: Option<CsaConfig>,
        lga: Option<LgaConfig>,
    ) -> Result<Self, StrategyError> {
        let id = match name {
            "mc-chains" => MC_CHAINS_V1,
            "csa" => CSA_V1,
            "lga" => LGA_V1,
            other => return Err(StrategyError::UnknownStrategy(other.to_string())),
        };
        if version != id.version {
            return Err(StrategyError::UnsupportedVersion {
                name: id.name,
                requested: version,
                supported: id.version,
            });
        }
        match (id, csa, lga) {
            (MC_CHAINS_V1, None, None) => Ok(Self::McChains),
            (MC_CHAINS_V1, _, _) => Err(StrategyError::ConfigMismatch(
                "mc-chains takes no CSA or LGA configuration",
            )),
            (CSA_V1, Some(c), None) => Ok(Self::Csa(c)),
            (CSA_V1, _, Some(_)) => Err(StrategyError::ConfigMismatch(
                "csa takes no LGA configuration",
            )),
            (CSA_V1, None, None) => Err(StrategyError::ConfigMismatch(
                "csa requires a CSA configuration",
            )),
            (_, None, Some(l)) => Ok(Self::Lga(l)),
            (_, Some(_), _) => Err(StrategyError::ConfigMismatch(
                "lga takes no CSA configuration",
            )),
            (_, None, None) => Err(StrategyError::ConfigMismatch(
                "lga requires an LGA configuration",
            )),
        }
    }

    /// Parse `name@version` (for example `mc-chains@1`).
    pub fn parse_id(text: &str) -> Result<(String, u32), StrategyError> {
        let (name, ver) = text
            .split_once('@')
            .ok_or_else(|| StrategyError::MalformedId(text.to_string()))?;
        let version = ver
            .parse::<u32>()
            .map_err(|_| StrategyError::MalformedId(text.to_string()))?;
        if name.is_empty() {
            return Err(StrategyError::MalformedId(text.to_string()));
        }
        Ok((name.to_string(), version))
    }

    pub fn validate(&self) -> Result<(), SearchError> {
        match self {
            Self::McChains => Ok(()),
            Self::Csa(c) => c.validate(),
            Self::Lga(c) => c.validate(),
        }
    }
}

/// Validate and run the chosen strategy. `McChains` is exactly
/// `run_mc_search_with_cancel(evaluator, search, cancel)`.
pub fn run_strategy<E: PoseSearchEvaluator + ?Sized>(
    evaluator: &E,
    search: &SearchConfig,
    strategy: &StrategyConfig,
    cancel: Option<&AtomicBool>,
) -> Result<McSearchResult, SearchError> {
    strategy.validate()?;
    match strategy {
        StrategyConfig::McChains => run_mc_search_with_cancel(evaluator, search, cancel),
        StrategyConfig::Csa(c) => run_csa_search(evaluator, search, c, cancel),
        StrategyConfig::Lga(c) => run_lga_search(evaluator, search, c, cancel),
    }
}
