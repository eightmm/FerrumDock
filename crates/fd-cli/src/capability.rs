//! Prepared molecular operation capabilities, independent of device discovery.

use std::fmt;
use std::str::FromStr;

use fd_scoring::ScoringProfileId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Score,
    Minimize,
    Dock,
    Screen,
    Ensemble,
    ResearchApi,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectiveMode {
    Direct,
    Grid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Cuda,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Vina,
    Vinardo,
    Ad4,
    FerrumS0,
    FerrumS1,
    FerrumS2,
}

macro_rules! labels {
    ($kind:ident { $($variant:ident => $label:literal),+ $(,)? }) => {
        impl $kind {
            pub const fn label(self) -> &'static str {
                match self { $(Self::$variant => $label),+ }
            }
        }
        impl FromStr for $kind {
            type Err = String;
            fn from_str(raw: &str) -> Result<Self, Self::Err> {
                match raw {
                    $($label => Ok(Self::$variant),)+
                    _ => Err(format!("unsupported {} '{raw}'", stringify!($kind))),
                }
            }
        }
    };
}

labels!(Operation {
    Score => "score-complex", Minimize => "minimize", Dock => "dock",
    Screen => "screen", Ensemble => "ensemble", ResearchApi => "research API",
});
labels!(ObjectiveMode { Direct => "direct", Grid => "grid" });
labels!(Backend { Cpu => "cpu", Cuda => "cuda" });
labels!(Profile {
    Vina => "vina", Vinardo => "vinardo", Ad4 => "ad4",
    FerrumS0 => "ferrum-s0", FerrumS1 => "ferrum-s1", FerrumS2 => "ferrum-s2",
});

impl From<ScoringProfileId> for Profile {
    fn from(value: ScoringProfileId) -> Self {
        match value {
            ScoringProfileId::Vina => Self::Vina,
            ScoringProfileId::Vinardo => Self::Vinardo,
        }
    }
}

impl Profile {
    pub fn analytic(self) -> Option<ScoringProfileId> {
        match self {
            Self::Vina => Some(ScoringProfileId::Vina),
            Self::Vinardo => Some(ScoringProfileId::Vinardo),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub operation: Operation,
    pub mode: ObjectiveMode,
    pub backend: Backend,
    pub profile: Profile,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Scope {
    Full,
    HostDirectRanking,
    SingleSeedMcOpt00,
}

struct Row {
    operations: &'static [Operation],
    mode: ObjectiveMode,
    backend: Backend,
    profiles: &'static [Profile],
    scope: Scope,
}

use {Backend::*, ObjectiveMode::*, Operation::*, Profile::*, Scope::*};

const ANALYTIC: &[Profile] = &[Vina, Vinardo];
const SEARCH: &[Operation] = &[Dock, Screen, ResearchApi];
const TABLE: &[Row] = &[
    Row {
        operations: &[Score],
        mode: Direct,
        backend: Cpu,
        profiles: &[Vina, Vinardo, Ad4, FerrumS0, FerrumS1, FerrumS2],
        scope: Full,
    },
    Row {
        operations: &[Score],
        mode: Grid,
        backend: Cpu,
        profiles: &[Vina, Vinardo, Ad4],
        scope: Full,
    },
    Row {
        operations: &[Score],
        mode: Direct,
        backend: Cuda,
        profiles: &[Vina, Vinardo, Ad4, FerrumS0],
        scope: Full,
    },
    Row {
        operations: &[Score],
        mode: Grid,
        backend: Cuda,
        profiles: ANALYTIC,
        scope: Full,
    },
    Row {
        operations: &[Minimize],
        mode: Direct,
        backend: Cpu,
        profiles: &[Vina, Vinardo, Ad4, FerrumS0, FerrumS1, FerrumS2],
        scope: Full,
    },
    Row {
        operations: &[Minimize],
        mode: Grid,
        backend: Cpu,
        profiles: ANALYTIC,
        scope: Full,
    },
    Row {
        operations: &[Minimize],
        mode: Grid,
        backend: Cuda,
        profiles: &[Vina, Vinardo, Ad4],
        scope: Full,
    },
    Row {
        operations: &[Dock],
        mode: Direct,
        backend: Cuda,
        profiles: &[FerrumS0],
        scope: SingleSeedMcOpt00,
    },
    Row {
        operations: SEARCH,
        mode: Grid,
        backend: Cpu,
        profiles: ANALYTIC,
        scope: Full,
    },
    Row {
        operations: SEARCH,
        mode: Grid,
        backend: Cuda,
        profiles: ANALYTIC,
        scope: Full,
    },
    Row {
        operations: &[Ensemble],
        mode: Grid,
        backend: Cpu,
        profiles: &[Vina],
        scope: HostDirectRanking,
    },
    Row {
        operations: &[Ensemble],
        mode: Grid,
        backend: Cuda,
        profiles: &[Vina],
        scope: HostDirectRanking,
    },
];

/// Enumerate resolver rows advertised by this build for the requested operations.
/// CUDA rows are omitted when this binary was compiled without CUDA support;
/// these rows do not assert device availability or scientific qualification.
pub fn build_admission_rows(operations: &[Operation]) -> impl Iterator<Item = Resolved> + '_ {
    operations.iter().flat_map(|&operation| {
        TABLE
            .iter()
            .filter(move |row| {
                row.operations.contains(&operation) && build_backend_supported(row.backend)
            })
            .flat_map(move |row| {
                row.profiles.iter().map(move |&profile| Resolved {
                    request: Request {
                        operation,
                        mode: row.mode,
                        backend: row.backend,
                        profile,
                    },
                    scope: row.scope,
                })
            })
    })
}

fn build_backend_supported(backend: Backend) -> bool {
    backend != Cuda || fd_cuda::status().implemented
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub request: Request,
    pub scope: Scope,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsupported {
    request: Request,
    reason: &'static str,
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let request = self.request;
        write!(
            f,
            "{}: unsupported --backend {} --mode {} --scoring {} ({})",
            request.operation.label(),
            request.backend.label(),
            request.mode.label(),
            request.profile.label(),
            self.reason
        )
    }
}

pub fn resolve(request: Request) -> Result<Resolved, Unsupported> {
    TABLE
        .iter()
        .find(|row| {
            row.operations.contains(&request.operation)
                && row.mode == request.mode
                && row.backend == request.backend
                && row.profiles.contains(&request.profile)
        })
        .map(|row| Resolved {
            request,
            scope: row.scope,
        })
        .ok_or(Unsupported {
            request,
            reason: "no implementation for this combination",
        })
}

pub fn descriptions(operations: &[Operation]) -> impl Iterator<Item = String> + '_ {
    operations.iter().flat_map(|&operation| {
        TABLE.iter().filter_map(move |row| {
            if !row.operations.contains(&operation) || !build_backend_supported(row.backend) {
                return None;
            }
            let profiles = row
                .profiles
                .iter()
                .map(|profile| profile.label())
                .collect::<Vec<_>>()
                .join(", ");
            let details = match row.scope {
                Full => "",
                SingleSeedMcOpt00 => " (single-seed opt00 MC, host by default or --resident-mc)",
                HostDirectRanking => " (grid search with declared CPU direct ranking)",
            };
            Some(format!(
                "  {} {} {} — {profiles}{details}",
                operation.label(),
                row.backend.label(),
                row.mode.label(),
            ))
        })
    })
}
