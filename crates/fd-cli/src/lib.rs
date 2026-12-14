//! Library surface of the CLI crate. Only modules that are exercised outside
//! the binary are exported here; the binary declares its own modules.

#![forbid(unsafe_code)]

pub mod capability;
pub mod cpu_runtime;
#[doc(hidden)]
pub mod cuda_runtime;
pub mod finalization;
pub mod research_api;
pub mod scientific_policy;
pub mod screen_intake;
