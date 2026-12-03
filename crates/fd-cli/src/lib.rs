//! Library surface of the CLI crate. Only modules that are exercised outside
//! the binary are exported here; the binary declares its own modules.

#![forbid(unsafe_code)]

pub mod cpu_runtime;
pub mod research_api;
pub mod screen_intake;
