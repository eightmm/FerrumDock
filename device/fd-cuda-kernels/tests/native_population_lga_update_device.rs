#![deny(unsafe_code)]

#[allow(dead_code)]
#[path = "../src/abi.rs"]
mod abi;

#[allow(dead_code)]
#[path = "../src/population_lga.rs"]
mod population_lga;

#[allow(dead_code)]
#[path = "../src/population_lga_update.rs"]
mod population_lga_update;

#[allow(
    unsafe_code,
    reason = "Exercise the device scratch layout and its raw-pointer accesses on the host"
)]
#[path = "../src/population_lga_update_device.rs"]
mod population_lga_update_device;
