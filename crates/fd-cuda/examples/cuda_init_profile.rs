//! C01 CUDA initialization, module-load, PTX-JIT, and memory lifecycle profiler.
//!
//! Measures exact wall-clock timings for:
//!   1. `CudaSession::new(0)` (dlopen `libcuda.so.1` + `cuInit` + device info + primary context retain)
//!   2. First `score_direct_poses` call (triggers lazy `cuModuleLoadDataEx` / PTX JIT + alloc + launch + sync)
//!   3. Repeated `score_direct_poses` calls (2nd..5th, reusing context & loaded module)
//!   4. `CudaMemoryInfo` before and after calls
//!
//! Run with isolated `CUDA_CACHE_PATH` to separate cold JIT vs warm driver cache.

use fd_cuda::direct::{score_direct_poses, DirectPoseBatch};
use fd_cuda::{CudaScoringProfile, CudaSession, FdLigandAtomTemplateF32, FdVec3F32};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let t_total = Instant::now();
    let cache_path = std::env::var("CUDA_CACHE_PATH").unwrap_or_else(|_| "(default)".to_owned());

    let t0 = Instant::now();
    let session = CudaSession::new(0)?;
    let session_new_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mem_before = session.context().memory_info()?;

    let profile = CudaScoringProfile::Vina;
    let receptor = [profile
        .xs_site(0, [1.0, 2.0, 3.0])
        .ok_or("invalid xs site")?];
    let atoms = [FdLigandAtomTemplateF32 {
        type_id: 0,
        radius: profile.xs_radius(0).unwrap(),
        flags: 1,
        _pad: 0,
    }];
    let coords = [FdVec3F32 {
        x: 3.0,
        y: 2.0,
        z: 3.0,
        _pad: 0.0,
    }];
    let batch = DirectPoseBatch {
        profile,
        receptor: &receptor,
        atoms: &atoms,
        pairs: &[],
        coords: &coords,
        poses: 1,
        box_min: [-5.0, -5.0, -5.0],
        box_max: [10.0, 10.0, 10.0],
        penalty_stiffness: 1000.0,
    };

    let mut call_ms = Vec::with_capacity(5);
    for _ in 0..5 {
        let tc = Instant::now();
        let out = score_direct_poses(&session, &batch)?;
        assert_eq!(out.len(), 1);
        call_ms.push(tc.elapsed().as_secs_f64() * 1000.0);
    }
    let mem_after = session.context().memory_info()?;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    println!(
        "{{\"cuda_cache_path\":\"{}\",\"device_name\":\"{}\",\"cc\":\"{}.{}\",\"driver_version\":{},\"session_new_ms\":{session_new_ms:.3},\"call_1_module_load_and_run_ms\":{:.3},\"call_2_ms\":{:.3},\"call_3_ms\":{:.3},\"call_4_ms\":{:.3},\"call_5_ms\":{:.3},\"total_ms\":{total_ms:.3},\"mem_free_before_mib\":{:.1},\"mem_free_after_mib\":{:.1},\"mem_total_mib\":{:.1}}}",
        cache_path,
        session.device_info().name,
        session.device_info().compute_major,
        session.device_info().compute_minor,
        session.device_info().driver_version,
        call_ms[0],
        call_ms[1],
        call_ms[2],
        call_ms[3],
        call_ms[4],
        mem_before.free_bytes as f64 / (1024.0 * 1024.0),
        mem_after.free_bytes as f64 / (1024.0 * 1024.0),
        mem_before.total_bytes as f64 / (1024.0 * 1024.0),
    );
    Ok(())
}
