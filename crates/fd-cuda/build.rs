use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=../../kernels/vina_pair_batch.cu");
    println!("cargo:rerun-if-changed=../../kernels/vina_pair_batch.ptx");
    println!("cargo:rerun-if-changed=../../kernels/fd_cuda_abi.h");
    println!("cargo:rerun-if-changed=../../kernels/vina_grid_eval.cu");
    println!("cargo:rerun-if-changed=../../kernels/vina_grid_eval.ptx");
    println!("cargo:rerun-if-changed=../../kernels/vina_local_opt.cu");
    println!("cargo:rerun-if-changed=../../kernels/vina_local_opt.ptx");
    println!("cargo:rerun-if-env-changed=FD_CUDA_COMPILE_NVCC");
    if env::var_os("FD_CUDA_COMPILE_NVCC").as_deref() == Some(std::ffi::OsStr::new("1")) {
        let output =
            PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR")).join("vina_pair_batch.ptx");
        let status = Command::new("nvcc")
            .args([
                "-ptx",
                "-arch=sm_75",
                "../../kernels/vina_pair_batch.cu",
                "-o",
            ])
            .arg(&output)
            .status()
            .expect("FD_CUDA_COMPILE_NVCC=1 requires nvcc");
        assert!(status.success(), "nvcc PTX compilation failed");
        let grid_output =
            PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR")).join("vina_grid_eval.ptx");
        let status = Command::new("nvcc")
            .args([
                "-ptx",
                "-arch=sm_75",
                "../../kernels/vina_grid_eval.cu",
                "-o",
            ])
            .arg(&grid_output)
            .status()
            .expect("FD_CUDA_COMPILE_NVCC=1 requires nvcc");
        assert!(status.success(), "nvcc grid PTX compilation failed");
        let opt_output =
            PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR")).join("vina_local_opt.ptx");
        let status = Command::new("nvcc")
            .args([
                "-ptx",
                "-arch=sm_75",
                "../../kernels/vina_local_opt.cu",
                "-o",
            ])
            .arg(&opt_output)
            .status()
            .expect("FD_CUDA_COMPILE_NVCC=1 requires nvcc");
        assert!(status.success(), "nvcc local_opt PTX compilation failed");
        println!("cargo:rustc-cfg=fd_cuda_nvcc_ptx");
    }
    println!("cargo:rustc-check-cfg=cfg(fd_cuda_nvcc_ptx)");
}
