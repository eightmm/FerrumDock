fn main() {
    println!("cargo:rerun-if-changed=../../kernels/rust-ptx/fd_cuda_kernels.ptx");
    println!("cargo:rerun-if-changed=../../kernels/rust-ptx/manifest.json");
}
