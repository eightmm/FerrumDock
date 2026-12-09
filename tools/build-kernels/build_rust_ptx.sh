#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
KERNEL_CRATE_DIR="${REPO_ROOT}/device/fd-cuda-kernels"
OUT_DIR="${REPO_ROOT}/kernels/rust-ptx"
PTX_OUT="${OUT_DIR}/fd_cuda_kernels.ptx"
MANIFEST_OUT="${OUT_DIR}/manifest.json"

TARGET_ARCH="sm_75"
PINNED_TOOLCHAIN="1.99.1"
EXPECTED_CUDA_RUST_COMMIT="32b93c104dc6e6445a9884f8e16f4862f2da951f"

export RUSTUP_TOOLCHAIN="${PINNED_TOOLCHAIN}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${TMPDIR:-/tmp}/fd-cuda-kernels-target}"
export RUSTC_BOOTSTRAP="1"
export LC_ALL="C"

if [[ -n "${CARGO_OXIDE:-}" && -x "${CARGO_OXIDE}" ]]; then
    OXIDE_BIN="${CARGO_OXIDE}"
elif [[ -x "${HOME}/.cargo/cuda-oxide/cargo-oxide" ]]; then
    OXIDE_BIN="${HOME}/.cargo/cuda-oxide/cargo-oxide"
elif command -v cargo-oxide >/dev/null 2>&1; then
    OXIDE_BIN="$(command -v cargo-oxide)"
else
    echo "error: cargo-oxide binary not found (set CARGO_OXIDE, install \${HOME}/.cargo/cuda-oxide/cargo-oxide, or add cargo-oxide to PATH)" >&2
    exit 1
fi

RUSTC_VERSION="$(rustc "+${PINNED_TOOLCHAIN}" --version)"
if [[ "${RUSTC_VERSION}" != "rustc ${PINNED_TOOLCHAIN}"* ]]; then
    echo "error: expected rustc ${PINNED_TOOLCHAIN}, got: ${RUSTC_VERSION}" >&2
    exit 1
fi

CUDA_RUST_COMMIT="${EXPECTED_CUDA_RUST_COMMIT}"
if [[ -f "${HOME}/.cargo/cuda-oxide/source-rev.txt" ]]; then
    CUDA_RUST_COMMIT="$(tr -d '[:space:]' < "${HOME}/.cargo/cuda-oxide/source-rev.txt")"
fi
if [[ "${CUDA_RUST_COMMIT}" != "${EXPECTED_CUDA_RUST_COMMIT}" ]]; then
    echo "error: expected cuda-rust commit ${EXPECTED_CUDA_RUST_COMMIT}, got ${CUDA_RUST_COMMIT}" >&2
    exit 1
fi

cleanup_transient() {
    rm -f \
        "${KERNEL_CRATE_DIR}/fd_cuda_kernels.ll" \
        "${KERNEL_CRATE_DIR}/fd_cuda_kernels.opt.ll" \
        "${KERNEL_CRATE_DIR}/fd_cuda_kernels.ptx" \
        "${KERNEL_CRATE_DIR}/.fd_cuda_kernels.oxide-pipeline.lock"
    rm -rf "${KERNEL_CRATE_DIR}/.oxide-artifacts"
}
trap cleanup_transient EXIT

cleanup_transient
mkdir -p "${OUT_DIR}"

(
    cd "${KERNEL_CRATE_DIR}"
    "${OXIDE_BIN}" inspect --arch "${TARGET_ARCH}" >/dev/null
)

GENERATED_PTX="${KERNEL_CRATE_DIR}/fd_cuda_kernels.ptx"
if [[ ! -f "${GENERATED_PTX}" ]]; then
    echo "error: expected generated PTX at ${GENERATED_PTX}" >&2
    exit 1
fi

grep -q '^\.version 7\.0$' "${GENERATED_PTX}" || {
    echo "error: generated PTX missing .version 7.0" >&2
    exit 1
}
grep -q "^\.target ${TARGET_ARCH}$" "${GENERATED_PTX}" || {
    echo "error: generated PTX missing .target ${TARGET_ARCH}" >&2
    exit 1
}
ENTRY_POINTS=(
    "fd_vina_pair_batch_f32"
    "fd_direct_pose_energy_f32"
    "fd_ad4_analytic_grid_f32"
    "fd_ad4_grid_opt00_f32"
    "fd_ad4_grid_pose_f32"
    "fd_ad4_direct_atoms_f32"
    "fd_ferrum_s0_mc_search_f32"
    "fd_ferrum_s0_mc_bank_f64"
    "fd_ferrum_s0_opt00_f32"
    "fd_ferrum_s0_opt00_batch_f32"
    "fd_ferrum_s0_population_solve_f32"
    "fd_ferrum_s0_population_lga_value_f32"
    "fd_ferrum_s0_atoms_f32"
    "fd_ferrum_s0_pose_values_f32"
    "fd_ferrum_s0_pose_gradients_f32"
    "fd_vina_grid_pose_thread_f32"
    "fd_vina_grid_pose_block_f32"
    "fd_vina_grid_pose_warp_f32"
    "fd_vina_build_grid_f32"
    "fd_vina_build_grid_checked_f32"
    "fd_vina_local_opt_bfgs_thread_f32"
    "fd_population_diversity_f64"
    "fd_vina_local_opt_ragged_f32"
    "fd_vina_local_opt_lbfgs_thread_f32"
    "fd_vina_local_opt_cautious_lbfgs_thread_f32"
    "fd_vina_local_opt_adadelta_thread_f32"
    "fd_vina_local_opt_bfgs_block_f32"
    "fd_vina_local_opt_bfgs_warp_f32"
    "fd_vina_local_opt_lbfgs_block_f32"
    "fd_vina_local_opt_lbfgs_warp_f32"
    "fd_vina_mc_chunk_ragged_f32"
    "fd_vina_mc_chunk_f32"
    "fd_vina_mc_chunk_warp_f32"
    "fd_vina_population_solve_bfgs_thread_f32"
    "fd_population_csa_bank_update_f64"
    "fd_population_csa_prepare_accepted_f64"
    "fd_population_csa_prepare_round_f32"
    "fd_population_csa_settle_opt00"
    "fd_population_lga_materialize_value_f32"
    "fd_population_lga_prepare_generation_f32"
    "fd_population_lga_replay_accepted_f32"
    "fd_population_lga_settle_opt00"
    "fd_population_lga_update_opt00"
    "fd_vina_population_lga_value_thread_f32"
)
for entry in "${ENTRY_POINTS[@]}"; do
    grep -q "\.entry ${entry}(" "${GENERATED_PTX}" || {
        echo "error: generated PTX missing .entry ${entry}" >&2
        exit 1
    }
done

# cuda-oxide may preserve trailing blanks in device-library assembly.
sed 's/[[:blank:]]*$//' "${GENERATED_PTX}" > "${PTX_OUT}"
PTX_SHA256="$(sha256sum "${PTX_OUT}" | awk '{print $1}')"

SOURCE_FILES=(
    ".cargo/config.toml"
    "Cargo.lock"
    "Cargo.toml"
    "rust-toolchain.toml"
    "src/abi.rs"
    "src/ad4.rs"
    "src/ad4_abi.rs"
    "src/ferrum.rs"
    "src/ferrum_abi.rs"
    "src/ferrum_mc.rs"
    "src/ferrum_mc_abi.rs"
    "src/ferrum_mc_bank.rs"
    "src/ferrum_mc_control.rs"
    "src/ferrum_mc_geometry.rs"
    "src/neighbor_abi.rs"
    "src/lib.rs"
    "src/population.rs"
    "src/population_accepted.rs"
    "src/population_bank_device.rs"
    "src/population_csa.rs"
    "src/population_csa_moves.rs"
    "src/population_lga.rs"
    "src/population_lga_geometry.rs"
    "src/population_lga_moves.rs"
    "src/population_lga_prepare.rs"
    "src/population_lga_settle.rs"
    "src/population_lga_update.rs"
    "src/population_lga_update_device.rs"
    "src/population_lga_value.rs"
    "src/population_prepare.rs"
    "src/population_rng.rs"
    "src/population_settle.rs"
    "src/population_solve.rs"
    "src/population_work.rs"
)

SOURCE_SHA256="$(
    cd "${KERNEL_CRATE_DIR}"
    sha256sum "${SOURCE_FILES[@]}" | sha256sum | awk '{print $1}'
)"
ENTRY_POINT_JSON="$(printf '    "%s",\n' "${ENTRY_POINTS[@]}")"
ENTRY_POINT_JSON="${ENTRY_POINT_JSON%,}"
SOURCE_FILE_JSON="$(
    cd "${KERNEL_CRATE_DIR}"
    sha256sum "${SOURCE_FILES[@]}" | while read -r digest file; do
        printf '    "%s": "%s",\n' "$file" "$digest"
    done
)"
SOURCE_FILE_JSON="${SOURCE_FILE_JSON%,}"

cat > "${MANIFEST_OUT}" <<EOF
{
  "schema_version": 1,
  "crate_name": "fd-cuda-kernels",
  "crate_dir": "device/fd-cuda-kernels",
  "ptx_path": "kernels/rust-ptx/fd_cuda_kernels.ptx",
  "ptx_sha256": "${PTX_SHA256}",
  "ptx_version": "7.0",
  "target": "${TARGET_ARCH}",
  "entry_points": [
${ENTRY_POINT_JSON}
  ],
  "cuda_rust_commit": "${CUDA_RUST_COMMIT}",
  "rustc_version": "${RUSTC_VERSION}",
  "rustup_toolchain": "${PINNED_TOOLCHAIN}",
  "source_sha256": "${SOURCE_SHA256}",
  "source_files": {
${SOURCE_FILE_JSON}
  }
}
EOF

echo "Wrote ${PTX_OUT} (sha256=${PTX_SHA256})"
echo "Wrote ${MANIFEST_OUT} (source_sha256=${SOURCE_SHA256})"
