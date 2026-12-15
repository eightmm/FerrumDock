# Third-party notices

The repository and Linux archives use the same canonical attribution in
[THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES). This page summarizes the audit
of 2026-12-10 against the checked-out revision. FerrumDock-owned code is
Apache-2.0 ([LICENSE](../LICENSE)).

## Cargo dependencies

`cargo metadata --locked --offline --filter-platform x86_64-unknown-linux-gnu`
resolves 53 external crates plus the six workspace crates (all Apache-2.0).
Declared external licenses are MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause,
Unicode-3.0 and CC0-1.0 (`tiny-keccak`) in various combinations. None is
copyleft. The Linux archive builders emit `third-party-licenses.json` and a
`licenses/` directory from this metadata. The root lockfile also lists
crates for other platforms, which this audit did not enumerate.

## Bundled Rust PTX and cuda-oxide

`kernels/rust-ptx/fd_cuda_kernels.ptx` is generated from FerrumDock's
`device/fd-cuda-kernels` source using NVIDIA cuda-oxide, `cuda-device` and
`cuda-repr` 0.5.0 (Apache-2.0) at revision
`32b93c104dc6e6445a9884f8e16f4862f2da951f`. The isolated device lockfile also
pins `bytemuck` 1.25.2 (Zlib OR Apache-2.0 OR MIT). The PTX SHA-256 is
`bbd56e18b4f32c31d7ebf1887c3335be696ed799e1aea9010c80f9bfa46daa2a`, matching
`kernels/rust-ptx/manifest.json`.

Updated 2026-12-15: both Linux archives carry a verbatim copy of the
[root LICENSE of that revision](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/LICENSE)
as `licenses/cuda-rust/LICENSE`, from the repository file
[tools/release/licenses/cuda-rust/LICENSE](../tools/release/licenses/cuda-rust/LICENSE).
Its SHA-256 is
`dc94465a4d540f776490e4b7a73d717d09fffbb1d5a7a6eaab47a0ca6f6624ab`.

Open (FD-013): review which further copyright and notice texts from the pinned
cuda-rust checkout, including cuda-oxide and the crates used for the bundled
PTX, apply, and the licenses and notices of the isolated device lockfile
dependencies, and reproduce the applicable texts.

## Richardson Lab Top8000 rotamer data

The 18 embedded rotamer central-value CSV files from the Richardson Lab
(Hintze et al. 2016, doi:10.1002/prot.25039) retain CC BY 4.0 and are
excluded from FerrumDock's Apache-2.0 grant. Attribution, the upstream
license and README, and per-file checksums are in
`crates/fd-chem/data/rotamers/richardson-top8000-7b0c33dd/`.

## Documentation banner

`docs/assets/ferrumdock-banner.jpg` has unrecorded authorship and license
([provenance](assets/PROVENANCE.md)). It is not cleared for public release.
