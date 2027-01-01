# Third-party notices

The repository and Linux archives use the same canonical attribution in
[THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES). This page summarizes the audit
of 2026-12-10 against the checked-out revision. FerrumDock-owned code is
Apache-2.0 ([LICENSE](../LICENSE)).

## Cargo dependencies

`cargo metadata --locked --offline --filter-platform x86_64-unknown-linux-gnu`
resolves 60 external crates plus the six workspace crates (all Apache-2.0).
The 2026-12-22 Speed43 refresh added RustCrypto `sha2` 0.10.9, `digest`
0.10.7, `block-buffer` 0.10.4, `crypto-common` 0.1.7, `cpufeatures` 0.2.17,
`typenum` 1.20.1 (MIT OR Apache-2.0) and `generic-array` 0.14.7 (MIT).
The Linux notice collector included license files for all seven. This change
accelerates host input verification with CPU dispatch and a portable fallback;
the standalone build fingerprint helper remains std-only.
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
`d0a2dd3a3ddd3f4474f1cf726a8ef662a4b07bbfa29b5c2d605c32f941ad0461`, matching
`kernels/rust-ptx/manifest.json`.

Updated 2026-12-15: both Linux archives carry a verbatim copy of the
[root LICENSE of that revision](https://github.com/NVIDIA/cuda-rust/blob/32b93c104dc6e6445a9884f8e16f4862f2da951f/LICENSE)
as `licenses/cuda-rust/LICENSE`, from the repository file
[tools/release/licenses/cuda-rust/LICENSE](../tools/release/licenses/cuda-rust/LICENSE).
Its SHA-256 is
`dc94465a4d540f776490e4b7a73d717d09fffbb1d5a7a6eaab47a0ca6f6624ab`.

Both Linux archives also carry verbatim copies of the three license files of
that `bytemuck` crate as `licenses/bytemuck-1.25.2/LICENSE-*`, from
[tools/release/licenses/bytemuck-1.25.2](../tools/release/licenses/bytemuck-1.25.2).
The crates.io archive `bytemuck-1.25.2.crate` has SHA-256
`95832e849adfb21180ccb6826a99da14e5d266ae5c2e668e1602cf234f153797`, matching the
device lockfile checksum. File SHA-256 digests:

- `LICENSE-APACHE`: `e3ba223bb1423f0aad8c3dfce0fe3148db48926d41e6fbc3afbbf5ff9e1c89cb`
- `LICENSE-MIT`: `9df9ba60a11af705f2e451b53762686e615d86f76b169cf075c3237730dbd7e2`
- `LICENSE-ZLIB`: `84b34dd7608f7fb9b17bd588a6bf392bf7de504e2716f024a77d89f1b145a151`

New internal Linux archives include the isolated `device/fd-cuda-kernels/Cargo.lock`
verbatim. The `device` inventory in `third-party-licenses.json` lists the exact
external package pins and ties the lock digest, cuda-rust revision,
libdevice digest and device Rust toolchain to the bundled PTX manifest.
Archive smoke checks the two members together when either is present. This
records locked build inputs, not actual linked components or redistribution
rights. Packaging and archive smoke use Python 3.11 or newer (`tomllib`).

Open (FD-013): review which further copyright and notice texts from the pinned
cuda-rust checkout, including cuda-oxide and the crates used for the bundled
PTX, apply, and the licenses and notices of the isolated device lockfile
dependencies, and reproduce the applicable texts. The cuda-rust root LICENSE and
the `bytemuck` license files are retained verbatim only. Still unreviewed: which
of the three `bytemuck` license terms applies, any other copyright or notice
content in that crate, and the other device lockfile packages: `cuda-device`,
`cuda-macros`, `cuda-repr`, `itoa`, `memchr`, `oxide-tile-export`,
`proc-macro2`, `quote`, `reserved-oxide-symbols`, `serde`, `serde_core`,
`serde_derive`, `serde_json`, `syn`, `thiserror`, `thiserror-impl`,
`unicode-ident` and `zmij`.

## Richardson Lab Top8000 rotamer data

The 18 embedded rotamer central-value CSV files from the Richardson Lab
(Hintze et al. 2016, doi:10.1002/prot.25039) retain CC BY 4.0 and are
excluded from FerrumDock's Apache-2.0 grant. Attribution, the upstream
license and README, and per-file checksums are in
`crates/fd-chem/data/rotamers/richardson-top8000-7b0c33dd/`.

## Documentation banner

`docs/assets/ferrumdock-banner.jpg` has unrecorded authorship and license
([provenance](assets/PROVENANCE.md)). It is not cleared for public release.
