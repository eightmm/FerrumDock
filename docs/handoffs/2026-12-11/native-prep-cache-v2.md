# Native preparation cache v2: source/build identity

The old v1 key contained the package version (currently 0.1.0), input
digest and options. Changing a preparation algorithm without a package
version bump could return a validated but scientifically stale bundle.
Cache v2 additionally binds a deterministic build-time fingerprint of the
workspace Rust sources, checked-in data, Cargo manifests/lock, target,
profile, effective Cargo rustc flags (digest only; raw flags are never
written) and rustc version. It does not depend on git availability, a timestamp
or a checkout path. v1 directories remain untouched and are not reused;
same-build input/options still hit, and the sidecar records the fingerprint.

This is a conservative source/build identity, not a full executable digest
or a guarantee of reproducibility. `--remap-path-prefix`/`--remap-path-scope` are
excluded from the flag digest so release packaging, which remaps checkout and
target directories, stays independent of those paths; numerical, codegen and
cfg flags (e.g. `-C opt-level`) stay bound. Other path-bearing flags (for
example `-L`) remain literal configuration and change the key. Changing unrelated
source can cause a harmless cache miss. No runtime hashing of the executable,
new dependencies or external tools are required. Separate package/release
qualification remains necessary.

Also track only successfully created files in the existing publication
rollback list, so a concurrent create-new collision cannot delete another
writer's pre-existing file. This does not claim complete same-UID adversarial
path safety or crash durability.

Acceptance: same-build cache hit/byte parity, different build identity changes
key, a unit test that remap-only flag differences keep, and codegen flags change, the flag identity, an opt-in (`--ignored`) cargo test that different `RUSTFLAGS` change the build ID, v2 sidecar, pre-existing file survives a failed create-new, locked offline
CPU CI and reproducible packaging. No real dataset run.
