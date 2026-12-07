# Execution handoff: native FerrumScore (P0)

Baseline c10ec36; #102 S2 CPU and #107 CPU post-search refinement landed. capability.rs admits S0 CUDA direct score, not CUDA minimize or global dock; S1/S2 CPU only. WS21/23 are authoritative scientific contracts. Do not claim S2 default parameters, full EFF parity, or solvent/metal support. No external AI or model fitting.

## F1: S0 vertical slice
- Inspect fd-scoring/src/ferrum_pose.rs, ferrum.rs, fd-cuda/src/ferrum.rs and device/fd-cuda-kernels/src/{ferrum.rs,ferrum_abi.rs}. Extend the existing S0 direct kernel/ABI to expose value-only and joint value/Cartesian-gradient on prepared pose batches, with checked world→chart/torsion projection and box penalty exactly matching CPU. No CPU energy/gradient in explicit CUDA path.
- Reuse fd-cuda/local_opt.rs and the existing pose/chart state; add native GPU opt00 local minimize with evaluation cap, finite/error checks, line-search receipt, output re-evaluation and stable terms. Prefer correctness-first direct evaluation; avoid copying objective formulas or introducing a mandatory grid approximation.
- Wire score/minimize capability only after actual route passes tests, then host MC and screening via existing runtime (not a second MC), followed by resident and compatible mixed-ligand paths. CPU FP64 remains reference. Reuse fixed receptor/parameter allocations and measure transfer/launch overhead.

## F2: S1 then S2
- Implement the declared hydrophobe soft-OR, screened charge, directional donor/acceptor and saturation derivatives one at a time. Reuse FerrumFeaturePlan and retain unknown-vs-absent distinction. Port S2 ring normal/center, fused-site and cation-pi/halogen gradients only after S1 closure; reject degenerate/unsupported geometry per CPU oracle. Exact reduction semantics; no replacing saturation with additive pair scores.
- Add validated native feature producer (graph and residue templates, provenance, supported chemistry and mapping); until then declared inputs remain required. Separate parameter version/digest from scorer name and allow explicit synthetic parameters only in research lane. Graph-context torsion and metal/solvent follow WS23; optional separate solvation profile requires explicit charge/radii and independent CPU oracle, never rebrand screened charges.
- Extend same runtime for CPU/GPU search/refinement and Parquet profile-group contract (separate output handoff), preserving source and final score identities.

## Acceptance
Each profile: analytic vs finite-difference CPU and actual CUDA vs CPU per-term values/Cartesian/projected gradients across overlap/cutoff/directional/fused degeneracies, nonzero torsions, energy-only vs joint, no silent CPU fallback; same pose minimization replay, exact attempted work and failure receipts, fixed-start search with common rank, solo vs packed; run existing ferrum_s0 and WS26 tests, add live required rows. Rebuild bundled Rust PTX via maintainer script with source/ABI/manifest hashes, no CUDA C++ return. Use existing tolerance policy or preregister justified new limits before measurement. No capability promotion on skipped GPU; explicit CUDA unavailable fails before output.
