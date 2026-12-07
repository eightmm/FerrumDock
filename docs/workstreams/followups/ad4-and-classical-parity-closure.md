# Execution handoff: traditional scoring (P1)

Baseline c10ec36. CPU AD4 direct/grid and CUDA direct score are admitted; AD4 CUDA grid, minimize and global search are not. Vina/Vinardo are admitted but upstream spline/trajectory parity and historical CR-08 quality differences remain open. Follow WS02/07/21/22 and WS26; do not rewrite scoring or claim Vina-equivalent from one fixture.

## A1 AD4
- Reuse fd-scoring/src/{ad4.rs,ad4_grid.rs,ad4_map.rs,ad4_pose.rs}, fd-cuda/src/ad4.rs and device ad4 ABI. Implement GPU grid channels for type affinity, signed charge and absolute-charge desolvation with exact CPU reference conventions, explicit 1–4/intra exclusions and torsion penalty accounting. Separate imported AutoGrid maps from native analytic-grid identity and report interpolation/error independently.
- Add checked value-only and joint energy/gradient pose-grid evaluator and projection; wire CUDA opt00 minimize first, then existing host MC/dock/screen. Keep direct score reference, use existing grid cache keys with profile/parameters/precision/kernel identity. Add compatible resident/heterogeneous path only after matched evidence. Unsupported features fail early, never map to Vina.

## A2 Vina/Vinardo and upstream parity
- Freeze upstream version (Vina 1.2.7 for historical comparison), prepared identical graphs/boxes, types, cutoff and score reference. Quantify independent term, Cartesian/projected gradient, direct-vs-grid, interpolation boundary and intramolecular differences (including variable-intra Vinardo case). Separate objective parity from optimizer/RNG/trajectory differences.
- If matching upstream spline/interpolation is desired, add a separately named reference profile or gated implementation with explicit tolerances and profile identity; do not silently change existing semantics. Differential tests against CPU FP64 and pinned upstream references, not just Rust vs Rust.
- Compare matched starts, budgets and validity on #109 panel after search-policy handoff; no broad performance claims from anchors or cross-backend hardware differences.

## Acceptance
AD4 fixtures for zero/nonzero charge, type channels, box/cutoff, exclusions and finite differences; independent AutoGrid fixture, native vs imported map provenance; real-device work/timing/digest, CUDA explicit-no-fallback. Add WS26 operation rows before advertising. Run workspace tests, existing ad4_* tests, upstream comparison scripts on pinned local inputs; no unapproved large downloads or GPU jobs. Preserve legacy Vina/Vinardo outputs and prove any proposed numerical change separately.
