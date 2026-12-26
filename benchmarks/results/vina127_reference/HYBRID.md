# Native MC and RE8 exported-bank replay

This experimental host-side merger takes up to nine exported PDBQT poses per method, not the full internal candidate archives. It does not run a fused CUDA search or increase the number of replica groups. No production settings changed. Seed 42 uses the same 121 cases as [the Vina comparison](STERIC_VINA.md), with the same redocking limitations. A reused panel and a single seed cannot demonstrate superiority.

```
cargo build --release --locked --offline -p fd-cli --example staged_search
data/local/chem-venv/bin/python benchmarks/hybrid_pool.py \
  --panel data/local/panel_v2/targets --mc data/local/speed9/panel/000-1024x15x128-42 \
  --re data/local/speed10/gpu131 --seed 42 --binary target/release/examples/staged_search --out replay.csv
```

The harness checks the two prepared file hashes per molecule, seed, box, execution policy, pose counts and identities. `staged_search --replay-pool CASE_DIR` reads serial/x/y/z tuples in prepared order. Rebuild each chart at the rounded exported geometry with the original atom types, exclusions and moving sets. This is not an exact restart from the internal pose. Use a common Rust Vina-form CPU FP64 direct objective, never compare the two banks' reported affinities. The refinement arm minimizes **each** exported pose with OPT00 (cap 64) and checks eligibility, rescore and geometry before clustering. Direct-only replay uses the exported poses without reapplying this filter. Suppress direct heavy-atom RMSD <2 Å in order, at most nine; evaluate retained ranks using RDKit chiral symmetry RMSD ≤2 Å. The oracle column asks if any input to that selection was a hit; it is not used for ranking. The rank-only alternate control interleaves original MC and RE8 ranks, MC first, before suppression.

| Seed 42 | Top-1 / Top-9 | Any before selection | Separate CPU calls |
|---|---:|---:|---:|
| Vina 1.2.7 CPU8 exh8 |73 / 100|—|unreported|
| Ordered MC as released by screen |76 / 104|—|0|
| Alternate ranks |76 / 104|108|0|
| MC direct |72 / 104|104|1,089|
| RE8 direct |69 / 91|91|1,089|
| Union direct |71 / 104|108|2,178|
| MC refined |73 / 100|102|70,104|
| RE8 refined |67 / 92|92|69,547|
| Union refined |73 / 101|106|139,651|

The union spent 246,492,959 MC plus 15,805,398 RE8 search evaluations. Table CPU calls represent the logical cost per arm including initial direct scores and eligible final rescores; the single replay process shares results between ablations and its wall is repeated on each target's output rows, not additive. No matched-work or speed claim. Union direct retained 286 RE8 modes, but all four extra recoverable targets (`1epp`, `1ett`, `1odw`, `1tmn`) missed Top-9 after ranking and suppression. Refined union vs Vina: 0 pp Top-1 [−4.13, +4.13], +0.83 pp Top-9 [−4.96, +6.61], paired target bootstrap 10,000 draws. Do not replace the independent MC control.

## Follow-up on seeds 43 and 44

Both seeds used the same 121 targets and settings. All 242 cases per arm produced modes. Top-1 / Top-9 hits: original MC 156 / 206; alternating 156 / 211; direct union 147 / 209; refined union 146 / 212. Alternating gained eight Top-9 hits and lost three, +2.07 pp [0.00, +4.13]. Refinement gained six net Top-9 hits but lost ten net Top-1 hits and spent 279,315 direct calls. Before selection, 218 unions contained a hit.

Across seeds 42–44, alternating preserved original MC Top-1 **by construction** (232/363), with Top-9 310 → 315/363 (10 gains, 5 losses; +1.38 pp [−0.28, +3.31]). Direct union returned 218 / 313 and refined union 219 / 313. The unrefined combined bank had 326 recoverable hits. Alternating avoids direct evaluation for selection, not the additional RE8 search. Intervals use target-clustered bootstrap, retaining all seeds per target. No multi-seed Vina comparison or reliable Top-9 gain established.
