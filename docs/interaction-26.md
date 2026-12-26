# Interaction 26 — prospective implementation and diagnostic plan

Base b6845853. Keep MS3, Vina reporting, docking search and bundled PTX unchanged. Add opt-in host research keys only. No native reference ligand in any descriptor. Existing Panel and PB2 outcomes have been inspected: this is a regression study, not independent efficacy evidence.

1. Metal geometry: existing typed radial windows and soft vacancy, compare existing metal reward to angular compatibility with receptor and ligand first-shell neighbors. Zn tetrahedral alternative, octahedral alternatives for divalent sites; avoid asserting a unique state, especially Ca. 2. Limit double credit from one donor shared by several metals without banning bridging. 3. Separate steric competition with preoccupied receptor directions. 4. Polar geometry: donor cones for free rotation versus fixed donor axes, with no free rotation invented at constrained atoms. 5. Receptor-only polar anchor directions, saturate per site. 6. Overall fit: use distributed contacts over the ligand to moderate local metal benefit, not raw contact counts.

Evaluate native G1 top three in both pinned panels; compare exact existing MS3 predictions before any new claims. Inputs: same prepared files and native candidate IDs; heavy-only frozen poses require heavy geometry or explicit verified native coordinates. Use G1 + 0.0625 strain, plus 1.125 times the relevant metal score; for polar and anchor diagnostics use 0.15 and 0.15 respectively. Test all 64 binary subsets of the six switches, including single toggles and all-on. Retain ties stably in G1 order. Report thresholds, failures and paired changes by target; no refitting or automatic promotion. Verify local gradients remain unaffected by rank-only keys. No assumption that an additional coordination or all six terms will help.

## Implementation and results

Rust `fd-chem --example interaction26` loads prepared molecules, checks unique heavy serials and streams 15 poses per target through the research-only `fd-scoring::empirical` modules. The 8 Å cell cache covers the coverage term's 5 Å support. Bits 1/2/4 select the angular, shared-budget and occupied-direction factors. Angular fit averages shell-weighted Gaussian compatibility (width 25°, Zn 109.471° up to soft count 4.5, otherwise 90°/180° alternatives; Ca/Mo unmodified). This is not an oxidation-state or five-coordinate model. Before per-metal saturation, divide shared contributions in proportion to their strength with total budget equal to the strongest site. Receptor competition excludes coincident directions up to 30° and fades by 60°. Bits 8/16 score best complementary geometry per ligand polar site and accessible projected receptor target per receptor site. The 2.9 Å projection uses heavy bond axes and restricted terminal sp³ N/O cones, not measured H orientations. Bit 32 scales the metal reward by mean spatial-site coverage and the less covered extremity. It is not a penalty on every unburied ligand. No numerical derivatives are claimed for these discontinuous ordering keys.

Reproduce with `cargo build -p fd-chem --example interaction26 --release --offline --locked`, then in `benchmarks/empirical_scoring/` run `interaction26.py PROBE PB2_ROOT PANEL_ROOT PANEL_MS3_ROOT NEW_RUN` in the chemistry environment and `interaction26_pb.py PB2_ROOT NEW_RUN NEW_PB` in the PoseBusters environment. Run from repository root with script paths prefixed. Prerequisites: Q24 sealed width-20 pools, `x20.npz`, guard2, Q23 ordered labels and the [paired Panel run](panel-v2-ms3.md) including `terms1` and `report1`. Do not run with assertions disabled.

`data/local/interaction26/run1` and `pb1`: 429 targets × 5 seeds × 3 poses = 6,435 feature rows. Original metal scores checked to 1e−8; 2,145/2,145 MS3 rank-1 IDs reproduced. 1,540 existing G1 PB labels plus 311 changed native candidate labels across 87 targets, no replacement slots. Same-pose Joint1. Top3 and Top9 memberships invariant. Denominators 1,540 (including 25 identity misses for symmetry/Joint) and 605. Panel graph fallback affects 15 targets. No fresh docking, end-to-end speed measurement, Panel PB claim, or independent holdout. CI resamples targets 10,000 times with five seeds together; no multiplicity correction.

| mask | method | PB2 Top1 | PB-valid 1 | Joint1 | Panel Top1 |
|---:|---|---:|---:|---:|---:|
| – | G1 |851|1448|823|375|
| 0 | MS3 |890|1456|862|371|
| 1 | angle |891|1454|863|371|
| 2 | shared ligand atom |889|1456|861|376|
| 4 | occupied direction |890|1456|862|371|
| 7 | three metal changes |890|1454|862|376|
| 8 | polar |875|1455|847|388|
| 16 | anchor |902|1449|874|369|
| 32 | coverage |890|1455|862|370|
| 33 | angle + coverage |892|1454|864|376|
| 63 | all |876|1451|848|381|

**Decision: no promotion.** No combination preserved MS3 PB2 Top1, PB-valid and Joint1 while reaching the Panel G1 375 hits. This is a descriptive screen rather than a preregistered superiority test. Mask 33 PB2 gain/loss 3/1 (delta CI −0.13…+0.39 pp), Panel 5/0 entirely on 1YW7. The polar gain on Panel includes 15 hits on only three targets. Anchor gains on PB2 came with seven fewer PB-valid hits and failed to transfer. Use new data to check geometry and invalid polar contacts, not a target-specific override.
