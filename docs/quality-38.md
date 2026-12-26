# Q38 onward: transfer, reliability and search gates

Baseline b9a9cf85. Keep the Q33 SHA-first 48 PB2 development targets separate from the remaining 260. Freeze eligibility and chemistry: same eight seeds, graph checks and four distinct representatives, count every exclusion without replacement. Report all 308 at roster level, eligible paired outcomes separately; neither cohort is a blind external benchmark. No new data download. Reuse Q33 development labels only as explicitly labelled development data.

1. Q38: replay the remaining preparation first. For eligible targets use ordered OPT00 4×256×30 with local 128, five seeds, same boxes and per-stream G1 pools. Compare single, four and Q35 ring-pair starts. Deduplicate only identical task IDs and verified inputs; new tasks bounded by 260 × 45. Measure realized work and unique wall separately. Compare with target bootstrap and validate native PB-valid/Joint1. No promotion unless Top1/9 and PB-valid/Joint1 all preserved vs single on both partitions.
2. Q39: test symmetry diversity at 2 Å and an alternative which takes the direct top three then fills by symmetry, never changing rank one. Retain original G1 scores, check winner, same-pose identity and coverage. Count every failure.
3. Reliability in parallel: inspect Speed54T ordinary vs ordered reproducibility and implement a diagnostic only, not a kernel change. Harden Result DB aggregation and preparation identity controls under focused tests. Inventory qualified independent data before benchmarking; no imports without rights.
4. Subsequent gates: Q40–47 geometry, polar H, state/protonation, receptor rotamers, explicit water, metal, surface and stability require supported inputs and separate transfer controls. New search methods require matched work and reproducibility first. GPU graph, resident scheduling, GPU clustering/rerank, cache and writer changes require parity and measured bottlenecks first. Multi-GPU, power-loss, external validation and release require real environments. No default or throughput claim from this ledger.

## Q38–39 measured (prior binary, not Wave C0 evidence)

`data/local/quality38` on `b9a9cf85` plus scripts. The same Q33 binary and flags were checked at launch. 215/260 suffix targets eligible. 40 fewer than four distinct inputs, five unresolved identities. Across the full roster: 251/308 eligible, no replacement, with the first 36 reported separately in Q33. 8,690 unique measured tasks (451.194 s batch wall, 5 separate warmups), 9,675 predictions, 2,641 distinct native rank-one SDF checks. Each paired arm requested 1,024 chains per slot. Actual initialized chains single/ring/multi 1,079,697/1,079,880/1,079,730; evaluations 4,227,369,321/4,227,909,819/4,227,505,414. Successful tasks do not mean all chains initialized.

| suffix / 1,075 | Top1 | Top3 | Top9 | Pool | PB-valid | Joint1 |
|---|---:|---:|---:|---:|---:|---:|
| single |672|860|924|993|1014|654|
| ring pair |705|880|962|1027|1027|693|
| four |723|890|963|1031|1030|711|

Four minus single Top1 +4.74 pp [1.58,8.19], Top9 +3.63 [0.84,6.70], Joint1 +5.30 [1.95,8.84]. PB-valid +1.49 [−0.19,3.53]. This is a transfer experiment on an already studied dataset, not an independent blind result. Native validation emitted 26 `Cannot assign bond directions!` diagnostics; no missing PB checks. Full symmetry diversity / protected-three Top9: 920/921, 960/962, 961/961 respectively. No change adopted: the 36-target development cohort regressed for four starts and neither new diversity policy consistently helped.

Aromatic `n`/`[nH]` were incorrectly interchangeable under plain RDKit chirality-aware self-substructure matching. The state-library now filters atom states explicitly. Reprepared all 260 with the filter (`strict`); all 860 selected inputs matched both hashes, coordinates, seeds, serials and energies. Strict reference and self-matching removed half the permutations on 7UYB, 7NP6 and 7ZL5 without changing ring selection. The earlier Panel 1n2v archive needs re-audit before reuse.

Reproduction from root, Python from chem-venv except final PB step in pb-venv. Set `b=benchmarks/empirical_scoring; w=data/local/quality38; fd=data/local/panel-ms3/fd`, use fresh directories. Run `prepare38.py $fd data/local $w/suffix` and `prepare38.py $fd data/local $w/strict --strict`, `dock38.py $fd data/local $w/suffix $w/gpu1` under the private GPU queue and lock, `eval38.py data/local $w/suffix $w/strict $w/gpu1 $w/report1`, then `pb38.py data/local $w/gpu1 $w/report1`.
