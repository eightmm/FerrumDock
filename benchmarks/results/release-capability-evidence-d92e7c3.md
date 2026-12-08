# Release capability evidence

Qualification: incomplete

- candidate_source_revision: `"d92e7c385c710e1f1d38f4c9d021dbf23894b025"`
- embedded_source_revision: `null`
- artifact_sha256: `"dab637fc804954ee7bb494d307ee16f67d579e4c8ef22e9a3fba416caaf8404f"`
- ptx: `{"isa": "7.0", "sha256": "6848831bd0997ba315d9e66baedcc7e4654c9c6bf4d42a6e388c73d96d6f03f5", "target": "sm_75"}`
- device_source_sha256: `"cbfd6e902e7d22d1e9c6c9447195e81c73b2c53446d2a34dd3910373b8fe37fd"`
- device_abi_sha256: `{"src/abi.rs": "019ff50215b51b2222c97a7da329dc65a69622edd3321542681c991df6674a3f", "src/ad4_abi.rs": "18e52206541661908abef5f54da1ed37416e46c8f41fc06ebf6a30b6d86837bb", "src/ferrum_abi.rs": "7fe23ff57c95e1d9d4292df84c8f9f078c8762d1ec49a54a91da810e21b9a596", "src/neighbor_abi.rs": "09618c55379f08339780a6f934182cbd84ba18c5d1b6f27db304db4a9470ac3d"}`

Pass outcomes identify scoped cases for this artifact. A pass with a defect preserves the listed exclusion.
The JSON includes WS26 observations, device details and matching smoke receipts.

| Operation | Scope | Backend | Mode | Profile | Admission | Current outcome | Cases | Historical |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| score-complex | prepared | cpu | direct | vina | advertised | passed | score-vina-direct | — |
| score-complex | prepared | cpu | direct | vinardo | advertised | passed | score-vinardo-direct | — |
| score-complex | prepared | cpu | direct | ad4 | advertised | passed | score-ad4-components | — |
| score-complex | prepared | cpu | direct | ferrum-s0 | advertised | passed | score-ferrum-s0-components | — |
| score-complex | prepared | cpu | direct | ferrum-s1 | advertised | passed | gradient-ferrum-s1-direct, score-ferrum-s1-components | — |
| score-complex | prepared | cpu | direct | ferrum-s2 | advertised | not_run | — | ferrum-s2-cpu |
| score-complex | prepared | cpu | grid | vina | advertised | passed | score-vina-grid | — |
| score-complex | prepared | cpu | grid | vinardo | advertised | passed | score-vinardo-grid | — |
| score-complex | prepared | cpu | grid | ad4 | advertised | not_run | — | — |
| score-complex | prepared | cuda | direct | vina | advertised | blocked | — | — |
| score-complex | prepared | cuda | direct | vinardo | advertised | blocked | — | — |
| score-complex | prepared | cuda | direct | ad4 | advertised | blocked | — | — |
| score-complex | prepared | cuda | direct | ferrum-s0 | advertised | blocked | — | slurm-2705 |
| score-complex | prepared | cuda | grid | vina | advertised | blocked | — | — |
| score-complex | prepared | cuda | grid | vinardo | advertised | blocked | — | — |
| minimize | prepared | cpu | direct | vina | advertised | passed | minimize-vina-direct | — |
| minimize | prepared | cpu | direct | vinardo | advertised | passed | minimize-vinardo-direct | — |
| minimize | prepared | cpu | direct | ad4 | advertised | passed | minimize-ad4-direct | — |
| minimize | prepared | cpu | direct | ferrum-s0 | advertised | passed | minimize-ferrum-s0-direct | — |
| minimize | prepared | cpu | direct | ferrum-s1 | advertised | passed | minimize-ferrum-s1-direct | — |
| minimize | prepared | cpu | direct | ferrum-s2 | advertised | not_run | — | ferrum-s2-cpu |
| minimize | prepared | cpu | grid | vina | advertised | passed | minimize-vina-grid | — |
| minimize | prepared | cpu | grid | vinardo | advertised | passed | minimize-vinardo-grid | — |
| minimize | prepared | cuda | grid | vina | advertised | blocked | — | — |
| minimize | prepared | cuda | grid | vinardo | advertised | blocked | — | — |
| minimize | prepared | cuda | grid | ad4 | advertised | blocked | cuda-ad4-grid-minimize | slurm-2759 |
| dock | host-mc-opt00 | cuda | direct | ferrum-s0 | advertised | blocked | — | slurm-2736 |
| dock | prepared | cpu | grid | vina | advertised | not_run | — | — |
| dock | prepared | cpu | grid | vinardo | advertised | not_run | — | — |
| dock | prepared | cuda | grid | vina | advertised | blocked | cuda-dock | ws26-o25, slurm-2736 |
| dock | prepared | cuda | grid | vinardo | advertised | blocked | — | slurm-2736 |
| screen | prepared | cpu | grid | vina | advertised | passed | screen-width | — |
| screen | prepared | cpu | grid | vinardo | advertised | not_run | — | — |
| screen | prepared | cuda | grid | vina | advertised | blocked | cuda-screen | ws26-o25, slurm-2736 |
| screen | prepared | cuda | grid | vinardo | advertised | blocked | — | — |
| ensemble | grid-with-cpu-direct-ranking | cpu | grid | vina | advertised | passed | ensemble-singleton | — |
| ensemble | grid-with-cpu-direct-ranking | cuda | grid | vina | advertised | blocked | cuda-ensemble | ws26-o25 |
| research API | prepared | cpu | grid | vina | advertised | not_run | — | — |
| research API | prepared | cpu | grid | vinardo | advertised | not_run | — | — |
| research API | prepared | cuda | grid | vina | advertised | blocked | — | — |
| research API | prepared | cuda | grid | vinardo | advertised | blocked | — | — |
| score-complex | native | cpu | direct | vina | advertised | not_run | — | native-preparation-c1 |
| score-complex | native | cpu | direct | vinardo | advertised | not_run | — | native-preparation-c1 |
| score-complex | imported-autogrid4 | cpu | grid | ad4 | advertised | passed | score-ad4-imported-maps | — |
| dock | pocket-set | cpu | grid | vina | advertised | not_run | — | — |
| dock | prepared-offline-smoke | cpu | grid | vina | advertised | passed-with-defect | p117-prepared-3ptb-offline | — |
| ferrum-s0 | fd-cuda-library-local-opt00 | cuda | direct | ferrum-s0 | library | blocked | — | slurm-2719 |
| ferrum-s0 | fd-cuda-library-resident-csa | cuda | direct | ferrum-s0 | library | blocked | — | slurm-2751 |
| ferrum-s0 | fd-cuda-library-resident-lga | cuda | direct | ferrum-s0 | library | blocked | — | slurm-2751, s0-profile-2756 |
| ad4 | fd-cuda-library-imported-maps | cuda | grid | ad4 | library | blocked | — | slurm-2759 |
| dock | mixed-profile-parquet | cpu | grid | vina | advertised | not_run | — | — |
| dock | mixed-profile-parquet | cpu | grid | vinardo | advertised | not_run | — | — |
| screen | failure-integrity | cpu | — | — | advertised | passed | failure-integrity | — |
| dock | parquet-preview-1 | cpu | grid | vina | advertised | not_run | — | — |
| dock | parquet-preview-1 | cpu | grid | vinardo | advertised | not_run | — | — |
| dock | parquet-preview-1 | cuda | grid | vina | advertised | blocked | — | — |
| dock | parquet-preview-1 | cuda | grid | vinardo | advertised | blocked | — | — |
| ensemble | receptor-sharded | cuda | grid | vina | advertised | blocked | — | — |
| screen | merge-shards | — | — | — | advertised | not_run | — | — |
| screen | physical-multi-device | cuda | grid | vina | advertised | blocked | — | slurm-2441 |
| screen | physical-multi-device | cuda | grid | vinardo | advertised | blocked | — | — |
| doctor | discovery | cpu | — | — | advertised | not_run | — | — |
| doctor | discovery | cuda | — | — | advertised | blocked | — | — |
| doctor | pair-smoke | cuda | — | vina | advertised | blocked | — | — |
| plan | dry-run | cpu | — | vina | advertised | not_run | — | — |
| plan | dry-run | cpu | — | vinardo | advertised | not_run | — | — |
| plan | dry-run | cuda | — | vina | advertised | not_run | — | — |
| plan | dry-run | cuda | — | vinardo | advertised | not_run | — | — |
| score-pair | analytic-pair | cpu | direct | vina | advertised | not_run | — | — |
| score-pair | analytic-pair | cpu | direct | ad4 | advertised | not_run | — | — |
| ensemble | equal | cpu | grid | vina | advertised | not_run | — | — |
| ensemble | equal | cuda | grid | vina | advertised | blocked | — | — |
| ensemble | adaptive | cpu | grid | vina | advertised | not_run | — | — |
| ensemble | adaptive | cuda | grid | vina | advertised | blocked | — | — |
| screen | journal-resume | cpu | grid | vina | advertised | not_run | — | — |
| screen | journal-resume | cpu | grid | vinardo | advertised | not_run | — | — |
| screen | journal-resume | cuda | grid | vina | advertised | blocked | — | — |
| screen | journal-resume | cuda | grid | vinardo | advertised | blocked | — | — |
| dock | host-mc | cuda | grid | vina | advertised | blocked | — | — |
| dock | host-mc | cuda | grid | vinardo | advertised | blocked | — | — |
| dock | resident-mc | cuda | grid | vina | advertised | blocked | — | — |
| dock | resident-mc | cuda | grid | vinardo | advertised | blocked | — | — |
| screen | host-mc | cuda | grid | vina | advertised | blocked | — | — |
| screen | host-mc | cuda | grid | vinardo | advertised | blocked | — | — |
| screen | resident-mc | cuda | grid | vina | advertised | blocked | — | — |
| screen | resident-mc | cuda | grid | vinardo | advertised | blocked | — | — |
| dock | cpu-rescore-direct-refinement | cpu | grid | vina | advertised | not_run | — | — |
| dock | cpu-rescore-direct-refinement | cpu | grid | vinardo | advertised | not_run | — | — |
| dock | cpu-rescore-direct-refinement | cuda | grid | vina | advertised | blocked | — | — |
| dock | cpu-rescore-direct-refinement | cuda | grid | vinardo | advertised | blocked | — | — |
| dock | cpu-minimize-direct-refinement | cpu | grid | vina | advertised | not_run | — | — |
| dock | cpu-minimize-direct-refinement | cpu | grid | vinardo | advertised | not_run | — | — |
| dock | cpu-minimize-direct-refinement | cuda | grid | vina | advertised | blocked | — | — |
| dock | cpu-minimize-direct-refinement | cuda | grid | vinardo | advertised | blocked | — | — |
| screen | cpu-rescore-direct-refinement | cpu | grid | vina | advertised | not_run | — | — |
| screen | cpu-rescore-direct-refinement | cpu | grid | vinardo | advertised | not_run | — | — |
| screen | cpu-rescore-direct-refinement | cuda | grid | vina | advertised | blocked | — | — |
| screen | cpu-rescore-direct-refinement | cuda | grid | vinardo | advertised | blocked | — | — |
| screen | cpu-minimize-direct-refinement | cpu | grid | vina | advertised | not_run | — | — |
| screen | cpu-minimize-direct-refinement | cpu | grid | vinardo | advertised | not_run | — | — |
| screen | cpu-minimize-direct-refinement | cuda | grid | vina | advertised | blocked | — | — |
| screen | cpu-minimize-direct-refinement | cuda | grid | vinardo | advertised | blocked | — | — |
| dock | resident-csa | cuda | grid | vina | advertised | blocked | — | — |
| dock | resident-csa | cuda | grid | vinardo | advertised | blocked | — | — |
| dock | resident-lga | cuda | grid | vina | advertised | blocked | — | — |
| dock | resident-lga | cuda | grid | vinardo | advertised | blocked | — | — |
| dock | cpu-rescore-ferrum-s0-refinement | cpu | grid | vina | advertised | not_run | — | — |
| dock | cpu-rescore-ferrum-s0-refinement | cpu | grid | vinardo | advertised | not_run | — | — |
| dock | cpu-rescore-ferrum-s0-refinement | cuda | grid | vina | advertised | blocked | — | — |
| dock | cpu-rescore-ferrum-s0-refinement | cuda | grid | vinardo | advertised | blocked | — | — |
| dock | cpu-rescore-ferrum-s1-refinement | cpu | grid | vina | advertised | not_run | — | — |
| dock | cpu-rescore-ferrum-s1-refinement | cpu | grid | vinardo | advertised | not_run | — | — |
| dock | cpu-rescore-ferrum-s1-refinement | cuda | grid | vina | advertised | blocked | — | — |
| dock | cpu-rescore-ferrum-s1-refinement | cuda | grid | vinardo | advertised | blocked | — | — |
| dock | cpu-rescore-ferrum-s2-refinement | cpu | grid | vina | advertised | not_run | — | — |
| dock | cpu-rescore-ferrum-s2-refinement | cpu | grid | vinardo | advertised | not_run | — | — |
| dock | cpu-rescore-ferrum-s2-refinement | cuda | grid | vina | advertised | blocked | — | — |
| dock | cpu-rescore-ferrum-s2-refinement | cuda | grid | vinardo | advertised | blocked | — | — |
| dock | cpu-minimize-ferrum-s0-refinement | cpu | grid | vina | advertised | not_run | — | — |
| dock | cpu-minimize-ferrum-s0-refinement | cpu | grid | vinardo | advertised | not_run | — | — |
| dock | cpu-minimize-ferrum-s0-refinement | cuda | grid | vina | advertised | blocked | — | — |
| dock | cpu-minimize-ferrum-s0-refinement | cuda | grid | vinardo | advertised | blocked | — | — |
| dock | cpu-minimize-ferrum-s1-refinement | cpu | grid | vina | advertised | not_run | — | — |
| dock | cpu-minimize-ferrum-s1-refinement | cpu | grid | vinardo | advertised | not_run | — | — |
| dock | cpu-minimize-ferrum-s1-refinement | cuda | grid | vina | advertised | blocked | — | — |
| dock | cpu-minimize-ferrum-s1-refinement | cuda | grid | vinardo | advertised | blocked | — | — |
| dock | cpu-minimize-ferrum-s2-refinement | cpu | grid | vina | advertised | not_run | — | — |
| dock | cpu-minimize-ferrum-s2-refinement | cpu | grid | vinardo | advertised | not_run | — | — |
| dock | cpu-minimize-ferrum-s2-refinement | cuda | grid | vina | advertised | blocked | — | — |
| dock | cpu-minimize-ferrum-s2-refinement | cuda | grid | vinardo | advertised | blocked | — | — |
| atom-types | command | — | — | — | advertised | not_run | — | — |
| conformers | command | — | — | — | advertised | not_run | — | — |
| demo | command | — | — | — | advertised | not_run | — | — |
| export | command | — | — | — | advertised | not_run | — | — |
| inspect-input | command | — | — | — | advertised | not_run | — | — |
| inspect-pdbqt | command | — | — | — | advertised | not_run | — | — |
| inspect-prepared | command | — | — | — | advertised | not_run | — | — |
| inspect-results | command | — | — | — | advertised | not_run | — | — |
| prepare-input | command | — | — | — | advertised | not_run | — | — |
| receptor-sidechains | command | — | — | — | advertised | not_run | — | — |
| status | command | — | — | — | advertised | passed | status | — |
| validate-results | command | — | — | — | advertised | not_run | — | — |
| score-complex | imported-autogrid4 | cuda | grid | ad4 | unsupported | unsupported | — | — |
| score-complex | prepared | cuda | direct | ferrum-s1 | unsupported | unsupported | — | — |
| score-complex | prepared | cuda | direct | ferrum-s2 | unsupported | unsupported | — | — |
| minimize | prepared | cuda | direct | ferrum-s0 | unsupported | unsupported | — | — |
| dock | prepared | cuda | grid | ad4 | unsupported | unsupported | — | — |

**p117-prepared-3ptb-offline** — Prepared 3PTB CPU grid Vina host MC/opt00 under a scrubbed environment, with completion, artifact checksums, proposal ledger and syscall trace verified. The verified output scope excludes configuration.mc_steps_per_chain.
**FD-117-MC-STEPS** (open) at `crates/fd-cli/src/manifest.rs:923–924`. The serializer writes the total requested MC proposals across chains into a per-chain field. It reported 6 for a command that requested 3 per chain over 2 chains. The separate effort ledger recorded 6 total requested and completed proposals.

## Historical evidence

- **ws26-o25** — Three live Vina rows in the original WS26 run; exact historical executable and PTX digests are absent from the merged summary. [Evidence](https://github.com/eightmm/FerrumDock/blob/d92e7c385c710e1f1d38f4c9d021dbf23894b025/docs/workstreams/26-native-conformance-gates.md#wave-o25-implementation-and-qualification)
- **slurm-2705** — S0 fixed-pose device terms, Cartesian gradients, cutoffs and batched chart gradients at a staged source revision. The tested device API covers the evaluator used by the score CLI. [Evidence](https://github.com/eightmm/FerrumDock/blob/d92e7c385c710e1f1d38f4c9d021dbf23894b025/docs/workstreams/23-native-ferrumscore-cuda.md#s0-cuda-evidence)
- **slurm-2719** — Rust S0 local-optimizer library checks against CPU FP64 with work, budget, accepted, rejected and singular-trial checks. [Evidence](https://github.com/eightmm/FerrumDock/blob/d92e7c385c710e1f1d38f4c9d021dbf23894b025/docs/workstreams/23-native-ferrumscore-cuda.md#s0-cuda-evidence)
- **slurm-2736** — Restricted S0 host MC opt00 CLI output and CPU FP64 pose replay, with solo versus batched local device checks. The same staged logs cover Vina/Vinardo 3PTB and 10GS grid docking, and Vina screening with host, resident, packed and ragged fixtures. [Evidence](https://github.com/eightmm/FerrumDock/blob/d92e7c385c710e1f1d38f4c9d021dbf23894b025/docs/workstreams/23-native-ferrumscore-cuda.md#s0-cuda-evidence)
- **slurm-2751** — Resident direct S0 CUDA Rust library seed, child, archive and budget checks; separate classical grid-controller regressions. [Evidence](https://github.com/eightmm/FerrumDock/blob/d92e7c385c710e1f1d38f4c9d021dbf23894b025/docs/workstreams/23-native-ferrumscore-cuda.md#s0-cuda-evidence)
- **slurm-2759** — One-call WS26 native AD4 grid CLI replay plus CLI output, map channels, boundary derivatives and a flexible native solve. The distinct imported-map oracle compares three rigid 1IEP intermolecular poses with AutoDock 4.2.6 and derivatives with CPU maps. [Evidence](https://github.com/eightmm/FerrumDock/blob/d92e7c385c710e1f1d38f4c9d021dbf23894b025/docs/workstreams/22-native-ad4-cuda.md)
- **s0-profile-2756** — Single-device workspace and screening regression, 112 CUDA and 9 CLI tests. The Nsight Systems value-kernel launch was observed; hardware performance counters were unavailable. [Evidence](https://github.com/eightmm/FerrumDock/blob/d92e7c385c710e1f1d38f4c9d021dbf23894b025/docs/workstreams/23-native-ferrumscore-cuda.md#f1d-profiling-evidence)
- **ferrum-s2-cpu** — CPU reference derivatives and four prepared complexes with declared test parameters: three complex score/minimize successes, one retained-calcium rejection. [Evidence](https://github.com/eightmm/FerrumDock/blob/d92e7c385c710e1f1d38f4c9d021dbf23894b025/docs/workstreams/23-native-ferrumscore-cuda.md)
- **native-preparation-c1** — Restricted 1-butanol/GLY native prototype. Synthetic reference energies and Cartesian gradients use manually assigned types and the CLI checks both supported scalars with a cleared environment. [Evidence](https://github.com/eightmm/FerrumDock/blob/d92e7c385c710e1f1d38f4c9d021dbf23894b025/docs/workstreams/29f-native-preparation-pipeline.md#c1-cpu-direct-prototype)
- **slurm-2441** — One historical debug Vina CLI test verified four 3PTB tasks and output identity across two physical devices. Four-device, scaling, and exact-candidate outcomes remain open. [Evidence](https://github.com/eightmm/FerrumDock/blob/fd7fed5e0071cce2c9dba4f98e644cae312e28f7/crates/fd-cli/tests/screen_cli.rs)

- Blocked: No allocated CUDA device for this release evidence run

