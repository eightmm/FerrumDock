# Draft PR status against main — 2026-12-09

Status snapshot at merged and remote `main` `18175f3`, after #157. The scope and priorities below follow the checked-out roadmap and backlog. [Project charter](../PROJECT.md#execution-roadmap) · [Implementation backlog](implementation-backlog.md)

## Summary

All 15 PRs were open drafts. GitHub reported `MERGEABLE` and `CLEAN` against the declared base in every case. The last column describes the owner's options. The patch column records a local `git apply --check` of each PR diff on `18175f3`. A clean patch establishes textual applicability. Integration, test results and scientific readiness are separate checks. For the two stacked PRs, GitHub's status applies to the parent branch.

| Draft | Workstream | Observed head | Declared base | Patch on `18175f3` | Owner recommendation |
| --- | --- | --- | --- | --- | --- |
| [#90](#90-replica-exchange-basin-hopping) | RE-BH selection RFC | `7cc6ab6` | `main` | Applies | Keep as spec |
| [#98](#98-pocket-and-side-chain-addendum) | MP/SC addendum | `a8abfac` | `research/replica-basin-hopping-selection` (#90) | Index hunk fails on main | Needs owner decision |
| [#110](#110-search-policy-selection) | Search-policy validation | `5c0f94f` | `main` | Applies | Keep as spec |
| [#111](#111-ferrumscore-cuda) | FerrumScore S0–S2 | `4729e2e` | `main` | Applies | Keep as spec |
| [#112](#112-ad4-cuda-and-classical-parity) | AD4 and upstream parity | `e6654dc` | `main` | Applies | Keep as spec |
| [#113](#113-resident-mixed-ligand-screening) | Resident CUDA screening | `93c5852` | `main` | Applies | Keep as spec |
| [#114](#114-canonical-parquet) | Parquet results | `cb91998` | `main` | Applies | Keep as spec |
| [#115](#115-native-chemistry) | Native preparation | `2b0c802` | `main` | Applies | Keep as spec |
| [#116](#116-multi-pocket-and-ensemble-qualification) | Pocket and ensemble qualification | `d41e13f` | `main` | Applies | Keep as spec |
| [#117](#117-scientific-and-portable-release-qualification) | Release evidence | `fc6a207` | `main` | Applies | Keep as spec |
| [#126](#126-steric-search-and-restart-factorial) | Steric × restart protocol | `e5c19c1` | `main` | Applies | Experimental CPU implementation in #174. Broader comparison pending. |
| [#127](#127-native-csa-audit-and-short-mc-children) | Native CSA audit and follow-up | `21e1fd4` | `main` | Applies | Rebase and merge the audit slice after live validation |
| [#128](#128-hard-mc-checkpoint-restarts) | Four checkpoint controls | `62d8d2c` | `main` | Applies | Rebase and merge after owner review and authorization of the experiment |
| [#129](#129-checkpoint-panel-and-auditor) | Checkpoint panel and analysis | `1d5aac9` | `feat/mc-checkpoint-restart-arms` (#128) | Child patch applies. Execution needs #128 | Rebase and merge after #128 |
| [#132](#132-cpu-grid-term-reuse) | CPU grid performance | `b78fd74` | `main` | Applies | Rebase and merge if current-main evidence supports the change |

## Draft details

### 90. Replica-exchange basin hopping

**Draft.** An RFC and an index entry for a shared counted replica controller, CPU temperature exchange first, then steric exchange, with matched no-swap controls. GPU and restart variants depend on the CPU results. [Draft #90](https://github.com/eightmm/FerrumDock/pull/90)

**On main.** #89 corrected counting, #91 delivered CPU R1 temperature exchange, and #120 delivered R2 steric exchange and hard-reference promotion. #109 and #118 supplied the panel runner and the measured R1 controls. In the CPU panel, the R1 swap versus no-swap top-1 intervals included zero on development and held-out sets. [Counted-work fix #89](https://github.com/eightmm/FerrumDock/pull/89) · [R1 #91](https://github.com/eightmm/FerrumDock/pull/91) · [R2 #120](https://github.com/eightmm/FerrumDock/pull/120) · [Panel report](../benchmarks/results/search_policy_rebh_2026-12-07/RESULTS_SUMMARY.md)

**Next slice.** Refresh the RFC with those deliveries. Run matched-work CPU R2 swap/no-swap and hard MC with identical hard-reference promotion. Freeze a candidate before held-out confirmation or a GPU port. Keep #90 as the design record and #110 as the qualification plan.

### 98. Pocket and side-chain addendum

**Draft.** A two-file addendum to #90 for explicit multi-pocket allocation, rigid receptor members, and a later same-state receptor-member exchange experiment. [Draft #98](https://github.com/eightmm/FerrumDock/pull/98)

**On main.** #101 delivered MP-1 with explicit boxes and common direct ranking. #105 delivered SC-0 fixed-backbone member generation with the licensed rotamer data. #118 and #141 supplied allocation-dilution evidence, a fixed-start replay and a 2×2 ensemble test. The live CUDA lane of #141 was unrun. #148 tested primary weighting on a single crystal-known 1STP pocket with unequal realized work. [MP-1 contract](cli-and-artifacts.md#multi-pocket-dock-on-prepared-inputs) · [SC-0 #105](https://github.com/eightmm/FerrumDock/pull/105) · [Ensemble #141](https://github.com/eightmm/FerrumDock/pull/141) · [Weighting #148](../benchmarks/results/pocket_start_allocation_2026-12-09/README.md)

**Next slice.** Qualify allocations and common-reference ranking on representative apo/holo cases at fixed work and wall time. If rigid-member choices add value, test counted destination reevaluation and SC-1 exchange separately from joint flexible refinement. Decide whether to keep this separate spec or migrate its remaining acceptance criteria into #116 before superseding it. The `docs/README.md` hunk expects the RFC link from #90.

### 110. Search-policy selection

**Draft.** A handoff to compare MC, LGA, CSA and replica exchange with paired starts and matched work or time, then gate promotion on frozen held-out results. [Draft #110](https://github.com/eightmm/FerrumDock/pull/110)

**On main.** #91 and #120 delivered the temperature and steric controllers. #109 and #118 delivered the panel and CPU development/held-out equal-evaluation comparisons, plus a scoped CUDA development comparison. #152 and #156 add resident MC budget and deadline evidence, with uncertainty about the best CUDA allocation. [CPU and CUDA panel](../benchmarks/results/search_policy_rebh_2026-12-07/RESULTS_SUMMARY.md) · [R2 accounting and matched protocol](../benchmarks/search_policy_protocol.md#matched-steric-replica-exchange-comparison) · [CUDA deadline control](../benchmarks/results/snapshot_coverage_fixed_time_2026-12-09/RESULTS.md)

**Next slice.** Keep the handoff as a spec. Complete the R2 development ablation with charged cross-objective evaluations, a separate fixed-time lane and frozen held-out confirmation. Default promotion remains open.

### 111. FerrumScore CUDA

**Draft.** A staged S0–S2 plan for native CUDA pose values, gradients, minimization, docking and screening, with independent CPU FP64 checks. [Draft #111](https://github.com/eightmm/FerrumDock/pull/111)

**On main.** #102 and #107 supplied CPU S2 terms and CPU direct refinement. #131 delivered CUDA S0 values and gradients, #134 the prepared opt00 Rust API, #136 single-seed host MC docking with CUDA opt00 cohorts, and #138 explicit-start CUDA population-search APIs and a narrow pilot. [S2 #102](https://github.com/eightmm/FerrumDock/pull/102) · [Refinement #107](https://github.com/eightmm/FerrumDock/pull/107) · [CUDA slices and pilot](workstreams/23-native-ferrumscore-cuda.md)

**Next slice.** Keep as a spec. Qualify S0 across representative cohorts and document the standalone CLI minimization boundary before adding screening. CUDA S1 and S2 still need their own declared-feature value and projected-gradient parity gates.

### 112. AD4 CUDA and classical parity

**Draft.** A handoff for AD4 CUDA grid construction, minimization, docking and screening, plus independently pinned classical scorer comparisons. [Draft #112](https://github.com/eightmm/FerrumDock/pull/112)

**On main.** #139 delivered analytic CUDA AD4 grids and opt00 grid minimization. Its separate three-pose comparison covers imported-map intermolecular values against AutoDock 4.2.6. #147 measured AutoDock-GPU on the development panel with prebuilt maps and separate map timings. [AD4 CUDA and parity #139](workstreams/22-native-ad4-cuda.md) · [External baseline #147](../benchmarks/results/autodock_gpu_comparator_2026-12-08/RESULTS.md)

**Next slice.** Keep as a spec. Reuse the validated AD4 grid path for a scoped host-controlled docking lane with pinned term and gradient replay. Broader classical typing, interpolation and intramolecular parity, AD4 screening and resident docking stay open.

### 113. Resident mixed-ligand screening

**Draft.** A handoff to qualify resident mixed-ligand dispatch, measure register/occupancy and transfer limits, and change the hot path only when matched-work evidence supports it. [Draft #113](https://github.com/eightmm/FerrumDock/pull/113)

**On main.** #124 measured OPT02 small-cohort geometry. #130 added explicit-start, split/tail and live mixed-ligand screen tests. Its merge gate ran the CPU checks and had no qualifying GPU for the live tests. #133 added measured-byte admission, and #135 profiled publication and hashing and added overlapping writes to the eligible path. #125 measured a separate LGA archive pilot. [OPT02 #124](https://github.com/eightmm/FerrumDock/pull/124) · [Mixed-ligand coverage #130](https://github.com/eightmm/FerrumDock/pull/130) · [Admission #133](https://github.com/eightmm/FerrumDock/pull/133) · [Publication evidence](output-worker.md) · [LGA pilot](workstreams/24-native-population-search-and-ensemble.md)

**Next slice.** Keep as a spec. Run the live width and parity tests and measure achieved occupancy, register spills, transfers and cold/warm whole-screen throughput across widths and ligand shapes on assigned hardware. Use the same workload to qualify bounded completion and live multi-device behavior.

### 114. Canonical Parquet

**Draft.** A handoff for a canonical Parquet result sink across docking and screening, including mixed-profile refinement, identity, recovery and compatibility. [Draft #114](https://github.com/eightmm/FerrumDock/pull/114)

**On main.** #107 and #119 supplied refinement and journal foundations. #137 delivered preview-2 for single-seed CPU Vina/Vinardo grid search plus full-retained-archive CPU direct S0 rescoring. It preserves both ranks, supports independent FP64 replay and retains a preview-1 reader. [Refinement #107](https://github.com/eightmm/FerrumDock/pull/107) · [Journal #119](https://github.com/eightmm/FerrumDock/pull/119) · [Dataset contract and preview-2](result-dataset.md)

**Next slice.** Keep as a spec. Extend mixed-profile identity and validation to a screen result set, then exercise multi-seed, pocket and ensemble sinks and durable restart before any canonical cutover.

### 115. Native chemistry

**Draft.** A handoff to connect native preparation and conformer generation to docking, preserving chemical state and atom identity across the pipeline. [Draft #115](https://github.com/eightmm/FerrumDock/pull/115)

**On main.** #79 delivered state groundwork, and #85/#96 added and corrected native torsion semantics. #140 wired `score-complex --native` to CPU direct Vina/Vinardo for constrained explicit-H 3D SDF ligands and a rigid glycine PDB receptor. #141 added tests of prepared ensemble docking. [C1 prototype and restrictions](workstreams/29f-native-preparation-pipeline.md#c1-cpu-direct-prototype) · [Torsion semantics #96](https://github.com/eightmm/FerrumDock/pull/96) · [Ensemble #141](https://github.com/eightmm/FerrumDock/pull/141)

**Next slice.** Keep as a spec. Validate state, typing and atom identity against pinned independent preparations and qualify a complete receptor template lane. Use it for one offline native prepare–minimize–dock route before extending screening or 2D/SMILES conformer generation.

### 116. Multi-pocket and ensemble qualification

**Draft.** A handoff to qualify fixed-budget pocket/ensemble allocation with common-reference ranking, then gate joint side-chain refinement. [Draft #116](https://github.com/eightmm/FerrumDock/pull/116)

**On main.** #101 and #105 supply explicit pocket and rigid-member construction. #141 adds a pocket-allocation replay and 2×2 ensemble coverage. #148 measures an opt-in primary-weighted policy on one prepared 1STP target. The primary pocket was crystal-known and realized work differed. [Pocket contract](cli-and-artifacts.md#multi-pocket-dock-on-prepared-inputs) · [Ensemble tests](../crates/fd-cli/tests/ensemble_dock_cli.rs) · [Paired allocation pilot](../benchmarks/results/pocket_start_allocation_2026-12-09/README.md)

**Next slice.** Keep as a spec. Measure fixed-work and fixed-time allocation and common-reference ranking on a paired apo/holo ensemble cohort. If that supports the next gate, test one CPU side chain with strain, prior, and finite-difference checks before considering CUDA.

### 117. Scientific and portable release qualification

**Draft.** A handoff to validate representative docking against pinned comparators and qualify the exact portable release artifact with an auditable capability matrix. [Draft #117](https://github.com/eightmm/FerrumDock/pull/117)

**On main.** #100 and #108 supply packaging and notices. #109/#118 supply benchmark infrastructure and the expanded panel. #142 records the exact `d92e7c3` capability matrix, and #144 records the fixed-artifact CPU smoke separately. #146/#147 and #150–#156 add Vina/AutoDock-GPU and diagnostic evidence, with different work and timing boundaries. GNINA and Uni-Dock were absent in the reported environments. [Portable deployment contract](workstreams/30-portable-deployment.md) · [Release matrix and fixed smoke](release-checklist.md#release-capability-evidence) · [Consolidated comparator evidence](results-summary-2026-12-08.md)

**Next slice.** Keep as a spec. Nominate one Linux x86_64 candidate for second-host clean-machine and reproducibility checks and same-artifact CPU/NVIDIA scientific and operational evidence. Representative GNINA with CNN disabled, Uni-Dock in batch mode, and matched-quality comparisons stay open under FD-013.

### 126. Steric search and restart factorial

**Draft.** A benchmark protocol for four CPU cells crossing hard versus steric-softened search allocations with fresh versus hard-bank restarts. [Draft #126](https://github.com/eightmm/FerrumDock/pull/126)

**Implementation in #174.** The experimental CPU benchmark implements H0, H1, S0 and S1 under fixed evaluation caps, with explicit position-zero slot roles, a paired checkpoint and a terminal hard-reference promotion reserve. [Implementation PR #174](https://github.com/eightmm/FerrumDock/pull/174) · [Factorial protocol](../benchmarks/search_policy_protocol.md#cpu-steric-search--hard-bank-restart-factorial)

**Next slice.** The gate smoke covers execution and accounting on its fixture. The broader paired factorial comparison and held-out confirmation remain open. Use the paired results to evaluate the restart and steric effects before considering a policy change.

### 127. Native CSA audit and short-MC children

**Draft.** Adds an independent native CSA final-bank membership and direct-RMSD audit with synthetic tests, and proposes a bounded short-MC child versus perturb/minimize study. [Draft #127](https://github.com/eightmm/FerrumDock/pull/127)

**On main.** #121 delivered the resident native CSA controller and ordered bank, and #118 measured other CPU search arms. #138 supplies a separate scoped S0 population pilot. The main audit script lacks the proposed native-format membership check. [Native CSA #121](https://github.com/eightmm/FerrumDock/pull/121) · [Current audit script](../benchmarks/audit_search_policy_rmsd.py) · [Population pilot](workstreams/23-native-ferrumscore-cuda.md)

**Next slice.** Rebase and validate the audit against a live #121 output, then review it as an independent mergeable slice. The short-MC comparison remains a spec until the shared hard-restart controls and paired study in #128/#129 are accepted.

### 128. Hard MC checkpoint restarts

**Draft.** Implements four CPU research arms with a common 16-slot prefix, a whole-batch checkpoint after two thirds, and counted fresh, energy-bank and diverse-bank continuations. It also changes supporting CPU hot paths. [Draft #128](https://github.com/eightmm/FerrumDock/pull/128)

**On main.** #82, #89, #91, #103 and #120 supply counted search, CSA diversity primitives, RMSD pruning and replica controls. The dedicated restart arm group remains draft-only. #119 supplies durable screen-task journal resume for a separate runtime boundary. [MC controller](../crates/fd-optim/src/mc_search.rs) · [CSA bank](../crates/fd-optim/src/csa.rs) · [RMSD pruning #103](https://github.com/eightmm/FerrumDock/pull/103) · [Screen journal #119](https://github.com/eightmm/FerrumDock/pull/119)

**Next slice.** Rebase and review for merge if the owner authorizes the CPU checkpoint study. Verify identical prefixes, parent selection, counted restart work and existing defaults. Review hot-path changes against current-main receipts before using #129 for the paired panel.

### 129. Checkpoint panel and auditor

**Draft.** Adds independent receipt auditing, paired target-bootstrap analysis, a fixed-work launcher and a 24-target development protocol on top of #128. [Draft #129](https://github.com/eightmm/FerrumDock/pull/129)

**On main.** #109/#118 supply the panel and earlier paired studies. #91/#120 supplied related protocol and analysis foundations. The checkpoint-specific runner and auditing hooks remain draft-only. Its smoke and performance receipts cover readiness for the experiment. The full paired scientific run remains open. [Panel runner](../benchmarks/panel_v1/README.md) · [Current analyzer](../benchmarks/search_policy_comparison.py) · [Panel evidence](../benchmarks/results/search_policy_rebh_2026-12-07/RESULTS_SUMMARY.md)

**Next slice.** Rebase and review for merge after #128. Verify the auditor against the accepted runtime, then run the 960 planned fixed-work development attempts and a separately timed serial lane. Freeze any favorable arm before held-out confirmation. Textual application to main leaves the runtime dependency unresolved.

### 132. CPU grid term reuse

**Draft.** Shares radius-dependent radial terms across feature combinations during CPU grid construction and moves profile dispatch outside the node loop. It includes a regression test and draft timing receipts. [Draft #132](https://github.com/eightmm/FerrumDock/pull/132)

**On main.** The earlier grouping change already batches identical radius/pair-feature combinations. The draft's extra sharing and its receipt remain on the draft branch. The reported improvements used #128 on both sides, and the earlier search-baseline timings were mixed. [Current grid code](../crates/fd-scoring/src/grid.rs) · [Earlier grouping commit](https://github.com/eightmm/FerrumDock/commit/c630e88)

**Next slice.** Rebase and run paired current-main grid-only and end-to-end timings on pinned CPUs. Require exact grid parity and repulsion/all-type regression coverage. Consider merge if that independent measurement supports it. This slice can be validated separately from the checkpoint stack.

## Owner decisions

1. Decide whether #98 remains a separate addendum to #90 or its residual exchange and qualification criteria move into #116 before the owner supersedes it.
2. Decide whether to schedule #128/#129 as a paired CPU checkpoint experiment. Review the controller first, then the dependent analysis. Use the result to decide whether #126 or the #127 short-MC study should proceed.
3. Decide whether to prioritize the independent #127 native-bank audit and #132 CPU grid optimization. The former needs live native-output evidence, and the latter needs current-main paired timings.
4. Select the next validation budget across the remaining specs. Search-policy promotion still needs held-out evidence, and FD-013 still needs candidate-specific qualification. [Promotion and release roadmap](../PROJECT.md#acceptance-metrics-and-promotion)
