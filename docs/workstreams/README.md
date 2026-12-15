# Workstream design contracts

These documents are design contracts, not implementation or validation claims. Older WS01–WS19 drafts may predate later owner scope recorded in [WS01](01-integration-stability.md). Priority labels and dates come from the source PR titles and creation dates.

| Workstream | Title | Priority | Source PR | Status |
| --- | --- | --- | --- | --- |
| WS01 | [Integration stabilization, CI recovery and workstream coordination](01-integration-stability.md) | P0 | [#20](https://github.com/eightmm/FerrumDock/pull/20) | draft specification (from PR #20, 2026-12-02) |
| WS02 | [Close CR-08 CUDA Rust numerical and trajectory parity gates](02-cuda-rust-parity.md) | P0 | [#21](https://github.com/eightmm/FerrumDock/pull/21) | draft specification (from PR #21, 2026-12-02) |
| WS03 | [Unify typed docking runtime across CLI, screening and research API](03-common-docking-runtime.md) | P0 | [#22](https://github.com/eightmm/FerrumDock/pull/22) | draft specification (from PR #22, 2026-12-02) |
| WS04 | [Integrate MC, CSA and LGA with correct search accounting and symmetry](04-search-integration.md) | P0 | [#23](https://github.com/eightmm/FerrumDock/pull/23) | draft specification (from PR #23, 2026-12-02) |
| WS05 | [Complete resident MC archive and true mixed-ligand GPU execution](05-resident-heterogeneous-gpu.md) | P0 | [#24](https://github.com/eightmm/FerrumDock/pull/24) | draft specification (from PR #24, 2026-12-02) |
| WS06 | [Connect measured GPU resources, asynchronous transfers and multi-device scheduling](06-high-throughput-runtime.md) | P1 | [#25](https://github.com/eightmm/FerrumDock/pull/25) | draft specification (from PR #25, 2026-12-02) |
| WS07 | [Complete traditional Vina/Vinardo and AD4 molecular scoring parity](07-traditional-scoring.md) | P1 | [#26](https://github.com/eightmm/FerrumDock/pull/26) | draft specification (from PR #26, 2026-12-02) |
| WS08 | [Accelerate scoring hot paths without changing the classical objective](08-scoring-acceleration.md) | P1 | [#27](https://github.com/eightmm/FerrumDock/pull/27) | draft specification (from PR #27, 2026-12-02) |
| WS09 | [Develop FerrumScore using EFF-Dock physical and PLIP-inspired interactions](09-ferrumscore-interactions.md) | Retired | [#28](https://github.com/eightmm/FerrumDock/pull/28) | historical archive, retired 2026-12-14 (from PR #28, 2026-12-02) |
| WS10 | [Refine L-BFGS, molecular geometry scaling and line search with bounded experiments](10-optimizer-refinement.md) | P1 | [#29](https://github.com/eightmm/FerrumDock/pull/29) | draft specification (from PR #29, 2026-12-02) |
| WS11 | [Connect chemistry preparation, streaming, recovery and research workflows](11-chemistry-research-workflows.md) | P2 | [#30](https://github.com/eightmm/FerrumDock/pull/30) | draft specification (from PR #30, 2026-12-02) |
| WS12 | [Build representative scientific benchmark and reproducible supported release](12-scientific-validation-release.md) | P2 | [#31](https://github.com/eightmm/FerrumDock/pull/31) | draft specification (from PR #31, 2026-12-02) |
| WS13 | [Share immutable multi-seed preparation and add comparable ensemble pose selection](13-multiseed-ensemble.md) | P0 | [#32](https://github.com/eightmm/FerrumDock/pull/32) | draft specification (from PR #32, 2026-12-02) |
| WS14 | [Optimize rigid-fragment kinematics and torsion gradient projection](14-fragment-tree-kinematics.md) | P1 | [#33](https://github.com/eightmm/FerrumDock/pull/33) | draft specification (from PR #33, 2026-12-02) |
| WS15 | [Make candidate retention and symmetry clustering scalable and semantically explicit](15-candidate-archive-scalability.md) | P1 | [#34](https://github.com/eightmm/FerrumDock/pull/34) | draft specification (from PR #34, 2026-12-02) |
| WS16 | [Optimize the CPU evaluator with validated prepared state and reusable workspaces](16-cpu-evaluator-fast-path.md) | P1 | [#35](https://github.com/eightmm/FerrumDock/pull/35) | draft specification (from PR #35, 2026-12-02) |
| WS17 | [Make final refinement, pose validity and post-refinement ranking explicit](17-pose-finalization-validation.md) | P0 | [#36](https://github.com/eightmm/FerrumDock/pull/36) | draft specification (from PR #36, 2026-12-02) |
| WS18 | [Support explicit pocket definitions and optional interaction/distance restraints](18-explicit-docking-restraints.md) | P2 | [#37](https://github.com/eightmm/FerrumDock/pull/37) | draft specification (from PR #37, 2026-12-02) |
| WS19 | [Evaluate better initialization and bounded staged search without expanding the algorithm matrix](19-sampling-budget-policies.md) | P1 | [#38](https://github.com/eightmm/FerrumDock/pull/38) | draft specification (from PR #38, 2026-12-02) |
| WS20 | [GPU-native double ensemble docking](20-double-ensemble-docking.md) | P1 | [#44](https://github.com/eightmm/FerrumDock/pull/44) | on main, see document |
| WS21 | [Native CUDA operation closure](21-native-cuda-operations.md) | P0 | [#46](https://github.com/eightmm/FerrumDock/pull/46) | on main, see document |
| WS22 | [AD4 end-to-end CUDA support](22-native-ad4-cuda.md) | P1 | [#47](https://github.com/eightmm/FerrumDock/pull/47) | on main, see document |
| WS23 | [FerrumScore native CUDA closure (EFF-derived fixed parameters)](23-native-ferrumscore-cuda.md) | Retired | [#48](https://github.com/eightmm/FerrumDock/pull/48) | historical archive, retired 2026-12-14 |
| WS24 | [Native CUDA population search and end-to-end batching](24-native-population-search-and-ensemble.md) | P0 | [#49](https://github.com/eightmm/FerrumDock/pull/49) | draft specification (from PR #49, 2026-12-04) |
| WS25 | [Versioned execution presets and evidence-gated policy selection](25-execution-presets.md) | P1 | [#50](https://github.com/eightmm/FerrumDock/pull/50) | draft specification (from PR #50, 2026-12-04) |
| WS26 | [Cross-operation scientific conformance and fail-closed CUDA qualification](26-native-conformance-gates.md) | P0 | [#51](https://github.com/eightmm/FerrumDock/pull/51) | on main, see document |
| WS27 | [Four-GPU screening deployment, recovery and sustained qualification](27-operational-qualification.md) | P1 | [#52](https://github.com/eightmm/FerrumDock/pull/52) | on main, see document |
| WS28 | [Canonical Parquet result dataset and explicit molecular export](28-canonical-parquet-results.md) | P0/P1 | [#54](https://github.com/eightmm/FerrumDock/pull/54) | draft specification (from PR #54, 2026-12-04) |
| WS28-A | [Result schema and scientific identity](28a-result-schema-contract.md) | P0 | [#55](https://github.com/eightmm/FerrumDock/pull/55) | draft specification (from PR #55, 2026-12-04) |
| WS28-B | [Native Parquet storage and reader](28b-parquet-storage-validation.md) | P0 | [#56](https://github.com/eightmm/FerrumDock/pull/56) | draft specification (from PR #56, 2026-12-04) |
| WS28-C | [Explicit export and interoperable reading](28c-result-export-interoperability.md) | P0 | [#57](https://github.com/eightmm/FerrumDock/pull/57) | draft specification (from PR #57, 2026-12-04) |
| WS28-D | [Result sink, recovery and multi-device/Slurm merge](28d-result-runtime-recovery.md) | P1 | [#58](https://github.com/eightmm/FerrumDock/pull/58) | draft specification (from PR #58, 2026-12-04) |
| WS28-E | [Conformance, migration and default cutover](28e-result-qualification-cutover.md) | P0 release gate | [#59](https://github.com/eightmm/FerrumDock/pull/59) | draft specification (from PR #59, 2026-12-04) |
| WS29 | [Native Rust chemistry preparation and input conformer generation](29-native-chemistry-conformers.md) | P0/P1 | [#60](https://github.com/eightmm/FerrumDock/pull/60) | draft specification (from PR #60, 2026-12-04) |
| WS29-A | [Native ligand chemistry and in-memory preparation](29a-native-ligand-preparation.md) | P0 | [#61](https://github.com/eightmm/FerrumDock/pull/61) | draft specification (from PR #61, 2026-12-04) |
| WS29-B | [3D conformer sampling and molecular geometry force field](29b-native-ligand-conformers.md) | P0/P1 | [#62](https://github.com/eightmm/FerrumDock/pull/62) | draft specification (from PR #62, 2026-12-04) |
| WS29-C | [Native SMILES/2D graph embedding](29c-native-distance-geometry.md) | P1 | [#63](https://github.com/eightmm/FerrumDock/pull/63) | draft specification (from PR #63, 2026-12-04) |
| WS29-D | [Native receptor preparation](29d-native-receptor-preparation.md) | P0/P1 | [#64](https://github.com/eightmm/FerrumDock/pull/64) | draft specification (from PR #64, 2026-12-04) |
| WS29-E | [Receptor pocket conformer generation](29e-native-receptor-rotamers.md) | P1 | [#65](https://github.com/eightmm/FerrumDock/pull/65) | draft specification (from PR #65, 2026-12-04) |
| WS29-F | [Integrated native preparation and conformer cache](29f-native-preparation-pipeline.md) | P1 | [#66](https://github.com/eightmm/FerrumDock/pull/66) | draft specification (from PR #66, 2026-12-04) |
| WS29-G | [Qualification and conditional device acceleration](29g-native-preparation-qualification.md) | P0 gate/P2 | [#67](https://github.com/eightmm/FerrumDock/pull/67) | draft specification (from PR #67, 2026-12-04) |
| WS30 | [Portable single-binary deployment and hardware-adaptive execution](30-portable-deployment.md) | P0/P1 | [#68](https://github.com/eightmm/FerrumDock/pull/68) | draft specification (from PR #68, 2026-12-04) |
| WS30-A | [NVIDIA capabilities and portable dispatch](30a-nvidia-capability-dispatch.md) | P0 | [#69](https://github.com/eightmm/FerrumDock/pull/69) | draft specification (from PR #69, 2026-12-04) |
| WS30-B | [Portable PTX artifact policy](30b-portable-ptx-artifacts.md) | P1 | [#70](https://github.com/eightmm/FerrumDock/pull/70) | draft specification (from PR #70, 2026-12-04) |
| WS30-C | [CPU independence and doctor](30c-cpu-independent-doctor.md) | P0 | [#71](https://github.com/eightmm/FerrumDock/pull/71) | draft specification (from PR #71, 2026-12-04) |
| WS30-D | [Single Linux binary and dependency/installation gate](30d-single-binary-release.md) | P1 | [#72](https://github.com/eightmm/FerrumDock/pull/72) | draft specification (from PR #72, 2026-12-04) |
| WS30-E | [NVIDIA cross-generation conformance](30e-nvidia-qualification-matrix.md) | P0 release gate | [#73](https://github.com/eightmm/FerrumDock/pull/73) | draft specification (from PR #73, 2026-12-04) |
| RFC | [FerrumScore: data-driven empirical parameter calibration](../ferrumscore-calibration.md) | Retired | [#40](https://github.com/eightmm/FerrumDock/pull/40) | historical archive, retired 2026-12-14 (from PR #40, 2026-12-03) |
