# Primary references and evidence boundaries

Checked for the initial design on 2026-12-01. Pin source commits, releases, and paper versions in actual experiment manifests; repository default branches can change.

These sources document scoring provenance and motivate comparisons. FerrumDock's
performance, compatibility and algorithmic novelty require separate evidence.

## R1 — GNINA

- Official source: [gnina/gnina](https://github.com/gnina/gnina).
- Inspected revision: [`0002d8b59bbc62aa1d1ff165cacc79e76b0d4452`](https://github.com/gnina/gnina/tree/0002d8b59bbc62aa1d1ff165cacc79e76b0d4452), especially [`gninasrc/main/main.cpp`](https://github.com/gnina/gnina/blob/0002d8b59bbc62aa1d1ff165cacc79e76b0d4452/gninasrc/main/main.cpp) and [`parallel_mc.cpp`](https://github.com/gnina/gnina/blob/0002d8b59bbc62aa1d1ff165cacc79e76b0d4452/gninasrc/lib/parallel_mc.cpp).
- Relevant use: baseline empirical docking with CNN scoring disabled; implementation details for scoring, local optimization, and search.
- Boundary: GPU CNN execution is not evidence that the empirical search loop is fully GPU resident. Any comparison must state the GNINA revision, scoring mode, CPU threads, and preparation.

## R2 — Vina-GPU 2.1

- Official source: [DeltaGroupNJUPT/Vina-GPU-2.1](https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1).
- Publication: *Vina-GPU 2.1: Towards Further Optimizing Docking Speed and Precision of AutoDock Vina and Its Derivatives*, [PubMed 39320991](https://pubmed.ncbi.nlm.nih.gov/39320991/).
- Relevant use: GPU docking and improvements involving local optimization and surrounding computation.
- Boundary: reported whole-program speedups include more than a change from BFGS to L-BFGS. Do not transfer those ratios to FerrumDock or attribute them to one component without an ablation.

## R3 — RILC-BFGS methodological source

- Authors' preprint: [bioRxiv 10.1101/2023.11.04.565429, version 1](https://www.biorxiv.org/content/10.1101/2023.11.04.565429v1.full).
- Relevant use: limited-memory recursion, cautious updates, line-search conditions, and early-stopping details discussed with Vina-GPU development.
- Boundary: pin the exact paper/code version when reproducing the method. A similarly named L-BFGS implementation is not automatically a faithful RILC-BFGS reproduction.

## R4 — AutoDock-GPU

- Official source: [ccsb-scripps/AutoDock-GPU](https://github.com/ccsb-scripps/AutoDock-GPU).
- Publication: *Accelerating AutoDock4 with GPUs and Gradient-Based Local Search*, [PMC8063785](https://pmc.ncbi.nlm.nih.gov/articles/PMC8063785/), [DOI 10.1021/acs.jctc.0c01006](https://doi.org/10.1021/acs.jctc.0c01006).
- Relevant use: GPU docking implementation and comparison of local-search methods including ADADELTA.
- Boundary: its search and energy model differ from a Vina-family implementation; transferability must be measured.

## R5 — Curved line search

- *Enhanced Line Search Improves Robustness and Efficiency of Pose Sampling in Protein–Ligand Docking*: [DOI 10.1021/acs.jctc.6c01110](https://doi.org/10.1021/acs.jctc.6c01110).
- Authors' code: [leotaku/VinaCLS](https://github.com/leotaku/VinaCLS).
- Relevant use: investigating line-search behavior in docking independently from an optimizer's stored matrix/history.
- Boundary: a CUDA implementation, pairing with FerrumDock's L-BFGS, and parallel evaluation strategy are future hypotheses. The paper does not establish the performance of that proposed combination.

## R6 — Molecular preconditioning

- *Preconditioners for the geometry optimisation and saddle point search of molecular systems*: [Scientific Reports, DOI 10.1038/s41598-018-32105-x](https://doi.org/10.1038/s41598-018-32105-x).
- Relevant use: background on preconditioning in molecular optimization.
- Boundary: this is not evidence that the proposed `J^T J` docking metric, mixed-coordinate scaling, or a FerrumDock CUDA implementation will be effective. It is not a FIRE validation reference.

## R7 — Uni-Dock

- Official source: [dptech-corp/Uni-Dock](https://github.com/dptech-corp/Uni-Dock).
- Inspected README at revision [`ebde3b4a22c8b2c7b26e523cc15109aab815be21`](https://github.com/dptech-corp/Uni-Dock/blob/ebde3b4a22c8b2c7b26e523cc15109aab815be21/unidock/README.md), including `paired_batch` mode for simultaneous independent receptor–ligand pairs.
- Relevant use: GPU empirical docking comparator, especially batched ligand screening.
- Boundary: compare pinned implementations under disclosed preparation, search settings, hardware, and quality. A throughput result on one receptor does not establish behavior across heterogeneous receptors. Paired batching must be considered when comparing the latter workload.

## R8 — AutoDock Vina pair terms

- Official source: [forlilab/AutoDock-Vina](https://github.com/forlilab/AutoDock-Vina).
- Inspected revision [`bb64e5e26b520569a86360d69248069b5e665b3f`](https://github.com/forlilab/AutoDock-Vina/tree/bb64e5e26b520569a86360d69248069b5e665b3f), with [pair potentials](https://github.com/forlilab/AutoDock-Vina/blob/bb64e5e26b520569a86360d69248069b5e665b3f/src/lib/potentials.h) and [default weights](https://github.com/forlilab/AutoDock-Vina/blob/bb64e5e26b520569a86360d69248069b5e665b3f/src/lib/vina.h).
- Chemistry and score definitions at the same revision: [atom constants](https://github.com/forlilab/AutoDock-Vina/blob/bb64e5e26b520569a86360d69248069b5e665b3f/src/lib/atom_constants.h), [typing and interaction lists](https://github.com/forlilab/AutoDock-Vina/blob/bb64e5e26b520569a86360d69248069b5e665b3f/src/lib/model.cpp), [PDBQT parsing](https://github.com/forlilab/AutoDock-Vina/blob/bb64e5e26b520569a86360d69248069b5e665b3f/src/lib/parse_pdbqt.cpp), [conformational correction](https://github.com/forlilab/AutoDock-Vina/blob/bb64e5e26b520569a86360d69248069b5e665b3f/src/lib/conf_independent.cpp), and [score/reporting call paths](https://github.com/forlilab/AutoDock-Vina/blob/bb64e5e26b520569a86360d69248069b5e665b3f/src/lib/vina.cpp).
- Relevant use: mathematical definitions and weights for the bootstrap's independently written pair-term reference.
- Boundary: pair-term agreement does not establish full molecular scoring, preparation, intramolecular terms, grid behavior, or docking compatibility.

## R9 — Meeko preparation and export

- Official [ligand preparation options](https://meeko.readthedocs.io/en/develop/lig_cli_options.html), [export guidance](https://meeko.readthedocs.io/en/develop/export_usage.html), and [advanced preparation details](https://apidocmeeko.readthedocs.io/en/latest/lig_prep_advanced.html).
- Relevant use: explicit preparation/charge/hydrogen policies and SMILES/index metadata for recovering chemically meaningful SDF output from PDBQT.
- Boundary: FerrumDock does not currently invoke Meeko or implement its chemistry preparation. Pin a Meeko release and exact options in future preparation manifests; development documentation can change.

## R10 — AD4 and Vinardo scoring

- Huey, Morris, Olson and Goodsell (2007) describe the AutoDock4 force field
  and its charge-based desolvation model used as a reference for the CPU AD4
  pair evaluator. The pinned Vina atom constants in R8 also provide a
  reference for AD4 atom parameters.
  [Force field paper](https://doi.org/10.1002/jcc.20634) · [AD4 evaluator](../crates/fd-scoring/src/ad4.rs)
- Quiroga and Villarreal (2016) describe the Vinardo pair terms and scoring
  parameterization. The implementation takes its constants from the pinned
  Vina revision in R8. Verification against the paper's numerical tables
  remains open.
  [Vinardo paper](https://doi.org/10.1371/journal.pone.0155183) · [Profile definitions](../crates/fd-scoring/src/profiles.rs)

## R11 — van der Waals radii and UFF

- Bondi (1964) and Mantina et al. (2009) publish van der Waals radii relevant to
  the element-radius conventions used by the custom scorer and FerrumScore.
  The local custom scorer identifies its values as RDKit/Bondi-style.
  FerrumScore records the specific radius table pinned by EFF-FF.
  [Bondi](https://doi.org/10.1021/j100785a001) · [Mantina et al.](https://doi.org/10.1021/jp8111556) · [Custom scorer](../crates/fd-scoring/src/custom.rs) · [FerrumScore provenance](ferrumscore-effdock.md#pinned-source)
- Rappe et al. (1992) describe the Universal Force Field behind the UFF-style
  Lennard-Jones term in FerrumScore. The local profile uses the pinned EFF-FF
  parameterization and documents its soft-core and switching choices.
  [UFF paper](https://doi.org/10.1021/ja00051a040) · [FerrumScore S0](ferrumscore-effdock.md#s0-cpu-direct-score-complex-route)

## Licensing and attribution

FerrumDock-owned code is Apache-2.0. Review the exact upstream revision and
record provenance before importing source or parameter assets. Verify the
redistribution terms and applicable notices for dependencies, prepared
structure datasets and model weights separately.
[License](../LICENSE) · [Decision record](open-decisions.md#d-015--q-019-resolution)
