# Primary references and evidence boundaries

Checked for the initial design on 2026-12-01. Pin source commits, releases, and paper versions in actual experiment manifests; repository default branches can change.

These sources motivate comparisons. They do not validate FerrumDock's performance, compatibility, or algorithmic novelty.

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

## Licensing and attribution

No upstream implementation is imported by these references. Before copying or linking code, inspect the license at the exact selected revision and record provenance. Review dependencies, prepared structure datasets, and model weights separately. A project's language or a reference to an algorithm does not settle redistribution rights.

The initial repository does not choose a new project license on the owner's behalf. Until the owner makes that decision, do not describe FerrumDock as having an adopted permissive license or assume that public visibility grants a particular reuse license.
