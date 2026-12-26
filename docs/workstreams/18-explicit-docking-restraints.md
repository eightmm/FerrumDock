# WS18 [P2] — Support explicit pocket definitions and optional interaction/distance restraints

## Implemented subset and comparison (2026-12-18)

FerrumDock already supports prepared serial/point restraints during CPU search.
[Final distance windows](../cli-and-artifacts.md#final-distance-windows) add
optional all-window acceptance after unrestrained direct minimization. The
behavioral reference is [AnchorDock 0.6.2, `629a5eb8`](https://github.com/eightmm/anchor-dock/blob/629a5eb8edcb116b9ba683d20b8603b0e5a23069/src/anchor_dock/interaction/pipeline.py#L820-L831)
([MIT](https://github.com/eightmm/anchor-dock/blob/629a5eb8edcb116b9ba683d20b8603b0e5a23069/LICENSE)).
This is an independent Rust implementation; no Python code, parameter data,
dependencies or example structures were imported. The two engines do not
have identical search protocols.

| AnchorDock feature | FerrumDock decision |
| --- | --- |
| Interaction-guided search | Reuse existing summed search penalties, explicit FP64 interval endpoints and ordinary box search. No SMARTS, inferred sites, shell placement or averaged guidance. Next: bounded placement from explicit mapped sites, with charged attempts and controlled comparisons. |
| Reference-guided MCS | Start with explicit correspondences and known poses before automatic matching. Require graph/stereo checks, symmetry accounting, mapping provenance and a common scoring reference. Do not conflate alignment with constrained conformer generation. |
| Covalent docking | Defer until product-state typing, reaction topology, bonded exclusions and adduct fixtures have a separate contract. A distance window does not form a bond. |
| Independent scorer refinement | Reuse native scoring/minimization and separate reports. Do not import Torch, plugin execution, AMBER topology handling or a second batch scheduler. |

## Historical proposal

Status: additional Draft implementation plan; source inspected at [25590a9f](https://github.com/eightmm/FerrumDock/commit/25590a9faa5858d3f561ef82378cc9f2d2670e45), 2026-12-02. Existing #20–31 remain active. Dependencies: #22 resolved request/capabilities, #23 search/ledger, #26 score/reporting, #28 feature topology, #30 canonical maps, WS17 finalization.

## Existing state
dock.rs requires --box-json or --center + --size; MolecularSystem::evaluate_with currently sets constraint_penalty=0.0 (molecular.rs 383). reporting.rs already separates box and constraint penalties from the Vina-form reported score. Thus there is a useful objective/reporting boundary, but no validated general molecular restraint contract at this revision. Do not alter upstream Vina/Vinardo/AD4 default terms or introduce an AI pocket detector. Follow-up feature, not initial release requirement.

## Staged implementation
1. Pocket input: explicit box baseline. Optional deterministic box derivation from user-provided coordinates, selected receptor residue/atom IDs or supplied pocket/anchor reference, declared padding and receptor frame, explicit cap on grid dimensions/volume, exact source IDs/digest. No hidden native ligand coordinates, automatic target prediction or ambiguous residue matching. Confirm coordinate units and chain/insertion/altloc identity; incompatible input fails early. Record if benchmark holo box uses reference coordinates.
2. Minimal restraint representation in resolved request (one versioned config, names illustrative): ligand stable atom/group ID, receptor stable atom/site ID or explicit position in frame, target distance interval [lo,hi], weight and units, optional final hard tolerance. Resolve once against verified graph/mapping, reject unknown/duplicate/incompatible IDs, nonfinite parameters or unsupported geometry; distinguish generated/merged H. Initial supported term smooth flat-bottom distance/position penalty, e.g. k/2*max(0,r-hi)^2 + k/2*max(0,lo-r)^2 (well-defined singularity/gradient convention). No automatic inference from residue labels. For position restraint use coordinate distance with validated target; for group centroid differentiate all participating atoms with declared weights.
3. Optional anchor/placement seeds derived from same declared receptor/ligand sites, preserving SE(3)+torsions, sample multiple compatible orientations without imposing hidden pose. Score/optimize all starts under same constraint objective, charge attempts/work and label seeded mode. Initially rigid/flexible ordinary ligand only; no covalent bonding, macrocycle closure, flexible receptor or learned constraint. Directional/contact restraints only after basic distance/position contract and validated feature geometry (#28); validate derivative through neighboring atoms.
4. Separate constraint penalty and violation/status from traditional reported score; search objective includes penalty only when requested. Profile-specific scale and numerical modes; optional hard constraint applies at final eligibility, not silently by changing reported affinity. Specify whether refinement uses constraints (requested constrained docking must be consistent) and all energy/gradient/acceptance rules. Score-only diagnostics report both. AD4/custom support only if explicitly implemented; no fallback to another scorer.
5. CPU FP64 reference first, integrate common evaluate/optimize path and finalization; only add CUDA Rust term after validated gradients and compatible backend capability. Reuse #27/#28 radial/feature kernels where correct; no custom atom-type notation. Cache objective/constraint identity separately from receptor grid if constraints evaluated directly; invalidate appropriate results/workspaces/checkpoints with exact config and map.

## Acceptance
- Unconstrained defaults bit-equivalent or within existing tolerance, zero constraint penalty and existing report semantics. Known analytic distance/position tests and finite differences, interval boundaries, singular/zero distance, group membership and ID/permutation, rotation/translation/torsion projection; hard violations and missing references explicitly rejected.
- Deterministic box derivation and seed identities, no source-frame mismatch, hidden native ligand leakage or excess box allocation. Exact configured work budget, no fabricated poses if conflicting restraints; report valid/violated counts and penalty, no claim of binding energy.
- Prepared fixtures and synthetic known anchor cases; compare baseline and optional constrained mode on declared benchmark of actual external restraint information, not native-derived guidance unless labeled oracle. GPU capability only after actual same-input CPU/device comparison. No performance/accuracy claim or default change.
- Files: fd-core/fd-scoring molecular objective and reporting, fd-cli common config/manifest after #22, fd-chem verified map #30, finalization WS17 and initialization WS19. Keep scientific constraint semantics separate from Vina/AD4 implementation.

This proposal adds a specific remaining optimization/integration contract, not duplicate implementation of existing modules. Recheck main before coding; no code, tests, GPU execution, default change or merge in this PR. Shared ownership follows #20.
