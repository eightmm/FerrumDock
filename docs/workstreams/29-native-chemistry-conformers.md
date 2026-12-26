# WS29 [P0/P1/P2] — Native Rust chemistry preparation and input conformer generation

> Historical only (2026-12-18): raw preparation has moved outside FerrumDock. The current CLI consumes `fdmol-v1` and PDBQT pairs.

Status: proposed owner-requested implementation contract; documentation-only.
Reviewed main [1b5f07a9](https://github.com/eightmm/FerrumDock/tree/1b5f07a9d125e021b060b33f6565cc2469c2a1ac)
on 2026-12-04. No implementation, dependency adoption or measured speedup claimed.

## Decision

The long-term production path is raw molecular inputs -> validated Rust chemical
state/topology -> Rust conformer generation -> prepared in-memory systems ->
existing CUDA/Rust scoring/search/finalization -> canonical Parquet result dataset
(#54–59). No mandatory RDKit, Meeko, Python process, intermediate PDBQT/fdmol files,
or foreign runtime for qualified native inputs. Retain pinned RDKit/Meeko as an
independent development/reference oracle and explicitly selected legacy preparation
path until native coverage passes. Never silently switch provider, alter chemistry,
or claim feature parity based on a language rewrite. Prepared-input path remains
supported and Python-free. No broad cheminformatics toolkit, external AI scoring
(#45), trained models, parameter fitting or bulk decoy campaign (#40 deferred).

RDKit's computational core is native C++; embedding and minimization may be
expensive irrespective of language. The hypothesis is that in-memory graph/state
reuse, bounded worker pools, removing serialization/subprocess boundaries, caching
and eventual batched optimization improve end-to-end throughput. Compare against
a competent long-lived parallel RDKit/Meeko baseline, not only one subprocess per
ligand. Preserve scientific coverage and quality; speed gained by rejecting
difficult compounds or silently reducing starts is not success.

## Current baseline and ownership

- fd-chem gateway.rs inspects SDF V2000/V3000, PDB/PDBQT, mmCIF/XYZ; this is not
  complete raw molecular preparation. molecule.rs PreparedMolecule wraps raw
  PDBQT atoms, graph, torsion tree and XS assignments; to_kinematics is ligand
  only. typing.rs assigns XS from existing AD types and context. stereo.rs and
  roundtrip.rs provide verification primitives, not full stereo perception.
- tools/prepare_input.py uses pinned RDKit 2026.9.3 and Meeko 0.8.0; optional
  ETKDGv3 for ligand embedding, template-based receptor processing. Reuse this
  as an oracle, don't duplicate its Python functionality in another worker.
- tools/generate_ensemble.py already bundles prepared members and optionally
  generates ligand conformers with ETKDGv3/MMFF94 from verified source SDF.
  Main docs/workstreams/20-double-ensemble-docking.md describes E20-04.
  Automatic receptor conformer generation is not established there.
- fd-core pose/kinematics and fd-optim stratified_init/RMSD/optimizers are
  reusable; acyclic torsion DOFs preserve rigid-fragment geometry and cannot
  generate ring puckers from scratch. Existing docking pair terms
  do not constitute an all-atom bonded force field.
- #30 owns source/prepared/output identity, chemistry policy, cache, streaming
  and recovery infrastructure; #26/#47 traditional profile parity and #28/#48
  term semantics of the retired FerrumScore; #38 initialization selection; #44/#49 ensemble
  execution and common ranking; #22/#46 common runtime; #25/#53 resource and
  worker coordination; #54–59 result schema/export/commit; #31/#51/#52 evidence.
  Implement extensions within these boundaries, not another graph/scheduler/
  journal/optimizer/scoring representation. Rebase actual code on landed
  dependencies and update shared ownership before parallel edits.

## Native input contract

Separate source record, explicit chemical state, immutable topology/atom map,
conformer coordinates and profile-specific parameterization. Prefer existing
fd-chem types with incremental extraction of PDBQT-dependent fields into an
interop adapter. Native in-memory prepared object must pass the same validation
and kinematics as imported fdmol-v1; do not round to fixed-column PDBQT then
reparse. No fake raw PDBQT records. Keep input/prepared/export mapping including
removed/merged/created H, charges, atom order, stereo, chain/residue IDs and
frame. For unavailable fields record unknown and reject profiles requiring
them. Unknown chemical state is not neutral. PDBQT export only if representable;
Parquet schema #55 holds typed topology/conformer without requiring synthetic
template bytes (explicit availability and graph-based export). No result format
fork. Raw input restrictions are explicit; no silent repair, protonation,
tautomer or stereoisomer enumeration, desalting, metal/water removal.

Initial supported domain: ordinary connected drug-like small molecules with
authoritative 3D SDF, common valence, defined chemical state and supported
elements/types; standard protein receptors with complete heavy atoms,
explicit selection/termini/protonation/disulfide policy. Expand SMILES/2D,
ring flexibility and nonstandard chemistry behind tested capability rows.
Macrocycle geometry generation is not proof of ring-closure docking.
RNA/DNA and special chemistry follow existing #30 extensions; not blanket
native support. Explicit H vs united-atom policy and charge transfer are
scorer-specific. Gasteiger/MMFF/formal charges and AD/XS types never
substitute silently. No default state changes for native vs reference.

## Implementation lanes

| Lane | Scope | Gate |
| --- | --- | --- |
| A [P0] | Native ligand 3D SDF graph, aromaticity/valence/stereo, H, charges, AD/XS typing and torsion tree; in-memory prepared boundary | Exact supported graph, mapping and scorer conformance; no fake PDBQT |
| B [P0/P1] | Prepared ligand native 3D conformer sampling, constrained relaxation, intramolecular force-field objective and diversity | Reuse kinematics and optimizer; stage validated Cartesian bonded FF; preserve source conformer |
| C [P1] | SMILES/2D SDF graph to 3D distance geometry/ETKDG-like conformer generation; evaluate sci-form | Matched chemical coverage, independent stereo/energy/geometry and embedding benchmark |
| D [P0/P1] | Standard protein native receptor preparation and residue template validation | Same heavy coordinates/state, explicit unsupported chemistry |
| E [P1] | Fixed-backbone receptor pocket rotamer sampling/packing and ensemble member creation | Verified geometry, fixed atoms, same state, no holo leakage |
| F [P1] | Bounded in-memory preparation, conformer cache, GPU handoff and Parquet lineage | Native/raw/legacy paths share runtime and durable accounting |
| G [P0 release gate / P2] | Cross-tool conformance, performance evidence, staged native promotion, conditional CUDA conformer optimization | Qualified accuracy, coverage, throughput, resource limits; no unconditional GPU promise |

The conformer force-field lane supplies scientifically defined energy/gradient
terms and optional known UFF/MMFF implementations; no model fitting and no
automatic mixing with docking score. Existing nonbonded terms may be shared
only where identical model/exclusions/parameters. For receptor sampling,
rotamer prior is not physical free energy. C/E may use vetted Rust dependencies
or implement small missing primitives; no adoption by assertion. sci-form
(https://github.com/jigonzalez930209/sci-form) advertises Rust embedding/FF,
and dunbrack (https://docs.rs/dunbrack/) offers backbone-dependent rotamer
queries. Both are candidates, not validated dependencies. Pin actual revision,
audit code/data/parameter redistribution licenses, root MSRV 1.100.1, dependency
and build footprint, determinism, failure behavior, independent scientific
tests, and locked offline provisioning; no silent toolchain upgrade. No
mandatory C++/Python binding in final native path. Use small feature set and
existing Rust modules initially; a host-only conformer crate only if a real
boundary justifies it.

## Pipeline policy

Generate conformers once per appropriate chemical-state/input/generator identity,
not for every docking pair or seed. Cache by exact graph, state, mapping,
geometry (when conditioned), policy, seed, generator/parameter version and
profile dependency; receptor sampling additionally depends on pocket/frame and
fixed/mobile atom partition. Use bounded parent-chained cache in #30.
Retain input reference if valid, classify unsupported/failed/no-conformer
separately; generated conformers must pass validation. Distinct protomers/
tautomers are separate tasks not ensemble coordinate members. For 3D input,
keep ordinary single-member behavior until sampling benefits are demonstrated;
explicit ensemble intent and scientific budget remain controllable. Internal
default counts, sampling policies, batching and device selection are versioned
and evidence-gated (#50), not a forest of user performance flags. Never reduce
scientific budget because queue pressure or GPU count changes.

CPU performs graph and template perception, H/charge assignment and initial
embedding. Reuse bounded host worker pool and immutable prepared buffers,
stream ready tasks without full-library materialization, respect CPU budgets
and avoid nested threading oversubscription. GPU optimization of conformer
Cartesian minimization/filtering is conditional after measured bottleneck and
independent FP64 oracle/finite differences; no requirement to implement
chemistry graph algorithms in CUDA. Existing pose chart is not Cartesian.
No cross-thread device handles, fallback without explicit request, or second
scheduler. Store generated conformer, generator/seed/config/force-field
identity, energy/validity, selection and actual attempt effort in common
result lineage (#55/#58); preserve actual receptor/ligand member used.

## Acceptance and cutover

Use pinned RDKit/Meeko reference and supported fixture corpus, with hard
chemistry invariants and independently checked geometry, term-by-term FF/
score/gradient tests and charge tolerances defined before evaluation.
Compare generator coverage/diversity, valid conformer yield and best aligned
symmetry-aware RMSD to independent reference (no reference coordinates during
generation), downstream top-k receptor-frame RMSD and validity at matched
total search/generation work and matched end-to-end wall. Report unsupported/
failed cases and all denominators, per-chemistry strata, cold/warm cache,
CPU counts, throughput, latency, memory, transfer/write times and GPU idle.
Evaluate 1/2/4 GPUs only on assigned actual hardware; no job submission
authorized by this document. No default native promotion until relevant
profile/state/format rows pass hard gates and reviewed performance/coverage
tradeoff; retain explicit reference path for unqualified inputs, not silent
fallback. No dependency or implementation test is executed by this PR.

## Implementation PR index

These independent documentation branches are based on main 1b5f07a9;
implement on landed dependencies, not as competing runtime/chemistry code.

| PR | Workstream | Dependency |
| --- | --- | --- |
| [#61 WS29-A](https://github.com/eightmm/FerrumDock/pull/61) | Native ligand preparation | #30, #26/#47/#48, #22, #55 |
| [#62 WS29-B](https://github.com/eightmm/FerrumDock/pull/62) | Ligand 3D sampling and isolated FF | Prepared graph first, A for raw path; #38/#44 |
| [#63 WS29-C](https://github.com/eightmm/FerrumDock/pull/63) | SMILES/2D embedding | A/B |
| [#64 WS29-D](https://github.com/eightmm/FerrumDock/pull/64) | Native receptor preparation | #30 and shared A graph/state |
| [#65 WS29-E](https://github.com/eightmm/FerrumDock/pull/65) | Receptor rotamer packing | Verified prepared receptor, D for raw path; #44 |
| [#66 WS29-F](https://github.com/eightmm/FerrumDock/pull/66) | Pipeline/cache/Parquet integration | Qualified providers, #22/#25/#30/#53/#55/#58 |
| [#67 WS29-G](https://github.com/eightmm/FerrumDock/pull/67) | Conformance, promotion and conditional GPU | A–F, #31/#50/#51/#52 |

Start A, D graph preparation and B torsion baseline in coordinated parallel
lanes. B FF and C embedding are distinct from initial torsion sampling;
E can first use prepared standard protein. F incrementally integrates
qualified providers; G qualifies each capability without requiring
unmeasured GPU generation or all chemistry coverage at once.
All seven child PRs are Draft specifications, not completed code.
