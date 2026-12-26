# WS11 [P2] — Connect chemistry preparation, streaming, recovery and research workflows

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: L01–L11 / M01–M10 / N01–N09. Dependencies: 01; 03 shared runtime, 04 ledger/metric, 06 actual resource/event scheduling, 07 traditional chemistry and 09 custom features coordinated early; 12 evidence.

> Historical plan. Native preparation and the standalone intake, disk cache,
> checkpoint, telemetry, scheduler and decoy prototypes were retired. See the
> [current scope](../implementation-backlog.md#prototype-retirement-2026-12-18).

## Code inventory at the original baseline

fd-chem has fdmol-v1/PDBQT import, gateway inspection, prep_adapter, stereo and roundtrip verification. tools/prepare_input.py uses pinned RDKit 2026.9.3/Meeko 0.8.0 for selected PDB and SDF/SMILES, but standalone CLI differs from external adapter protocol; actual pinned live preparation coverage remains open. SDF writer preserves formal charges/isotopes and retained serial map; complete source/H/stereo round trip remains unproven. mmCIF/XYZ inspection is not preparation. screen.rs loads a bounded complete JSON manifest (64 MiB/1M task cap); screen_intake.rs has JSONL/multi-record SDF preflight and backpressure primitives, not runtime wiring. fd-optim/src/cache.rs, checkpoint.rs, telemetry.rs, slurm_shard.rs and decoy_dataset.rs exist; checkpoint.rs explicitly serializes state but does not restore a search. research_api.rs has CPU-only typed docking and rejects CUDA. Do not recreate these modules. Implement three independently reviewable sublanes under WS11 (chemistry first where needed by 04/07/09; streaming and research consumers after 03/06).

## L — Chemistry and preparation

| Task | Increment |
| --- | --- |
| L01 | Run exact pinned RDKit/Meeko preparation in isolated environment and independently validate real ligand/receptor fixtures; lock versions and dependencies, record all errors, no auto-install by adapter. |
| L02 | Adapt standalone preparation helper to current validated prepare-input subprocess contract, sharing one implementation with fixture generation; preserve file-backed stdio, timeout, descriptor containment, no-clobber publication and checksums. No shell or network by default. |
| L03 | Opt-in raw dock workflow using preparation -> validated PreparedTask; expose explicit role/format/chemical policy, selected record/chain/box, errors. Prepared-only core remains Python-free/offline. Do not treat raw files as valid prepared graphs without validation. |
| L04 | Authoritative source/backend/prepared/output atom IDs including generated/merged hydrogens, charge transfer, retained parents, isotope, coordinate frame and explicit removed atoms. Mapping by identity/validated bijection, not ambiguous coordinate nearest neighbor. |
| L05 | Extend versioned prepared metadata compatibly for tetrahedral/E-Z and graph/H/protonation provenance using existing stereo.rs; unknown remains unknown. Migrate schema only when required; old fdmol-v1 fixtures still load with explicit limitations. |
| L06 | Wire roundtrip.rs into actual prepare/write workflow plus independent RDKit validation of SDF/PDBQT/SDF, all retained/source mapping, bond order/aromaticity, charge/isotope, declared stereo and coordinate tolerance. Report legitimate H transformations separately, never invent missing stereo. |
| L07 | Versioned custom chemical-feature export (WS09): atomic number/graph, donor/acceptor/hydrophobe, ring and fused membership, local directional neighbors, charge-group weights/IDs, halogen parent; optional explicit H/partial charge as required. Validate rules/version/hash, map to canonical atoms; fail on unknown required facts. Traditional AD/XS path preserved exactly for WS07. |
| L08 | Receptor state policy: select model/altloc/chain explicitly, template and disulfide validation, termini, gaps, missing atoms and nonstandard residues. Reject ambiguous chemistry or require explicit preparation/repair option with provenance. No silent HETATM removal. |
| L09 | Ligand state options: supplied SDF/SMILES state default, explicit protonation/tautomer enumeration only under named policy; ETKDG seed, conformer ID and exact map. Distinct states are distinct tasks/results. |
| L10 | Special chemistry only for validated profiles: cofactor, metal, structural water; do not reinterpret unsupported cofactor as free ion, invent water or use unsupported coordination. Required by special WS09 terms only, not ordinary release. |
| L11 | Widen format matrix incrementally: mmCIF actual receptor preparation and V3000 output/read where needed; MOL2 optional; XYZ without graph remains inspection-only or explicit element-only score, not flexible docking. |

Files: fd-chem/src/{gateway,molecule,manifest,prep_adapter,stereo,roundtrip,typing}.rs, tools/prepare_input.py and shared fixtures, fd-cli/src/{prepare_input,writer}.rs; common request integration after WS03. WS11 owns prepared schema/feature export, WS07 owns traditional scorer-specific typing oracle, WS09 owns feature semantics and energy. Keep these boundaries explicit.

## M — Streaming, cache, restart and telemetry

| Task | Increment |
| --- | --- |
| M01 | Wire existing JsonlTasks/BoundedIntake to screen using validated preflight/digest or explicitly declared single-pass mode; enforce line/record/byte/ID limits, duplicate case-insensitive output IDs, source change checks and tail flush. Preserve current JSON manifest support. |
| M02 | Wire SdfRecords to bounded per-record preparation with stable ligand/record IDs; do not load full library into memory; report malformed record policy and every attempted record. |
| M03 | Long-lived bounded preparation worker pool: framed/versioned request/response, task/attempt IDs, exact per-request state reset, timeout/kill/drain, bounded files/stdio/bytes and cache validation; preserve optional Python-free prepared path. Coordinate actual concurrency with WS06, no second scheduler. |
| M04 | Use existing DiskCache/CacheKeyBuilder for raw->prepared->typed/grid artifacts with parent-chained hashes incl source, graph/charge/stereo/features, prep tool/options, profile/parameters/box/spacing, numerical mode and artifact version. Atomic publish, validated read, corruption distinguished from miss, byte/eviction policy and concurrent writer isolation. Never persist raw VRAM/context handles. |
| M05 | Add append/checkpointed task completion journal and terminal artifact digest verification keyed by run/task/attempt identity. Crash-safe no-clobber publication and exact row reconciliation; terminal success only after validated artifacts commit. |
| M06 | Task-level resume first: skip only verified complete artifacts for exact matching effective request; explicitly retry failed/incomplete under attempt policy; never overwrite/reuse stale or incompatible run. Rebuild grid/workspace safely. |
| M07 | Real search checkpoint restore only after exporting all logical RNG, chain/bank/population, current/best/archive, iteration/step and ledger state; existing container is not sufficient. Define exact or tolerance reproducibility (quaternion decode may renormalize), schema/strategy/backend/artifact compatibility; WS05 owns resident snapshot at safe chunk. |
| M08 | SIGINT/SIGTERM -> safe cancellation token, drain outstanding GPU events, writer/producer and adapter subprocesses, publish terminal/partial journal; no unsafe deallocation or fake success. |
| M09 | Retry policy distinguishes prelaunch OOM, local failure, device fatal, cancellation, corrupted input and unknown actual work; bounded attempts and cumulative spent/reserved ledger; no scientific-budget reduction or silent backend fallback. |
| M10 | Wire existing telemetry aggregator into actual runtime: stage nanoseconds, queue spans, p50/p95, actual evaluation/work and cache/resource bytes; throughput uses true wall span, not summed overlapping tasks. Preserve per-task provenance and final reconciliation. |

Files: fd-cli/src/{screen_intake,screen,manifest}.rs after 03/06; fd-optim/src/{cache,checkpoint,telemetry,scheduler,streaming}.rs; existing tests/cache_and_checkpoint.rs, tests/screen_intake.rs and screen_cli.rs. WS04 owns scientific accounting, WS06 resource/copy/worker lifetimes, WS11 task journal and persisted restart. State restoration is a later milestone, not a blocker for task-level resume.

## N — Research API and decoy workflows

| Task | Increment |
| --- | --- |
| N01 | Use WS03 common runtime to expose actual CUDA research API on explicit owning context, CPU and CUDA support/capability/errors identical to CLI; no API-only evaluator duplication or fallback. |
| N02 | Typed in-memory score request for validated receptor/ligand poses, direct/grid selection and named components/units/status; no implicit search or file roundtrip. |
| N03 | Typed minimize from supplied starts with explicit local method/budget; return same atom order, termination and work. Distinguish objective vs final score. |
| N04 | Sample/dock APIs over existing MC/CSA/LGA and accepted prepared/feature profile; stable logical IDs and candidate archives, no arbitrary Python callback in device hot loop. |
| N05 | Connect decoy_dataset.rs to actual generated candidates plus separately supplied label reference. Export SDF, JSONL and manifest via existing verified writer, exact provenance; no reference pose leakage into search/ranking. |
| N06 | RMSD/energy bins, diversity and bin shortfalls using verified stereo-aware receptor-frame metric; do not duplicate or synthesize missing bins. Record selection policy/seed and failures. |
| N07 | Optional diagnostics: named score components, physical strain, interaction site inventory/geometry and validity with actual profile capabilities; distinguish EFF-Dock-inspired geometry metrics from predicted affinity. |
| N08 | Wire existing Slurm sharding/merge to CLI or standalone orchestration script, deterministic manifest digest, exact index partition, all terminal rows and safe resume. Respect assigned visible GPUs; no cluster manager. |
| N09 | Optional thin Python bindings only after Rust API stabilizes and actual need; keep separate optional package/build and explicit memory/context lifetime. No mandatory Python dependency or AI inference in classical runtime. |

Files: fd-cli/src/research_api.rs consumers of WS03; fd-optim/src/{decoy_dataset,slurm_shard}.rs, writer/manifest after shared boundary. Use same engine for research and CLI, not copy its scoring or solver. WS12 owns benchmark protocol; research datasets and labels must have separate scientific provenance.

## Acceptance

- Real pinned preparation fixture tests, declared format/chemistry support matrix and exact graph/atom/charge/H/stereo mapping; independent toolkit round trip, valid rigid/nested torsions, unknown chemistry refusal. Prepared-only CLI still builds/runs without Python. Existing filesystem and subprocess security/rollback tests pass.
- Bounded intake tests: huge line/record, empty/tail, duplicate IDs, source mutation, slow worker/writer, malformed entries, cancellation/EOF. Actual peak RSS/pinned/VRAM with WS06, no full SDF load or lost terminal rows. Cache hit/miss/corrupt, parameter/feature/kernel invalidation, races and atomic publish. Task-level resume crash/restart reproduces complete results with no duplicate/overwriting or incompatible reuse.
- If search resume is implemented, test interrupted vs uninterrupted exact logical work/IDs/RNG and declared pose tolerance, malformed/incompatible checkpoint and cancellation; otherwise explicitly unsupported, not merely serialized.
- API and CLI same resolved inputs/seed/status/score/work, actual CUDA test for advertised GPU API. Score/minimize/sample retain source mapping, no disk side effects when in-memory. Decoy bins/shortfalls, independent reference labels, artifacts and digest verified; Slurm missing/duplicate/wrong-digest shards fail. Optional Python binding tested separately if actually pursued.
- Preserve old CLI/defaults/schema readers where safe; no broad chemistry or AI support claims. All implementation sublanes can be split further by file ownership; no mega-refactor.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See [WS01 coordination #20](https://github.com/eightmm/FerrumDock/pull/20) and [WS03 common runtime #22](https://github.com/eightmm/FerrumDock/pull/22) for shared file ownership.

<!-- ferrumdock-na-solvation-contract-v1 -->
## Follow-up contract: nucleic acids, mixed receptors and solvent state — 2026-12-03

This is a design extension of L04/L05/L07/L08/L10/L11 and M04, not an
implementation or a supported-input announcement. The first prospective
workload is a rigid protein/RNA/DNA/mixed receptor and a flexible small
molecule. [WS09/#28](https://github.com/eightmm/FerrumDock/pull/28) owns the
canonical solvation/energy contract; [WS03/#22](https://github.com/eightmm/FerrumDock/pull/22)
owns capability/result integration, and [WS12/#31](https://github.com/eightmm/FerrumDock/pull/31)
owns evidence. Keep the execution/search priority and #40 deferral in #20;
N05/N06 training/bulk-decoy work is not activated by this extension.

### What already exists, and what does not

Main [e0e35952](https://github.com/eightmm/FerrumDock/commit/e0e359527fc83a95e00cde09428135e596ae837d)
already has PreparedMolecule/PreparedAtom/Bond, Receptor/Ligand roles, and
ChemicalState/source lineage. Reuse those representations. The
[current helper](https://github.com/eightmm/FerrumDock/blob/e0e359527fc83a95e00cde09428135e596ae837d/tools/prepare_input.py)
accepts only selected standard protein residues for raw receptors.
Gateway PDB records and mmCIF atom-site inspection do not supply complete
polymer bonds; the current mmCIF reader also rejects unsupported long IDs.
Prepared import checks declared consistency, not independent chemical
completeness, and still depends on its legacy AD/XS typing policy.

The actual
[fdmol-v1 importer](https://github.com/eightmm/FerrumDock/blob/e0e359527fc83a95e00cde09428135e596ae837d/crates/fd-chem/src/manifest.rs)
is strict line-based text with unknown-key rejection. New fields below are
logical requirements, not legal additions to v1 files. Implement an explicit
versioned extension/migration and compatible reader policy when needed;
preserve old fixtures/readers with their declared limits. Do not follow stale
proposed-format text instead of the implemented schema.

### One graph, explicit preparation and parameter context

| Required information | Preparation contract |
| --- | --- |
| Runtime role and composition | Receptor/ligand remains independent of protein/RNA/DNA/other component identity. Mixed receptors use one graph and evaluator. Preserve chain/residue/component boundaries as metadata; do not introduce a protein-specific or RNA-specific docking engine. |
| Source identity | Stable source/selected/prepared/scoring/output atom IDs, including explicit/generated/merged H. Preserve supported auth/label chain, residue, insertion and atom identifiers exactly; unsupported identifiers fail instead of truncating or conflating. |
| Polymer topology | Authoritative intra-residue and inter-residue bonds, 3-prime/5-prime phosphodiester links, glycosidic attachment, termini/caps, breaks, gaps and template/modification provenance. Residue adjacency, coordinate proximity, or an ATOM record is not authority to invent a link. |
| Nucleotide features | Validated A/C/G/U/T base and fused-ring membership, protonation-dependent donor/acceptor geometry, ribose/deoxyribose and RNA 2-prime OH, phosphate sites. Use graph-aware templates/rules with version and independent fixtures, not residue-name-only features. |
| Chemical state | Formal charge, partial charges and model, tautomer/protonation, H policy and transfer ledger remain separate. Unknown is not neutral/false. Terminal phosphate chemistry is explicit rather than assigned one universal charge. |
| Charge groups | Explicit membership, total formal charge and normalized center weights; resonance-equivalent phosphate atoms are not independent full-charge sites. Atom partial-charge parameters remain separate from these groups and preserve the declared total within model tolerance. |
| Model parameters | LJ parameters, intrinsic solvent radii, descreening/neck factors and any nonpolar coefficients have separate named/versioned sources. Resolve the proper protein/NA/ligand context in preparation; atomic number alone cannot select all parameters. |
| Special species | Retained water/ion/cofactor identity and selection/removal ledger; covalent topology, coordination/hydration annotation and bulk electrolyte are distinct. Require supported model-specific treatment or report Unsupported. |

For the solvent-aware profile, require complete compatible parameter coverage
over the selected system, including hydrogens required by that model. Do not
reuse united-atom charges with all-atom radii, invent missing partial charges,
reuse XS/LJ radii as solvent radii, or silently switch to formal-charge-only
scoring. The heavy-atom #39 bridge is not an all-atom solvent exporter.
Model-specific parameter assignment may use existing external preparation
tools under a pinned adapter; do not build a new general chemical toolkit or
add Python to native per-pose evaluation.

The current
[element registry](https://github.com/eightmm/FerrumDock/blob/e0e359527fc83a95e00cde09428135e596ae837d/crates/fd-chem/src/lib.rs)
has P and selected metals but lacks Na/K; AD label NA denotes a nitrogen
acceptor, not sodium. Recognition, preparation, score and backend support are
separate gates. Add any necessary element/import coverage deliberately;
do not reinterpret NA or generic MetD as physical ion support. A modification
or atom lacking required parameters is unsupported even outside a contact
cutoff. Missing residues/atoms need a named repair/template policy with a
recorded transformation, never silent completion.

### Solvent environment and fixed retained species

The versioned prepared/effective request must carry the selected solvent model
and parameter bundle, solute/solvent dielectrics, temperature in K, salt
concentration/ionic-strength units and model, optional supplied preparation
pH/method, full receptor or crop/boundary policy, and ligand reference-state
identity. Validate consistency rather than accepting arbitrary environment
fields that the scorer ignores. A profile that has no salt support must reject
a salt-dependent request rather than imply that a constant dielectric covers it.

Initial waters and site ions have fixed membership in the prepared receptor
and its isolated reference. Record water orientation/H treatment, charges,
radii, cavity participation, and any supported metal oxidation/hydration/
coordination state and shell. Water oxygen alone does not define directional
H bonds; Mg2+ is not a signed-unit charge group. Bulk salt is not an explicit
counterion list. Do not silently delete waters/ions, neutralize phosphate
groups, or change occupancy during continuous minimization. Water displacement,
ion exchange, coupled protonation and flexible nucleic-acid motion require
separate future state/geometry contracts.

### Serialization, cache and acceptance

The graph, polymer links/termini, H/protonation/tautomer state, charge/radius
assignment, feature rules, source maps, selected coordinates, retained solvent/
ion state, environment, boundary, ligand reference and scorer parameters all
participate in scientific identity. Hash the authoritative prepared export
and parent artifacts; do not cache typed solvent state under only a PDBQT hash.
WS03 distinguishes immutable prepared data, isolated receptor constants and
pose-dependent scratch; M04 reuses the existing cache/publication machinery.

Add future small synthetic/existing fixtures for paired RNA/DNA fragments
(including 2-prime OH), A/C/G/U/T feature assignments, internal phosphodiester
and alternative terminal states, chain breaks, missing atoms and unsupported
modifications. Include mixed protein–NA mapping/round trip, retained-water/
ion state, NA versus Na, covalent halogen versus free halide, unknown charge/H,
and exact supported mmCIF IDs. Compare graph/charge/H/feature assignments
independently of acceptance by inspect-prepared. Old prepared protein/ligand
and traditional scoring outputs must retain their existing semantics.

Track inspection, authoritative preparation, feature/parameter export, energy,
gradient, minimization, search and CPU/CUDA support separately. No format
reader or symbol-recognition test alone promotes RNA/DNA support. This update
adds requirements only; it runs no new preparation, numerical tests or data
collection.
