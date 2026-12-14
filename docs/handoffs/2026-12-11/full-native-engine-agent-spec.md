# FerrumDock full native molecular docking and optimization engine — execution spec

Owner direction: FerrumDock should be a complete preprocessing, docking,
postprocessing and molecular optimization engine, not just a prepared-input
GPU search kernel. This is a proposed execution coordinator and incremental
implementation contract, not a completed feature or a change to approved
scientific defaults. Snapshot: main `b64559ef8835d40b3d7cf5ae7fe0234901d08c04`,
2026-12-11. Recheck main and PR states before every increment.

## 0. Mission, scope and baseline

Qualified ordinary protein/small-molecule inputs should eventually run from
PDB/mmCIF + SMILES/2D/3D SDF through chemistry, conformers, pocket selection,
search, refinement, physical validation, ranking and canonical results in
one native executable. Support individual docking, one-to-many screening,
many independent pairs and bounded ligand/receptor ensembles. Keep prepared
inputs, independent score/minimize and explicit reference preparation paths.
Native Linux x86_64 CPU and NVIDIA CUDA only, pinned Rust 1.85.1, offline
after provisioning, no mandatory Python/RDKit/Meeko/toolkit/nvcc. CPU FP64
oracle remains independent; Rust-authored bundled PTX and checked ABI for
CUDA. No external AI/ML, data fitting, alternative backend, broad chemistry
toolkit or service layer. Do not change default search, scientific policy
or release status without reviewed evidence.

Verified at baseline (not new tests in this document):
- #193 standard-protein native receptor prep; #196 mapped ligand chemistry
  and limited charge parity; #201 native complex preparation and cache.
  `native_prepare.rs::prepare` selects first embedded conformer for
  SMILES/2D, and `run_complex` emits prepared files. The old
  `score-complex --native` is still a restricted glycine prototype.
- #195 shared scientific config/capability registry, #205 versioned presets.
- #202 experimental single-seed AD4 CPU/CUDA grid MC. Vina/Vinardo remain
  baseline, Ferrum S0/S1/S2 have distinct incomplete capability rows.
- #200 common finalization primitive, not universal call site; #198 codec,
  #206 opt-in canonical single-seed Vina/Vinardo dock without minimize or
  Ferrum refine. Do not build another codec.
- #204 opt-in CPU joint refinement is limited to a single chi sidechain and
  produces a diagnostic JSON, leaving rigid output unchanged.
- #194 is an unmerged CPU steric cooperative implementation, #212 and #213
  are specifications, not implemented CUDA or universal result paths.
- #207/#208 chemistry extension PRs, #210 cache v2 fix, #211 screen preset
  (last observed CI failing), #209 benchmark validity fix are open.
- Historical 24-target candidate audit: CUDA 128x30 Top-1 120/240,
  oracle Top-9 147/240; 93/120 Top-1 misses lack a retained near-native.
  This does not distinguish absent exploration from archive loss.
  S0 fixed-pool ranking is not superior: 89/210 vs Vina 109/210 scorable
  attempts; 30 additional unscorable attempts. No FerrumScore promotion.
- Historical dual GPU 32-task runs achieved 1.72x/1.74x on paired hardware,
  but RTX 4070 Ti SUPER CR-06 numerical assertion failed reproducibly.
  #199 Blackwell live test evidence is device/revision specific.
  Main CI passed at b64559e; this does not imply GPU/release qualification.

## 1. Agent operating contract and ownership

Read AGENTS.md, PROJECT.md, current status/help, relevant WS contracts,
actual PR diffs/checks and tests. Preserve user's working changes. Extend
existing branches only with permission/coordination; otherwise create a
small branch on current main or explicitly declared dependency and link
parent PR. No force push, no merge of drafts, no parallel duplicate
architecture. If an increment is already merged, verify it and advance.
Each worker owns one reviewable increment and publishes code + tests + docs
as a PR; do not open another plan-only PR for the same task. Coordinate
edits to dock.rs, screen.rs, scientific_policy.rs and CUDA driver/kernels.
Do not make all agents edit central runtime files concurrently.

Existing parents and focused children (read actual state, not just titles):
- #186 product scope/policy; #211 screen preset.
- #187 native chemistry; #207, #208, #210 follow-ups.
- #188 result/finalization; #213 focused R3a -> R3b -> R3c -> R4.
- #189 CUDA runtime qualification and numerical regression.
- #190 search selection; #194 CPU policy; #212 focused C0 -> C1 -> C2 -> C3.
- #191 AD4/FerrumScore; #192 ensemble/flexible refinement.
- #197/#203 frozen PoseBusters v2 harness; #209 receipt/validity fix.
These are authoritative detailed lanes; this spec adds coordination and
explicit closure requirements, not a competing workstream.

Ownership: fd-core owns pose/geometry/identity contracts; fd-chem owns graph,
chemical state and parameter assignment; fd-scoring owns physical objectives,
parameters and derivatives; fd-optim owns optimization/search and candidate
selection; fd-cuda/kernels own checked device execution; fd-cli owns resolved
request, scheduling, finalization, publication and UX. Reuse existing types
and helpers. Split modules incrementally if required, not a wholesale rewrite.

## 2. Shared dataflow and contracts

Proposed conceptual stages, not mandates to introduce duplicate structs:
SourceRecord -> validated ChemicalState + AtomMap -> immutable topology ->
Conformer(s) -> PreparedSystem -> ResolvedScientificConfig + pocket/member
plan -> existing CPU/CUDA runtime -> CandidateArchive -> FinalizationReceipt
-> canonical result publication. Use existing types and extend missing fields.
Persist input digest, atom identities (including H additions/removals),
state/conformer lineage, frame/box, scorer & parameter version, resolved
scientific policy, seed/task/attempt, actual backend/device/kernel/build,
objective stages, charged work and rejection/failure reason.

Separate scientific identity from observed operational execution identity.
Protomers/tautomers/stereoisomers are different chemical states, not coordinate
conformers. Conformer generation once per state/policy/seed, not per docking
seed or pair. Receptor grids shared only for identical receptor geometry,
box, types, objective and parameter identities. Cache keys must include
build/data/policy identity; no silent substitution or charge-model mixing.
Output atom mapping must be sufficient to reconstruct the actual final ligand
and any changed receptor, not just rigid template or search coordinates.

## 3. P0 execution DAG (implement, do not merely elaborate plans)

### I0 — stabilize current PRs and numerical correctness
Parents #186/#187/#189; #207/#208/#210/#211.
- Review chemistry admission and cache identity together; preserve explicit
  unsupported cases, strict defaults and rollback/no-clobber. Test same-version
  different builds, policy/key isolation, malformed cache and failed publish.
- Resolve #211 CI root cause from failing job logs; retain explicit override
  precedence and scientific digest/replay identity. Do not promote defaults.
- Reproduce CR-06 on assigned affected GPU and CPU oracle; isolate reduction,
  gradient, line-search and convergence/energy quality. Preserve FP64
  independent reference; do not relax tolerances merely to pass. If criteria
  need scientific review, report evidence and block promotion. Run focused
  affected hardware tests; report unavailable hardware as blocked.
- #209 fix separately: missing/nonbinary/NaN PoseBusters checks fail closed;
  full roster and attempt receipts required. Tiny harness tests only.

### I1 — common finalization and canonical publication (single runtime owner)
Parent #188/#213. Implement R3a, R3b, R3c, R4 as separate PRs in that order.
- Reuse finalization.rs for dock/screen/ensemble/research API; record every
  candidate's identity, original rank, search and final score, refinement
  disposition, work (including failed trials), geometry and fallback reason.
- Direct refine then validate actual geometry, evaluate common final objective,
  re-cluster actual post-refinement coordinates (direct/symmetry metric,
  stable ties) and select valid modes. Explicit policy for retaining a valid
  original if refinement fails. No invalid successful pose; no valid pose is
  terminal with zero poses. Legacy behavior only as explicitly named replay.
- Extend existing canonical_dock adapter and codec to multi-seed, mixed
  profiles, minimize, screen/ensemble and recovery; retain valid PK/FK and
  source lineage; commit journal terminal only after validated durable
  publication. Bounded chunk memory, deterministic merges, no duplicate
  terminal rows. Old readers/export preserved until cutover qualification.
- Gates: synthetic collapse after optimization, all-invalid, failure,
  budget exhaustion, mixed-profile and symmetry tests; independent exported
  coordinate round-trip/re-evaluation; atomic/no-clobber/interruption/resume;
  small dock/screen/ensemble/API parity and PyArrow reader validation.

### I2 — native raw-to-result vertical slice (after I0 chemistry, coordinate I1)
Parent #187 C3/C4 and #188/#213. First implement one supported 3D SDF and
standard protein PDB/mmCIF pair, one explicit box, single seed Vina CPU,
then same prepared object CUDA, then raw screen. No invented raw flag
combination is a current capability until implemented/tested.
- Extract reusable typed native preparation result from native_prepare,
  native_receptor_prepare, fd-chem/native_ligand/native_receptor; use existing
  PreparedMolecule/kinematics and PreparedDock::prepare_loaded boundary.
  No mandatory PDBQT text serialization/reparse or intermediate files.
  Keep separate export command and explicit legacy provider.
- Feed prepared input to existing dock/screen runtime and I1 result adapter.
  Resolve policy once, validate chemistry/box/profile prior to device
  allocation; common source identities and stable RNG seeds.
- For SMILES/2D preserve one-conformer legacy behavior until the ensemble
  lane is ready; optional explicitly bounded multiple conformers later.
- Raw screen accepts structured library/task input without a new scheduler;
  bounded CPU workers and cache, compatible GPU microbatches, final tail
  flush, bounded output writer and admission bytes. Preserve planned task
  identities including prep rejection, failed/timeout/cancel/no-valid-pose.
- Gates: raw/prepared common prepared identity and atom mapping; same
  coordinates/score/seed for equivalent prepared pair (within defined
  tolerance); raw input rejected before GPU launch; cache replay, failed task,
  cancellation and duplicate inputs; no-driver/no-Python installed CPU smoke.
  Do not delete the legacy native prototype until the replacement works.

### I3 — selected cooperative search (after #194 review and I0 GPU gate)
Parent #190/#212. Follow its C0/C1/C2/C3 exactly; avoid overlapping I1/I2
central runtime changes without coordination.
- CPU CLI/research integration first; fixed lambda groups 1/.8/.6/.4,
  16-slot reference; two epochs, checkpoint at two-thirds exploration,
  15% hard-reference reserve; no swaps. Lambda objective and gradient
  consistent, lambda=1 exact existing path. Compare only within lambda;
  hard-minimize and validate before common CSA-style hard bank admission.
- Existing resident MC extended with immutable repulsion lattice, bounded
  state/checkpoint, unchanged RNG identity, exact counted work incl failures.
  No full grid copies per lambda, no per-step host callback, no new search
  family. Reuse existing bank and independent MC.
- Test hard-replay, no-soft-output, failed solve, bank underfill, exhausted
  reserve, cancellation, budget, finite differences and CPU/GPU parity.
  Bundle regenerated PTX and hashes; live hardware required for CUDA claims.
  Add opt-in screen through existing runtime and harness plumbing only.

## 4. P1 chemistry and molecular optimization — bounded new increments

Do not reimplement WS29-B/C/E or #192. These requirements extend existing
foundations. I4a and I4b may be developed in isolated chemistry/scoring
modules while I1/I2 are integrated. Each chemistry coverage expansion needs
independent reference fixtures and provenance. No default chemical state
changes, approximate charge promotion, or broad parameter import.

### I4a — Cartesian bonded force-field foundation
Inspect fd-optim/conformer.rs (reference-derived restraints, not MMFF/UFF),
fd-chem/native_embedding, fd-scoring/sidechain and fd-core geometry.
First deliver a CPU FP64, explicitly named/versioned energy/gradient oracle
with typed topology, declared parameters/units/exclusions and deterministic
term breakdown. Bond stretch, angle bend, periodic proper torsion,
improper/planarity, nonbonded vdW/electrostatic with explicit charge source,
1-2/1-3 exclusions and declared 1-4 handling. Reject missing parameters,
invalid geometry and nonfinite evaluations. Reuse opt00 and existing
gradient conventions; Cartesian chart uses xyz with optional fixed atoms,
not quaternion components. No claim of UFF/MMFF parity for a custom model.
Audit licenses/checksums, pinned versions and reference data before adopting
any actual known force field/parameters; obtain review if rights or model
semantics are unresolved. Do not copy blocked ff14sb data.

Gates: isolated term analytic energies/central finite differences across
representative geometries, invariance to translation/rotation where
applicable, nonbonded exclusion and missing parameter tests, chirality/
E-Z preservation, fixed atoms, bounded monotonic accepted minimization and
exact work ledger. Optional actual UFF/MMFF lane requires independently
validated parameter assignment and parity, not just a label.

### I4b — native ligand conformer ensemble and strain
Extend native embedding/conformer APIs to retain bounded multiple candidates
from the same state; preserve authoritative 3D input when valid. Run explicit
Cartesian relaxation using I4a only in qualified parameter domain; separate
embedding, validation and force-field failures. Aligned symmetry-aware
heavy RMSD dedup (not receptor-frame docking RMSD), energy-window filtering
within same state/model, deterministic tie/seed, retain generation lineage.
Keep docking pose kinematics and conformer-space optimization distinct.
Define strain as E_internal(bound geometry) - E_internal(reference state)
with consistent topology, FF, charge/exclusions and clearly identified
reference conformer/minimization policy. Do not subtract unrelated scores,
silently clamp negative values, or claim binding free energy. Record
strain independently, ranking combination opt-in and separately qualified.
Gates: ring-pucker generation vs torsion-only baseline, stereo and geometry,
nonduplicate conformers, budgets, cache reuse and mapping. Small pinned
RDKit/Meeko/ETKDG reference fixtures, compare coverage and geometry rather
than exact embedding coordinates. No full representative benchmark now.

### I4c — explicit chemical-state policy
Separate graph identity from conformers and parameterization. Design bounded,
deterministic opt-in protomer/tautomer state enumeration with explicit pH
assumptions, supported transformation rules, atom mapping and provenance.
First test small known acid/base/tautomer fixtures; pKa/state model must be
independently justified before claiming pH-aware prediction. Preserve
authoritative input state by default; unsupported metals/cofactors/water,
salt/ambiguous stereo and missing receptor atoms fail closed unless explicit
verified selection/repair policy exists. Receptor protonation/His states
remain explicit; do not invent heavy atoms or silently strip chemistry.
Separate each state in task/parent identity and use declared aggregation;
no raw cross-state score/free-energy comparison or uncontrolled combinatorial
expansion. Bound max states, conformers, receptor members and total work.

### I5 — automatic pocket proposals (new, opt-in; no learned predictor)
Parent #192 E2 currently covers explicit boxes, not detection. Start with
deterministic geometry-only cavity proposals (e.g. solvent-accessible
voxel/surface occupancy + bounded connected components); reuse spatial/grid
infrastructure where semantics match. Specify resolution, probe, boundary,
minimum volume, clustering/dedup, ranking heuristic and caps. Input is
receptor only; no hidden crystal ligand, holo pose or reference site.
Return pocket ID/frame, bounds, diagnostics and explicit failure if none.
Route proposals to existing multi-pocket start allocation with one total
budget, not multiplied per pocket; supplied box remains default. Add
synthetic cavity/no-cavity, frame/transform, deterministic and bounded
memory tests; tiny receptor fixtures. Assess true pocket coverage later;
no promise of universal blind docking.

### I6 — physically meaningful flexible-complex refinement
Parent #192 E3/E5; #204 is report-only, single-chi CPU path.
- First extend joint refinement output into I1 canonical finalization for
  currently supported single-chi case: actual refined ligand/receptor coords,
  immutable original candidate, source conformers and child conformers,
  accepted/rejected reason and explicit fallback. Common ranking reference
  must include comparable receptor strain/prior and ligand strain semantics;
  do not mix rigid and flexible per-member normalized scores.
- Then support bounded multiple mobile residues/chis with ligand SE(3) +
  torsions + receptor chis; evaluate mobile-fixed and mobile-mobile terms
  exactly once, correct bonded exclusions, rotamer priors distinct from
  physical energies. Fixed backbone/rest of receptor invariant. Reuse
  JointSidechainOracle and chart, opt00 and common work ledger.
- Add standalone prepared-complex refinement path via existing minimize/
  research API, optionally restrained Cartesian relaxation using I4a
  qualified domains; no duplicate optimizer. Preserve geometry, stereo,
  declared constraints, fixed atoms and actual final coordinates.
- Gates: gradient FD incl multi-residue coupling, fixed atoms, periodicity,
  no double count, bounded work incl rejected solves, valid fallback,
  two-candidate rank/cluster change and canonical/export reconstruction.
  CPU first. GPU port only when measured bottleneck and correctness justify.

### I7 — scoring and optimization closure
Parent #191/#189. Continue AD4 admitted support and GPU parity; implement
screen/multi-seed/resident only through shared runtime when scientifically
qualified. Keep Vina/Vinardo baseline. Ferrum S0/S1/S2 are versioned profiles
and common interaction term registry, not a sequence of unqualified new
scores. Independent term/gradient/parameter/chemistry tests; physical
components, penalties and reported score separated; supported feature and
charge availability explicit. Interaction fingerprints may reuse typed
feature/atom-map registry with declared geometric cutoffs, not inferred
energies. Consider desolvation, water/metal-specific terms only with explicit
model, validated input representation and reviewed scientific scope.
No trained models or fitting campaign. Do not promote S0 on existing
negative/limited evidence. Preserve opt00 reference; opt01–03 or other
solvers dispatch internally only with correct matched-work evidence.
Bound stage timings and resources, optimize actual preparation/search/
refinement/writer bottlenecks rather than adding algorithms or CUDA ports
without evidence.

## 5. Product interface and pruning — staged, not current capability claims

Target CLI examples (syntax proposals, align with existing parser/contracts):
- dock --receptor protein.cif --ligand ligand.sdf --pocket auto --backend cuda
  --preset accurate --out-dir results
- screen --receptor protein.pdb --library compounds.sdf --pocket pocket.json
  --devices 0,1 --preset balanced --out-dir results
- minimize/refine existing complex with explicit bounded flexible pocket,
  validated profile and output path.
Keep prepared inputs and explicit boxes, stage commands and research APIs.
Prefer versioned resolved policy over user-facing internal mapping flags.
Current legacy@1/resident-wide@1 remain as defined. Future fast/balanced/
accurate/flexible/reference names are proposals, not defaults or promises.

Prune duplication, not verified scientific capability: common search
controller, prepared boundary, finalization and canonical sink first.
Independent MC and opt00 remain reference; CSA bank reused by cooperative
policy; LGA, other replica/adaptive variants and experimental optimizers
kept as research/reference until usage and paired evidence justify removal.
No new global search families. Deprecate old glycine prototype only after
native replacement, preview writers only after all canonical sinks/recovery
and migration/export checks, legacy provider only after native coverage
qualification (retain independent development oracle). Record compatibility
and migration before deleting any flag or reader. No automatic chemistry
repair or scientific budget reduction under memory pressure.

Macrocycle ring-closure docking, flexible backbone, special metal/cofactor/
water/covalent chemistry, fragment-specific workflows remain separately
scoped future candidates, not part of first implementation authorization.
Request explicit scientific scope/parameter/license review before expanding
beyond ordinary noncovalent protein-small-molecule domain. Ring-pucker
generation does not itself qualify macrocycle closure docking.

## 6. Testing, stop conditions and release evidence

Follow AGENTS.md commands, including pinned Rust 1.85.1:
```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo test -p fd-cuda --example fd009_optimizer_bench --locked --offline
cargo build --release --locked --offline -p fd-cli
cargo run -p fd-cli --locked --offline -- status
cargo run -p fd-cli --locked --offline -- --help
```
For changed Python policy/harness, run relevant unittest discovery and
syntax checks. For CUDA changes use AGENTS.md authorized device lanes,
record exact commit, device/driver, PTX/compiler/hash, precision, work,
memory/timing, errors; no claims for unrun devices. No unapproved hardware,
datasets, dependencies, private structures or large generated artifacts.
Test small anchors (e.g. existing 3ptb/1hsg fixtures only if profile/chemistry
actually supported), synthetic malformed/unsupported inputs, deterministic
replay, stage-specific FD/identity and end-to-end raw-to-final output.
For each PR keep defaults unchanged except explicit reviewed bug fixes.

Large scientific benchmark is explicitly deferred. Only prepare/fix the
existing frozen PoseBusters v2 308-target harness; do not execute the full
cohort, tune on it, download new corpora or add alternative datasets in
this sprint. Later owner-approved comparison: independent MC vs selected
steric cooperative, same inputs/seeds/backend and matched actual evaluation
budget + separate wall-time analysis; Top-1/Top-k symmetry-aware RMSD,
PB-valid success, unsupported/prep failure/no-valid-pose and all planned
attempts, stage timing and memory. Distinguish archive discovery from final
rank; fixed-pool diagnostics; independent Vina/GNINA CNN-off/Uni-Dock
comparators only with pinned appropriate modes and agreed protocol.
No silent excluded denominators. No release claims before FD-013 and
WS26/27/30 clean-machine, CPU without driver/Python, CUDA driver-only,
reproducibility, notices/license and qualified hardware evidence.

## 7. Agent deliverable and scheduling

Coordinator: maintain dependency ledger in PR descriptions, not another
runtime. First wave I0 fixes + I1/R3a + I3/C0 CPU review (coordinate shared
files). Second wave I1/R3b-c + I2 raw CPU slice + I3/C1 kernel; I4a oracle
can run independently with isolated ownership. Third wave extend I2 screen/
CUDA + I3/C2 and I4b; I5 and I6 after appropriate prerequisites; I4c and I7
in bounded separate PRs. I1/R4 must precede canonical default cutover.
Do not wait on all P1 features to finish a correct P0 vertical slice.

For every increment, produce:
1. Current main SHA, branch/base, existing PR dependency and exact changed
   paths; implementation vs proposed/blocked status.
2. Actual code/tests/docs PR (draft if incomplete), minimal diff and
   explicit admission contract, no claims beyond actual supported scope.
3. Commands executed, PASS/FAIL/BLOCKED/UNRUN and reason, fixture/seed,
   observed evidence; CI/hardware proof as applicable.
4. Correctness/safety/compatibility decisions and remaining gap; no fabricated
   scores, GPU runs or silent test skips. Explain performance changes only
   with actual matched evidence.
5. Next eligible increment and files to avoid conflicting with other agents.
Do not merge, change default branch or mark a document-only PR implemented.
If local Rust/CUDA/network is unavailable, write focused tests and label
unrun/blocked; never simulate or claim success.

Definition of complete: supported raw inputs can reach a validated final
native result through one shared pipeline, with optional staged entry
points, bounded scientific and operational budgets, atom/state/conformer
lineage, correct final geometry and scores, explicit failure receipts and
reproducible publication. CPU and supported CUDA execution are separately
qualified. Unsupported domain remains explicit, not silently approximated.
