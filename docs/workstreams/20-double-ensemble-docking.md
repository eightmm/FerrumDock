# WS20 [P1] — GPU-native double ensemble docking

Status: **The experimental external path implements E20-01 through E20-05**:
prepared `fdensemble-v1` inputs, common-reference selection, an optional
prepared-member/ligand-conformer builder, and opt-in bounded adaptive search.
Equal pair allocation remains the default. E20-06 adds an experimental CPU
joint refinement of the ligand and one or two qualified single-χ side chains,
exposed by the opt-in `--ensemble-joint-refine` CPU flag. E20-07, E20-08, GPU
parity and #40 remain deferred. The
[CLI contract](../cli-and-artifacts.md#external-double-ensemble-dock-experimental-wave-o18) defines
the implemented interface and the [release checklist](../release-checklist.md)
records verification. The design below preserves the original proposed
contract and follow-up gates.
Owner direction, 2026-12-03: treat ligand initial geometry and receptor conformational diversity as independent GPU work axes; use rigid per-member receptors for broad search and selective flexible refinement. Preserve the existing single-input behavior and stabilization priorities.

Source inspection: main [a3f5275a](https://github.com/eightmm/FerrumDock/commit/a3f5275a0a07ad3caabcc4618986907918552d3f). Open PRs #20–43 were inspected at planning time. Recheck ancestry, source, checks and PR state before implementation. This standalone document intentionally avoids edits to shared roadmap/runtime files while multiple workstreams are open.

## Parallel execution evidence

The experimental ensemble command supports bounded CPU ligand/start partitions,
CUDA receptor-group sharding, and packed explicit starts with CUDA resident MC.
All three reuse a receptor grid within the stage. Equal and adaptive allocation
use the same workers. Adaptive search waits for all broad work before publishing
the barrier, and each focused receptor keeps its broad-stage device assignment. After building a receptor's grid, the CPU backend
automatically searches independent starts in parallel, up to the available CPU
thread budget and the number of remaining starts for that receptor. Parallel
starts can interleave journal events. Each start keeps its seed and its own
dispatch and terminal event order. The CUDA options have live-device tests for
packed versus individual starts and sharded versus single-device results.
These physical tests remain pending.

On the PR #53 source, a local release build ran the pinned 3PTB receptor and ligand as single-member
ensembles with the fixture's box, seed 42, 1 Å spacing, 32 starts, 32 MC proposals,
and 32 local evaluations per solve. Each run used four CPU threads for grid
construction. On an Intel Xeon Platinum 8573C, three interleaved runs with one
search worker took 0.321, 0.408 and 0.545 seconds. Four search workers took
0.297, 0.325 and 0.375 seconds. Median whole-process time improved by 1.25× on
this workload. All six runs completed 32 starts and wrote nine poses with
identical manifests and pose files. The manifest SHA-256 was
`70603026c6e4e91258241053115552191d43df2a4114997f82b3174a44c8e8ff`.

## 1. Scope and rationale

Use pre-generated, same-chemical-state receptor conformers (initially fixed backbone and alternate pocket side chains) and ligand conformers (initially supplied externally, then optional ETKDG). A member is rigid on the receptor side during a search trajectory; a ligand member provides reference geometry for SE(3) and independent acyclic torsion search. This retains static grids, regular compute and independent search jobs instead of rebuilding fields after every receptor chi mutation. GPU parallelism is a throughput opportunity, not a guarantee of lower cost: grids, cache capacity, start quality and fixed total budget must be measured.

```mermaid
flowchart TD
    R[Prepared receptor members] --> A[Validate state and common frame]
    L[Prepared ligand members] --> B[Validate state and member kinematics]
    A --> G[Device-owned immutable receptor grid cache]
    B --> T[Bounded logical pair and start planner]
    A --> T
    T --> Q[Existing compatible microbatch scheduler]
    G --> Q
    Q --> S[Existing MC or supported strategy and local solver]
    S --> P[Common-reference candidate archive]
    P --> D{More scientific budget?}
    D -->|yes| T
    D -->|no| F[Optional direct refinement and validity]
    F --> O[Ranked complex members and provenance]
```

- A single receptor/single ligand conformer is the existing rigid-receptor case. Ensemble cardinality is independent of seed count.
- First prove external ensembles without writing a new sampler, new search engine, chemistry graph or CUDA runtime.
- Joint continuous side-chain refinement, ligand ring closure, backbone dynamics, protonation changes, RNA/DNA and special chemistry are separate opt-in capabilities. Preserve explicit unsupported errors. No learned dependency, neural rescoring, calibration/fitting campaign or default cutover is authorized here (#40 remains deferred).
- Hypothesis: at fixed work or wall time, distributing starts across complementary pocket states and reference geometries can improve native-basin recovery and physical validity, especially apo/cross docking. Ranking may become worse if strain and state priors are ignored.

## 2. Current implementation and ownership

| Existing evidence at inspected main | Implication |
| --- | --- |
| `fd-chem/src/molecule.rs`: `PreparedMolecule` holds graph, ordered prepared atoms, source serial map and coordinates; `to_kinematics` is ligand-only and builds pivot/joints from member geometry. | Reuse fdmol-v1 validated members; coordinate sharing is a later exact optimization. A receptor cannot be passed to ligand kinematics for chi refinement. |
| `fd-cli/src/dock.rs`: `HomogeneousBatchKey` includes receptor/ligand manifest and PDBQT digests, box, spacing, scoring, optimizer, mode and effort. | Distinct coordinate members are NOT interchangeable homogeneous inputs. Do not remove digests or use the lead member's evaluator on another member. |
| Same file: `apply_init_sampler` supports explicit Halton starts using `SearchConfig.initial_poses`; `resident_chain_starts` explicitly rejects explicit starts. | Reuse explicit-start contract; enable seeded resident execution only after supported ABI and parity tests. Until then use supported host controller or explicitly reject requested combination. |
| `fd-cli/src/screen.rs`: `task_spec` uses grid identity, scorer, precision, shape, scientific budget and memory estimates; existing cache/worker/device paths. | Expand logical pair tasks into existing queue and cache; do not create a second scheduler or share raw handles across workers. |
| `fd-scoring/src/reporting.rs`: Vina-form report subtracts per-run selected best pose intra reference. | Independently normalized reported scores cannot serve as common ensemble rank. |
| `fd-cuda/src/grid.rs`, `resident_mc.rs`, `resource_mgr.rs`, `heterogeneous.rs` own grid and execution resources. | Full grid baseline first; keep lease lifetime and checked ABI, Rust-authored bundled PTX only. |

Dependencies and boundaries:
- #20 baseline stabilization, #21 CUDA numerical gates, #22 common typed runtime, #23 search/accounting, #24/25 and #42 actual device execution/resource ownership. Reuse those lanes; CPU prototype need not wait for all GPU improvements.
- #32/WS13 owns identical-input multi-seed preparation and common candidate pooling; #38/WS19 owns initialization policies and staged-budget logic, including conformer seeds; #43 provides shared-start MC/LGA/CSA evidence. WS20 adds **physical receptor and ligand member identities, pair planning and cross-member execution/ranking**, not parallel replacements of these policies.
- #30 owns preparation, source map and restart; #34 archive; #36/#41 finalization/shortlist; #26/27 scoring/grid; #29 optimizer; #31 benchmark release evidence. No dependency on activating #40. Align changes to shared files via #20 and stack implementation PRs on landed dependencies when necessary.

Receptor-only pocket proposals (#214, #192 E2): `fd-scoring::pocket_detection` is a receptor-only science module, routed only through opt-in CPU `--pocket auto`. It finds fully enclosed empty cavities (probe-expanded atom radii on a bounded voxel grid, exterior flood fill, 6-connected free components) and returns ordered candidates (volume descending, ties by voxel scan order) as existing `SearchBox` bounds, or explicit empty/invalid outcomes. It preserves the input translation frame (translation-covariant; not rotation invariant), does not recover open-surface pockets and is not a universal detector; volume is a voxel-center-sample approximation of probe-center volume (may over- or underestimate). Work is bounded by `max_voxels` and a separate `max_stamp_visits` ceiling (distinct errors). Memory is one state byte per voxel of the bounded grid plus an additional flood-fill stack of at most one `usize` index per free voxel (a bound by construction, not measured). Coordinates are limited to ±1e6 Å and spacing to 0.25–10 Å for finite `f64` precision, only the top `max_candidates` are retained (the rest counted in `truncated`), and IDs are `cavity-NNN` (fd-pockets-v1 compatible, frame id carried by the outcome). `fd-cli` `dock/pockets.rs` allocation is unchanged and now also accepts these proposals through opt-in `--pocket auto` (CPU prepared-input multi-pocket dock only; one or more cavities capped at `min(starts, 8)`, same total starts, detector configuration/frame/bounds in `plan.json`; no cavity fails before any artifact is reserved). It is unbenchmarked: no claim that cavities contain the true pocket.

## 3. E20-01 — External prepared ensemble contract

Introduce a versioned opt-in request extension to the existing resolved docking/research API, with an explicit ensemble manifest (working schema name `fdensemble-v1`; exact serialization to be reviewed with #22/#30). The following are logical types, not new independent chemistry objects or a promised CLI:

```text
EnsembleMember {
  member_id, prepared_input_ref, coordinate_digest, generator_provenance,
  source_atom_map, optional_typed_energy_or_prior
}
ReceptorEnsemble {
  common_state_id, reference_member_id, common_frame, members,
  optional_fixed_atom_ids, optional_flexible_residue_ids
}
LigandEnsemble {
  common_state_id, reference_member_id, members
}
PairId { receptor_member_id, ligand_member_id }
LogicalStartId { request_id, pair_id, seed, stage, start_index }
```

Validate each input via existing fdmol-v1 path. Snapshot bytes/digests before planning. Match stable canonical atom IDs with an explicit bijection (never coordinate nearest-neighbor or file order guessing); verify graph/bond order, isotope, formal and partial charge policy, H state, protonation/tautomer, stereo, torsion topology and scorer typing/parameter compatibility. Coordinates must be finite in angstroms. A coordinate-independent topology digest is not a cache identity for scoring or kinematics. Re-validate coordinate-dependent typing/parameters as needed; split incompatible states or reject, never silently merge. Preserve source, prepared and output atom maps. Reordering accepted only with verified bijection and stable canonical mapping.

All receptor members must share a common docking frame, box and state; accept explicit rigid alignment provenance only after a checked mapping and alignment tolerance. In side-chain-only mode, verify fixed backbone/other fixed atoms within documented precision tolerance; reject changes to undeclared atoms. Retain the original receptor as a member. For general supplied ensembles with differing backbones, label a separate experimental capability; do not share the fixed-atom grid unless equality is proven. Waters, ions, cofactor occupancy and alternate protonation are not coordinate variants of the same state.

Each ligand member gets its own valid reference coordinates, root-heavy centroid and torsion axes; zero offsets mean that member's geometry. Different ring puckers are separate rigid-fragment geometries. Initially require equal declared active torsion structure; a macrocycle needing closure is unsupported even if ETKDG generated a geometry. Validate stereochemistry after generation/refinement. Optional sharing of immutable graph data must not accidentally share reference geometry.

Member counts, pair count, starts, archive/output sizes and total scientific work must be checked before eager allocation; reject duplicates/overflow, enforce configured credits and support streaming. Initial reference path can use validated member files rather than immediately changing fdmol-v1.

## 4. E20-02 — Baseline external double ensemble execution

Reuse existing prepared docking, screen task machinery and common search API. Plan lazy (receptor member, ligand member, seed, logical starts) tasks under a total request budget. Within one task:

`z = (r, c, t, q, theta_L)`, where r/c select reference geometry, remain fixed for that task; t is root-anchor translation, q unit quaternion, theta_L existing independent torsion offsets. No receptor DOFs in global search.

Initial strategy: existing MC + opt00 BFGS/Armijo, fixed per-pair allocation and supported score (Vina-form reference). Introduce policy selection via existing strategy config, not separate ensemble kernels/controllers. Existing random initialization remains the control. Compare external conformer-seeded starts (zero or bounded offsets plus random Haar rotation/translation) with random torsions; preserve some random exploration only under a declared policy. WS19/#38 owns this comparison; explicit starts must not be silently ignored, and #43 shared-start conditions apply. Rigid-body-only stage is optional future mode; implement a real reduced objective/chart with zero active search torsions while preserving reporting torsion metadata, not merely zero initial angles.

Group work by exact effective receptor grid identity, scorer, numerical mode and execution compatibility. Within each grid, reuse existing homogeneous/heterogeneous machinery and shape buckets. Homogeneous batches can vary only allowed fields (e.g. seed) while sharing the same exact member geometry; mixed ligand members require real per-ligand kinematics or separate launches. Across grids use independent groups, device-local cache and existing bounded scheduling/static sharding. Multi-grid mixed kernel is a conditional profiling-driven optimization, not a V1 prerequisite.

GPU path: no per-iteration receptor grid rebuild, no host/Python callbacks in kernels. Maintain current host/resident controller boundaries and explicit capability checks. Resident explicit starts require an independently validated implementation, not a CPU fallback masquerading as GPU. Keep grid leases through pending async launches, including error paths; #42 must be honored. Use device-owned cache and streams per #25, checked sizes/offsets and no cross-context pointers.

Use a total **scientific** budget separate from hardware batch size. Checked upper bounds for starts/proposals/evaluations (including initialization retries and local solves), actual/unknown work ledger from #23, bounded retained candidates and explicit partial/failure statuses. Deterministic pair ordering, logical RNG derived from master seed and stable member/start/stage identity independent of physical chunk/device ordering; unchanged legacy stream when no ensemble option is selected. Persist work and identity for replay; do not rerun or double-charge a stage on restart.

Expose an experimental CLI/manifest only once end-to-end CPU and supported CUDA path exist, e.g. `dock --receptor-ensemble <manifest> --ligand-ensemble <manifest> --ensemble-budget <...>` (illustrative, not current flags). Existing singleton flags remain supported and unmodified. Mutually exclusive inputs and unsupported combinations fail before dispatch.

## 5. E20-03 — Common-reference selection and output

Retain independent pair diagnostics, but pool candidates using one explicit comparable scoring profile, common atom mapping and reference across members. Do not compare per-run Vina reported-score minima; `reporting.rs` changes the intra reference per run. Start with a declared common direct objective, with validity and search penalties handled separately; only compare within identical state and compatible scoring semantics. Re-evaluate final candidates under their actual receptor geometry, not a single lead receptor. Preserve original scorer reports, units, direction, mode and all provenance. Use WS13/#32 common-reference selection and WS17/#36 finalization; no unapproved weakening of shortlist identity checks.

For later physical ranking, consider a declared objective:

`E_rank = E_inter + w_L * DeltaE_L + w_R * DeltaE_R + w_S * DeltaG_solv`

Only combine terms with documented units/reference/parameter compatibility; no assumed conversion between empirical Vina terms, MMFF, rotamer priors and physical free energies. Keep Vina/AD4 reporting separate. Use common ligand/receptor unbound reference under the SAME energy model/state, not per-member zeroes; record whether reference is minimized, ensemble-based or supplied. For additive terms, avoid duplication of intra, strain or desolvation already present. If using a rotamer prior, identify it as a probability-derived penalty with explicit scale (and temperature if using -kT log p), not a measured energy. Unsupported/missing terms remain explicit, never zero-filled as though evaluated. No calibration/fitting or dataset acquisition under deferred #40. In absence of a validated receptor strain/solvation model label cross-member rank as empirical interaction/search-based, not a binding free energy or guaranteed affinity.

Candidate ID must include request, pair, seed/stage and candidate identity; retain actual optimized coordinates, member/source digests, initial geometry, rank before/after refinement, score breakdown and work. Cluster using symmetry-aware ligand heavy-atom RMSD in common receptor frame (no independent alignment of docked ligands). Preserve a declared number of alternative receptor states within a ligand pose basin; expose pose-only top-K and optionally complex-diverse results, with explicit receptor side-chain metric. Deterministic ties; cap memory without pretending approximate retention equals full archive. Output ligand pose AND matching receptor coordinates or immutable verified member reference; after joint refinement serialize actual modified receptor. Never replace receptor identity with reference backbone or discard failures. Resume uses versioned manifest, no-clobber, content digests and stable IDs.

## 6. E20-04 — Optional conformer providers

Current scope is deliberately limited to bundling prepared members and optional
ligand conformers. `tools/generate_ensemble.py` can build a validated
`fdensemble-v1` from prepared `fdmol-v1`/PDBQT members. Its optional ligand
generation uses pinned RDKit/Meeko ETKDGv3 and MMFF94 when available, driven by
an authoritative source SDF, the `prepare_input.py` sidecar and explicit
options. The prepared-input path has no optional Python dependency; requesting
an RDKit-backed option without RDKit fails explicitly. Provenance and options
are recorded. This does not implement automatic receptor ensemble generation.

Prepared ensemble inputs remain the baseline. The optional offline builder is
outside the Rust runtime and never runs as a hot-path callback.

Receptor: identify pocket residues using explicit box or declared pocket coordinates and a configurable proximity rule (initial candidates 6–8 A, ~4–16 flexible residues; no hidden native ligand information). Sample backbone-conditioned rotamers, e.g. a pinned and license-reviewed Dunbrack table or externally supplied library. Couple side-chain choices with MC packing and steric/internal energy, rather than enumerate all rotamer combinations. Preserve fixed atoms/backbone and validate residue geometry, stereochemistry, disulfides, histidine/protonation policy and clash criteria. No unsupported modified/metal-bound residue repair. Use constrained side-chain relaxation with a documented objective. Select diverse, plausible pocket states by rotamer/chi diversity, pocket volume/interaction-field difference and internal energy; preserve input member and avoid retaining only near-identical lowest apo-energy states. Bound generation attempts and retain rejection reasons. Starting experiment: 128–512 raw samples, keep 4/8/16/32 members. External neural packing/MD/backbone variants remain optional future providers; no new model dependency.

Ligand: pinned RDKit ETKDGv3 through existing optional preparation bridge; MMFF when supported with declared fallback/rejection policy, deterministic seed, symmetry-aware diversity and energy filter. Prefer geometries differing in ring/rigid-fragment structure not just torsions readily sampled by existing search; start with 1–2 for rigid, 4–8 typical, 8–16 flexible, more only for supported difficult geometry and measured benefit. ETKDG macrocycle generation does not establish ring-closure docking support. Keep exact atom/stereo mapping, member energy/provenance, failure accounting and independently tested kinematics.

Do not claim these counts as optimal or mandatory. Compare external vs generated ensembles only after external baseline works. Check licensing and dependency availability before bundling any library; offline prepared-only build remains independent.

## 7. E20-05 — Bounded adaptive ensemble search

An opt-in `--ensemble-policy adaptive` uses bounded integer quotas for
stage-1 starts across all pairs, stage-2 starts and pairs, and exploratory
pairs. `equal` remains the default; adaptive conflicts with
`--ensemble-starts`. Existing per-start Monte Carlo and local-evaluation caps
bound scientific work. The stage-1 barrier selects by comparable common-
reference score and diversity, protects a baseline, and reserves exploration
for underexplored receptor states; it does not use holo RMSD. Stage-2 work is
recorded without charging stage-1 effort again. Pair terminal ledger events
distinguish completed, pruned, failed and unsupported outcomes. This is an
experimental allocation policy, not evidence of improved quality or speed.

The current CLI provides equal allocation by default and an opt-in adaptive
policy. Compare adaptive schedules against equal allocation only with matched
scientific budgets and after the common-reference rank is verified. Stages:
1. Broad inexpensive search across eligible member pairs, random or conformer-seeded, including a protected baseline member; optional rigid-body starts only if genuine chart supported.
2. Keep promising and diverse candidates/pairs, reserve exploratory quota for underexplored states. Scores for selection use comparable policy, not hidden holo RMSD.
3. Spend remaining work on SE(3)+torsion MC/local solves; retain alternative basins and receptor states, not just one per lowest score.
4. Reserve top-K direct refinement and common final re-ranking/validity.

Use integer quotas/caps, minimum viable starts, all work ledger and deterministic decisions at declared stage barriers; keep pruned vs failed vs unsupported distinct. Fixed total work and wall-time comparisons; time-based adaptive limits must disclose scheduling sensitivity. Hardware scheduling/VRAM adaptation never silently reduces scientific work. Compare full and adaptive strategies only after common-reference rank verified. No Cartesian product of search families, optimizer variants, scoring profiles and schedules. Freeze one search+solver policy at a time; #43 MC/LGA/CSA findings guide selection. LGA/CSA use separate populations/banks per pair initially; cross-member crossover/bank or discrete member switching requires valid chart transformation, objective re-evaluation and explicit reset of optimizer history.

## 8. E20-06 — Selective flexible refinement and fixed-parameter physics

The CPU FP64 sidechain oracle evaluates Vina/Vinardo strain on the prepared
mobile–fixed receptor pairs. Chemistry excludes every 1–2, 1–3 and 1–4 pair
using the full prepared bond graph. The remaining nonbonded energies vary
with χ as the distances change. The explicitly scaled rotamer prior supplies
the only periodic χ potential.

The experimental CPU FP64 `JointSidechainOracle` and `JointSidechainChart`
couple ligand SE(3) and torsions with one χ on one receptor side chain. The
backbone stays fixed. The direct Vina/Vinardo objective includes ligand
interactions with fixed and mobile receptor atoms, supplied ligand intramolecular
pairs, an optional search-box penalty, mobile–fixed receptor strain and a scaled
rotamer prior. It returns both coordinate sets and analytic derivatives.
Joint optimization rejects multi-χ side chains because the objective lacks
mobile–mobile receptor nonbonded terms that can vary with multiple χ rotations.
`JointSidechainOracle::new_groups` adds one qualified two-group route through
the same evaluator and fixed chart: exactly two disjoint single-χ groups on the
fixed backbone, validated against the shared complete heavy-atom bond graph.
Mobile sets must be disjoint and no χ path atom may be mobile in the other
group. Mobile–fixed strain partners must be globally fixed. An exact graph cut
per group rejects any bond that would couple the two motions. Chart order is
`[ligand SE(3)+torsions, χ_group0, χ_group1]`, the prior applies per group and
ligand pairs with every mobile atom once. Cross-group mobile–mobile pairs not
within three bonds are scored once as strain with both endpoint derivatives.
Same-group pairs stay constant and omitted. No parameter is fitted. The single-group
`new` and the standalone `SidechainOracle` are unchanged. Cross-group atoms of
accepted inputs are at least four bonds apart, so the 1–2/1–3/1–4 filter is
defensive and not separately testable.
The standalone `SidechainOracle` still accepts multi-χ inputs for its
side-chain-only objective.

I6/P0 failure accounting (#214): `joint-refinement.json` counts each optimizer objective invocation before the call, so evaluation errors count, and counts pre/post oracle evaluations separately as `oracle_evaluations`. Rejected rows keep the work actually spent (zero only for setup failures before any evaluation); report totals sum all candidate rows.

`--ensemble-joint-refine` routes one or two declared `mobile` residues through
this evaluator and chart. Eligibility reuses the SC-0 exact residue checks in
`fd_chem::sidechains::single_chi_groups` (no second template): residues are
keyed by normalized chain/number/insertion/name and ordered by that key, so chi
order is independent of prepared atom order. Each must be SER, CYS, THR or VAL
whose complete heavy graph matches the template (THR/VAL include the CG2
branch) with unique atom names, a blank altloc, no disulfide or other
cross-residue link, no metal within 3 Å of a moving heavy atom, and plausible
mobile bond lengths and angles. The declared `mobile` atoms must equal the
atoms the CA-CB cut moves, retained polar hydrogens included (the CB axis atom
may also be declared and stays fixed). Every bond touching the CB axis or a
moved atom must be a single, non-aromatic bond (the shared template edge set
ignores bond order, so joint admission checks it). Incomplete or ambiguous residues,
omitted moved atoms, non-single-chi tables, more than two residues and
oracle-detected overlaps are rejected before output.
One residue uses `JointSidechainOracle::new` unchanged; two use `new_groups`
with one union strain-pair preparation split per group, so cross-residue pairs
are scored once by the oracle. The scorer stays heavy-atom (XS) only; every
accepted receptor coordinate is rebuilt for the whole prepared graph from the
decoded chi with the shared SC-0 `Chi::rotate`, then must match the scored
heavy coordinates (1e-6 Å), leave fixed atoms bit-identical, preserve every
covalent bond and 1-3 distance, and pass the SC-0 metal-contact and
bond/angle checks, otherwise the candidate is rejected and keeps its rigid
result and spent work. Reports keep the single-group fields (for two residues
they describe the first group; `mobile_prepared_atom_indices` and
`mobile_coords_angstrom` stay the XS-site-only projection, so a retained polar
hydrogen is absent) and add `sidechain_groups` (residue label and
name, chi before/after, prepared indices of every moved atom including
hydrogens) with parallel `sidechain_group_coords_angstrom`, flat to respect the
report parser depth. `scope` names the groups actually set up; with no feasible
candidate it makes no group-count claim. Canonical outputs are not reranked.
Tests rotate the input about each CA-CB axis by the reported chi change and
compare every output coordinate (THR with CG2 and HG1, and SER), and cover
incomplete VAL, omitted HG1, ambiguous residue identity and a zinc within 3 Å.

The CPU CLI path validates each accepted candidate as described above
(coordinate rebuild, bond and 1-3 preservation, SC-0 metal-contact and
bond/angle checks), reports refinement status and spent work per candidate, and
keeps the rigid result when a check fails. `joint-refinement.json` records the
matching receptor group coordinates, including retained hydrogens, and the
candidate identity. Stereochemistry and clash guarantees beyond those checks,
matched-budget comparisons against ligand-only refinement and any later GPU
parity remain open and unmeasured.

## 9. E20-07 — GPU grid optimization (profile-driven)

V1 uses one full immutable grid per receptor member, with exact cache identity containing coordinate/state digest, box/lattice, profile parameters, atom types/charges and numerical mode. Share validated grids across ligands and starts only within matching device/context identity. Cache limits and eviction must honor live leases. Measure peak host/VRAM and cold/warm build/lookup/transfer cost.

For truly additive pair grids, with identical lattice, parameters, atom types/charges and fixed partition:

`G_r(x,a) = G_fixed(x,a) + G_variable,r(x,a)`.

Test full materialized per-member grids vs shared base with dense variable grids vs sparse variable blocks only if profiling supports it. Dense deltas may save generation but not memory (or may increase lookup cost); materializing full grids may be best. Include interpolation/gradient parity and floating-point order tolerances vs independent full builds/direct reference. Contextual type changes require recomputation or prohibit decomposition. Never apply this to non-additive solvent/physics terms without derivation and tests. Cache invalidation includes partition/digest; no approximate sparse cutoff without a separate versioned scientific policy.

Memory model: for full grids bytes = members x active grid channels x nx x ny x nz x bytes/value, plus headers/workspaces/leases. Example only: 81^3 x 16 x FP32 ~32.4 MiB/member, ~519 MiB for 16; actual dimensions/channels and extra allocations measured. Choose resident working set based on credits, not max cardinality. Existing asynchronous preparation/transfer/output queues and multi-GPU scheduling own overlap and resource accounting. Profile receptor-group reuse vs interleaving, tails, H2D/D2H, kernel occupancy/divergence, cold/warm cache, one/many ligands; exact separate grids remain fallback, not CPU fallback.

## 10. E20-08 — Scientific and performance benchmark

Use #31 evidence framework, pinned public fixtures and permissible PLINDER apo/holo paired cases (explicit dataset version/split and mappings; benchmark acquisition only under existing benchmark workstream, not FerrumScore calibration). Separate redocking, cross docking, apo docking; predicted structures optional distinct stratum. Align apo/holo reference only for evaluation and declared docking frame; no target holo ligand coordinates, rotamers or RMSD signals in inference except explicitly labeled oracle controls. Test pocket known vs separately supplied box policy, receptor side-chain disagreement, ring flexibility, ligand size/torsions and difficult chemistry support. Report all failures and denominators, seeds, paired case statistics/intervals and per-stratum results.

| Arm | Receptor members | Ligand reference members | Policy |
| --- | ---: | ---: | --- |
| A | 1 | 1 | Existing random MC + opt00 |
| B | 1 | 4/8 | Same search and solver; seeded vs random |
| C | 4/8 | 1 | Same search and solver |
| D | 4/8 | 4/8 | Equal budget double ensemble |
| E | selected | selected | One bounded adaptive policy |
| F | selected | selected | Ligand-only vs optional joint refinement |
| Oracle | holo reference | matched ligand policy | Labeled diagnostic only |

Start with 2x2 factorial (1/1,1/8,8/1,8/8); compare ensemble sizes 4/16/32 only after main effect and feasible budget. Freeze scoring and search for first comparison; compare MC/LGA/CSA via #43 shared starts separately before expanding ensemble search. Use equal actual objective evaluations and matched end-to-end GPU wall time (include generation/preparation/grid/rank/refine; also report amortized reused-target screening). Distinguish gradient vs energy-only calls, local budget, GPU device time and task latency; do not infer per-task time from aggregate fractions. Report native pose sampling (oracle min symmetry-aware RMSD, Top-1/5/10 <=2 A), ranking gap, PoseBusters/stereo/clash/strain, interaction recovery, valid-complex rate, candidate diversity, throughput, VRAM and CPU/transfer costs. Native side-chain chi recovery optional reference-only measure. Report cold/warm cache separately, one and many ligands, GPU model/driver/kernel revision and real multi-device results. Use pinned Vina/Uni-Dock/MCDock comparators where compatible and separately label differing scoring/budget semantics.

No default promotion without reproducible quality/time Pareto benefit and no regression of declared singleton behavior. Presets fast/balanced/ensemble/accurate/screening/custom are future opt-in UX, not hardcoded unvalidated member counts or promised performance.

## 11. Agent execution order and acceptance

| Increment | Primary ownership / tests |
| --- | --- |
| E20-01 external schema, validation | fd-chem prepared graph + fd-cli resolved request (#22/#30). Valid/invalid mapping, stereo/state/coordinate/digest/fixed-atom and overflow fixtures. |
| E20-02 CPU baseline then GPU scheduling | fd-cli dock/screen, fd-optim scheduler, fd-cuda existing grid/dispatch. Singleton unchanged; 2x2 results vs independent jobs; incompatible grouping rejected; exact grid selection and leases; fixed budget, split/reordered batch, RNG, injected failure and replay. |
| E20-03 rank/output | #32/#34/#36 existing archive/report/finalization. Per-run intra-reference rank inversion regression, equal-score ties, two receptor states with same pose, valid mapping, actual matched receptor output and partial failures. |
| E20-04 generators | Prepared bundling and optional pinned RDKit/Meeko ETKDGv3/MMFF94 ligand conformers are implemented. Automatic receptor generation remains open. |
| E20-05 adaptive | Opt-in bounded equal/adaptive staged policy and terminal pair ledger outcomes are implemented. Quality/performance comparison remains open. |
| E20-06 refinement | Experimental CPU objective and optimizer chart for ligand plus one receptor χ, or two independent single-χ groups, with CPU CLI candidate validation, rejected-work accounting and matching receptor group coordinates in `joint-refinement.json`. Additional stereochemistry/clash guarantees, matched-budget comparison and GPU parity remain open. |
| E20-07 grid performance | #24/#25/#27/#42. Independent/full/delta energies and gradients, cache key changes and active lease lifetime, measured VRAM/lookup/builder evidence. |
| E20-08 evidence | #31. Pinned fixtures, matched work/time, honest failure denominator and quality/throughput frontier. |

E20-01–05 provide an experimental external-ensemble milestone. E20-06 provides CPU joint refinement of one or two single-χ side chains behind an opt-in CLI flag. E20-07 remains profile-driven and E20-08 remains the comparative evidence gate. Baseline #20/41/42 and CUDA gates take precedence. Quality and performance benefits of the generator, adaptive policy and joint refinement remain unmeasured.

### Background references (conceptual; pin revisions and licenses before implementation)

- AutoDock Vina: https://github.com/ccsb-scripps/AutoDock-Vina — independent search and torsion reference control.
- Uni-Dock: https://github.com/dptech-corp/Uni-Dock — GPU batching and multi-conformer workflow comparator.
- RDKit conformer generation: https://www.rdkit.org/docs/RDKit_Book.html — ETKDG optional preparation.
- PLINDER: https://github.com/plinder-org/plinder — paired structural benchmarks; verify exact dataset release and availability.
