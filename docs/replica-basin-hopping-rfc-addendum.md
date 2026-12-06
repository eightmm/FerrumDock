# Multiple search pockets and receptor side-chain members

**Proposed design. Implementation and performance validation are pending.**
2026-12-07. The [replica-exchange basin hopping (RE-BH) RFC](replica-basin-hopping-rfc.md)
defines temperature exchange (R1) and steric Hamiltonian exchange (R2) for
a fixed ligand, receptor and box. This addendum defines two independent ways
to supply those searches with additional contexts. MP-1 gives the existing
CPU docking search a set of user boxes. SC-0 generates rigid receptor members
for the existing ensemble dock. Both can ship independently of R1 and R2.

The single-complex baseline takes one box and a prepared rigid receptor.
WS20 already accepts pre-generated same-chemical-state members, with one
common frame and box per ensemble. SC-0 implements the native receptor
conformer provider proposed in WS29-E. WS29-D owns preparation before SC-0.
The project charter defers joint flexible-receptor refinement and pocket
prediction. [Project charter](../PROJECT.md#product-scope),
[WS20](workstreams/20-double-ensemble-docking.md),
[WS29-D](workstreams/29d-native-receptor-preparation.md),
[WS29-E](workstreams/29e-native-receptor-rotamers.md)

## 1. MP-1 searches explicit pockets

### Request and work allocation

Propose `dock --pocket-set PATH` with a strict ASCII file using the
`fd-pockets-v1` header and one row per pocket. Coordinates are in angstroms
in the prepared receptor's frame. Sizes are full edge lengths.

```text
fd-pockets-v1
pocket primary 12.8,26.5,14.0 14,14,14
pocket alternate 26.0,17.0,16.5 12,12,14
```

Accept 2–8 boxes initially. Use the existing box validator for finite centers,
positive finite edge lengths and representable bounds. Pocket IDs follow
the ASCII ID rules of `fdensemble-v1` and are unique and case-sensitive.
Reject malformed rows, duplicate IDs and identical resolved boxes even
when their IDs differ. Process IDs in lexical order and keep them in
the manifest, work ledger and pose records. Accept geometrically overlapping
boxes and report intersecting pairs. A pocket set supplies the entire
search region configuration, so combining it with `--box-json`,
`--center` or `--size` is a usage error. Legacy single-box requests keep
their entry point and output bytes. [Box and final feasibility contract](search-and-pose-spec.md#5-search-box-validity-and-penalties),
[Ensemble ID rules](../crates/fd-chem/src/ensemble.rs)

The first CLI path takes a prepared receptor and ligand with a single master
seed and uses the current CPU MC search, Vina-form score and opt00. Require
explicit numeric `--exhaustiveness`, `--mc-steps` and `--local-evals`.
Exhaustiveness counts total starts for the request. For `S` starts and
`P` boxes, admit `S >= P`, grant each box `floor(S/P)` starts and grant
one extra to each of the first `S mod P` sorted pocket IDs. Each start
receives the same proposal and local-solve caps. Derive a versioned RNG
substream from the master seed, the length-delimited canonical pocket ID
bytes and the local start ordinal. Hash the ID after validation in its
unchanged case. File row order, worker order and retry attempt do not enter
this derivation. Record the raw file digest separately from the identity
used for planning.
Reject unsupported combinations before dispatch, including ensembles,
multiseed, optional additional refinement and an explicit CUDA request.
The bounded joint experiment with SC-0 belongs to a later slice.

Reserve the entire request's starts, proposals and evaluations by pocket
before dispatch, with checked arithmetic. If a start may initialize up to
`I` times, take `M` MC steps and spend up to `L` evaluations per solve,
reserve `M` proposals, `(I + M) * L` joint evaluations and one additional
direct ranking evaluation for that start's retained candidate. Use the
resolved existing initialization attempt bound for `I`. Keep the same
start, proposal and evaluation ledger when output buffers fill, a search
fails or execution is split. Settle actual work by stage and kind, including
rejections, successful and failed calls, and unused reservations. An
unresolved receipt makes completion incomplete with a known lower bound
on work. Equal policy leaves unused allocations with their original pockets.
At matched work, compare actual receipts as well as configured caps.
[Parent RFC budget contract](replica-basin-hopping-rfc.md#4-implementation-sequence-and-boundaries)

### Grids, feasibility and output

Build one immutable grid per pocket. Retain existing spatial boundary
semantics, including the search-only box penalty and final scored-heavy-atom
feasibility. Grid identity covers coordinate and prepared-graph digests,
state and typing policy, scorer, weights/cutoff, resolved bounds and penalty
policy, spacing and precision. Carry pocket ID alongside the grid key and
the task/RNG identity. A box or receptor coordinate change invalidates the
corresponding grid. The initial CPU path can process pockets serially and
release each grid after its final consumer. Bound the live grid, work state,
retained candidates and output bytes before allocation. Record grid counts,
nodes, estimated and observed memory, build time, reuse and eviction.
[Grid and cache contract](chemistry-and-scoring.md#7-grid-calculation-and-its-derivative)

Distinguish these outcomes in the per-pocket ledger.

- Reject invalid box geometry before the run. A proven fit impossibility
  after admission is a scientific miss with its own status and zero used
  search work. A sufficient proof for a rigid ligand is a distance between
  two scored heavy atoms larger than the box diagonal after expanding by the
  declared final feasibility tolerance on each face. The same bound applies
  to an invariant-distance pair if that invariance is established.
- A valid box can still yield no feasible pose within the reserved work.
  Record a bounded scientific miss, including initialization or final
  feasibility failure and the available boundary violation diagnostics.
  Keep the original box and quotas.
- Record grid, evaluator, cancellation and write failures separately from
  scientific misses. Finish independent admitted work when safe. An
  execution failure marks the request incomplete even if other pockets
  yield poses. An all-miss request publishes its terminal ledger and has
  no successful pose artifact. Reserve output capacity before starting work,
  keep terminal rows unique by stable identity and attempt, and publish
  artifacts through the existing no-clobber and completion contracts.

Keep one best eligible candidate per start for the first slice. Recheck
source-box eligibility and geometry, then score each retained pose directly
with the same Vina-form weights, cutoff and ligand reference. Rank by raw
intermolecular plus intramolecular energy. Exclude per-box penalties, grid
clamping and independently normalized Vina reports from the rank.
Keep the original search score, penalties and reporting fields as
diagnostics. Apply the same receptor-frame symmetry-aware clustering and
global output limit across pockets. If overlapping boxes recover the same
basin, retain the highest-ranked representative, its originating pocket
and the IDs of contributing pockets. Use stable candidate IDs with the
pocket ID as part of the deterministic tie order.
[WS20 common-reference precedent](cli-and-artifacts.md#external-double-ensemble-dock-experimental-wave-o18)

A versioned multi-pocket manifest identifies the request, pocket-set digest,
resolved boxes, overlap pairs, prepared input and grid digests, policy,
backend, precision, master seed, logical starts, work reservations and
receipts, failure status, direct ranking definition and artifact references.
Per-pocket rows report outcome, actual work, timings and score/feasibility
diagnostics. Pose rows carry candidate ID, source pocket, contributing pocket
IDs and common score. Publish pocket identity with poses and their output
mapping. Use Parquet only if its existing versioned schema can carry and
validate this provenance. Otherwise reject `--parquet-dir` for MP-1 and
document the dataset gate. [Output and failure contract](cli-and-artifacts.md#5-failure-cancellation-and-output-integrity)

### RE-BH experiments

The existing CPU search is the first CLI consumer. R1's `rebh_swap` and
`rebh_noswap` are opt-in benchmark/example arms with no production CLI
extension from R1. A later harness run assigns whole ladders to each pocket
under the request's pre-reserved total cap. Freeze ladder counts and caps
with at least one complete ladder per admitted pocket in each replica arm.
Report how that total compares with the parent's single-pocket 16-start
protocol. Pair swap and no-swap with the same ordered starts, temperatures,
quotas and scoring. Each pocket owns its grid and independent ladders.
Exchange stays within one pocket, receptor member and ladder. If R2 is
evaluated here, soften and perform its counted cross-evaluations within
that same context. Pool only qualified reference results. Cross-pocket
walker exchange is outside this design.

Try one successive-halving ablation only if equal allocation demonstrates
a measurable search dilution with multiple boxes. Give every box an equal
broad pass, then advance the top half by common direct score at a fixed
barrier. Pre-reserve both stages, freeze the rounding and tie rule on
development data, and record pruned pockets distinctly from failures and
misses. Compare against equal allocation with the same total cap and final
ranking rule.

## 2. SC-0 prepares fixed-backbone receptor members

### Input and residue selection

Propose a native `receptor-sidechains` command over one validated prepared
receptor. Take `--receptor receptor.fdmol`, `--state-id ID`, `--frame ID`,
`--center X,Y,Z`, `--size X,Y,Z`, `--seed N` and `--out-dir NEW`.
This runs as a separate preparation step before docking and works offline
without a chemistry adapter. Group by stable chain, residue number,
insertion code and residue identity in the PDBQT records. Resolve atom
names and retained hydrogen parents through the prepared serial map and
authoritative bond graph. Preserve the input state, atom order, backbone,
types and charges, including retained H identity and the status of every
water, cofactor and ion.

For the pilot, sort residues by minimum side-chain heavy-atom distance to
the closed box, breaking ties by canonical residue identity. Consider
distances up to 6 Å and select up to eight eligible residues. The WS29-E
development ranges are 6–8 Å and 4–16 residues. Report shortfalls and
any skipped residue with its reason. Eligibility requires complete named
heavy atoms for the residue, determinate chi axes and a supported graph.
Exclude Pro, disulfide Cys, residues with ambiguous records or missing
atoms, and covalent or metal-associated contexts. Treat cross-residue bonds
from a proposed moving subtree as an exclusion reason. Identify prepared
metal sites through the validated element and XS type, and conservatively
skip a residue if any potentially moving heavy atom is within 3 Å of one
of those sites in the input. Apply the same inclusive distance check to
trial coordinates and recheck it after PDBQT rounding. Reject trials that
enter that region. Record the
metal and atom IDs for each exclusion. Leave excluded atoms in place.
Use only the input receptor, declared box and receptor-side criteria. Holo
ligand poses, alternate holo chis and ligand identities are unavailable
to the generator.

### Rotamer source and packing

Use Richardson Lab Top8000 rotamer central values, pinned to commit
`7b0c33dd2885380f44c49ede639d84d5e87abad9`. Credit the Richardson Lab
at Duke University and cite Hintze BJ, Lewis SM, Richardson JS and
Richardson DC, “MolProbity's ultimate rotamer-library distributions for
model validation,” *Proteins* 84(9), 1177–1189 (2016),
DOI `10.1002/prot.25039`. Vendor the verified 18 CSVs at implementation
with the upstream readme, CC BY 4.0 license and SHA-256 sums. Keep
the original data bytes, test the digests and validate CSV schema,
finite angles, residue coverage and frequency fields. Add the attribution
to the third-party notices and the generated manifest. The manifest
records `richardson-top8000@7b0c33dd2885380f44c49ede639d84d5e87abad9`
and `CC-BY-4.0`. Repository licensing decision D-015 remains open.
[Pinned Top8000 data](https://github.com/rlabduke/reference_data/tree/7b0c33dd2885380f44c49ede639d84d5e87abad9/Top8000/Top8000_rotamer_central_values),
[Upstream data license](https://github.com/rlabduke/reference_data/blob/7b0c33dd2885380f44c49ede639d84d5e87abad9/Top8000/Top8000_rotamer_central_values/LICENSE),
[Hintze et al.](https://doi.org/10.1002/prot.25039),
[Project licensing decision](open-decisions.md)

Interpret each supported row as an absolute chi tuple and convert its
angles from degrees to radians at load time. Retain the input rotamer,
wrap angles periodically and use frequencies only as proposal weights.
This owner decision sets the SC-0 pilot library. Its central values have
no phi/psi conditioning, which limits what the generator can distinguish
between backbone contexts. Defer Dunbrack BBDep2010 to an optional
user-supplied table workflow after a separate terms and interpolation review.
Keep the Dunbrack data and crate outside the default build and downloads.
[Dunbrack BBDep2010](https://dunbrack.fccc.edu/lab/bbdep2010)

Resolve chi definitions by supported residue atom names and validate
every axis and moving subtree against the graph, including retained H.
Rotate proximal chis before distal chis about their updated anchors. Stop
a candidate if rotation would move backbone or another residue, cross a
cycle, alter a bond or stereochemical state, or require heavy-atom repair.
For the pilot, start from the input rotamer assignment. Use a seeded
bounded coupled walk of up to 128 candidate trials, proposing the next
rotamer at one selected residue per trial on the current assignment. Score
against all other current residue choices, keep each valid trial eligible
for retention and retain a deterministic diverse set of at most eight
members including the input. Choose a residue uniformly, propose its
input tuple with probability 1/8 or draw a table tuple by within-residue
frequency. Apply log-domain Metropolis acceptance at a packing-score
scale of 1.2 kcal/mol to nonclashing trials. Record no-op proposals as used trials. Reserve the
original member first. Sort eligible alternatives by packing score and
stable proposal ordinal and retain a tuple only if at least one wrapped
chi differs by 15° or more from each retained member. Drop duplicate
serialized coordinates. Cap pair visits and retained coordinates
before allocation.
Keep actual members and record shortfall when fewer states qualify.

The packing criterion uses existing XS/Vina weighted repulsion and a
hard nonbonded heavy-atom clash screen at the existing bundle builder’s
1.0 Å near-coincidence cutoff. Include mobile–fixed and mobile–mobile pairs
exactly once and use the authoritative
1–2, 1–3 and 1–4 graph exclusions. The ligand intramolecular exclusion helper
also removes same-rigid-fragment pairs, so use the explicit bond-distance
map for receptor packing. The criterion is a receptor steric screen.
Keep it out of the ligand docking rank and preserve frequencies only as
proposal priors. [Prepared graph and exclusions](../crates/fd-chem/src/molecule.rs),
[Existing Vina pair terms](../crates/fd-scoring/src/lib.rs)

### Serialization and ensemble docking

Write a bundle with the unchanged reference, distinct member PDBQT/sidecar
pairs, one `fdensemble-v1` manifest and machine-readable generation
provenance. Update only moved PDBQT coordinate fields and the corresponding
sidecar file/digest references. Preserve unmoved records, atom ordering
and all other fields. PDBQT coordinates have 0.001 Å precision. Verify
geometry before rounding, bound rounding error after decoding, and
validate serialized same-state chemistry, mapped geometry and fixed
positions through the existing loader. Emit one `mobile <canonical-id>`
row per canonical receptor atom whose serialized coordinates change in
any retained member, including moved H. Resolve each ID through every
member's `atom` map and keep every undeclared atom fixed. Record per-member
IDs, library pin and digests, source hashes, declared state/frame/box,
generator and seed policy, selected and skipped residues, original and final chis,
mobile atom map, packing criterion and value, proposals, rejections and
serialization policy.

Pass the generated receptor manifest to existing
`dock --receptor-ensemble` with a compatible prepared
`--ligand-ensemble` in the same frame and box. Each member stays rigid
throughout search and retains its own coordinate-derived grid identity.
Equal ensemble allocation uses a total request cap across members.
In an RE-BH benchmark, a member is an outer search context with its
own ladders. Apply the existing matched-receptor direct rank across
members and retain the matching receptor with each ligand pose. This
empirical rank omits receptor conformational energy. Record member
generation separately from docking work and include both in end-to-end
timing. [Existing ensemble inputs, allocation and scoring](cli-and-artifacts.md#external-double-ensemble-dock-experimental-wave-o18)

## 3. SC-1 tests exchange between receptor members

After SC-0 demonstrates value and counted R2 destination evaluation is
validated, consider one CPU hypothesis using same-state receptor members.
Admit slots only when they share the exact ligand member, canonical atom
map, chemical state and pose chart, plus the same scorer profile, weights,
cutoff, precision, grid spacing, constraint and box policies, bounds and
coordinate frame.
Receptor members share the same canonical receptor map, graph and
chemical state. Member identity, receptor coordinates and the resulting
grid are the only differences in the slot objectives.

Order members by canonical member ID. Freeze one member per slot and
one common temperature. Use identical members and starts in the
independent no-swap control. After each full epoch of eight logical
proposal rounds, attempt exchanges in disjoint adjacent pairs, using
`(0,1), (2,3), …` in even epochs and `(1,2), (3,4), …` in odd epochs, starting with epoch
zero. An independent versioned exchange RNG uses the logical request,
ladder, epoch and pair IDs. Leave slot proposal RNG draws unchanged
when exchange is toggled. Skip exchange on partial or cancelled epochs.
Stage proposals for disjoint pairs and check cancellation before publishing
the epoch's swaps. Record skipped edges and any already consumed work.

Both grids must be available with valid leases for the entire
transaction. For poses `x_i` and `x_j`, score `x_j` under
member `i` and `x_i` under member `j` at unchanged coordinates
before testing acceptance. Use the parent RFC's four-energy expression
with the two destination values and the two cached local values.
Reserve and charge both cross-evaluations from the fixed cap and
recheck destination eligibility. If either fails, preserve both states
and settle work already spent. On acceptance, move the two poses and
destination energies atomically. Member IDs, grid ownership, quotas
and RNG streams stay in their slots. Later local solves start with
fresh optimizer state and output candidates qualify under the actual
destination receptor.

Test this axis independently of temperature ladders or steric softening.
Measure swap cost and memory for simultaneous member grids against SC-0
independent searches. This is a basin-hopping proposal under fixed
receptor members. Joint continuous receptor–ligand optimization stays
deferred. [R2 exchange and output rules](replica-basin-hopping-rfc.md#r2-hamiltonian-exchange-steric-only),
[WS20 flexible refinement gate](workstreams/20-double-ensemble-docking.md#8-e20-06--selective-flexible-refinement-and-fixed-parameter-physics)

## 4. Benchmark and decision gates

Extend the existing [search-policy harness](../crates/fd-cli/examples/search_policy_bench.rs)
and [comparison runner](../benchmarks/search_policy_comparison.py) under the
[paired benchmark protocol](../benchmarks/search_policy_protocol.md). The
four original fixtures support smoke tests. Freeze dev/held-out splits by
target family, exact prepared inputs and hashes, pocket definitions, seeds
(at least five paired seeds for the added strata), actual work accounting
and matched wall-time plans before evaluation. The panel should include
at least six multi-pocket targets with a plausible alternate site and at
least six aligned apo/holo or alternate receptor pairs. Treat these as
initial strata and report intervals across independent target groups.
The parent RFC's larger held-out target requirement still governs
promotion. Freeze acceptance thresholds after development feasibility
and before held-out runs.

- **MP hypothesis.** Under the same total starts and measured end-to-end
  allowance, an explicit pocket set recovers the correct pocket and
  native pose more often than a declared single-box baseline without
  site labels. Include a broad enclosing-box control and a true-site-only
  oracle to diagnose search dilution. Freeze the declared boxes,
  plausible decoy site and ground-truth site before running. Define
  pocket accuracy by whether the top-ranked pose meets the true box's
  geometry rule. Report originating pocket separately and report
  ambiguous overlap where the pose fits several boxes. Separate
  missed sampling from a correct-site candidate outranked by a decoy.
  Drop adaptive allocation if it fails to improve equal allocation
  or biases away from correct pockets.
- **SC hypothesis.** With matched total docking effort and end-to-end
  allowance, generated members improve apo/cross-docking native-basin
  recovery relative to a rigid apo singleton. Include a supplied ensemble
  as an external control and holo redocking as a paired baseline.
  Freeze receptor alignment and use holo coordinates, ligand identity
  and evaluation-only mobile residue labels only for assessment. Record
  reference chi changes greater than 30° within 6 Å of the holo ligand
  and compare periodic chi recovery after search. Separate sampling,
  ranking and validity outcomes, and drop generated members from the
  proposed search path if their gain fails to cover generation and
  grid costs. Drop SC-1 if independent members match its quality/time
  performance or if cross-evaluation invalidates the budget or memory gates.

For both strata report direct receptor-frame and validated symmetry-aware
Top-1/Top-9 RMSD success at 2 Å, best sampled eligible RMSD, distinct basins,
validity, rank loss, per-target and stratum breakdowns, and all failed
seeds and preparations in their declared denominators. Measure
first committed result, total time, throughput, grid builds and costs,
peak host RSS and artifact bytes. Report work by kind and stage, including
packing trials, cross-evaluations and reference ranking. Measure device
memory only in a separately qualified hardware experiment. Compare
R1 swap/no-swap and R2 soft/exchange on matched fixed contexts after
their own gates. Reuse the parent protocol’s 15% final reference work
reserve for matched RE-BH experiment arms. Combine pockets and generated members only after the
isolated mechanisms justify their added work and memory.

Use the parent RFC's proposed decision margins. Advance a mechanism only
with a paired 95% interval excluding zero for an improvement of at least
5 percentage points in Top-1 or sampling at matched end-to-end time and
non-inferiority of the other outcome (lower bound above −2 points), or
at least 15% lower median matched-quality time with both outcomes
non-inferior by that margin. For MP also require pocket-accuracy
non-inferiority for same-pocket-set policy comparisons. Require exact
work and failure accounting, bounded resources, and geometry validity.
Keep simpler controls when the thresholds fail. Add independent targets
if intervals are inconclusive. [Parent experiment and promotion criteria](replica-basin-hopping-rfc.md#6-frozen-staged-experiment-and-decision-gates)

## 5. Implementation slices and verification

| Slice | File ownership and approximate size | Required verification and primary risk |
| --- | --- | --- |
| MP-1 CPU CLI | Medium. `fd-cli/src/dock.rs` for opt-in dispatch and existing prepared CPU search, a pocket-set module for parsing/planning, and existing output code for typed receipts and versioned multi-pocket artifacts. Reuse the WS20 direct-selection primitives where compatible. | Two-pocket synthetic success, overlap/dedup, duplicate and invalid boxes, geometric impossibility versus bounded miss, deterministic quota remainder and receipt reconciliation on failure, and a 3PTB run with a declared decoy box. Compare single-box outputs byte-for-byte and verify explicit CUDA rejection. Risks are hidden work multiplication and out-of-box or distorted cross-pocket rank. |
| MP-1 research arm | Small after the research R1 controller and MP planning are available. Extend `fd-cli/examples/search_policy_bench.rs` and `benchmarks/search_policy_comparison.py`. | Fixed-work traces for identical starts in swap/no-swap, exact reservation including rank, and stable pocket IDs when order or batching changes. Risk is comparing added starts with a fixed-budget control. |
| SC-0 generator | Medium. Add a receptor side-chain module and embedded table data under `fd-chem`. Use the existing `fd-scoring` pair criterion and `fd-cli` for the new command, bundle publication and notices. Reuse `fdensemble-v1` loader and writers. | Test table parsing and digest checks, wrapped chi and moving subtrees including H, bond lengths/angles and chirality, unchanged fixed atoms and annotations, deterministic quota settlement, metal exclusion before and after rounding, and PDBQT/sidecar round-trip validation. Run generated members through CPU ensemble docking on 3PTB and 1STP. Risks are hidden graph/state changes and confusing a packing screen with physical receptor energy. |
| SC-1 gated experiment | Medium to large. Extend the existing `fd-optim` replica controller and counted objective adapters. Reuse ensemble grid ownership and the benchmark harness. | Verify exact compatible slot identity, disjoint even/odd edges, cancelled and partial epochs, replay across physical batch splits, and proposal RNG independence from exchange. Check four-energy algebra, destination caches, grid lifetime and atomic failure on denied, invalid or partial cross-evaluation. Compare equal-work independent member runs. Risks are extra grid residency, cross-score cost and rank/strain confounding. |

Check the landed counted-work interfaces before coding. MP-1 CLI and SC-0
can use the mainline baseline and require no research-branch dependency.
Apply the pinned Rust 1.85.1 formatting, offline clippy and workspace tests
plus the affected CLI and example tests. Add measured evidence before
considering wider scorer/backend support or any default changes.
[Repository verification contract](../AGENTS.md)
