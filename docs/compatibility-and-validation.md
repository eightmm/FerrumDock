# Compatibility and validation specification

Status: proposed gates; current evidence covers CPU reference components, versioned crystal-pose comparisons for Vina and Vinardo 1.2.7 ([section 9](#9-fd-00304-stored-vina-reference-comparison), [9.2](#92-vinardo-127-crystal-pose-comparison)), GPU 8 A cutoff residual root-cause verification ([9.3](#93-gpu-grid-8-a-cutoff-residual-root-cause)), single-complex CPU/CUDA docking runs ([section 10](#10-phase-c-end-to-end-docking-observations-3ptb-and-10gs-2026-12-02)), the four-complex FD-009 Blackwell measurements ([section 11](#11-fd-009-four-complex-cuda-docking-and-grid-observations-2026-12-02)), and the FD-008.04 pinned `vina 1.2.7` vs CUDA docking comparison ([section 12](#12-fd-00804-pinned-vina-127-vs-ferrumdock-cuda-comparison)). Updated 2026-12-02.

This document defines what “compatible,” “correct,” and “faster” must mean for FerrumDock. It complements [benchmarks.md](benchmarks.md) rather than replacing its workload/timing protocol. Current executed checks are recorded in [bootstrap-validation.md](bootstrap-validation.md), and canonical unfinished work is tracked in [implementation-backlog.md](implementation-backlog.md).

## 1. Current support versus target compatibility

| Area | Current support | Target to validate |
| --- | --- | --- |
| PDBQT atom fields | Strict atom records and whole `fdmol-v1` ligand/rigid-receptor documents | Further input formats and preparation profiles |
| AD4/XS types | Explicit registries and contextual assignment from a declared graph (`vina-xs-bb64e5e-v1`) | Upstream agreement of assigned types on declared preparation profiles |
| Pair energy | Independent FP64 five-term Vina reference | Pinned upstream formulas/settings over supported typed pairs |
| Molecular objective | CPU direct objective, exclusions and score-only/docking reporting forms | Per-term and gradient references from a pinned upstream |
| Grids | CPU FP64 trilinear `ReceptorGrid` and its derivative; device grid builder (FP64 accumulation, FP32 inputs/storage) matching FP32-input CPU FP64 to `1.9e-6` (`<= 4.4e-3` vs unrounded FP64 inputs from 8 A cutoff quantization); `grid` totals are 0.31-0.67 kcal/mol above `direct` (Vina 1.2.7 `no_refine=True` maps show +0.32 to +1.21 kcal/mol `inter` offset too) | Finer-spacing / higher-order interpolation or post-search direct rescoring |
| Geometry gradients | CPU rigid/torsion transforms, projection and fixed local chart | CPU/CUDA agreement |
| Local optimization | CPU `opt00`-`opt03` on the molecular objective through `FixedChartObjective`; CUDA FP32 `opt00`-`opt03` | Wider matched-start CPU/CUDA comparison; FD-009 compares only the CUDA variants |
| Search/docking | Experimental single-complex (`dock`) and single-device batch (`screen`) Monte Carlo + local search, CPU and CUDA; Vina and Vinardo analytic scoring; FD-008.04 pinned `vina 1.2.7` comparison on 4 complexes (`3ptb`, `1stp`, `1hsg`, `10gs`, 3 seeds) | Larger datasets (`CASF-2016` / `PDBbind`), GNINA/Uni-Dock executables (not installed), multi-GPU, OOM matrix |
| CUDA | Pair/grid evaluation, device grid builder, `opt00`-`opt03` local optimizers and CUDA docking; live runs on one RTX PRO 6000 Blackwell (CC 12.0) | Other GPU architectures, multi-GPU, resource-exhaustion/OOM matrix |
| Upstream replacement | Not established | Precisely scoped version/preparation/feature compatibility report |

The authored atom-record fixture and synthetic quadratic/Rosenbrock tests are development evidence. They are not measured docking accuracy or GPU performance evidence. The four [prepared RCSB complexes](../fixtures/pdb_complexes/README.md) (10GS, 3PTB, 1STP, 1HSG) are inputs with stored Vina (and test-embedded Vinardo) crystal-pose scores; they are also the docking inputs of sections 10 and 11, whose poses are not accuracy evidence. Registered atom labels and planned CLI options do not expand the support matrix by themselves.

## 2. Compatibility profiles

Define a profile before assembling reference outputs. A profile names the source revision, preparation pipeline, input subset, typing rules, score parameters, grid policy, precision, box/boundaries, optimizer/search settings, and reporting mode. A result may agree within one profile and be unsupported in another.

Initial source anchors are listed in [references.md](references.md):

| Comparator | Purpose | Initial inspected source |
| --- | --- | --- |
| AutoDock Vina | Pair/type/exclusion/reporting semantics | `bb64e5e26b520569a86360d69248069b5e665b3f` |
| GNINA with CNN disabled | Empirical full-docking baseline | `0002d8b59bbc62aa1d1ff165cacc79e76b0d4452` |
| Uni-Dock | GPU empirical performance/quality comparator | `ebde3b4a22c8b2c7b26e523cc15109aab815be21` |
| Vina-GPU 2.1 | Additional GPU/optimizer comparison | Pin the exact executable/source revision when running |

These inspected revisions are anchors, not benchmark executions or permanent requirements to ignore later releases. A report using a different revision must record it and review relevant behavior changes. Compare Uni-Dock's paired-batch mode for the independent-complex workload instead of assuming all tools can only process one receptor at a time.

Strict parser differences are allowed when declared. For example, FerrumDock requires a partial-charge field where the pinned upstream parser can substitute zero for a blank field. Such a profile is intentionally stricter; it must not be described as accepting every upstream input unchanged.

## 3. Layered validation

### V1 — Parsing and identity

Test field slices, complete trailing type tokens, finite numbers, record/container restrictions, duplicate serial handling, and unsupported types. Verify the input atom map survives parsing, normalization, bucketing, and output. Include deliberate invalid cases; accepting malformed input is not a compatibility advantage.

Expected diagnostics should identify the input location and failing concept. Avoid tests that only match a generic failure while allowing the parser to misclassify an atom. Whole-file structural support needs its own tests beyond per-record inspection.

### V2 — Chemistry and typing

Use prepared graphs with known bonds/hydrogens and expected AD4/XS assignments. Cover carbon polarity, N/O donor/acceptor combinations, sulfur distinctions, supported halogen/metal categories, and unsupported chemistry. Formal/partial charge and hydrogen handling must remain traceable.

If upstream and FerrumDock disagree, compare normalized graph and preparation first. A score difference caused by missing donor hydrogen should not be “fixed” by loosening floating-point tolerances. See the golden-fixture groups in [chemistry-and-scoring.md](chemistry-and-scoring.md#9-golden-fixtures-and-completion-gates).

### V3 — Pair terms and molecular membership

Compare each unweighted term, weighted sum, and derivative over distances and enabled/disabled type combinations. Test swap symmetry and equal/opposite Cartesian gradients. Separately test cutoff/kink policy; a smoothed alternative is a changed profile.

For molecular objectives, verify pair membership before aggregate energy: self/duplicate exclusions, 1–2/1–3/1–4 handling, fixed-distance pairs, and receptor/ligand associations. A matching total from compensating missing/extra terms is not sufficient evidence.

### V4 — Grids and coordinate derivatives

Check grid nodes, known constant/linear fields, cell interpolation, spacing units, out-of-grid behavior, cache invalidation, and derivatives of the same interpolated energy. Separate direct-potential approximation error from CPU/GPU implementation error.

Validate rigid motion and torsion transforms before testing energy gradients. Then check Cartesian derivatives and `J^T g_X` separately, using the same quaternion retraction and angle wrapping as the optimizer. Derivatives are energy gradients; a force-vector sign convention must not leak into the interface.

### V5 — Local optimization

Start with identical prepared poses, objective, precision policy, line-search rules, and budgets. Compare valid final energies/gradient norms, termination reasons, evaluation counts, failed trials, and runtime. Keep unsuccessful starts in the result denominator.

Bitwise step trajectories are not a general CPU/GPU requirement. Small arithmetic changes can alter a threshold decision. Investigate systematic convergence or basin changes, and define an allowed difference through a frozen validation report. A looser energy target cannot be introduced after inspecting which implementation it favors.

### V6 — Global search and reported outputs

Define matched starting distributions and independently declared seeds. Compare multiple runs on the same task set. Record chain length/count, mutation/acceptance policy, local work, and retention/diversity rules; a similarly named `exhaustiveness` option does not establish equal effort.

Validate the reported score separately from the search objective, including intramolecular reference choice and effective torsional normalization. Preserve named score components, atom identity, coordinate frame, and termination/failure status in exported results.

### V7 — Device execution and deployment

Test unavailable device/runtime, incompatible input layout, allocation capacity, per-pose numerical failure, failed launch/completion, and cancellation/partial output. CPU CI cannot satisfy these gates. Use the resource and completion contract in [cuda-backend-spec.md](cuda-backend-spec.md).

Test recoverable nonfinite trial rejection separately from invalid initial/accepted state or asynchronous job failure. Verify that retries, compaction, and batch-width changes preserve logical task/trajectory identities without double-counting candidates or completed work. Record spent retry time even when an incomplete attempt is superseded. A full-state resume and a complete restart are different operations; neither may be inferred from a saved coordinate file.

## 4. Numerical error policy

For scalars, use a mixed comparison such as:

`|candidate - reference| <= absolute_tolerance + relative_tolerance × max(|reference|, |candidate|)`.

This handles near-zero reference values without dividing by zero or magnifying meaningless relative errors. For vectors, report both componentwise maximum error and a norm-based error with the chosen scaling. Do not hide one bad coordinate in a mean over many atoms.

The following are **starting values to investigate**, not frozen release thresholds or proof that the code already meets them:

| Comparison on small, well-conditioned fixtures | Provisional absolute tolerance | Provisional relative tolerance |
| --- | ---: | ---: |
| Independent FP64 analytic pair value | `1e-12` kcal/mol | `1e-10` |
| FP64 analytic derivative versus central difference | `1e-6` in that derivative's units | `1e-4` |
| FP32 CUDA versus FP64 CPU pair value | `1e-5` kcal/mol | `1e-4` |
| FP32 CUDA versus FP64 Cartesian pair gradient | `1e-4` kcal/(mol·Å) | `1e-3` |

The first row assumes equivalent formulas and ordinary finite input, not upstream grids/lookup approximations. Pair-level thresholds cannot be reused blindly for an entire molecule with many summed interactions. Calibrate aggregate energy, projected gradients, and optimizer sensitivity by molecule size, cancellation, geometry, and precision. Record maximum/quantile errors, not just pass counts.

To freeze a threshold, state the fixture domain, reference, error distribution, worst cases, and impact on optimization/pose results. Review any subsequent change with that evidence. A tolerance change must not mask an atom-typing, unit, pair-membership, or derivative error.

### Finite-difference procedure

For an ordinary scalar parameter, compare the analytic derivative with `(E(q+h)-E(q-h))/(2h)`. A useful initial FP64 step sweep is `h = 1e-4, 1e-5, 1e-6` in the parameter's declared units; choose from a stable error region rather than a single favorable step. Translate those perturbations through the actual molecular retraction for angles and orientation.

Keep smooth derivative fixtures away from exact kinks, zero-distance singularities, grid-cell boundaries, and steps that cross the hard cutoff. Maintain separate boundary fixtures that check the declared one-sided/branch behavior. Excluding a nonsmooth point from a derivative comparison does not remove the need to validate its behavior.

## 5. Reference fixtures and provenance

Use authored small fixtures first: a rigid fragment, one torsion, known donor/acceptor pairs, excluded internal pairs, and a small grid with an analytic field. Expected intermediate values should be inspectable. Record the producing command/tool or independent calculation for each golden result.

External molecular structures require dataset identity, access/license terms, source identifiers, preparation tool/version/options, content hashes, atom maps, and redistribution decisions. Public download availability alone is not a redistribution license. Do not automatically download or commit a large benchmark dataset as part of this documentation task or the default test suite.

Preserve the unmodified source input hash and the prepared/normalized hash separately. Capture any deletion/addition of hydrogens, protonation/tautomer selection, charge assignment, alternate-location selection, waters/ions, and reference-frame change. Keep private or nonredistributable inputs outside the repository and reference authorized artifact locations.

Golden outputs should pin upstream code/build as well as inputs. A changed golden result requires an explanation identifying intended science changes, fixed bugs, or upstream differences. Re-running a changed implementation to overwrite all expected values is not validation.

## 6. Reproducible baseline execution

Each actual benchmark must include executable/source hashes, compiler flags, device/CPU details, input preparation, complete argument list, seeds, timing boundaries, and output/artifact checksums. Store the literal argument vector or a script with safe quoted paths, not an informal prose approximation.

The examples below are **templates only**. Angle-bracket placeholders must be replaced and options verified against the pinned executable's help. They are not claimed to have been run and do not define matched search effort:

```text
gnina --receptor <prepared-receptor.pdbqt> --ligand <prepared-ligand.pdbqt>
      --cnn_scoring none --scoring vina
      --center_x <x> --center_y <y> --center_z <z>
      --size_x <sx> --size_y <sy> --size_z <sz>
      --cpu <threads> --seed <seed> --exhaustiveness <declared-effort>
      --out <output.sdf>

unidock --paired_batch_size <declared-batch-size>
        --ligand_index <prepared-paired-input.json>
        <all-other-version-specific-scoring-search-and-output-options>
```

Archive how the paired-input JSON was prepared and which receptors/grids each ligand used. Tool setup and failures belong in the report. FerrumDock's current `plan` output is not a benchmark invocation; a real supported docking command is an FD-008 deliverable.

## 7. Scientific quality and comparison policy

Predeclare success metrics and dataset selection before tuning performance. For RMSD, state heavy-atom selection, atom mapping/symmetry, coordinate alignment, threshold, and candidate rank. Report Top-1 and explicit Top-k separately, and include pose geometry/chemical validity plus failures and unsupported cases.

Use two complementary comparisons from [benchmarks.md](benchmarks.md): quality achieved within a fixed wall-time budget, and time needed to reach a fixed quality target. A fixed evaluation budget is a useful additional algorithm ablation. It is not a replacement for wall time and cannot make different preparation or objectives comparable.

Use the same complex-level task set and predeclared seed set when possible. Report per-complex variation and an appropriate uncertainty summary. No favorable-seed selection, omission of timeouts, or silent reduction of hard ligands. Unsupported cases should be counted and separately characterized, with the main denominator and inclusion policy explicit.

Interpret completion with the lifecycle in [cli-and-artifacts.md](cli-and-artifacts.md). A normally exhausted search budget is not necessarily an operational failure; local convergence is a separate outcome. Cancellation and mixed-task partial completion must not be reclassified as full completed effort because a valid pose happened to be retained. Preserve attempt histories and distinguish requested effort, successfully completed effort, and total compute spent.

For early local/GPU prototypes, report the absence of end-to-end docking outcomes honestly. They can pass a component gate without being described as a production docking result.

## 8. Completion evidence and promotion gates

| Canonical area | Required validation artifact |
| --- | --- |
| FD-003.01 | Explicit pair/exclusion fixtures with expected memberships |
| FD-003.02 | Direct molecular objective and reported-score/reference fixtures |
| FD-003.03 | Grid energy/derivative/boundary validation and direct-grid error study |
| FD-003.04 | Versioned upstream profile and scoped numerical comparison report |
| FD-004.04 | CPU/CUDA numerical and device-error validation on real hardware |
| FD-005 | Reproducible prototype measurements and justified proceed/revise/pause decision |
| FD-008 | Real output/integration validation plus full docking-quality baseline |
| FD-009 | Isolated optimizer comparisons with the baseline retained |
| FD-010–011 | Saturated batches, paired complexes, and multi-GPU results including host costs |

Every gate records commands actually run, artifact locations/hashes, pass/fail and unsupported cases, numerical policy, and remaining limitations. If a GPU or an upstream binary was unavailable, state that the relevant gate is unexecuted. Mocked driver tests may validate wrapper behavior but cannot replace actual kernel measurements.

The permitted release claim is the narrowest one supported by these artifacts: reference component, experimental molecular execution, validated GPU component, or a specified compatible docking profile. No single passing test or headline throughput number establishes all four.

## 9. FD-003.04 stored Vina reference comparison

Date: 2026-12-02. This is a **partial** FD-003.04 report: three score values at
one pose per complex. It does not establish Vina compatibility.

### Profile and method

- Reference: `vina_reference.json` `score_only` (`total`, `lig_inter`,
  `lig_intra`), produced by the PyPI package AutoDock Vina 1.2.7 (`sf_name
  vina`, seed 0, `compute_vina_maps` with default spacing, `no_refine=False`)
  and stored with three decimals. Vina was **not** re-run for this report.
  Whether that package corresponds to the formula pin
  `bb64e5e26b520569a86360d69248069b5e665b3f` was not checked.
- Same inputs: `prepare.py` gives Vina the committed `receptor.pdbqt`,
  `ligand.pdbqt` and `box.json` center/size. FerrumDock reads those PDBQT files
  through the `fdmol-v1` manifests, which add the declared bond graph used for
  XS typing and exclusions. Vina derives its own connectivity and types; they
  were not compared atom by atom.
- FerrumDock: crystal identity pose, FP64, analytic five-term pairs with the
  8 A hard cutoff, `ScoreOnly` reporting. `direct` evaluates receptor-ligand
  pairs analytically; `grid` interpolates them at 0.375 A. Intramolecular pairs
  are analytic in both. Box stiffness 1000; every box penalty is zero.
- Test: `crates/fd-chem/tests/real_pdb_scoring.rs`. It asserts FerrumDock's
  accounting, finiteness and zero penalty, and only prints the Vina difference.

```bash
cargo test -p fd-chem --test real_pdb_scoring --locked --offline -- --nocapture
```

### Observed values (kcal/mol)

Differences are computed from unrounded FerrumDock values.

| Complex | Term | direct | grid | Vina | direct − Vina | grid − Vina | grid − direct |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10GS | inter | -12.3307 | -11.3122 | -12.328 | -0.0027 | 1.0158 | 1.0185 |
| 10GS | intra | -1.5632 | -1.5632 | -1.564 | 0.0008 | 0.0008 | 0.0000 |
| 10GS | total | -6.6737 | -6.1224 | -6.672 | -0.0017 | 0.5496 | 0.5512 |
| 3PTB | inter | -6.1459 | -5.8015 | -6.145 | -0.0009 | 0.3435 | 0.3444 |
| 3PTB | intra | -0.0435 | -0.0435 | -0.043 | -0.0005 | -0.0005 | 0.0000 |
| 3PTB | total | -5.8064 | -5.4810 | -5.806 | -0.0004 | 0.3250 | 0.3254 |
| 1STP | inter | -9.7493 | -9.0166 | -9.742 | -0.0073 | 0.7254 | 0.7327 |
| 1STP | intra | -0.1864 | -0.1864 | -0.186 | -0.0004 | -0.0004 | 0.0000 |
| 1STP | total | -7.3773 | -6.8229 | -7.372 | -0.0053 | 0.5491 | 0.5544 |
| 1HSG | inter | -19.2815 | -18.3745 | -19.271 | -0.0105 | 0.8965 | 0.9070 |
| 1HSG | intra | -1.6747 | -1.6747 | -1.674 | -0.0007 | -0.0007 | 0.0000 |
| 1HSG | total | -10.9555 | -10.4402 | -10.950 | -0.0055 | 0.5098 | 0.5153 |

| Complex | Receptor / ligand XS sites | Intra pairs | N_eff | FerrumDock divisor | Vina `lig_inter/total` | Closest ligand-heavy to receptor heavy / H (A) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 10GS | 3262 / 33 | 403 | 14.5 | 1.8477 | 1.8477 | 2.660 / 1.709 |
| 3PTB | 1630 / 9 | 6 | 1 | 1.0585 | 1.0584 | 2.815 / 3.290 |
| 1STP | 1802 / 16 | 55 | 5.5 | 1.3215 | 1.3215 | 2.585 / 2.001 |
| 1HSG | 1514 / 45 | 786 | 13 | 1.7600 | 1.7599 | 2.626 / 2.244 |

### What explains the differences

**`direct` against Vina** stays within 0.0105 (inter), 0.0008 (intra) and
0.0055 (total). The divisors agree to the precision that three-decimal
reference values allow, so no `N_eff` mismatch is visible. Some intermolecular
residuals exceed the 0.0005 rounding of the stored values. Their cause is
**unverified**. One candidate is upstream's precomputed pair tables against
FerrumDock's analytic formula; no per-pair or per-term upstream values exist to
test it. Agreement of sums can also hide compensating differences.

**`grid` against Vina** exceeds 0.1 kcal/mol on `intermolecular` for all four
complexes. This comes from FerrumDock's own interpolation: it equals the
`grid − direct` gap. A one-off release-build probe on 2026-12-02 (not
committed as a test) rebuilt FerrumDock grids at finer spacing and measured the
intermolecular `grid − direct` gap:

| Spacing (A) | 10GS | 3PTB | 1STP | 1HSG |
| --- | ---: | ---: | ---: | ---: |
| 0.375 | 1.0185 | 0.3444 | 0.7327 | 0.9070 |
| 0.25 | 0.4502 | 0.1383 | 0.2524 | 0.3677 |
| 0.1875 | 0.1953 | 0.0940 | 0.2032 | 0.2283 |

Halving the spacing shrinks the gap 3.6 to 5.2 times, as expected of a
resolution error of roughly second order; the decrease is not a clean power law
because lattice alignment changes with spacing. At 0.375 A most ligand sites
are too high (for example 16/16 in 1STP and 35/45 in 1HSG). A likely reason,
not separately tested, is that linear interpolation overestimates a convex well
and refined crystal contacts sit near pair minima. At 0.1875 A the gap is still
0.09 to 0.23.

Because `direct` nearly reproduces the stored Vina values, it is **inferred**
that this Vina `score()` path does not carry an interpolation error of this
size, for example by scoring with non-grid pairs. The Vina source path was not
inspected. These numbers therefore say nothing about how FerrumDock's grid
compares with Vina's maps. `grid` values must not be presented as matching
Vina.

**Hydrogens and singularities.** XS typing creates no site for `H`/`HD` on
either side, so ligand-to-receptor-hydrogen distances (down to 1.709 A) enter
no pair. No evaluation hit `r == 0`, and the closest heavy-atom contact is
2.585 A.

**Preparation.** Both programs read the same prepared files, so the
[fixture limitations](../fixtures/pdb_complexes/README.md#chemistry-and-its-limits)
(neutral CCD ligand forms beside template-charged receptor side chains, removed
waters, `HIE` histidines, non-physiological chain ends) are shared. They limit
the chemical meaning of both numbers and were not varied.

### Not covered

Per-term values, pair membership against upstream, upstream gradients, Vina's
grid maps, `optimize()` results, atom-by-atom type comparison, other complexes,
and large-dataset statistical Vina/GNINA docking-quality benchmarks. No tolerance is frozen.
The Vinardo counterpart is [section 9.2](#92-vinardo-127-crystal-pose-comparison).

### 9.2 Vinardo 1.2.7 crystal-pose comparison

Date: 2026-12-02. Same inputs, boxes, pose, FerrumDock modes and caveats as the
Vina comparison above, with `ScoringProfileId::Vinardo` (analytic Vinardo-form
terms at the same 8 A cutoff and the Vinardo XS radii). Reference: PyPI AutoDock
Vina 1.2.7 with `sf_name="vinardo"`, `spacing=0.375`, `seed=0`, crystal-pose
`score_only` (`no_refine=False`), three decimals, stored in versioned
`fixtures/pdb_complexes/<id>/vinardo_reference.json` (and SHA-256-checked by
`real_pdb_fixtures::manifest_hashes_match_committed_bytes`). Re-running PyPI
`vina 1.2.7` on 2026-12-02 reproduced both `vina_reference.json` and
`vinardo_reference.json` bit-for-bit. Run (release build used for the table below):

```bash
cargo test --release -p fd-chem --test real_pdb_scoring --locked --offline -- --nocapture --test-threads=1
```

| Complex | Term | direct | grid | Vinardo 1.2.7 | direct − ref | grid − ref | grid − direct |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10GS | inter | -11.0156 | -9.8887 | -11.013 | -0.0026 | 1.1243 | 1.1269 |
| 10GS | intra | -1.8393 | -1.8393 | -1.841 | 0.0017 | 0.0017 | 0.0000 |
| 10GS | total | -5.9619 | -5.3520 | -5.960 | -0.0019 | 0.6080 | 0.6099 |
| 3PTB | inter | -5.8295 | -5.4115 | -5.827 | -0.0025 | 0.4155 | 0.4180 |
| 3PTB | intra | -0.0878 | -0.0878 | -0.088 | 0.0002 | 0.0002 | 0.0000 |
| 3PTB | total | -5.5076 | -5.1126 | -5.505 | -0.0026 | 0.3924 | 0.3950 |
| 1STP | inter | -7.8256 | -6.9414 | -7.821 | -0.0046 | 0.8796 | 0.8842 |
| 1STP | intra | -0.1694 | -0.1694 | -0.169 | -0.0004 | -0.0004 | 0.0000 |
| 1STP | total | -5.9216 | -5.2525 | -5.918 | -0.0036 | 0.6655 | 0.6691 |
| 1HSG | inter | -14.1380 | -13.1776 | -14.141 | 0.0030 | 0.9634 | 0.9604 |
| 1HSG | intra | -1.7065 | -1.7065 | -1.707 | 0.0005 | 0.0005 | 0.0000 |
| 1HSG | total | -8.0331 | -7.4874 | -8.035 | 0.0019 | 0.5476 | 0.5457 |

#### Vinardo finer-spacing convergence and Vina 1.2.7 `no_refine=True` map check

Rebuilding FerrumDock Vinardo grids at `0.375`, `0.25`, and `0.1875` A
(`vinardo_grid_convergence_all_complexes_release` in `real_pdb_scoring.rs`,
plus `vinardo_grid_convergence_3ptb` at `0.375` vs `0.25` A) reduces the
intermolecular `grid − direct` gap by 3.4x–4.1x as spacing halves:

| Spacing (A) | 10GS (`grid − direct`) | 3PTB (`grid − direct`) | 1STP (`grid − direct`) | 1HSG (`grid − direct`) |
| --- | ---: | ---: | ---: | ---: |
| 0.3750 | +1.1269 | +0.4180 | +0.8842 | +0.9604 |
| 0.2500 | +0.5364 | +0.1284 | +0.3772 | +0.4630 |
| 0.1875 | +0.2803 | +0.1026 | +0.2496 | +0.2839 |

Running PyPI `vina 1.2.7` with `no_refine=True` (forcing Vina's own `score()`
call to evaluate its precalculated `0.375` A maps rather than explicit receptor
atoms) shows the same positive `map(0.375) − direct` crystal-pose offset:

| Complex | Profile | Vina `direct` inter (`no_refine=False`) | Vina `map(0.375)` inter (`no_refine=True`) | `map − direct` |
| --- | --- | ---: | ---: | ---: |
| 10GS | vina | -12.328 | -11.540 | +0.788 |
| 3PTB | vina | -6.145 | -5.826 | +0.319 |
| 1STP | vina | -9.742 | -9.070 | +0.672 |
| 1HSG | vina | -19.271 | -18.218 | +1.053 |
| 10GS | vinardo | -11.013 | -10.035 | +0.978 |
| 3PTB | vinardo | -5.827 | -5.490 | +0.337 |
| 1STP | vinardo | -7.821 | -6.947 | +0.874 |
| 1HSG | vinardo | -14.141 | -12.930 | +1.211 |

Reading both profiles together (sections 9 and 9.2):

- `direct` agrees with the pinned upstream value within 0.0105 (Vina inter) and
  0.0046 (Vinardo inter); totals within 0.0055 (Vina) and 0.0036 (Vinardo). A few
  residuals exceed the 0.0005 rounding of the stored values; their cause is
  unverified.
- `grid` at 0.375 A is **too high (less negative) by 0.33-1.13 kcal/mol on
  intermolecular energy and 0.31-0.67 kcal/mol on total** for every complex and both
  profiles; Vina 1.2.7's own `0.375` A map (`no_refine=True`) exhibits a matching
  +0.32 to +1.21 kcal/mol intermolecular offset, which Vina eliminates in default
  `score()`/`dock()` by rescoring/refining against explicit receptor atoms (`no_refine=False`).
- Docking runs in `main` at `038d093` score on the grid (`evaluation_mode grid`), so their reported scores carry the
  same bias relative to `direct`/upstream; do not compare them directly with upstream
  `score_only` or `dock` values without direct-mode rescoring.
- Not covered, as in section 9: upstream per-term values, pair membership,
  gradients and raw grid-map arrays, `optimize()` coordinate comparison, other complexes. Neither profile
  is claimed to match upstream beyond these crystal sums and the FD-008.04 docking runs below.

### 9.3 GPU grid 8 A cutoff residual root cause

Verified by `cutoff_quantization_explains_vina_at_probe_residual` and live-GPU
`live_gpu_grid_build_cutoff_residual_is_fp32_input_quantization` in
[`crates/fd-cuda/src/grid.rs`](../crates/fd-cuda/src/grid.rs):

1. `CudaSession::build_grid_on_device` accumulates all pair terms in FP64 inside
   `fd_vina_build_grid_f32`, taking `FdGridHeaderF32` (`origin_*`, `spacing`: `f32`)
   and `receptor_sites: &[FdAtomSiteF32]` (`x, y, z`: `f32`). Compared against the
   FP64 CPU reference evaluated on those **exact same FP32 inputs** (`max|GPU - f32_ref|`),
   all 4 complexes (`3ptb`, `1stp`, `1hsg`, `10gs`) and both profiles at `0.375` A agree
   to **`1.907e-6` kcal/mol** (single final FP32 rounding, `<= 0.5` ULP).
2. In `fd009_optimizer_bench` Part A, the CPU reference used **unrounded FP64**
   box `origin` and PDBQT `receptor_sites`, whereas the GPU call quantized them to
   FP32 (`~1e-7` to `1e-6` A). Across the 4 boxes at `0.375` A, 1 to 3 `(node, site)`
   pairs lie near `r = 8.0` A and flip across the hard `r < 8.0` cutoff due to
   `origin` rounding (`1stp`), `site` rounding (`3ptb`, `1hsg`), or both (`10gs`):

| Complex | Profile | Cutoff flips (`origin_only`, `site_only`) | `max\|GPU - f32_ref\|` | `max\|GPU - f64_raw\|` (worst type) | `max\|GPU - f64_masked\|` |
| --- | --- | --- | ---: | ---: | ---: |
| `3ptb` | `Vina` | `2` (`0`, `2`) | `1.907e-6` | `4.390e-3` (17 `At`, jump `4.394e-3`) | `1.757e-5` |
| `3ptb` | `Vinardo` | `2` (`0`, `2`) | `1.907e-6` | `1.693e-5` (17 `At`, jump `2.309e-11`) | `1.693e-5` |
| `1stp` | `Vina` | `1` (`1`, `0`) | `1.907e-6` | `4.211e-3` (17 `At`, jump `4.211e-3`) | `2.069e-5` |
| `1stp` | `Vinardo` | `1` (`1`, `0`) | `1.907e-6` | `2.100e-5` (17 `At`, jump `6.250e-13`) | `2.100e-5` |
| `1hsg` | `Vina` | `3` (`0`, `2`) | `1.907e-6` | `4.396e-3` (17 `At`, jump `4.394e-3`) | `2.039e-5` |
| `1hsg` | `Vinardo` | `3` (`0`, `2`) | `1.907e-6` | `1.836e-5` (16 `Si`, jump `7.152e-12`) | `1.836e-5` |
| `10gs` | `Vina` | `3` (`1`, `3`) | `1.907e-6` | `4.394e-3` (17 `At`, jump `4.394e-3`) | `2.362e-5` |
| `10gs` | `Vinardo` | `3` (`1`, `3`) | `1.907e-6` | `2.341e-5` (17 `At`, jump `2.309e-11`) | `2.341e-5` |

3. In `Vina`, the `gauss2` term has magnitude `0.005156 * exp(-((8.0 - 2.3 - r_rec - 3.0)/2)^2)`
   at `r = 8.0` A: `4.394e-3` for `r_rec = 1.9` (`C_H`/`C_P`, observed on `3ptb`/`1hsg`/`10gs`)
   and `4.211e-3` for `r_rec = 1.8` (`N`/`C_A`/`C_D`, observed on `1stp`). `Vinardo` lacks
   `gauss2`, so its 8 A jump is `<= 2.3e-11`. Masking out only those 1–3 cutoff-flipping pairs
   reduces `max|GPU - f64_masked|` to `1.69e-5 .. 2.36e-5` kcal/mol (smooth `O(1e-6 A * |dE/dr|)`
   coordinate quantization at close repulsive contacts), proving the `4.39e-3` residual is
   entirely FP32 input quantization across the hard 8.0 A cutoff rather than a kernel math defect.

## 10. Phase C end-to-end docking observations (`3ptb` and `10gs`, 2026-12-02)

Recorded from `crates/fd-cli/tests/dock_real_pdb.rs` on Linux x86_64 (Rust 1.85.1)
and NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (CC 12.0, driver 13000, bundled PTX):

- **CUDA E2E (`--backend cuda --optimizer opt00`, `live_gpu_dock_3ptb_and_10gs_end_to_end`):**
  - `3ptb` (`--seed 42 --exhaustiveness 8 --mc-steps 16 --local-evals 128 --num-modes 9 --spacing 0.375`): `best_reported = -5.932113 kcal/mol`, heavy-atom crystal RMSD `1.102 A`, `gpu_kernel_ms = 111.190 ms`, `total_evaluations = 16817`.
  - `10gs` (`--seed 7 --exhaustiveness 4 --mc-steps 8 --local-evals 128 --num-modes 5 --spacing 0.5`): `best_reported = -5.730811 kcal/mol`, heavy-atom crystal RMSD `6.335 A`, `gpu_kernel_ms = 554.909 ms`, `total_evaluations = 4600`.
- **CPU `OPT-00..03` comparison on `3ptb` (`--seed 42 --exhaustiveness 2 --mc-steps 4 --local-evals 64 --spacing 0.75`, debug build):**
  - `opt00` (BFGS): `-3.2293 kcal/mol`, RMSD `6.132 A`, `evals = 533`, `total_ms = 3468.216`
  - `opt01` (L-BFGS): `-2.5681 kcal/mol`, RMSD `6.456 A`, `evals = 513`, `total_ms = 3464.156`
  - `opt02` (Cautious L-BFGS): `-3.6320 kcal/mol`, RMSD `3.900 A`, `evals = 574`, `total_ms = 3483.247`
  - `opt03` (ADADELTA, `adadelta_eps=1e-3`, `max_step_norm=0.5`): `-2.0292 kcal/mol`, RMSD `9.646 A`, `evals = 640`, `total_ms = 3531.980`

These runs establish end-to-end prepared-input docking execution, exact atom
identity/bond/serial preservation, and live GPU execution within this single-complex
scope. They do not establish full Vina/GNINA affinity parity or statistical
benchmark superiority across a full dataset.

## 11. FD-009 four-complex CUDA docking and grid observations (2026-12-02)

Recorded in [fd009_optimizer_report.md](../benchmarks/fd009_optimizer_report.md)
with raw data in [fd009_manifest.json](../benchmarks/fd009_manifest.json)
(RTX PRO 6000 Blackwell Max-Q, CC 12.0, driver 580.178.04, bundled PTX, release
build). Scope: `3ptb`, `1stp`, `1hsg`, `10gs`; exhaustiveness 8, 16 Monte Carlo
steps, 128 local evaluations, 0.375 A grid; seeds 42-44.

- All 30 seed-42 dock processes completed (the report's 40 table rows repeat some of them). Best-score heavy-atom RMSD to the crystal
  ligand (receptor frame, atom order, **no symmetry correction**) with `opt00`
  and Vina scoring was 1.91 A (`3ptb`), 0.92 A (`1stp`), 5.01 A (`1hsg`) and
  8.77 A (`10gs`); the minimum over written modes was 1.91, 0.92, 4.00 and
  5.21 A. This is a smoke-level pose-quality observation of an unconverged
  search, not a docking-accuracy claim, and no upstream docking comparator was
  run.
- The GPU grid agrees with the FP64 CPU reference grid as stated in section 9.2
  and inherits the grid-vs-direct gap recorded there.
- Optimizer comparison results and the promotion decision (none) are in
  [optimizers.md](optimizers.md#7-fd-009-live-blackwell-cuda-opt-00opt-03-findings).

## 12. FD-008.04 pinned `vina 1.2.7` vs FerrumDock CUDA comparison

Recorded 2026-12-02 in [fd008_upstream_comparison.md](../benchmarks/fd008_upstream_comparison.md)
with all 86 per-run records in [fd008_upstream_manifest.json](../benchmarks/fd008_upstream_manifest.json).

- **Host tool availability:** PyPI `vina 1.2.7` (`Python 3.12.12`) is available in the local `uv` offline cache; `vina` CLI, `gnina`, `unidock`, `nvcc`, `nsys`, and `ncu` are not installed on this host (`libnvrtc.so.13.0.88` is present only under `/usr/local/lib/ollama/mlx_cuda_v13/` with no toolkit headers).
- **Docking comparison scope:** Identical prepared `receptor`/`ligand` inputs and `box.json` across `3ptb`, `1stp`, `1hsg`, and `10gs`, both `vina` and `vinardo` profiles, `0.375` A spacing, `num_modes=9`, seeds `42, 43, 44`, evaluated with exact heavy-atom graph-automorphism RMSD (`2`, `1`, `12`, and `4` automorphisms).
- **Headline outcomes (24 complex × profile × seed cells):**
  - `vina-1.2.7-cpu8` (`exhaustiveness=8`, `no_refine=False`, 8 CPU threads on Intel i5-14600KF): `19/24` Top-1 <= 2.0 A, `22/24` Top-9 <= 2.0 A (`0.54 s` on `3ptb`, `1.8–2.0 s` on `1stp`, `10.6–10.8 s` on `10gs`, `23.9–27.2 s` on `1hsg`).
  - `ferrumdock-cuda-baseline` (`opt00`, `8x16x128`, RTX PRO 6000 Blackwell): `9/24` Top-1 / `9/24` Top-9 <= 2.0 A in `0.48–3.82 s` wall time (3.8x–29.8x faster than `vina-1.2.7-cpu1`, 1.1x–7.2x faster than `vina-1.2.7-cpu8`, but under-sampled on flexible ligands).
  - `ferrumdock-cuda-deep` (`opt00`, `16x64x256`): `16/24` Top-1 / `16/24` Top-9 <= 2.0 A (`6/6` on `3ptb` at `1.08–1.10` A, `6/6` on `1stp` at `0.30–0.46` A, `3/6` on `1hsg` at `0.43–0.86` A, `1/6` on `10gs` at `1.68` A), running in `1.6–5.4 s` on `3ptb`/`1stp` and `19.2–40.8 s` on `10gs`/`1hsg` (faster than `vina-1.2.7-cpu1`, slower than `vina-1.2.7-cpu8` on `10gs`/`1hsg` because single-complex `dock` launches `exhaustiveness=16` poses per kernel, leaving most Blackwell SMs idle).
  - Direct rescoring of FerrumDock Top-1 poses with `vina 1.2.7` confirms the `+0.13` to `+0.44` kcal/mol grid-vs-direct offset without a force-field mismatch.
