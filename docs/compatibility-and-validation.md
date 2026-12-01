# Compatibility and validation specification

Status: proposed gates; current evidence covers reference components only. Updated 2026-12-01.

This document defines what “compatible,” “correct,” and “faster” must mean for FerrumDock. It complements [benchmarks.md](benchmarks.md) rather than replacing its workload/timing protocol. Current executed checks are recorded in [bootstrap-validation.md](bootstrap-validation.md), and canonical unfinished work is tracked in [implementation-backlog.md](implementation-backlog.md).

## 1. Current support versus target compatibility

| Area | Current support | Target to validate |
| --- | --- | --- |
| PDBQT atom fields | Strict raw atom-record subset | Whole prepared molecule/container semantics and atom identity |
| AD4/XS types | Explicit label/parameter registries | Topology-dependent assignment on declared preparation profiles |
| Pair energy | Independent FP64 five-term Vina reference | Pinned upstream formulas/settings over supported typed pairs |
| Molecular objective | Not implemented | Pair membership, internal terms, boundaries and reporting references |
| Grids | Not implemented | Declared grid construction/interpolation and its derivative |
| Geometry gradients | Not implemented | Rigid/torsion transforms and Cartesian-to-parameter derivatives |
| Local optimization | Generic Euclidean BFGS tested on synthetic functions | Molecular CPU/CUDA baseline under matched objectives and starting poses |
| Search/docking | Not implemented | Valid poses and statistically characterized quality/time |
| CUDA | Explicit unavailable backend | Numerical and execution/resource validation on real hardware |
| Upstream replacement | Not established | Precisely scoped version/preparation/feature compatibility report |

The authored atom-record fixture and synthetic quadratic/Rosenbrock tests are development evidence. They are not prepared receptor–ligand datasets, measured docking accuracy, or GPU performance evidence. Registered atom labels and planned CLI options do not expand the support matrix by themselves.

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
