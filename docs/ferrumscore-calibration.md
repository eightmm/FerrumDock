# FerrumScore: data-driven empirical parameter calibration

> Historical archive, retired 2026-12-14. The CLI, implementation claims and future instructions in this document no longer apply.

Status: **deferred by owner, 2026-12-03**. Proposed future implementation
plan, not trained parameters or measured performance. Do not start CAL-01..08,
download training data, generate a bulk decoy corpus, implement training-only
feature export or fit coefficients now. Kernel/search/optimizer/runtime
optimization and fixed-parameter FerrumScore validation take priority.
See [WS01 execution priority #20](https://github.com/eightmm/FerrumDock/pull/20). Inspected 2026-12-03, main [30aed15b](https://github.com/eightmm/FerrumDock/tree/30aed15b8a3ee63b1015075bb7cdaa81e8f8a79f).
This preserves the requested future offline classical scoring calibration
increment under FD-014.04 / WS09, now explicitly deferred. It does not activate
FD-012 neural inference, learned search, or a general ML framework.

## 1. Scope, existing work, and scientific objective

- [#28 WS09](https://github.com/eightmm/FerrumDock/pull/28) owns EFF-inspired
  functional forms, chemical features and component/gradient validation
  (J01–J14). [#39](https://github.com/eightmm/FerrumDock/pull/39), inspected
  head bd4d0ed2, implements the heavy-atom S0 direct reference, a prepared
  molecular bridge, score-complex, and partial hydrophobic/formal-charge S1
  library primitives. It is not yet a full docking profile or a fitted score.
  Both recent reference CI jobs fail at the existing 3ptb diverse-shortlist
  assertion also observed on main ([job](https://github.com/eightmm/FerrumDock/actions/runs/47060307853/job/144093856838)).
  Run targeted new tests as well as recover the full baseline under #20;
  do not treat a completed code PR as numerical validation.
- [#30 WS11](https://github.com/eightmm/FerrumDock/pull/30) owns authoritative
  graph/feature export, source maps, research API and decoy publishing.
  The retired fd-optim/src/decoy_dataset.rs provided fd-decoy/1 and
  fd-decoy-manifest/1, stratified selection, candidate and run provenance,
  exact/capped RMSD labels, SDF/JSONL and bin-shortfall accounting. Connect
  it; do not create a competing generator or discard unknown chemistry.
- [#22 WS03](https://github.com/eightmm/FerrumDock/pull/22),
  [#23 WS04](https://github.com/eightmm/FerrumDock/pull/23) and
  [#36 WS17](https://github.com/eightmm/FerrumDock/pull/36) own common
  execution, pose identity, budgets, RMSD and finalization. [#31 WS12](https://github.com/eightmm/FerrumDock/pull/31)
  owns independent evaluation; reuse benchmarks/pareto_protocol.py.
- EFF-Dock [bc77b3c1](https://github.com/eightmm/EFF-Dock/tree/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87)
  is the starting physical and interaction reference, not ground-truth affinity.
  Inspect its [confidence dataset](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/confidence/dataset.py):
  ligand-only confidence shards contain pose coordinates and RMSD fields,
  reload matching protein.pt, and support split and system IDs. This provides
  an import candidate, not proof that the user's files, all raw coordinates,
  or rights to redistribute derived datasets are available. Resolve actual
  manifests and compatible preparation/atom mappings first.
- The desired output is a small frozen, interpretable empirical parameter
  bundle used by the same Rust CPU and later cuda-oxide scoring implementation.
  Offline fitting in Python/SciPy or PyTorch is allowed; the docking runtime
  must not need either, weights of a neural network, ONNX, or an executable
  model checkpoint. Existing Vina/Vinardo/AD4 semantics/defaults remain intact.

## 2. Separate pose objective and affinity reporting

Use stable product concepts, not a new Cartesian product of score variants.

| Concept | Definition |
| --- | --- |
| FerrumScore-Physical | Frozen EFF-inspired reference parameters; independent component and gradient oracle. S0/S1/S2 denote cumulative term coverage within this lane, not fitted model versions. |
| FerrumScore-Dock | Fit a bounded number of parameters for pose ranking and a useful optimization landscape. Lower is better; same differentiable scalar supplies energy and gradient to the selected optimizer. |
| FerrumScore-Affinity | Optional separately calibrated experimental affinity reporter on an explicitly chosen pose/ensemble and ligand/receptor reference convention. Does not silently alter Dock objective or rank search states. |

For complex c and pose X, define E_w(c,X) = sum_k w_k f_k(c,X; phi).
f_k includes its physical sign and source coefficient. phi holds shape
parameters, including radii, cutoffs, smoothness, geometric features and
other fixed parameter conventions. The default unfit vector is w=1 for
each included component. Keep raw inter/intra/strain components separate
from search box feasibility, reporting corrections and trace-only terms.
No raw energy comparison across different profiles. Fit against labels,
not other engine scores as if they were physical truth. An energy-like
score with kcal/mol source coefficients is not automatically calibrated
binding free energy.

| Component | First fit | Only after an identified validation failure |
| --- | --- | --- |
| LJ repulsion and attraction | Separate positive scale factors with repulsion floor | Bounded mixing/radius/depth changes; no unconstrained per-element matrix |
| Steric barrier | Positive floor or fixed coefficient; avoid cancelling repulsion | Radius scale, positive stiffness/tau, compact cutoff under physical constraints |
| Hydrophobic | Positive scale on already signed saturation term | Contact-on and cutoff, saturation convention frozen per variant |
| Directional H-bond | Positive scale; donor/acceptor cone geometry fixed | Optimal distance, positive sigma, bounded angular tolerance |
| Screened charge | Positive scale on signed group energy | Dielectric OR scale, not both freely; positive soft-core/kappa and valid switch |
| Pi stacking / cation-pi / halogen | Positive per-term scales | Bounded distance/offset/alignment widths if enough supported sites |
| Intraligand and torsion strain | Positive scale with clash/strain guards | Validated bond-context periodic parameters; no crystal torsion target |
| Metal / water | Excluded unless explicit supported special profile and fixtures | Separate conditional chemistry experiment, not universal weights |

No term with unknown features is converted to zero. Zero from a physically
absent interaction is valid only after feature admission. Unsupported
chemistry is a distinct state; do not discard metals or heteroatoms silently.
Polar-unsatisfied proxy remains diagnostic until an actual solvent model and
objective are justified.

## 3. Dataset contract and leakage controls

### 3.1 Candidate data sources and roles

| Dataset | Proposed role | Conditions |
| --- | --- | --- |
| PLINDER | Primary structure/pose train and validation candidates; similarity-aware grouping and challenge evaluation | Freeze exact release, splits, IDs, receptor/ligand states, extraction rules; verify source availability and terms |
| EFF-Dock existing confidence/decoy shards | Reuse aligned pose coordinates/labels for efficient ranking and refinement | Verify trusted source and exact file digests, actual split, matching raw receptor and atom order, H/charge/stereo provenance; no arbitrary pickle loading in the native runtime |
| FerrumDock / Vina / Uni-Dock decoys, optionally other approved generators | Independent generator diversity and hard negatives | Pinned generator/prep versions and settings, same receptor-frame reference, preserve failed tasks |
| PDBbind or another licensed measured-affinity source | Separate affinity fit only after pose objective baseline | Audit access/license, measurement type and units, duplicates, assay uncertainty and all holdout overlap |
| CASF-2016 | Independent scoring/ranking/docking/screening evaluations where applicable | Exclude its complexes and predeclared similarity clusters from all training and parameter selection |
| Astex / PoseBusters | Frozen docking-generalization and structure-validity checks | Record exact dataset/release and chosen validity definitions; separate development fixtures from locked evaluation |
| LIT-PCBA | Optional independent virtual screening/enrichment | Target-specific active/inactive assay definition and all attempted compounds; not a pose-RMSD dataset |

Dataset names above are candidate selections, not claims of download,
license clearance or statistical adequacy. Download/conversion requires
an explicit local dataset configuration and access. Store checksums,
licenses/access notes and manifests; no restricted data, private paths,
weights or credentials committed. Do not interpret source code licensing
as data redistribution rights.

### 3.2 Split by complex and chemical/biological similarity, before fitting

1. Canonicalize system identity (source IDs, protein chain/pocket, receptor
   state, ligand canonical graph/stereo/protonation, and mapping). Preserve
   multiple poses per system, not separate random row splits.
2. Use pinned PLINDER grouping/similarity artifacts when available; declare
   sequence/pocket similarity and ligand identity/scaffold/similarity rules
   and thresholds before inspecting outcomes. Audit cross-split overlap with
   all external datasets; group correlated variants and cross-source duplicate
   structures. Keep a cold-both protein/pocket and ligand challenge, plus
   clearly named less restrictive evaluation strata if useful. Do not
   overstate independence if groups cannot be resolved.
3. Freeze train / development validation / locked test IDs and grouping
   digests. Keep CASF/Astex/PoseBusters/LIT-PCBA external evaluation cases
   outside fitting, early stopping, term selection, threshold tuning and
   mining. If already exposed to tuning, relabel as development and choose
   a genuinely independent confirmation set. No later reassignments based
   on scores, no cherry-picking successful molecules.
4. Label reference ligand coordinates are accessible for training/evaluation
   RMSD and explicitly declared supervised targets, not generation, search
   features, initial torsions or receptor repair. Holo-box definitions are
   allowed only for disclosed redocking protocol; cross-docking and blind
   pocket tasks require separate protocols.
5. Publish counts for requested, unavailable, incompatible, invalid,
   unlabelable, failed preparation, failed generation, and admitted systems
   by source/split/chemistry/ligand size/torsions. Preserve unknown and capped
   symmetry labels; require exact/validated mapping for primary labels and
   report capped cases separately. No aligned ligand-only RMSD that removes
   docking translation/rotation.

### 3.3 Pose pool and labels

Use fixed receptor-frame symmetry-aware heavy-atom RMSD and independent
chemical/geometric validity. Store raw RMSD, exactness, map status, clash,
bond/stereo/ring/strain validity and generator provenance separately.
Include native crystal as an explicitly flagged reference control, not
the sole positive; prefer independently generated native-like positives.

Provisional bins (angstroms): [0,1), [1,2), [2,4), [4,6), [6,inf).
Initial positive: valid and RMSD <=2 A; clear negative: valid but RMSD >=4 A.
Intermediate poses may provide ordered pairs only if the reference and
margin make the label reliable. Severe clashes/invalid chemistry get a
separate validity label, not arbitrary finite RMSD rank or missing-score
imputation. Symmetric and plausible alternative poses must not become
unqualified hard negatives merely due to RMSD. Flag known ambiguity.
Select a bounded diverse quota per bin (e.g. up to 20, not necessarily 100
per complex), exact coordinates and source identity deduplication, and
record bin shortfalls. Do not duplicate or jitter a pose to fill a bin.
Mix existing predictions, classical decoys, and controlled perturbation/
relaxation of train references with explicit origin labels. Compare using
the same frozen candidate pool; avoid crystal-vs-generated shortcut.

## 4. Feature export and parameter artifacts

Reuse the Rust evaluator and prepared identity; no independently maintained
Python molecular feature implementation. Python EFF reference is an oracle
for matching formulas, not the production feature definition.

Proposed versioned dataset extension, e.g. fd-ferrum-features-v1:
- Manifest: dataset/split hashes, source and preparation versions/options,
  ordered active term names, units/sign/direction, formula/shape-parameter
  digest, feature-rule and element table digests, coordinate frame,
  precision/backend/PTX/source revision, row/shard hashes and counts.
- Row identity: system_id, complex_id, pose_id, source pose/hash, ligand graph
  + state + receptor digest, atom-map digest, split/group ID, label/reference
  and RMSD method/exactness, validity, generator profile/seed/attempt,
  computed per-term values and status. Feature columns are a fixed ordered
  schema; unknown/nonfinite/error != zero. All requested pose IDs must have
  exactly one terminal status. No unvalidated join by row order.
- Use immutable sharded files with bounded input queues and atomic publish;
  start with existing JSONL/manifest plus compact optional numeric matrix.
  Avoid implementing an independent database or large dependencies.
  For 50,000 complexes x 100 poses x 20 FP32 columns, the numerical matrix
  alone is 400 MB decimal (about 381 MiB), excluding all metadata,
  coordinates and gradients. This is a planning illustration, not a chosen
  dataset size or total storage estimate.
- Fixed phi permits cached feature vectors for linear term fitting. If
  analytic component gradients G_k are exported, grad E=sum w_k G_k.
  Changes to phi, feature rules, topology, units or evaluator math require
  invalidating affected cached values/gradients. Coordinate-changing
  refinement requires fresh evaluation at each trial. Never reuse a fixed
  pose matrix as the energy landscape at new coordinates.
- Parameter bundle proposal: fd-ferrum-params-v1; strict schema including
  semantic profile ID, formula/feature versions, ordered term weights,
  shape constants and units, parameter bounds/fixed flags, source prior
  digest, training data/split/feature digests, solver/version/seed/objective
  and hyperparameters, model-selection record, validation metrics, supported
  chemistry, gradient mode, reference code revision. Canonically serialize
  and SHA-256 hash; include raw bundle and resolved digest in run manifests
  and cache identities. Reject unknown/duplicate terms, unsupported versions,
  missing required values, nonfinite weights, out-of-bound parameters and
  incompatible features, with no silent fallback. Do not parse or execute
  arbitrary user formulas. Use an already available validated configuration
  mechanism or a narrow schema; no broad new parser/runtime.
- Freeze reference Physical bundle and fitted Dock bundle separately.
  Version an Affinity reporting bundle with its own target/unit/reference
  metadata. Promote only with review and evidence, never automatically
  replace defaults. No mandatory training library dependency in the six-crate
  prepared-only Rust workspace.

## 5. Stage I — inexpensive constrained weight fitting

Start only after the selected term subset passes analytical, independent
EFF-source component, finite-difference, geometry invariance, chemistry and
mapping gates. A small complete S0 or S1 subset may be fitted experimentally
before S2 is complete, but must have its own identity and no claim of
full-EFF coverage. Use F0/F1, Physical w=1 and Vina/Vinardo as controls.

For paired valid poses within the same system, define
Delta E = w dot (f_good - f_bad).
Ranking loss per pair = softplus((Delta E + margin) / tau_rank).
Choose margin and positive tau_rank in the same score units as E.
Use stable softplus/logaddexp and average pairs within complex, then average
complexes (or a declared family-balanced weighting), not across all poses
without grouping. Sample deterministic bounded pairs stratified by bins and
generator; avoid O(N_pose^2) expansion. Measure the fraction of systems with
a positive and negative and report missing-bin systems rather than padding.
Use optional listwise loss as one controlled ablation, not a prerequisite.

Keep physical term signs fixed via nonnegative multipliers. Use a positive
floor for repulsive/strain safety terms; fixed w=1 is a valid starting
constraint. Regularize log ratios or scale-aware deviations from w0=1 with
positive regularization; prevent arbitrary score rescaling by anchoring
a reference coefficient or fixing a normalization, and do not freely fit
both overall scale and MC temperature or rank temperature at once. Bounds
are explicit, conservative, preregistered development choices (example
initial free weights [0.25,4] with steric floors), not universal validated
parameters. Diagnose collinear terms and poorly identified coefficients;
tie or freeze them, especially charge scale/dielectric and LJ/barrier
overlap. Log solver convergence, objective and active bounds, not just
best validation score.

For fixed features this is a small regularized linear ranking problem.
Use bounded L-BFGS-B in a pinned optional offline SciPy environment first
or projected/parameterized optimization in PyTorch only when warranted.
Implement a deterministic synthetic recovery test, independent objective
and gradient comparison, finite/cutoff/invalid feature handling, reproducible
pair sampling, train-only gradients, and exact round-trip of the bundle
into Rust scoring. Do not claim the whole data/feature pipeline is cheap
merely because the weight vector is small.

## 6. Stage II — landscape and selected shape-parameter calibration

A rank-good score is not necessarily a good docking objective. On a fixed
train/dev bank of independently generated near-native and moderate decoys,
run bounded local minimization with the same SE(3)+torsion chart and
analytic gradients as FerrumDock. Report objective decrease, RMSD change,
validity, convergence, evaluations and failures separately. Avoid training
a force toward an arbitrary Cartesian crystal when torsional symmetry or
alternative valid poses exist.

A candidate composite objective is
L = lambda_rank L_rank + lambda_refine L_refine
    + lambda_phys L_phys + lambda_prior R(theta,theta0).
L_phys constrains known clashes, severe overlaps, strain and signs;
add isolated physical fixtures independent of crystal labels. L_refine can
be a supervised short-step/short-unroll improvement loss with a
differentiable optimizer or a measured validation criterion for the actual
non-differentiable line-search/MC loop. Do not backpropagate through accept/
reject or discontinuous neighbor membership without defining the estimator.
For a first iteration use actual refinement as model-selection/guardrail,
not an unimplemented differentiable training claim.

Only unlock one or two implicated shape parameters per experiment (distance,
width, scale or angular tolerance), maintain positivity and ordered switch
endpoints, freeze the rest. Recompute terms and Cartesian/projected
gradients for changed shape parameters and new poses. Use bounded search
or a validated differentiable offline reference; independently compare
frozen candidates against native Rust energy/gradient, including chain rule
through group centers and ring/neighbor geometry. Never tune parameters on
the held-out test. Re-run full docking after the subset is stable.

## 7. Stage III — closed-loop hard-negative mining (train only)

1. Freeze a candidate bundle and generate new docking poses for assigned
   training systems using existing MC / selected L-BFGS baseline, not a new
   algorithm matrix. Include original pool and pinned independent engine
   control; use fixed and recorded search budgets, seed lists and software
   versions.
2. Identify valid low-energy but wrong-RMSD poses, near-native failures and
   low-energy physically invalid structures. Use confirmed labels and
   distinguish high-RMSD alternate binding modes from true negatives.
   Deduplicate by system+map+coordinate hash and diversity, cap additions
   per system and bin, record exact candidate/round/parameter identity.
3. Recompute required features at the new coordinates with the matching
   profile, append a train-only immutable delta manifest and refit. Preserve
   original positives and diverse generator distributions to avoid collapse
   into one model's trajectory. Keep validation pool, seeds, evaluator,
   and stop criteria frozen. Do not incorporate test failures into training
   or repeatedly use locked test for promotion.
4. Initially predeclare one or two rounds with finite budgets. Stop when
   validation refinement/docking Pareto no longer improves, safety/validity
   degrades, or work cap reached; retain previous accepted bundle. Report
   mining gains with held-out generator/pocket and multi-seed full docking
   rather than only re-ranking its own candidates.

No runtime gradient-learning or neural inference. Parameters are frozen
before each execution; no mutation of scorer state within search.

## 8. Stage IV — separate affinity calibration

After Dock is established, optionally fit a low-dimensional reporter to
measured affinities. Do not train pose energy directly against a mixture of
Kd, Ki, IC50 and binding scores without a measurement model.

For molar equilibrium Kd/Ki where appropriate, pK = -log10(K / 1 M)
and Delta G standard = RT ln(K / 1 M) = -RT ln(10) pK at a declared
temperature. Record assay type/conditions and censoring; IC50 is not Kd
and needs an explicit separate analysis, not naive conversion. Group
duplicate measurements and uncertainties; no invented experimental labels.
Use a robust regression/calibration with separate intercept, declared
binding/strain reference and flexibility or entropy proxy only if supported.
Do not pretend omitted solvation/entropy is explicitly calculated. Affinity
features/pose selection must be identical to the intended deployment; report
crystal-pose vs predicted-pose evaluation separately, preserve failures.
No crystal score leakage into predicted-pose inference. Evaluate RMSE/MAE,
Pearson/Spearman, per-target ranking and calibration, with held-out target
clusters and uncertainty. Keep affinity reporting independent from MC
acceptance and local derivatives unless a later separately reviewed search
objective explicitly justifies it.

## 9. Experimental matrix and gates

Start with an inexpensive pilot (suggested 100–300 training systems, 50–100
dev, multiple generators, bounded poses; choose actual counts only after
admission and split audit). Then scale feature export to a larger frozen
PLINDER subset if useful. WS12 owns independent benchmark selection and
paired-seed matched quality/time evaluation. Illustrative matrix:

| Arm | Purpose |
| --- | --- |
| Vina/Vinardo empirical reference | External comparator, pinned native mode/settings |
| FerrumScore Physical | Frozen EFF-derived initial parameters |
| Dock-W | Weight-only fit on a fixed pool |
| Dock-W+M | Same feature schema with train-only mining |
| Dock-S (only if justified) | Selected shape refinement after weight baseline |

Freeze scoring, search strategy and optimizer across the primary comparison
or clearly identify changed factors. Compare CPU FP64/native parity first,
then opt-in CUDA Rust after #21/#24 gates. Preserve exact work budgets and
measure full wall time with preparation/features/grids/transfers/search/
refinement/output, not equal exhaustiveness flags or kernel time alone.
Promotion gates to preregister before confirmation:
- Fixed-pool top-1/top-k success at 2 A, mean/median RMSD and within-system
  ranking, valid-pose recovery; stratify by size, torsions, pocket and
  generator. Separate sampling ceiling (any valid native-like candidate)
  from scoring ability (ranking among available candidates).
- Local minimization improvement, clash/strain/stereo/geometry validity,
  projected gradient correctness and failure/termination distributions.
- Full redocking and independent challenge, paired multi-seed success,
  precision/recall of valid structures, elapsed time and Pareto curves.
  Report all attempted cases, failed/unsupported results and selection bias.
- Virtual screening if separately warranted: target-level ROC-AUC, PR-AUC
  and early enrichment (declare fraction and handling ties/shortfalls),
  macro-average by target, with applicable active/inactive protocol.
- Affinity only: separate calibration and measurement-specific results as above.
- Report paired system-level or protein-family cluster bootstrap uncertainty;
  not independent-pose p-values. Avoid test-set threshold selection.
  Set meaningful noninferiority/superiority and safety margins on development
  protocol and owner review; no numerical superiority promised in this RFC.
- Correctness and artifact provenance gates are mandatory regardless of
  validation score. EFF parameters may be a starting hypothesis, not an
  assumed optimum. No default promotion from a small or contaminated sample.

## 10. Work packages, ownership, and acceptance

Use existing task IDs as anchors, local labels CAL-01..08 only for this
plan, not new canonical FD milestones. Independent changes can proceed
where prerequisites are met; do not add overlapping owner code paths.

| Increment | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| CAL-01 source admission | WS11/N05, WS12 | Actual dataset inventory, license/access notes, split/group overlap audit, frozen manifests; EFF shard adapter verifies raw receptor + map + reference labels on small audited fixture |
| CAL-02 parameterized reference | #39, WS09 | Selected complete term subset, immutable parameter/feature schema, EFF component oracle and finite differences; round-trip same score+gradient and unchanged traditional profile regressions |
| CAL-03 feature exporter | CAL-01/02, WS03/11 | Bounded Rust export of per-term rows and complete failure ledger; exact identity joins, hashes, cache invalidation, shard resume/dedup, real fixture parity; optional gradients |
| CAL-04 offline fitter | CAL-03 | Deterministic constrained weight fit, synthetic recovery and numeric gradient tests, fit/development report and frozen bundle; no holdout access in fitter |
| CAL-05 refinement/shape evaluation | CAL-04, WS03/04/10/17 | Actual bounded local optimization with same objective and gradients, preregistered safety/quality tests; isolate shape changes and regenerate features |
| CAL-06 hard-negative mining | CAL-05, WS11/N05, WS04 | One bounded train-only cycle, immutable provenance, bin/diversity accounting and frozen validation comparison |
| CAL-07 confirmation & native deployment | CAL-04..06 as applicable, WS02/05/12 | Held-out docking/validity/quality-time report, exact bundle loading, CPU vs Rust PTX parity where supported; supported-subset release review |
| CAL-08 optional affinity | CAL-07 and verified licensed measurements | Separate reporter, measurement/split audit, uncertainty and independent CASF-style evaluation; does not gate classical release |

Suggested file ownership, final names reviewed by affected agents:
fd-scoring owns physical terms and bundle semantics; fd-chem owns
validated graph/features/source maps; fd-optim owns existing decoy selection;
fd-cli/common executor owns input and scoring/export dispatch, not another
optimizer; optional tools/ferrumfit/ owns offline fitting and import
orchestration; benchmarks/ owns independent evaluation. Persist only
versioned schemas, small synthetic/approved fixtures, configs and measured
reports in git; large datasets/pose matrices remain in configured storage.

Potential future usage (NOT implemented commands; settle CLI via WS03):
    ferrumdock <feature-export> --dataset-manifest <frozen-train.json> ...
    python -m ferrumfit fit --train-manifest <train> --dev-manifest <dev> ...
    ferrumdock <score-or-dock> --scoring <supported-ferrum-profile> \
      --score-parameters <frozen-params.json> ...

Activation only after the owner separately reprioritizes data: require a stable
fixed-parameter scorer, validated native kernels/search/optimizer and measured
quality/time baseline. Continue existing small fixtures, component/gradient
oracle tests and performance profiling now; those are not CAL training work.
After activation, audit available datasets and implement CAL-01..04. Do not
launch acquisition or training before the activation and correctness gates. No
fitted parameters have been produced.
