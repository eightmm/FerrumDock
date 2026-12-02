# Scoring profiles and future extension contracts

Status: design specification, updated 2026-12-02. Current main 038d0936 has
prepared-input analytic Vina/Vinardo molecular scoring on CPU and CUDA and
experimental docking. It has no external AI model adapter or plugin loader.
See [PROJECT.md](../PROJECT.md) for the dated capability snapshot; this contract
is not evidence of a supported inference backend.

The purpose of this boundary is to allow another empirical scorer or later
model to be added without rewriting atom identity, candidate storage or search
accounting. It does not make every scorer interchangeable in every execution
stage. See [architecture.md](architecture.md) for the accepted scope.

## 1. Keep three roles explicit

| Role | Minimum contract | When it can be used |
| --- | --- | --- |
| Search objective | One finite objective per pose, direction/units, acceptance semantics and supported domain | Mutation/acceptance with an explicit search policy |
| Local optimization objective | Value and derivatives of that same scalar, coordinate convention and derivative domain | A compatible optimizer; no-gradient output cannot satisfy it |
| Final pose rescoring | Named output(s), stable pose IDs, units/direction and per-pose status | Candidate ranking or analysis after search; gradients optional |

A future probability, empirical energy and predicted affinity remain distinct
fields. A weighted sum requires an explicitly specified objective, scale,
units, weights and validation. Negating a value changes direction; it does not
create missing gradients or thermodynamic meaning.

The current `fd_core::Objective` is a small Euclidean numerical interface. It
is not a stable molecular model ABI. Molecular geometry and gradient projection
must be implemented before it can drive a valid molecular local solve.

## 2. Proposed profile descriptor

Before adding a native profile, specify these fields and validate them at the
host boundary. Field names below are semantic requirements, not committed Rust
struct names or an implemented serialization format.

| Group | Required contract |
| --- | --- |
| Identity | Profile name/version, implementation version, source reference, parameter hash |
| Chemistry | Required elements/typing scheme, topology, hydrogen/protonation assumptions, charge scheme and unsupported states |
| Parameters | Profile-owned radii, feature flags, coefficients, cutoffs, boundary rules and optional term configuration |
| Components | Receptor interaction, internal energy, exclusions, penalties, reference-state correction and reporting transformation |
| Derivatives | Cartesian or parameter domain, order and shape, units, sign, nonsmooth conventions and precision |
| Execution | CPU/device implementation, batch/layout limits, gradient capability, precision, deterministic scope and grid support |
| Output | Named scores, direction, units, reference convention and finite/error policy |

Store a validated profile identity with typed molecules, grids and results.
Changing parameters or typing semantics must invalidate incompatible cached
objects. A profile name alone is not a cache key. A receptor grid also depends on
prepared receptor state, grid geometry, precision and all relevant scoring rules.

Avoid making the current 19 XS categories the universal chemical type system.
They belong to the initial profile. A future scorer can derive its own validated
features from the stable prepared graph and provenance. It must not reinterpret
an existing numeric type ID under different semantics.

## 3. Native empirical extension sequence

1. Write the chemistry/parameter/component contract and unsupported cases.
2. Implement a small CPU reference with independently expected fixtures and
   derivatives of the exact evaluated objective.
3. Implement the supported CUDA variant and compare it with that reference.
4. Integrate host capability selection and reject unsupported combinations.
5. Validate molecular reporting, local minimization and docking outcomes before
   advertising the profile for those operations.

Select native variants at preparation/launch boundaries. A Rust trait can choose
the implementation and describe host behavior; it does not execute a host
callback inside a CUDA kernel. Template specialization or explicit compiled
dispatch tables are implementation candidates to measure, not a required public
plugin interface.

A new coefficient set over existing terms still needs a new parameter identity
and numerical/reporting checks. A new term needs its value, derivative,
data requirements, exclusions, device evaluation and tests. A config entry with
an unfamiliar function name cannot create a compiled CUDA implementation.

Vina, Vinardo and AD4 profiles must each define their complete semantics. In
particular, adding AD4 is not equivalent to reusing Vina radii and adding a charge
column: its electrostatic, desolvation, parameter and torsional accounting are
separate work. The initial pair equations and pinned sources are described in
[chemistry and scoring](chemistry-and-scoring.md) and [references](references.md).
Vina and Vinardo are implemented within the documented prepared-input scope;
AD4/custom terms and full upstream parity remain open.

## 4. Deferred external adapter boundary

FD-012 starts only after explicit prioritization and classical release
readiness as defined by the [project roadmap](../PROJECT.md#staged-product-development--classical-first-ai-later).
Its first useful target is a no-gradient rescoring adapter for final candidate
batches. The following are design constraints for that future task, not a
request to create an adapter, stable public ABI or neural runtime now.

### 4.1 What to preserve in the empirical engine today

- Reuse the authoritative prepared graph and existing atom mapping/provenance.
  Preserve available element/bond/H/charge/state information and explicit
  unknowns; do not pretend current fdmol-v1 includes complete stereo, full-H
  mappings or all original model features. Improve chemistry for demonstrated
  docking needs under FD-001 and preparation work, not a second ML-only IR.
- Preserve complex/task/attempt/candidate IDs, receptor association, coordinate
  units/frame, atom order, checked per-pose atom spans and original ranking.
  Reuse candidate records and validated host packing; do not expose the internal
  device ABI as a stable model tensor ABI or create unused PoseBatch types.
- Keep empirical search energy, final empirical reported score, and future
  predictions as separate named values with versioned units and direction.
  Never fabricate model outputs or expose an unimplemented rescore CLI option.
- Keep buffer and context ownership, stream/event dependencies and byte credits
  valid until the actual last consumer. A future adapter may copy to a compatible
  layout/device rather than share pointers. Do not add DLPack/zero-copy support
  until an actual backend requires it. Never expose raw device pointers with
  unbounded lifetimes.

These invariants have independent empirical value. Review them in existing
chemistry, scoring, candidate, runtime and writer changes; add no dependency
or placeholder crate solely for a future AI capability.

### 4.2 Later concrete adapter contract

| Adapter boundary | Required behavior |
| --- | --- |
| Capability discovery | Declare required chemistry/features, supported shapes/precision, output names, gradient support and execution device |
| Preparation | Validate input requirements; record any explicitly requested conversion and preserve an inverse atom map |
| Batch request | Stable complex/task/pose IDs; coordinates/frame; atom order; receptor association; shapes/offsets; declared ownership |
| Batch response | One result/status for every requested pose ID, named finite scores and optional correctly shaped gradients |
| Ordering | Results are joined by validated IDs; missing, duplicate or extra IDs are errors, not silent positional joins |
| Lifetime | Specify host/device buffers, stream/context, completion event and when either party may reuse memory |
| Failure | Per-pose unsupported/numeric states versus adapter-wide failure; failed outputs cannot rank as zero |
| Reproducibility | Adapter/model/config/weight identities, preprocessing and execution settings, precision and batch policy |

A model may require explicit hydrogens, a different atom order, neighborhood
graphs or voxelization. Those are adapter-owned transformations with provenance;
they must not silently mutate the engine's prepared molecule. Where gradients
are returned, coordinate units and the derivative chain through transformations
must be defined. A mapping between atoms does not by itself specify the
derivative of newly reconstructed hydrogen positions.

An in-memory tensor format such as DLPack is a possible transport. Sharing a
pointer is safe only when dtype, shape, strides, device/context and lifetime
are compatible. An explicit copy or layout conversion is a valid first
implementation. Zero-copy performance is not a promised adapter property.

### 4.3 Later portability and validation sequence

1. Select one model with permission to use its source/weights, a pinned Python
   reference, known feature pipeline and representative fixture set. Keep
   training and offline export outside the docking runtime. A candidate
   export route is PyTorch to ONNX and a Rust-controlled ONNX Runtime backend
   (CPU first or explicit CUDA provider as supported). ONNX export/operator
   coverage, dynamic shape support, runtime dependencies and weight licensing
   are not guaranteed; reject unsupported models, not silent approximations.
2. Establish feature-level and output-level parity on identical input poses
   against the pinned reference, including padded/ragged batches, atom mapping,
   missing/duplicate IDs, invalid and unsupported inputs. Record model graph,
   weights, feature schema, export tool, runtime/provider, dtype, device and
   tolerances. Benchmark feature construction, copies, inference, queueing
   and end-to-end time, not just neural kernel time. Initial explicit copies
   are valid; GPU-resident sharing requires independent lifetime/context tests.
   Optional inference must not break the prepared-only/offline empirical build.
   Requested model/provider failure must be explicit; preserve empirical
   output and mark the rescoring stage failed/partial without fabricating ranks.
3. Consider a native Rust model (e.g. Burn/Candle or targeted native Rust
   implementation) only after a selected model and measured need warrant the
   port. SafeTensors stores weights, not forward/feature semantics. Validate
   every unsupported operator, dynamic neighbor/scatter/reduction behavior
   and precision choice against the same reference. Reuse established
   libraries where appropriate; only optimize measured molecular operator
   bottlenecks with cuda-oxide. Do not promise general Python-to-Rust conversion,
   entirely Rust transitive dependencies, or zero-copy merely from an ONNX
   export. A Python-free runtime and a Rust-native model are distinct goals.
   Preserve no-gradient final rescoring as the first deliverable.

## 5. Refinement and search integration are separate work

A gradient-enabled model requires finite-difference checks against its exact
reported scalar and a defined molecular parameter projection. Rescoring
capability alone does not enable local optimization.

Using an external model inside global search additionally requires a batched or
chunked execution schedule, synchronization, latency/work budgets and explicit
acceptance semantics. It can change the search distribution and has to be
evaluated as a different algorithm. Do not insert per-step Python callbacks
into the native empirical hot loop as the implicit extension path.

If empirical energy selects candidates and another score ranks them afterward,
retain both scores and both rankings. Record which selection rule determined
the rescored subset; candidates never rescored must not appear to have model
predictions. Calibrated score combinations, if later implemented, need their own
versioned definition and quality evidence.

## 6. Work and verification mapping

FD-003 establishes the first molecular scoring and reporting contract. FD-014.01
implements the native profile capability boundary; FD-014.02/.03 are separately
prioritized Vinardo/AD4 work, and FD-014.04 defines supported custom terms.
FD-012.01/.02 implement an external adapter and no-gradient rescoring;
FD-012.03 considers gradient refinement or chunked search only with a concrete
need. See [implementation-backlog.md](implementation-backlog.md).

Required extension evidence includes invalid capability combinations, changed
parameter/cache identity, score units/direction, atom/pose ordering, error
propagation and any derivative/device comparisons relevant to the role.
Native scorer tests need expected molecular results; adapter tests need shuffled
responses, missing IDs and unsupported feature states. A framework import or a
dummy score returned from a callback is not completion evidence.
