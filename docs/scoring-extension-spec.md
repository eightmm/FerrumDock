# Scoring profiles and future extension contracts

Status: native empirical design specification. Vina/Vinardo have CPU/CUDA
molecular paths. AD4 requires further native integration. FerrumScore and
external AI rescoring have been removed.

The purpose of this boundary is to allow another native empirical scorer to be added without rewriting atom identity, candidate storage or search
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
Only the initial Vina-style pair reference is implemented today.

## 4. Native score, minimize and final refinement

External AI rescoring (FD-012) is retired. Preserve stable molecular and pose
identity, component names, units, direction, gradients and device lifetimes for
native empirical profiles. Score-only evaluation, local optimization and
final direct rescoring/refinement must evaluate their declared scalar and
record the backend. If the search and final objectives differ (e.g. grid
versus direct), keep both scores and clearly identify the final ranking rule.
Unsupported combinations fail explicitly; no external model callback.

## 6. Work and verification mapping

FD-003 establishes the first molecular scoring and reporting contract. FD-014.01
implements the native profile capability boundary; FD-014.02/.03 are separately
prioritized Vinardo/AD4 work, and FD-014.04 defines supported custom terms.
FD-012 is retired; native empirical CUDA coverage is the current scope. See [implementation-backlog.md](implementation-backlog.md).

Required extension evidence includes invalid capability combinations, changed
parameter/cache identity, score units/direction, atom/pose ordering, error
propagation and any derivative/device comparisons relevant to the role.
Native scorer tests need expected molecular results and unsupported feature
states. A dummy score or a CPU fallback is not CUDA completion evidence.
