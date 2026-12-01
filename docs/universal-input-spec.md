# Universal input and preparation gateway

Status: proposed implementation contract, not current CLI support. Companion to [prepared input](prepared-input-spec.md), [chemistry/scoring](chemistry-and-scoring.md), and [scoring extensions](scoring-extension-spec.md).

## Goal and limits

Accept ordinary protein and small-molecule inputs without requiring a user to manually convert to PDBQT. All paths converge on the existing validated prepared-input contract. Preserve the externally prepared strict path as the scientific baseline and keep CUDA evaluation independent of preparation runtimes. Do not promise universal chemical coverage, correct protonation, or arbitrary-ligand docking merely because parsing succeeds. This extends, not replaces, FD-001. FD-001 and the CUDA feasibility path remain the immediate critical path. This gateway can be developed independently once FD-001.01 is stable.

## Stages and data ownership

```mermaid
flowchart TD
  A[Raw input + explicit policies] --> B[Format reader / source records]
  B --> C[Chemical graph and identity]
  C --> D[Preparation backend / state selection]
  D --> E[Validated prepared molecule and provenance]
  E --> F[Scorer-specific parameterization]
  F --> G[CPU reference or CUDA engine]
  G --> H[Pose output through atom map]
```

Rust owns input selection, schema validation, stable identity, manifests, limits, caching, profile registry and execution. The initial optional chemistry adapter may use pinned RDKit and Meeko in an isolated local process; it is not a mandatory dependency of the prepared-only core or CUDA kernels. No network calls or automatic package installation during docking. Do not design a stable public plugin ABI prematurely. Native implementations may replace individual operations only after differential testing against the pinned profile.

Separate source structure (immutable raw bytes and record IDs), chemistry state (atoms, bonds, order/aromaticity, stereochemistry, charge, H state, coordinates), prepared view (retained/merged/generated atoms, rigid fragments, torsions, source maps), and scorer-specific typed view (scheme ID and version, params, pair eligibility). Reuse the existing prepared schema, adding a versioned provenance extension only if necessary. Avoid a second competing canonical schema. Unknown is distinct from false/zero. An atom ID is stable within one chemical state; different protonation/tautomer/stereo states get different state IDs and explicit cross-state mapping where meaningful. Reordering atoms or creating hydrogens is an explicit transformation.

## Input and capability matrix (target, not implemented)

| Format | Role | Initial target | Required policy |
|---|---|---|---|
| Prepared PDBQT + graph | receptor/ligand | FD-001 first | strict provenance and complete typing context |
| SDF/MOL V2000/V3000 | ligand | first raw ligand path | preserve graph, stereo, properties, record IDs, 2D/3D distinction |
| PDB / PDBx/mmCIF | receptor | first raw receptor path | model, chain, assembly, altloc, residue templates and nonpolymer policies |
| SMILES | ligand | after raw SDF | explicit state/stereo policy and deterministic conformer generation |
| MOL2 | ligand | after SDF | graph, bond/aromaticity and charge model provenance |
| PDB/mmCIF | ligand | conditional | authoritative component dictionary/SMILES or explicit inferred-bond profile; ambiguity fails |
| InChI, XYZ, other | optional | later | missing geometry/topology is not silently invented |
| FASTA | receptor | out of scope | structure prediction is a separate workflow |

Bare PDBQT can use a separately named Vina-inferred compatibility mode only after implementing and testing the pinned upstream connectivity algorithm; it cannot pass as authoritative graph. Format detection uses extension plus content validation; explicit format override is checked, not a license to accept malformed data. Multi-record SDF entries and selected model IDs produce distinct tasks. Compressed files are optional, bounded by decompressed size. Unsupported records fail with location rather than disappearing.

## Preparation policies and API boundary

Proposed mode semantics: prepared = validate existing artifacts, no chemistry changes; strict = only explicitly requested transformations, stop on unresolved ambiguity; auto = execute named, versioned policy for ordinary supported inputs and report every decision. Auto never means skip validation. Auto must not select a pH, remove a cofactor, neutralize, assign unspecified stereo or alter heavy-atom geometry silently. If pH-dependent enumeration is not requested or available, retain supplied state and report its provenance; do not claim physiological correctness.

Proposed CLI (not implemented):
```sh
ferrumdock prepare receptor -i receptor.cif --policy protein-standard-v1 --out prepared/receptor
ferrumdock prepare ligand -i ligands.sdf --policy ligand-preserve-v1 --out prepared/ligands
ferrumdock validate prepared/ligands/record-0001
ferrumdock dock -r receptor.pdb -l ligand.sdf --prepare auto --scoring vina --center 0,0,0 --size 20,20,20 -o poses.sdf
```
Exact flags must reconcile with [CLI/artifacts](cli-and-artifacts.md) before implementation. A docking search region is required unless a separately validated search-box derivation/blind-docking mode is selected. Format acceptance does not imply blind docking or pocket prediction.

Versioned local adapter request: input artifact digest and role, source record selection, policy ID/version, requested scorer preparation requirements, tool/version/environment lock, resource limits, output directory and seed if needed. Invoke executable with argument vector, never interpolated shell; use isolated temp directory, bounded stdout/stderr/input/output, timeouts and cancellation, deterministic record IDs. Verify exit and output schema/content hashes, do not trust backend claims. No arbitrary remote URLs or executable rules from structure files. Result includes per-record status, structured diagnostics, graph/coordinates, retained and removed/generated atom provenance, prepared PDBQT and sidecar if applicable, selected state, preparation hash. Reject partial/inconsistent artifacts as input; publish valid artifacts atomically. Backend unavailable is distinct from unsupported chemistry and invalid input. Prepared path remains available without Python.

Cache by original bytes/record ID, role, policy/version, selected chemical state, adapter/tool versions and settings, random seed, schema/typing versions and scorer requirements where they affect preparation. Include actual generated graph and coordinate digest in downstream cache keys. Never reuse a prepared structure for a different receptor selection, ligand state or charge scheme. Duplicate task IDs, stale cache, partial files, adapter crashes and per-record failure need explicit tests. Batch preparation returns one terminal status per requested record; use bounded CPU workers and backpressure rather than starting a Python interpreter per pose.

## Work and validation

FD-015 covers common gateway and runtime integration. FD-016 covers chemistry-specific ligand/receptor adapters. FD-017 covers profile assignment and cross-engine validation. The detailed ligand/receptor and typing specifications are separate companion PRs (proposed paths: docs/raw-molecular-preparation.md and docs/atom-typing-parity.md). Existing FD-014 still owns full alternative scoring kernels. Each profile must expose implemented input subset, required dependencies and failure policy; report preparation success, typed coverage, rejected/ambiguous cases, stage timing and mapping preservation separately from docking quality.

References: [Meeko ligand preparation](https://meeko.readthedocs.io/en/develop/lig_overview.html), [Meeko receptor preparation](https://apidocmeeko.readthedocs.io/en/latest/rec_overview.html), [RDKit documentation](https://www.rdkit.org/docs/), [PDBx/mmCIF dictionary](https://mmcif.wwpdb.org/). Pin actual releases, dependency locks, template/parameter hashes and licenses before implementation. No toolkit code or parameter file is imported by this proposal.
