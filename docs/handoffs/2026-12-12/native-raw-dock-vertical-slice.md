# Native raw-to-dock CPU vertical slice and preparation admission

Parent #187 C3/C4 and #214 I2. Snapshot main b64559ef. This draft is an implementation handoff, not a runtime capability. Recheck prerequisite heads before coding.

## Preconditions and integration order
- #207 -> #227 -> #232 provides typed receptor graph; #208 -> #241 and #268 -> #271 provides qualified ligand/stereo chemistry. Integrate the actual dependency DAG; do not cherry-pick ancestor diffs twice. #222/#233/#247/#262 own typed ligand and embedding adapters. #210 owns cache identity. #270 is isolated spectator cleanup; do not enable it globally.
- First close one 3D SDF + PDB CPU Vina/Vinardo combination with explicit box and seed. The native preparation commands in main still build PDBQT/.fdmol bundles; typed adapter branches bypass the text round trip. Verify exact native graph runtime types against PreparedDock and writer types before choosing the in-memory boundary.
- Coordinate dock.rs changes with #217/#221. Keep normal prepared paths, native prep export commands and existing CLI defaults.

## Implement
1. Extract a reusable preparation result from native_prepare.rs/native_receptor_prepare.rs (including source mapping, H/charge/stereo ledger and policy). Use #222/#232 typed adapters, no invented PDBQT digest and no filesystem serialization/reparse solely to dock. If existing generic PreparedMolecule<NativeAtom> is incompatible with a concrete PdbqtAtom consumer, generalize that checked boundary incrementally; never round coordinates or drop stereo to make it fit.
2. Reuse dock::PreparedDock::prepare_loaded (verify actual signatures), resolved science and existing CPU search/finalize path. Add explicit raw-input options with conflict validation; initial CLI may admit only documented PDB + 3D SDF, one explicit box, one seed, MC opt00. Reject unsupported profiles, mmCIF/SMILES/2D or extra policies until separately implemented. Keep input-vs-final score and work identity separate.
3. Canonical adapter takes source digest, ordered chemical/state identity, exact prepared coordinates, frame/box, seed, profile/model/build and terminal outcome. Cache identity must bind all preparation policy and exact source. Cache hits cannot change result IDs or work interpretation.
4. For #270, first implement/test the runtime enclosure guarantee at every scored trial and grid query (including direct refinement and discarded evaluations). Its CPU FP64 cutoff proof is not valid for arbitrary atom excursions or CUDA. Bind the receipt to exact box, max spacing and all scorers; reject mismatches before allocation. Keep cleanup disabled until guarantee exists; do not silently clip poses, alter energy or delete pocket ions. Add strict fixed-column HETNAM/HETSYN/FORMUL validation as isolated chemistry follow-up.
5. Only after CPU parity, route same typed graph to CUDA via existing checked packing, then extend native SMILES/2D and screening in the prepared-library intake lane.

## Acceptance
- Tiny frozen standard PDB and stereo SDF fixtures: same atom order, coordinates, graph, charge, rotor/DOF and fixed-seed work/results vs equivalent explicit prepared input, accounting for documented fixed-column quantization rather than requiring false bitwise parity.
- Invalid state, conflicting flags, missing box, malformed cache, incompatible profile and unsupported cleanup all fail before search/device allocation. No partial successful canonical publication.
- Source map and identity replay on second seed/cache use; exported final pose matches final coordinates; no-driver/no-Python CPU package smoke.
- Run pinned fmt, clippy, fd-chem/fd-cli tests, focused CLI integration and reference workspace. Report exact commits, unqualified domains and any skipped CUDA evidence. No 308-target benchmark/default change.

## Agent delivery
Read AGENTS.md and PROJECT.md, the parent handoff and exact dependency diffs/checks. Implement in small code/test commits on an appropriate reviewed integration base, coordinate conflicting runtime files, and link this PR. Do not mark ready or merge this document-only draft as a completed feature. Record validation on exact code and remaining blocked cases.
