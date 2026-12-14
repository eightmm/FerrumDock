# Canonical mixed-profile and ensemble finalization closure

Parent #188/#213 R3b/R3c. Snapshot b64559ef. Focus on unimplemented result branches remaining after #217/#221/#240/#266. Draft handoff, not implementation.

## Dependency and order
- #217 strict selection; #221 multi-seed; #240 canonical CPU screen; #266 journal replay; #218 TSV export; #263 actual joint-refined coordinates, #225 multi-pocket; strict physical admission lane. Reuse canonical_dock.rs, canonical_screen.rs, codec/schema, ensemble_output.rs and existing finalize/select code.
- First CPU Vina/Vinardo direct minimize same profile; then supported CPU Vina/Vinardo -> Ferrum S0/S1/S2 mixed direct reference; then explicit multi-pocket/ensemble. Only admit combinations existing capability/profile/feature contracts support. Reject before expensive execution. Do not implement CUDA scheduler or new scorer in this lane.

## Implement
1. Extract the common canonical candidate/terminal adapter from existing single/multi-seed writers. Bind request to exact original source/state, receptor/ligand conformer, pocket frame/box, policy and objective parameter hash; observed execution separate. Keep search score, final direct objective, reporting correction, stage identity and rank scope separately. Do not invent missing search score or compare raw normalized scores across seeds/members/profiles.
2. For direct minimize and mixed refinement use real post coordinates and full refinement disposition + attempted work. Require actual hard common objective and strict physical admission; retain pre/post ranks and archive lineage, including rejection/truncation. No automatic pre-score fallback across profiles. Symmetry/direct recluster on final coords.
3. Multi-pocket/ensemble adapter: preserve receptor member, ligand member and source pocket IDs, declared allocation and per-member work. Canonical rows must reconstruct both actual ligand and modified receptor coordinates from #263, including retained H and mobile group order; a rigid-template receptor ID alone is insufficient. Keep per-member and pooled rank scopes explicit; only rank across equivalent common reference. For unsupported row/field semantics first revise versioned schema with migration/readers; never hide science in opaque legacy text.
4. Use canonical codec, bounded row/byte publication and terminal attempt contract; no SDF/PDBQT parsing to reconstruct canonical science. Legacy writer remains supported. Export from canonical data and validate FK identity, score term units, stereo and coordinate roundtrip.

## Acceptance
- Direct minimize moves candidate into duplicate basin; strict all-invalid; failed/truncated local work; S0 supported and missing features or mismatched parameters; hard re-evaluate final coordinates independently FP64, prove no cross-profile rank mixing.
- Two pockets and two receptor/ligand conformers; actual moved receptor group incl H, distinct IDs and stable pooled ties; exact terminal rows and legacy replay floor.
- No-clobber failure, bounded archive/row cap; Rust and PyArrow read independently. Run focused ws17/ws20/ws28 tests and workspace reference. No FerrumScore default promotion or PB2 large run.

## Agent delivery
Read AGENTS.md and PROJECT.md, the parent handoff and exact dependency diffs/checks. Implement in small code/test commits on an appropriate reviewed integration base, coordinate conflicting runtime files, and link this PR. Do not mark ready or merge this document-only draft as a completed feature. Record validation on exact code and remaining blocked cases.
