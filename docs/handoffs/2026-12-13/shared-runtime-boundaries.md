# Shared runtime boundaries and architecture maintenance

Part of #186/#188/#213/#214, following #281 queue. Current main's fd-cli/src/dock.rs (~12.9k lines) and screen.rs (~5.5k lines) include tests and multiple orchestration paths. Line counts alone are not a defect. Do not rewrite the CLI or create a new crate merely to reduce lines; finish actual behavior gates first.

1. After #217/#273/#221/#266 and #274, identify repeated request resolution, identity, candidate disposition and publication code. Keep scientific policies in existing owners (fd-chem, fd-scoring, fd-optim). Extract a small prepared request and resolved execution contract only where both paths demonstrably duplicate logic. Use current ResolvedScientificConfig and admission registry; no second flags parser or default.
2. After #275/#277/#278, consolidate finalization and sink adapters around one typed candidate/work/result contract. Preserve strict and legacy policies explicitly; coordinate with the canonical owners. All modes retain same terminal IDs and work. No conversion by reparsing legacy artifact files.
3. Isolate non-scientific orchestration helpers from CLI parsing by behavior-preserving module moves, one PR per seam. Use existing tests and compare source diffs; require golden CLI help/status/manifest parity, failed rows, multi-seed, resume/shard, mixed profile and ensemble outputs. No broad API/ABI rewrite.
4. Synchronize architecture, capability status and docs only with merged observed capabilities. This PR corrects architecture drift at b64559e; future capability updates should cite exact tests and hardware. Keep #280's CLI-specific diagnostic separate.
5. Once canonical raw CPU/GPU and screening gates pass, assess evidence-gated pruning of redundant CLI variants through #186, with migration and no unannounced breaking change.

No Rust behavior changes in this PR. Source-level documentation correction and precise refactor handoff. Future changes require pinned workspace checks, focused integration tests and assigned live GPU qualification where applicable. No automatic merge.
