# Compose strict final physical pose admission from shared validators

Parent #188/#213 WS17 and #214 I1. Snapshot b64559ef. Draft implementation contract; no new validator capability claimed.

## Dependencies and code ownership
- #265 receptor graph contact reference, #267 bounded CPU FP64 receptor-ligand heavy-atom contact reference, #272 shared geometry reference/overflow checks, #217 strict feasible selection, #221/#240/#266 canonical row/replay.
- #263 joint refinement emits actual mobile receptor coordinates. Use them, not original rigid coordinates, for final checks. No second contact implementation; read actual API contracts and maintain legacy behavior for existing consumers.

## Implement
1. Define versioned physical-admission policy (diagnostic legacy vs strict opt-in) with explicit per-check availability/pass/fail, reason codes and threshold/units/radii source. Distinguish box feasibility from report.valid and final physical validity. Missing graph/reference/stereo data is not a passing strict check. Keep unknown/unsupported domain explicit.
2. In fd-chem use authoritative prepared graph and short-path exclusions for receptor checks once per receptor conformer. Reject malformed/unknown graph in strict domain; #265's C/N/O/S ATOM scope does not assert all hetero chemistry valid. In fd-scoring prevalidate immutable heavy-atom radii/index once, then use #267 over candidate actual coordinates. Select and document radius table/ratio and supported elements with independent reference fixtures; no blanket 0.5 Å threshold for protein-ligand sterics. Handle linked/covalent ligands and metals as unsupported until explicitly qualified.
3. fd-cli/finalization.rs consumes shared geometry reports, current ligand stereochemical state, bond length, finite coordinates, box, receptor-ligand contact and scoring/reference identity. Run on actual post-refinement coordinates; require post report for replacement coordinates and verify same ordered atom map. Never reuse pre-geometry after motion. Legacy ranking/fallback remains named and unchanged; strict ranking has no all-invalid fallback.
4. Sequence: valid search candidate -> bounded refine -> hard re-evaluation -> physical admission -> final recluster -> canonical publish. For failed refinement, retain old pose only under explicit fallback and after its own qualification. Invalid candidates stay archive-only with attempted work; all invalid => no_valid_pose with zero successful pose rows, not a lower-quality successful result.
5. Share the same admission result across dock/screen/ensemble and journal replay. Avoid per-pose receptor graph rebuild; measure/limit validator work and scratch. CPU FP64 final verification first, CUDA search may reuse only after same final CPU check.

## Acceptance
- Independent brute-force contact oracle at equality/ULP/cell boundaries, retained metals/unknown radii and declared exceptions; strict invalid reference, wrong coordinate count, NaN, bond drift, stereo inversion, severe clash and box failure.
- Good vs better-scored bad pose, all-invalid, refinement moving into/out of clash, receptor movement, no hidden work, same terminal receipt after resume. Verify old legacy fixture bytes/semantics where documented.
- Pinned fmt/clippy, fd-chem/fd-scoring/fd-optim and ws17/canonical/ensemble tests, small known physical cases. PoseBusters validation is independent; do not label all internal passes PB-valid or run full roster here.

## Agent delivery
Read AGENTS.md and PROJECT.md, the parent handoff and exact dependency diffs/checks. Implement in small code/test commits on an appropriate reviewed integration base, coordinate conflicting runtime files, and link this PR. Do not mark ready or merge this document-only draft as a completed feature. Record validation on exact code and remaining blocked cases.
