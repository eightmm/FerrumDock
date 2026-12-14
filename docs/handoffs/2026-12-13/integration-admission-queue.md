# Integration admission queue — 2026-12-13

Baseline: `b64559ef8835d40b3d7cf5ae7fe0234901d08c04`. 82 open PRs, 45 target main, 37 are stacked; 79 draft, three ready for review (#207, #208, #254). Ready for review is not merge approval. This is a coordination supplement to #214 and #186–192; the child code PRs remain owners. It is not a request to merge all branches. The attached immutable snapshot records all PR identities and lanes; refresh before every admission.

## Read-only stack inspection

```sh
gh api 'repos/eightmm/FerrumDock/pulls?state=open&per_page=100' --paginate --slurp > /tmp/fd-open-prs.json
python3 tools/pr_stack_audit.py /tmp/fd-open-prs.json
python3 tools/pr_stack_audit.py docs/handoffs/2026-12-13/open-pr-snapshot.json
python3 -m unittest discover -s tools/tests -p test_pr_stack_audit.py -v
```

The tool reports declared base/head topology, unknown bases and parent SHA disagreement; depth is not a merge priority. It cannot infer semantic dependencies, actual ancestry, review/CI state, conflicts, or cross-branch cherry-picks. A snapshot can race concurrent updates. Refresh head/base, inspect compare and exact checks before admission. No credentials, write APIs, runtime dependencies or automated merges.

## Work queue (semantic gates, not blind numeric order)

| Wave | Existing ownership | Required action before release |
| --- | --- | --- |
| A0 CI | #219/#254 | Choose one reviewed CI implementation, confirm hosted checks on exact head; do not apply both. Compare workflow diffs before retiring duplicate. |
| A1 foundations | #207/#208/#210/#272/#280 | Independent reviews, focused tests, strict workspace. Fix cache failure rollback and exact geometry failure cases; distinguish historical GPU evidence. |
| A2 harness | #209/#236/#237/#238/#239/#242/#264/#269 | Pair each reader with actual producer; preserve failed and unknown work; seal frozen roster and artifact SHA. No performance claims from partial receipt. |
| B1 canonical | #217/#273/#221/#218/#240/#266 | Check actual base stacks; finish hard-rescore selection, require new geometry on changed coords, then multi-seed and CPU screen replay. Do not lose #273 on rebases. |
| B2 strict physical | #265/#267/#272/#275 | Integrate actual final ligand/receptor geometry; unsupported checks explicit; no all-invalid success; retain failed work. |
| C1 typed chemistry | #207/#208/#222/#227/#232/#241/#244/#248/#249/#251/#252/#255/#256/#257/#259/#260/#261/#268/#270/#271 | Review chemistry scopes and stacked parents; no silent deletion or state changes. Re-run mapped parity and 308-target preparation only; use independent blocker audit to choose next rule. |
| C2 vertical slice | #274, B1/B2 and C1 | CPU PDB+3D SDF raw→typed graph→common dock→canonical result; then CUDA same request and actual qualification. |
| C3 prepared library | #230/#233/#243/#246/#247/#253/#262/#276 | Stable row identity and typed conformers, bounded preparation/intake, no re-embedding; CPU screen then resident CUDA. |
| D1 GPU correctness | #189/#215 | Reproduce 4070 Ti SUPER 1HSG CR-06; investigate first divergence, no relaxed threshold, no fake fallback. |
| D2 resident + search | #211/#235/#194/#212 | Reuse existing controller and ticket scheduler. Count identical work and test deterministic seed identity, checkpoint hard-bank promotion, all-invalid behavior. CPU first; CUDA after D1. |
| D3 canonical coverage | #277/#278, B1/B2/C2/D1/D2 | Mixed profiles, minimization, actual ensemble identities; canonical CPU shard/merge first, then CUDA fresh, resume/multi-device, exactly-once terminal rows. |
| E1 geometry | #216/#229/#231/#250/#223/#226/#279 | Review analytic FF terms, fixed-atom Cartesian relaxation, conformer lineage and same-model strain. Explicit chemical state, no UFF/MMFF or binding free-energy claims. |
| E2 pockets/flex | #220/#225/#224/#228/#258/#263/#192 | Automatic cavity→existing pocket runtime; one total budget; validate actual joint coordinates, coupled terms, fixed backbone and ranking before export. |
| E3 profiles | #191 | Separate Vina spline parity, AD4 resident/screen, S0 coverage/ranking and fixed S1/S2 scientific validation; no trained fitting or CUDA port without evidence. |
| E4 sustained and release | #189/#186, #278 | 1/2/4 GPU fixed/scaled-work throughput, queue/cache/output telemetry, fault/recovery, FD-013 clean host and notices. Profile before changing kernels. |
| F confirmation | #190/#214, all required gates | Freeze exact binary/policy/dataset, matched-effort and matched-time comparison including failures, PB-valid symmetry RMSD, external baselines. Full cohort only on owner authorization. |

All 82 PRs are classified once in the snapshot. Parent handoffs (#186–192, #212–214, #274–279) are coordination/spec work, not merged capabilities. Check actual git ancestry for semantic cross-dependencies, especially #263, #266 and composed preparation branches. Retarget children only after the corresponding parent is admitted; compare reviewed patch bytes and rerun gates. Do not squash or force-push another agent's work.

## Per-increment admission

- Record exact candidate tree and parent SHA(s), diff scope, owner and dependent PRs. Confirm no competing implementation and source review.
- Run repository AGENTS.md pinned Rust format/Clippy/workspace, focused tests, release build and CLI checks; Python policy tests when relevant. An older green run does not qualify a rebased tree. Separate ignored, blocked and unrun checks.
- For CUDA changes, require assigned hardware, binary/PTX SHA, driver, exact device, numerical reference, failure accounting, and relevant end-to-end test. CPU CI does not qualify CUDA.
- Preserve explicit unsupported chemistry and same scientific budgets; distinguish search, local optimization, finalization and all failed work. Strict canonical result must not publish invalid post-refinement coordinates.
- Keep existing owners and drafts until implementation and evidence exist. No automatic merge, no default changes or bulk benchmark in this coordination PR.

## Prioritized follow-through

1. Resolve A0 and A1. Review #207/#208 independently; #254 and #219 overlap. Do not merge a draft or redundant fix without review.
2. Advance B1/B2 and C1 in parallel on their declared bases; stop on any scientific invariant regression.
3. C2 is the first usable native product milestone. Use small real PDB+SDF smoke, including rejected cases. Prepared-input path remains available.
4. D1/D2/D3 are required before claiming native GPU screening support. Then compare CPU/GPU throughput on frozen identical inputs, with planned denominators, no private data committed.
5. Extend E only after correctness; run E3/E4 as gated increments rather than opening new algorithm families. Review all snapshot lanes at each milestone.
