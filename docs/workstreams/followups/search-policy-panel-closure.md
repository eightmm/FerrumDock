# Execution handoff: search-policy selection (P0)

Baseline: c10ec36. Supersedes no existing design. #91 has landed temperature-only RE-BH, and search_policy_bench.rs already accepts rebh_noswap/rebh_swap. #90 defines the scientific exchange protocol; #98 defines pocket/receptor extensions. #109 provides a 35-target frozen panel (24 dev / 11 held out) and a matrix generator, not completed measurements. Do not reimplement these.

## S1: make the existing panel executable
- After #109 lands, bridge its immutable matrix rows to crates/fd-cli/examples/search_policy_bench.rs, using the existing --fixtures, --complexes, --seeds, --budgets/--time-budgets-ms, --arms, --source-revision flags. Update #109's stale custom-arm classification only when its executor actually supports both replica arms. A generated matrix is not a run receipt.
- Start a four-anchor smoke with all five arms, then dev only, >=5 seeds, identical 16 initial poses, BFGS opt00 and common retention. Validate input hashes, planned vs observed task IDs, actual joint/value-only work, failures, initial cohort and output identities. Run eval-capped and separately timed experiments; record wall vs search vs grid and preparation.
- Retain native and common top-1/top-9 output, symmetry/direct RMSD, geometry validity, target-level paired bootstrap, all failed rows in denominator. Record per-edge swap attempts/acceptance, round trips and cold-reference recovery. Compare swap vs no-swap as a causal ablation; MC/LGA/CSA are separate controls. LGA 1.0 local search is the historical pilot setting, not the default 0.25; report and isolate that distinction.
- Freeze decision criteria from #90 before seeing outcomes. Freeze one dev-selected policy/config/hash before held-out; require explicit held-out confirmation per #109. Do not retune after held-out.

## S2: eligible follow-ups only
- If #90 gates justify it, integrate the fixed RE-BH variant into typed dispatch (search_strategy.rs, dock.rs, screen.rs, research_api.rs) with explicit accounting and capability tests, keeping MC default pending independent scientific promotion. First support CPU and GPU-evaluated host controller; actual device-resident exchange is a later gated implementation.
- If temperature-only is not competitive, report negative result; do not add MCTS or a hybrid by default. Steric-only Hamiltonian exchange requires same-pose cross-Hamiltonian evaluations, cached score validity and reference-only output; separate four-arm ablation with exchange off/on and complete work ledger. No free exchanges for cross-objective evaluations.
- After global policy decision, compare opt00/opt01 and geometry-aware scaling in matched cohorts (WS10); optimizer policy depends on observed quality/latency, not unbounded combinations. Pocket allocation and side-chain extensions follow #98, only after fixed-receptor baseline.

## Acceptance
Executable dry-run and smoke tests for missing/duplicate/tampered rows, failed rows, held-out guard and arm identity; pinned executable/PTX/manifest, raw JSONL and report for each stage; no claimed GPU results unless actual device runs. Do not write held-out outputs to git without appropriate data/provenance review. Use cargo test --workspace --locked --offline and existing Python benchmark tests. No default change in this handoff.
