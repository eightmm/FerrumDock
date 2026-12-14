# Selected search policy: steric-cooperative-v1 (CPU reference)
Related: #190 (search policy handoff), T08 (#174), RE-BH R2 (#120).

This increment chooses **one** fixed two-epoch recipe, not a family of new
search engines. Reuse the existing counted steric-bank controller; no swaps,
dynamic lambda allocation, adaptive chain budgets, new dependencies or default
changes.

- 16 CPU reference slots, four replicas at each lambda (1.0, 0.8, 0.6, 0.4);
  caller supplies the matching scoring evaluators. Metropolis MC with local
  optimization uses each slot's own objective.
- Reserve 15% of the total fixed evaluation cap for hard-reference promotion.
  Use the existing T08 two-thirds exploration checkpoint. Per-slot, per-epoch
  RMSD-diverse soft queues retain candidates under their own lambda; never rank
  different lambdas together.
- Spend at most half of the reserve at the checkpoint. Minimize under the hard
  objective, check feasibility and geometry, and offer only qualified candidates
  to the common 16-member 2 Å CSA-style bank and hard output archive. Hard
  donors also contribute. This lets soft-discovered basins affect subsequent
  search, unlike terminal-only T08 S1.
- Two hard recipient slots restart from bank members; two use fresh starts.
  On bank underfill use the existing fresh-start path. Other slots continue;
  no restart for a slot without remaining work. Unspent promotion reserve
  rolls into terminal promotion. Count every attempted solve, including errors.
- Rank final candidates only using the hard objective and existing clustering.
  A soft score alone never admits a pose to the hard bank or output.

API: `fd_optim::run_steric_cooperative`, ID
`fd_optim::STERIC_COOPERATIVE_V1`. The caller must bind all evaluators to
the same ligand/receptor/box/chart and validate the geometry. The historical
T08 four cells retain terminal-only promotion and their IDs. New diagnostics
identify the cooperative run, checkpoint promotion work and qualified count.

Added synthetic unit tests for checkpoint promotion feeding bank restarts,
determinism, budget accounting, hard-score replay, and failed geometry. No
large-panel performance claims. Local compilation and GPU validation are not
available in the authoring environment; review CI before merge. This is the
CPU reference, not yet a CUDA-resident kernel or a public docking CLI mode.
Once the CPU contract is verified, the next implementation increment is the
same fixed policy on the existing resident MC engine (existing grid plus
repulsion component, bounded epoch-boundary queues and hard bank), with
Rust-authored PTX and independent numerical checks. Do not add new policy arms
until this one is operational. Larger benchmarking is intentionally deferred.
