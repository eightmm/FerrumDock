# CSA parents with short Monte Carlo trajectories

**Draft follow-up to the hard-MC checkpoint experiment.** This proposal concerns how CSA generates children. The checkpoint experiment asks which poses should restart a subset of *existing MC chains*. Qualify that cheaper intervention on development targets before spending GPU implementation time on a second controller.

## Matched child-generation experiment

Use a prepared rigid receptor, a single ligand state, the same 16 ordered starts, the hard Vina grid, opt00 BFGS + Armijo, and the same local and global evaluation caps. Start on the CPU. Reuse the parent sweep, cutoff schedule, nearest/worst replacement rule and stable tie-breaks in [CSA](../crates/fd-optim/src/csa.rs). Freeze bank membership while a parent batch is active. Give every admitted local solve a stable outcome ID and settle its actual evaluator work, including failures. Keep final-output clustering independent of bank decisions.

| Arm | Work assigned per parent | Parent for the next proposal |
| --- | --- | --- |
| Independent children | Four mutations, each followed by one local solve | Original CSA parent each time |
| Short MC trajectory | Four mutations, each followed by one local solve | Current MC state after hard-objective Metropolis acceptance at 1.2 kcal/mol |

Four is a proposed depth for the first comparison. Both arms use the existing MC mutation law, the same parent selection, stable random streams by parent lineage and proposal index, zero crossover, and the same number of offered children. Reuse the parent's qualifying hard score and coordinates at entry. For each completed block, offer eligible feasible local minima to CSA in the same deterministic order in both arms, including moves rejected for trajectory advancement. This fixes bank visibility while varying the trajectory. A proposal failure leaves the current state intact and consumes the actual work spent. If the global cap interrupts a block, settle the completed prefix and record the missed proposals. Add a one-step fixture where both arms produce identical proposals, bank and accounting under coupled RNG; then exercise uphill acceptance, rejection, cap truncation and an underfilled bank at four steps.

Record RNG identity, parent/child IDs, acceptance, hard score, number of distinct eligible minima before and after the checkpoint, candidate count and age of replaced bank members. Count each local call once even when both the observer and bank see the same outcome. Include existing MC, existing CSA with its native operators, and the checkpoint winner as separately labelled performance controls. The causal contrast is the two rows above. Compare achieved joint evaluations and wall time separately; variable BFGS work per proposal can leave the arms with different numbers of completed blocks.

## Existing GPU baseline

The benchmark already uploads an explicit shared cohort to native CSA. Its run records contain the FP32 packed-start hash, final bank, best pose and settled work. Native selection clusters the final bank with direct receptor-frame RMSD. The CPU observer sees more local minima and uses retained-graph clustering. Compare like-for-like returned pools and report direct and retained-graph metrics separately. A retained-graph symmetry match can pass the 2 Å threshold when direct RMSD fails. The candidate pool available to either scorer bounds the conclusions. [Native CSA benchmark](../crates/fd-cli/examples/search_policy_bench.rs) · [WS24](../docs/workstreams/24-native-population-search-and-ensemble.md)

On a CUDA-qualified machine, from the repository root, use a fresh directory and the pinned Rust toolchain for the existing baseline:

```sh
out=$(mktemp -d)
cargo run --release --locked --offline -p fd-cli --example search_policy_bench -- \
  --arms native_csa --cuda-device-ordinal 0 --complexes 3ptb --seeds 42 \
  --budgets 4096 --local-evals 32 --repeats 1 --source-revision "$(git rev-parse HEAD)" \
  --output "$out/native.jsonl"
python3 benchmarks/audit_search_policy_rmsd.py "$out/native.jsonl" --output "$out/audit.json"
```

The existing native CSA example accepts standalone fixed-evaluation runs. It does not execute the proposed hybrid. For a future device prototype, use explicit-start resident MC and native CSA controls with identical hard objective, initial cohort, output access, and candidate cap. Fingerprint source, binary, bundled PTX, starts, device/driver and actual mapping. Ascertain that chunk splits preserve candidate identity, selection order and budget, then measure synchronized search, bank-update time, transfers, end-to-end latency and ligands/second at the same host allocation. A fixed-wall claim needs a timed native runner covering both arms. Port only if the CPU contrast justifies the extra device bank synchronization.

## Decision and ranking

First use the 24 panel-v1 development targets with ten predeclared paired seeds per target. Compute direct valid Top-1 and Top-9 success at 2 Å, retained-graph diagnostics, per-target differences, and a paired bootstrap over targets retaining their seeds. Keep failed tasks in the denominator. Pre-register the numerical margin, primary endpoint and comparator before the panel. As a candidate gate, use the existing RFC's five-percentage-point quality improvement, positive lower 95% confidence bound and companion metric lower bound above −2 points. Report uncertainty if the panel cannot resolve that margin. Freeze the selected policy and binary before independent confirmation. [Search RFC](https://github.com/eightmm/FerrumDock/pull/90) · [Panel follow-up](https://github.com/eightmm/FerrumDock/pull/110)

Evaluate ranking *after* search on a frozen candidate list per arm, recording full-precision poses and IDs. Use the identical list for the hard-objective and each fixed-parameter FerrumScore ranker, with no coordinate minimization. Report best-of-list success as the sampling ceiling, rank-one success as the ranking outcome, unsupported targets and score cost. Keep the full-target and supported-subset denominators visible. Stage C used synthetic S2 parameters and found 21 of 24 targets supported; a new shortlist or a different parameter file requires its own result. [Stage C evidence](results/search_policy_rebh_2026-12-07/stage_c_ferrum_rescore.md)
