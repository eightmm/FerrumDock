# Panel v2 Provenance, Slurm Accounting, and Raw Archives

## 1. Binary & Repository Provenance
- **Source revision:** `fd7fed5e0071cce2c9dba4f98e644cae312e28f7`
- **Worktree (bench/runtime):** `/home/jaemin/.cache/oh-my-setting/worktrees/oh-my-setting-scratch.40304fee83d36f41/wt-40304fee83d36f41`
- **CLI binary (`ferrumdock`):** `target/release/ferrumdock` — SHA-256 `d790930fc6e55989d99039956ffb3648ae9f1e482d2379878ff27df6820bc6b1`
- **CPU harness (`search_policy_bench`):** `target/release/examples/search_policy_bench` — SHA-256 `630685a5c6f93cfb57cb474677dd2ff6fc694ba50210f318a5e57eaffe469a48`
- **CUDA PTX SHA-256 (verified in `cuda_execution.ptx_sha256` across all GPU arms):** `b03b3db684e27435196aa659b7bf74786d2a47c32f57dd4fb72531dc2192a971` (`cuda_kernels=rust`, `warp-per-chain` for `--resident-mc`, `warp-per-pose` for host-controlled `csa`/`lga`)

## 2. Slurm Accounting (`sacct -X`)

| Slurm JobID | OMS Key | JobName | Tasks | State / ExitCode | Elapsed | Nodes | Scope |
| ---: | --- | --- | ---: | --- | --- | --- | --- |
| `2450` | `agy_stage_d_gpu_server4` | `fd-agy-gpu-dev` | 1 | `COMPLETED 0:0` | `00:20:22` | `server4` (1 GPU + 4 host CPUs) | Panel v1 `dev` (`24` targets × `20` seeds GPU + `ferrum-s0`) |
| `2451` | `agy_stage_d_gpu_server1` | `fd-agy-gpu-s1` | 1 | `COMPLETED 0:0` | `00:20:45` | `server1` (1 GPU + 4 host CPUs) | Panel v1 `dev` (`24` targets × `20` seeds GPU + `ferrum-s0`) |
| `2478` | `agy_p2_cpu_dev_v1` | `fd-p2-cpu` | 82 | `COMPLETED 0:0` | `00:00:05..00:06:56` | `server3,server1` (`1` CPU/task) | Panel v2 `dev` CPU (`82` × `5` arms × `30` seeds = `12,300` runs) |
| `2479` | `agy_p2_gpu_dev_s3_v1` | `fd-p2-gpu` | 1 | `COMPLETED 0:0` | `00:37:43` | `server3` (1 GPU + 4 host CPUs) | Panel v2 `dev` GPU half0 (`41` × `4` arms × `30` seeds = `4,920` runs) |
| `2480` | `agy_p2_gpu_dev_s1_v1` | `fd-p2-gpu` | 1 | `COMPLETED 0:0` | `00:37:14` | `server1` (1 GPU + 4 host CPUs) | Panel v2 `dev` GPU half1 (`41` × `4` arms × `30` seeds = `4,920` runs) |
| `2568` | `agy_p2_cpu_apoholo_v1` | `fd-p2-cpu` | 3 | `COMPLETED 0:0` | `00:00:06..00:01:28` | `server1` (`1` CPU/task) | Apo/Holo CPU (`3` pairs × `5` arms × `30` seeds = `450` runs) |
| `2569` | `agy_p2_cpu_multipocket_v1` | `fd-p2-mp` | 1 | `COMPLETED 0:0` | `00:26:20` | `server1` (`1` CPU) | Multi-Pocket (`10` targets × `3` modes × `20` seeds = `600` runs) |
| `2575` | `agy_p2_cpu_heldout_v1` | `fd-p2-cpu` | 39 | `COMPLETED 0:0` | `00:00:06..00:03:59` | `server3,server1` (`1` CPU/task) | Panel v2 `held_out` confirmatory CPU (`39` × `5` arms × `30` seeds = `5,850` runs) |
| `2616` | `agy_p2_gpu_apoholo_v1` | `fd-p2-apo-gpu` | 1 | `COMPLETED 0:0` | `00:00:03` | `server3` (1 GPU + 4 host CPUs) | Apo/Holo GPU `cuda_mc_matched_eval` (`3` pairs × `30` seeds = `90` runs) |

## 3. Freeze Manifests & Large Off-Repo Raw Archives

All tracked summaries in `benchmarks/results/search_policy_rebh_2026-12-07/` are `< 5 MB`. Large compressed raw JSONL/JSON logs and verbose per-run `search_policy_comparison.py --summary-json` audit files (`stage_e_*_audit.json`) live outside the git repository under scratch (while their compact `.md` audit summaries remain in `benchmarks/results/search_policy_rebh_2026-12-07/`):
- `SCRATCH_ROOT`: `/home/jaemin/.gemini/antigravity-cli/brain/e45ef61f-f5fc-437e-8816-ef57523cddb7/scratch/search_policy_rebh_2026-12-07`
- `P2_DIR`: `$SCRATCH_ROOT/panel_v2_100plus`

| Artifact | Size (Bytes) | SHA-256 |
| --- | ---: | --- |
| `$SCRATCH_ROOT/stage_a_30seed_equal_evaluations.jsonl.xz` | `6,184,712` | `7417e4f4cdcb50f0a2e4751d6c0bb0ac40099126ebe1ab2d3b4d4376b892309d` |
| `$SCRATCH_ROOT/stage_b_dev_20seed_equal_evaluations.jsonl.xz` | `27,553,528` | `36db9f0735466e40edd45dd8bfce9c312df6a872b9e9600e7f6f181317deea86` |
| `$SCRATCH_ROOT/stage_b_heldout_20seed_equal_evaluations.jsonl.xz` | `12,014,460` | `0b9b5f662d63849e7ce9f2baa7d451676ccd39075ca37f359a6a1fab9603f85d` |
| `$SCRATCH_ROOT/stage_c_dev_rescored_poses.jsonl.xz` | `1,203,328` | `a07b2fbebac82ff163b3bcd8065ea959c66080c2e408f8ba9ce4b8327f0f2a86` |
| `$P2_DIR/cpu_dev_merged.jsonl.xz` | `129,486,772` | `ebd0537dee254055efea4e846d650f50a39d5c8016c71f7a35baf022c2d43a13` |
| `$P2_DIR/cpu_heldout_merged.jsonl.xz` | `61,413,088` | `e787de94ca1cdc17eb5392a6a679296bdadfbb2d3077746b9aea405fd002fe19` |
| `$P2_DIR/apo_holo_merged.jsonl.xz` | `4,221,752` | `0a1ab8642eb990b0ac79d6e1f557dbde41dd8df3c2a583935af65189232156ab` |
| `$P2_DIR/gpu_dev_half0.json` | `9,276,862` | `91b213d6476b3a7f9ea81bdedf8cfb605ef7c8e87751c774a7bb20366e2ddf99` |
| `$P2_DIR/gpu_dev_half1.json` | `9,276,175` | `dd05618f70a4ecc57a85fbca18b7357225cd97d331793d3be4c211606af86f8a` |
| `$P2_DIR/gpu_apoholo.json` | `45,430` | `a4ea621d8701a65f4a96c70806a820de4c043f697c5ef75fffe443380b1822a0` |
| `$P2_DIR/mp_results.json` | `235,474` | `9fe6a448923369b95d7022503901de9e72823e5009347f2064228fd6cf6b17ac` |
| `$P2_DIR/stage_e_panel_v2_dev_audit.json` | `134,428,651` | `a2c26dd231c9c2d641cccae30f18ed4b90c9f75f1dd1d03bf6966b537f4d6a98` |
| `$P2_DIR/stage_e_panel_v2_heldout_audit.json` | `63,979,655` | `690b7ff4f3753878743bd5a93415d039a9ba09bfd31b61bcb0f29d91d3a984c4` |
| `$P2_DIR/stage_e_apo_holo_audit.json` | `4,995,246` | `b9f53cbdbcaa81b63d4c4d346ad4849dbe7936972e090fe89bc38517566b4f01` |

### Split & `dev` Freeze Verification Chain
1. `stage_b_dev_frozen.sha256` froze Panel v1 `dev` (`24` targets × `20` seeds) prior to Panel v1 `held_out` (`11` targets).
2. `panel_v2_split_frozen.sha256` froze the Panel v2 split (`82` `dev`, `39` `held_out`) and `panel_v2_manifest.json` (`121` wwPDB CC0 1.0 Public Domain complexes) prior to docking.
3. `stage_e_panel_v2_dev_frozen.sha256` froze Panel v2 `dev` outputs (`stage_e_panel_v2_dev_analysis.{json,md}`, `$P2_DIR/stage_e_panel_v2_dev_audit.json` relocated byte-identical off-repo, `stage_e_panel_v2_dev_audit.md`, `$P2_DIR/cpu_dev_merged.jsonl.xz`) prior to submitting confirmatory `held_out` (`Job 2575`).

## 4. Exact Reproduction Commands
- **CPU harness (`search_policy_bench`, per-target Slurm array):**
  `search_policy_bench --fixtures "$FIX_DIR" --complexes "$CX" --arms mc,lga,csa,rebh_noswap,rebh_swap --seeds 42..71 --budgets 32768 --local-evals 128 --repeats 1 --grid-threads 1 --source-revision fd7fed5e0071cce2c9dba4f98e644cae312e28f7 --output "$OUT_JSONL"`
- **GPU arms (`ferrumdock dock`, batched 30 seeds `42..71`, Slurm `--gres=gpu:1 --cpus-per-task=4`, no `--cpu-threads` flag -> `cpu_threads=4` for host grid build):**
  - `cuda_mc_matched_eval`: `--backend cuda --device-ordinal 0 --resident-mc --optimizer opt00 --scoring vina --rmsd-metric direct --exhaustiveness 16 --mc-steps 15 --local-evals 128 --num-modes 9 --seeds 42..71`
  - `cuda_csa_matched_eval`: `--backend cuda --device-ordinal 0 --search-strategy csa --optimizer opt00 --scoring vina --rmsd-metric direct --exhaustiveness 8 --mc-steps 30 --local-evals 128 --num-modes 9 --seeds 42..71`
  - `cuda_lga_matched_eval`: `--backend cuda --device-ordinal 0 --search-strategy lga --optimizer opt00 --scoring vina --rmsd-metric direct --exhaustiveness 8 --mc-steps 66 --local-evals 128 --num-modes 9 --seeds 42..71`
  - `cuda_mc_12x_budget`: `--backend cuda --device-ordinal 0 --resident-mc --optimizer opt00 --scoring vina --rmsd-metric direct --exhaustiveness 64 --mc-steps 47 --local-evals 128 --num-modes 9 --seeds 42..71`
- **Multi-Pocket (`ferrumdock dock --pocket-set` vs single-pocket controls, seeds `42..61`):**
  - `multipocket_3x6_18starts`: `ferrumdock dock --receptor receptor.fdmol --ligand ligand.fdmol --out-dir ... --mc-steps 15 --pocket-set <cx>_sites.txt --exhaustiveness 18 --local-evals 128 --seed <s_i> --num-modes 9 --cpu-threads 1`
  - `single_pocket_18starts` / `single_pocket_6starts`: `--box-json box.json --exhaustiveness 18|6 --mc-steps 15 --local-evals 128 --seed <s_i> --num-modes 9 --cpu-threads 1`
