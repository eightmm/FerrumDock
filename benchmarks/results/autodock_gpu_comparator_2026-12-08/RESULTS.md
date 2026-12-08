# AutoDock-GPU comparator

Frozen development cohort of 24 holo self-redocking targets and 10 seeds per target and preset. The analysis covers 480 planned AutoDock-GPU attempts. Direct receptor-frame heavy-atom RMSD at or below 2 Å defines top-1 or top-9 success. Every failure contributes to the planned denominator. Top-9 uses the best RMSD among up to nine poses returned by each engine. AutoDock-GPU ranks cluster representatives, so its four-run preset can contribute at most four poses to that metric. [Machine-readable analysis](analysis.json)

AutoDock-GPU 1.6 scored with AD4 using a requested threshold of 2,048 evaluations per LGA run. Cross-engine quality uses pose RMSD. The CPU Vina and FerrumDock CPU/CUDA rows come from the merged stage-one experiment. [Protocol](PROTOCOL.md) · [Merged comparator results](../external_comparator_2026-12-08/RESULTS.md)

| Arm | Preset and budget | Top-1 | Top-9 | Failures | Median command seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| AutoDock-GPU | low, 4 LGA runs | 56/240 | 68/240 | 0 | 0.4204 |
| AutoDock-GPU | high, 16 LGA runs | 78/240 | 104/240 | 0 | 0.4227 |
| vina_cpu | low, 2 | 113/240 | 140/240 | 0 | 6.1241 |
| vina_cpu | high, 8 | 124/240 | 160/240 | 21 | 22.7740 |
| fd_cpu | low, 4 | 46/240 | 55/240 | 0 | 0.8659 |
| fd_cpu | high, 16 | 79/240 | 94/240 | 0 | 1.1165 |
| fd_cuda | low, 4 | 43/240 | 43/240 | 0 | 0.7713 |
| fd_cuda | high, 16 | 78/240 | 86/240 | 0 | 0.7239 |

Each paired comparison uses the same target and seed at the same ordinal preset. LGA run limits, Vina exhaustiveness, and FerrumDock chains specify different amounts of search work. Matched-effort speedup is unavailable. The reported timings characterize each tested command and hardware allocation. The JSON analysis records observed ranges of common support without interpolating between preset measurements.

## AutoGrid geometry and preprocessing

Grid policy `cover` at 0.25 Å spacing. Validated grids enclosed the requested frozen box on every axis. 18/24 validated grids expanded at least one axis. Maximum absolute center displacement was 0.0005 Å and maximum full-width increase was 0.50 Å. The maximum single-face extension was 0.2505 Å. The two face extensions can differ because of center rounding. Axis order is x, y, z. [Map receipts](build-maps/maps.jsonl.xz)

| Target | Signed center shift (Å) | Actual axis bounds (Å) | Actual widths (Å) | Added widths (Å) |
| --- | --- | --- | --- | --- |
| 10gs | +0.000, +0.000, +0.0005 | [0.164, 20.664], [-3.826, 16.174], [17.344, 37.844] | 20.50, 20.00, 20.50 | 0.172, 0.00, 0.50 |
| 1az8 | +0.0005, +0.000, +0.0005 | [20.851, 42.351], [3.328, 23.328], [6.712, 27.212] | 21.50, 20.00, 20.50 | 0.379, 0.00, 0.50 |
| 1c83 | +0.0005, +0.000, +0.000 | [34.252, 54.752], [3.645, 23.645], [-7.158, 12.842] | 20.50, 20.00, 20.00 | 0.50, 0.00, 0.00 |
| 1c86 | +0.000, +0.000, +0.000 | [0.414, 20.414], [36.379, 56.379], [10.299, 30.299] | 20.00, 20.00, 20.00 | 0.00, 0.00, 0.00 |
| 1elb | +0.000, +0.000, +0.000 | [30.123, 50.123], [10.362, 30.362], [26.772, 46.772] | 20.00, 20.00, 20.00 | 0.00, 0.00, 0.00 |
| 1epr | +0.0005, +0.0005, +0.000 | [-6.790, 13.710], [19.944, 46.944], [6.299, 26.299] | 20.50, 27.00, 20.00 | 0.50, 0.427, 0.00 |
| 1etr | -0.0005, +0.000, +0.000 | [-46.792, -26.292], [-39.680, -19.680], [34.495, 54.495] | 20.50, 20.00, 20.00 | 0.50, 0.00, 0.00 |
| 1h1p | +0.000, +0.0005, +0.0005 | [23.197, 43.197], [35.932, 56.432], [9.537, 30.037] | 20.00, 20.50, 20.50 | 0.00, 0.50, 0.50 |
| 1h1q | +0.0005, +0.000, +0.0005 | [-4.139, 16.361], [33.550, 53.550], [40.811, 61.311] | 20.50, 20.00, 20.50 | 0.50, 0.00, 0.50 |
| 1hpx | +0.000, +0.000, +0.000 | [-5.139, 14.861], [-9.926, 10.074], [1.236, 21.236] | 20.00, 20.00, 20.00 | 0.00, 0.00, 0.00 |
| 1hsg | +0.000, +0.000, +0.0005 | [0.134, 23.134], [12.470, 32.470], [-4.391, 16.109] | 23.00, 20.00, 20.50 | 0.146, 0.00, 0.50 |
| 1if7 | +0.000, +0.0005, +0.0005 | [-13.640, 6.360], [-5.751, 16.749], [4.958, 25.458] | 20.00, 22.50, 20.50 | 0.00, 0.137, 0.50 |
| 1jla | +0.000, -0.0005, +0.000 | [-14.065, 5.935], [-45.899, -25.399], [15.269, 35.269] | 20.00, 20.50, 20.00 | 0.00, 0.50, 0.00 |
| 1k1i | +0.0005, +0.000, +0.000 | [-10.212, 10.288], [8.430, 29.430], [8.318, 28.318] | 20.50, 21.00, 20.00 | 0.50, 0.384, 0.00 |
| 1ppc | +0.000, +0.000, +0.000 | [-12.989, 7.011], [-4.276, 15.724], [14.627, 34.627] | 20.00, 20.00, 20.00 | 0.00, 0.00, 0.00 |
| 1stp | +0.0005, +0.000, -0.0005 | [1.170, 21.670], [-7.629, 12.371], [-21.623, -1.123] | 20.50, 20.00, 20.50 | 0.50, 0.00, 0.50 |
| 1t5z | -0.0005, +0.000, +0.000 | [-10.595, 9.905], [53.729, 73.729], [-5.588, 14.412] | 20.50, 20.00, 20.00 | 0.50, 0.00, 0.00 |
| 1tlp | +0.000, +0.000, +0.000 | [26.490, 46.490], [28.904, 48.904], [-16.022, 3.978] | 20.00, 20.00, 20.00 | 0.00, 0.00, 0.00 |
| 1v0p | +0.0005, -0.0005, +0.000 | [15.439, 35.939], [-11.967, 8.533], [24.753, 44.753] | 20.50, 20.50, 20.00 | 0.50, 0.50, 0.00 |
| 1x7j | +0.000, +0.000, +0.000 | [19.770, 39.770], [26.671, 46.671], [29.338, 49.338] | 20.00, 20.00, 20.00 | 0.00, 0.00, 0.00 |
| 1xow | +0.000, +0.000, +0.0005 | [17.440, 37.440], [-7.311, 12.689], [-6.297, 14.203] | 20.00, 20.00, 20.50 | 0.00, 0.00, 0.50 |
| 2p16 | +0.0005, +0.000, +0.000 | [-2.557, 17.943], [32.410, 52.410], [51.398, 71.398] | 20.50, 20.00, 20.00 | 0.50, 0.00, 0.00 |
| 3ptb | -0.0005, +0.000, +0.000 | [-12.106, 8.394], [4.366, 24.366], [6.748, 26.748] | 20.50, 20.00, 20.00 | 0.50, 0.00, 0.00 |
| 4er1 | +0.0005, +0.0005, +0.000 | [-7.098, 13.402], [19.351, 45.851], [6.038, 27.038] | 20.50, 26.50, 21.00 | 0.50, 0.053, 0.15 |

Maps were successfully built for 24/24 targets. Median observed AutoGrid subprocess time was 6.8364 s. Median full preprocessing time over successful maps was 7.2064 s. A successful map set was reused across all commands for the target. The table reports the component sum for a single command with one map build. The analysis also gives per-target command medians and the sum of ten commands plus one map build per preset. Component sums exclude queue time and gaps between measured components.

| AutoDock-GPU preset | Command plus one map median seconds | Observable sums |
| --- | ---: | ---: |
| low | 7.6523 | 240/240 |
| high | 7.7028 | 240/240 |

| Target | Successful map build (s) | Low median command (s) | High median command (s) |
| --- | ---: | ---: | ---: |
| 10gs | 10.3727 | 0.4206 | 0.4717 |
| 1az8 | 6.7410 | 0.4213 | 0.4205 |
| 1c83 | 7.9896 | 0.3700 | 0.4214 |
| 1c86 | 8.0415 | 0.4210 | 0.4218 |
| 1elb | 6.6013 | 0.4217 | 0.4207 |
| 1epr | 10.9558 | 0.5209 | 0.5717 |
| 1etr | 7.6338 | 0.4207 | 0.4723 |
| 1h1p | 8.4118 | 0.4213 | 0.4202 |
| 1h1q | 8.0357 | 0.4213 | 0.4221 |
| 1hpx | 5.8499 | 0.4208 | 0.4715 |
| 1hsg | 6.7790 | 0.4200 | 0.4720 |
| 1if7 | 8.2031 | 0.4199 | 0.4715 |
| 1jla | 20.2476 | 0.3699 | 0.4216 |
| 1k1i | 6.4336 | 0.4201 | 0.4719 |
| 1ppc | 5.8446 | 0.4211 | 0.4707 |
| 1stp | 6.4449 | 0.3712 | 0.4208 |
| 1t5z | 6.5203 | 0.3712 | 0.3715 |
| 1tlp | 8.2367 | 0.4214 | 0.4715 |
| 1v0p | 8.1019 | 0.4208 | 0.4711 |
| 1x7j | 5.6584 | 0.3717 | 0.3711 |
| 1xow | 6.6910 | 0.3707 | 0.3716 |
| 2p16 | 6.6649 | 0.4217 | 0.4208 |
| 3ptb | 6.1986 | 0.3694 | 0.4198 |
| 4er1 | 9.8727 | 0.4706 | 0.5216 |

## AutoDock-GPU timing and failures

CUDA device NVIDIA GeForce RTX 5070 Ti, driver 595.99.02. The GPU task used one pinned host CPU. Command E2E covers subprocess launch through exit or the 90 s timeout. Internal stage timings are shown where available and may overlap. [Map environment and accounting](build-maps/environment.json) · [Dock environment and accounting](dock/environment.json) · [Scalar runs](dock/runs.jsonl.xz)

| Preset | Stage | Observed / planned | Median seconds |
| --- | --- | ---: | ---: |
| low | run_seconds | 240/240 | 0.0110 |
| low | idle_seconds | 240/240 | 0.2840 |
| low | processing_seconds | 240/240 | 0.0055 |
| low | job_set_seconds | 240/240 | 0.3005 |
| low | cuda_setup_seconds | 240/240 | 0.1674 |
| high | run_seconds | 240/240 | 0.0155 |
| high | idle_seconds | 240/240 | 0.2855 |
| high | processing_seconds | 240/240 | 0.0215 |
| high | job_set_seconds | 240/240 | 0.3280 |
| high | cuda_setup_seconds | 240/240 | 0.1679 |

The native report gives the realized floor of mean energy evaluations per LGA run for each command. The requested threshold was 2,048 evaluations per run. The earlier exact-box 1C86 smoke command reported a floor mean of 14,292 realized evaluations per run. The table below uses only the COVER measurement cohort. [Exact-box smoke receipts](smoke-dock/runs.jsonl.xz)

| Preset | Observed / planned | Min | Median | P90 | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| low | 240/240 | 8,858 | 11,712 | 14,916 | 20,637 |
| high | 240/240 | 9,332 | 12,091.5 | 15,084 | 20,786 |

AutoDock-GPU failed attempts by stage were 0.
