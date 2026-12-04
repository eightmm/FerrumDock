# Prepared-input prefetch for screening

A single-device CUDA `screen` with multiple tasks and at least two in-flight
slots can run input preparation and output writing alongside docking. The
automatic policy budgets one CPU thread for the CUDA owner, one for writing,
and one for preparation. Both the configured CPU thread limit and available
cores must accommodate the workers. The batch manifest records the effective
`prep_prefetch` and `output_worker` settings. Existing benchmark commands can
still request a producer with `--prep-prefetch`.

Before the producer opens an input, the pipeline reserves a host item and
spare nominal host bytes, leaving staging headroom for admitted tasks. One
producer reads one requested task at a time. Its cumulative read allowance
covers both prepared manifests, their referenced PDBQTs and the box file. A
successful handoff transfers the reservation to the normal admission path.
When CUDA work is ready, the owner gives further inputs one shared 1 ms
window per admission pass before dispatch. The CUDA owner retains its grid
and session throughout.

If a file is too large for speculative preparation, the worker drops its
partial input. The owner drains earlier work and tries ordinary inline
preparation under the existing task capacity rules. This lets a large input
use the available budget without requiring a new CLI option. Results and
scientific effort remain keyed to the original manifest task and seed.

The batch manifest's `input_preparation` section reports three measurements.
`prefetched_tasks` counts input results delivered by the worker, including
preparation errors. `inline_fallback_tasks` counts tasks routed to exclusive
inline preparation. `discarded_prefetch_ms` measures time spent on speculative
preparation that had to be retried. These counters are zero with prefetch off.

The scheduler's host byte counters track nominal admission and staging usage.
Parser objects, allocator overhead, grid construction and OS caches contribute
separately to process RSS. The current single-GPU qualification compares the
complete default pipeline with the same workload limited to one in-flight
task. [Qualification procedure](../benchmarks/fd010_screening_report.md#qualifying-the-current-automatic-scheduler)
