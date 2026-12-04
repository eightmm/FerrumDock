# WS29-F [P1] — Integrated native preparation and conformer cache

Parent [#60](https://github.com/eightmm/FerrumDock/pull/60); design-only.
Baseline 1b5f07a9. Extends #30 M01–M04, #22/#46 typed runtime,
#25/#53 worker/credit scheduling, #44 ensemble and #54–59 Parquet.
A/D native preparation, B/C/E providers qualify separately. No new
scheduler, cache framework, graph or output schema.

## F01: In-memory path and capability resolution
Raw SDF/SMILES/receptor record -> validated state/topology -> conformer
set -> profile params/kinematics -> prepared task -> existing device
worker -> final result sink. Prepared fdmol/PDBQT path unchanged;
external pinned RDKit/Meeko remains explicit reference option. No
mandatory intermediate files, subprocess or Python for qualified
native path. Do not claim raw support until corresponding provider
and scorer capability row passes. Resolve effective native provider,
state/H/charge/generator policy and explicit ensemble intent before
work; record version and seed. Unsupported input is typed failure,
not silent external tool/CPU fallback, chemical state repair or
discard. Keep user interface minimal, no algorithm/codec/thread knobs;
internal versioned choices #50, scientific budget/seed/ensemble intent
separate from hardware policies.

## F02: Shared immutable state and cache
Reuse #30 DiskCache/CacheKeyBuilder and bounded memory cache.
Parent-chained keys: raw record bytes/digest and selection -> state/
graph/map and prep policy/tool/template -> conformer conditioned
geometry (or graph only for unconditioned embedding), generator/
parameter/seed/attempt policy -> typed/scorer profile/geometry ->
grid identity (box, frame, receptor member, spacing, profile/precision,
kernel version). Cache ligand ensemble once across receptors/seeds
where exact generator dependency matches; do not conflate protonation
or reference geometry. Receptor generation key includes pocket/
box/mobile partition. Immutable verified entries with byte quotas,
lease/eviction, concurrent misses single-flight under bounded ownership,
digest/schema validation, corruption not hit; never persist GPU
pointers. Shared graph arrays separate from coordinates; immutable
state atom map exact. Don't assume a cache hit eliminates scientific
work already spent; record origin/avoided work and reused identity.

## F03: Bounded execution
Reuse screen_intake multi-record SDF/JSONL, extend bounded SMILES
record intake with stable ordinal/record ID, malformed/oversized failure
row and input digest. Never load all library or all generated pairs.
CPU pool obeys total CPU budget (embedding and local solver nested
threads not multiplied); stage scheduling fairness, incremental ready
queue, dispatch when threshold/max wait/EOF/pressure, final tail flush.
Reserve prep/embedding O(N²), conformer retention, graph/cache, pinned
staging, GPU workspace, output credits in bytes and counts; safe
cancel/drain, no raw device handles crossing threads. A/D/B/C/E
generation failures retain terminal task/attempt outcomes, no pose
fabrication. Physical batch shrink cannot reduce conformer/scientific
budget. Track wall/CPU/queue/cache hit/miss, generated/accepted/rejected
and actual evaluation work, GPU idle and peak RSS/VRAM.

## F04: Canonical result integration
Record topology/conformer, original and actual used member, generator
name/version/parameter digest, policy/seed/energy/unit/model/availability,
parent and valid/invalid evidence, actual preparation effort and cache
provenance in existing #55 typed schema; update via #55 owner, no
parallel result format. Keep necessary generated geometry for standalone
SDF/paired receptor export; optional raw template unavailable explicit.
Distinguish input conformer records from final pose, not fabricated dock
rank or search effort. Preserve all task statuses in #58 durable
journal, immutable terminal retry rule, no silent rerun on recovery.
Never treat cache/conformer result as exact RNG/optimizer checkpoint.

## F05: Acceptance
Native vs prepared path same graph/coords/scorer and explicit starts
=> same scientifically selected results within declared tolerances.
No Python/C++ process or intermediate files for qualified native
fixture; explicit external reference still works. Cache exact hit/
miss/mismatch/state/seed/template changes/corruption and bounded
concurrent loads; multi-record bad input, slow prep/writer, EOF/cancel,
device failure and recovery preserve every task row and actual effort.
Multi-receptor reuse and ensemble matched IDs, source-independent
Parquet export, no duplicate pairs or oversubscription; measure actual
RSS, throughput and GPU wait. G owns promotion, actual GPU benchmark.
