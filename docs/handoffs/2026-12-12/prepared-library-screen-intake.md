# Screen verified typed prepared-library rows without re-embedding

Parent #187/#214 I2. Snapshot b64559ef. Specific next increment left open by #262; docs-only handoff awaiting code/tests, no current CLI support claim.

## Base and scope
- #230 bounded SMILES rows -> #243 prepared snapshot -> #246 checked RowWalk -> #253 bounded workers -> #262 typed shard compatibility (head 747f045a at inspection). #262 stores exactly one conformer per physical source row and qualified Vina only. #266 owns canonical CPU screen journal seals. Coordinate one screen.rs owner.
- crates/fd-cli/src/prepared_library.rs Library::open, read_shard, walk, RowWalk::finish; codec::StoredMember contains EmbeddedPreparedMember and explicit-H stereo metadata. Use that verified state; never re-embed from SMILES, derive from pose files or expose unchecked decoded members.
- First one prepared receptor, one box, CPU Vina, existing MC budget; no new scheduler or library format. Explicit opt-in library screen input mutually exclusive with task manifest input. CLI syntax is to be finalized against existing parser.

## Implement
1. Expose a minimal crate-private verified row intake interface (ordinal, row/source digest, label, rejection receipt or typed owned member) from existing checked walk. Keep full validation and manifest totals/chain; one shard resident, bounded transfer queue. Downstream must call finish after EOF. Late shard/manifest error must never look like complete success. Either preverify the immutable library and verify consumption again or stage output/journal with an explicit incomplete input outcome; specify trust/no-clobber and mutation tests before exposing.
2. Reuse existing screen task preparation/dispatch and receptor-grid cache; adapt typed member into the common prepared request boundary without PDBQT reparse. Preserve explicit hydrogen ledger, stereo, chemical state, member identity and exact coordinate bits. Reject unsupported profile or input format before device/search work.
3. Deterministic task IDs bind library manifest/chain and physical ordinal, receptor identity, box, resolved science and seed. Duplicate identical SMILES are distinct task rows, may share immutable preparation only; rejected/blank rows receive explicit terminal preparation failure, zero docking evaluations, no pose. No row renumbering/filtering. Preserve stable ordering across shard/worker widths.
4. Canonical CPU screen path via #266: one terminal attempt per row, existing seal/digest/work accounting. If input stream fails late, no finalized complete batch; preserve only explicit partial recoverable journal per existing contract. Resume binds exact library digest, row span and input identities. Track resident decoded bytes, queued bytes and output credits, not just row count.
5. After CPU end-to-end acceptance, adapt same rows to #235 compatible CUDA ticket packing, tail flush and memory admission; CUDA canonical sink dependency is a separate lane. Do not turn on direct-library CUDA prematurely.

## Acceptance
- Tiny library with duplicates, blank/unsupported rows and uneven shards; terminal rows exactly source order; no extra embedding; one vs multiple CPU workers produce same identities/effort and poses under declared determinism.
- Corrupt shard/manifest/row-chain, symlink/mutation, late error, cancel, exact resume, final partial batch, mismatched receptor/policy, Vina-only admission and memory envelope. No hidden budget reduction.
- Compare one admitted row against direct typed prepared CPU run; external Parquet reader and exact exported geometry replay. Existing 2051-row snapshot evidence is not screening throughput. No million-row or full PB2 run in this increment.

## Agent delivery
Read AGENTS.md and PROJECT.md, the parent handoff and exact dependency diffs/checks. Implement in small code/test commits on an appropriate reviewed integration base, coordinate conflicting runtime files, and link this PR. Do not mark ready or merge this document-only draft as a completed feature. Record validation on exact code and remaining blocked cases.
