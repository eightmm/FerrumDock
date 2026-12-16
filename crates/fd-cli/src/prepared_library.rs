//! Opt-in native prepared SMILES library snapshot (`fd-prepared-library-v1`).
//!
//! `build` reads one `.smi` file once, prepares each row as a single
//! deterministic Vina conformer and writes fixed-size row/byte shards plus a
//! final checked manifest into a private staging directory, which is then
//! published with one atomic no-replace rename. `open` reads only the manifest;
//! `Library::read_shard` loads, digest-checks and structurally revalidates one
//! shard on demand. Resume and screen coupling are later slices: a root with no
//! valid manifest is never opened as complete.
//!
//! The format is deliberately distinct from `fd-result-v1`: the result codec is
//! bound to result tables, task/pose identity and Parquet, none of which fit a
//! typed prepared-atom/graph/state record, so only the atomic staging
//! primitive is shared.
//!
//! Layout of a published root: `prepared-library.manifest` and
//! `shard-NNNNNN.fdpl`; shard file names are derived from the index, never read
//! from the manifest. Every physical `.smi` row has exactly one entry with its
//! ordinal, byte offset, row digest, terminal reason and (for prepared rows) the
//! exact member. There is no duplicate set: equal SMILES are separate rows.

use crate::result_dataset::screen::{random_id, Staging};
use crate::{CliError, Options};
use fd_chem::native_embedding::{
    derive_member_seed, embed, parse_smiles, rederive_member, EmbedOptions, EMBEDDED_SMILES_SCHEMA,
    PROFILE_ID,
};
use fd_chem::native_ligand::NativeProfile;
use fd_chem::sha256_hex;
use fd_cli::screen_intake::{
    BackpressureLimits, BatchTicket, BoundedIntake, IntakeLimits, LineEnd, Poll, SmilesRejection,
    SmilesRow, SmilesRows,
};
use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Cursor, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{mpsc, Mutex};

mod codec;
mod intake;
use codec::{DecodedMember, Reader, StoredMember, Writer};

pub(super) const HELP: &str = "ferrumdock prepared-library build --smiles-file PATH --out DIR [--seed N] [--rows-per-shard N] [--shard-bytes N] [--prepare-workers N]\n\
     ferrumdock prepared-library inspect DIR [--row ORDINAL]\n\
     ferrumdock prepared-library verify DIR\n\
     Experimental opt-in native snapshot of a .smi library (one row per line: SMILES or SMILES<TAB>label).\n\
     build prepares each row as one deterministic Vina conformer (fd-dg-v1, complete-valence polar H) and\n\
     records exactly one terminal entry per physical row: prepared, or a rejection reason. Duplicates are\n\
     separate rows. A hard framing failure (line/byte/row limit, I/O) aborts and publishes nothing.\n\
     An entry is limited to --shard-bytes minus 20 bytes of shard header and frame. A prepared entry over\n\
     that limit is kept as an entry_too_large row; if even that member-less row does not fit (for example a\n\
     long label), build aborts with \"row N cannot be stored: ...; raise --shard-bytes\" and publishes\n\
     nothing. Rerun with a larger --shard-bytes.\n\
     --prepare-workers N (1..=64, default 1 = serial) prepares rows on N CPU threads; one ordered writer assigns\n\
     positions by source ordinal, so the shards, manifest and chain are byte-identical to the serial build.\n\
     Work in flight is bounded to 2N rows (at most 128 KiB of intake credit each) plus their encoded entries.\n\
     DIR must not exist; it is published atomically with its manifest last and never overwritten.\n\
     inspect opens the directory and manifest and reads no shard unless --row loads and validates just that row's shard. verify reads every shard.\n\
     Defaults: seed 0, 1024 rows and 8 MiB per shard; capacity is derived from the shard envelope (100000 shards x rows per shard rows, 64 KiB lines) and is not the generic 1M-row screen limit. Resume and screen coupling are not implemented.\n";

const MANIFEST_NAME: &str = "prepared-library.manifest";
const MANIFEST_MAGIC: &str = "fd-prepared-library-v1";
const SHARD_MAGIC: &[u8; 8] = b"FDPLSHD1";
const SHARD_HEADER: usize = 16;
const ENTRY_FRAME: usize = 4;
const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const MAX_SHARDS: usize = 100_000;
const DEFAULT_ROWS_PER_SHARD: u64 = 1024;
const MAX_ROWS_PER_SHARD: u64 = 65_536;
const DEFAULT_SHARD_BYTES: u64 = 8 * 1024 * 1024;
const MIN_SHARD_BYTES: u64 = 4096;
const MAX_SHARD_BYTES: u64 = 128 * 1024 * 1024;
const MAX_DETAIL_BYTES: usize = 200;
/// Longest physical row the prepared-library intake admits, terminator included.
fn max_row_bytes() -> u64 {
    IntakeLimits::default().max_line_bytes as u64 + 2
}

/// Input totals derived from the snapshot's own checked shard structure:
/// `max_shards` shards of `rows_per_shard` rows, each row at most
/// [`max_row_bytes`]. The generic [`IntakeLimits`] totals (1M rows, 1 GiB) are
/// a different, unrelated envelope. Nothing here counts the input in advance or
/// grows with the row count; per-row, per-shard and byte credits stay bounded
/// by the line/row limits and `--rows-per-shard`/`--shard-bytes`.
fn derive_input_limits(rows_per_shard: u64, max_shards: usize) -> Result<IntakeLimits, String> {
    let base = IntakeLimits::default();
    let max_records = rows_per_shard
        .checked_mul(max_shards as u64)
        .filter(|r| *r > 0)
        .ok_or("prepared-library row capacity overflows or is empty")?;
    let max_total_bytes = max_records
        .checked_mul(max_row_bytes())
        .ok_or("prepared-library byte capacity overflows")?;
    let limits = IntakeLimits {
        max_records,
        max_total_bytes,
        ..base
    };
    limits.validate().map_err(|e| e.to_string())?;
    Ok(limits)
}

fn exec(e: impl std::fmt::Display) -> CliError {
    CliError::execution(e)
}

/// Terminal reason of one source row. Codes are the manifest/entry contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reason {
    Prepared,
    BlankLine,
    InvalidUtf8,
    EmptySmiles,
    InvalidSmilesByte,
    EmptyLabel,
    InvalidLabel,
    TooManyFields,
    UnsupportedSmiles,
    EmbeddingFailed,
    PrepareFailed,
    EntryTooLarge,
}

const REASONS: [(Reason, &str); 12] = [
    (Reason::Prepared, "prepared"),
    (Reason::BlankLine, "blank_line"),
    (Reason::InvalidUtf8, "invalid_utf8"),
    (Reason::EmptySmiles, "empty_smiles"),
    (Reason::InvalidSmilesByte, "invalid_smiles_byte"),
    (Reason::EmptyLabel, "empty_label"),
    (Reason::InvalidLabel, "invalid_label"),
    (Reason::TooManyFields, "too_many_fields"),
    (Reason::UnsupportedSmiles, "unsupported_smiles"),
    (Reason::EmbeddingFailed, "embedding_failed"),
    (Reason::PrepareFailed, "prepare_failed"),
    (Reason::EntryTooLarge, "entry_too_large"),
];

impl Reason {
    fn code(self) -> usize {
        REASONS.iter().position(|(r, _)| *r == self).unwrap()
    }
    fn name(self) -> &'static str {
        REASONS[self.code()].1
    }
    fn from_code(c: u8) -> Option<Self> {
        REASONS.get(usize::from(c)).map(|(r, _)| *r)
    }
    fn from_rejection(r: &SmilesRejection) -> Self {
        match r {
            SmilesRejection::InvalidUtf8 => Self::InvalidUtf8,
            SmilesRejection::BlankLine => Self::BlankLine,
            SmilesRejection::EmptySmiles => Self::EmptySmiles,
            SmilesRejection::InvalidSmilesByte => Self::InvalidSmilesByte,
            SmilesRejection::EmptyLabel => Self::EmptyLabel,
            SmilesRejection::InvalidLabel => Self::InvalidLabel,
            SmilesRejection::TooManyFields => Self::TooManyFields,
        }
    }
}

/// One decoded terminal entry.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Row {
    pub(crate) ordinal: u64,
    byte_offset: u64,
    source_bytes: u64,
    line_end: LineEnd,
    pub(crate) source_sha256: String,
    /// SMILES and label, present for every syntactically valid row.
    pub(crate) record: Option<(String, Option<String>)>,
    pub(crate) reason: Reason,
    pub(crate) detail: String,
    pub(crate) member: Option<StoredMember>,
}

fn line_end_tag(e: LineEnd) -> u8 {
    match e {
        LineEnd::Lf => 0,
        LineEnd::CrLf => 1,
        LineEnd::Eof => 2,
    }
}

fn terminator(e: LineEnd) -> &'static str {
    match e {
        LineEnd::Lf => "\n",
        LineEnd::CrLf => "\r\n",
        LineEnd::Eof => "",
    }
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn encode_row(row: &Row) -> Result<Vec<u8>, String> {
    let mut w = Writer(Vec::new());
    w.u64(row.ordinal);
    w.u64(row.byte_offset);
    w.u64(row.source_bytes);
    w.u8(line_end_tag(row.line_end));
    w.str(&row.source_sha256)?;
    w.u8(row.reason.code() as u8);
    w.str(&row.detail)?;
    match &row.record {
        Some((smiles, label)) => {
            w.u8(1);
            w.str(smiles)?;
            match label {
                Some(l) => {
                    w.u8(1);
                    w.str(l)?;
                }
                None => w.u8(0),
            }
        }
        None => w.u8(0),
    }
    match &row.member {
        Some(m) => {
            w.u8(1);
            codec::put_member(&mut w, m)?;
        }
        None => w.u8(0),
    }
    Ok(w.0)
}

/// Decode one entry and revalidate everything checkable without the source.
fn decode_row(body: &[u8], seed: u64) -> Result<Row, String> {
    let mut r = Reader::new(body);
    let ordinal = r.u64()?;
    let byte_offset = r.u64()?;
    let source_bytes = r.u64()?;
    let line_end = match r.u8()? {
        0 => LineEnd::Lf,
        1 => LineEnd::CrLf,
        2 => LineEnd::Eof,
        t => return Err(format!("unknown line end tag {t}")),
    };
    let source_sha256 = r.str()?;
    let reason = {
        let c = r.u8()?;
        Reason::from_code(c).ok_or_else(|| format!("unknown reason code {c}"))?
    };
    let detail = r.str()?;
    let record = match r.u8()? {
        0 => None,
        1 => {
            let smiles = r.str()?;
            let label = match r.u8()? {
                0 => None,
                1 => Some(r.str()?),
                _ => return Err("non-canonical label tag".into()),
            };
            Some((smiles, label))
        }
        _ => return Err("non-canonical record tag".into()),
    };
    let decoded_member = match r.u8()? {
        0 => None,
        1 => Some(codec::get_member(&mut r)?),
        _ => return Err("non-canonical member tag".into()),
    };
    if r.remaining() != 0 {
        return Err("trailing bytes in entry".into());
    }
    let mut row = Row {
        ordinal,
        byte_offset,
        source_bytes,
        line_end,
        source_sha256,
        record,
        reason,
        detail,
        member: None,
    };
    validate_row_envelope(&row, decoded_member.is_some())?;
    if let Some(persisted) = decoded_member {
        let (smiles, _) = row
            .record
            .as_ref()
            .ok_or("prepared member lacks a source SMILES record")?;
        row.member = Some(reconstruct_member(persisted, smiles, seed)?);
    }
    // Canonical form: re-encoding must reproduce the stored bytes exactly
    // (this also pins every float to its stored bit pattern).
    if encode_row(&row)? != body {
        return Err("entry is not in canonical form".into());
    }
    Ok(row)
}

fn validate_row_envelope(row: &Row, has_member: bool) -> Result<(), String> {
    if !is_hex64(&row.source_sha256) {
        return Err("row digest is not lowercase SHA-256 hex".into());
    }
    if row.detail.len() > MAX_DETAIL_BYTES || row.detail.chars().any(char::is_control) {
        return Err("detail exceeds its bound or contains control characters".into());
    }
    let prepared = row.reason == Reason::Prepared;
    if prepared != has_member {
        return Err("terminal reason disagrees with member presence".into());
    }
    let syntactic = matches!(
        row.reason,
        Reason::BlankLine
            | Reason::InvalidUtf8
            | Reason::EmptySmiles
            | Reason::InvalidSmilesByte
            | Reason::EmptyLabel
            | Reason::InvalidLabel
            | Reason::TooManyFields
    );
    if syntactic == row.record.is_some() {
        return Err("terminal reason disagrees with record presence".into());
    }
    if (syntactic || prepared) && !row.detail.is_empty() {
        return Err("detail is only allowed on preparation failures".into());
    }
    match &row.record {
        None => {
            // A physical row has at least one byte (its terminator or content)
            // and never exceeds the intake line limit plus CRLF.
            let min = terminator(row.line_end).len().max(1) as u64;
            if !(min..=max_row_bytes()).contains(&row.source_bytes) {
                return Err("rejected row byte length is outside the physical-row bounds".into());
            }
        }
        Some((smiles, label)) => {
            // Re-run the exact intake classifier on the reconstructed row so a
            // persisted valid row has canonical syntax, length, line end and digest.
            let mut source = smiles.clone();
            if let Some(l) = label {
                source.push('\t');
                source.push_str(l);
            }
            source.push_str(terminator(row.line_end));
            let mut rows = SmilesRows::new(Cursor::new(source.as_bytes()), IntakeLimits::default())
                .map_err(|e| e.to_string())?;
            let parsed = rows
                .next()
                .and_then(Result::ok)
                .filter(|_| rows.next().is_none());
            let canonical = parsed.is_some_and(|p| {
                p.ordinal == 1
                    && p.byte_offset == 0
                    && p.line_end == row.line_end
                    && p.source_bytes as u64 == row.source_bytes
                    && p.source_sha256 == row.source_sha256
                    && p.record
                        .as_ref()
                        .is_ok_and(|r| r.smiles == *smiles && r.label == *label)
            });
            if !canonical {
                return Err("row bytes are not a canonical accepted .smi row".into());
            }
        }
    }
    Ok(())
}

/// Attempts [`embed`] may spend per row; it keeps the first success, so the
/// persisted member is any of `0..MAX_MEMBER_ATTEMPTS`.
fn max_member_attempts() -> u64 {
    EmbedOptions::default().max_attempts as u64
}

fn reconstruct_member(
    persisted: DecodedMember,
    smiles: &str,
    seed: u64,
) -> Result<StoredMember, String> {
    use fd_chem::MoleculeRole;
    let p = &persisted.molecule.provenance;
    if p.input_sha256 != sha256_hex(smiles.as_bytes()) {
        return Err("member input digest differs from the stored SMILES".into());
    }
    if p.schema_version != EMBEDDED_SMILES_SCHEMA || p.role != MoleculeRole::Ligand {
        return Err("member provenance is not an embedded SMILES ligand".into());
    }
    // Check the deterministic (seed, member_id) -> member_seed relation within
    // the attempt budget; reopen does not rerun `embed` to prove which
    // historical attempt generated the stored coordinates.
    if persisted.member_id >= max_member_attempts()
        || persisted.member_seed != derive_member_seed(seed, persisted.member_id)
    {
        return Err("member attempt id or seed is not from this build's seed".into());
    }
    let graph = parse_smiles(smiles).map_err(|e| format!("stored SMILES: {e}"))?;
    if persisted.stereo != *graph.stereo() {
        return Err("stored stereo differs from the SMILES graph".into());
    }
    // Reconstruct the authoritative typed member from the admitted source graph
    // and verified stored coordinates without re-embedding, then compare every
    // persisted component against its re-derived preparation.
    let reconstructed = rederive_member(
        &graph,
        &persisted.molecule,
        &persisted.hydrogens,
        persisted.member_id,
        persisted.member_seed,
    )
    .map_err(|e| format!("re-derivation: {e}"))?;
    if persisted.stereo_atom_ids != reconstructed.stereo_atom_ids {
        return Err("stored explicit-H atom order differs from the SMILES graph".into());
    }
    if persisted.molecule != reconstructed.molecule {
        return Err("stored molecule differs from its re-derived preparation".into());
    }
    if persisted.hydrogens != reconstructed.hydrogens {
        return Err("stored hydrogen ledger differs from its re-derived preparation".into());
    }
    if persisted.charges != reconstructed.charges {
        return Err("stored charge ledger differs from its re-derived preparation".into());
    }
    Ok(StoredMember {
        member: reconstructed,
        stereo: persisted.stereo,
    })
}

fn detail_text(e: impl std::fmt::Display) -> String {
    let mut s: String = e
        .to_string()
        .chars()
        .map(|c| if c.is_control() { '?' } else { c })
        .collect();
    if s.len() > MAX_DETAIL_BYTES {
        let mut cut = MAX_DETAIL_BYTES;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
    }
    s
}

fn prepare_member(smiles: &str, seed: u64) -> Result<StoredMember, (Reason, String)> {
    let graph = parse_smiles(smiles).map_err(|e| (Reason::UnsupportedSmiles, detail_text(e)))?;
    let ensemble = embed(
        &graph,
        EmbedOptions {
            seed,
            ..Default::default()
        },
    )
    .map_err(|e| (Reason::EmbeddingFailed, detail_text(e)))?;
    let conformer = ensemble
        .conformers
        .first()
        .ok_or_else(|| (Reason::EmbeddingFailed, "no conformer produced".to_string()))?;
    let member = conformer
        .prepared_molecule(&graph, NativeProfile::Vina)
        .map_err(|e| (Reason::PrepareFailed, detail_text(e)))?;
    Ok(StoredMember {
        member,
        stereo: graph.stereo().clone(),
    })
}

fn classify(src: &SmilesRow, seed: u64) -> Row {
    let mut row = Row {
        ordinal: src.ordinal,
        byte_offset: src.byte_offset,
        source_bytes: src.source_bytes as u64,
        line_end: src.line_end,
        source_sha256: src.source_sha256.clone(),
        record: None,
        reason: Reason::Prepared,
        detail: String::new(),
        member: None,
    };
    match &src.record {
        Err(rej) => row.reason = Reason::from_rejection(rej),
        Ok(rec) => {
            row.record = Some((rec.smiles.clone(), rec.label.clone()));
            match prepare_member(&rec.smiles, seed) {
                Ok(m) => row.member = Some(m),
                Err((reason, detail)) => {
                    row.reason = reason;
                    row.detail = detail;
                }
            }
        }
    }
    row
}

// ------------------------------------------------------------------- build

#[derive(Clone, Copy, Debug)]
struct BuildOptions {
    seed: u64,
    rows_per_shard: usize,
    shard_bytes: usize,
    /// Shard-count ceiling the input row/byte totals derive from.
    max_shards: usize,
    /// CPU preparation threads; 1 runs the serial loop.
    workers: usize,
}

const MAX_PREPARE_WORKERS: u64 = 64;
/// Per-row intake credit: twice the longest physical row covers the SMILES and
/// label heap plus the fixed record and digest.
const WORKER_ROW_CREDIT_BYTES: usize = 128 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
struct ShardInfo {
    rows: u64,
    bytes: u64,
    sha256: String,
}

fn shard_name(index: usize) -> String {
    format!("shard-{index:06}.fdpl")
}

fn write_synced(path: &Path, parts: &[&[u8]]) -> std::io::Result<()> {
    let mut f = OpenOptions::new().write(true).create_new(true).open(path)?;
    for p in parts {
        f.write_all(p)?;
    }
    f.sync_all()
}

struct ShardWriter<'a> {
    dir: &'a Path,
    opts: BuildOptions,
    /// Pending shard exactly as serialized: a [`SHARD_HEADER`] slot filled in
    /// at flush, then the framed entries. Reused across shards.
    buf: Vec<u8>,
    rows: u32,
    shards: Vec<ShardInfo>,
}

impl ShardWriter<'_> {
    fn push(&mut self, body: &[u8]) -> Result<(), CliError> {
        let framed = ENTRY_FRAME + body.len();
        if self.rows > 0
            && (self.rows as usize >= self.opts.rows_per_shard
                || self.buf.len() + framed > self.opts.shard_bytes)
        {
            self.flush()?;
        }
        let len = u32::try_from(body.len()).map_err(exec)?;
        if self.rows == 0 {
            self.buf.resize(SHARD_HEADER, 0);
        }
        self.buf.extend_from_slice(&len.to_le_bytes());
        self.buf.extend_from_slice(body);
        self.rows += 1;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), CliError> {
        if self.rows == 0 {
            return Ok(());
        }
        let index = self.shards.len();
        if index >= self.opts.max_shards {
            return Err(exec(
                "too many shards; raise --rows-per-shard or --shard-bytes",
            ));
        }
        self.buf[..8].copy_from_slice(SHARD_MAGIC);
        self.buf[8..12].copy_from_slice(&(index as u32).to_le_bytes());
        self.buf[12..SHARD_HEADER].copy_from_slice(&self.rows.to_le_bytes());
        write_synced(&self.dir.join(shard_name(index)), &[&self.buf]).map_err(exec)?;
        self.shards.push(ShardInfo {
            rows: u64::from(self.rows),
            bytes: self.buf.len() as u64,
            sha256: sha256_hex(&self.buf),
        });
        self.buf.clear();
        self.rows = 0;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Manifest {
    seed: u64,
    rows_per_shard: u64,
    shard_bytes: u64,
    rows: u64,
    bytes: u64,
    chain_sha256: String,
    counts: [u64; REASONS.len()],
    shards: Vec<ShardInfo>,
}

impl Manifest {
    fn encode(&self) -> String {
        let mut t = String::new();
        let mut line = |s: String| {
            t.push_str(&s);
            t.push('\n');
        };
        line(MANIFEST_MAGIC.into());
        line("complete 1".into());
        line("profile vina".into());
        line("conformers 1".into());
        line(format!("embedding {PROFILE_ID}"));
        line(format!("member_schema {EMBEDDED_SMILES_SCHEMA}"));
        line("hydrogens complete-valence-polar-retained".into());
        line("smi_convention one-row-per-line smiles[tab label]".into());
        line(format!("seed {}", self.seed));
        line(format!("rows_per_shard {}", self.rows_per_shard));
        line(format!("shard_bytes {}", self.shard_bytes));
        line(format!("source_rows {}", self.rows));
        line(format!("source_bytes {}", self.bytes));
        line(format!("source_chain_sha256 {}", self.chain_sha256));
        for (i, (_, name)) in REASONS.iter().enumerate() {
            line(format!("reason {name} {}", self.counts[i]));
        }
        line(format!("shards {}", self.shards.len()));
        for (i, s) in self.shards.iter().enumerate() {
            line(format!("shard {i} {} {} {}", s.rows, s.bytes, s.sha256));
        }
        let digest = sha256_hex(t.as_bytes());
        t.push_str(&format!("manifest_sha256 {digest}\n"));
        t
    }

    fn parse(bytes_in: &[u8]) -> Result<Self, String> {
        let text =
            std::str::from_utf8(bytes_in).map_err(|_| "manifest is not UTF-8".to_string())?;
        let body_end = text
            .strip_suffix('\n')
            .and_then(|t| t.rfind('\n'))
            .ok_or("manifest is truncated")?
            + 1;
        let (body, tail) = text.split_at(body_end);
        let declared = tail
            .strip_prefix("manifest_sha256 ")
            .and_then(|t| t.strip_suffix('\n'))
            .filter(|d| is_hex64(d))
            .ok_or("manifest has no final digest line (incomplete or corrupt)")?;
        if sha256_hex(body.as_bytes()) != declared {
            return Err("manifest digest mismatch".into());
        }
        let mut lines = body.lines();
        if lines.next() != Some(MANIFEST_MAGIC) {
            return Err("not an fd-prepared-library-v1 manifest".into());
        }
        let mut key = |k: &str| -> Result<String, String> {
            let l = lines
                .next()
                .ok_or_else(|| format!("manifest lacks '{k}'"))?;
            l.strip_prefix(k)
                .and_then(|r| r.strip_prefix(' '))
                .map(str::to_owned)
                .ok_or_else(|| format!("manifest expected '{k}', found '{l}'"))
        };
        let num = |v: String, k: &str| -> Result<u64, String> {
            v.parse::<u64>()
                .map_err(|_| format!("manifest '{k}' is not an unsigned integer"))
        };
        for (k, expected) in [
            ("complete", "1"),
            ("profile", "vina"),
            ("conformers", "1"),
            ("embedding", PROFILE_ID),
            ("member_schema", EMBEDDED_SMILES_SCHEMA),
            ("hydrogens", "complete-valence-polar-retained"),
            ("smi_convention", SMI_CONVENTION),
        ] {
            let v = key(k)?;
            if v != expected {
                return Err(format!("unsupported manifest {k} '{v}'"));
            }
        }
        let seed = num(key("seed")?, "seed")?;
        let rows_per_shard = num(key("rows_per_shard")?, "rows_per_shard")?;
        let shard_bytes = num(key("shard_bytes")?, "shard_bytes")?;
        let rows = num(key("source_rows")?, "source_rows")?;
        let bytes = num(key("source_bytes")?, "source_bytes")?;
        let chain_sha256 = key("source_chain_sha256")?;
        if !is_hex64(&chain_sha256) {
            return Err("manifest chain digest is not SHA-256 hex".into());
        }
        let mut counts = [0u64; REASONS.len()];
        for (i, (_, name)) in REASONS.iter().enumerate() {
            let v = key("reason")?;
            let (n, c) = v.split_once(' ').ok_or("malformed reason line")?;
            if n != *name {
                return Err(format!("manifest expected reason '{name}', found '{n}'"));
            }
            counts[i] = num(c.to_owned(), "reason")?;
        }
        let shard_count = num(key("shards")?, "shards")?;
        if shard_count > MAX_SHARDS as u64 {
            return Err("manifest declares too many shards".into());
        }
        let mut shards = Vec::new();
        for i in 0..shard_count {
            let v = key("shard")?;
            let f: Vec<&str> = v.split(' ').collect();
            let [idx, r, b, d] = f.as_slice() else {
                return Err("malformed shard line".into());
            };
            if idx.parse::<u64>().ok() != Some(i) || !is_hex64(d) {
                return Err("shard table is not sequential or digest is malformed".into());
            }
            shards.push(ShardInfo {
                rows: num((*r).to_owned(), "shard rows")?,
                bytes: num((*b).to_owned(), "shard bytes")?,
                sha256: (*d).to_owned(),
            });
        }
        if lines.next().is_some() {
            return Err("manifest has trailing lines".into());
        }
        if !(1..=MAX_ROWS_PER_SHARD).contains(&rows_per_shard)
            || !(MIN_SHARD_BYTES..=MAX_SHARD_BYTES).contains(&shard_bytes)
        {
            return Err("manifest shard limits are out of range".into());
        }
        let mut total = 0u64;
        for s in &shards {
            if !(1..=rows_per_shard).contains(&s.rows)
                || s.bytes < (SHARD_HEADER + ENTRY_FRAME) as u64
                || s.bytes > shard_bytes
            {
                return Err("shard entry violates the manifest limits".into());
            }
            total = total.checked_add(s.rows).ok_or("row count overflow")?;
        }
        let counted = counts.iter().try_fold(0u64, |a, c| a.checked_add(*c));
        if rows == 0 || total != rows || counted != Some(rows) {
            return Err("manifest row totals disagree".into());
        }
        // Every physical row has at least one byte and at most one intake row.
        let limits = derive_input_limits(rows_per_shard, MAX_SHARDS)?;
        if bytes < rows || rows > limits.max_records || bytes > limits.max_total_bytes {
            return Err("manifest source totals are outside the checked capacity".into());
        }
        let out = Self {
            seed,
            rows_per_shard,
            shard_bytes,
            rows,
            bytes,
            chain_sha256,
            counts,
            shards,
        };
        if out.encode().as_bytes() != bytes_in {
            return Err("manifest is not in canonical form".into());
        }
        Ok(out)
    }
}

const SMI_CONVENTION: &str = "one-row-per-line smiles[tab label]";

fn chain_step(chain: &str, row_sha256: &str) -> String {
    sha256_hex(format!("{chain}{row_sha256}").as_bytes())
}

fn chain_start() -> String {
    sha256_hex(MANIFEST_MAGIC.as_bytes())
}

#[derive(Debug)]
pub(crate) struct Library {
    root: PathBuf,
    manifest: Manifest,
    /// Rows before each shard.
    first_row: Vec<u64>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Verified {
    rows: u64,
    counts: [u64; REASONS.len()],
}

/// Open one existing regular file without following a final symlink or
/// blocking on a special file, then check the opened descriptor is the same
/// regular file that was inspected. Returns the file and its length.
fn open_regular(path: &Path) -> Result<(File, u64), String> {
    let err = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let meta = fs::symlink_metadata(path).map_err(|e| err(&e))?;
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    let file = File::from(
        rustix::fs::open(
            path,
            rustix::fs::OFlags::RDONLY
                | rustix::fs::OFlags::CLOEXEC
                | rustix::fs::OFlags::NONBLOCK
                | rustix::fs::OFlags::NOFOLLOW,
            rustix::fs::Mode::empty(),
        )
        .map_err(|e| err(&e))?,
    );
    let opened = file.metadata().map_err(|e| err(&e))?;
    {
        use std::os::unix::fs::MetadataExt;
        if !opened.is_file() || opened.dev() != meta.dev() || opened.ino() != meta.ino() {
            return Err(format!("{} changed during open", path.display()));
        }
    }
    Ok((file, opened.len()))
}

/// Read a whole regular file whose length is at most `limit` (and exactly
/// `exact` when given); a size change while reading is an error.
fn read_regular(path: &Path, limit: u64, exact: Option<u64>) -> Result<Vec<u8>, String> {
    let (file, len) = open_regular(path)?;
    if len > limit || exact.is_some_and(|e| e != len) {
        return Err(format!("{} has an unexpected size", path.display()));
    }
    let mut buf = Vec::with_capacity(len as usize);
    file.take(len + 1)
        .read_to_end(&mut buf)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if buf.len() as u64 != len {
        return Err(format!("{} changed while reading", path.display()));
    }
    Ok(buf)
}

/// `root` without a trailing slash or `.`, so a final symlink is inspected
/// instead of followed.
fn root_entry(root: &Path) -> Result<PathBuf, String> {
    let name = root
        .file_name()
        .ok_or_else(|| format!("{} does not name a directory entry", root.display()))?;
    Ok(root
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .join(name))
}

impl Library {
    /// Open only the checked manifest and the root's file list. A root without
    /// a valid final manifest is never a completed library.
    pub(crate) fn open(root: &Path) -> Result<Self, String> {
        let root = root_entry(root)?;
        let root = root.as_path();
        let m = fs::symlink_metadata(root).map_err(|e| format!("{}: {e}", root.display()))?;
        if !m.is_dir() {
            return Err(format!("{} is not a directory", root.display()));
        }
        let manifest = Manifest::parse(
            &read_regular(&root.join(MANIFEST_NAME), MAX_MANIFEST_BYTES, None)
                .map_err(|e| format!("no committed manifest: {e}"))?,
        )?;
        let expected = manifest.shards.len() + 1;
        let mut seen = 0usize;
        for entry in fs::read_dir(root).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let name = entry.file_name();
            let name = name.to_str().ok_or("non-UTF-8 file name in root")?;
            let known = name == MANIFEST_NAME
                || shard_index(name).is_some_and(|i| i < manifest.shards.len());
            seen += 1;
            if !known || seen > expected {
                return Err(format!("unexpected entry '{name}' in library root"));
            }
            if !entry.file_type().map_err(|e| e.to_string())?.is_file() {
                return Err(format!("'{name}' is not a regular file"));
            }
        }
        if seen != expected {
            return Err("library root does not contain exactly the manifest and its shards".into());
        }
        let mut first_row = Vec::with_capacity(manifest.shards.len());
        let mut acc = 0u64;
        for s in &manifest.shards {
            first_row.push(acc);
            acc += s.rows;
        }
        Ok(Self {
            root: root.to_owned(),
            manifest,
            first_row,
        })
    }

    /// Frame checks that need the manifest: source span, first/last row and
    /// terminator position. Returns the row's end offset.
    fn check_frame(&self, row: &Row, prev_end: Option<u64>) -> Result<u64, String> {
        let m = &self.manifest;
        let end = row
            .byte_offset
            .checked_add(row.source_bytes)
            .filter(|e| *e <= m.bytes)
            .ok_or_else(|| format!("row {} byte span is out of bounds", row.ordinal))?;
        let last = row.ordinal == m.rows;
        if (row.ordinal == 1 && row.byte_offset != 0)
            || prev_end.is_some_and(|p| p != row.byte_offset)
            || row.byte_offset < row.ordinal - 1
            || (last && end != m.bytes)
            || (!last && (row.line_end == LineEnd::Eof || m.bytes - end < m.rows - row.ordinal))
        {
            return Err(format!("row {} byte framing is inconsistent", row.ordinal));
        }
        Ok(end)
    }

    /// Load, digest-check and fully revalidate one shard. No row is returned
    /// unless the whole shard is valid.
    fn read_shard(&self, index: usize) -> Result<Vec<Row>, String> {
        let mut out: Vec<Row> = Vec::new();
        self.scan_shard(index, |row| {
            if out.is_empty() {
                out.reserve_exact(self.manifest.shards[index].rows as usize);
            }
            out.push(row);
        })?;
        Ok(out)
    }

    /// The single shard decoder: check the digest, then decode and revalidate
    /// one row at a time into `each`. A later row or trailing bytes can still
    /// fail the shard, so `each` must not publish rows before this returns `Ok`.
    fn scan_shard(&self, index: usize, mut each: impl FnMut(Row)) -> Result<(), String> {
        let info = self
            .manifest
            .shards
            .get(index)
            .ok_or_else(|| format!("shard {index} is not in the manifest"))?;
        let ctx = |e: String| format!("{}: {e}", shard_name(index));
        let path = self.root.join(shard_name(index));
        let bytes = read_regular(&path, info.bytes, Some(info.bytes)).map_err(ctx)?;
        if sha256_hex(&bytes) != info.sha256 {
            return Err(ctx("sha256 differs from the manifest".into()));
        }
        let mut head = Reader::new(&bytes);
        if head.take(8).map_err(ctx)? != SHARD_MAGIC {
            return Err(ctx("bad shard magic".into()));
        }
        let (idx, rows) = (
            head.u32().map_err(ctx)?,
            u64::from(head.u32().map_err(ctx)?),
        );
        if idx as usize != index || rows != info.rows {
            return Err(ctx("header disagrees with the manifest".into()));
        }
        // Each entry needs its length frame; the declared count must fit the
        // remaining bytes before anything is reserved.
        if (head.remaining() as u64) < rows.saturating_mul(ENTRY_FRAME as u64) {
            return Err(ctx("entry count disagrees with the shard size".into()));
        }
        let mut prev_end = None;
        for k in 0..rows {
            let n = head.u32().map_err(ctx)? as usize;
            let row = decode_row(head.take(n).map_err(ctx)?, self.manifest.seed).map_err(ctx)?;
            if row.ordinal != self.first_row[index] + k + 1 {
                return Err(ctx(format!(
                    "row ordinal {} is out of sequence",
                    row.ordinal
                )));
            }
            // The first row of a later shard continues the previous shard's
            // span, which `verify` checks across shards.
            prev_end = Some(self.check_frame(&row, prev_end).map_err(ctx)?);
            each(row);
        }
        if head.remaining() != 0 {
            return Err(ctx("trailing bytes after the declared entries".into()));
        }
        Ok(())
    }

    /// Row by 1-based source ordinal, loading only its shard.
    fn row(&self, ordinal: u64) -> Result<Row, String> {
        if ordinal == 0 || ordinal > self.manifest.rows {
            return Err(format!(
                "row {ordinal} is outside 1..={}",
                self.manifest.rows
            ));
        }
        let shard = self.first_row.partition_point(|f| *f < ordinal) - 1;
        // Only the selected row is kept; a late error still withholds it.
        let mut picked = None;
        self.scan_shard(shard, |row| {
            if row.ordinal == ordinal {
                picked = Some(row);
            }
        })?;
        picked.ok_or_else(|| format!("row {ordinal} is missing from {}", shard_name(shard)))
    }

    /// Ordered row walk over the whole library, one shard resident at a time.
    fn walk(&self) -> RowWalk<'_> {
        RowWalk {
            lib: self,
            next_shard: 0,
            rows: Vec::new().into_iter(),
            tally: Tally::new(),
            state: WalkState::Running,
        }
    }

    /// Check every shard and the manifest totals with one encoded shard and
    /// one decoded row resident. Errors and their precedence match a walk.
    fn scan_totals(&self) -> Result<Verified, String> {
        let mut tally = Tally::new();
        for index in 0..self.manifest.shards.len() {
            // A walk validates a whole shard before it counts its first row,
            // so a shard error outranks a counting error found while scanning.
            let mut counted = Ok(());
            self.scan_shard(index, |row| {
                if counted.is_ok() {
                    counted = tally.add(&row);
                }
            })?;
            counted?;
        }
        tally.check(&self.manifest)?;
        Ok(tally.verified())
    }

    /// Read every shard, reproduce the manifest's totals and row chain and
    /// require the manifest file to be unchanged.
    fn verify(&self) -> Result<Verified, String> {
        self.consume(None::<fn(Row) -> Result<(), String>>)
    }
}

/// Cross-shard counters over rows in source order.
struct Tally {
    counts: [u64; REASONS.len()],
    chain: String,
    seen: u64,
    offset: u64,
}

impl Tally {
    fn new() -> Self {
        Self {
            counts: [0; REASONS.len()],
            chain: chain_start(),
            seen: 0,
            offset: 0,
        }
    }

    fn add(&mut self, row: &Row) -> Result<(), String> {
        if row.byte_offset != self.offset {
            return Err(format!("row {} byte offset is not contiguous", row.ordinal));
        }
        self.offset = self
            .offset
            .checked_add(row.source_bytes)
            .ok_or_else(|| format!("row {} byte span overflows", row.ordinal))?;
        self.chain = chain_step(&self.chain, &row.source_sha256);
        self.counts[row.reason.code()] += 1;
        self.seen += 1;
        Ok(())
    }

    fn check(&self, m: &Manifest) -> Result<(), String> {
        if self.seen != m.rows
            || self.offset != m.bytes
            || self.chain != m.chain_sha256
            || self.counts != m.counts
        {
            return Err("shard contents disagree with the manifest totals".into());
        }
        Ok(())
    }

    fn verified(&self) -> Verified {
        Verified {
            rows: self.seen,
            counts: self.counts,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WalkState {
    Running,
    Complete,
    Failed,
}

/// Verified rows in source order. Validation is two-stage: every yielded row
/// has already passed its shard's digest and framing checks, per-row
/// revalidation and byte contiguity with the previous row, but whole-library
/// verification against the manifest (row and byte totals, reason counts and
/// the row chain) happens only once the last shard is exhausted. A consumer
/// may therefore see individually valid rows from a library that later fails;
/// only `finish` returning `Ok` means the whole library verified. Rows from
/// earlier shards are yielded before a later shard is read, so a late error
/// follows already-yielded rows; the first `Err` ends the walk and `finish`
/// never reports success after it.
struct RowWalk<'a> {
    lib: &'a Library,
    next_shard: usize,
    rows: std::vec::IntoIter<Row>,
    tally: Tally,
    state: WalkState,
}

impl RowWalk<'_> {
    fn step(&mut self) -> Result<Option<Row>, String> {
        let row = loop {
            if let Some(row) = self.rows.next() {
                break row;
            }
            if self.next_shard < self.lib.manifest.shards.len() {
                self.rows = self.lib.read_shard(self.next_shard)?.into_iter();
                self.next_shard += 1;
                continue;
            }
            self.tally.check(&self.lib.manifest)?;
            return Ok(None);
        };
        self.tally.add(&row)?;
        Ok(Some(row))
    }

    /// Totals of a walk that reached its end without error.
    fn finish(self) -> Result<Verified, String> {
        match self.state {
            WalkState::Complete => Ok(self.tally.verified()),
            WalkState::Failed => Err("row walk ended with an error".into()),
            WalkState::Running => Err("row walk was not run to completion".into()),
        }
    }
}

impl Iterator for RowWalk<'_> {
    type Item = Result<Row, String>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.state != WalkState::Running {
            return None;
        }
        match self.step() {
            Ok(Some(row)) => Some(Ok(row)),
            Ok(None) => {
                self.state = WalkState::Complete;
                None
            }
            Err(e) => {
                self.state = WalkState::Failed;
                Some(Err(e))
            }
        }
    }
}

fn shard_index(name: &str) -> Option<usize> {
    let digits = name.strip_prefix("shard-")?.strip_suffix(".fdpl")?;
    (digits.len() == 6 && digits.bytes().all(|b| b.is_ascii_digit()))
        .then(|| digits.parse().ok())
        .flatten()
}

// ------------------------------------------------------------------- build

/// Reject non-local or ambiguous output paths and return `(parent, dest)`.
fn checked_destination(out: &Path) -> Result<(PathBuf, PathBuf), CliError> {
    if out.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(CliError::usage("--out must not contain '..'"));
    }
    let name = out
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.starts_with(".fd-stage-"))
        .ok_or_else(|| CliError::usage("--out must end in a plain directory name"))?;
    match fs::symlink_metadata(out) {
        Ok(_) => {
            return Err(exec(format!(
                "{} already exists; a prepared library is never overwritten",
                out.display()
            )))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(exec(format!("{}: {e}", out.display()))),
    }
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = fs::canonicalize(parent)
        .map_err(|e| exec(format!("output parent {}: {e}", parent.display())))?;
    if !parent.is_dir() {
        return Err(exec("output parent is not a directory"));
    }
    let dest = parent.join(name);
    // `out` may carry a trailing slash that makes a dangling link look absent.
    match fs::symlink_metadata(&dest) {
        Ok(_) => {
            return Err(exec(format!(
                "{} already exists; a prepared library is never overwritten",
                dest.display()
            )))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(exec(format!("{}: {e}", dest.display()))),
    }
    Ok((parent, dest))
}

/// Encode, size-check and decode-compare one row. Rows that cannot be stored
/// exactly are demoted to a rejection instead of being persisted unchecked.
fn finalize(mut row: Row, shard_bytes: usize, seed: u64) -> Result<(Row, Vec<u8>), CliError> {
    for _ in 0..2 {
        let body = encode_row(&row).map_err(exec)?;
        let failure = if SHARD_HEADER + ENTRY_FRAME + body.len() > shard_bytes {
            Some((
                Reason::EntryTooLarge,
                format!(
                    "encoded entry {} bytes exceeds the shard byte cap",
                    body.len()
                ),
            ))
        } else {
            match decode_row(&body, seed) {
                Ok(back) if back == row => return Ok((row, body)),
                Ok(_) => Some((
                    Reason::PrepareFailed,
                    "stored member differs from the source".into(),
                )),
                Err(e) => Some((Reason::PrepareFailed, detail_text(e))),
            }
        };
        let Some((reason, detail)) = failure else {
            unreachable!()
        };
        if row.member.is_none() {
            return Err(exec(format!(
                "row {} cannot be stored: {detail}; raise --shard-bytes",
                row.ordinal
            )));
        }
        row.member = None;
        row.reason = reason;
        row.detail = detail_text(detail);
    }
    Err(exec(format!("row {} cannot be stored", row.ordinal)))
}

/// One finalized row: only what the ordered writer needs.
struct Entry {
    reason: Reason,
    source_sha256: String,
    source_bytes: u64,
    body: Vec<u8>,
}

fn prepare_entry(src: &SmilesRow, opts: BuildOptions) -> Result<Entry, CliError> {
    let (row, body) = finalize(classify(src, opts.seed), opts.shard_bytes, opts.seed)?;
    Ok(Entry {
        reason: row.reason,
        source_sha256: row.source_sha256,
        source_bytes: row.source_bytes,
        body,
    })
}

/// The only place rows reach shards, the chain and the counters, always in
/// source order.
struct Sink<'a> {
    writer: ShardWriter<'a>,
    chain: String,
    counts: [u64; REASONS.len()],
    total_rows: u64,
    total_bytes: u64,
}

impl Sink<'_> {
    fn accept(&mut self, e: Entry) -> Result<(), CliError> {
        self.writer.push(&e.body)?;
        self.counts[e.reason.code()] += 1;
        self.chain = chain_step(&self.chain, &e.source_sha256);
        self.total_rows += 1;
        self.total_bytes = self
            .total_bytes
            .checked_add(e.source_bytes)
            .ok_or_else(|| exec("source byte total overflows"))?;
        Ok(())
    }
}

/// Ordered parallel preparation. Rows enter only through [`BoundedIntake`]
/// credit (2N rows, released when the row is written), workers only run
/// `classify`/`finalize`, and this thread alone writes. Because a row's credit
/// is held until every earlier row is written, the reorder map and the result
/// channel never hold more than 2N entries.
fn build_parallel<I>(rows: I, opts: BuildOptions, sink: &mut Sink<'_>) -> Result<(), CliError>
where
    I: Iterator<Item = Result<SmilesRow, fd_cli::screen_intake::IntakeError>>,
{
    let window = opts.workers * 2;
    let mut intake = BoundedIntake::new(
        rows,
        BackpressureLimits {
            max_batch_items: 1,
            max_batch_bytes: WORKER_ROW_CREDIT_BYTES,
            max_inflight_items: window,
            max_inflight_bytes: window * WORKER_ROW_CREDIT_BYTES,
        },
    )
    .map_err(|e| exec(format!("hard input failure: {e}")))?;
    type Job = (u64, SmilesRow);
    type Done = (u64, Result<Entry, CliError>);
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    let job_rx = Mutex::new(job_rx);
    let (done_tx, done_rx) = mpsc::channel::<Done>();

    // `done_rx` moves into the scope so an early return drops it: workers then
    // fail their next send and exit instead of draining queued jobs.
    std::thread::scope(|scope| -> Result<(), CliError> {
        for _ in 0..opts.workers {
            let done_tx = done_tx.clone();
            let job_rx = &job_rx;
            std::thread::Builder::new()
                .name("fd-prepare".into())
                .spawn_scoped(scope, move || loop {
                    let job = job_rx.lock().unwrap_or_else(|p| p.into_inner()).recv();
                    let Ok((seq, src)) = job else { break };
                    // A panic must become a result, or the writer would wait
                    // forever for this position.
                    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        prepare_entry(&src, opts)
                    }))
                    .unwrap_or_else(|_| Err(exec("prepare worker panicked")));
                    if done_tx.send((seq, out)).is_err() {
                        break;
                    }
                })
                .map_err(exec)?;
        }
        drop(done_tx);
        let done_rx = done_rx;

        let mut tickets: VecDeque<BatchTicket> = VecDeque::new();
        let mut pending: BTreeMap<u64, Result<Entry, CliError>> = BTreeMap::new();
        let (mut submitted, mut written) = (0u64, 0u64);
        let mut exhausted = false;
        // A source failure is reported only after every earlier row is
        // handled, matching the serial loop.
        let mut source_error: Option<CliError> = None;
        // Dropping `job_tx` (also on early return) stops the workers.
        let job_tx = job_tx;
        loop {
            while !exhausted && source_error.is_none() {
                match intake.poll_batch() {
                    Ok(Poll::Ready(batch)) => {
                        let mut items = batch.items;
                        tickets.push_back(batch.ticket);
                        let src = items.pop().ok_or_else(|| exec("empty intake batch"))?;
                        job_tx
                            .send((submitted, src))
                            .map_err(|_| exec("prepare workers stopped"))?;
                        submitted += 1;
                    }
                    Ok(Poll::Saturated { .. }) => break,
                    Ok(Poll::Exhausted) => exhausted = true,
                    Err(e) => source_error = Some(exec(format!("hard input failure: {e}"))),
                }
            }
            if written == submitted {
                if let Some(e) = source_error {
                    return Err(e);
                }
                if exhausted {
                    return Ok(());
                }
                return Err(exec("intake made no progress with no row in flight"));
            }
            let (seq, out) = done_rx
                .recv()
                .map_err(|_| exec("prepare workers stopped"))?;
            pending.insert(seq, out);
            while let Some(out) = pending.remove(&written) {
                sink.accept(out?)?;
                let ticket = tickets
                    .pop_front()
                    .ok_or_else(|| exec("intake credit underflow"))?;
                intake
                    .release(ticket)
                    .map_err(|e| exec(format!("intake credit: {e}")))?;
                written += 1;
            }
        }
    })
}

struct Built {
    dest: PathBuf,
    manifest: Manifest,
}

fn build(src: &Path, out: &Path, opts: BuildOptions) -> Result<Built, CliError> {
    let (parent, dest) = checked_destination(out)?;
    let file = File::open(src).map_err(|e| exec(format!("{}: {e}", src.display())))?;
    if !file.metadata().map_err(exec)?.is_file() {
        return Err(exec(format!("{} is not a regular file", src.display())));
    }
    let limits = derive_input_limits(opts.rows_per_shard as u64, opts.max_shards).map_err(exec)?;
    let rows = SmilesRows::new(BufReader::new(file), limits)
        .map_err(|e| exec(format!("hard input failure: {e}")))?;
    let stage = Staging::new(&parent, &random_id().map_err(exec)?).map_err(exec)?;
    let mut sink = Sink {
        writer: ShardWriter {
            dir: &stage.path,
            opts,
            buf: Vec::new(),
            rows: 0,
            shards: Vec::new(),
        },
        chain: chain_start(),
        counts: [0u64; REASONS.len()],
        total_rows: 0,
        total_bytes: 0,
    };
    if opts.workers <= 1 {
        for item in rows {
            let src_row = item.map_err(|e| exec(format!("hard input failure: {e}")))?;
            sink.accept(prepare_entry(&src_row, opts)?)?;
        }
    } else {
        build_parallel(rows, opts, &mut sink)?;
    }
    let Sink {
        mut writer,
        chain,
        counts,
        total_rows,
        total_bytes,
    } = sink;
    if total_rows == 0 {
        return Err(exec("the .smi input has no rows"));
    }
    writer.flush()?;
    let manifest = Manifest {
        seed: opts.seed,
        rows_per_shard: opts.rows_per_shard as u64,
        shard_bytes: opts.shard_bytes as u64,
        rows: total_rows,
        bytes: total_bytes,
        chain_sha256: chain,
        counts,
        shards: std::mem::take(&mut writer.shards),
    };
    let text = manifest.encode();
    if Manifest::parse(text.as_bytes()).as_ref() != Ok(&manifest) {
        return Err(exec("internal error: manifest does not round-trip"));
    }
    write_synced(&stage.path.join(MANIFEST_NAME), &[text.as_bytes()]).map_err(exec)?;
    File::open(&stage.path)
        .and_then(|d| d.sync_all())
        .map_err(exec)?;
    stage.publish(&dest).map_err(|e| {
        exec(format!(
            "publishing {} failed (an existing path is never replaced): {e}",
            dest.display()
        ))
    })?;
    Ok(Built { dest, manifest })
}

fn summary(root: &Path, m: &Manifest) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "prepared_library = {}", root.display());
    let _ = writeln!(s, "rows = {}", m.rows);
    let _ = writeln!(s, "shards = {}", m.shards.len());
    let _ = writeln!(s, "seed = {}", m.seed);
    for ((_, name), n) in REASONS.iter().zip(m.counts) {
        if n > 0 {
            let _ = writeln!(s, "{name} = {n}");
        }
    }
    s
}

fn describe_row(row: &Row) -> String {
    let mut s = format!(
        "row = {}\nbyte_offset = {}\nsource_bytes = {}\nsource_sha256 = {}\nstatus = {}\n",
        row.ordinal,
        row.byte_offset,
        row.source_bytes,
        row.source_sha256,
        row.reason.name()
    );
    if !row.detail.is_empty() {
        let _ = writeln!(s, "detail = {}", row.detail);
    }
    if let Some((smiles, label)) = &row.record {
        let _ = writeln!(s, "smiles = {smiles}");
        if let Some(l) = label {
            let _ = writeln!(s, "label = {l}");
        }
    }
    if let Some(m) = &row.member {
        let mol = &m.member.molecule;
        let types: Vec<&str> = mol
            .atoms
            .iter()
            .filter_map(|a| a.xs_type.map(|t| t.code()))
            .collect();
        let _ = writeln!(
            s,
            "atoms = {}\nactive_torsions = {}\nxs_types = {}\nmember_id = {}\nmember_seed = {}\nchemical_graph_id = {}\nsource_state_id = {}",
            mol.atoms.len(),
            mol.active_torsion_count,
            types.join(","),
            m.member.member_id,
            m.member.member_seed,
            m.member.chemical_graph_id(),
            m.member.source_state_id()
        );
    }
    s
}

pub(crate) fn run(args: &[String]) -> Result<(), CliError> {
    let usage = || CliError::usage("usage: prepared-library build|inspect|verify (see --help)");
    let (sub, rest) = args.split_first().ok_or_else(usage)?;
    match sub.as_str() {
        "build" => {
            let opt = Options::parse(
                rest,
                &[
                    "--smiles-file",
                    "--out",
                    "--seed",
                    "--rows-per-shard",
                    "--shard-bytes",
                    "--prepare-workers",
                ],
                &[],
            )?;
            let need = |k: &str| {
                opt.values
                    .get(k)
                    .ok_or_else(|| CliError::usage(format!("prepared-library build requires {k}")))
            };
            let bounded = |k: &str, default: u64, lo: u64, hi: u64| -> Result<usize, CliError> {
                let v = opt.unsigned(k, default, true)?;
                if !(lo..=hi).contains(&v) {
                    return Err(CliError::usage(format!("{k} must be in {lo}..={hi}")));
                }
                Ok(v as usize)
            };
            let options = BuildOptions {
                seed: opt.unsigned("--seed", 0, false)?,
                rows_per_shard: bounded(
                    "--rows-per-shard",
                    DEFAULT_ROWS_PER_SHARD,
                    1,
                    MAX_ROWS_PER_SHARD,
                )?,
                shard_bytes: bounded(
                    "--shard-bytes",
                    DEFAULT_SHARD_BYTES,
                    MIN_SHARD_BYTES,
                    MAX_SHARD_BYTES,
                )?,
                max_shards: MAX_SHARDS,
                workers: bounded("--prepare-workers", 1, 1, MAX_PREPARE_WORKERS)?,
            };
            let built = build(
                Path::new(need("--smiles-file")?),
                Path::new(need("--out")?),
                options,
            )?;
            print!("{}", summary(&built.dest, &built.manifest));
            Ok(())
        }
        "inspect" => {
            let (root, flags) = rest.split_first().ok_or_else(usage)?;
            let opt = Options::parse(flags, &["--row"], &[])?;
            let lib = Library::open(Path::new(root)).map_err(exec)?;
            print!("{}", summary(&lib.root, &lib.manifest));
            if opt.values.contains_key("--row") {
                let ordinal = opt.unsigned("--row", 0, true)?;
                print!("{}", describe_row(&lib.row(ordinal).map_err(exec)?));
            }
            Ok(())
        }
        "verify" => {
            let [root] = rest else {
                return Err(usage());
            };
            let lib = Library::open(Path::new(root)).map_err(exec)?;
            let v = lib.verify().map_err(exec)?;
            print!("{}", summary(&lib.root, &lib.manifest));
            println!("verified_rows = {}", v.rows);
            Ok(())
        }
        _ => Err(usage()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_chem::{build_molecular_system, load_prepared_molecule};
    use fd_core::{Pose, Vec3};
    use fd_scoring::{SearchBox, VinaPairScorer};

    use crate::scratch::Scratch;

    fn bits(m: &fd_chem::PreparedMolecule<fd_chem::native_ligand::NativeAtom>) -> Vec<u64> {
        m.atoms
            .iter()
            .flat_map(|a| {
                let p = a.raw.position_angstrom;
                [p.x, p.y, p.z, a.raw.partial_charge_e].map(f64::to_bits)
            })
            .collect()
    }

    #[test]
    fn reopened_member_is_bit_identical_and_scores_identically() {
        let tmp = Scratch::new("fd-pl");
        let smi = tmp.0.join("in.smi");
        let rows = ["N[C@@H](C)C(=O)O\tala", "CCOC(=O)c1ccccc1", "F/C=C/Cl"];
        fs::write(&smi, rows.join("\r\n")).unwrap();
        let out = tmp.0.join("lib");
        let opts = BuildOptions {
            seed: 7,
            rows_per_shard: 2,
            shard_bytes: 1 << 20,
            max_shards: MAX_SHARDS,
            workers: 1,
        };
        let built = build(&smi, &out, opts).unwrap();
        assert_eq!(built.manifest.shards.len(), 2);
        let lib = Library::open(&out).unwrap();
        assert_eq!(lib.verify().unwrap().counts[0], 3);

        let receptor = load_prepared_molecule(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/mini_receptor.fdmol"),
        )
        .unwrap();
        let search_box = || {
            SearchBox::new(
                Vec3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                },
                Vec3 {
                    x: 200.0,
                    y: 200.0,
                    z: 200.0,
                },
            )
            .unwrap()
        };
        for (i, text) in rows.iter().enumerate() {
            let smiles = text.split('\t').next().unwrap();
            let fresh = prepare_member(smiles, opts.seed).unwrap();
            let stored = lib.row(i as u64 + 1).unwrap().member.unwrap();
            assert_eq!(stored, fresh, "{smiles}");
            assert_eq!(bits(&stored.member.molecule), bits(&fresh.member.molecule));
            let f = &fresh.member.molecule;
            let s = &stored.member.molecule;
            assert_eq!(
                f.atoms.iter().map(|a| a.xs_type).collect::<Vec<_>>(),
                s.atoms.iter().map(|a| a.xs_type).collect::<Vec<_>>()
            );
            let results = [f, s].map(|m| {
                let system =
                    build_molecular_system(&receptor, m, search_box(), VinaPairScorer::default())
                        .unwrap();
                let eval = system
                    .evaluate_direct(&Pose::identity(m.active_torsion_count))
                    .unwrap();
                let b = eval.breakdown;
                let mut v = vec![b.intermolecular, b.intramolecular, b.search_objective];
                v.extend(eval.atom_coords.iter().flat_map(|p| [p.x, p.y, p.z]));
                v.into_iter().map(f64::to_bits).collect::<Vec<_>>()
            });
            assert_eq!(results[0], results[1], "{smiles}");
            assert!(results[0].len() > 3);
        }
    }

    #[test]
    fn manifest_round_trips_and_rejects_tampering() {
        let m = Manifest {
            seed: 3,
            rows_per_shard: 4,
            shard_bytes: MIN_SHARD_BYTES,
            rows: 5,
            bytes: 99,
            chain_sha256: chain_start(),
            counts: {
                let mut c = [0; REASONS.len()];
                c[0] = 4;
                c[1] = 1;
                c
            },
            shards: vec![
                ShardInfo {
                    rows: 4,
                    bytes: 100,
                    sha256: chain_start(),
                },
                ShardInfo {
                    rows: 1,
                    bytes: 50,
                    sha256: chain_start(),
                },
            ],
        };
        let text = m.encode();
        assert_eq!(Manifest::parse(text.as_bytes()).unwrap(), m);
        assert!(Manifest::parse(text.replace("seed 3", "seed 4").as_bytes()).is_err());
        let cut = &text.as_bytes()[..text.len() - 70];
        assert!(Manifest::parse(cut).is_err());
    }

    /// Replace shard 0's entries with `edit(rows)` plus `tail` raw bytes, rehash
    /// the shard and rewrite the manifest so only semantic checks can object.
    fn rewrite_shard0(root: &Path, edit: impl FnOnce(&mut Vec<Row>), tail: &[u8]) {
        rewrite_shard(root, 0, edit, tail);
    }

    fn rewrite_shard(root: &Path, index: usize, edit: impl FnOnce(&mut Vec<Row>), tail: &[u8]) {
        let lib = Library::open(root).unwrap();
        let mut rows = lib.read_shard(index).unwrap();
        edit(&mut rows);
        let mut shard = Vec::new();
        shard.extend_from_slice(SHARD_MAGIC);
        shard.extend_from_slice(&(index as u32).to_le_bytes());
        shard.extend_from_slice(&(lib.manifest.shards[index].rows as u32).to_le_bytes());
        for row in &rows {
            let body = encode_row(row).unwrap();
            shard.extend_from_slice(&(body.len() as u32).to_le_bytes());
            shard.extend_from_slice(&body);
        }
        shard.extend_from_slice(tail);
        let mut manifest = lib.manifest.clone();
        manifest.shards[index].bytes = shard.len() as u64;
        manifest.shards[index].sha256 = sha256_hex(&shard);
        fs::write(root.join(shard_name(index)), &shard).unwrap();
        fs::write(root.join(MANIFEST_NAME), manifest.encode()).unwrap();
    }

    fn rewrite_single_row(root: &Path, edit: impl FnOnce(&mut Row)) {
        rewrite_shard0(root, |rows| edit(&mut rows[0]), &[]);
    }

    #[test]
    fn rehashed_malformed_snapshots_are_controlled_errors() {
        let tmp = Scratch::new("fd-pl");
        let smi = tmp.0.join("in.smi");
        fs::write(&smi, "CCO\n").unwrap();
        let opts = BuildOptions {
            seed: 0,
            rows_per_shard: 4,
            shard_bytes: 1 << 20,
            max_shards: MAX_SHARDS,
            workers: 1,
        };
        type Edit = Box<dyn Fn(&mut Row)>;
        let cases: [(&str, Edit); 20] = [
            ("offset overflow", Box::new(|r| r.byte_offset = u64::MAX)),
            ("offset beyond source", Box::new(|r| r.byte_offset = 1)),
            (
                "serial index overflow",
                Box::new(|r| {
                    let m = r.member.as_mut().unwrap();
                    let k = *m.member.molecule.serial_to_index.keys().next().unwrap();
                    m.member.molecule.serial_to_index.insert(k, usize::MAX);
                }),
            ),
            (
                "non-finite coordinate",
                Box::new(|r| {
                    let m = r.member.as_mut().unwrap();
                    m.member.molecule.atoms[0].raw.position_angstrom.x = f64::NAN;
                }),
            ),
            ("source bytes zero", Box::new(|r| r.source_bytes = 0)),
            (
                "active torsion count",
                Box::new(|r| {
                    r.member
                        .as_mut()
                        .unwrap()
                        .member
                        .molecule
                        .active_torsion_count += 1
                }),
            ),
            (
                "cleared exclusions",
                Box::new(|r| {
                    let m = &mut r.member.as_mut().unwrap().member.molecule;
                    m.bonded_exclusions.clear();
                    m.atoms[0].rigid_fragment += 1;
                }),
            ),
            (
                "untyped heavy atom",
                Box::new(|r| r.member.as_mut().unwrap().member.molecule.atoms[0].xs_type = None),
            ),
            (
                "attempt beyond budget",
                Box::new(|r| r.member.as_mut().unwrap().member.member_id = 8),
            ),
            (
                "foreign seed",
                Box::new(|r| r.member.as_mut().unwrap().member.member_seed ^= 1),
            ),
            (
                "in-budget wrong attempt for seed",
                Box::new(|r| r.member.as_mut().unwrap().member.member_id = 1),
            ),
            (
                "provenance attempt label mismatch",
                Box::new(|r| {
                    let m = &mut r.member.as_mut().unwrap().member;
                    m.member_id = 1;
                    m.member_seed = derive_member_seed(0, 1);
                }),
            ),
            (
                "swapped stereo atom ids",
                Box::new(|r| r.member.as_mut().unwrap().member.stereo_atom_ids.swap(0, 1)),
            ),
            (
                "relabeled merged hydrogen parent",
                Box::new(|r| {
                    let h = r
                        .member
                        .as_mut()
                        .unwrap()
                        .member
                        .hydrogens
                        .iter_mut()
                        .find(|h| h.prepared_index.is_none() && h.parent.0 == 1)
                        .unwrap();
                    h.parent.0 = 2;
                }),
            ),
            (
                "retained polar hydrogen ledger coordinate mismatch",
                Box::new(|r| {
                    let m = &mut r.member.as_mut().unwrap().member;
                    let idx = m.hydrogens.iter().find_map(|h| h.prepared_index).unwrap();
                    m.molecule.atoms[idx].raw.position_angstrom.x += 0.01;
                }),
            ),
            (
                "swapped retained atom ids",
                Box::new(|r| {
                    let atoms = &mut r.member.as_mut().unwrap().member.molecule.atoms;
                    let id0 = atoms[0].raw.id;
                    atoms[0].raw.id = atoms[1].raw.id;
                    atoms[1].raw.id = id0;
                }),
            ),
            (
                "non-finite charge",
                Box::new(|r| {
                    let m = r.member.as_mut().unwrap();
                    m.member.charges.partial_total_e = f64::INFINITY;
                }),
            ),
            (
                "balanced finite retained charge tamper",
                Box::new(|r| {
                    let atoms = &mut r.member.as_mut().unwrap().member.molecule.atoms;
                    atoms[0].raw.partial_charge_e += 0.05;
                    atoms[1].raw.partial_charge_e -= 0.05;
                }),
            ),
            (
                "balanced finite unmerged charge tamper",
                Box::new(|r| {
                    let unmerged =
                        &mut r.member.as_mut().unwrap().member.charges.unmerged_charges_e;
                    unmerged[0].1 += 0.05;
                    unmerged[1].1 -= 0.05;
                }),
            ),
            (
                "finite hydrogen transferred charge tamper",
                Box::new(|r| {
                    let h = r
                        .member
                        .as_mut()
                        .unwrap()
                        .member
                        .hydrogens
                        .iter_mut()
                        .find(|h| h.prepared_index.is_none())
                        .unwrap();
                    h.transferred_charge_e += 0.05;
                }),
            ),
        ];
        for (name, edit) in cases {
            let out = tmp.0.join(name.replace(' ', "-"));
            build(&smi, &out, opts).unwrap();
            rewrite_single_row(&out, edit);
            let lib = Library::open(&out).unwrap();
            assert!(lib.row(1).is_err(), "{name}");
            assert!(lib.verify().is_err(), "{name}");
            assert_eq!(lib.verify(), lib.consume(Some(|_| Ok(()))), "{name}");
        }
    }

    #[test]
    fn rehashed_framing_and_trailing_records_are_controlled_errors() {
        let tmp = Scratch::new("fd-pl");
        let smi = tmp.0.join("in.smi");
        fs::write(&smi, "\nCCO\n").unwrap();
        let opts = BuildOptions {
            seed: 0,
            rows_per_shard: 4,
            shard_bytes: 1 << 20,
            max_shards: MAX_SHARDS,
            workers: 1,
        };
        type Case = (&'static str, fn(&mut Vec<Row>), &'static [u8]);
        let cases: [Case; 4] = [
            ("eof before last row", |r| r[0].line_end = LineEnd::Eof, &[]),
            (
                "control detail",
                |r| {
                    r[1].member = None;
                    r[1].reason = Reason::PrepareFailed;
                    r[1].detail = "a\nb".into();
                },
                &[],
            ),
            ("trailing entry", |_| {}, &[0, 0, 0, 0]),
            ("trailing garbage", |_| {}, &[7]),
        ];
        for (name, edit, tail) in cases {
            let out = tmp.0.join(name.replace(' ', "-"));
            build(&smi, &out, opts).unwrap();
            let before = Library::open(&out).unwrap().verify().unwrap();
            assert_eq!(before.rows, 2);
            rewrite_shard0(&out, edit, tail);
            let lib = Library::open(&out).unwrap();
            assert!(lib.read_shard(0).is_err(), "{name}");
            assert!(lib.verify().is_err(), "{name}");
            assert_eq!(lib.verify(), lib.consume(Some(|_| Ok(()))), "{name}");
        }
    }

    #[test]
    fn late_row_errors_keep_precedence_and_withhold_the_shard() {
        let tmp = Scratch::new("fd-pl");
        let smi = tmp.0.join("in.smi");
        fs::write(&smi, "CCO\n\nCCN\n\nCCC\n").unwrap();
        let opts = BuildOptions {
            seed: 0,
            rows_per_shard: 2,
            shard_bytes: 1 << 20,
            max_shards: MAX_SHARDS,
            workers: 1,
        };
        // Shard 1 holds rows 3 and 4. Shifting only row 3 breaks both its
        // contiguity with shard 0 and row 4's framing; shifting both rows
        // leaves only the cross-shard discontinuity.
        type Case = (&'static str, fn(&mut Vec<Row>), &'static [u8], &'static str);
        let shift_both: fn(&mut Vec<Row>) = |r| r.iter_mut().for_each(|r| r.byte_offset += 1);
        let cases: [Case; 4] = [
            (
                "late-row",
                |r| r[1].detail = "x".into(),
                &[],
                "shard-000001.fdpl: detail is only allowed",
            ),
            (
                "frame-over-contiguity",
                |r| r[0].byte_offset += 1,
                &[],
                "shard-000001.fdpl: row 4 byte framing",
            ),
            (
                "trailing-over-contiguity",
                shift_both,
                &[7],
                "shard-000001.fdpl: trailing bytes",
            ),
            (
                "contiguity",
                shift_both,
                &[],
                "row 3 byte offset is not contiguous",
            ),
        ];
        for (name, edit, tail, want) in cases {
            let out = tmp.0.join(name);
            build(&smi, &out, opts).unwrap();
            rewrite_shard(&out, 1, edit, tail);
            let lib = Library::open(&out).unwrap();
            let mut seen = Vec::new();
            let consumed = lib.consume(Some(|row: Row| {
                seen.push(row.ordinal);
                Ok(())
            }));
            let error = lib.verify().unwrap_err();
            assert!(error.starts_with(want), "{name}: {error}");
            assert_eq!(consumed.unwrap_err(), error, "{name}");
            // A shard that fails its own checks is withheld as a whole.
            assert_eq!(seen, [1, 2], "{name}");

            // The scanner hands row 3 over before it has decoded row 4, so
            // it cannot be holding the shard's decoded rows together.
            let mut scanned = Vec::new();
            let scan = lib.scan_shard(1, |row| scanned.push(row.ordinal));
            match name {
                "late-row" | "frame-over-contiguity" => {
                    assert_eq!(scanned, [3], "{name}");
                    assert!(scan.is_err() && lib.read_shard(1).is_err(), "{name}");
                }
                _ => assert_eq!(scanned, [3, 4], "{name}"),
            }

            // The selected row is withheld whenever its shard fails late.
            match name {
                "contiguity" => assert_eq!(lib.row(3).unwrap().ordinal, 3),
                _ => assert!(lib.row(3).unwrap_err().starts_with(want), "{name}"),
            }

            if name == "contiguity" {
                // A counting error in shard 1 outranks a later shard's own error.
                let path = out.join(shard_name(2));
                let mut bytes = fs::read(&path).unwrap();
                *bytes.last_mut().unwrap() ^= 1;
                fs::write(path, bytes).unwrap();
                let later = lib.read_shard(2).unwrap_err();
                assert!(later.starts_with(&shard_name(2)), "{later}");
                let mut seen = Vec::new();
                let consumed = lib.consume(Some(|row: Row| {
                    seen.push(row.ordinal);
                    Ok(())
                }));
                assert_eq!(lib.verify().unwrap_err(), error);
                assert_eq!(consumed.unwrap_err(), error);
                assert_eq!(seen, [1, 2]);
            }
        }
    }

    #[test]
    fn retry_attempt_member_is_accepted_and_label_is_validated() {
        let tmp = Scratch::new("fd-pl");
        let smi = tmp.0.join("in.smi");
        fs::write(&smi, "C1CCCCCCC1\n").unwrap();
        let out = tmp.0.join("lib");
        let opts = BuildOptions {
            seed: 2,
            rows_per_shard: 4,
            shard_bytes: 1 << 20,
            max_shards: MAX_SHARDS,
            workers: 1,
        };
        let graph = parse_smiles("C1CCCCCCC1").unwrap();
        assert!(
            embed(
                &graph,
                EmbedOptions {
                    seed: 2,
                    max_attempts: 1,
                    ..Default::default()
                },
            )
            .is_err(),
            "historical attempt 0 fails at seed 2"
        );
        assert_eq!(build(&smi, &out, opts).unwrap().manifest.counts[0], 1);
        let lib = Library::open(&out).unwrap();
        let m = lib.row(1).unwrap().member.unwrap().member;
        assert!(m.member_id > 0 && m.member_id < max_member_attempts());
        assert_eq!(m.member_seed, derive_member_seed(2, m.member_id));
        assert_eq!(m.chemical_graph_id(), graph.chemical_graph_id().unwrap());
        assert_eq!(m.source_state_id(), graph.source().state_id());
        assert_eq!(lib.verify().unwrap().rows, 1);

        // Reopen checks the deterministic (seed, member_id) -> member_seed
        // relation and provenance agreement on verified stored coordinates; it
        // does not rerun historical `embed` attempt 0.
        let seed0 = derive_member_seed(2, 0);
        let old_tag = format!("member_id={} member_seed={}", m.member_id, m.member_seed);
        let new_tag = format!("member_id=0 member_seed={seed0}");
        rewrite_single_row(&out, |r| {
            let member = &mut r.member.as_mut().unwrap().member;
            member.member_id = 0;
            member.member_seed = seed0;
            member.molecule.provenance.preparation_options = member
                .molecule
                .provenance
                .preparation_options
                .replace(&old_tag, &new_tag);
        });
        let relabeled = Library::open(&out).unwrap();
        let reopened = relabeled.row(1).unwrap().member.unwrap().member;
        assert_eq!((reopened.member_id, reopened.member_seed), (0, seed0));
        assert_eq!(relabeled.verify().unwrap().rows, 1);

        // Changing the manifest run seed breaks the deterministic seed relation.
        let mut wrong_manifest = relabeled.manifest.clone();
        wrong_manifest.seed = 3;
        fs::write(out.join(MANIFEST_NAME), wrong_manifest.encode()).unwrap();
        let mismatched = Library::open(&out).unwrap();
        assert!(mismatched.row(1).is_err());
        assert!(mismatched.verify().is_err());
    }

    #[test]
    fn rehashed_negative_zero_in_a_recomputed_field_is_not_canonical() {
        // `-0.0 == +0.0` passes every semantic comparison, so only the
        // re-encoding of the reconstructed member can reject the stored sign.
        let tmp = Scratch::new("fd-pl");
        let opts = BuildOptions {
            seed: 0,
            rows_per_shard: 4,
            shard_bytes: 1 << 20,
            max_shards: MAX_SHARDS,
            workers: 1,
        };
        type Case = (&'static str, &'static str, fn(&mut Row));
        let cases: [Case; 2] = [
            ("C\n", "rigid effective torsions", |r| {
                let m = &mut r.member.as_mut().unwrap().member.molecule;
                assert_eq!(m.vina_effective_torsions.to_bits(), 0.0f64.to_bits());
                m.vina_effective_torsions = -0.0;
            }),
            ("CCO\n", "retained polar hydrogen transfer", |r| {
                let h = r
                    .member
                    .as_mut()
                    .unwrap()
                    .member
                    .hydrogens
                    .iter_mut()
                    .find(|h| h.prepared_index.is_some())
                    .unwrap();
                assert_eq!(h.transferred_charge_e.to_bits(), 0.0f64.to_bits());
                h.transferred_charge_e = -0.0;
            }),
        ];
        for (i, (input, name, edit)) in cases.into_iter().enumerate() {
            let smi = tmp.0.join(format!("{i}.smi"));
            fs::write(&smi, input).unwrap();
            let out = tmp.0.join(i.to_string());
            build(&smi, &out, opts).unwrap();
            rewrite_single_row(&out, |_| {});
            assert_eq!(Library::open(&out).unwrap().verify().unwrap().rows, 1);
            rewrite_single_row(&out, edit);
            let lib = Library::open(&out).unwrap();
            for err in [lib.row(1).err(), lib.verify().err()] {
                let e = err.unwrap_or_else(|| panic!("{name}: -0.0 accepted"));
                assert!(e.contains("entry is not in canonical form"), "{name}: {e}");
            }
        }
    }

    #[test]
    fn undersized_shard_demotes_with_identity_or_aborts_unpublished() {
        let tmp = Scratch::new("fd-pl");
        let cap = MIN_SHARD_BYTES as usize;
        assert_eq!(SHARD_HEADER + ENTRY_FRAME, 20, "HELP states this overhead");
        let wide = BuildOptions {
            seed: 0,
            rows_per_shard: 4,
            shard_bytes: 1 << 20,
            max_shards: MAX_SHARDS,
            workers: 1,
        };
        let tight = BuildOptions {
            shard_bytes: cap,
            ..wide
        };
        let run = |name: &str, label_len: usize, opts: BuildOptions| {
            let smi = tmp.0.join(format!("{name}.smi"));
            fs::write(&smi, format!("C\t{}\n", "x".repeat(label_len))).unwrap();
            let out = tmp.0.join(name);
            build(&smi, &out, opts).map(|built| {
                let lib = Library::open(&out).unwrap();
                assert_eq!(lib.verify().unwrap().rows, 1, "{name}");
                (built.manifest, lib.row(1).unwrap())
            })
        };
        // Body length is linear in the label, so one probe yields the exact fit.
        let (_, probe) = run("probe", 1, wide).unwrap();
        let probe_body = encode_row(&probe).unwrap().len();
        let fit = 1 + (cap - SHARD_HEADER - ENTRY_FRAME) - probe_body;

        let (m, row) = run("fit", fit, tight).unwrap();
        assert_eq!(m.counts[Reason::Prepared.code()], 1);
        assert_eq!(m.shards[0].bytes, cap as u64);
        assert!(row.member.is_some());

        let (wide_m, wide_row) = run("over-wide", fit + 1, wide).unwrap();
        assert_eq!(wide_row.reason, Reason::Prepared);
        let (m, demoted) = run("over", fit + 1, tight).unwrap();
        assert_eq!(m.counts[Reason::EntryTooLarge.code()], 1);
        assert!(demoted.detail.contains("exceeds the shard byte cap"));
        let mut expected = wide_row;
        expected.reason = Reason::EntryTooLarge;
        expected.member = None;
        expected.detail = demoted.detail.clone();
        assert_eq!(demoted, expected);
        assert_eq!(
            (m.rows, m.bytes, &m.chain_sha256),
            (wide_m.rows, wide_m.bytes, &wide_m.chain_sha256)
        );

        // A label as long as the cap cannot fit even without a member.
        let err = run("abort", cap, tight).err().unwrap();
        assert!(err.message.contains("row 1 cannot be stored"), "{err:?}");
        assert!(err.message.contains("raise --shard-bytes"), "{err:?}");
        assert!(!tmp.0.join("abort").exists());
        assert!(fs::read_dir(&tmp.0).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".fd-stage-")));
    }

    #[test]
    fn shard_writer_bytes_are_exact_at_the_cap_and_across_unequal_flushes() {
        let tmp = Scratch::new("fd-pl");
        let cap = MIN_SHARD_BYTES as usize;
        // Two equal entries fill shard 0 exactly; one byte more would not fit.
        let half = (cap - SHARD_HEADER) / 2 - ENTRY_FRAME;
        let shards: [&[Vec<u8>]; 4] = [
            &[vec![1; half], vec![2; half]],
            &[vec![3; half], vec![4; 7]],
            &[vec![5; half + 1]],
            &[vec![6; half], vec![7; 100]],
        ];
        let mut writer = ShardWriter {
            dir: &tmp.0,
            opts: BuildOptions {
                seed: 0,
                rows_per_shard: 8,
                shard_bytes: cap,
                max_shards: MAX_SHARDS,
                workers: 1,
            },
            buf: Vec::new(),
            rows: 0,
            shards: Vec::new(),
        };
        // The first shard is the largest, so its allocation must serve the rest.
        let mut first = None;
        for body in shards.iter().copied().flatten() {
            writer.push(body).unwrap();
            if !writer.shards.is_empty() {
                let now = (writer.buf.as_ptr(), writer.buf.capacity());
                assert_eq!(*first.get_or_insert(now), now);
            }
        }
        writer.flush().unwrap();
        assert_eq!(first, Some((writer.buf.as_ptr(), writer.buf.capacity())));
        assert_eq!(writer.shards.len(), shards.len());
        for (index, (bodies, info)) in shards.iter().zip(&writer.shards).enumerate() {
            let mut want = SHARD_MAGIC.to_vec();
            want.extend_from_slice(&(index as u32).to_le_bytes());
            want.extend_from_slice(&(bodies.len() as u32).to_le_bytes());
            for body in *bodies {
                want.extend_from_slice(&(body.len() as u32).to_le_bytes());
                want.extend_from_slice(body);
            }
            let got = fs::read(tmp.0.join(shard_name(index))).unwrap();
            assert_eq!(got, want, "shard {index}");
            let expected = ShardInfo {
                rows: bodies.len() as u64,
                bytes: want.len() as u64,
                sha256: sha256_hex(&want),
            };
            assert_eq!(*info, expected, "shard {index}");
        }
        assert_eq!(writer.shards[0].bytes, cap as u64);

        // The shard ceiling is checked before any file is created.
        writer.opts.max_shards = shards.len();
        writer.push(&[8]).unwrap();
        let err = writer.flush().unwrap_err();
        assert!(err.message.contains("too many shards"), "{err:?}");
        assert_eq!(writer.shards.len(), shards.len());
        assert!(!tmp.0.join(shard_name(shards.len())).exists());
    }

    #[test]
    fn input_capacity_derives_from_the_shard_envelope() {
        let default = derive_input_limits(DEFAULT_ROWS_PER_SHARD, MAX_SHARDS).unwrap();
        let generic = IntakeLimits::default();
        assert_eq!(default.max_records, 1024 * 100_000);
        assert!(default.max_records > generic.max_records);
        assert!(default.max_total_bytes > generic.max_total_bytes);
        let largest = derive_input_limits(MAX_ROWS_PER_SHARD, MAX_SHARDS).unwrap();
        assert_eq!(largest.max_records, 65_536 * 100_000);
        assert!(derive_input_limits(u64::MAX, 2).is_err());
        assert!(derive_input_limits(1, 0).is_err());
        // Scaled checked boundary: two shards of two rows hold exactly four rows.
        let tmp = Scratch::new("fd-pl");
        let opts = BuildOptions {
            seed: 0,
            rows_per_shard: 2,
            shard_bytes: 1 << 20,
            max_shards: 2,
            workers: 1,
        };
        let four = tmp.0.join("four.smi");
        fs::write(&four, "C\nCC\nCCC\nCCCC\n").unwrap();
        let built = build(&four, &tmp.0.join("ok"), opts).unwrap();
        assert_eq!((built.manifest.rows, built.manifest.shards.len()), (4, 2));
        assert_eq!(
            Library::open(&tmp.0.join("ok"))
                .unwrap()
                .verify()
                .unwrap()
                .rows,
            4
        );
        let five = tmp.0.join("five.smi");
        fs::write(&five, "C\nCC\nCCC\nCCCC\nCCCCC\n").unwrap();
        let err = build(&five, &tmp.0.join("over"), opts).err().unwrap();
        assert!(err.message.contains("hard input failure"), "{err:?}");
        assert!(!tmp.0.join("over").exists());
    }

    #[test]
    fn row_walk_is_ordered_across_shards_and_stops_at_a_late_shard_error() {
        let tmp = Scratch::new("fd-pl");
        let smi = tmp.0.join("in.smi");
        fs::write(&smi, "CCO\n\nCCN\n\nCCC\n").unwrap();
        let out = tmp.0.join("lib");
        let opts = BuildOptions {
            seed: 0,
            rows_per_shard: 2,
            shard_bytes: 1 << 20,
            max_shards: MAX_SHARDS,
            workers: 1,
        };
        assert_eq!(build(&smi, &out, opts).unwrap().manifest.shards.len(), 3);
        let lib = Library::open(&out).unwrap();
        let summary = |walk: &mut RowWalk<'_>| -> Vec<(u64, u64, u64, Reason, bool)> {
            walk.map(|r| r.unwrap())
                .map(|r| {
                    (
                        r.ordinal,
                        r.byte_offset,
                        r.source_bytes,
                        r.reason,
                        r.member.is_some(),
                    )
                })
                .collect()
        };
        let mut walk = lib.walk();
        let expected = vec![
            (1, 0, 4, Reason::Prepared, true),
            (2, 4, 1, Reason::BlankLine, false),
            (3, 5, 4, Reason::Prepared, true),
            (4, 9, 1, Reason::BlankLine, false),
            (5, 10, 4, Reason::Prepared, true),
        ];
        assert_eq!(summary(&mut walk), expected);
        assert!(walk.next().is_none());
        assert_eq!(walk.finish().unwrap(), lib.verify().unwrap());

        // Completion is the end-of-walk manifest check, not the last row:
        // an unstarted walk and one stopped after all five rows both fail.
        assert!(lib.walk().finish().is_err());
        let mut walk = lib.walk();
        for want in 1..=5 {
            assert_eq!(walk.next().unwrap().unwrap().ordinal, want);
        }
        assert!(walk.finish().is_err());

        // An in-memory copy with a wrong manifest chain: every row is
        // individually valid, so all five yield before one terminal error.
        let mut manifest = lib.manifest.clone();
        assert_ne!(manifest.chain_sha256, chain_start());
        manifest.chain_sha256 = chain_start();
        let wrong = Library {
            root: lib.root.clone(),
            manifest,
            first_row: lib.first_row.clone(),
        };
        let mut walk = wrong.walk();
        let items: Vec<_> = walk.by_ref().collect();
        assert_eq!(items.len(), 6);
        let ok: Vec<_> = items[..5]
            .iter()
            .map(|r| r.as_ref().unwrap())
            .map(|r| {
                (
                    r.ordinal,
                    r.byte_offset,
                    r.source_bytes,
                    r.reason,
                    r.member.is_some(),
                )
            })
            .collect();
        assert_eq!(ok, expected);
        let err = items[5].as_ref().unwrap_err();
        assert!(err.contains("manifest totals"), "{err}");
        assert!(walk.next().is_none());
        assert!(walk.finish().is_err());
        assert_eq!(wrong.verify().unwrap_err(), *err);
        let mut walk = wrong.walk();
        for want in 1..=5 {
            assert_eq!(walk.next().unwrap().unwrap().ordinal, want);
        }
        assert!(walk.finish().is_err());
        // The on-disk fixture is untouched before the corruption checks.
        assert_eq!(
            lib.verify().unwrap(),
            Library::open(&out).unwrap().verify().unwrap()
        );

        // Corrupt the last shard: earlier shards still yield, then one error,
        // then nothing, and the walk never reports success.
        let path = out.join(shard_name(2));
        let mut bytes = fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&path, bytes).unwrap();
        let mut walk = lib.walk();
        let items: Vec<_> = walk.by_ref().collect();
        assert_eq!(items.len(), 5);
        let ok: Vec<_> = items[..4].iter().map(|r| r.as_ref().unwrap()).collect();
        assert_eq!(
            ok.iter().map(|r| r.ordinal).collect::<Vec<_>>(),
            [1, 2, 3, 4]
        );
        let err = items[4].as_ref().unwrap_err();
        assert!(err.contains(&shard_name(2)), "{err}");
        assert!(walk.next().is_none());
        assert!(walk.finish().is_err());
        assert_eq!(lib.verify().unwrap_err(), *err);
    }

    #[cfg(unix)]
    #[test]
    fn root_and_shard_path_terms_are_not_followed() {
        let tmp = Scratch::new("fd-pl");
        let smi = tmp.0.join("in.smi");
        fs::write(&smi, "CCO\n").unwrap();
        let out = tmp.0.join("lib");
        let opts = BuildOptions {
            seed: 0,
            rows_per_shard: 4,
            shard_bytes: 1 << 20,
            max_shards: MAX_SHARDS,
            workers: 1,
        };
        build(&smi, &out, opts).unwrap();
        let link = tmp.0.join("link");
        std::os::unix::fs::symlink(&out, &link).unwrap();
        assert!(Library::open(&link).is_err());
        assert!(Library::open(&tmp.0.join("link/")).is_err());
        assert!(Library::open(&out).is_ok());
        // Existing output through a dangling link with a trailing slash.
        let dangling = tmp.0.join("dangling");
        std::os::unix::fs::symlink(tmp.0.join("nowhere"), &dangling).unwrap();
        assert!(build(&smi, &tmp.0.join("dangling/"), opts).is_err());
        let shard = out.join(shard_name(0));
        let copy = tmp.0.join("copy");
        fs::rename(&shard, &copy).unwrap();
        std::os::unix::fs::symlink(&copy, &shard).unwrap();
        assert!(Library::open(&out).is_err());
        fs::remove_file(&shard).unwrap();
        fs::create_dir(&shard).unwrap();
        assert!(Library::open(&out).is_err());
    }

    #[test]
    fn manifest_source_totals_and_canonical_form_are_checked() {
        let mut m = Manifest {
            seed: 0,
            rows_per_shard: 4,
            shard_bytes: MIN_SHARD_BYTES,
            rows: 5,
            bytes: 0,
            chain_sha256: chain_start(),
            counts: [0; REASONS.len()],
            shards: vec![
                ShardInfo {
                    rows: 4,
                    bytes: 50,
                    sha256: chain_start(),
                },
                ShardInfo {
                    rows: 1,
                    bytes: 50,
                    sha256: chain_start(),
                },
            ],
        };
        m.counts[0] = 5;
        assert!(Manifest::parse(m.encode().as_bytes()).is_err());
        m.bytes = 5;
        let text = m.encode();
        assert!(Manifest::parse(text.as_bytes()).is_ok());
        let noncanonical = text.replace("source_rows 5", "source_rows 05");
        let (body, _) = noncanonical.split_at(noncanonical.rfind("manifest_sha256").unwrap());
        let rehashed = format!("{body}manifest_sha256 {}\n", sha256_hex(body.as_bytes()));
        assert!(Manifest::parse(rehashed.as_bytes()).is_err());
    }

    #[test]
    fn manifest_reason_sum_overflow_is_rejected() {
        let mut m = Manifest {
            seed: 0,
            rows_per_shard: 4,
            shard_bytes: MIN_SHARD_BYTES,
            rows: 1,
            bytes: 4,
            chain_sha256: chain_start(),
            counts: [0; REASONS.len()],
            shards: vec![ShardInfo {
                rows: 1,
                bytes: 50,
                sha256: chain_start(),
            }],
        };
        m.counts[0] = u64::MAX;
        m.counts[1] = 2;
        assert!(Manifest::parse(m.encode().as_bytes()).is_err());
    }
}
