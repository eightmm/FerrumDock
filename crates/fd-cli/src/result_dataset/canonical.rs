//! Canonical `fd-result-v1` dataset: strict open-time checks, the bounded
//! writer and the full referential/semantic validator. Schema, identities and
//! invariants come from `fd_core::result_schema` through `canonical_codec`.
use super::canonical_codec::{self as codec, Chunk};
use super::reader::{Dataset, Table};
use super::*;
use fd_core::result_schema::TableKind;

pub(super) const SCHEMA_ID: &str = fd_core::result_schema::SCHEMA_NAME;

/// Run ids name the staging directory, so keep them to one safe path segment.
pub(super) fn valid_run_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub(super) fn row_count_valid(kind: &str, rows: usize) -> bool {
    TableKind::parse(kind).is_ok_and(|k| rows <= codec::row_cap(k))
}

pub(super) fn check_table(table: &Table, run_id: &str) -> Result<()> {
    let kind = TableKind::parse(&table.kind)?;
    codec::check_file_schema(kind, table.reader.schema(), run_id, CHUNK)
}

/// Decode every table (bounded 64-row batches) and validate the whole chunk.
pub(super) fn read(dataset: Dataset) -> Result<Chunk> {
    let mut chunk = Chunk::default();
    for table in dataset.tables {
        let kind = TableKind::parse(&table.kind)?;
        let mut decoded = 0usize;
        for batch in table.reader.with_batch_size(64).build()? {
            let batch = batch?;
            decoded += batch.num_rows();
            chunk.push_batch(kind, &batch, CHUNK)?;
        }
        if decoded != table.rows {
            return Err(format!("{} row count differs from the manifest", table.kind).into());
        }
    }
    chunk.validate(&dataset.run_id)?;
    Ok(chunk)
}

/// Returns the number of validated poses.
pub(super) fn validate(dataset: Dataset) -> Result<usize> {
    Ok(read(dataset)?.poses.len())
}

/// Validate, encode and atomically publish one chunk (`chunks/000000`) as a
/// new `fd-result-v1` directory. Multi-chunk runs belong to WS28-D.
pub(super) fn write(path: &Path, run_id: &str, chunk: &Chunk) -> Result<()> {
    stage(path, run_id, chunk)?.publish(path)?;
    Ok(())
}

/// Validate and encode one chunk into the private sibling of `path`.
pub(super) fn stage(path: &Path, run_id: &str, chunk: &Chunk) -> Result<publication::Staging> {
    if !valid_run_id(run_id) {
        return Err("run_id must be 1-64 characters of [A-Za-z0-9._-]".into());
    }
    chunk.validate(run_id)?;
    let mut tables = Vec::new();
    for kind in TableKind::ALL {
        let rows = chunk.table_rows(*kind, CHUNK);
        if rows.len() > codec::row_cap(*kind) {
            return Err(format!("{} exceeds the canonical chunk row cap", kind.as_str()).into());
        }
        tables.push((
            kind.as_str(),
            codec::table_batches(*kind, &rows, run_id, CHUNK)?,
        ));
    }
    stage_dataset(path, SCHEMA_ID, run_id, "completed", tables)
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn writer_publishes_once_and_the_validator_reads_it_back() {
        let parent = std::env::temp_dir().join(publication::random_id().unwrap());
        fs::create_dir(&parent).unwrap();
        let dest = parent.join("results");
        let chunk = codec::fixture::chunk();
        write(&dest, codec::fixture::RUN, &chunk).unwrap();
        assert_eq!(super::super::validate(&dest).unwrap(), 2);
        assert!(super::super::inspect(&dest)
            .unwrap()
            .contains("schema = fd-result-v1"));
        // No clobber, and no staging directory is left behind.
        assert!(write(&dest, codec::fixture::RUN, &chunk).is_err());
        assert_eq!(fs::read_dir(&parent).unwrap().count(), 1);
        // The fixture is a valid canonical dock dataset: TSV exports through
        // the validated reader, one header plus one row per primary pose.
        let tsv = parent.join("out.tsv");
        super::super::export(&dest, &tsv, usize::MAX).unwrap();
        let text = fs::read_to_string(&tsv).unwrap();
        let rows: Vec<_> = text.lines().skip(1).collect();
        assert_eq!(
            rows.len(),
            chunk
                .poses
                .iter()
                .filter(|p| p.record.rank.is_some())
                .count()
        );
        // Canonical SDF export stays explicitly unsupported and no-clobber.
        assert!(super::super::export(&dest, &parent.join("out.sdf"), 1)
            .unwrap_err()
            .to_string()
            .contains("not implemented"));
        assert!(super::super::export(&dest, &tsv, 1).is_err());
        fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn writer_rejects_invalid_chunks_and_unsafe_run_ids() {
        let parent = std::env::temp_dir().join(publication::random_id().unwrap());
        fs::create_dir(&parent).unwrap();
        let mut chunk = codec::fixture::chunk();
        chunk.poses[0].record.rank = Some(3);
        assert!(write(&parent.join("a"), codec::fixture::RUN, &chunk).is_err());
        let chunk = codec::fixture::chunk();
        for bad in ["", "../x", "a/b", &"x".repeat(65)] {
            assert!(write(&parent.join("b"), bad, &chunk).is_err());
        }
        assert_eq!(fs::read_dir(&parent).unwrap().count(), 0);
        fs::remove_dir_all(parent).unwrap();
    }
}
