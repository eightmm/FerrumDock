//! Integrity and footer inspection. This command does not decode data pages.
use super::*;
use crate::json_min::{into_object, reject_unknown, take, take_serial, take_string, Parser, Value};
use std::fmt::Write as _;
use std::io::{Seek, SeekFrom};

const TABLES: [&str; 4] = ["molecules", "conformers", "tasks", "poses"];

fn regular(path: &Path, limit: u64) -> Result<File> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_file() || meta.len() > limit {
        return Err(format!(
            "not a regular file within the size bound: {}",
            path.display()
        )
        .into());
    }
    let f = File::open(path)?;
    if !f.metadata()?.is_file() {
        return Err("opened result is not a regular file".into());
    }
    Ok(f)
}

fn read_limited(file: &mut File, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err("result file exceeds size bound".into());
    }
    Ok(bytes)
}

fn digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|c| c.is_ascii_digit() || matches!(c, b'a'..=b'f'))
}

pub(in crate::result_dataset) struct Table {
    pub kind: String,
    pub rows: usize,
    pub reader: ParquetRecordBatchReaderBuilder<File>,
}

pub(in crate::result_dataset) struct Dataset {
    pub run_id: String,
    pub status: String,
    pub tables: Vec<Table>,
}

pub(in crate::result_dataset) fn open(path: &Path) -> Result<Dataset> {
    let chunks = path.join("chunks");
    let chunk = chunks.join(CHUNK);
    for dir in [path, &chunks, &chunk] {
        if !fs::symlink_metadata(dir)?.is_dir() {
            return Err("result root and chunk must be directories".into());
        }
    }
    let bytes = read_limited(&mut regular(&path.join("manifest.json"), 8192)?, 8192)?;
    let mut fields = into_object(
        Parser::new(std::str::from_utf8(&bytes)?).parse_document()?,
        "manifest",
    )?;
    if take_string(&mut fields, "schema")? != SCHEMA
        || take_string(&mut fields, "chunk_id")? != CHUNK
    {
        return Err("unsupported result schema or chunk".into());
    }
    let run_id = take_string(&mut fields, "run_id")?;
    let status = take_string(&mut fields, "status")?;
    if !digest(&run_id) || !matches!(status.as_str(), "completed" | "no_valid_pose") {
        return Err("invalid run ID or terminal status".into());
    }
    let Value::Array(entries) = take(&mut fields, "tables")? else {
        return Err("tables must be an array".into());
    };
    reject_unknown(&fields, "manifest")?;
    if entries.len() != TABLES.len() {
        return Err("expected four table descriptors".into());
    }
    let mut tables = Vec::new();
    let mut kinds = BTreeSet::new();
    for entry in entries {
        let mut fields = into_object(entry, "table descriptor")?;
        let kind = take_string(&mut fields, "table")?;
        let rows = take_serial(&mut fields, "rows")? as usize;
        let length = u64::from(take_serial(&mut fields, "bytes")?);
        let hash = take_string(&mut fields, "sha256")?;
        reject_unknown(&fields, "table descriptor")?;
        if !TABLES.contains(&kind.as_str())
            || !kinds.insert(kind.clone())
            || !digest(&hash)
            || !(12..=MAX_FILE_BYTES).contains(&length)
        {
            return Err("invalid or duplicate table descriptor".into());
        }
        let count_valid = match kind.as_str() {
            "molecules" | "conformers" => rows == 2,
            "tasks" => rows == 1,
            "poses" => rows <= MAX_POSE_ATOMS && (rows == 0) == (status == "no_valid_pose"),
            _ => false,
        };
        if !count_valid {
            return Err(format!("unexpected {kind} row count").into());
        }
        let file_path = chunk.join(format!("{kind}.parquet"));
        let mut file = regular(&file_path, MAX_FILE_BYTES)?;
        let bytes = read_limited(&mut file, length)?;
        if bytes.len() as u64 != length || sha256_hex(&bytes) != hash {
            return Err(format!("{kind} file length or SHA-256 mismatch").into());
        }
        let footer = &bytes[bytes.len() - 8..];
        let footer_len = u32::from_le_bytes(footer[..4].try_into()?);
        if !bytes.starts_with(b"PAR1")
            || &footer[4..] != b"PAR1"
            || u64::from(footer_len) > length - 12
            || footer_len > 4 * 1024 * 1024
        {
            return Err(format!("invalid {kind} Parquet footer").into());
        }
        drop(bytes);
        file.seek(SeekFrom::Start(0))?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)?;
        let fingerprint = schema::fingerprint(&kind, reader.schema().fields())?;
        let meta = reader.schema().metadata();
        for (key, value) in [
            ("fd.schema", SCHEMA),
            ("fd.schema_sha256", &fingerprint),
            ("fd.table", &kind),
            ("fd.run_id", &run_id),
            ("fd.chunk_id", CHUNK),
            ("fd.coordinate_unit", "angstrom"),
            ("fd.score_unit", "kcal/mol"),
        ] {
            if meta.get(key).map(String::as_str) != Some(value) {
                return Err(format!("{kind} metadata mismatch: {key}").into());
            }
        }
        if reader.metadata().file_metadata().num_rows() != rows as i64
            || reader.metadata().num_row_groups() > rows.div_ceil(1024).max(1)
        {
            return Err(format!("{kind} footer counts outside dataset bounds").into());
        }
        for group in reader.metadata().row_groups() {
            if group.num_columns() > 128
                || group.total_byte_size() < 0
                || group.total_byte_size() > 128 * 1024 * 1024
            {
                return Err("row group exceeds preview bounds".into());
            }
        }
        tables.push(Table { kind, rows, reader });
    }
    Ok(Dataset {
        run_id,
        status,
        tables,
    })
}

pub(crate) fn inspect(path: &Path) -> Result<String> {
    let d = open(path)?;
    let mut summary = format!(
        "schema = {SCHEMA}\nrun_id = {}\nstatus = {}\nfile_integrity = verified",
        d.run_id, d.status
    );
    for table in d.tables {
        write!(
            summary,
            "\n{} = {} rows, {} row groups",
            table.kind,
            table.rows,
            table.reader.metadata().num_row_groups()
        )?;
    }
    Ok(summary)
}
