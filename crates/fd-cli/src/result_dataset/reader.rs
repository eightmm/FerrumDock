//! Integrity and footer inspection. This command does not decode data pages.
use super::*;
use crate::json_min::{into_object, reject_unknown, take, take_serial, take_string, Parser, Value};
use bytes::Bytes;
use std::fmt::Write as _;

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
    #[cfg(target_os = "linux")]
    let f = File::from(rustix::fs::open(
        path,
        rustix::fs::OFlags::RDONLY
            | rustix::fs::OFlags::CLOEXEC
            | rustix::fs::OFlags::NONBLOCK
            | rustix::fs::OFlags::NOFOLLOW,
        rustix::fs::Mode::empty(),
    )?);
    #[cfg(not(target_os = "linux"))]
    let f = File::open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let opened = f.metadata()?;
        if meta.dev() != opened.dev() || meta.ino() != opened.ino() {
            return Err("result file changed during open".into());
        }
    }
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
    pub reader: ParquetRecordBatchReaderBuilder<Bytes>,
}

pub(in crate::result_dataset) struct Dataset {
    pub schema: String,
    pub run_id: String,
    pub status: String,
    pub tables: Vec<Table>,
}

impl Dataset {
    pub(super) fn is_screen(&self) -> bool {
        matches!(self.schema.as_str(), SCREEN_SCHEMA | MIXED_SCREEN_SCHEMA)
    }

    pub(super) fn is_canonical(&self) -> bool {
        self.schema == canonical::SCHEMA_ID
    }

    pub(super) fn is_mixed(&self) -> bool {
        matches!(self.schema.as_str(), MIXED_SCHEMA | MIXED_SCREEN_SCHEMA)
    }
}

/// SHA-256 of a dataset's bounded `manifest.json`, read without following links.
pub(in crate::result_dataset) fn manifest_sha256(root: &Path) -> Result<String> {
    if !fs::symlink_metadata(root)?.is_dir() {
        return Err("dataset root must be a directory".into());
    }
    let bytes = read_limited(&mut regular(&root.join("manifest.json"), 8192)?, 8192)?;
    Ok(sha256_hex(&bytes))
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
    let schema = take_string(&mut fields, "schema")?;
    let canonical = schema == canonical::SCHEMA_ID;
    if !(canonical
        || matches!(
            schema.as_str(),
            SCHEMA | MIXED_SCHEMA | SCREEN_SCHEMA | MIXED_SCREEN_SCHEMA
        ))
        || take_string(&mut fields, "chunk_id")? != CHUNK
    {
        return Err("unsupported result schema or chunk".into());
    }
    let run_id = take_string(&mut fields, "run_id")?;
    let status = take_string(&mut fields, "status")?;
    let screen = matches!(schema.as_str(), SCREEN_SCHEMA | MIXED_SCREEN_SCHEMA);
    let alternate_status = match (canonical, screen) {
        (true, _) => "completed",
        (false, true) => "failed",
        (false, false) => "no_valid_pose",
    };
    let run_id_ok = if canonical {
        canonical::valid_run_id(&run_id)
    } else {
        digest(&run_id)
    };
    if !run_id_ok || (status != "completed" && status != alternate_status) {
        return Err("invalid run ID or terminal status".into());
    }
    let Value::Array(entries) = take(&mut fields, "tables")? else {
        return Err("tables must be an array".into());
    };
    reject_unknown(&fields, "manifest")?;
    let mixed = matches!(schema.as_str(), MIXED_SCHEMA | MIXED_SCREEN_SCHEMA);
    if entries.len() != TABLES.len() + usize::from(mixed) {
        return Err("unexpected result table count".into());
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
        if !(TABLES.contains(&kind.as_str()) || (mixed && kind == mixed::TABLE))
            || !kinds.insert(kind.clone())
            || !digest(&hash)
            || !(12..=MAX_FILE_BYTES).contains(&length)
        {
            return Err("invalid or duplicate table descriptor".into());
        }
        let count_valid = if canonical {
            canonical::row_count_valid(&kind, rows)
        } else {
            match (screen, kind.as_str()) {
                (true, "molecules" | "conformers") => rows <= 2 * screen::MAX_TASKS,
                (true, "tasks") => (1..=screen::MAX_TASKS).contains(&rows),
                (true, "poses" | mixed::TABLE) => rows <= screen::MAX_POSES,
                (false, "molecules" | "conformers") => rows == 2,
                (false, "tasks") => rows == 1,
                (false, "poses" | mixed::TABLE) => {
                    rows <= MAX_POSE_ATOMS && (rows == 0) == (status == "no_valid_pose")
                }
                _ => false,
            }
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
        limits::preflight(&bytes, rows)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(bytes))?;
        let table = Table { kind, rows, reader };
        if canonical {
            canonical::check_table(&table, &run_id)?;
            tables.push(table);
            continue;
        }
        let Table { kind, rows, reader } = table;
        let fingerprint = schema::fingerprint(&schema, &kind, reader.schema().fields())?;
        let meta = reader.schema().metadata();
        for (key, value) in [
            ("fd.schema", schema.as_str()),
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
        tables.push(Table { kind, rows, reader });
    }
    Ok(Dataset {
        schema,
        run_id,
        status,
        tables,
    })
}

pub(crate) fn inspect(path: &Path) -> Result<String> {
    let d = open(path)?;
    let mut summary = format!(
        "schema = {}\nrun_id = {}\nstatus = {}\nfile_integrity = verified",
        d.schema, d.run_id, d.status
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
