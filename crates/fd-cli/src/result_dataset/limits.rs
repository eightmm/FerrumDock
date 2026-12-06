//! The Arrow reader has no per-page allocation budget. Check the compact-Thrift
//! headers against the preview writer's physical profile before decoding bytes.
use super::*;
use parquet_format_safe::thrift::protocol::TCompactInputProtocol;
use parquet_format_safe::{
    ColumnMetaData, CompressionCodec, Encoding, FileMetaData, PageHeader, PageType,
};

const MAX_FOOTER: usize = 4 << 20;
const MAX_HEADER: usize = 256 << 10;
const MAX_DECODED_TABLE: usize = 128 << 20;
// Largest leaf is ragged xyz or the catalog's bounded bond table.
pub(super) const MAX_LEAF_VALUES: usize = 4 * MAX_POSE_ATOMS;

fn column_pages(
    mut data: &[u8],
    column: &ColumnMetaData,
    uncompressed: usize,
    max_values: usize,
) -> Result<()> {
    let mut left_bytes = uncompressed;
    let mut left_values = usize::try_from(column.num_values)?;
    if left_values > max_values {
        return Err("column value count exceeds preview budget".into());
    }
    while !data.is_empty() {
        let mut cursor = io::Cursor::new(&data[..data.len().min(MAX_HEADER)]);
        let mut protocol = TCompactInputProtocol::new(&mut cursor, MAX_HEADER);
        let header = PageHeader::read_from_in_protocol(&mut protocol)?;
        let head = usize::try_from(cursor.position())?;
        let size = usize::try_from(header.compressed_page_size)?;
        let decoded = usize::try_from(header.uncompressed_page_size)?;
        if header.type_ != PageType::DATA_PAGE
            || header.dictionary_page_header.is_some()
            || header.data_page_header_v2.is_some()
            || header.index_page_header.is_some()
            || size == 0
            || decoded > MAX_FILE_BYTES as usize
        {
            return Err("unsupported page encoding or size".into());
        }
        let v = header.data_page_header.ok_or("missing data-page header")?;
        if v.encoding != Encoding::PLAIN
            || v.definition_level_encoding != Encoding::RLE
            || v.repetition_level_encoding != Encoding::RLE
        {
            return Err("unsupported data-page encoding".into());
        }
        left_values = left_values
            .checked_sub(usize::try_from(v.num_values)?)
            .ok_or("page value count exceeds column")?;
        left_bytes = left_bytes
            .checked_sub(head)
            .and_then(|n| n.checked_sub(decoded))
            .ok_or("page expansion exceeds column budget")?;
        data = data
            .get(head.checked_add(size).ok_or("page size overflow")?..)
            .ok_or("page spans outside column")?;
    }
    if left_values != 0 || left_bytes != 0 {
        return Err("page totals differ from column metadata".into());
    }
    Ok(())
}

pub(super) fn preflight(data: &[u8], rows: usize) -> Result<()> {
    if data.len() < 12 || !data.starts_with(b"PAR1") || !data.ends_with(b"PAR1") {
        return Err("invalid Parquet file envelope".into());
    }
    let end = data.len() - 8;
    let footer_len = u32::from_le_bytes(data[end..end + 4].try_into()?) as usize;
    let start = end
        .checked_sub(footer_len)
        .filter(|&n| n >= 4)
        .ok_or("invalid Parquet footer length")?;
    if footer_len > MAX_FOOTER {
        return Err("Parquet footer exceeds preview bound".into());
    }
    let mut footer = &data[start..end];
    let mut protocol =
        TCompactInputProtocol::new(&mut footer, footer_len.saturating_mul(4).min(MAX_FOOTER));
    let meta = FileMetaData::read_from_in_protocol(&mut protocol)?;
    if !footer.is_empty()
        || meta.schema.len() > 128
        || meta.num_rows != rows as i64
        || meta.row_groups.len() > rows.div_ceil(1024).max(1)
    {
        return Err("unexpected Parquet schema size or row counts".into());
    }
    if meta
        .schema
        .iter()
        .any(|s| s.num_children.is_some_and(|n| !(0..=128).contains(&n)))
    {
        return Err("invalid number of children in Parquet schema".into());
    }
    let mut rows_left = rows;
    let mut remaining = MAX_DECODED_TABLE;
    let mut last_end = 4;
    for group in meta.row_groups {
        let n = usize::try_from(group.num_rows)?;
        if n > 1024 || group.columns.len() > 128 {
            return Err("row group exceeds preview bounds".into());
        }
        rows_left = rows_left.checked_sub(n).ok_or("row count exceeds file")?;
        let group_size = usize::try_from(group.total_byte_size)?;
        remaining = remaining
            .checked_sub(group_size)
            .ok_or("aggregate decoded table exceeds preview bound")?;
        let mut group_remaining = group_size;
        for entry in group.columns {
            let col = entry.meta_data.ok_or("missing column metadata")?;
            if entry.file_path.is_some()
                || entry.crypto_metadata.is_some()
                || col.codec != CompressionCodec::ZSTD
                || col.dictionary_page_offset.is_some()
                || col.index_page_offset.is_some()
                || col
                    .encodings
                    .iter()
                    .any(|enc| !matches!(*enc, Encoding::PLAIN | Encoding::RLE))
            {
                return Err("unsupported external, encrypted or encoded column".into());
            }
            let size = usize::try_from(col.total_uncompressed_size)?;
            group_remaining = group_remaining
                .checked_sub(size)
                .ok_or("column expansion exceeds row group")?;
            let offset = usize::try_from(col.data_page_offset)?;
            let limit = offset
                .checked_add(usize::try_from(col.total_compressed_size)?)
                .ok_or("column length overflow")?;
            if offset < last_end || limit > start {
                return Err("overlapping or out-of-file column".into());
            }
            let max_values = if col.path_in_schema.len() == 1 {
                n
            } else {
                MAX_LEAF_VALUES
            };
            column_pages(&data[offset..limit], &col, size, max_values)?;
            last_end = limit;
        }
        if group_remaining != 0 {
            return Err("column sizes disagree with row group".into());
        }
    }
    if rows_left != 0 {
        return Err("row groups differ from footer counts".into());
    }
    Ok(())
}

/// Count the same nested branch membership the chemistry parser will store.
/// A compact source tree can otherwise expand far beyond its encoded length.
pub(super) fn archived_source(manifest: &str, pdbqt: &str) -> Result<()> {
    if manifest.len().saturating_add(pdbqt.len()) > MAX_INPUT_BYTES {
        return Err("embedded source exceeds byte bound".into());
    }
    let mut atoms = 0usize;
    let mut depth = 0usize;
    let mut branches = 0usize;
    let mut members = 0usize;
    for line in pdbqt.lines() {
        match line.split_ascii_whitespace().next() {
            Some("BRANCH") => {
                depth += 1;
                branches += 1;
            }
            Some("ENDBRANCH") => {
                depth = depth
                    .checked_sub(1)
                    .ok_or("unbalanced branch in archived source")?
            }
            _ if line.starts_with("ATOM  ") || line.starts_with("HETATM") => {
                atoms += 1;
                members = members
                    .checked_add(depth)
                    .ok_or("subtree membership overflow")?;
            }
            _ => (),
        }
        if atoms > MAX_CATALOG_ATOMS || members > MAX_GRAPH_ENTRIES {
            return Err("archived graph exceeds atom/subtree budget".into());
        }
    }
    if depth != 0 || branches >= atoms {
        return Err("invalid branch count in archived source".into());
    }
    if manifest
        .lines()
        .filter(|l| l.split_ascii_whitespace().next() == Some("bond"))
        .count()
        > MAX_LEAF_VALUES
    {
        return Err("archived bond table exceeds budget".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::DataType;

    #[test]
    fn physical_preflight_checks_the_actual_pages_against_the_budget() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::UInt64,
            false,
        )]));
        let values = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt64Array::from(vec![1, 2]))],
        )
        .unwrap();
        let props = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(3).unwrap()))
            .build();
        let mut w = ArrowWriter::try_new(Vec::new(), schema, Some(props)).unwrap();
        w.write(&values).unwrap();
        let bytes = w.into_inner().unwrap();
        preflight(&bytes, 2).unwrap();
        assert!(preflight(&bytes[..bytes.len() - 1], 2).is_err());
        assert!(preflight(&bytes, 1).is_err());

        let end = bytes.len() - 8;
        let size = u32::from_le_bytes(bytes[end..end + 4].try_into().unwrap()) as usize;
        let mut protocol = TCompactInputProtocol::new(&bytes[end - size..end], MAX_FOOTER);
        let meta = FileMetaData::read_from_in_protocol(&mut protocol).unwrap();
        let col = meta.row_groups[0].columns[0].meta_data.as_ref().unwrap();
        let begin = col.data_page_offset as usize;
        let pages = &bytes[begin..begin + col.total_compressed_size as usize];
        column_pages(pages, col, col.total_uncompressed_size as usize, 2).unwrap();
        assert!(column_pages(pages, col, col.total_uncompressed_size as usize, 1).is_err());
        assert!(column_pages(pages, col, 1, 2).is_err());
    }
}
