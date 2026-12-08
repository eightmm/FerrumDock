//! Stable logical types shared by the writer and reader. Only nullable markers,
//! standard types and ordered field names enter the fingerprint.
use super::*;
use arrow_schema::{DataType, Fields};
use std::fmt::Write as _;

fn encode_fields(fields: &Fields, out: &mut String, depth: usize) -> Result<()> {
    for (i, f) in fields.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        if !f
            .name()
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b == b'_' || b.is_ascii_digit())
        {
            return Err("invalid preview field name".into());
        }
        write!(
            out,
            "{}{}",
            f.name(),
            if f.is_nullable() { '?' } else { '!' }
        )?;
        encode_type(f.data_type(), out, depth)?;
    }
    Ok(())
}

fn encode_type(t: &DataType, out: &mut String, depth: usize) -> Result<()> {
    if depth > 3 {
        return Err("result schema nesting exceeds preview limit".into());
    }
    match t {
        DataType::List(item) => {
            out.push('[');
            out.push(if item.is_nullable() { '?' } else { '!' });
            encode_type(item.data_type(), out, depth + 1)?;
            out.push(']');
        }
        DataType::Struct(fields) => {
            out.push('{');
            encode_fields(fields, out, depth + 1)?;
            out.push('}');
        }
        DataType::Boolean => out.push_str("bool"),
        DataType::UInt64 => out.push_str("u64"),
        DataType::Float64 => out.push_str("f64"),
        DataType::Utf8 => out.push_str("utf8"),
        DataType::Binary => out.push_str("binary"),
        DataType::Int32 => out.push_str("i32"),
        _ => return Err("unknown preview field type".into()),
    }
    Ok(())
}

pub(super) fn fingerprint(version: &str, table: &str, fields: &Fields) -> Result<String> {
    let mut sig = format!("{table} ");
    encode_fields(fields, &mut sig, 0)?;
    let signature = match (version, table) {
        (MIXED_SCHEMA, mixed::TABLE) => include_str!("mixed.schema"),
        (SCHEMA | MIXED_SCHEMA, _) => include_str!("preview.schema"),
        _ => return Err("unsupported result schema".into()),
    };
    if !signature.lines().any(|expected| expected == sig) {
        return Err(format!("unexpected logical schema for {table}").into());
    }
    Ok(identity(
        "fd-preview/schema",
        &[version.as_bytes(), sig.as_bytes()],
    ))
}
