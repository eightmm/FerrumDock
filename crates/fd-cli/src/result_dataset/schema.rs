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
    if signature(version, table)? != sig {
        return Err(format!("unexpected logical schema for {table}").into());
    }
    Ok(identity(
        "fd-preview/schema",
        &[version.as_bytes(), sig.as_bytes()],
    ))
}

fn signature(version: &str, table: &str) -> Result<&'static str> {
    let signatures = match (version, table) {
        (MIXED_SCHEMA, mixed::TABLE) => include_str!("mixed.schema"),
        (MIXED_SCREEN_SCHEMA, mixed::TABLE) | (SCREEN_SCHEMA | MIXED_SCREEN_SCHEMA, "tasks") => {
            include_str!("screen.schema")
        }
        (SCHEMA | MIXED_SCHEMA, _)
        | (SCREEN_SCHEMA | MIXED_SCREEN_SCHEMA, "molecules" | "conformers" | "poses") => {
            include_str!("preview.schema")
        }
        _ => return Err("unsupported result schema".into()),
    };
    signatures
        .lines()
        .find(|line| line.split_once(' ').is_some_and(|(name, _)| name == table))
        .ok_or_else(|| format!("missing logical schema for {table}").into())
}

// Decode the checked-in logical fields to construct schema-correct empty tables
// and typed null columns when a task failed before it had a docking receipt.
pub(super) fn fields(version: &str, table: &str) -> Result<Vec<FieldRef>> {
    fn field_list(input: &mut &str) -> Result<Vec<FieldRef>> {
        let mut fields = Vec::new();
        loop {
            let mark = input.find(['!', '?']).ok_or("missing field marker")?;
            let (name, value) = input.split_at(mark);
            *input = value;
            fields.push(field(input, name)?);
            let Some(rest) = input.strip_prefix(',') else {
                return Ok(fields);
            };
            *input = rest;
        }
    }

    fn field(input: &mut &str, name: &str) -> Result<FieldRef> {
        let nullable = input.starts_with('?');
        if !nullable && !input.starts_with('!') {
            return Err("missing field marker".into());
        }
        *input = &input[1..];
        let data = if let Some(rest) = input.strip_prefix('[') {
            *input = rest;
            let element = field(input, "item")?;
            *input = input.strip_prefix(']').ok_or("unclosed list")?;
            DataType::List(element)
        } else if let Some(rest) = input.strip_prefix('{') {
            *input = rest;
            let fields = field_list(input)?;
            *input = input.strip_prefix('}').ok_or("unclosed struct")?;
            DataType::Struct(fields.into())
        } else {
            let end = input.find([',', ']', '}']).unwrap_or(input.len());
            let (kind, rest) = input.split_at(end);
            *input = rest;
            match kind {
                "bool" => DataType::Boolean,
                "u64" => DataType::UInt64,
                "f64" => DataType::Float64,
                "utf8" => DataType::Utf8,
                "binary" => DataType::Binary,
                "i32" => DataType::Int32,
                _ => return Err("unknown logical field type".into()),
            }
        };
        Ok(Arc::new(Field::new(name, data, nullable)))
    }

    let (_, mut input) = signature(version, table)?
        .split_once(' ')
        .ok_or("missing fields")?;
    let fields = field_list(&mut input)?;
    if !input.is_empty() {
        return Err("unexpected text after logical fields".into());
    }
    Ok(fields)
}
