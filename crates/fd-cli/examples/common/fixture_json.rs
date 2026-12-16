use fd_core::Vec3;
type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;

// The pinned fixture arrays contain only finite numbers. Restrict this
// reader to the benchmark fixtures.
pub(super) fn json_value<'a>(text: &'a str, key: &str) -> AnyResult<&'a str> {
    let needle = format!("\"{key}\"");
    let (_, rest) = text
        .split_once(&needle)
        .ok_or_else(|| format!("missing {key}"))?;
    if rest.contains(&needle) {
        return Err(format!("duplicate {key}").into());
    }
    Ok(rest
        .trim_start()
        .strip_prefix(':')
        .ok_or("missing JSON colon")?
        .trim_start())
}

pub(super) fn json_vec3(text: &str, key: &str) -> AnyResult<Vec3> {
    let rest = json_value(text, key)?
        .strip_prefix('[')
        .ok_or("expected array")?;
    let end = rest.find(']').ok_or("unterminated array")?;
    let values = rest[..end]
        .split(',')
        .map(|s| s.trim().parse::<f64>())
        .collect::<Result<Vec<_>, _>>()?;
    match values.as_slice() {
        &[x, y, z] if Vec3::new(x, y, z).is_finite() => Ok(Vec3::new(x, y, z)),
        _ => Err(format!("{key} requires three finite numbers").into()),
    }
}
