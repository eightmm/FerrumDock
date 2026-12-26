//! Strict record boundaries and single-line property values for output tests.

pub fn sdf_records(text: &str) -> Vec<&str> {
    assert!(text.ends_with("$$$$\n"), "missing SDF terminator");
    text.strip_suffix("$$$$\n")
        .unwrap()
        .split("$$$$\n")
        .collect()
}

pub fn sdf_field<'a>(record: &'a str, name: &str) -> Option<&'a str> {
    let tag = format!("<{name}>");
    let mut lines = record.lines();
    while let Some(line) = lines.next() {
        if line.strip_prefix('>').is_some_and(|s| s.trim() == tag) {
            let value = lines.next()?;
            assert_eq!(lines.next(), Some(""), "missing blank line after {name}");
            return Some(value);
        }
    }
    None
}
