//! Minimal strict JSON reader shared by the file-input flags
//! (`--restraints-json`, `--ferrum-features`): no dependencies; duplicate keys,
//! unknown keys (via [`reject_unknown`]), non-finite numbers and deep nesting
//! are errors.

pub(crate) const MAX_DEPTH: usize = 6;

/// Read at most `max_bytes` from `path`. The size is enforced on the bytes
/// actually read, never on metadata, so special files that report length 0
/// (`/dev/zero`) cannot exhaust memory: reading stops at `max_bytes + 1`.
pub(crate) fn read_bounded_bytes(
    path: &str,
    max_bytes: u64,
    kind: &str,
) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read {path}: {e}"))?;
    if bytes.len() as u64 > max_bytes {
        return Err(format!("{path}: {kind} file exceeds {max_bytes} bytes"));
    }
    Ok(bytes)
}

// ------------------------------------------------------------------ values

#[derive(Debug)]
pub(crate) enum Value {
    Null,
    Bool,
    Number(f64),
    String(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

pub(crate) type Fields = Vec<(String, Value)>;

pub(crate) fn into_object(value: Value, what: &str) -> Result<Fields, String> {
    match value {
        Value::Object(fields) => Ok(fields),
        _ => Err(format!("{what} must be a JSON object")),
    }
}

pub(crate) fn remove(fields: &mut Fields, key: &str) -> Option<Value> {
    let at = fields.iter().position(|(k, _)| k == key)?;
    Some(fields.remove(at).1)
}

pub(crate) fn take(fields: &mut Fields, key: &str) -> Result<Value, String> {
    remove(fields, key).ok_or_else(|| format!("missing '{key}'"))
}

pub(crate) fn take_string(fields: &mut Fields, key: &str) -> Result<String, String> {
    match take(fields, key)? {
        Value::String(s) => Ok(s),
        _ => Err(format!("'{key}' must be a string")),
    }
}

pub(crate) fn take_number(fields: &mut Fields, key: &str) -> Result<f64, String> {
    match take(fields, key)? {
        Value::Number(x) if x.is_finite() => Ok(x),
        _ => Err(format!("'{key}' must be a finite number")),
    }
}

pub(crate) fn to_serial(x: f64, key: &str) -> Result<u32, String> {
    if x.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&x) {
        Ok(x as u32)
    } else {
        Err(format!("'{key}' must be a non-negative integer"))
    }
}

pub(crate) fn take_serial(fields: &mut Fields, key: &str) -> Result<u32, String> {
    match take(fields, key)? {
        Value::Number(x) => to_serial(x, key),
        _ => Err(format!("'{key}' must be a non-negative integer")),
    }
}

pub(crate) fn reject_unknown(fields: &Fields, what: &str) -> Result<(), String> {
    match fields.first() {
        Some((key, _)) => Err(format!("unknown key '{key}' in {what}")),
        None => Ok(()),
    }
}

// ------------------------------------------------------------------ parser

pub(crate) struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    pub(crate) fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    pub(crate) fn parse_document(mut self) -> Result<Value, String> {
        let value = self.value(0)?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(self.error("trailing characters after the JSON document"));
        }
        Ok(value)
    }

    fn error(&self, message: &str) -> String {
        let line = 1 + self.bytes[..self.pos.min(self.bytes.len())]
            .iter()
            .filter(|&&b| b == b'\n')
            .count();
        format!("invalid JSON at line {line}: {message}")
    }

    fn skip_ws(&mut self) {
        while matches!(self.bytes.get(self.pos), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn eat(&mut self, byte: u8) -> bool {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&byte) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn literal(&mut self, word: &str, value: Value) -> Result<Value, String> {
        if self.bytes[self.pos..].starts_with(word.as_bytes()) {
            self.pos += word.len();
            Ok(value)
        } else {
            Err(self.error("unexpected token"))
        }
    }

    fn value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > MAX_DEPTH {
            return Err(self.error("nesting too deep"));
        }
        self.skip_ws();
        match self.bytes.get(self.pos) {
            Some(b'{') => {
                self.pos += 1;
                let mut fields: Fields = Vec::new();
                if self.eat(b'}') {
                    return Ok(Value::Object(fields));
                }
                loop {
                    self.skip_ws();
                    let key = self.string()?;
                    if fields.iter().any(|(k, _)| *k == key) {
                        return Err(self.error(&format!("duplicate key '{key}'")));
                    }
                    if !self.eat(b':') {
                        return Err(self.error("expected ':'"));
                    }
                    fields.push((key, self.value(depth + 1)?));
                    if self.eat(b',') {
                        continue;
                    }
                    if self.eat(b'}') {
                        return Ok(Value::Object(fields));
                    }
                    return Err(self.error("expected ',' or '}'"));
                }
            }
            Some(b'[') => {
                self.pos += 1;
                let mut items = Vec::new();
                if self.eat(b']') {
                    return Ok(Value::Array(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    if self.eat(b',') {
                        continue;
                    }
                    if self.eat(b']') {
                        return Ok(Value::Array(items));
                    }
                    return Err(self.error("expected ',' or ']'"));
                }
            }
            Some(b'"') => Ok(Value::String(self.string()?)),
            Some(b't') => self.literal("true", Value::Bool),
            Some(b'f') => self.literal("false", Value::Bool),
            Some(b'n') => self.literal("null", Value::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(self.error("expected a JSON value")),
        }
    }

    fn number(&mut self) -> Result<Value, String> {
        let start = self.pos;
        while matches!(
            self.bytes.get(self.pos),
            Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        ) {
            self.pos += 1;
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or("");
        // JSON grammar: -? int frac? exp?, with no leading zeros in `int`, a
        // digit after `.` and after the exponent sign; `f64::from_str` is laxer.
        let body = text.strip_prefix('-').unwrap_or(text);
        let int_len = body.bytes().take_while(u8::is_ascii_digit).count();
        let (int, rest) = body.split_at(int_len);
        let rest = match rest.strip_prefix('.') {
            Some(r) => {
                let n = r.bytes().take_while(u8::is_ascii_digit).count();
                if n == 0 {
                    return Err(self.error("malformed number"));
                }
                &r[n..]
            }
            None => rest,
        };
        let exponent_ok = match rest.strip_prefix(['e', 'E']) {
            None => rest.is_empty(),
            Some(e) => {
                let e = e.strip_prefix(['+', '-']).unwrap_or(e);
                !e.is_empty() && e.bytes().all(|b| b.is_ascii_digit())
            }
        };
        if int.is_empty() || (int.len() > 1 && int.starts_with('0')) || !exponent_ok {
            return Err(self.error("malformed number"));
        }
        match text.parse::<f64>() {
            Ok(x) if x.is_finite() => Ok(Value::Number(x)),
            _ => Err(self.error("malformed or non-finite number")),
        }
    }

    fn string(&mut self) -> Result<String, String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(self.error("expected a string"));
        }
        self.pos += 1;
        let mut out = Vec::new();
        loop {
            let byte = *self
                .bytes
                .get(self.pos)
                .ok_or_else(|| self.error("unterminated string"))?;
            self.pos += 1;
            match byte {
                b'"' => break,
                b'\\' => {
                    let escape = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| self.error("unterminated escape"))?;
                    self.pos += 1;
                    match escape {
                        b'"' | b'\\' | b'/' => out.push(escape),
                        b'n' => out.push(b'\n'),
                        b't' => out.push(b'\t'),
                        b'r' => out.push(b'\r'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0c),
                        _ => return Err(self.error("unsupported string escape")),
                    }
                }
                0x00..=0x1f => return Err(self.error("control character in string")),
                _ => out.push(byte),
            }
        }
        String::from_utf8(out).map_err(|_| self.error("string is not valid UTF-8"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A directory this run created exclusively. Drop removes only what was
    /// created through it and never recurses.
    struct Scratch {
        dir: std::path::PathBuf,
        file: Option<std::path::PathBuf>,
    }

    impl Scratch {
        fn new() -> Self {
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            let mut attempt = 0u64;
            loop {
                let dir = std::env::temp_dir()
                    .join(format!("fd-json-min-{}-{attempt}", std::process::id()));
                match builder.create(&dir) {
                    Ok(()) => return Self { dir, file: None },
                    // Someone else's entry: leave it alone and try the next name.
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => attempt += 1,
                    Err(e) => panic!("cannot create {}: {e}", dir.display()),
                }
            }
        }

        fn write_new(&mut self, name: &str, bytes: &[u8]) -> std::path::PathBuf {
            use std::io::Write;
            let path = self.dir.join(name);
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .unwrap();
            self.file = Some(path.clone());
            file.write_all(bytes).unwrap();
            path
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            // Errors are ignored: panicking while unwinding would abort.
            if let Some(file) = &self.file {
                let _ = std::fs::remove_file(file);
            }
            let _ = std::fs::remove_dir(&self.dir);
        }
    }

    #[test]
    fn bounded_reads_reject_oversized_and_endless_files() {
        let mut scratch = Scratch::new();
        let path = scratch.write_new("big.json", &[b' '; 11]);
        let p = path.to_str().unwrap();
        assert!(read_bounded_bytes(p, 10, "test")
            .unwrap_err()
            .contains("exceeds 10 bytes"));
        assert_eq!(read_bounded_bytes(p, 11, "test").unwrap().len(), 11);
        assert!(read_bounded_bytes("/nonexistent/x.json", 10, "test")
            .unwrap_err()
            .contains("cannot read"));
        // Metadata reports length 0 for /dev/zero; only the bounded read stops it.
        if std::path::Path::new("/dev/zero").exists() {
            let err = read_bounded_bytes("/dev/zero", 4096, "test").unwrap_err();
            assert!(err.contains("exceeds 4096 bytes"), "{err}");
        }
    }

    fn num(text: &str) -> Result<f64, String> {
        match Parser::new(text).parse_document()? {
            Value::Number(x) => Ok(x),
            _ => Err("not a number".into()),
        }
    }

    #[test]
    fn accepts_valid_json_numbers_including_zero_exponents() {
        for (text, want) in [
            ("0", 0.0),
            ("-0", 0.0),
            ("0e0", 0.0),
            ("-0E+0", 0.0),
            ("0.0e+1", 0.0),
            ("0.5", 0.5),
            ("10", 10.0),
            ("1e2", 100.0),
            ("1.5E-1", 0.15),
        ] {
            assert_eq!(num(text), Ok(want), "{text}");
        }
    }

    #[test]
    fn rejects_malformed_json_numbers() {
        for text in [
            "01", "-01", "1.", ".5", "1.e2", "-", "+1", "1e", "1e+", "1e1.5", "--1", "1-", "00",
            "-.5",
        ] {
            assert!(num(text).is_err(), "{text} must be rejected");
        }
    }
}
