//! Minimal strict JSON reader shared by file-input flags such as
//! `--restraints-json`: no dependencies; duplicate keys,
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

#[derive(Clone, Debug)]
pub(crate) enum Value {
    Null,
    Bool(bool),
    /// Screening must preserve exact task seeds beyond f64 integer precision.
    Uint(u64),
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
    screen: bool,
}

impl<'a> Parser<'a> {
    /// Small input files use f64 numbers, depth six and no Unicode escapes.
    pub(crate) fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
            screen: false,
        }
    }

    /// Manifests and journals allow Unicode escapes and depth 32 and keep u64s.
    pub(crate) fn screen(text: &'a str) -> Self {
        Self {
            screen: true,
            ..Self::new(text)
        }
    }

    pub(crate) fn parse_document(mut self) -> Result<Value, String> {
        let value = self.value(0)?;
        self.end()?;
        Ok(value)
    }

    fn err<T>(&self, message: &str) -> Result<T, String> {
        if self.screen {
            return Err(format!("byte {}: {message}", self.pos));
        }
        let line = 1 + self.bytes[..self.pos.min(self.bytes.len())]
            .iter()
            .filter(|&&b| b == b'\n')
            .count();
        Err(format!("invalid JSON at line {line}: {message}"))
    }

    fn skip_ws(&mut self) {
        while matches!(self.bytes.get(self.pos), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    pub(crate) fn eat(&mut self, byte: u8) -> bool {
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
            self.err("invalid literal")
        }
    }

    /// Walk an object whose `{` was just consumed, keeping each key beside what
    /// `field` returns after consuming its value.
    pub(crate) fn fields<T>(
        &mut self,
        mut field: impl FnMut(&mut Self, &str) -> Result<T, String>,
    ) -> Result<Vec<(String, T)>, String> {
        let mut items: Vec<(String, T)> = Vec::new();
        if self.eat(b'}') {
            return Ok(items);
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            if items.iter().any(|(k, _)| *k == key) {
                return self.err(&format!("duplicate key '{key}'"));
            }
            if !self.eat(b':') {
                return self.err("expected ':'");
            }
            let value = field(self, &key)?;
            items.push((key, value));
            if self.eat(b',') {
                continue;
            }
            if self.eat(b'}') {
                return Ok(items);
            }
            return self.err("expected ',' or '}'");
        }
    }

    /// Walk an array whose `[` was just consumed; `element` consumes each item.
    pub(crate) fn elements(
        &mut self,
        mut element: impl FnMut(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.eat(b']') {
            return Ok(());
        }
        loop {
            element(self)?;
            if self.eat(b',') {
                continue;
            }
            if self.eat(b']') {
                return Ok(());
            }
            return self.err("expected ',' or ']'");
        }
    }

    pub(crate) fn end(&mut self) -> Result<(), String> {
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return self.err("trailing content after the JSON value");
        }
        Ok(())
    }

    pub(crate) fn value(&mut self, depth: usize) -> Result<Value, String> {
        let max_depth = if self.screen { 32 } else { MAX_DEPTH };
        if depth > max_depth {
            return self.err("nesting too deep");
        }
        self.skip_ws();
        match self.bytes.get(self.pos) {
            None => self.err("unexpected end of input"),
            Some(b'{') => {
                self.pos += 1;
                Ok(Value::Object(
                    self.fields(|parser, _| parser.value(depth + 1))?,
                ))
            }
            Some(b'[') => {
                self.pos += 1;
                let mut items = Vec::new();
                self.elements(|parser| {
                    items.push(parser.value(depth + 1)?);
                    Ok(())
                })?;
                Ok(Value::Array(items))
            }
            Some(b'"') => Ok(Value::String(self.string()?)),
            Some(b't') => self.literal("true", Value::Bool(true)),
            Some(b'f') => self.literal("false", Value::Bool(false)),
            Some(b'n') => self.literal("null", Value::Null),
            Some(b'-' | b'0'..=b'9') => {
                let start = self.pos;
                if let Err(error) = self.eat_number_grammar() {
                    return if self.screen {
                        Err(error)
                    } else {
                        self.err("malformed number")
                    };
                }
                let text = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or("");
                if self.screen && !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(exact) = text.parse::<u64>() {
                        return Ok(Value::Uint(exact));
                    }
                }
                match text.parse::<f64>() {
                    Ok(number) if number.is_finite() => Ok(Value::Number(number)),
                    _ => self.err(if self.screen {
                        "invalid number"
                    } else {
                        "malformed or non-finite number"
                    }),
                }
            }
            Some(_) => self.err("unexpected character"),
        }
    }

    /// Consume exactly one RFC 8259 number: `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`.
    fn eat_number_grammar(&mut self) -> Result<(), String> {
        let digits = |p: &mut Self| {
            let begin = p.pos;
            while matches!(p.bytes.get(p.pos), Some(b'0'..=b'9')) {
                p.pos += 1;
            }
            p.pos - begin
        };
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    return self.err("invalid number: leading zero");
                }
            }
            Some(b'1'..=b'9') => {
                digits(self);
            }
            _ => return self.err("invalid number: missing integer digits"),
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if digits(self) == 0 {
                return self.err("invalid number: missing fraction digits");
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if digits(self) == 0 {
                return self.err("invalid number: missing exponent digits");
            }
        }
        Ok(())
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let digits = self
            .bytes
            .get(self.pos..self.pos + 4)
            .filter(|b| b.iter().all(u8::is_ascii_hexdigit))
            .and_then(|b| std::str::from_utf8(b).ok())
            .and_then(|t| u32::from_str_radix(t, 16).ok());
        match digits {
            Some(value) => {
                self.pos += 4;
                Ok(value)
            }
            None => self.err("invalid \\u escape"),
        }
    }

    fn string(&mut self) -> Result<String, String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return self.err("expected string");
        }
        self.pos += 1;
        let mut out = String::new();
        loop {
            let Some(&byte) = self.bytes.get(self.pos) else {
                return self.err("unterminated string");
            };
            self.pos += 1;
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(&escape) = self.bytes.get(self.pos) else {
                        return self.err("unterminated escape");
                    };
                    self.pos += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' if self.screen => {
                            let mut code = self.hex4()?;
                            if (0xD800..0xDC00).contains(&code) {
                                if !self.bytes[self.pos..].starts_with(b"\\u") {
                                    return self.err("unpaired surrogate");
                                }
                                self.pos += 2;
                                let low = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&low) {
                                    return self.err("unpaired surrogate");
                                }
                                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                            }
                            match char::from_u32(code) {
                                Some(c) => out.push(c),
                                None => return self.err("invalid \\u escape"),
                            }
                        }
                        _ => return self.err("invalid escape"),
                    }
                }
                0..=0x1f => return self.err("control character in string"),
                _ => {
                    // Copy the full UTF-8 sequence starting at this byte.
                    let start = self.pos - 1;
                    let mut end = self.pos;
                    while self.bytes.get(end).is_some_and(|b| (b & 0xC0) == 0x80) {
                        end += 1;
                    }
                    match std::str::from_utf8(&self.bytes[start..end]) {
                        Ok(text) => out.push_str(text),
                        Err(_) => return self.err("invalid UTF-8"),
                    }
                    self.pos = end;
                }
            }
        }
    }
}
