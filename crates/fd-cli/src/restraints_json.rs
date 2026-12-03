//! `--restraints-json` reader (WS18): a strict, dependency-free JSON subset for
//! the `fd-restraints-v1` file. Unknown keys, duplicate keys, non-finite
//! numbers and oversized files are usage errors, never silently ignored.
//!
//! ```json
//! {
//!   "schema": "fd-restraints-v1",
//!   "restraints": [
//!     {"ligand_serial": 7, "point": [1.0, 2.0, 3.0],
//!      "lower_angstrom": 0.0, "upper_angstrom": 3.5, "force_constant": 10.0},
//!     {"ligand_serial": 9, "receptor_serial": 1204,
//!      "lower_angstrom": 2.5, "upper_angstrom": 3.2, "force_constant": 10.0}
//!   ]
//! }
//! ```
//!
//! Serials are the PDBQT atom serials of the prepared inputs; they are resolved
//! against the molecules after loading. Distances are angstroms and the force
//! constant is kcal/(mol angstrom^2).

use std::fs;

use fd_chem::{sha256_hex, PreparedMolecule};
use fd_core::Vec3;
use fd_scoring::{DistanceRestraint, MolecularSystem, RestraintSet, RestraintTarget};

pub(crate) const RESTRAINTS_SCHEMA: &str = "fd-restraints-v1";
const MAX_FILE_BYTES: u64 = 1 << 20;
const MAX_RESTRAINTS: usize = 4096;
const MAX_DEPTH: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq)]
enum RawTarget {
    Point(Vec3),
    ReceptorSerial(u32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct RawRestraint {
    ligand_serial: u32,
    target: RawTarget,
    lower_angstrom: f64,
    upper_angstrom: f64,
    force_constant: f64,
}

/// A parsed file. Serials are not yet resolved.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RestraintsFile {
    raw: Vec<RawRestraint>,
    /// SHA-256 of the exact file bytes.
    pub(crate) sha256: String,
}

impl RestraintsFile {
    pub(crate) fn count(&self) -> usize {
        self.raw.len()
    }

    /// Resolve serials to the prepared atom order and receptor scoring sites,
    /// then validate the set against `system`.
    pub(crate) fn resolve(
        &self,
        receptor: &PreparedMolecule,
        ligand: &PreparedMolecule,
        system: &MolecularSystem,
    ) -> Result<RestraintSet, String> {
        let sites = receptor.to_scoring_sites();
        let mut out = Vec::with_capacity(self.raw.len());
        for (n, r) in self.raw.iter().enumerate() {
            let ligand_atom = *ligand
                .serial_to_index
                .get(&r.ligand_serial)
                .ok_or_else(|| {
                    format!(
                        "restraint {n}: ligand_serial {} is not in the ligand",
                        r.ligand_serial
                    )
                })?;
            let target = match r.target {
                RawTarget::Point(p) => RestraintTarget::Point(p),
                RawTarget::ReceptorSerial(serial) => {
                    let atom = *receptor.serial_to_index.get(&serial).ok_or_else(|| {
                        format!("restraint {n}: receptor_serial {serial} is not in the receptor")
                    })?;
                    let site = sites
                        .iter()
                        .position(|(index, _)| *index == atom)
                        .ok_or_else(|| {
                            format!(
                                "restraint {n}: receptor_serial {serial} is not a scoring site \
                                 (hydrogens without an XS type are not sites)"
                            )
                        })?;
                    RestraintTarget::ReceptorSite(site)
                }
            };
            out.push(DistanceRestraint {
                ligand_atom,
                target,
                lower_angstrom: r.lower_angstrom,
                upper_angstrom: r.upper_angstrom,
                force_constant: r.force_constant,
            });
        }
        let set = RestraintSet::new(out);
        set.validate(system)
            .map_err(|e| format!("invalid restraints: {e}"))?;
        Ok(set)
    }
}

pub(crate) fn load_restraints_file(path: &str) -> Result<RestraintsFile, String> {
    let meta = fs::metadata(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    if meta.len() > MAX_FILE_BYTES {
        return Err(format!(
            "{path}: restraints file exceeds {MAX_FILE_BYTES} bytes"
        ));
    }
    let bytes = fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let text = std::str::from_utf8(&bytes).map_err(|_| format!("{path}: not valid UTF-8"))?;
    let raw = parse_restraints(text).map_err(|e| format!("{path}: {e}"))?;
    Ok(RestraintsFile {
        raw,
        sha256: sha256_hex(&bytes),
    })
}

fn parse_restraints(text: &str) -> Result<Vec<RawRestraint>, String> {
    let root = Parser::new(text).parse_document()?;
    let mut fields = into_object(root, "document")?;
    let schema = take_string(&mut fields, "schema")?;
    if schema != RESTRAINTS_SCHEMA {
        return Err(format!(
            "unsupported schema '{schema}'; expected '{RESTRAINTS_SCHEMA}'"
        ));
    }
    let items = match take(&mut fields, "restraints")? {
        Value::Array(items) => items,
        _ => return Err("'restraints' must be an array".into()),
    };
    reject_unknown(&fields, "document")?;
    if items.len() > MAX_RESTRAINTS {
        return Err(format!("more than {MAX_RESTRAINTS} restraints"));
    }
    items
        .into_iter()
        .enumerate()
        .map(|(n, item)| parse_restraint(n, item))
        .collect()
}

fn parse_restraint(n: usize, item: Value) -> Result<RawRestraint, String> {
    let ctx = |e: String| format!("restraint {n}: {e}");
    let mut fields = into_object(item, "restraint").map_err(ctx)?;
    let ligand_serial = take_serial(&mut fields, "ligand_serial").map_err(ctx)?;
    let lower_angstrom = take_number(&mut fields, "lower_angstrom").map_err(ctx)?;
    let upper_angstrom = take_number(&mut fields, "upper_angstrom").map_err(ctx)?;
    let force_constant = take_number(&mut fields, "force_constant").map_err(ctx)?;
    let point = remove(&mut fields, "point");
    let receptor_serial = remove(&mut fields, "receptor_serial");
    let target = match (point, receptor_serial) {
        (Some(Value::Array(p)), None) => {
            let nums: Vec<f64> = p
                .into_iter()
                .map(|v| match v {
                    Value::Number(x) => Ok(x),
                    _ => Err("'point' must contain numbers".to_owned()),
                })
                .collect::<Result<_, _>>()
                .map_err(ctx)?;
            let [x, y, z] = nums[..] else {
                return Err(ctx("'point' needs exactly three numbers".into()));
            };
            let v = Vec3::new(x, y, z);
            if !v.is_finite() {
                return Err(ctx("'point' must be finite".into()));
            }
            RawTarget::Point(v)
        }
        (None, Some(Value::Number(x))) => {
            RawTarget::ReceptorSerial(to_serial(x, "receptor_serial").map_err(ctx)?)
        }
        (None, None) => {
            return Err(ctx(
                "needs exactly one of 'point' or 'receptor_serial'".into()
            ))
        }
        (Some(_), Some(_)) => {
            return Err(ctx(
                "'point' and 'receptor_serial' are mutually exclusive".into()
            ))
        }
        _ => {
            return Err(ctx(
                "'point' must be an array and 'receptor_serial' a number".into(),
            ))
        }
    };
    reject_unknown(&fields, "restraint").map_err(ctx)?;
    Ok(RawRestraint {
        ligand_serial,
        target,
        lower_angstrom,
        upper_angstrom,
        force_constant,
    })
}

// ------------------------------------------------------------------ values

#[derive(Debug)]
enum Value {
    Null,
    Bool,
    Number(f64),
    String(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

type Fields = Vec<(String, Value)>;

fn into_object(value: Value, what: &str) -> Result<Fields, String> {
    match value {
        Value::Object(fields) => Ok(fields),
        _ => Err(format!("{what} must be a JSON object")),
    }
}

fn remove(fields: &mut Fields, key: &str) -> Option<Value> {
    let at = fields.iter().position(|(k, _)| k == key)?;
    Some(fields.remove(at).1)
}

fn take(fields: &mut Fields, key: &str) -> Result<Value, String> {
    remove(fields, key).ok_or_else(|| format!("missing '{key}'"))
}

fn take_string(fields: &mut Fields, key: &str) -> Result<String, String> {
    match take(fields, key)? {
        Value::String(s) => Ok(s),
        _ => Err(format!("'{key}' must be a string")),
    }
}

fn take_number(fields: &mut Fields, key: &str) -> Result<f64, String> {
    match take(fields, key)? {
        Value::Number(x) if x.is_finite() => Ok(x),
        _ => Err(format!("'{key}' must be a finite number")),
    }
}

fn to_serial(x: f64, key: &str) -> Result<u32, String> {
    if x.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&x) {
        Ok(x as u32)
    } else {
        Err(format!("'{key}' must be a non-negative integer"))
    }
}

fn take_serial(fields: &mut Fields, key: &str) -> Result<u32, String> {
    match take(fields, key)? {
        Value::Number(x) => to_serial(x, key),
        _ => Err(format!("'{key}' must be a non-negative integer")),
    }
}

fn reject_unknown(fields: &Fields, what: &str) -> Result<(), String> {
    match fields.first() {
        Some((key, _)) => Err(format!("unknown key '{key}' in {what}")),
        None => Ok(()),
    }
}

// ------------------------------------------------------------------ parser

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    fn parse_document(mut self) -> Result<Value, String> {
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
        // JSON forbids leading zeros and bare signs that `f64::from_str` accepts.
        let digits = text.strip_prefix('-').unwrap_or(text);
        if digits.starts_with('+')
            || (digits.len() > 1 && digits.starts_with('0') && !digits.starts_with("0."))
            || digits.starts_with('.')
            || digits.ends_with('.')
        {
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

    const GOOD: &str = r#"{"schema":"fd-restraints-v1","restraints":[
        {"ligand_serial":3,"point":[1,2.5,-3e0],"lower_angstrom":0,"upper_angstrom":3.5,"force_constant":10},
        {"ligand_serial":4,"receptor_serial":12,"lower_angstrom":2.5,"upper_angstrom":3.2,"force_constant":0}]}"#;

    #[test]
    fn parses_both_target_kinds() {
        let raw = parse_restraints(GOOD).unwrap();
        assert_eq!(raw.len(), 2);
        assert_eq!(raw[0].target, RawTarget::Point(Vec3::new(1.0, 2.5, -3.0)));
        assert_eq!(raw[1].target, RawTarget::ReceptorSerial(12));
        assert_eq!(raw[1].force_constant, 0.0);
    }

    #[test]
    fn rejects_malformed_and_ambiguous_input() {
        let bad = [
            (r#"{"schema":"fd-restraints-v2","restraints":[]}"#, "schema"),
            (r#"{"schema":"fd-restraints-v1"}"#, "missing 'restraints'"),
            (
                r#"{"schema":"fd-restraints-v1","restraints":[],"x":1}"#,
                "unknown key",
            ),
            (
                r#"{"schema":"fd-restraints-v1","schema":"fd-restraints-v1","restraints":[]}"#,
                "duplicate key",
            ),
            (
                r#"{"schema":"fd-restraints-v1","restraints":[]} x"#,
                "trailing",
            ),
            (
                r#"{"schema":"fd-restraints-v1","restraints":[1e999]}"#,
                "non-finite",
            ),
            (
                r#"{"schema":"fd-restraints-v1","restraints":[{"ligand_serial":-1,"point":[0,0,0],"lower_angstrom":0,"upper_angstrom":1,"force_constant":1}]}"#,
                "ligand_serial",
            ),
            (
                r#"{"schema":"fd-restraints-v1","restraints":[{"ligand_serial":1,"lower_angstrom":0,"upper_angstrom":1,"force_constant":1}]}"#,
                "exactly one",
            ),
            (
                r#"{"schema":"fd-restraints-v1","restraints":[{"ligand_serial":1,"point":[0,0,0],"receptor_serial":2,"lower_angstrom":0,"upper_angstrom":1,"force_constant":1}]}"#,
                "mutually exclusive",
            ),
            (
                r#"{"schema":"fd-restraints-v1","restraints":[{"ligand_serial":1,"point":[0,0],"lower_angstrom":0,"upper_angstrom":1,"force_constant":1}]}"#,
                "three numbers",
            ),
            (
                r#"{"schema":"fd-restraints-v1","restraints":[{"ligand_serial":01,"point":[0,0,0],"lower_angstrom":0,"upper_angstrom":1,"force_constant":1}]}"#,
                "malformed number",
            ),
        ];
        for (text, needle) in bad {
            let err = parse_restraints(text).unwrap_err();
            assert!(err.contains(needle), "{text}: {err}");
        }
    }

    #[test]
    fn rejects_deep_nesting_and_oversized_sets() {
        let deep = format!("{}1{}", "[".repeat(40), "]".repeat(40));
        assert!(parse_restraints(&deep).unwrap_err().contains("deep"));
        let one = r#"{"ligand_serial":1,"point":[0,0,0],"lower_angstrom":0,"upper_angstrom":1,"force_constant":1}"#;
        let many = vec![one; MAX_RESTRAINTS + 1].join(",");
        let text = format!(r#"{{"schema":"fd-restraints-v1","restraints":[{many}]}}"#);
        assert!(parse_restraints(&text).unwrap_err().contains("more than"));
    }
}
