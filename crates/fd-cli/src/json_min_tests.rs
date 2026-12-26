// Keep these tests in the CLI binary only. Integration tests include the reader by path.
use crate::json_min::{read_bounded_bytes, Parser, Value};
use crate::scratch::Scratch;

#[test]
fn document_policies_preserve_depth_escapes_and_exact_seeds() {
    let nested = "[[[[[[[1]]]]]]]";
    for input in [nested, r#""\u0061""#] {
        assert!(Parser::new(input).parse_document().is_err());
        assert!(Parser::screen(input).parse_document().is_ok());
    }
    let seed = "9007199254740993";
    assert!(matches!(
        Parser::screen(seed).parse_document(),
        Ok(Value::Uint(9007199254740993))
    ));
    assert!(matches!(
        Parser::new(seed).parse_document(),
        Ok(Value::Number(_))
    ));
}

#[test]
fn bounded_reads_reject_oversized_and_endless_files() {
    let scratch = Scratch::new("fd-json-min");
    let path = scratch.0.join("big.json");
    std::fs::write(&path, [b' '; 11]).unwrap();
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
        "01", "-01", "1.", ".5", "1.e2", "-", "+1", "1e", "1e+", "1e1.5", "--1", "1-", "00", "-.5",
    ] {
        assert!(num(text).is_err(), "{text} must be rejected");
    }
}
