// Each integration target uses a different subset of these helpers.
use std::collections::BTreeMap;
use std::process::{Command, Output};

#[track_caller]
pub fn run(args: &[impl AsRef<std::ffi::OsStr>]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}

#[allow(dead_code)]
#[track_caller]
pub fn assert_success(output: &Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[allow(dead_code)]
#[track_caller]
pub fn tsv(path: std::path::PathBuf) -> Vec<BTreeMap<String, String>> {
    let text = std::fs::read_to_string(&path).unwrap();
    let mut lines = text.lines();
    let header: Vec<_> = lines
        .next()
        .unwrap()
        .split('\t')
        .map(str::to_owned)
        .collect();
    lines
        .map(|line| {
            let mut cells = line.split('\t').map(str::to_owned);
            let row: BTreeMap<_, _> = header.iter().cloned().zip(&mut cells).collect();
            assert_eq!(
                row.len(),
                header.len(),
                "missing or duplicate column: {path:?}"
            );
            assert!(cells.next().is_none(), "extra column: {path:?}");
            row
        })
        .collect()
}
