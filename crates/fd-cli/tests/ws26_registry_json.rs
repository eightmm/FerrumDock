//! `status --json` is a static machine-readable registry and never probes CUDA.

use std::process::Command;

fn status(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .arg("status")
        .args(args)
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn status_json_is_single_line_deterministic_and_unprobed() {
    let first = status(&["--json"]);
    assert_eq!(first, status(&["--json"]));
    assert_eq!(first.lines().count(), 1);
    for needle in [
        "\"schema\":\"ferrumdock-capability-registry-v1\"",
        "\"cuda_hardware_probed\":false",
        "\"build_support\":",
        "\"live_evidence\":\"cpu-ci-reference\"",
        "\"release_status\":\"supported-preview\"",
        "\"operation\":\"research API\"",
    ] {
        assert!(first.contains(needle), "missing {needle}");
    }
    assert!(!first.contains("\"cuda_hardware_probed\":true"));
}

#[test]
fn plain_status_is_unchanged_and_rejects_unknown_flags() {
    assert!(status(&[]).contains("CUDA hardware probed by status: false"));
    let out = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(["status", "--bogus"])
        .output()
        .unwrap();
    assert!(!out.status.success());
}
