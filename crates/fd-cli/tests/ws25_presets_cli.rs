#![forbid(unsafe_code)]

use std::process::Command;

use fd_cli::capability::Backend;
use fd_cli::scientific_policy::{FieldOrigin, PolicyPreset, ResolvedScientificConfig};
use fd_core::Vec3;
use fd_scoring::SearchBox;

fn sbox() -> SearchBox {
    SearchBox::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(20.0, 20.0, 20.0)).unwrap()
}

fn builder() -> fd_cli::scientific_policy::ScientificConfigBuilder {
    ResolvedScientificConfig::builder(sbox()).backend(Backend::Cuda)
}

#[test]
fn preset_and_explicit_flags_resolve_identically() {
    use FieldOrigin::{Explicit, Preset};
    let from_flags = builder()
        .exhaustiveness(256, Explicit)
        .mc_steps(30, Explicit)
        .local_evals(128, Explicit)
        .build()
        .unwrap();
    let from_preset = PolicyPreset::ResidentWideV1
        .apply(builder(), 9, 30)
        .build()
        .unwrap();
    assert_eq!(from_flags.digest(), from_preset.digest());
    assert_eq!(from_flags.origin("mc_steps"), Some(Explicit));
    assert_eq!(from_preset.origin("mc_steps"), Some(Preset));
    let p = from_preset.provenance(Some(PolicyPreset::ResidentWideV1));
    assert_eq!(p.preset, Some("resident-wide@1"));
    assert_eq!(p.digest, from_preset.digest());
    assert_eq!(p.fields.len(), fd_cli::scientific_policy::FIELDS.len());
    assert!(p
        .to_json()
        .contains("\"mc_steps\":{\"value\":\"30\",\"origin\":\"preset\"}"));
}

#[test]
fn explicit_beats_preset_beats_default_in_any_order() {
    use FieldOrigin::Explicit;
    let explicit_first = builder()
        .exhaustiveness(64, Explicit)
        .mc_steps(10, Explicit)
        .seed(7, Explicit);
    let cfg = PolicyPreset::ResidentWideV1
        .apply(explicit_first, 20, 40)
        .build()
        .unwrap();
    assert_eq!((cfg.exhaustiveness, cfg.mc_steps, cfg.seed), (64, 10, 7));
    assert_eq!(cfg.origin("exhaustiveness"), Some(Explicit));
    assert_eq!(cfg.origin("mc_steps"), Some(Explicit));
    assert_eq!(cfg.origin("seed"), Some(Explicit));
    // Preset fills the unset field; torsions > 12 deepen chains.
    assert_eq!(cfg.local_evals, 128);
    assert_eq!(cfg.origin("local_evals"), Some(FieldOrigin::Preset));
    let deep = PolicyPreset::ResidentWideV1
        .apply(builder(), 13, 40)
        .build()
        .unwrap();
    assert_eq!(deep.mc_steps, 60);
    assert_eq!(deep.origin("seed"), Some(FieldOrigin::Default));
}

#[test]
fn preset_parse_and_compatibility_fail_closed() {
    use fd_scoring::ScoringProfileId;
    let vina = ScoringProfileId::Vina;
    assert_eq!(PolicyPreset::parse("legacy@1").unwrap().id(), "legacy@1");
    assert!(PolicyPreset::parse("legacy@2").is_err());
    let wide = PolicyPreset::ResidentWideV1;
    assert!(wide.check_compatible(Backend::Cuda, "mc", vina).is_ok());
    assert!(wide.check_compatible(Backend::Cpu, "mc", vina).is_err());
    assert!(wide.check_compatible(Backend::Cuda, "lga", vina).is_err());
    let coop = PolicyPreset::parse(fd_optim::STERIC_COOPERATIVE_V1).unwrap();
    let resolved = coop
        .apply(builder().backend(Backend::Cpu), 7, 20)
        .build()
        .unwrap();
    assert_eq!(resolved.exhaustiveness, 16);
    assert_eq!(resolved.search_strategy, fd_optim::STERIC_COOPERATIVE_V1);
    assert_eq!(resolved.origin("exhaustiveness"), Some(FieldOrigin::Preset));
    assert!(coop.check_compatible(Backend::Cpu, "mc", vina).is_ok());
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    assert!(coop.check_compatible(Backend::Cuda, "mc", vina).is_ok());
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    assert!(coop.check_compatible(Backend::Cuda, "mc", vina).is_err());
    assert!(coop.check_compatible(Backend::Cuda, "csa", vina).is_err());
    assert!(coop
        .check_compatible(Backend::Cuda, "mc", ScoringProfileId::Vinardo)
        .is_err());
    assert!(coop.check_compatible(Backend::Cpu, "csa", vina).is_err());
    assert!(coop
        .check_compatible(Backend::Cpu, "mc", ScoringProfileId::Vinardo)
        .is_err());
}

fn dock(extra: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args([
            "dock",
            "--receptor",
            "/nonexistent/r.pdbqt",
            "--ligand",
            "/nonexistent/l.pdbqt",
            "--center",
            "0,0,0",
            "--size",
            "10,10,10",
            "--out-dir",
            "/nonexistent/out",
        ])
        .args(extra)
        .output()
        .unwrap()
}

#[test]
fn cli_rejects_bad_presets_with_usage_exit_before_any_work() {
    let coop = ["--policy-preset", fd_optim::STERIC_COOPERATIVE_V1];
    assert_eq!(dock(&coop).status.code(), Some(2));
    let screen = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .arg("screen")
        .args(coop)
        .output()
        .unwrap();
    assert_eq!(screen.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&screen.stderr)
        .contains("unsupported --preset 'steric-cooperative-v1'"));
    for invalid in [
        &["--backend", "cuda", "--scoring", "vinardo"][..],
        &["--backend", "cuda", "--resident-mc"],
        &["--backend", "cuda", "--cuda-mapping", "thread"],
        &["--backend", "cuda", "--optimizer", "opt01"],
        &["--scoring", "vinardo"],
        &["--scoring", "ad4"],
        &["--search-strategy", "lga"],
        &["--exhaustiveness", "15"],
        &["--optimizer", "opt01"],
        &["--mc-steps", "8"],
        &["--init-sampler", "halton"],
        &["--precondition", "diagonal"],
        &["--rmsd-metric", "symmetry"],
        &["--refine-direct", "rescore"],
        &["--seeds", "42,43"],
        &["--num-seeds", "2"],
        &["--parquet-dir", "/nonexistent"],
        &["--device-ordinal", "0"],
        &["--resident-mc"],
    ] {
        let args = [&coop[..], &["--search-evaluation-budget", "4096"], invalid].concat();
        let out = dock(&args);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {out:?}");
    }
    let too_small = dock(&[&coop[..], &["--search-evaluation-budget", "36"]].concat());
    assert_eq!(too_small.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&too_small.stderr).contains("two exploration evaluations"));
    for (extra, needle) in [
        (
            vec!["--policy-preset", "nope@9"],
            "unsupported policy preset",
        ),
        (
            vec!["--policy-preset", "resident-wide@1"],
            "requires --backend cuda",
        ),
        (
            vec![
                "--policy-preset",
                "resident-wide@1",
                "--backend",
                "cuda",
                "--search-strategy",
                "lga",
            ],
            "requires --search-strategy mc",
        ),
        (
            vec![
                "--policy-preset",
                "legacy@1",
                "--backend",
                "cuda",
                "--resident-mc",
            ],
            "conflicts with resident MC",
        ),
    ] {
        let out = dock(&extra);
        assert_eq!(out.status.code(), Some(2), "{extra:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains(needle), "{extra:?}: {err}");
    }
}
