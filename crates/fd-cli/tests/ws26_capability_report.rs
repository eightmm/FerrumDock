#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::process::Command;
use std::str::FromStr;

use fd_cli::capability::{
    self, Backend, ObjectiveMode, Operation, Profile, Request, Resolved, Scope,
};

#[allow(dead_code)]
#[path = "../src/json_min.rs"]
mod json_min;
use json_min::{Parser, Value};

const OPERATIONS: [Operation; 6] = [
    Operation::Score,
    Operation::Minimize,
    Operation::Dock,
    Operation::Screen,
    Operation::Ensemble,
    Operation::ResearchApi,
];
const MODES: [ObjectiveMode; 2] = [ObjectiveMode::Direct, ObjectiveMode::Grid];
const BACKENDS: [Backend; 2] = [Backend::Cpu, Backend::Cuda];
const PROFILES: [Profile; 6] = [
    Profile::Vina,
    Profile::Vinardo,
    Profile::Ad4,
    Profile::FerrumS0,
    Profile::FerrumS1,
    Profile::FerrumS2,
];

#[test]
fn admission_rows_are_unique_and_match_every_resolver_combination() {
    let rows = capability::build_admission_rows(&OPERATIONS).collect::<Vec<_>>();
    let row_keys = keys(&rows);
    assert_eq!(row_keys.len(), rows.len(), "duplicate build admission row");
    let cuda_compiled = fd_cuda::status().implemented;

    let mut expected_build_rows = Vec::new();
    for operation in OPERATIONS {
        for mode in MODES {
            for backend in BACKENDS {
                for profile in PROFILES {
                    let request = Request {
                        operation,
                        mode,
                        backend,
                        profile,
                    };
                    let resolved = capability::resolve(request);
                    if operation == Operation::Dock && profile == Profile::FerrumS0 {
                        assert_eq!(
                            resolved.as_ref().ok().map(|r| r.scope),
                            (backend == Backend::Cuda && mode == ObjectiveMode::Direct)
                                .then_some(Scope::SingleSeedMcOpt00)
                        );
                    }
                    if operation == Operation::Dock && profile == Profile::Ad4 {
                        assert_eq!(
                            resolved.as_ref().ok().map(|r| r.scope),
                            (mode == ObjectiveMode::Grid).then_some(Scope::SingleSeedMcOpt00),
                            "{request:?}",
                        );
                    }
                    if operation == Operation::Minimize && profile == Profile::Ad4 {
                        assert_eq!(
                            resolved.is_ok(),
                            matches!(
                                (backend, mode),
                                (Backend::Cpu, ObjectiveMode::Direct)
                                    | (Backend::Cuda, ObjectiveMode::Grid)
                            ),
                            "{request:?}",
                        );
                    }
                    if profile == Profile::FerrumS2 {
                        let expected = matches!(
                            (operation, mode, backend),
                            (
                                Operation::Score | Operation::Minimize,
                                ObjectiveMode::Direct,
                                Backend::Cpu
                            )
                        )
                        .then_some(Resolved {
                            request,
                            scope: Scope::Full,
                        });
                        assert_eq!(resolved.ok(), expected, "{request:?}");
                    }
                    if backend == Backend::Cpu || cuda_compiled {
                        if let Ok(resolved) = resolved {
                            expected_build_rows.push(resolved);
                        }
                    }
                }
            }
        }
    }
    assert_eq!(keys(&expected_build_rows), row_keys);
}

#[test]
fn doctor_cpu_json_projects_build_rows_and_unprobed_states_exactly() {
    let output = Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(["doctor", "--backend", "cpu", "--json"])
        .output()
        .expect("run doctor CPU JSON");
    assert!(
        output.status.success(),
        "doctor failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("doctor stdout is UTF-8");
    let report = Parser::new(&stdout)
        .parse_document()
        .expect("doctor emits valid JSON");

    let Value::Array(actual) = field(&report, "build_operations") else {
        panic!("build_operations must remain an array of strings");
    };
    let actual = actual
        .iter()
        .map(|entry| match entry {
            Value::String(line) => line.as_str(),
            _ => panic!("build_operations entries must remain strings"),
        })
        .collect::<Vec<_>>();
    let parsed = actual
        .iter()
        .flat_map(|line| parse_build_operation(line))
        .collect::<Vec<_>>();
    let actual_keys = keys(&parsed);
    assert_eq!(
        actual_keys.len(),
        parsed.len(),
        "duplicate doctor request row"
    );
    assert_eq!(
        actual_keys,
        keys(&capability::build_admission_rows(&OPERATIONS).collect::<Vec<_>>())
    );

    // Preserve the grouped string projection and the special ensemble scope text.
    assert!(actual.contains(
        &"score-complex cpu direct — vina, vinardo, ad4, ferrum-s0, ferrum-s1, ferrum-s2"
    ));
    assert!(actual
        .contains(&"minimize cpu direct — vina, vinardo, ad4, ferrum-s0, ferrum-s1, ferrum-s2"));
    assert!(
        actual.contains(&"ensemble cpu grid — vina (grid search with declared CPU direct ranking)")
    );
    assert!(actual
        .iter()
        .any(|line| line.starts_with("research API cpu grid — ")));

    if fd_cuda::status().implemented {
        assert!(actual.contains(&"minimize cuda grid — vina, vinardo, ad4"));
    }
    assert_eq!(string(&report, "discovery"), "not_probed");
    assert_eq!(string(&report, "module_load"), "not_probed");
    assert_eq!(string(&report, "pair_smoke"), "not_run");
}

fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    let Value::Object(fields) = value else {
        panic!("doctor report must be an object");
    };
    &fields
        .iter()
        .find(|(key, _)| key == name)
        .unwrap_or_else(|| panic!("missing doctor field {name}"))
        .1
}

fn string<'a>(value: &'a Value, name: &str) -> &'a str {
    let Value::String(value) = field(value, name) else {
        panic!("doctor field {name} must remain a string");
    };
    value
}

fn parse_build_operation(line: &str) -> Vec<Resolved> {
    let (description, scope) = line
        .strip_suffix(" (grid search with declared CPU direct ranking)")
        .map_or((line, Scope::Full), |body| (body, Scope::HostDirectRanking));
    let (description, scope) = description
        .strip_suffix(" (single-seed host MC with opt00)")
        .map_or((description, scope), |body| {
            (body, Scope::SingleSeedMcOpt00)
        });
    let (identity, profiles) = description
        .split_once(" — ")
        .expect("build operation contains separator");
    let (identity, mode) = identity.rsplit_once(' ').expect("operation has mode");
    let (operation, backend) = identity.rsplit_once(' ').expect("operation has backend");
    let operation = Operation::from_str(operation).expect("known operation label");
    let backend = Backend::from_str(backend).expect("known backend label");
    let mode = ObjectiveMode::from_str(mode).expect("known objective label");
    profiles
        .split(", ")
        .map(|profile| Resolved {
            request: Request {
                operation,
                mode,
                backend,
                profile: Profile::from_str(profile).expect("known profile label"),
            },
            scope,
        })
        .collect()
}

fn keys(rows: &[Resolved]) -> BTreeSet<(String, String, String, String, Scope)> {
    rows.iter()
        .map(|row| {
            (
                row.request.operation.label().to_owned(),
                row.request.mode.label().to_owned(),
                row.request.backend.label().to_owned(),
                row.request.profile.label().to_owned(),
                row.scope,
            )
        })
        .collect()
}
