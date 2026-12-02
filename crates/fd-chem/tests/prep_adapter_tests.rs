//! External preparation adapter: cache-key derivation, subprocess execution
//! with mock `/bin/sh` adapters and rejection of bad output. Mock adapters are
//! written to `std::env::temp_dir()` and removed on drop. The runner executes
//! `/bin/sh <script> <payload dir> <input file> <output dir>`, so no
//! executable bit is needed.

#![forbid(unsafe_code)]
#![cfg(unix)]

use fd_chem::gateway::{InputFormat, UnsupportedFormat};
use fd_chem::prep_adapter::{
    ExternalPrepAdapter, PrepAdapterConfig, PrepAdapterError, PrepRequest,
};
use fd_chem::{sha256_hex, ManifestErrorKind, MoleculeRole, PrepareError};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Removes its directory on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fd-prep-test-{label}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const INPUT: &[u8] = b"1\nethanol-like\nC 0.0 0.0 0.0\n";

fn fixture_file(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name);
    fs::read_to_string(&path).unwrap()
}

/// Payload directory with the synthetic rigid ligand and the expected input.
fn payload() -> TempDir {
    let dir = TempDir::new("payload");
    for name in ["rigid_ligand.fdmol", "rigid_ligand.pdbqt"] {
        fs::write(dir.path().join(name), fixture_file(name)).unwrap();
    }
    fs::write(dir.path().join("expected_input"), INPUT).unwrap();
    dir
}

const COPY_VALID: &str = r#"
cmp -s "$2" "$1/expected_input" || exit 7
cp "$1/rigid_ligand.fdmol" "$3/molecule.fdmol"
cp "$1/rigid_ligand.pdbqt" "$3/rigid_ligand.pdbqt"
"#;

struct Fixture {
    adapter: ExternalPrepAdapter,
    _script: TempDir,
    payload: TempDir,
}

fn config(script: &Path, payload: &Path) -> PrepAdapterConfig {
    PrepAdapterConfig {
        executable: PathBuf::from("/bin/sh"),
        args: vec![script.display().to_string(), payload.display().to_string()],
        adapter_version: "mock-1".to_owned(),
        binary_sha256: None,
        timeout: Duration::from_secs(30),
        working_dir: None,
    }
}

fn with_script(body: &str) -> Fixture {
    let script_dir = TempDir::new("script");
    let script = script_dir.path().join("adapter.sh");
    fs::write(&script, body).unwrap();
    let payload = payload();
    let adapter = ExternalPrepAdapter::new(config(&script, payload.path())).unwrap();
    Fixture {
        adapter,
        _script: script_dir,
        payload,
    }
}

fn request(role: MoleculeRole) -> PrepRequest {
    PrepRequest {
        input: INPUT.to_vec(),
        input_format: InputFormat::Xyz,
        role,
        policy_flags: BTreeMap::from([("ph".to_owned(), "7.4".to_owned())]),
        expected_heavy_atom_elements: None,
    }
}

fn run_error(fixture: &Fixture, request: &PrepRequest) -> PrepAdapterError {
    fixture
        .adapter
        .run(request)
        .expect_err("adapter output must be rejected")
}

#[test]
fn successful_run_returns_validated_molecule_and_provenance() {
    let fixture = with_script(COPY_VALID);
    let request = request(MoleculeRole::Ligand);
    let result = fixture.adapter.run(&request).unwrap();
    assert_eq!(result.molecule.atoms.len(), 13);
    assert_eq!(result.molecule.provenance.role, MoleculeRole::Ligand);
    assert_eq!(result.manifest_text, fixture_file("rigid_ligand.fdmol"));
    assert_eq!(result.pdbqt_text, fixture_file("rigid_ligand.pdbqt"));
    let provenance = &result.provenance;
    assert_eq!(
        provenance.cache_key,
        fixture.adapter.cache_key(&request).unwrap()
    );
    assert_eq!(provenance.input_sha256, sha256_hex(INPUT));
    assert_eq!(provenance.executable, "/bin/sh");
    assert_eq!(provenance.adapter_version, "mock-1");
    assert_eq!(provenance.args.len(), 2);
    assert_eq!(provenance.policy_flags, request.policy_flags);
    assert_eq!(
        provenance.manifest_sha256,
        sha256_hex(result.manifest_text.as_bytes())
    );
    assert_eq!(
        provenance.pdbqt_sha256,
        sha256_hex(result.pdbqt_text.as_bytes())
    );
    // Same inputs, same key, even across fresh adapters and runs.
    let again = fixture.adapter.run(&request).unwrap();
    assert_eq!(again.provenance.cache_key, provenance.cache_key);
}

#[test]
fn heavy_atom_expectation_accepts_matching_and_rejects_mismatch() {
    let fixture = with_script(COPY_VALID);
    let heavy = ["C", "C", "O", "N", "S", "C", "Cl"]
        .map(str::to_owned)
        .to_vec();
    let mut request = request(MoleculeRole::Ligand);
    request.expected_heavy_atom_elements = Some(heavy.clone());
    assert!(fixture.adapter.run(&request).is_ok());

    let mut swapped = heavy.clone();
    swapped.swap(1, 2);
    request.expected_heavy_atom_elements = Some(swapped);
    assert!(matches!(
        run_error(&fixture, &request),
        PrepAdapterError::AtomMappingMismatch {
            heavy_index: 1,
            expected: Some(expected),
            found: Some(found),
        } if expected == "O" && found == "C"
    ));
    request.expected_heavy_atom_elements = Some(heavy[..6].to_vec());
    assert!(matches!(
        run_error(&fixture, &request),
        PrepAdapterError::AtomMappingMismatch {
            heavy_index: 6,
            expected: None,
            found: Some(found),
        } if found == "Cl"
    ));
}

#[test]
fn cache_key_is_deterministic_and_covers_every_input() {
    let fixture = with_script(COPY_VALID);
    let base = request(MoleculeRole::Ligand);
    let key =
        |adapter: &ExternalPrepAdapter, request: &PrepRequest| adapter.cache_key(request).unwrap();
    let reference = key(&fixture.adapter, &base);
    assert_eq!(reference.as_str().len(), 64);
    assert!(reference.as_str().bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(reference, key(&fixture.adapter, &base.clone()));

    // Request-side fields.
    let mut changed = Vec::new();
    let mut other = base.clone();
    other.input.push(b'\n');
    changed.push(("input bytes", other));
    let mut other = base.clone();
    other.input_format = InputFormat::SdfV2000;
    changed.push(("input format", other));
    let mut other = base.clone();
    other.role = MoleculeRole::Receptor;
    changed.push(("role", other));
    let mut other = base.clone();
    other.policy_flags.insert("ph".to_owned(), "7.0".to_owned());
    changed.push(("policy flag value", other));
    let mut other = base.clone();
    other
        .policy_flags
        .insert("altloc".to_owned(), "A".to_owned());
    changed.push(("policy flag added", other));
    let mut other = base.clone();
    other.expected_heavy_atom_elements = Some(vec!["C".to_owned()]);
    changed.push(("heavy-atom expectation", other));
    let mut keys = vec![reference.clone()];
    for (name, request) in &changed {
        let changed_key = key(&fixture.adapter, request);
        assert!(!keys.contains(&changed_key), "{name} must change the key");
        keys.push(changed_key);
    }

    // Adapter-side fields.
    let script = fixture._script.path().join("adapter.sh");
    let adapter_with = |edit: &dyn Fn(&mut PrepAdapterConfig)| {
        let mut config = config(&script, fixture.payload.path());
        edit(&mut config);
        ExternalPrepAdapter::new(config).unwrap()
    };
    for (name, adapter) in [
        (
            "version",
            adapter_with(&|c| c.adapter_version = "mock-2".to_owned()),
        ),
        ("args", adapter_with(&|c| c.args.push("--fast".to_owned()))),
        (
            "executable",
            adapter_with(&|c| c.executable = PathBuf::from("/usr/bin/env")),
        ),
        (
            "binary pin",
            adapter_with(&|c| c.binary_sha256 = Some("a".repeat(64))),
        ),
    ] {
        let changed_key = key(&adapter, &base);
        assert!(!keys.contains(&changed_key), "{name} must change the key");
        keys.push(changed_key);
    }

    // Argument boundaries are unambiguous: ["ab"] != ["a", "b"].
    let joined = adapter_with(&|c| c.args = vec!["ab".to_owned()]);
    let split = adapter_with(&|c| c.args = vec!["a".to_owned(), "b".to_owned()]);
    assert_ne!(key(&joined, &base), key(&split, &base));

    // Timeout and working directory bound execution, not output content.
    let work = TempDir::new("work");
    let bounded = adapter_with(&|c| {
        c.timeout = Duration::from_secs(1);
        c.working_dir = Some(work.path().to_path_buf());
    });
    assert_eq!(key(&bounded, &base), reference);
}

#[test]
fn missing_executable_is_an_explicit_error() {
    let payload = payload();
    let mut config = config(Path::new("unused"), payload.path());
    config.executable = PathBuf::from("/nonexistent/fd-prep-adapter");
    let adapter = ExternalPrepAdapter::new(config).unwrap();
    assert!(matches!(
        adapter.run(&request(MoleculeRole::Ligand)),
        Err(PrepAdapterError::ExecutableNotFound(path))
            if path == Path::new("/nonexistent/fd-prep-adapter")
    ));
}

#[test]
fn non_zero_exit_reports_code_and_stderr() {
    let fixture = with_script("echo 'cannot protonate' >&2\nexit 3\n");
    match run_error(&fixture, &request(MoleculeRole::Ligand)) {
        PrepAdapterError::NonZeroExit { code, stderr } => {
            assert_eq!(code, Some(3));
            assert_eq!(stderr, "cannot protonate");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    // Death by signal has no exit code and is still a failure.
    let fixture = with_script("kill -9 $$\n");
    assert!(matches!(
        run_error(&fixture, &request(MoleculeRole::Ligand)),
        PrepAdapterError::NonZeroExit { code: None, .. }
    ));
    // A partial output from a failed run is never used.
    let fixture = with_script(&format!("{COPY_VALID}\nexit 1\n"));
    assert!(matches!(
        run_error(&fixture, &request(MoleculeRole::Ligand)),
        PrepAdapterError::NonZeroExit { code: Some(1), .. }
    ));
}

#[test]
fn timeout_kills_the_adapter() {
    let payload = payload();
    let script_dir = TempDir::new("script");
    let script = script_dir.path().join("adapter.sh");
    fs::write(&script, "echo started >&2\nexec sleep 30\n").unwrap();
    let mut config = config(&script, payload.path());
    config.timeout = Duration::from_millis(300);
    let adapter = ExternalPrepAdapter::new(config).unwrap();
    let started = std::time::Instant::now();
    match adapter.run(&request(MoleculeRole::Ligand)) {
        Err(PrepAdapterError::Timeout { limit, stderr }) => {
            assert_eq!(limit, Duration::from_millis(300));
            assert_eq!(stderr, "started");
        }
        other => panic!("expected timeout, got {other:?}"),
    }
    assert!(started.elapsed() < Duration::from_secs(20));
}

#[test]
fn background_grandchild_holding_stdio_cannot_stall_exit_or_timeout() {
    let payload = payload();
    let script_dir = TempDir::new("grandchild");
    let script = script_dir.path().join("adapter.sh");
    // The background `sleep` inherits stdout/stderr and outlives the adapter.
    fs::write(&script, "sleep 8 &\necho failing >&2\nexit 3\n").unwrap();
    let adapter = ExternalPrepAdapter::new(config(&script, payload.path())).unwrap();
    let started = std::time::Instant::now();
    match adapter.run(&request(MoleculeRole::Ligand)) {
        Err(PrepAdapterError::NonZeroExit { code, stderr }) => {
            assert_eq!(code, Some(3));
            assert_eq!(stderr, "failing");
        }
        other => panic!("expected non-zero exit, got {other:?}"),
    }
    assert!(started.elapsed() < Duration::from_secs(4));

    fs::write(&script, "sleep 8 &\necho slow >&2\nsleep 30\n").unwrap();
    let mut slow = config(&script, payload.path());
    slow.timeout = Duration::from_millis(300);
    let started = std::time::Instant::now();
    match ExternalPrepAdapter::new(slow)
        .unwrap()
        .run(&request(MoleculeRole::Ligand))
    {
        Err(PrepAdapterError::Timeout { stderr, .. }) => assert_eq!(stderr, "slow"),
        other => panic!("expected timeout, got {other:?}"),
    }
    assert!(started.elapsed() < Duration::from_secs(4));
}

#[test]
fn flooding_stdout_is_killed_instead_of_buffered() {
    let payload = payload();
    let script_dir = TempDir::new("flood");
    let script = script_dir.path().join("adapter.sh");
    fs::write(&script, "yes | head -c 20000000\nsleep 30\n").unwrap();
    let adapter = ExternalPrepAdapter::new(config(&script, payload.path())).unwrap();
    let started = std::time::Instant::now();
    assert!(matches!(
        adapter.run(&request(MoleculeRole::Ligand)),
        Err(PrepAdapterError::OutputTooLarge { .. })
    ));
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[test]
fn invalid_fdmol_output_is_rejected() {
    let missing = with_script("exit 0\n");
    assert!(matches!(
        run_error(&missing, &request(MoleculeRole::Ligand)),
        PrepAdapterError::MissingOutput("molecule.fdmol")
    ));

    let wrong_schema = with_script("printf 'schema_version fdmol-v2\\n' > \"$3/molecule.fdmol\"\n");
    assert!(matches!(
        run_error(&wrong_schema, &request(MoleculeRole::Ligand)),
        PrepAdapterError::InvalidPreparedOutput(PrepareError::Manifest(error))
            if error.kind == ManifestErrorKind::InvalidValue {
                key: "schema_version",
                value: "fdmol-v2".to_owned(),
            }
    ));

    let garbage = with_script("printf 'not a manifest\\n' > \"$3/molecule.fdmol\"\n");
    assert!(matches!(
        run_error(&garbage, &request(MoleculeRole::Ligand)),
        PrepAdapterError::InvalidPreparedOutput(PrepareError::Manifest(_))
    ));

    let no_pdbqt =
        with_script("grep -v '^pdbqt ' \"$1/rigid_ligand.fdmol\" > \"$3/molecule.fdmol\"\n");
    assert!(matches!(
        run_error(&no_pdbqt, &request(MoleculeRole::Ligand)),
        PrepAdapterError::InvalidPreparedOutput(PrepareError::MissingPdbqtPath)
    ));

    let missing_pdbqt = with_script("cp \"$1/rigid_ligand.fdmol\" \"$3/molecule.fdmol\"\n");
    assert!(matches!(
        run_error(&missing_pdbqt, &request(MoleculeRole::Ligand)),
        PrepAdapterError::MissingOutput("pdbqt named by manifest")
    ));
}

#[test]
fn corrupted_or_reordered_atom_mappings_are_rejected() {
    let ligand = request(MoleculeRole::Ligand);

    // PDBQT edited after hashing: the declared input_sha256 no longer matches.
    let tampered = with_script(
        "cp \"$1/rigid_ligand.fdmol\" \"$3/molecule.fdmol\"\n\
         sed 's/2.110/2.111/' \"$1/rigid_ligand.pdbqt\" > \"$3/rigid_ligand.pdbqt\"\n",
    );
    assert!(matches!(
        run_error(&tampered, &ligand),
        PrepAdapterError::InvalidPreparedOutput(PrepareError::HashMismatch { .. })
    ));

    // A bond that names an atom serial the PDBQT does not contain.
    let dangling = with_script(
        "sed 's/^bond 10 12 /bond 10 999 /' \"$1/rigid_ligand.fdmol\" > \"$3/molecule.fdmol\"\n\
         cp \"$1/rigid_ligand.pdbqt\" \"$3/rigid_ligand.pdbqt\"\n",
    );
    assert!(matches!(
        run_error(&dangling, &ligand),
        PrepAdapterError::InvalidPreparedOutput(_)
    ));

    // Atoms 12 and 15 swapped and the hash repaired: structurally valid, but
    // the atom order no longer follows the source serials.
    let reordered = with_script(COPY_VALID);
    let pdbqt = fixture_file("rigid_ligand.pdbqt");
    let mut lines: Vec<&str> = pdbqt.lines().collect();
    let first = lines
        .iter()
        .position(|l| l.starts_with("ATOM     12"))
        .unwrap();
    lines.swap(first, first + 1);
    let swapped = format!("{}\n", lines.join("\n"));
    let manifest = fixture_file("rigid_ligand.fdmol").replace(
        "f82c7e19f1aa3002e2dc4d0bae47849540f167ea3f5044c356e323cf2e2a6691",
        &sha256_hex(swapped.as_bytes()),
    );
    fs::write(reordered.payload.path().join("rigid_ligand.pdbqt"), swapped).unwrap();
    fs::write(
        reordered.payload.path().join("rigid_ligand.fdmol"),
        manifest,
    )
    .unwrap();
    assert!(matches!(
        run_error(&reordered, &ligand),
        PrepAdapterError::AtomsReordered {
            index: 2,
            serial: 12,
            previous: 15,
        }
    ));
}

#[test]
fn role_and_output_path_are_enforced() {
    let fixture_ok = with_script(COPY_VALID);
    assert!(matches!(
        run_error(&fixture_ok, &request(MoleculeRole::Receptor)),
        PrepAdapterError::RoleMismatch {
            requested: MoleculeRole::Receptor,
            declared: MoleculeRole::Ligand,
        }
    ));

    for escaping in ["../rigid_ligand.pdbqt", "/etc/passwd", "sub/../x.pdbqt"] {
        let script = format!(
            "sed 's#^pdbqt .*#pdbqt {escaping}#' \"$1/rigid_ligand.fdmol\" > \"$3/molecule.fdmol\"\n"
        );
        let fixture = with_script(&script);
        assert!(
            matches!(
                run_error(&fixture, &request(MoleculeRole::Ligand)),
                PrepAdapterError::UnsafeOutputPath(path) if path == escaping
            ),
            "{escaping}"
        );
    }

    // A symbolic link may not point outside the output directory.
    let linked = with_script(
        "sed 's#^pdbqt .*#pdbqt link.pdbqt#' \"$1/rigid_ligand.fdmol\" > \"$3/molecule.fdmol\"\n\
         ln -s \"$1/rigid_ligand.pdbqt\" \"$3/link.pdbqt\"\n",
    );
    assert!(matches!(
        run_error(&linked, &request(MoleculeRole::Ligand)),
        PrepAdapterError::UnsafeOutputPath(path) if path == "link.pdbqt"
    ));

    // Even a link that stays inside the output directory is rejected.
    let inner = with_script(
        "cp \"$1/rigid_ligand.pdbqt\" \"$3/real.pdbqt\"\n\
         ln -s real.pdbqt \"$3/link.pdbqt\"\n\
         sed 's#^pdbqt .*#pdbqt link.pdbqt#' \"$1/rigid_ligand.fdmol\" > \"$3/molecule.fdmol\"\n",
    );
    assert!(matches!(
        run_error(&inner, &request(MoleculeRole::Ligand)),
        PrepAdapterError::UnsafeOutputPath(path) if path == "link.pdbqt"
    ));

    // A symlinked manifest is rejected, not followed.
    let manifest_link = with_script(
        "cp \"$1/rigid_ligand.pdbqt\" \"$3/rigid_ligand.pdbqt\"\n\
         ln -s \"$1/rigid_ligand.fdmol\" \"$3/molecule.fdmol\"\n",
    );
    assert!(matches!(
        run_error(&manifest_link, &request(MoleculeRole::Ligand)),
        PrepAdapterError::UnsafeOutputPath(path) if path == "molecule.fdmol"
    ));
}

#[test]
fn scratch_files_are_private_to_the_current_user() {
    let fixture = with_script(
        "stat -c '%a' \"$2\" \"$(dirname \"$2\")\" \"$3\" > \"$1/modes\"\n\
         exit 9\n",
    );
    let _ = run_error(&fixture, &request(MoleculeRole::Ligand));
    let modes = fs::read_to_string(fixture.payload.path().join("modes")).unwrap();
    assert_eq!(
        modes.split_whitespace().collect::<Vec<_>>(),
        ["600", "700", "700"]
    );
}

#[test]
fn config_and_request_are_validated_before_running() {
    let payload = payload();
    let base = config(Path::new("adapter.sh"), payload.path());
    let invalid = |edit: &dyn Fn(&mut PrepAdapterConfig)| {
        let mut config = base.clone();
        edit(&mut config);
        ExternalPrepAdapter::new(config).expect_err("config must be rejected")
    };
    assert!(matches!(
        invalid(&|c| c.executable = PathBuf::new()),
        PrepAdapterError::InvalidConfig(_)
    ));
    assert!(matches!(
        invalid(&|c| c.timeout = Duration::ZERO),
        PrepAdapterError::InvalidConfig(_)
    ));
    assert!(matches!(
        invalid(&|c| c.timeout = Duration::from_secs(7 * 60 * 60)),
        PrepAdapterError::InvalidConfig(_)
    ));
    assert!(matches!(
        invalid(&|c| c.adapter_version = "  ".to_owned()),
        PrepAdapterError::InvalidConfig(_)
    ));
    assert!(matches!(
        invalid(&|c| c.args.push("a\0b".to_owned())),
        PrepAdapterError::InvalidConfig(_)
    ));
    assert!(matches!(
        invalid(&|c| c.binary_sha256 = Some("ABC".to_owned())),
        PrepAdapterError::InvalidConfig(_)
    ));
    assert!(matches!(
        invalid(&|c| c.working_dir = Some(PathBuf::from("/nonexistent/fd-work"))),
        PrepAdapterError::WorkingDirUnavailable(_)
    ));

    let adapter = ExternalPrepAdapter::new(base).unwrap();
    let mut bad = request(MoleculeRole::Ligand);
    bad.input_format = InputFormat::Unsupported(UnsupportedFormat::InChI);
    assert!(matches!(
        adapter.cache_key(&bad),
        Err(PrepAdapterError::UnsupportedInputFormat(_))
    ));
    bad = request(MoleculeRole::Ligand);
    bad.input.clear();
    assert!(matches!(
        adapter.run(&bad),
        Err(PrepAdapterError::InvalidRequest(_))
    ));
    bad = request(MoleculeRole::Ligand);
    bad.policy_flags.insert(" ".to_owned(), "x".to_owned());
    assert!(matches!(
        adapter.run(&bad),
        Err(PrepAdapterError::InvalidRequest(_))
    ));
}

#[test]
fn working_directory_is_honored() {
    let work = TempDir::new("cwd");
    let payload = payload();
    let script_dir = TempDir::new("script");
    let script = script_dir.path().join("adapter.sh");
    // Exit 5 unless the process starts inside the configured directory.
    fs::write(
        &script,
        format!(
            "[ \"$(pwd -P)\" = \"$(cd \"{}\" && pwd -P)\" ] || exit 5\n{COPY_VALID}",
            work.path().display()
        ),
    )
    .unwrap();
    let mut config = config(&script, payload.path());
    config.working_dir = Some(work.path().to_path_buf());
    let inside = ExternalPrepAdapter::new(config.clone()).unwrap();
    assert!(inside.run(&request(MoleculeRole::Ligand)).is_ok());
    // Without it the child starts in the scratch directory, so the check fails.
    config.working_dir = None;
    let elsewhere = ExternalPrepAdapter::new(config).unwrap();
    assert!(matches!(
        elsewhere.run(&request(MoleculeRole::Ligand)),
        Err(PrepAdapterError::NonZeroExit { code: Some(5), .. })
    ));
}

#[test]
fn fifo_outputs_fail_immediately_without_blocking() {
    let fifo_manifest = with_script("mkfifo \"$3/molecule.fdmol\"\n");
    let started = std::time::Instant::now();
    assert!(matches!(
        run_error(&fifo_manifest, &request(MoleculeRole::Ligand)),
        PrepAdapterError::UnsafeOutputPath(path) if path == "molecule.fdmol"
    ));
    let fifo_pdbqt = with_script(
        "sed 's#^pdbqt .*#pdbqt pipe.pdbqt#' \"$1/rigid_ligand.fdmol\" > \"$3/molecule.fdmol\"\n\
         mkfifo \"$3/pipe.pdbqt\"\n",
    );
    assert!(matches!(
        run_error(&fifo_pdbqt, &request(MoleculeRole::Ligand)),
        PrepAdapterError::UnsafeOutputPath(path) if path == "pipe.pdbqt"
    ));
    assert!(started.elapsed() < Duration::from_secs(20));
}

#[test]
fn symlinked_intermediate_directory_is_rejected() {
    let fixture = with_script(
        "mkdir \"$3/real\"\n\
         cp \"$1/rigid_ligand.pdbqt\" \"$3/real/m.pdbqt\"\n\
         ln -s real \"$3/sub\"\n\
         sed 's#^pdbqt .*#pdbqt sub/m.pdbqt#' \"$1/rigid_ligand.fdmol\" > \"$3/molecule.fdmol\"\n",
    );
    assert!(matches!(
        run_error(&fixture, &request(MoleculeRole::Ligand)),
        PrepAdapterError::UnsafeOutputPath(path) if path == "sub/m.pdbqt"
    ));
}

#[test]
fn large_stderr_is_drained_and_bounded() {
    let fixture = with_script(
        "head -c 3000000 /dev/zero | tr '\\0' 'e' >&2\n\
         head -c 3000000 /dev/zero | tr '\\0' 'o'\n\
         exit 7\n",
    );
    match run_error(&fixture, &request(MoleculeRole::Ligand)) {
        PrepAdapterError::NonZeroExit { code, stderr } => {
            assert_eq!(code, Some(7));
            assert_eq!(stderr.len(), 4096);
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn fast_exit_stderr_flood_is_rejected_after_clean_exit() {
    let fixture = with_script("head -c 5000000 /dev/zero | tr '\\0' 'e' >&2\nexit 0\n");
    match run_error(&fixture, &request(MoleculeRole::Ligand)) {
        PrepAdapterError::OutputTooLarge { file, bytes, limit } => {
            assert_eq!(file, "stderr");
            assert_eq!(limit, 4 * 1024 * 1024);
            assert!(bytes > limit);
        }
        other => panic!("unexpected {other:?}"),
    }
}
