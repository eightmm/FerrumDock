//! `ferrumdock rescore`: send the retained poses of a completed `dock` run to
//! an external `fd-rescore-batch-v1` adapter. The external score is stored
//! beside, never added to, the empirical Vina/Vinardo reported score, and the
//! ranking by external score is labelled as such.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use fd_chem::{parse_atom_record, sha256_hex};
use fd_core::Vec3;
use fd_scoring::rescore::{
    ExternalRescorer, RescoreError, RescorePose, RescoreRequest, ScoreDirection,
};

use crate::inspect_input::read_bounded;
use crate::manifest::{json_escape, RUN_MANIFEST_SCHEMA};
use crate::screen::{parse_json, Json};

type CliResult = Result<(), (u8, String)>;

/// Run artifacts are small text files; this bounds a corrupt or hostile directory.
const MAX_RUN_FILE_BYTES: u64 = 256 * 1024 * 1024;

fn usage_err(message: impl Into<String>) -> (u8, String) {
    (2, message.into())
}

fn exec_err(message: impl Into<String>) -> (u8, String) {
    (1, message.into())
}

struct Args {
    run_dir: PathBuf,
    adapter_exe: String,
    model_name: String,
    out_json: PathBuf,
    adapter_args: Vec<String>,
}

fn parse_args(args: &[String]) -> Result<Args, (u8, String)> {
    let mut single = BTreeMap::<String, String>::new();
    let mut adapter_args = Vec::new();
    let mut items = args.iter();
    while let Some(key) = items.next() {
        if !matches!(
            key.as_str(),
            "--run-dir" | "--adapter-exe" | "--model-name" | "--out-json" | "--adapter-arg"
        ) {
            return Err(usage_err(format!("unknown option '{key}'; use --help")));
        }
        // Adapter arguments may legitimately start with `--`.
        let value = items
            .next()
            .filter(|value| key == "--adapter-arg" || !value.starts_with("--"))
            .ok_or_else(|| usage_err(format!("missing value for '{key}'")))?;
        if key == "--adapter-arg" {
            adapter_args.push(value.clone());
        } else if single.insert(key.clone(), value.clone()).is_some() {
            return Err(usage_err(format!("duplicate option '{key}'")));
        }
    }
    let required = |key: &str| {
        single
            .get(key)
            .cloned()
            .ok_or_else(|| usage_err(format!("rescore requires {key}")))
    };
    Ok(Args {
        run_dir: PathBuf::from(required("--run-dir")?),
        adapter_exe: required("--adapter-exe")?,
        model_name: required("--model-name")?,
        out_json: PathBuf::from(required("--out-json")?),
        adapter_args,
    })
}

/// Reads a regular, non-symlink run file with a hard size bound.
fn read_run_bytes(dir: &Path, name: &str) -> Result<Vec<u8>, (u8, String)> {
    let path = dir.join(name);
    let label = path.display().to_string();
    let meta = fs::symlink_metadata(&path)
        .map_err(|error| exec_err(format!("cannot read {label}: {error}")))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(usage_err(format!(
            "{label}: not a regular file (symbolic links, FIFOs and sockets are refused)"
        )));
    }
    // `O_NOFOLLOW | O_NONBLOCK`: a path swapped for a symlink or FIFO after the
    // stat above fails or is rejected below instead of being followed or blocking.
    let file =
        open_nofollow(&path).map_err(|error| exec_err(format!("cannot read {label}: {error}")))?;
    if !file.metadata().is_ok_and(|opened| opened.is_file()) {
        return Err(usage_err(format!("{label}: not a regular file")));
    }
    read_bounded(file, MAX_RUN_FILE_BYTES as usize, &label)
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const O_NOFOLLOW: i32 = 0x8000;
#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "aarch64", target_arch = "arm"))
))]
const O_NOFOLLOW: i32 = 0x20000;
#[cfg(target_os = "linux")]
const O_NONBLOCK: i32 = 0x800;

fn open_nofollow(path: &Path) -> std::io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(O_NOFOLLOW | O_NONBLOCK);
    }
    options.open(path)
}

fn utf8(bytes: Vec<u8>, name: &str) -> Result<String, (u8, String)> {
    String::from_utf8(bytes).map_err(|_| usage_err(format!("{name} is not valid UTF-8")))
}

/// Reads `name` and checks it against the SHA-256 and byte count that the
/// completed run's manifest recorded for it.
fn read_verified_artifact(dir: &Path, manifest: &Json, name: &str) -> Result<String, (u8, String)> {
    let entries = match manifest.get("artifacts") {
        Some(Json::Arr(entries)) => entries,
        _ => return Err(usage_err("manifest.json has no artifacts table")),
    };
    let mut matching = entries
        .iter()
        .filter(|entry| entry.get("name").and_then(Json::as_str) == Some(name));
    let entry = matching
        .next()
        .ok_or_else(|| usage_err(format!("manifest.json lists no artifact '{name}'")))?;
    if matching.next().is_some() {
        return Err(usage_err(format!(
            "manifest.json lists artifact '{name}' more than once"
        )));
    }
    let want_sha = entry
        .get("sha256")
        .and_then(Json::as_str)
        .ok_or_else(|| usage_err(format!("artifact '{name}' has no sha256")))?;
    let want_bytes = entry
        .get("bytes")
        .and_then(Json::as_u64)
        .ok_or_else(|| usage_err(format!("artifact '{name}' has no byte count")))?;
    let bytes = read_run_bytes(dir, name)?;
    if bytes.len() as u64 != want_bytes || sha256_hex(&bytes) != want_sha {
        return Err(usage_err(format!(
            "{name} does not match manifest.json (bytes or sha256 differ); the run directory is stale or tampered"
        )));
    }
    utf8(bytes, name)
}

struct RetainedPose {
    rank: u64,
    pose: RescorePose,
}

fn load_scores(text: &str) -> Result<BTreeMap<u64, f64>, (u8, String)> {
    let mut lines = text.lines();
    let header: Vec<&str> = lines
        .next()
        .ok_or_else(|| usage_err("scores.tsv is empty"))?
        .split('\t')
        .collect();
    let column = |name: &str| {
        header
            .iter()
            .position(|found| *found == name)
            .ok_or_else(|| usage_err(format!("scores.tsv has no '{name}' column")))
    };
    let (rank_col, score_col) = (column("rank")?, column("reported_score")?);
    let mut scores = BTreeMap::new();
    for (index, line) in lines
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
    {
        let fields: Vec<&str> = line.split('\t').collect();
        let parse = |col: usize, what: &str| {
            fields
                .get(col)
                .ok_or_else(|| usage_err(format!("scores.tsv row {}: missing {what}", index + 2)))
        };
        let rank: u64 = parse(rank_col, "rank")?
            .parse()
            .map_err(|_| usage_err(format!("scores.tsv row {}: invalid rank", index + 2)))?;
        let score: f64 = parse(score_col, "reported_score")?
            .parse()
            .ok()
            .filter(|score: &f64| score.is_finite())
            .ok_or_else(|| {
                usage_err(format!(
                    "scores.tsv row {}: non-finite reported_score",
                    index + 2
                ))
            })?;
        if scores.insert(rank, score).is_some() {
            return Err(usage_err(format!("scores.tsv: duplicate rank {rank}")));
        }
    }
    Ok(scores)
}

fn load_poses(text: &str, scores: &BTreeMap<u64, f64>) -> Result<Vec<RetainedPose>, (u8, String)> {
    let mut poses: Vec<RetainedPose> = Vec::new();
    let mut open = false;
    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        if let Some(rest) = line.strip_prefix("MODEL") {
            if open {
                return Err(usage_err(format!("poses.pdbqt:{number}: nested MODEL")));
            }
            let rank: u64 = rest
                .trim()
                .parse()
                .map_err(|_| usage_err(format!("poses.pdbqt:{number}: invalid MODEL rank")))?;
            let score = *scores.get(&rank).ok_or_else(|| {
                usage_err(format!(
                    "poses.pdbqt:{number}: rank {rank} has no row in scores.tsv"
                ))
            })?;
            poses.push(RetainedPose {
                rank,
                pose: RescorePose {
                    pose_id: format!("pose-{rank}"),
                    atom_ids: Vec::new(),
                    coords: Vec::new(),
                    element_labels: None,
                    xs_labels: None,
                    ad4_labels: Some(Vec::new()),
                    empirical_reported_score: score,
                },
            });
            open = true;
        } else if line.starts_with("ENDMDL") {
            if !open {
                return Err(usage_err(format!(
                    "poses.pdbqt:{number}: ENDMDL without MODEL"
                )));
            }
            open = false;
        } else if line.starts_with("ATOM") || line.starts_with("HETATM") {
            let current = poses
                .last_mut()
                .filter(|_| open)
                .ok_or_else(|| usage_err(format!("poses.pdbqt:{number}: atom outside MODEL")))?;
            let atom = parse_atom_record(line)
                .map_err(|error| usage_err(format!("poses.pdbqt:{number}: {error}")))?;
            let Vec3 { x, y, z } = atom.position_angstrom;
            current.pose.atom_ids.push(u64::from(atom.serial));
            current.pose.coords.push(Vec3::new(x, y, z));
            if let Some(labels) = current.pose.ad4_labels.as_mut() {
                labels.push(atom.raw_ad_type);
            }
        }
    }
    if open {
        return Err(usage_err("poses.pdbqt: MODEL without ENDMDL"));
    }
    if poses.is_empty() {
        return Err(usage_err(
            "poses.pdbqt has no MODEL records; nothing to rescore",
        ));
    }
    if scores.len() != poses.len() {
        return Err(usage_err(format!(
            "scores.tsv has {} rows but poses.pdbqt has {} models",
            scores.len(),
            poses.len()
        )));
    }
    // One ligand: every retained pose must carry the same atom IDs in order.
    let first = poses[0].pose.atom_ids.clone();
    if let Some(bad) = poses.iter().find(|pose| pose.pose.atom_ids != first) {
        return Err(usage_err(format!(
            "pose rank {} atom IDs differ from rank {}; atom order must be identical across poses",
            bad.rank, poses[0].rank
        )));
    }
    Ok(poses)
}

/// Removes the temporary file unless the final link succeeded.
struct TempGuard(PathBuf);

impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Writes a sibling temporary file, then hard-links it to `path`, which fails
/// if anything (including a symbolic link) already exists there. A write
/// failure never leaves a partial `path`.
fn write_new_atomic(path: &Path, bytes: &[u8]) -> CliResult {
    let name = path
        .file_name()
        .ok_or_else(|| usage_err(format!("{} has no file name", path.display())))?
        .to_string_lossy();
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let temp = path.with_file_name(format!(
        ".{name}.tmp-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(|error| exec_err(format!("cannot create {}: {error}", temp.display())))?;
    // Armed only once `create_new` succeeded: a collision never unlinks a file
    // this process did not create.
    let _guard = TempGuard(temp.clone());
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|error| exec_err(format!("cannot write {}: {error}", temp.display())))?;
    fs::hard_link(&temp, path).map_err(|error| {
        let code = if error.kind() == std::io::ErrorKind::AlreadyExists {
            2
        } else {
            1
        };
        (code, format!("cannot create {}: {error}", path.display()))
    })
}

fn rescore_error(error: RescoreError) -> (u8, String) {
    let code = match error {
        RescoreError::InvalidRequest(_) => 2,
        _ => 1,
    };
    (code, error.to_string())
}

fn direction_name(direction: ScoreDirection) -> &'static str {
    match direction {
        ScoreDirection::LowerIsBetter => "lower-is-better",
        ScoreDirection::HigherIsBetter => "higher-is-better",
    }
}

pub fn run(args: &[String]) -> CliResult {
    let args = parse_args(args)?;
    let manifest_text = utf8(
        read_run_bytes(&args.run_dir, "manifest.json")?,
        "manifest.json",
    )?;
    let manifest = parse_json(&manifest_text)
        .map_err(|error| usage_err(format!("manifest.json: invalid JSON: {error}")))?;
    if manifest.get("schema_version").and_then(Json::as_str) != Some(RUN_MANIFEST_SCHEMA) {
        return Err(usage_err(format!(
            "manifest.json: schema_version is not {RUN_MANIFEST_SCHEMA}"
        )));
    }
    if manifest.get("status").and_then(Json::as_str) != Some("completed") {
        return Err(usage_err(format!(
            "{}: manifest.json is not a completed dock run; refusing to rescore",
            args.run_dir.display()
        )));
    }
    let molecule_id = |section: &str| {
        manifest
            .get("inputs")
            .and_then(|inputs| inputs.get(section))
            .and_then(|value| value.get("molecule_id"))
            .and_then(Json::as_str)
            .filter(|id| !id.is_empty())
            .map(str::to_owned)
    };
    let target_id = molecule_id("receptor")
        .ok_or_else(|| usage_err("manifest.json declares no receptor molecule_id (target ID)"))?;
    let ligand_id = molecule_id("ligand").ok_or_else(|| {
        usage_err("manifest.json inputs.ligand.molecule_id must be a non-empty string")
    })?;
    let scores = load_scores(&read_verified_artifact(
        &args.run_dir,
        &manifest,
        "scores.tsv",
    )?)?;
    let retained = load_poses(
        &read_verified_artifact(&args.run_dir, &manifest, "poses.pdbqt")?,
        &scores,
    )?;
    if fs::symlink_metadata(&args.out_json).is_ok() {
        return Err(usage_err(format!(
            "{} already exists; rescore never overwrites",
            args.out_json.display()
        )));
    }

    let ranks: Vec<u64> = retained.iter().map(|pose| pose.rank).collect();
    let request = RescoreRequest::new(
        args.model_name.clone(),
        target_id.clone(),
        retained.into_iter().map(|pose| pose.pose).collect(),
    );
    let batch = ExternalRescorer::new(&args.adapter_exe)
        .with_args(&args.adapter_args)
        .run(&request)
        .map_err(rescore_error)?;
    // The library joins by pose ID; check the join and finiteness again here
    // because these values are written to a file other tools consume.
    if batch.poses.len() != request.poses.len()
        || batch.poses.iter().zip(&request.poses).any(|(got, sent)| {
            got.pose_id != sent.pose_id
                || !got.external_score.is_finite()
                || !got.rank_key.is_finite()
                || got.empirical_score != sent.empirical_reported_score
        })
    {
        return Err(exec_err(
            "adapter response does not match the retained poses",
        ));
    }

    let mut order: Vec<usize> = (0..batch.poses.len()).collect();
    order.sort_by(|a, b| {
        batch.poses[*a]
            .rank_key
            .total_cmp(&batch.poses[*b].rank_key)
    });
    let mut json = String::from("{\n");
    let _ = writeln!(
        json,
        "  \"schema_version\": {},",
        json_escape("fd-rescore-result-v1")
    );
    let _ = writeln!(
        json,
        "  \"adapter_schema_version\": {},",
        json_escape(fd_scoring::rescore::SCHEMA_VERSION)
    );
    let _ = writeln!(json, "  \"model_name\": {},", json_escape(&args.model_name));
    let _ = writeln!(json, "  \"target_id\": {},", json_escape(&target_id));
    let _ = writeln!(json, "  \"ligand_id\": {},", json_escape(&ligand_id));
    let _ = writeln!(
        json,
        "  \"run_dir\": {},",
        json_escape(&args.run_dir.display().to_string())
    );
    let _ = writeln!(
        json,
        "  \"external_score_direction\": {},",
        json_escape(direction_name(batch.score_direction))
    );
    let _ = writeln!(json, "  \"external_unit\": {},", json_escape(&batch.unit));
    let _ = writeln!(json, "  \"empirical_unit\": \"kcal/mol\",");
    let _ = writeln!(json, "  \"empirical_direction\": \"lower-is-better\",");
    let _ = writeln!(json, "  \"scores_combined\": false,");
    json.push_str("  \"poses\": [\n");
    for (position, &index) in order.iter().enumerate() {
        let pose = &batch.poses[index];
        let confidence = pose
            .confidence
            .map_or_else(|| "null".to_owned(), |value| format!("{value}"));
        let _ = write!(
            json,
            "    {{\"pose_id\": {}, \"dock_rank\": {}, \"external_rank\": {}, \"empirical_score\": {}, \"external_score\": {}, \"confidence\": {}, \"rank_key\": {}}}",
            json_escape(&pose.pose_id),
            ranks[index],
            position + 1,
            pose.empirical_score,
            pose.external_score,
            confidence,
            pose.rank_key
        );
        json.push_str(if position + 1 < order.len() {
            ",\n"
        } else {
            "\n"
        });
    }
    json.push_str("  ]\n}\n");
    if let Some(parent) = args.out_json.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|error| exec_err(format!("cannot create {}: {error}", parent.display())))?;
    }
    write_new_atomic(&args.out_json, json.as_bytes())?;

    println!("External rescoring — adapter predictions, not empirical docking energy");
    println!("model_name = {}", args.model_name);
    println!("target_id = {target_id}");
    println!("poses = {}", order.len());
    println!(
        "external_score_direction = {}",
        direction_name(batch.score_direction)
    );
    println!("external_unit = {}", batch.unit);
    println!("empirical_unit = kcal/mol (lower-is-better)");
    println!("out_json = {}", args.out_json.display());
    println!("external_rank\tpose_id\tdock_rank\texternal_score\tempirical_score");
    for (position, &index) in order.iter().enumerate() {
        let pose = &batch.poses[index];
        println!(
            "{}\t{}\t{}\t{:.6}\t{:.6}",
            position + 1,
            pose.pose_id,
            ranks[index],
            pose.external_score,
            pose.empirical_score
        );
    }
    println!("External and empirical scores were not combined; ranking above uses the external score only.");
    Ok(())
}
