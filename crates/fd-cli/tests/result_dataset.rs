use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BinaryArray, Float64Array, ListArray, RecordBatch, StringArray, UInt64Array,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}

fn dock(root: &Path, size: &str, preview: &Path) -> Output {
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
    invoke(&[
        "dock",
        "--receptor",
        fixture.join("receptor.fdmol").to_str().unwrap(),
        "--ligand",
        fixture.join("ligand.fdmol").to_str().unwrap(),
        "--center",
        "-1.8555,14.366,16.748",
        "--size",
        size,
        "--seed",
        "42",
        "--exhaustiveness",
        "2",
        "--mc-steps",
        "2",
        "--local-evals",
        "48",
        "--spacing",
        "1",
        "--cpu-threads",
        "1",
        "--num-modes",
        "2",
        "--out-dir",
        root.join("legacy").to_str().unwrap(),
        "--parquet-dir",
        preview.to_str().unwrap(),
    ])
}

fn open(path: &Path) -> ParquetRecordBatchReaderBuilder<fs::File> {
    ParquetRecordBatchReaderBuilder::try_new(fs::File::open(path).unwrap()).unwrap()
}

const PREVIEW_1: &str = "fd-single-dock-parquet-preview-1";
const PREVIEW_2: &str = "fd-single-dock-parquet-preview-2";

fn expected_fingerprint(version: &str, table: &str) -> String {
    let signature = include_str!("../src/result_dataset/preview.schema")
        .lines()
        .chain(include_str!("../src/result_dataset/mixed.schema").lines())
        .find(|line| line.split_once(' ').unwrap().0 == table)
        .unwrap();
    let framed: Vec<_> = ["fd-preview/schema", version, signature]
        .into_iter()
        .flat_map(|value| {
            (value.len() as u64)
                .to_le_bytes()
                .into_iter()
                .chain(value.bytes())
        })
        .collect();
    fd_chem::sha256_hex(&framed)
}

fn preview_1_accepts_pose_metadata(schema: &arrow_schema::Schema) -> bool {
    let meta = schema.metadata();
    meta.get("fd.schema").map(String::as_str) == Some(PREVIEW_1)
        && meta.get("fd.schema_sha256") == Some(&expected_fingerprint(PREVIEW_1, "poses"))
}

fn encode_table(batch: &RecordBatch) -> Vec<u8> {
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3).unwrap()))
        .set_dictionary_enabled(false)
        .build();
    let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), Some(props)).unwrap();
    writer.write(batch).unwrap();
    writer.into_inner().unwrap()
}

#[test]
fn native_parquet_preserves_geometry_sources_ranks_and_rejects_corruption() {
    let root = std::env::temp_dir().join(format!("fd-parquet-{}-success", std::process::id()));
    fs::create_dir(&root).unwrap();
    let preview = root.join("preview");
    let run = dock(&root, "20,20,20", &preview);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let chunk = preview.join("chunks/000000");
    let poses = open(&chunk.join("poses.parquet"));
    assert!(preview_1_accepts_pose_metadata(poses.schema()));
    let projection = ProjectionMask::roots(
        poses.parquet_schema(),
        ["rank", "coordinates_xyz", "reported_score"]
            .map(|name| poses.schema().index_of(name).unwrap()),
    );
    let batch = poses
        .with_projection(projection)
        .build()
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let xyz = batch
        .column_by_name("coordinates_xyz")
        .unwrap()
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();
    let rank = batch
        .column_by_name("rank")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    let score = batch
        .column_by_name("reported_score")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let scores = fs::read_to_string(root.join("legacy/scores.tsv")).unwrap();
    assert_eq!(scores.lines().count() - 1, batch.num_rows());
    for (i, line) in scores.lines().skip(1).enumerate() {
        assert_eq!(rank.value(i), i as u64 + 1);
        assert_eq!(
            format!("{:.6}", score.value(i)),
            line.split('\t').nth(4).unwrap()
        );
        let points = xyz.value(i);
        let values = points.as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(values.len(), 36);
        assert!(values.values().iter().all(|v| v.is_finite()));
        assert!(values.values().iter().any(|v| (v * 1000.).fract() != 0.));
    }
    let batch = open(&chunk.join("conformers.parquet"))
        .build()
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
    for col in ["fdmol", "pdbqt"] {
        let bytes = batch
            .column_by_name(col)
            .unwrap()
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap();
        for (row, role) in ["receptor", "ligand"].into_iter().enumerate() {
            assert_eq!(
                bytes.value(row),
                fs::read(fixture.join(format!("{role}.{col}"))).unwrap()
            );
        }
    }
    let inspect = || invoke(&["inspect-results", preview.to_str().unwrap()]);
    let inspected = inspect();
    assert!(inspected.status.success());
    assert!(String::from_utf8_lossy(&inspected.stdout).contains("fd-single-dock-parquet-preview-1"));
    assert!(!chunk.join("scientific.parquet").exists());
    let valid = invoke(&["validate-results", preview.to_str().unwrap()]);
    assert!(
        valid.status.success(),
        "{}",
        String::from_utf8_lossy(&valid.stderr)
    );
    for (suffix, signature) in [
        ("pdbqt", "REMARK FERRUMDOCK POSE_ID="),
        ("sdf", "<FERRUMDOCK_POSE_ID>"),
        ("tsv", "pose_id\ttask_id"),
    ] {
        let dest = root.join(format!("top.{suffix}"));
        let export = || {
            invoke(&[
                "export",
                preview.to_str().unwrap(),
                "--out",
                dest.to_str().unwrap(),
                "--top-k",
                "1",
            ])
        };
        let out = export();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let exported = fs::read_to_string(&dest).unwrap();
        assert!(exported.contains(signature));
        assert!(!exported.contains("REMARK VINA RESULT:"));
        assert!(!export().status.success());
        assert_eq!(fs::read_to_string(&dest).unwrap(), exported);
    }
    assert_eq!(dock(&root, "20,20,20", &preview).status.code(), Some(2));
    fs::write(chunk.join("poses.parquet"), b"invalid").unwrap();
    let result = inspect();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("SHA-256 mismatch"));
    fs::remove_dir_all(root).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn parquet_failure_reports_published_native_manifest() {
    let root = std::env::temp_dir().join(format!("fd-parquet-{}-failure", std::process::id()));
    fs::create_dir(&root).unwrap();
    // A dangling parent passes the new-destination check but cannot host staging.
    let parent = root.join("dataset-parent");
    std::os::unix::fs::symlink(root.join("missing"), &parent).unwrap();
    let failure = fs::create_dir_all(&parent).unwrap_err();
    let preview = parent.join("preview");
    let run = dock(&root, "20,20,20", &preview);
    let stderr = String::from_utf8_lossy(&run.stderr);

    let native = root.join("legacy");
    let manifest = native.join("manifest.json");
    assert_eq!(run.status.code(), Some(1), "{stderr}");
    assert!(fs::read_to_string(&manifest)
        .unwrap()
        .contains("\"status\": \"completed\""));
    for artifact in ["poses.pdbqt", "poses.sdf", "scores.tsv"] {
        assert!(native.join(artifact).is_file());
    }
    assert!(!preview.exists());
    fs::remove_dir_all(&root).unwrap();

    assert!(
        stderr.contains(&format!(
            "native dock manifest published at {}",
            manifest.display()
        )),
        "{stderr}"
    );
    assert!(
        stderr.contains(&format!(
            "Could not complete Parquet dataset publication at {} ({failure})",
            preview.display()
        )),
        "{stderr}"
    );
}

#[test]
fn no_pose_task_has_schema_correct_empty_pose_file() {
    let root = std::env::temp_dir().join(format!("fd-parquet-{}-empty", std::process::id()));
    fs::create_dir(&root).unwrap();
    let preview = root.join("preview");
    let run = dock(&root, "0.5,0.5,0.5", &preview);
    assert_eq!(
        run.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let result = invoke(&["inspect-results", preview.to_str().unwrap()]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(String::from_utf8_lossy(&result.stdout).contains("status = no_valid_pose"));
    let poses = open(&preview.join("chunks/000000/poses.parquet"));
    assert!(poses.schema().index_of("coordinates_xyz").is_ok());
    assert_eq!(poses.metadata().file_metadata().num_rows(), 0);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn mixed_parquet_rescore_replays_final_scores_and_validates_separate_search_ranks() {
    let root = std::env::temp_dir().join(format!("fd-parquet-{}-mixed", std::process::id()));
    fs::create_dir(&root).unwrap();
    let preview = root.join("preview");
    let native = root.join("legacy");
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/1stp");
    let args = [
        "dock",
        "--receptor",
        fixture.join("receptor.fdmol").to_str().unwrap(),
        "--ligand",
        fixture.join("ligand.fdmol").to_str().unwrap(),
        "--box-json",
        fixture.join("box.json").to_str().unwrap(),
        "--seed",
        "2",
        "--exhaustiveness",
        "3",
        "--mc-steps",
        "2",
        "--local-evals",
        "48",
        "--spacing",
        "1",
        "--cpu-threads",
        "1",
        "--num-modes",
        "3",
        "--out-dir",
        native.to_str().unwrap(),
        "--parquet-dir",
        preview.to_str().unwrap(),
        "--refine-direct",
        "rescore",
        "--refine-scoring",
        "ferrum-s0",
    ]
    .map(str::to_owned);
    let args = args.iter().map(String::as_str).collect::<Vec<_>>();
    let run = invoke(&args);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let chunk = preview.join("chunks/000000");
    for table in ["molecules", "conformers", "tasks", "poses", "scientific"] {
        let builder = open(&chunk.join(format!("{table}.parquet")));
        let metadata = builder.schema().metadata();
        assert_eq!(metadata["fd.schema"], PREVIEW_2, "{table}");
        assert_eq!(
            metadata["fd.schema_sha256"],
            expected_fingerprint(PREVIEW_2, table),
            "{table}",
        );
    }
    let pose_path = chunk.join("poses.parquet");
    let pose_reader = open(&pose_path);
    let pose_schema = pose_reader.schema().clone();
    assert!(!preview_1_accepts_pose_metadata(&pose_schema));
    let pose_batch = pose_reader.build().unwrap().next().unwrap().unwrap();
    let path = chunk.join("scientific.parquet");
    let builder = open(&path);
    let schema = builder.schema().clone();
    let batch = builder.build().unwrap().next().unwrap().unwrap();
    assert_eq!(batch.num_rows(), 3);
    let ranks = batch
        .column_by_name("search_rank")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert!(ranks.values().iter().copied().ne(1..=3));
    let manifest_path = preview.join("manifest.json");
    let manifest = fs::read_to_string(&manifest_path).unwrap();
    assert!(manifest.contains("fd-single-dock-parquet-preview-2"));
    let original = fs::read(&path).unwrap();
    let validate = || invoke(&["validate-results", preview.to_str().unwrap()]);
    let valid = validate();
    assert!(
        valid.status.success(),
        "{}",
        String::from_utf8_lossy(&valid.stderr)
    );
    assert_eq!(invoke(&args).status.code(), Some(2));
    assert_eq!(fs::read(&path).unwrap(), original);
    assert_eq!(fs::read_to_string(&manifest_path).unwrap(), manifest);

    for suffix in ["tsv", "sdf", "pdbqt"] {
        let out = root.join(format!("mixed.{suffix}"));
        let exported = invoke(&[
            "export",
            preview.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ]);
        assert!(
            exported.status.success(),
            "{}",
            String::from_utf8_lossy(&exported.stderr)
        );
        let text = fs::read_to_string(&out).unwrap();
        assert!(text.contains("ferrum-s0-eff-ff-2.2-v1"));
        if suffix == "tsv" {
            assert!(text.contains("grid_search_objective"));
            assert!(text.contains("\tvina\t"));
        }
        assert!(!text.contains("REMARK VINA RESULT:"));
    }

    let descriptor = |bytes: &[u8]| {
        format!(
            r#""bytes":{},"sha256":"{}""#,
            bytes.len(),
            fd_chem::sha256_hex(bytes),
        )
    };
    let original_poses = fs::read(&pose_path).unwrap();
    for (key, legacy_value) in [
        ("fd.schema", PREVIEW_1.to_owned()),
        ("fd.schema_sha256", expected_fingerprint(PREVIEW_1, "poses")),
    ] {
        let mut metadata = pose_schema.metadata().clone();
        metadata.insert(key.into(), legacy_value);
        let changed = RecordBatch::try_new(
            Arc::new(pose_schema.as_ref().clone().with_metadata(metadata)),
            pose_batch.columns().to_vec(),
        )
        .unwrap();
        let bytes = encode_table(&changed);
        fs::write(&pose_path, &bytes).unwrap();
        fs::write(
            &manifest_path,
            manifest.replace(&descriptor(&original_poses), &descriptor(&bytes)),
        )
        .unwrap();
        let invalid = validate();
        assert!(!invalid.status.success(), "{key}");
        assert!(
            String::from_utf8_lossy(&invalid.stderr)
                .contains(&format!("poses metadata mismatch: {key}")),
            "{}",
            String::from_utf8_lossy(&invalid.stderr),
        );
    }
    fs::write(&pose_path, &original_poses).unwrap();
    for (field, changed, error) in [
        (
            "search_rank",
            Arc::new(UInt64Array::from(vec![1, 1, 1])) as ArrayRef,
            "inconsistent before or after rank",
        ),
        (
            "search_geometry_id",
            Arc::new(StringArray::from(vec!["wrong"; 3])) as ArrayRef,
            "inconsistent search_geometry_id",
        ),
        (
            "final_comparison_group_id",
            Arc::new(StringArray::from(vec!["wrong"; 3])) as ArrayRef,
            "inconsistent final_comparison_group_id",
        ),
        (
            "inter_lj_repulsive",
            Arc::new(Float64Array::from(vec![123.0; 3])) as ArrayRef,
            "differs from independent CPU FP64 replay",
        ),
    ] {
        let mut columns = batch.columns().to_vec();
        columns[schema.index_of(field).unwrap()] = changed;
        let changed = RecordBatch::try_new(schema.clone(), columns).unwrap();
        let bytes = encode_table(&changed);
        fs::write(&path, &bytes).unwrap();
        fs::write(
            &manifest_path,
            manifest.replace(&descriptor(&original), &descriptor(&bytes)),
        )
        .unwrap();
        let invalid = validate();
        assert!(!invalid.status.success(), "{field}");
        assert!(
            String::from_utf8_lossy(&invalid.stderr).contains(error),
            "{field}: {}",
            String::from_utf8_lossy(&invalid.stderr)
        );
    }
    fs::remove_dir_all(root).unwrap();
}
