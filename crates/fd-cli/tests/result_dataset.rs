use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use arrow_array::{Array, BinaryArray, Float64Array, ListArray, UInt64Array};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}

fn dock(root: &Path, size: &str) -> Output {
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
        "--cpu",
        "1",
        "--num-modes",
        "2",
        "--out-dir",
        root.join("legacy").to_str().unwrap(),
        "--parquet-dir",
        root.join("preview").to_str().unwrap(),
    ])
}

fn open(path: &Path) -> ParquetRecordBatchReaderBuilder<fs::File> {
    ParquetRecordBatchReaderBuilder::try_new(fs::File::open(path).unwrap()).unwrap()
}

#[test]
fn native_parquet_preserves_geometry_sources_ranks_and_rejects_corruption() {
    let root = std::env::temp_dir().join(format!("fd-parquet-{}-success", std::process::id()));
    fs::create_dir(&root).unwrap();
    let run = dock(&root, "20,20,20");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let preview = root.join("preview");
    let chunk = preview.join("chunks/000000");
    let poses = open(&chunk.join("poses.parquet"));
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
    assert!(inspect().status.success());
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
    assert_eq!(dock(&root, "20,20,20").status.code(), Some(2));
    fs::write(chunk.join("poses.parquet"), b"invalid").unwrap();
    let result = inspect();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("SHA-256 mismatch"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn no_pose_task_has_schema_correct_empty_pose_file() {
    let root = std::env::temp_dir().join(format!("fd-parquet-{}-empty", std::process::id()));
    fs::create_dir(&root).unwrap();
    let run = dock(&root, "0.5,0.5,0.5");
    assert_eq!(
        run.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let preview = root.join("preview");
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
