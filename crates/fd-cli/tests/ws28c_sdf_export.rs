use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use arrow_array::{Array, Float64Array, StringArray, UInt64Array};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

#[path = "../../test-support/scratch.rs"]
mod scratch;
use scratch::Scratch;

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .args(args)
        .output()
        .unwrap()
}

fn run_dock(root: &Path, source: &Path, dataset: &Path) -> Output {
    invoke(&[
        "dock",
        "--receptor",
        source.join("receptor.fdmol").to_str().unwrap(),
        "--ligand",
        source.join("ligand.fdmol").to_str().unwrap(),
        "--center",
        "-1.8555,14.366,16.748",
        "--size",
        "20,20,20",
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
        dataset.to_str().unwrap(),
    ])
}

fn property<'a>(sdf: &'a str, name: &str) -> &'a str {
    let header = format!(">  <{name}>\n");
    let value = sdf.split_once(&header).unwrap().1;
    value.split_once('\n').unwrap().0
}

#[test]
fn dataset_sdf_roundtrips_parquet_metadata_without_source_files() {
    let scratch = Scratch::new("fd-ws28c-sdf");
    let root = &scratch.0;
    let source = root.join("source");
    let dataset = root.join("dataset");
    fs::create_dir_all(&source).unwrap();
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
    for name in [
        "receptor.fdmol",
        "receptor.pdbqt",
        "ligand.fdmol",
        "ligand.pdbqt",
    ] {
        fs::copy(fixture.join(name), source.join(name)).unwrap();
    }
    let dock = run_dock(root, &source, &dataset);
    assert!(
        dock.status.success(),
        "{}",
        String::from_utf8_lossy(&dock.stderr)
    );
    let manifest = fs::read_to_string(dataset.join("manifest.json")).unwrap();
    let run_id = manifest
        .split_once("\"run_id\":\"")
        .unwrap()
        .1
        .split_once('"')
        .unwrap()
        .0
        .to_owned();

    let poses = ParquetRecordBatchReaderBuilder::try_new(
        fs::File::open(dataset.join("chunks/000000/poses.parquet")).unwrap(),
    )
    .unwrap()
    .build()
    .unwrap()
    .next()
    .unwrap()
    .unwrap();
    assert!(poses.num_rows() >= 2);
    let rank = poses
        .column_by_name("rank")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    let pose_id = poses
        .column_by_name("pose_id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let task_id = poses
        .column_by_name("task_id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let attempt_id = poses
        .column_by_name("attempt_id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let receptor_id = poses
        .column_by_name("receptor_conformer_id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let ligand_id = poses
        .column_by_name("ligand_conformer_id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let ligand_prepared_id = poses
        .column_by_name("ligand_prepared_id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let frame_id = poses
        .column_by_name("frame_id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let profile = poses
        .column_by_name("scoring_profile")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let score = poses
        .column_by_name("reported_score")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let intra = poses
        .column_by_name("intramolecular")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();

    fs::remove_dir_all(&source).unwrap();
    let out = root.join("poses.sdf");
    let export = invoke(&[
        "export",
        dataset.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--top-k",
        "2",
    ]);
    assert!(
        export.status.success(),
        "{}",
        String::from_utf8_lossy(&export.stderr)
    );
    let sdf = fs::read_to_string(&out).unwrap();
    let records: Vec<_> = sdf
        .split("$$$$\n")
        .filter(|record| !record.trim().is_empty())
        .collect();
    assert_eq!(records.len(), 2);
    for (i, record) in records.iter().enumerate() {
        assert_eq!(property(record, "FERRUMDOCK_POSE_ID"), pose_id.value(i));
        assert_eq!(property(record, "FERRUMDOCK_RUN_ID"), run_id);
        assert_eq!(property(record, "FERRUMDOCK_TASK_ID"), task_id.value(i));
        assert_eq!(
            property(record, "FERRUMDOCK_ATTEMPT_ID"),
            attempt_id.value(i)
        );
        assert_eq!(
            property(record, "FERRUMDOCK_RECEPTOR_CONFORMER_ID"),
            receptor_id.value(i)
        );
        assert_eq!(
            property(record, "FERRUMDOCK_LIGAND_CONFORMER_ID"),
            ligand_id.value(i)
        );
        assert_eq!(
            property(record, "FERRUMDOCK_LIGAND_PREPARED_ID"),
            ligand_prepared_id.value(i)
        );
        assert_eq!(property(record, "FERRUMDOCK_FRAME_ID"), frame_id.value(i));
        assert_eq!(
            property(record, "FERRUMDOCK_SCORING_PROFILE"),
            profile.value(i)
        );
        assert_eq!(
            property(record, "FERRUMDOCK_RANK"),
            rank.value(i).to_string()
        );
        assert_eq!(
            property(record, "FERRUMDOCK_REPORTED_SCORE")
                .parse::<f64>()
                .unwrap()
                .to_bits(),
            score.value(i).to_bits()
        );
        assert_eq!(
            property(record, "FERRUMDOCK_INTRAMOLECULAR")
                .parse::<f64>()
                .unwrap()
                .to_bits(),
            intra.value(i).to_bits()
        );
        assert_eq!(property(record, "FERRUMDOCK_SCORE_UNIT"), "kcal/mol");
        assert_eq!(
            property(record, "FERRUMDOCK_SCORE_DIRECTION"),
            "lower-is-better"
        );
        assert_eq!(property(record, "FERRUMDOCK_RANK_SCOPE"), "0/final");
    }

    let top_one = root.join("top-one.sdf");
    let export_top_one = invoke(&[
        "export",
        dataset.to_str().unwrap(),
        "--out",
        top_one.to_str().unwrap(),
        "--top-k",
        "1",
    ]);
    assert!(
        export_top_one.status.success(),
        "{}",
        String::from_utf8_lossy(&export_top_one.stderr)
    );
    assert_eq!(
        fs::read_to_string(top_one).unwrap(),
        format!("{}$$$$\n", records[0]),
    );

    let second = invoke(&[
        "export",
        dataset.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--top-k",
        "2",
    ]);
    assert!(!second.status.success());
    assert_eq!(fs::read_to_string(&out).unwrap(), sdf);
}
