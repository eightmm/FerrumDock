//! Raw Arrow reads of a canonical dataset's first chunk and the strict
//! `validate-results` count, shared by the screen and dock CLI suites. Every
//! `batches` call opens the table afresh; callers decode several columns of
//! one read phase from the same batches.

use std::fs;
use std::path::Path;

use arrow_array::{Array, RecordBatch, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::support::{assert_success, run};

/// Every record batch of `table`, in file order.
#[track_caller]
pub fn batches(dataset: &Path, table: &str) -> Vec<RecordBatch> {
    let file = fs::File::open(dataset.join(format!("chunks/000000/{table}.parquet"))).unwrap();
    ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

#[track_caller]
pub fn column<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> &'a T {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<T>()
        .unwrap()
}

/// A string column across all batches with its nulls preserved.
pub fn strings(batches: &[RecordBatch], name: &str) -> Vec<Option<String>> {
    batches
        .iter()
        .flat_map(|batch| column::<StringArray>(batch, name).iter())
        .map(|value| value.map(str::to_owned))
        .collect()
}

#[track_caller]
pub fn required_strings(batches: &[RecordBatch], name: &str) -> Vec<String> {
    let values = strings(batches, name);
    assert!(!values.contains(&None), "null in required column {name}");
    values.into_iter().flatten().collect()
}

#[track_caller]
pub fn validated_poses(dataset: &Path) -> usize {
    let out = run(&["validate-results", dataset.to_str().unwrap()]);
    assert_success(&out);
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .strip_prefix("validated_poses = ")
        .unwrap()
        .parse()
        .unwrap()
}
