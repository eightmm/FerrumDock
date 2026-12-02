use fd_optim::slurm_shard::*;

const D: ManifestDigest = [7; 32];

fn output(total: usize, n: usize, s: usize, digest: ManifestDigest) -> ShardOutput<usize> {
    let rows = shard_indices(total, n, s)
        .unwrap()
        .map(|i| ShardRow {
            manifest_index: i,
            task_id: format!("t{i}"),
            payload: i * 10,
        })
        .collect();
    ShardOutput {
        shard_index: s,
        num_shards: n,
        manifest_sha256: digest,
        rows,
    }
}

fn all(total: usize, n: usize) -> Vec<ShardOutput<usize>> {
    (0..n).map(|s| output(total, n, s, D)).collect()
}

#[test]
fn partition_is_complete_disjoint_balanced_and_ordered() {
    for total in [0, 1, 5, 17, 64] {
        for n in 1..=9 {
            verify_partition(total, n).unwrap();
            let sizes: Vec<usize> = (0..n)
                .map(|s| shard_indices(total, n, s).unwrap().count())
                .collect();
            assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1);
            for s in 0..n {
                let v: Vec<usize> = shard_indices(total, n, s).unwrap().collect();
                assert!(v.windows(2).all(|w| w[0] < w[1]));
            }
        }
    }
    assert_eq!(verify_partition(3, 0), Err(ShardError::ZeroShards));
}

#[test]
fn merge_reconstructs_manifest_order_regardless_of_arrival_order() {
    let mut outs = all(11, 4);
    outs.reverse();
    let merged = merge_shards(&D, 11, 4, outs).unwrap();
    let idx: Vec<usize> = merged.iter().map(|r| r.manifest_index).collect();
    assert_eq!(idx, (0..11).collect::<Vec<_>>());
    assert!(merged.iter().all(|r| r.payload == r.manifest_index * 10));
}

#[test]
fn merge_rejects_missing_and_duplicate_shards() {
    let mut outs = all(10, 3);
    outs.remove(1);
    assert_eq!(
        merge_shards(&D, 10, 3, outs).unwrap_err(),
        ShardError::MissingShards(vec![1])
    );
    let mut outs = all(10, 3);
    outs.push(output(10, 3, 2, D));
    assert_eq!(
        merge_shards(&D, 10, 3, outs).unwrap_err(),
        ShardError::DuplicateShard(2)
    );
}

#[test]
fn merge_rejects_digest_mismatch() {
    let mut outs = all(10, 3);
    outs[2].manifest_sha256[0] ^= 1;
    assert_eq!(
        merge_shards(&D, 10, 3, outs).unwrap_err(),
        ShardError::DigestMismatch { shard_index: 2 }
    );
}

#[test]
fn merge_rejects_overlap_foreign_rows_and_truncation() {
    // Foreign row: shard 0 claims index 1.
    let mut outs = all(6, 2);
    outs[0].rows[0].manifest_index = 1;
    assert_eq!(
        merge_shards(&D, 6, 2, outs).unwrap_err(),
        ShardError::RowOutsideShard {
            shard_index: 0,
            manifest_index: 1
        }
    );
    // Overlapping task id across shards.
    let mut outs = all(6, 2);
    outs[1].rows[0].task_id = "t0".into();
    assert_eq!(
        merge_shards(&D, 6, 2, outs).unwrap_err(),
        ShardError::DuplicateTaskId("t0".into())
    );
    // Same manifest index twice within a shard.
    let mut outs = all(6, 2);
    let dup = outs[0].rows[0].clone();
    outs[0].rows.push(dup);
    assert_eq!(
        merge_shards(&D, 6, 2, outs).unwrap_err(),
        ShardError::DuplicateManifestIndex(0)
    );
    // Shard dropped a row.
    let mut outs = all(6, 2);
    outs[1].rows.pop();
    assert_eq!(
        merge_shards(&D, 6, 2, outs).unwrap_err(),
        ShardError::IncompleteCoverage { missing: vec![5] }
    );
}
