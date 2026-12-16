//! Deterministic Slurm array-task manifest sharding and shard-output merge.
//!
//! Manifest row `i` belongs to shard `i % num_shards`, so a shard's rows keep
//! manifest order and shard sizes differ by at most one. The merge accepts
//! only a complete, non-overlapping set of shard outputs produced from the
//! same manifest digest and returns rows in manifest order.

use std::collections::BTreeSet;
use std::fmt;

pub type ManifestDigest = [u8; 32];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShardError {
    ZeroShards,
    ShardIndexOutOfRange {
        shard_index: usize,
        num_shards: usize,
    },
    ShardCountMismatch {
        shard_index: usize,
        found: usize,
        expected: usize,
    },
    DuplicateShard(usize),
    MissingShards(Vec<usize>),
    DigestMismatch {
        shard_index: usize,
    },
    RowOutsideShard {
        shard_index: usize,
        manifest_index: usize,
    },
    ManifestIndexOutOfRange {
        manifest_index: usize,
        total: usize,
    },
    DuplicateManifestIndex(usize),
    DuplicateTaskId(String),
    IncompleteCoverage {
        missing: Vec<usize>,
    },
}

impl fmt::Display for ShardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ShardError {}

/// Rows owned by `shard_index`, in manifest order.
pub fn shard_indices(
    total: usize,
    num_shards: usize,
    shard_index: usize,
) -> Result<impl Iterator<Item = usize>, ShardError> {
    if num_shards == 0 {
        return Err(ShardError::ZeroShards);
    }
    if shard_index >= num_shards {
        return Err(ShardError::ShardIndexOutOfRange {
            shard_index,
            num_shards,
        });
    }
    Ok((shard_index..total).step_by(num_shards))
}

/// Proves that the shards partition `0..total`: every row is claimed by
/// exactly one shard. Checked by enumeration, not assumed from the formula.
pub fn verify_partition(total: usize, num_shards: usize) -> Result<(), ShardError> {
    if num_shards == 0 {
        return Err(ShardError::ZeroShards);
    }
    let mut owner = vec![false; total];
    for shard in 0..num_shards {
        for i in shard_indices(total, num_shards, shard)? {
            if std::mem::replace(&mut owner[i], true) {
                return Err(ShardError::DuplicateManifestIndex(i));
            }
        }
    }
    let missing: Vec<usize> = (0..total).filter(|&i| !owner[i]).collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(ShardError::IncompleteCoverage { missing })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardRow<T> {
    pub manifest_index: usize,
    pub task_id: String,
    pub payload: T,
}

#[derive(Clone, Debug)]
pub struct ShardOutput<T> {
    pub shard_index: usize,
    pub num_shards: usize,
    pub manifest_sha256: ManifestDigest,
    pub rows: Vec<ShardRow<T>>,
}

/// Merges shard outputs into manifest order. Arrival order of `outputs` is
/// irrelevant; any missing, duplicate, foreign or overlapping content fails.
pub fn merge_shards<T>(
    expected_digest: &ManifestDigest,
    total: usize,
    num_shards: usize,
    outputs: Vec<ShardOutput<T>>,
) -> Result<Vec<ShardRow<T>>, ShardError> {
    if num_shards == 0 {
        return Err(ShardError::ZeroShards);
    }
    let mut seen_shards = BTreeSet::new();
    // Validation borrows the rows; they move only after every check passes.
    let mut seen_ids: BTreeSet<&str> = BTreeSet::new();
    let mut owned = vec![false; total];
    for out in &outputs {
        let s = out.shard_index;
        if s >= num_shards {
            return Err(ShardError::ShardIndexOutOfRange {
                shard_index: s,
                num_shards,
            });
        }
        if out.num_shards != num_shards {
            return Err(ShardError::ShardCountMismatch {
                shard_index: s,
                found: out.num_shards,
                expected: num_shards,
            });
        }
        if !seen_shards.insert(s) {
            return Err(ShardError::DuplicateShard(s));
        }
        if &out.manifest_sha256 != expected_digest {
            return Err(ShardError::DigestMismatch { shard_index: s });
        }
        for row in &out.rows {
            let i = row.manifest_index;
            if i >= total {
                return Err(ShardError::ManifestIndexOutOfRange {
                    manifest_index: i,
                    total,
                });
            }
            if i % num_shards != s {
                return Err(ShardError::RowOutsideShard {
                    shard_index: s,
                    manifest_index: i,
                });
            }
            if owned[i] {
                return Err(ShardError::DuplicateManifestIndex(i));
            }
            if !seen_ids.insert(row.task_id.as_str()) {
                return Err(ShardError::DuplicateTaskId(row.task_id.clone()));
            }
            owned[i] = true;
        }
    }
    drop(seen_ids);
    let missing_shards: Vec<usize> = (0..num_shards)
        .filter(|s| !seen_shards.contains(s))
        .collect();
    if !missing_shards.is_empty() {
        return Err(ShardError::MissingShards(missing_shards));
    }
    let missing: Vec<usize> = (0..total).filter(|&i| !owned[i]).collect();
    if !missing.is_empty() {
        return Err(ShardError::IncompleteCoverage { missing });
    }
    drop(owned);
    // Coverage is exact and unique, so `total` rows sort into manifest order.
    let mut rows = Vec::with_capacity(total);
    rows.extend(outputs.into_iter().flat_map(|out| out.rows));
    rows.sort_unstable_by_key(|r| r.manifest_index);
    Ok(rows)
}
