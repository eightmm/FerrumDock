//! Host-side admission control for heterogeneous ligand microbatches.
//!
//! Pure planning: no CUDA calls. Items are partitioned by receptor-grid
//! identity and atom/torsion/pair complexity bucket, then greedily filled
//! under an explicit estimated-VRAM budget and ligand cap. Per-task RNG seed,
//! evaluation budget and attempt are carried through verbatim; batching never
//! reduces scientific effort. [`settle`] maps a mid-batch fault to exactly one
//! disposition per task so peers are requeued unchanged, never corrupted.

use std::collections::{BTreeMap, BTreeSet};
use std::mem::size_of;

use crate::heterogeneous::{ChainOwner, LigandRange, LigandTask};
use crate::{CudaError, GpuLocalOptWorkspace};

/// One schedulable ligand task. `grid_id` is the caller's receptor-grid identity.
#[derive(Clone, Copy, Debug)]
pub struct DispatchItem<'a> {
    pub task: LigandTask<'a>,
    pub grid_id: u64,
    pub rng_seed: u64,
    pub eval_budget: u64,
    pub attempt: u32,
}

/// Power-of-two ceilings of atoms, torsions and intra pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ComplexityBucket {
    pub atoms: u32,
    pub joints: u32,
    pub pairs: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchEntry {
    pub task_id: u64,
    pub rng_seed: u64,
    pub eval_budget: u64,
    pub attempt: u32,
    pub estimated_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Microbatch {
    pub grid_id: u64,
    pub bucket: ComplexityBucket,
    /// Indexes into the input slice, in input order.
    pub item_indices: Vec<usize>,
    pub entries: Vec<BatchEntry>,
    pub estimated_bytes: u64,
    /// Final (possibly under-filled) batch of its group; always dispatched.
    pub is_tail: bool,
}

#[derive(Debug, Default)]
pub struct DispatchPlan {
    pub batches: Vec<Microbatch>,
    /// Tasks that cannot be admitted (invalid or larger than the budget alone).
    pub rejected: Vec<(u64, CudaError)>,
}

fn invalid(message: &'static str) -> CudaError {
    CudaError::InvalidInput(message)
}

fn bucket_of(atoms: usize, joints: usize, pairs: usize) -> Result<ComplexityBucket, CudaError> {
    let p2 = |n: usize| {
        n.max(1)
            .checked_next_power_of_two()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| invalid("complexity exceeds u32"))
    };
    Ok(ComplexityBucket {
        atoms: p2(atoms)?,
        joints: p2(joints)?,
        pairs: p2(pairs)?,
    })
}

fn estimate(item: &DispatchItem<'_>) -> Result<(u64, ComplexityBucket), CudaError> {
    let ligand = item.task.ligand;
    ligand.validate()?;
    let moving = ligand.joints.iter().try_fold(0_usize, |s, j| {
        s.checked_add(j.moving_atoms.len())
            .ok_or_else(|| invalid("moving atom count overflow"))
    })?;
    let chains = item.task.chains as usize;
    let workspace = GpuLocalOptWorkspace::estimate_workspace_device_bytes(
        chains,
        ligand.atoms.len(),
        ligand.joints.len(),
        moving,
        ligand.intra_pairs.len(),
    )
    .ok_or_else(|| invalid("ligand workspace size overflow"))?;
    // Same accounting as `heterogeneous::pack` so admitted batches pack.
    let total = (chains as u64)
        .checked_mul(size_of::<ChainOwner>() as u64)
        .and_then(|c| c.checked_add(size_of::<LigandRange>() as u64))
        .and_then(|c| c.checked_add(workspace))
        .ok_or_else(|| invalid("batch allocation size overflow"))?;
    Ok((
        total,
        bucket_of(
            ligand.atoms.len(),
            ligand.joints.len(),
            ligand.intra_pairs.len(),
        )?,
    ))
}

/// Partition `items` into microbatches of at most `max_ligands` and
/// `budget_bytes` estimated device bytes each. Duplicate task IDs fail the
/// whole call (identity corruption); per-task problems land in `rejected`.
pub fn plan(
    items: &[DispatchItem<'_>],
    budget_bytes: u64,
    max_ligands: usize,
) -> Result<DispatchPlan, CudaError> {
    if budget_bytes == 0 || max_ligands == 0 {
        return Err(invalid("positive budget and ligand cap required"));
    }
    let mut ids = BTreeSet::new();
    if !items.iter().all(|i| ids.insert(i.task.task_id)) {
        return Err(invalid("duplicate task ID"));
    }
    let mut out = DispatchPlan::default();
    let mut groups: BTreeMap<(u64, ComplexityBucket), Vec<(usize, u64)>> = BTreeMap::new();
    for (index, item) in items.iter().enumerate() {
        match estimate(item) {
            _ if item.task.chains == 0 || item.eval_budget == 0 => out
                .rejected
                .push((item.task.task_id, invalid("zero chains or eval budget"))),
            Ok((bytes, _)) if bytes > budget_bytes => out.rejected.push((
                item.task.task_id,
                invalid("task exceeds device budget alone"),
            )),
            Ok((bytes, bucket)) => groups
                .entry((item.grid_id, bucket))
                .or_default()
                .push((index, bytes)),
            Err(e) => out.rejected.push((item.task.task_id, e)),
        }
    }
    for ((grid_id, bucket), members) in groups {
        let first = out.batches.len();
        let mut current: Option<Microbatch> = None;
        for (index, bytes) in members {
            let fits = current.as_ref().is_some_and(|b| {
                b.entries.len() < max_ligands
                    && b.estimated_bytes.saturating_add(bytes) <= budget_bytes
            });
            if !fits {
                out.batches.extend(current.take());
                current = Some(Microbatch {
                    grid_id,
                    bucket,
                    item_indices: Vec::new(),
                    entries: Vec::new(),
                    estimated_bytes: 0,
                    is_tail: false,
                });
            }
            let batch = current.as_mut().expect("batch opened above");
            let item = &items[index];
            batch.item_indices.push(index);
            batch.estimated_bytes += bytes;
            batch.entries.push(BatchEntry {
                task_id: item.task.task_id,
                rng_seed: item.rng_seed,
                eval_budget: item.eval_budget,
                attempt: item.attempt,
                estimated_bytes: bytes,
            });
        }
        out.batches.extend(current);
        if let Some(tail) = out.batches[first..].last_mut() {
            tail.is_tail = true;
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Fault attributed to one ligand (e.g. NaN/invalid pose in its span).
    Task(u64),
    /// Launch/stream-level fault with no attribution.
    Batch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disposition {
    Done,
    Failed,
    /// Resubmit unchanged: same seed and full eval budget, next attempt.
    Requeue {
        attempt: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settlement {
    pub task_id: u64,
    pub rng_seed: u64,
    pub eval_budget: u64,
    /// Completed evaluations credited to a finished task (`0` on incomplete/faulted attempts).
    pub evals_spent: u64,
    /// Total evaluations expended during this attempt (including partial work before a fault).
    pub attempted_evals: u64,
    pub disposition: Disposition,
}

/// Produce exactly one settlement per batch task. `completed` lists
/// `(task_id, evals_used)` for tasks whose results were safely retrieved.
/// Launch-before-work faults account zero attempted evaluations; see
/// [`settle_with_attempted`] when partial work was expended prior to a fault.
pub fn settle(
    batch: &Microbatch,
    completed: &[(u64, u64)],
    fault: Option<Fault>,
    max_attempts: u32,
) -> Result<Vec<Settlement>, CudaError> {
    settle_with_attempted(batch, completed, &[], fault, max_attempts)
}

/// Settle a microbatch while accounting for partial `attempted_evals` already
/// expended on unfinished/faulted tasks separately from completed `evals_spent`,
/// preserving full per-task `eval_budget` on retry.
pub fn settle_with_attempted(
    batch: &Microbatch,
    completed: &[(u64, u64)],
    attempted_evals: &[(u64, u64)],
    fault: Option<Fault>,
    max_attempts: u32,
) -> Result<Vec<Settlement>, CudaError> {
    let mut done = BTreeMap::new();
    for &(id, used) in completed {
        let entry = batch.entries.iter().find(|e| e.task_id == id);
        if entry.is_none_or(|e| used > e.eval_budget) || done.insert(id, used).is_some() {
            return Err(invalid("completed task unknown, duplicate or over budget"));
        }
    }
    let mut partial = BTreeMap::new();
    for &(id, spent) in attempted_evals {
        let entry = batch.entries.iter().find(|e| e.task_id == id);
        if entry.is_none_or(|e| spent > e.eval_budget)
            || done.contains_key(&id)
            || partial.insert(id, spent).is_some()
        {
            return Err(invalid(
                "attempted task unknown, completed, duplicate or over budget",
            ));
        }
    }
    match fault {
        Some(Fault::Task(id))
            if done.contains_key(&id) || !batch.entries.iter().any(|e| e.task_id == id) =>
        {
            return Err(invalid("faulted task is unknown or already completed"))
        }
        None if done.len() != batch.entries.len() => {
            return Err(invalid("no fault but tasks incomplete"))
        }
        _ => {}
    }
    Ok(batch
        .entries
        .iter()
        .map(|e| {
            let (evals_spent, attempted, disposition) = if let Some(&used) = done.get(&e.task_id) {
                (used, used, Disposition::Done)
            } else {
                let attempted = partial.get(&e.task_id).copied().unwrap_or(0);
                let next_attempt = e.attempt.saturating_add(1);
                if fault == Some(Fault::Task(e.task_id)) || next_attempt >= max_attempts {
                    (0, attempted, Disposition::Failed)
                } else {
                    (
                        0,
                        attempted,
                        Disposition::Requeue {
                            attempt: next_attempt,
                        },
                    )
                }
            };
            Settlement {
                task_id: e.task_id,
                rng_seed: e.rng_seed,
                eval_budget: e.eval_budget,
                evals_spent,
                attempted_evals: attempted,
                disposition,
            }
        })
        .collect())
}
