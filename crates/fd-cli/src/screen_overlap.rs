//! Verification-only overlap (Speed49A3, isolated candidate).
//!
//! A worker syncs each permitted task's journal intent and runs its first
//! input verification while the owner searches. Only the task index and the
//! result cross back: the owner prepares and verifies again, in task order.
//! A permit holds one of the `--max-inflight` credits until the owner takes the
//! task, so no more tasks are open than without overlap.
//!
//! With overlap, `--host-budget-mib` bounds a *ledger*: charged task payloads
//! and staging, reserved outputs and the worker's scratch (see [`split`]). The
//! charges are estimates, not RSS. Grids, the library index, task definitions,
//! the owner's own preparation and verification, writer and result-database
//! buffers beyond the output estimate, thread stacks and allocator overhead
//! are not charged.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;

use super::*;

#[cfg(all(test, target_os = "linux"))]
#[path = "screen_overlap_tests.rs"]
mod tests;

/// Cap on `--max-inflight`, and so on every open attempt, with overlap.
pub(super) const MAX_INFLIGHT: usize = 32;

type Reply = (usize, Result<(), (u8, String)>);

/// Paths, keys, labels, the journal intent and the fixed hashing buffer.
const SCRATCH_OVERHEAD_BYTES: u64 = 1 << 20;

/// Smallest host-plus-staging charge any prepared task can have.
pub(super) const MIN_TASK_HOST_BYTES: u64 = TASK_HOST_OVERHEAD_BYTES + TASK_STAGING_BYTES;

/// `--host-budget-mib` split three ways. The parts never sum above the budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Partition {
    /// Admitted task payloads and their staging.
    pub(super) host_bytes: u64,
    /// Reserved task outputs.
    pub(super) output_bytes: u64,
    /// The worker's verification of one task.
    pub(super) scratch_bytes: u64,
}

/// Bytes the worker holds while verifying one task: the packed row. Receptor,
/// companion and box files are hashed through a fixed buffer and never parsed.
pub(super) fn scratch_bytes(row_bytes: u64) -> Option<u64> {
    row_bytes.checked_add(SCRATCH_OVERHEAD_BYTES)
}

/// Split `budget`, given the largest packed row and the largest output one task
/// can reserve. The output pool always holds that one task, so an empty pool
/// never refuses a dispatch. It grows toward `max_inflight` such tasks only
/// within a quarter of what the scratch leaves. `None` when the budget cannot
/// hold the scratch, one output and the smallest task.
pub(super) fn split(
    budget: u64,
    max_inflight: usize,
    row_bytes: u64,
    task_output_bytes: u64,
) -> Option<Partition> {
    let scratch_bytes = scratch_bytes(row_bytes)?;
    let available = budget.checked_sub(scratch_bytes)?;
    // Only a ceiling, clamped below, so saturating is exact enough.
    let wanted = task_output_bytes.saturating_mul(u64::try_from(max_inflight).ok()?);
    let output_bytes = wanted.min(task_output_bytes.max(available / 4));
    let host_bytes = available.checked_sub(output_bytes)?;
    (host_bytes >= MIN_TASK_HOST_BYTES).then_some(Partition {
        host_bytes,
        output_bytes,
        scratch_bytes,
    })
}

/// The split for these tasks, refused when the budget is too small. It needs
/// only row lengths and requested modes, so nothing is prepared first.
pub(super) fn partition<'a>(
    cfg: &ScreenArgs,
    tasks: impl Iterator<Item = &'a TaskDef>,
) -> Result<Partition, (u8, String)> {
    let overflow = || usage_err("--verify-overlap task bounds overflow 64 bits");
    let (mut row_bytes, mut output) = (0_u64, task_output_bytes(0, 0).ok_or_else(overflow)?);
    for task in tasks {
        let row = task
            .packed
            .as_ref()
            .ok_or_else(|| usage_err("--verify-overlap requires packed ligands"))?;
        row_bytes = row_bytes.max(row.byte_len().ok_or_else(overflow)?);
        output = output.max(
            screen_output_bytes(&task.dock, fd_chem::ensemble::MAX_LIGAND_ATOMS_PER_MEMBER)
                .ok_or_else(overflow)?,
        );
    }
    split(cfg.host_budget_bytes, cfg.max_inflight, row_bytes, output).ok_or_else(|| {
        let needed = scratch_bytes(row_bytes)
            .and_then(|n| n.checked_add(output))
            .and_then(|n| n.checked_add(MIN_TASK_HOST_BYTES))
            .unwrap_or(u64::MAX);
        usage_err(format!(
            "--verify-overlap needs a host budget of at least {needed} bytes for \
             verification scratch, one maximum output and fixed task overhead; \
             admission also requires space for the prepared payload"
        ))
    })
}

/// Count path spellings, just as the planning cache does. Borrow only the
/// small set of paths, never receptor payloads or CUDA resources.
pub(super) fn check_scope<'a>(
    tasks: impl Iterator<Item = &'a TaskDef>,
    limit: usize,
) -> Result<Vec<&'a str>, (u8, String)> {
    let mut paths = Vec::new();
    for task in tasks {
        if task.packed.is_none() {
            return Err(usage_err("--verify-overlap requires packed ligands"));
        }
        let path = task.dock.receptor_path.as_str();
        if !paths.contains(&path) {
            if paths.len() == limit {
                return Err(if limit == 1 {
                    usage_err("--verify-overlap requires one common receptor path for every task")
                } else {
                    usage_err(format!(
                        "--verify-overlap permits at most {limit} receptor paths"
                    ))
                });
            }
            paths.push(path);
        }
    }
    Ok(paths)
}

/// Only the owner uses these slots. Paths select a weak cache, not an
/// identity: load_pinned still reopens and hashes both files on every use.
/// Slots hold no strong references beyond the live tasks charged by the owner.
struct ReuseSlots<'a> {
    paths: Vec<&'a str>,
    first: screen_journal::InputReuse,
    others: Vec<screen_journal::InputReuse>,
}

impl<'a> ReuseSlots<'a> {
    fn new(paths: Vec<&'a str>, first: screen_journal::InputReuse) -> Self {
        let others = (1..paths.len())
            .map(|_| {
                let mut extra = screen_journal::InputReuse::default();
                extra.profile = first.profile.clone();
                extra
            })
            .collect();
        Self {
            paths,
            first,
            others,
        }
    }

    fn for_task(
        &mut self,
        task: &TaskDef,
    ) -> Result<&mut screen_journal::InputReuse, (u8, String)> {
        match self
            .paths
            .iter()
            .position(|p| *p == task.dock.receptor_path)
        {
            Some(0) => Ok(&mut self.first),
            Some(n) => Ok(&mut self.others[n - 1]),
            None => Err(exec_err("unplanned receptor in verification overlap")),
        }
    }
}

/// A panic becomes the task's reply, so the owner receives it, or `halt`
/// returns it, before anything further is committed.
fn contain_panic(work: impl FnOnce() -> Result<(), (u8, String)>) -> Result<(), (u8, String)> {
    // The worker returns after any failure, so broken state is never reused.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
        .unwrap_or_else(|_| Err(exec_err("verification worker panicked")))
}

/// Worker loop. It stops at its first error, so no later intent follows.
pub(super) fn verify_permitted(
    cfg: &ScreenArgs,
    tasks: TaskView<'_>,
    permits: Receiver<usize>,
    replies: Sender<Reply>,
    stop: &AtomicBool,
) {
    for index in permits {
        // Checked immediately before the durable intent.
        if stop.load(Ordering::SeqCst) {
            return;
        }
        let task = &tasks[index];
        let result = contain_panic(|| {
            cfg.recovery_profile
                .measure("admission_intent", || screen_journal::intent(cfg, task))
                .and_then(|()| screen_journal::verify_pinned_inputs(task, &cfg.recovery_profile))
        });
        let failed = result.is_err();
        if failed {
            stop.store(true, Ordering::SeqCst);
        }
        if replies.send((index, result)).is_err() || failed {
            return;
        }
    }
}

/// Owner side of the worker. Permits are issued in task order.
pub(super) struct Overlap<'a> {
    limit: usize,
    permits: Option<Sender<usize>>,
    /// Borrowed, so replies the owner never received outlive it.
    replies: &'a Receiver<Reply>,
    stop: &'a AtomicBool,
    issued: usize,
}

impl<'a> Overlap<'a> {
    pub(super) fn new(
        limit: usize,
        permits: Sender<usize>,
        replies: &'a Receiver<Reply>,
        stop: &'a AtomicBool,
    ) -> Self {
        Self {
            limit,
            permits: Some(permits),
            replies,
            stop,
            issued: 0,
        }
    }

    pub(super) fn limit(&self) -> usize {
        self.limit
    }

    pub(super) fn issued(&self) -> usize {
        self.issued
    }

    /// The caller must hold a free in-flight credit for this task.
    pub(super) fn permit(&mut self) {
        // A stopped worker has already queued the error the owner will receive.
        if let Some(permits) = &self.permits {
            let _ = permits.send(self.issued);
        }
        self.issued += 1;
    }

    /// Wait for the first verification of `index`. Always block, so wave
    /// composition does not depend on thread timing.
    pub(super) fn verified(&mut self, index: usize) -> Result<(), (u8, String)> {
        let (verified, result) = self
            .replies
            .recv()
            .map_err(|_| exec_err("verification worker disconnected"))?;
        if verified != index {
            return Err(exec_err(
                "verification worker returned an unexpected task ID",
            ));
        }
        result
    }

    /// No further permit or intent starts. One already started may complete.
    pub(super) fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.permits = None;
    }

    /// Stop and wait for the worker to exit, so no intent can race what the
    /// owner commits next. Returns an error the owner had not yet received.
    pub(super) fn halt(&mut self) -> Result<(), (u8, String)> {
        self.stop();
        let mut first = Ok(());
        for (_, result) in self.replies.iter() {
            first = first.and(result);
        }
        first
    }
}

impl Drop for Overlap<'_> {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Run `owner` beside a scoped `worker`. The first failure keeps its exit code,
/// and a worker error the owner never received, or a panic, is added to it.
fn supervise<T>(
    limit: usize,
    worker: impl FnOnce(Receiver<usize>, Sender<Reply>, &AtomicBool) + Send,
    owner: impl FnOnce(Overlap<'_>) -> Result<T, (u8, String)>,
) -> Result<T, (u8, String)> {
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let (permits, permitted) = channel::<usize>();
        // At most one reply per outstanding permit.
        let (sender, replies) = channel::<Reply>();
        let stop_ref = &stop;
        let worker = scope.spawn(move || worker(permitted, sender, stop_ref));
        let result = owner(Overlap::new(limit, permits, &replies, &stop));
        // `owner` dropped `Overlap`, which stops the worker: this cannot block.
        let joined = worker.join();
        let result = replies
            .try_iter()
            .fold(result, |result, (_, reply)| match (result, reply) {
                (Err(first), Err(later)) => Err(also_failed(first, "verification", &later.1)),
                (Ok(_), Err(later)) => Err(later),
                (result, Ok(())) => result,
            });
        match (joined, result) {
            (Ok(()), result) => result,
            (Err(_), Err(first)) => Err(also_failed(first, "verification", "worker panicked")),
            (Err(_), Ok(_)) => Err(exec_err("verification worker panicked")),
        }
    })
}

/// Run the owner with a scoped verification worker. CUDA never leaves the owner.
pub(super) fn drive(
    cfg: &ScreenArgs,
    tasks: TaskView<'_>,
    session: Option<&CudaSession>,
    cache: &mut WorkerGrids,
    reuse: screen_journal::InputReuse,
    limit: usize,
) -> Result<Outcome, (u8, String)> {
    // Without a journal there is no intent, and without an identity
    // `verify_inputs` checks nothing. Require both before the first permit.
    if cfg.journal.is_none()
        || tasks.iter().any(|task| {
            task.input_identity.is_none()
                || task.pins.is_none()
                || task.receptor_companion.is_none()
        })
    {
        return Err(exec_err(
            "--verify-overlap requires a journal and an input identity for every task",
        ));
    }
    let paths = check_scope(tasks.iter(), cfg.overlap_receptor_limit)?;
    partition(cfg, tasks.iter())?;
    let mut slots = ReuseSlots::new(paths, reuse);
    supervise(
        limit,
        |permitted, sender, stop| verify_permitted(cfg, tasks, permitted, sender, stop),
        |overlap| {
            drive_with_preparer(cfg, tasks, session, cache, Some(overlap), |index, _| {
                let reuse = slots.for_task(&tasks[index])?;
                let prepared = prepare_one(
                    index,
                    &tasks[index],
                    cfg.ragged_mc,
                    cfg.device_ordinal,
                    reuse,
                )?;
                if cfg.overlap_receptor_limit > 1 {
                    // Stream the second check independently of cache hits.
                    screen_journal::verify_pinned_inputs(&tasks[index], &cfg.recovery_profile)?;
                } else {
                    screen_journal::verify_inputs(&tasks[index], reuse)?;
                }
                Ok(Some(prepared))
            })
        },
    )
}
