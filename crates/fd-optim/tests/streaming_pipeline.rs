//! Drive the scheduler by delivering preparation, device, and writer events at
//! explicit monotone ticks. A ticket alone never acknowledges a consumer.

use std::collections::{BTreeMap, BTreeSet};

use fd_optim::streaming::{
    AttemptId, BatchCompatibilityKey, BatchId, BatchOutcome, BatchTicket, DeviceCapacity, Failure,
    PipelineConfig, PipelineError, ScientificBudget, ShapeClass, StreamingPipeline, TaskAttempt,
    TaskId, TaskSpec, TerminalStatus, WorkEstimate,
};

fn config(target_batch: usize) -> PipelineConfig {
    PipelineConfig {
        target_batch,
        max_wait: 5,
        host_items: 16,
        host_bytes: 512,
        staging_bytes: 256,
        output_items: 16,
        output_bytes: 256,
        alignment: 16,
        seed: 0x5eed,
    }
}

fn device(ordinal: u32, slots: usize, bytes: u64) -> DeviceCapacity {
    DeviceCapacity {
        ordinal,
        slots,
        bytes,
        grid_entries: 8,
    }
}

fn pipeline(
    config: PipelineConfig,
    devices: Vec<DeviceCapacity>,
    ids: impl IntoIterator<Item = u64>,
) -> StreamingPipeline {
    StreamingPipeline::new(config, devices, ids.into_iter().map(TaskId)).unwrap()
}

fn budget(id: u64) -> ScientificBudget {
    ScientificBudget {
        chains: 2,
        search_steps: 30 + id,
        max_evaluations: 300 + 2 * id,
        retained_candidates: 3,
    }
}

fn task(id: u64, grid: &str) -> TaskSpec {
    TaskSpec {
        id: TaskId(id),
        key: BatchCompatibilityKey {
            scorer_id: "vina".into(),
            grid_key: grid.into(),
            precision: "fp64".into(),
            atom_typing_policy: "xs-v1".into(),
        },
        shape: ShapeClass {
            atoms: 16,
            torsions: 3,
            chains: 2,
        },
        budget: budget(id),
        work: WorkEstimate {
            host_bytes: 20,
            staging_bytes: 9,
            device_bytes: 17,
            output_bytes: 12,
        },
    }
}

fn load(p: &mut StreamingPipeline, device: u32, key: &str, now: u64) {
    let load = p.start_grid_load(device, key, 16).unwrap();
    p.finish_grid_load(load, Ok(()), now).unwrap();
}

fn prepare(p: &mut StreamingPipeline, spec: TaskSpec, now: u64) {
    let id = spec.id;
    p.admit(spec).unwrap();
    p.finish_preparation(id, Ok(()), now).unwrap();
}

fn dispatch(p: &mut StreamingPipeline, now: u64) -> BatchTicket {
    p.dispatch(now).unwrap().expect("expected a dispatch")
}

fn ids(batch: &BatchTicket) -> BTreeSet<u64> {
    batch.tasks.iter().map(|attempt| attempt.id.0).collect()
}

fn ack(
    attempt: &TaskAttempt,
    result: Result<(), Failure>,
) -> (TaskId, AttemptId, Result<(), Failure>) {
    (attempt.id, attempt.attempt, result)
}

fn finish(p: &mut StreamingPipeline, batch: &BatchTicket) -> Vec<TaskAttempt> {
    let report = batch.tasks.iter().rev().map(|attempt| ack(attempt, Ok(())));
    p.complete_batch(batch.id, BatchOutcome::Finished(report.collect()))
        .unwrap()
}

fn write(p: &mut StreamingPipeline, attempts: Vec<TaskAttempt>) {
    for attempt in attempts {
        p.finish_write(attempt.id, attempt.attempt, Ok(())).unwrap();
    }
}

fn succeed(p: &mut StreamingPipeline, batch: &BatchTicket) {
    let attempts = finish(p, batch);
    assert_eq!(attempts.len(), batch.tasks.len());
    write(p, attempts);
}

fn usage(p: &StreamingPipeline) -> (usize, u64, u64, usize, u64) {
    let r = p.resources();
    (
        r.host_items,
        r.host_bytes,
        r.staging_bytes,
        r.output_items,
        r.output_bytes,
    )
}

fn terminal(p: &StreamingPipeline, id: u64, status: TerminalStatus) {
    assert_eq!(p.ledger().terminal(TaskId(id)), Some(status), "task {id}");
}

fn drained(p: &StreamingPipeline) {
    assert!(p.is_drained());
    assert_eq!(usage(p), (0, 0, 0, 0, 0));
}

#[test]
fn threshold_deadline_and_eof_flush_incompatible_tails() {
    let mut p = pipeline(config(2), vec![device(3, 1, 256)], 1..=5);
    load(&mut p, 3, "a", 0);
    load(&mut p, 3, "b", 0);
    prepare(&mut p, task(1, "a"), 1);
    assert!(p.dispatch(5).unwrap().is_none());

    prepare(&mut p, task(2, "a"), 5);
    let full = dispatch(&mut p, 5);
    assert_eq!(full.tasks.len(), 2);
    assert_eq!(ids(&full), BTreeSet::from([1, 2]));
    succeed(&mut p, &full);

    prepare(&mut p, task(3, "a"), 6);
    assert!(p.dispatch(10).unwrap().is_none());
    let aged = dispatch(&mut p, 11);
    assert_eq!(ids(&aged), BTreeSet::from([3]));
    succeed(&mut p, &aged);

    prepare(&mut p, task(4, "a"), 12);
    prepare(&mut p, task(5, "b"), 12);
    assert!(p.dispatch(12).unwrap().is_none());
    p.close();
    for id in [4, 5] {
        let tail = dispatch(&mut p, 12);
        assert_eq!(tail.tasks.len(), 1);
        assert_eq!(ids(&tail), BTreeSet::from([id]));
        succeed(&mut p, &tail);
    }
    for id in 1..=5 {
        terminal(&p, id, TerminalStatus::Completed);
    }
    drained(&p);
}

#[test]
fn receptor_load_and_failure_allow_unrelated_work_and_preserve_prep_ownership() {
    let mut p = pipeline(config(1), vec![device(3, 1, 128), device(7, 1, 128)], 1..=5);
    let first = p.start_grid_load(3, "cold", 16).unwrap();
    let second = p.start_grid_load(7, "cold", 16).unwrap();
    load(&mut p, 7, "warm", 0);
    prepare(&mut p, task(1, "cold"), 1);
    p.admit(task(2, "cold")).unwrap();
    prepare(&mut p, task(3, "warm"), 2);

    let warm = dispatch(&mut p, 2);
    assert_eq!(ids(&warm), BTreeSet::from([3]));
    succeed(&mut p, &warm);
    p.finish_grid_load(first, Err(Failure::Receptor), 3)
        .unwrap();
    assert_eq!(p.ledger().terminal(TaskId(1)), None);
    assert!(p.dispatch(3).unwrap().is_none());

    prepare(&mut p, task(4, "warm"), 4);
    let warm = dispatch(&mut p, 4);
    assert_eq!(ids(&warm), BTreeSet::from([4]));
    succeed(&mut p, &warm);

    p.finish_grid_load(second, Err(Failure::Receptor), 5)
        .unwrap();
    terminal(&p, 1, TerminalStatus::Failed(Failure::Receptor));
    assert_eq!(usage(&p), (1, 20, 0, 0, 0));
    prepare(&mut p, task(5, "warm"), 6);
    let warm = dispatch(&mut p, 6);
    assert_eq!(ids(&warm), BTreeSet::from([5]));
    succeed(&mut p, &warm);

    p.close();
    assert!(!p.is_drained());
    p.finish_preparation(TaskId(2), Ok(()), 7).unwrap();
    terminal(&p, 2, TerminalStatus::Failed(Failure::Receptor));
    for id in 1..=2 {
        assert!(p.ledger().attempts(TaskId(id)).is_empty());
    }
    drained(&p);
}

#[test]
fn rare_bucket_ages_from_grid_readiness_and_beats_new_hot_batches() {
    let mut p = pipeline(config(2), vec![device(3, 1, 256)], 1..=11);
    load(&mut p, 3, "hot", 0);
    let cold = p.start_grid_load(3, "rare", 16).unwrap();
    prepare(&mut p, task(1, "rare"), 0);

    for (tick, pair) in [(1, [2, 3]), (4, [4, 5])] {
        for id in pair {
            prepare(&mut p, task(id, "hot"), tick);
        }
        let hot = dispatch(&mut p, tick);
        assert_eq!(ids(&hot), BTreeSet::from(pair));
        succeed(&mut p, &hot);
    }

    p.finish_grid_load(cold, Ok(()), 10).unwrap();
    assert!(p.dispatch(10).unwrap().is_none());
    for (tick, pair) in [(12, [6, 7]), (14, [8, 9])] {
        for id in pair {
            prepare(&mut p, task(id, "hot"), tick);
        }
        let hot = dispatch(&mut p, tick);
        assert_eq!(ids(&hot), BTreeSet::from(pair));
        succeed(&mut p, &hot);
    }

    prepare(&mut p, task(10, "hot"), 15);
    prepare(&mut p, task(11, "hot"), 15);
    let rare = dispatch(&mut p, 15);
    assert_eq!(ids(&rare), BTreeSet::from([1]));
    succeed(&mut p, &rare);
    let hot = dispatch(&mut p, 15);
    assert_eq!(ids(&hot), BTreeSet::from([10, 11]));
    succeed(&mut p, &hot);
    p.close();
    drained(&p);
}

#[test]
fn memory_blocked_large_bucket_does_not_block_smaller_work() {
    let mut p = pipeline(config(1), vec![device(3, 3, 80)], 1..=3);
    load(&mut p, 3, "a", 0);
    prepare(&mut p, task(1, "a"), 1);
    let active = dispatch(&mut p, 1);

    let mut large = task(2, "a");
    large.shape.atoms = 100;
    large.work.device_bytes = 33;
    prepare(&mut p, large, 2);
    prepare(&mut p, task(3, "a"), 3);
    let small = dispatch(&mut p, 3);
    assert_eq!(ids(&small), BTreeSet::from([3]));
    assert!(p.dispatch(3).unwrap().is_none());

    succeed(&mut p, &active);
    assert!(p.dispatch(4).unwrap().is_none());
    succeed(&mut p, &small);
    let large = dispatch(&mut p, 4);
    assert_eq!(ids(&large), BTreeSet::from([2]));
    succeed(&mut p, &large);
    p.close();
    drained(&p);
}

#[test]
fn every_compatibility_field_and_shape_field_separates_batches() {
    for change in 0..7 {
        let mut p = pipeline(config(2), vec![device(3, 1, 256)], 1..=3);
        load(&mut p, 3, "a", 0);
        load(&mut p, 3, "b", 0);
        let mut different = task(2, "a");
        match change {
            0 => different.key.scorer_id = "other".into(),
            1 => different.key.grid_key = "b".into(),
            2 => different.key.precision = "fp32".into(),
            3 => different.key.atom_typing_policy = "xs-v2".into(),
            4 => different.shape.atoms += 1,
            5 => different.shape.torsions += 1,
            6 => {
                different.shape.chains += 1;
                different.budget.chains += 1;
            }
            _ => unreachable!(),
        }
        prepare(&mut p, task(1, "a"), 0);
        prepare(&mut p, different, 0);
        assert!(p.dispatch(1).unwrap().is_none(), "change {change}");
        prepare(&mut p, task(3, "a"), 1);
        let full = dispatch(&mut p, 1);
        assert_eq!(full.tasks.len(), 2);
        assert_eq!(ids(&full), BTreeSet::from([1, 3]), "change {change}");
        succeed(&mut p, &full);
        p.close();
        let tail = dispatch(&mut p, 1);
        assert_eq!(ids(&tail), BTreeSet::from([2]));
        succeed(&mut p, &tail);
        drained(&p);
    }
}

#[test]
fn padded_reservations_bound_slots_and_bytes_on_one_two_and_four_devices() {
    for device_count in [1_u32, 2, 4] {
        for (slots, bytes) in [(2, 128), (3, 80)] {
            let ordinals: Vec<_> = (0..device_count).map(|i| 3 + 2 * i).collect();
            let devices = ordinals
                .iter()
                .map(|&id| device(id, slots, bytes))
                .collect();
            let total = 2 * u64::from(device_count) + 1;
            let mut p = pipeline(config(1), devices, 1..=total);
            for &ordinal in &ordinals {
                load(&mut p, ordinal, "a", 0);
            }
            for id in 1..=total {
                prepare(&mut p, task(id, "a"), 1);
            }

            let mut active = Vec::new();
            let mut by_device = BTreeMap::new();
            let mut launched = BTreeSet::new();
            for _ in 1..total {
                let ticket = dispatch(&mut p, 1);
                assert_eq!(ticket.tasks.len(), 1);
                assert!(launched.insert(ticket.tasks[0].id));
                *by_device.entry(ticket.device).or_insert(0) += 1;
                active.push(ticket);
            }
            assert_eq!(
                by_device,
                ordinals.into_iter().map(|ordinal| (ordinal, 2)).collect()
            );
            assert!(p.dispatch(1).unwrap().is_none());

            let inflight = total - 1;
            assert_eq!(
                usage(&p),
                (
                    total as usize,
                    20 * total + 16 * inflight,
                    16 * inflight,
                    inflight as usize,
                    12 * inflight
                )
            );

            let last = active.pop().unwrap();
            let writable = finish(&mut p, &last);
            assert_eq!(writable.len(), 1);
            assert_eq!(
                usage(&p),
                (
                    total as usize,
                    20 * total + 16 * (inflight - 1),
                    16 * (inflight - 1),
                    inflight as usize,
                    12 * inflight
                )
            );
            let next = dispatch(&mut p, 2);
            assert_eq!(next.device, last.device);
            assert!(launched.insert(next.tasks[0].id));
            assert_eq!(launched.len(), total as usize);
            write(&mut p, writable);
            succeed(&mut p, &next);
            for ticket in active.iter().rev() {
                succeed(&mut p, ticket);
            }
            p.close();
            drained(&p);
        }
    }
}

#[test]
fn oversize_and_overflow_do_not_reserve_resources() {
    let c = PipelineConfig {
        host_bytes: 64,
        ..config(1)
    };
    let mut p = pipeline(c, vec![device(3, 1, 64)], [1, 5, 6]);
    load(&mut p, 3, "a", 0);
    let mut oversized = task(1, "a");
    oversized.work.host_bytes = 65;
    assert!(matches!(p.admit(oversized), Err(PipelineError::Oversize)));
    terminal(&p, 1, TerminalStatus::Failed(Failure::Capacity));

    let mut grid_plus_work = task(5, "a");
    grid_plus_work.work.device_bytes = 49; // 64 padded + 16 immutable grid bytes
    if p.admit(grid_plus_work).is_ok() {
        p.finish_preparation(TaskId(5), Ok(()), 1).unwrap();
    }
    prepare(&mut p, task(6, "a"), 1);
    p.close();
    let fits = dispatch(&mut p, 1);
    assert_eq!(ids(&fits), BTreeSet::from([6]));
    succeed(&mut p, &fits);
    assert!(p.dispatch(1).unwrap().is_none());
    terminal(&p, 5, TerminalStatus::Failed(Failure::Capacity));
    assert!(p.ledger().attempts(TaskId(5)).is_empty());
    drained(&p);

    let c = PipelineConfig {
        host_bytes: u64::MAX,
        staging_bytes: u64::MAX,
        ..config(1)
    };
    let mut p = pipeline(c, vec![device(3, 1, u64::MAX)], 2..=4);
    for id in 2..=4 {
        let mut overflow = task(id, "a");
        match id {
            2 => overflow.work.staging_bytes = u64::MAX,
            3 => overflow.work.device_bytes = u64::MAX,
            4 => overflow.work.host_bytes = u64::MAX,
            _ => unreachable!(),
        }
        assert!(
            matches!(p.admit(overflow), Err(PipelineError::Overflow)),
            "task {id}"
        );
        assert_eq!(usage(&p), (0, 0, 0, 0, 0));
        assert!(p.ledger().attempts(TaskId(id)).is_empty());
    }
    p.close();
    drained(&p);
}

#[test]
fn host_item_and_byte_backpressure_last_until_the_writer_acknowledges() {
    for (host_items, host_bytes) in [(1, 128), (8, 36)] {
        let c = PipelineConfig {
            host_items,
            host_bytes,
            ..config(1)
        };
        let mut p = pipeline(c, vec![device(3, 2, 128)], 1..=2);
        load(&mut p, 3, "a", 0);
        prepare(&mut p, task(1, "a"), 0);
        let first = dispatch(&mut p, 0);
        assert_eq!(usage(&p), (1, 36, 16, 1, 12));
        assert!(matches!(
            p.admit(task(2, "a")),
            Err(PipelineError::Backpressure)
        ));
        assert_eq!(usage(&p), (1, 36, 16, 1, 12));

        let writer = finish(&mut p, &first);
        assert_eq!(usage(&p), (1, 20, 0, 1, 12));
        assert!(matches!(
            p.admit(task(2, "a")),
            Err(PipelineError::Backpressure)
        ));
        assert_eq!(p.ledger().terminal(TaskId(2)), None);
        assert!(p.ledger().attempts(TaskId(2)).is_empty());

        write(&mut p, writer);
        assert_eq!(usage(&p), (0, 0, 0, 0, 0));
        prepare(&mut p, task(2, "a"), 1);
        let second = dispatch(&mut p, 1);
        assert_eq!(ids(&second), BTreeSet::from([2]));
        succeed(&mut p, &second);
        p.close();
        drained(&p);
    }
}

#[test]
fn output_item_and_byte_credits_are_reserved_at_launch_and_gate_new_launches() {
    for (output_items, output_bytes) in [(1, 128), (8, 12)] {
        let c = PipelineConfig {
            output_items,
            output_bytes,
            ..config(2)
        };
        let mut p = pipeline(c, vec![device(3, 2, 128)], 1..=2);
        load(&mut p, 3, "a", 0);
        prepare(&mut p, task(1, "a"), 0);
        prepare(&mut p, task(2, "a"), 0);
        p.close();

        let first = dispatch(&mut p, 0);
        assert_eq!(first.tasks.len(), 1);
        assert_eq!(usage(&p), (2, 56, 16, 1, 12));
        assert!(p.dispatch(1).unwrap().is_none());
        let writer = finish(&mut p, &first);
        assert_eq!(usage(&p), (2, 40, 0, 1, 12));
        assert!(p.dispatch(2).unwrap().is_none());
        assert!(!p.is_drained());

        write(&mut p, writer);
        let second = dispatch(&mut p, 3);
        assert_eq!(second.tasks.len(), 1);
        assert_ne!(ids(&first), ids(&second));
        succeed(&mut p, &second);
        drained(&p);
    }
}

#[test]
fn staging_credit_remains_charged_until_device_completion() {
    let c = PipelineConfig {
        staging_bytes: 31,
        ..config(2)
    };
    let mut p = pipeline(c, vec![device(3, 2, 128)], 1..=2);
    load(&mut p, 3, "a", 0);
    for id in 1..=2 {
        let mut small_staging = task(id, "a");
        small_staging.work.staging_bytes = 5;
        prepare(&mut p, small_staging, 0);
    }
    p.close();

    let first = dispatch(&mut p, 0);
    assert_eq!(first.tasks.len(), 1);
    assert_eq!(usage(&p), (2, 56, 16, 1, 12));
    assert!(p.dispatch(1).unwrap().is_none());

    let writer = finish(&mut p, &first);
    assert_eq!(usage(&p), (2, 40, 0, 1, 12));
    let second = dispatch(&mut p, 1);
    assert_eq!(second.tasks.len(), 1);
    assert_eq!(usage(&p), (2, 56, 16, 2, 24));
    succeed(&mut p, &second);
    write(&mut p, writer);
    drained(&p);
}

#[test]
fn duplicate_manifest_and_unindexed_admission_are_rejected() {
    let duplicate = StreamingPipeline::new(
        config(1),
        vec![device(3, 1, 128)],
        [TaskId(8), TaskId(3), TaskId(8)],
    );
    assert!(matches!(
        duplicate,
        Err(PipelineError::DuplicateTask(TaskId(8)))
    ));

    let mut p = pipeline(config(1), vec![device(3, 1, 128)], [8]);
    assert!(p.admit(task(3, "a")).is_err());
    p.close();
    terminal(&p, 8, TerminalStatus::Failed(Failure::Unadmitted));
    assert!(p.admit(task(8, "a")).is_err());
    assert_eq!(p.ledger().terminal(TaskId(3)), None);
    drained(&p);
}

#[test]
fn malformed_completion_is_atomic_and_exact_out_of_order_acks_are_accepted() {
    let mut p = pipeline(config(2), vec![device(3, 2, 192)], 1..=4);
    load(&mut p, 3, "a", 0);
    for id in 1..=4 {
        prepare(&mut p, task(id, "a"), 0);
    }
    p.close();
    let older = dispatch(&mut p, 0);
    let newer = dispatch(&mut p, 0);
    assert!(newer.id > older.id);
    assert_eq!(older.tasks.len(), 2);
    assert_eq!(newer.tasks.len(), 2);
    let [a, b] = newer.tasks.as_slice() else {
        panic!("expected two attempts");
    };
    let before = usage(&p);
    assert_eq!(before, (4, 144, 64, 4, 48));
    for (batch, entries) in [
        (newer.id, vec![ack(a, Err(Failure::Device))]),
        (newer.id, vec![ack(a, Err(Failure::Device)), ack(a, Ok(()))]),
        (
            newer.id,
            vec![ack(a, Err(Failure::Device)), (b.id, a.attempt, Ok(()))],
        ),
        (
            newer.id,
            vec![ack(a, Err(Failure::Device)), ack(&older.tasks[0], Ok(()))],
        ),
        (
            newer.id,
            vec![
                ack(a, Err(Failure::Device)),
                (TaskId(99), b.attempt, Ok(())),
            ],
        ),
        (
            newer.id,
            vec![ack(a, Err(Failure::Device)), ack(b, Ok(())), ack(a, Ok(()))],
        ),
        (
            BatchId(newer.id.0 + 1),
            vec![ack(a, Err(Failure::Device)), ack(b, Ok(()))],
        ),
    ] {
        assert!(p
            .complete_batch(batch, BatchOutcome::Finished(entries))
            .is_err());
        assert_eq!(usage(&p), before);
        for attempt in older.tasks.iter().chain(&newer.tasks) {
            assert_eq!(p.ledger().terminal(attempt.id), None);
            assert_eq!(p.ledger().attempts(attempt.id), &[attempt.attempt]);
        }
    }
    assert!(p.finish_write(a.id, a.attempt, Ok(())).is_err());
    assert_eq!(usage(&p), before);
    assert!(p.invalidate_grid(3, "a").is_err());

    let newer_writer = finish(&mut p, &newer);
    assert_eq!(newer_writer.len(), 2);
    assert_eq!(usage(&p), (4, 112, 32, 4, 48));
    write(&mut p, newer_writer);
    let before = usage(&p);
    assert!(p
        .complete_batch(
            newer.id,
            BatchOutcome::Finished(vec![
                ack(b, Err(Failure::Device)),
                ack(a, Err(Failure::Device)),
            ])
        )
        .is_err());
    assert!(p
        .finish_write(a.id, a.attempt, Err(Failure::Writer))
        .is_err());
    assert_eq!(usage(&p), before);
    terminal(&p, a.id.0, TerminalStatus::Completed);
    terminal(&p, b.id.0, TerminalStatus::Completed);
    succeed(&mut p, &older);
    drained(&p);
}

#[test]
fn prelaunch_oom_splits_without_repeating_width_or_changing_task_rng_and_budget() {
    let mut baseline = pipeline(config(1), vec![device(7, 1, 256)], 1..=4);
    load(&mut baseline, 7, "a", 0);
    let mut keys = BTreeMap::new();
    for id in (1..=4).rev() {
        prepare(&mut baseline, task(id, "a"), 1);
        let ticket = dispatch(&mut baseline, 1);
        assert_eq!(ids(&ticket), BTreeSet::from([id]));
        assert_eq!(ticket.tasks[0].budget, budget(id));
        keys.insert(TaskId(id), ticket.tasks[0].rng_key);
        succeed(&mut baseline, &ticket);
    }
    assert_eq!(keys.values().copied().collect::<BTreeSet<_>>().len(), 4);
    baseline.close();
    drained(&baseline);

    let mut p = pipeline(config(4), vec![device(3, 1, 256)], 1..=4);
    load(&mut p, 3, "a", 0);
    for id in 1..=4 {
        prepare(&mut p, task(id, "a"), 1);
    }
    let original = dispatch(&mut p, 6);
    assert_eq!(original.tasks.len(), 4);
    assert_eq!(ids(&original), BTreeSet::from([1, 2, 3, 4]));
    for attempt in &original.tasks {
        assert_eq!(attempt.rng_key, keys[&attempt.id]);
        assert_eq!(attempt.budget, budget(attempt.id.0));
    }
    assert!(p
        .complete_batch(original.id, BatchOutcome::PrelaunchOom)
        .unwrap()
        .is_empty());
    assert_eq!(usage(&p), (4, 80, 0, 0, 0));

    let mut retried = BTreeSet::new();
    for _ in 0..4 {
        if retried.len() == 4 {
            break;
        }
        // No additional time or EOF is needed to retry already aged work.
        let retry = dispatch(&mut p, 6);
        assert!(retry.id > original.id);
        assert!((1..original.tasks.len()).contains(&retry.tasks.len()));
        let before = usage(&p);
        let late = original
            .tasks
            .iter()
            .map(|attempt| ack(attempt, Ok(())))
            .collect();
        assert!(p
            .complete_batch(original.id, BatchOutcome::Finished(late))
            .is_err());
        let mut stale: Vec<_> = retry
            .tasks
            .iter()
            .map(|attempt| ack(attempt, Ok(())))
            .collect();
        let prior = original
            .tasks
            .iter()
            .find(|old| old.id == stale[0].0)
            .unwrap();
        stale[0].1 = prior.attempt;
        assert!(p
            .complete_batch(retry.id, BatchOutcome::Finished(stale))
            .is_err());
        assert_eq!(usage(&p), before);
        for attempt in &retry.tasks {
            assert!(retried.insert(attempt.id), "task was retried twice");
            let prior = original
                .tasks
                .iter()
                .find(|old| old.id == attempt.id)
                .unwrap();
            assert!(attempt.attempt > prior.attempt);
            assert_eq!(attempt.rng_key, keys[&attempt.id]);
            assert_eq!(attempt.budget, budget(attempt.id.0));
            assert_eq!(
                p.ledger().attempts(attempt.id),
                &[prior.attempt, attempt.attempt]
            );
        }
        succeed(&mut p, &retry);
    }
    assert_eq!(
        retried,
        BTreeSet::from([TaskId(1), TaskId(2), TaskId(3), TaskId(4)])
    );
    assert!(p.dispatch(6).unwrap().is_none());
    p.close();
    for id in 1..=4 {
        terminal(&p, id, TerminalStatus::Completed);
    }
    drained(&p);

    for device_count in [2, 4] {
        let ordinals = [9, 12, 15, 18];
        let selected = &ordinals[..device_count];
        let devices = selected.iter().map(|&id| device(id, 1, 128)).collect();
        let mut routed = pipeline(config(1), devices, 1..=4);
        for &ordinal in selected {
            load(&mut routed, ordinal, "a", 0);
        }
        for id in [3, 1, 4, 2] {
            prepare(&mut routed, task(id, "a"), 1);
        }
        for _ in 0..(4 / device_count) {
            let tickets: Vec<_> = (0..device_count)
                .map(|_| dispatch(&mut routed, 1))
                .collect();
            assert_eq!(
                tickets
                    .iter()
                    .map(|ticket| ticket.device)
                    .collect::<BTreeSet<_>>(),
                selected.iter().copied().collect()
            );
            for ticket in tickets.iter().rev() {
                let attempt = &ticket.tasks[0];
                assert_eq!(attempt.budget, budget(attempt.id.0));
                assert_eq!(attempt.rng_key, keys[&attempt.id]);
                succeed(&mut routed, ticket);
            }
        }
        routed.close();
        for id in 1..=4 {
            terminal(&routed, id, TerminalStatus::Completed);
        }
        drained(&routed);
    }
}

#[test]
fn singleton_prelaunch_oom_is_terminal_capacity() {
    let mut p = pipeline(config(1), vec![device(3, 1, 128)], [1]);
    load(&mut p, 3, "a", 0);
    prepare(&mut p, task(1, "a"), 0);
    let only = dispatch(&mut p, 0);
    assert!(p
        .complete_batch(only.id, BatchOutcome::PrelaunchOom)
        .unwrap()
        .is_empty());
    terminal(&p, 1, TerminalStatus::Failed(Failure::Capacity));
    assert_eq!(p.ledger().attempts(TaskId(1)), &[only.tasks[0].attempt]);
    p.close();
    assert!(p.dispatch(1).unwrap().is_none());
    drained(&p);
}

#[test]
fn failed_device_retires_its_work_while_other_device_and_writer_continue() {
    let mut p = pipeline(config(1), vec![device(3, 1, 128), device(7, 1, 64)], 1..=5);
    load(&mut p, 3, "a", 0);
    load(&mut p, 7, "b", 0);
    prepare(&mut p, task(1, "a"), 1);
    let published_later = dispatch(&mut p, 1);
    assert_eq!(published_later.device, 3);
    let writer = finish(&mut p, &published_later);

    prepare(&mut p, task(2, "a"), 2);
    let failed = dispatch(&mut p, 2);
    assert_eq!(failed.device, 3);
    let mut too_large_for_survivor = task(3, "a");
    too_large_for_survivor.work.device_bytes = 65;
    prepare(&mut p, too_large_for_survivor, 2);
    prepare(&mut p, task(4, "b"), 2);
    let live = dispatch(&mut p, 2);
    assert_eq!(live.device, 7);
    assert_eq!(usage(&p), (4, 112, 32, 3, 36));

    p.fail_device(3).unwrap();
    terminal(&p, 2, TerminalStatus::Failed(Failure::Device));
    assert!(p.ledger().attempts(TaskId(3)).is_empty());
    assert_eq!(p.ledger().terminal(TaskId(1)), None);
    assert_eq!(p.ledger().terminal(TaskId(4)), None);
    let before = usage(&p);
    assert_eq!((before.2, before.3, before.4), (16, 2, 24));
    assert!(p
        .complete_batch(
            failed.id,
            BatchOutcome::Finished(vec![ack(&failed.tasks[0], Ok(()))])
        )
        .is_err());
    assert_eq!(usage(&p), before);

    succeed(&mut p, &live);
    write(&mut p, writer);
    terminal(&p, 1, TerminalStatus::Completed);
    terminal(&p, 4, TerminalStatus::Completed);
    prepare(&mut p, task(5, "b"), 3);
    let next = dispatch(&mut p, 3);
    assert_eq!(next.device, 7);
    assert_eq!(ids(&next), BTreeSet::from([5]));
    succeed(&mut p, &next);
    p.close();
    assert!(p.dispatch(3).unwrap().is_none());
    assert!(matches!(
        p.ledger().terminal(TaskId(3)),
        Some(TerminalStatus::Failed(Failure::Device | Failure::Capacity))
    ));
    terminal(&p, 5, TerminalStatus::Completed);
    drained(&p);
}

#[test]
fn prep_device_and_writer_errors_account_for_every_input() {
    let mut p = pipeline(config(2), vec![device(3, 1, 128)], 1..=4);
    load(&mut p, 3, "a", 0);
    for (id, failure) in [(1, Failure::Toolkit), (2, Failure::Chemistry)] {
        p.admit(task(id, "a")).unwrap();
        p.finish_preparation(TaskId(id), Err(failure), 1).unwrap();
        assert!(p.ledger().attempts(TaskId(id)).is_empty());
    }
    assert_eq!(usage(&p), (0, 0, 0, 0, 0));
    prepare(&mut p, task(3, "a"), 2);
    prepare(&mut p, task(4, "a"), 2);
    p.close();

    let mixed = dispatch(&mut p, 2);
    let [a, b] = mixed.tasks.as_slice() else {
        panic!("expected both valid tasks");
    };
    let writer = p
        .complete_batch(
            mixed.id,
            BatchOutcome::Finished(vec![ack(b, Err(Failure::Device)), ack(a, Ok(()))]),
        )
        .unwrap();
    assert_eq!(writer.len(), 1);
    assert_eq!(writer[0].id, a.id);
    assert_eq!(writer[0].attempt, a.attempt);
    assert_eq!(usage(&p), (1, 20, 0, 1, 12));
    p.finish_write(a.id, a.attempt, Err(Failure::Writer))
        .unwrap();
    terminal(&p, 1, TerminalStatus::Failed(Failure::Toolkit));
    terminal(&p, 2, TerminalStatus::Failed(Failure::Chemistry));
    terminal(&p, b.id.0, TerminalStatus::Failed(Failure::Device));
    terminal(&p, a.id.0, TerminalStatus::Failed(Failure::Writer));
    assert!(p.dispatch(3).unwrap().is_none());
    drained(&p);
}

#[test]
fn cancellation_keeps_prep_device_grid_and_writer_credits_until_safe_ack() {
    for teardown in [false, true] {
        let d = DeviceCapacity {
            grid_entries: 1,
            ..device(3, 1, 128)
        };
        let mut p = pipeline(config(1), vec![d], 1..=5);
        load(&mut p, 3, "a", 0);
        p.admit(task(2, "a")).unwrap();
        prepare(&mut p, task(5, "a"), 1);
        let done = dispatch(&mut p, 1);
        assert_eq!(ids(&done), BTreeSet::from([5]));
        let writer = finish(&mut p, &done);

        prepare(&mut p, task(4, "a"), 2);
        let active = dispatch(&mut p, 2);
        assert_eq!(ids(&active), BTreeSet::from([4]));
        prepare(&mut p, task(3, "a"), 2);
        p.cancel();
        p.cancel();
        p.close();
        assert!(p.admit(task(1, "a")).is_err());
        assert!(p.dispatch(3).unwrap().is_none());
        terminal(&p, 1, TerminalStatus::Cancelled);
        terminal(&p, 3, TerminalStatus::Cancelled);
        assert!(p.ledger().attempts(TaskId(3)).is_empty());
        assert_eq!(usage(&p), (3, 76, 16, 2, 24));
        assert!(p.invalidate_grid(3, "a").is_err());
        assert!(!p.is_drained());

        p.finish_preparation(TaskId(2), Ok(()), 4).unwrap();
        terminal(&p, 2, TerminalStatus::Cancelled);
        assert_eq!(usage(&p), (2, 56, 16, 2, 24));
        if teardown {
            p.fail_device(3).unwrap();
            assert!(p
                .complete_batch(active.id, BatchOutcome::PrelaunchOom)
                .is_err());
        } else {
            assert!(finish(&mut p, &active).is_empty());
        }
        terminal(&p, 4, TerminalStatus::Cancelled);
        assert_eq!(usage(&p), (1, 20, 0, 1, 12));
        assert_eq!(p.ledger().terminal(TaskId(5)), None);
        assert!(!p.is_drained());

        assert!(p
            .finish_write(TaskId(5), active.tasks[0].attempt, Ok(()))
            .is_err());
        assert_eq!(usage(&p), (1, 20, 0, 1, 12));
        write(&mut p, writer);
        terminal(&p, 5, TerminalStatus::Cancelled);
        drained(&p);
    }
}

#[test]
fn grid_cache_protects_pending_and_shared_pins_and_reloads_new_keys() {
    let d = DeviceCapacity {
        grid_entries: 1,
        ..device(3, 2, 128)
    };
    let mut p = pipeline(config(1), vec![d], 1..=3);
    let pending = p.start_grid_load(3, "a", 16).unwrap();
    let stale = pending.clone();
    assert!(matches!(
        p.start_grid_load(3, "a", 16),
        Err(PipelineError::InvalidState)
    ));
    assert!(p.invalidate_grid(3, "a").is_err());
    assert!(p.start_grid_load(3, "a", 32).is_err());
    assert!(p.start_grid_load(3, "b", 16).is_err());
    prepare(&mut p, task(1, "a"), 1);
    prepare(&mut p, task(2, "a"), 1);
    assert!(p.dispatch(1).unwrap().is_none());
    p.finish_grid_load(pending, Ok(()), 2).unwrap();

    let a1 = dispatch(&mut p, 2);
    let a2 = dispatch(&mut p, 2);
    assert!(p.invalidate_grid(3, "a").is_err());
    assert!(p.start_grid_load(3, "b", 16).is_err());
    succeed(&mut p, &a1);
    assert!(p.invalidate_grid(3, "a").is_err());
    assert!(p.start_grid_load(3, "b", 16).is_err());
    succeed(&mut p, &a2);

    p.invalidate_grid(3, "a").unwrap();
    load(&mut p, 3, "b", 3);
    prepare(&mut p, task(3, "a"), 3);
    assert!(p.dispatch(3).unwrap().is_none());
    p.invalidate_grid(3, "b").unwrap();
    let fresh = p.start_grid_load(3, "a", 16).unwrap();
    assert!(matches!(
        p.finish_grid_load(stale, Ok(()), 4),
        Err(PipelineError::Stale)
    ));
    assert!(p.dispatch(4).unwrap().is_none());
    p.finish_grid_load(fresh, Ok(()), 4).unwrap();
    let reloaded = dispatch(&mut p, 4);
    assert_eq!(ids(&reloaded), BTreeSet::from([3]));
    succeed(&mut p, &reloaded);
    p.close();
    drained(&p);
}

#[test]
fn grid_evictions_are_reported_to_the_device_owner_before_load_and_launch() {
    let mut p = pipeline(config(1), vec![device(3, 1, 128)], [1]);
    for key in ["oldest", "idle"] {
        let load = p.start_grid_load(3, key, 48).unwrap();
        assert!(load.evicted_grids().is_empty());
        p.finish_grid_load(load, Ok(()), 0).unwrap();
    }

    let load = p.start_grid_load(3, "selected", 48).unwrap();
    assert_eq!(load.evicted_grids(), ["oldest"]);
    p.finish_grid_load(load, Ok(()), 1).unwrap();
    let mut work = task(1, "selected");
    work.work.device_bytes = 33;
    prepare(&mut p, work, 1);

    let batch = dispatch(&mut p, 1);
    assert_eq!(batch.grid_key, "selected");
    assert_eq!(batch.evicted_grids, ["idle"]);
    succeed(&mut p, &batch);
    p.close();
    drained(&p);
}

#[test]
fn pending_grid_is_drained_by_ack_or_confirmed_device_teardown() {
    let mut p = pipeline(config(1), vec![device(3, 1, 128), device(7, 1, 128)], []);
    let acked = p.start_grid_load(3, "a", 16).unwrap();
    let retired = p.start_grid_load(7, "a", 16).unwrap();
    p.cancel();
    assert!(!p.is_drained());
    p.finish_grid_load(acked, Ok(()), 1).unwrap();
    assert!(!p.is_drained());
    p.fail_device(7).unwrap();
    drained(&p);
    assert!(p.finish_grid_load(retired, Ok(()), 2).is_err());
    drained(&p);
}

#[test]
fn pending_grid_bytes_are_charged_and_checked_before_starting_another_load() {
    let mut p = pipeline(config(1), vec![device(3, 1, u64::MAX)], []);
    let large = p.start_grid_load(3, "large", u64::MAX - 15).unwrap();
    assert!(p.start_grid_load(3, "would-overflow", 16).is_err());
    let exact = p.start_grid_load(3, "fits", 15).unwrap();
    p.close();
    p.finish_grid_load(large, Ok(()), 1).unwrap();
    assert!(!p.is_drained());
    p.finish_grid_load(exact, Ok(()), 2).unwrap();
    drained(&p);
}

#[test]
fn empty_and_all_invalid_manifests_drain_without_launches() {
    let mut empty = pipeline(config(1), vec![device(3, 1, 128)], []);
    assert!(!empty.is_drained());
    assert!(empty.dispatch(0).unwrap().is_none());
    empty.close();
    empty.close();
    drained(&empty);

    let mut invalid = pipeline(config(1), vec![device(3, 1, 128)], 1..=2);
    for id in 1..=2 {
        invalid.admit(task(id, "a")).unwrap();
        invalid
            .finish_preparation(TaskId(id), Err(Failure::Chemistry), id)
            .unwrap();
        terminal(&invalid, id, TerminalStatus::Failed(Failure::Chemistry));
        assert!(invalid.ledger().attempts(TaskId(id)).is_empty());
    }
    invalid.close();
    assert!(invalid.dispatch(2).unwrap().is_none());
    drained(&invalid);
}

#[test]
fn mixed_shape_dispatch_preserves_grid_key_work_and_individual_budgets() {
    let mut p = pipeline(config(2), vec![device(0, 1, 128)], 1..=3);
    load(&mut p, 0, "a", 0);
    load(&mut p, 0, "b", 0);
    prepare(&mut p, task(1, "a"), 1);
    let mut different = task(2, "a");
    different.shape.torsions = 12;
    different.shape.atoms = 47;
    prepare(&mut p, different, 1);
    prepare(&mut p, task(3, "b"), 1);
    assert!(p.dispatch(1).unwrap().is_none());
    let mixed = p.dispatch_mixed_shapes(1).unwrap().unwrap();
    assert_eq!(ids(&mixed), BTreeSet::from([1, 2]));
    assert_eq!(mixed.grid_key, "a");
    for a in &mixed.tasks {
        assert_eq!(a.budget, budget(a.id.0));
    }
    succeed(&mut p, &mixed);
    p.close();
    let last = p.dispatch_mixed_shapes(2).unwrap().unwrap();
    assert_eq!(ids(&last), BTreeSet::from([3]));
    succeed(&mut p, &last);
    drained(&p);
}

#[test]
fn prefetch_reserves_before_read_and_transfers_after_output_backpressure() {
    let mut cfg = config(2);
    cfg.host_items = 3;
    cfg.output_items = 2;
    let mut p = pipeline(cfg, vec![device(0, 1, 512)], 0..3);
    load(&mut p, 0, "g", 0);
    prepare(&mut p, task(0, "g"), 0);
    prepare(&mut p, task(1, "g"), 0);
    let envelope = p.reserve_input(TaskId(2), 20, 9).unwrap();
    assert_eq!(envelope, 512 - 40 - 32); // 2 aligned staging leases
    assert_eq!(usage(&p), (3, 480, 0, 0, 0));
    let batch = dispatch(&mut p, 0);
    assert_eq!(batch.tasks.len(), 2);
    assert_eq!(usage(&p), (3, 512, 32, 2, 24));
    let acks = finish(&mut p, &batch);
    p.close(); // EOF may arrive after the producer starts and before handoff.
    assert_eq!(p.ledger().terminal(TaskId(2)), None);
    assert!(!p.is_drained());
    let before = usage(&p);
    assert_eq!(p.admit(task(2, "g")), Err(PipelineError::Backpressure));
    assert_eq!(usage(&p), before);
    write(&mut p, acks);
    assert_eq!(usage(&p), (1, envelope, 0, 0, 0));
    prepare(&mut p, task(2, "g"), 1);
    assert_eq!(usage(&p), (1, 20, 0, 0, 0));
    p.close();
    let last = dispatch(&mut p, 1);
    succeed(&mut p, &last);
    assert!(p.is_drained());
    assert_eq!(usage(&p), (0, 0, 0, 0, 0));
}

#[test]
fn cancelled_input_retains_its_reservation_until_producer_acknowledgement() {
    let mut p = pipeline(config(1), vec![device(0, 1, 512)], 0..1);
    assert_eq!(
        p.reserve_input(TaskId(0), 512, 1),
        Err(PipelineError::Backpressure)
    );
    let envelope = p.reserve_input(TaskId(0), 20, 1).unwrap();
    p.close();
    assert_eq!(p.release_input(TaskId(100)), Err(PipelineError::Stale));
    p.cancel();
    assert_eq!(
        p.ledger().terminal(TaskId(0)),
        Some(TerminalStatus::Cancelled)
    );
    assert!(!p.is_drained());
    assert_eq!(usage(&p), (1, envelope, 0, 0, 0));
    p.release_input(TaskId(0)).unwrap();
    assert_eq!(p.release_input(TaskId(0)), Err(PipelineError::Stale));
    assert!(p.is_drained());
    assert_eq!(usage(&p), (0, 0, 0, 0, 0));
}

#[test]
fn input_acknowledgements_settle_oversize_and_dropped_eof_payloads() {
    let mut p = pipeline(config(1), vec![device(0, 1, 512)], 0..2);
    let cap = p.reserve_input(TaskId(0), 1, 16).unwrap();
    let mut oversized = task(0, "g");
    oversized.work.host_bytes = cap + 1;
    assert_eq!(p.admit(oversized), Err(PipelineError::Oversize));
    assert_eq!(
        p.ledger().terminal(TaskId(0)),
        Some(TerminalStatus::Failed(Failure::Capacity))
    );
    p.reserve_input(TaskId(1), 1, 16).unwrap();
    p.close();
    p.release_input(TaskId(1)).unwrap();
    assert_eq!(
        p.ledger().terminal(TaskId(1)),
        Some(TerminalStatus::Failed(Failure::Unadmitted))
    );
    assert!(p.is_drained());
    assert_eq!(usage(&p), (0, 0, 0, 0, 0));
}
