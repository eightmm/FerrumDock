use fd_cuda::hetero_dispatch::{
    plan, settle, settle_with_attempted, DispatchItem, Disposition, Fault,
};
use fd_cuda::heterogeneous::LigandTask;
use fd_cuda::{CudaScoringProfile, FdLocalOptAtomF32, LocalOptLigandDesc};

fn ligand(n: usize) -> LocalOptLigandDesc {
    LocalOptLigandDesc {
        atoms: (0..n)
            .map(|i| FdLocalOptAtomF32 {
                ref_x: i as f32,
                ref_y: 0.0,
                ref_z: 0.0,
                radius: CudaScoringProfile::Vina.xs_radius(0).unwrap(),
                type_id: 0,
                flags: CudaScoringProfile::xs_flags(0).unwrap(),
                _pad0: 0,
                _pad1: 0,
            })
            .collect(),
        pivot_ref: [0.0; 3],
        joints: Vec::new(),
        intra_pairs: Vec::new(),
    }
}

fn item(id: u64, grid_id: u64, l: &LocalOptLigandDesc) -> DispatchItem<'_> {
    DispatchItem {
        task: LigandTask {
            task_id: id,
            ligand: l,
            chains: 2,
        },
        grid_id,
        rng_seed: 1000 + id,
        eval_budget: 500,
        attempt: 0,
    }
}

#[test]
fn microbatch_respects_byte_and_count_caps_and_keeps_tail() {
    let l = ligand(4);
    let items: Vec<_> = (0..5).map(|i| item(i, 7, &l)).collect();
    let one = plan(&items[..1], u64::MAX, 8).unwrap().batches[0].estimated_bytes;
    let p = plan(&items, one * 2, 8).unwrap();
    assert!(p.batches.iter().all(|b| b.estimated_bytes <= one * 2));
    assert_eq!(
        p.batches
            .iter()
            .map(|b| b.entries.len())
            .collect::<Vec<_>>(),
        [2, 2, 1]
    );
    assert_eq!(p.batches.iter().filter(|b| b.is_tail).count(), 1);
    assert!(p.batches[2].is_tail);
    assert_eq!(
        plan(&items, u64::MAX, 3).unwrap().batches[0].entries.len(),
        3
    );
    // Oversized single task is rejected individually, nothing is dropped silently.
    let r = plan(&items, one - 1, 8).unwrap();
    assert!(r.batches.is_empty() && r.rejected.len() == 5);
}

#[test]
fn groups_by_grid_and_complexity_preserving_seeds() {
    let small = ligand(4);
    let big = ligand(40);
    let items = [
        item(1, 1, &small),
        item(2, 2, &small),
        item(3, 1, &big),
        item(4, 1, &small),
    ];
    let p = plan(&items, u64::MAX, 8).unwrap();
    assert_eq!(p.batches.len(), 3);
    for b in &p.batches {
        assert!(b
            .item_indices
            .iter()
            .all(|&i| items[i].grid_id == b.grid_id));
        for e in &b.entries {
            assert_eq!(e.rng_seed, 1000 + e.task_id);
            assert_eq!(e.eval_budget, 500);
        }
    }
    let g1_small = p
        .batches
        .iter()
        .find(|b| b.grid_id == 1 && b.bucket.atoms == 4)
        .unwrap();
    assert_eq!(
        g1_small
            .entries
            .iter()
            .map(|e| e.task_id)
            .collect::<Vec<_>>(),
        [1, 4]
    );
    assert!(plan(&[items[0], items[0]], u64::MAX, 8).is_err());
}

#[test]
fn fault_isolated_to_owning_task() {
    let l = ligand(4);
    let items: Vec<_> = (0..3).map(|i| item(i, 1, &l)).collect();
    let b = &plan(&items, u64::MAX, 8).unwrap().batches[0];
    let s = settle(b, &[(0, 120)], Some(Fault::Task(1)), 3).unwrap();
    assert_eq!(s.len(), 3);
    assert_eq!(
        (s[0].disposition, s[0].evals_spent),
        (Disposition::Done, 120)
    );
    assert_eq!(s[1].disposition, Disposition::Failed);
    assert_eq!(s[2].disposition, Disposition::Requeue { attempt: 1 });
    assert_eq!(
        (
            s[2].rng_seed,
            s[2].eval_budget,
            s[2].evals_spent,
            s[2].attempted_evals
        ),
        (1002, 500, 0, 0)
    );
    // Partial attempted work on incomplete tasks accounts spent compute separately
    // while preserving the full scientific retry budget.
    let sp = settle_with_attempted(b, &[(0, 120)], &[(2, 175)], Some(Fault::Task(1)), 3).unwrap();
    assert_eq!(
        (sp[2].eval_budget, sp[2].evals_spent, sp[2].attempted_evals),
        (500, 0, 175)
    );
    assert_eq!(sp[2].disposition, Disposition::Requeue { attempt: 1 });
    // Saturated attempt u32::MAX must not overflow when checking retry limit.
    let mut max_attempt_items = vec![item(9, 1, &l)];
    max_attempt_items[0].attempt = u32::MAX;
    let mb = &plan(&max_attempt_items, u64::MAX, 8).unwrap().batches[0];
    let sm = settle(mb, &[], Some(Fault::Batch), u32::MAX).unwrap();
    assert_eq!(sm[0].disposition, Disposition::Failed);
    // Unattributed fault at the last attempt fails instead of requeueing forever.
    let s = settle(b, &[], Some(Fault::Batch), 1).unwrap();
    assert!(s.iter().all(|x| x.disposition == Disposition::Failed));
    assert!(settle(b, &[(0, 501)], Some(Fault::Batch), 3).is_err());
    assert!(settle(b, &[(0, 1)], None, 3).is_err());
}
