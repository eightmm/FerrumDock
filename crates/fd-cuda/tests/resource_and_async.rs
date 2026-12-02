use fd_cuda::async_exec::*;
use fd_cuda::resource_mgr::*;
use fd_cuda::CudaError;
use std::collections::HashSet;

fn req(v: u64, p: u64) -> ResourceRequest {
    ResourceRequest {
        vram_bytes: v,
        pinned_bytes: p,
    }
}

#[test]
fn quota_enforced_atomically_and_released_on_drop() {
    let m = ResourceManager::new(ResourceBudget {
        vram_bytes: 100,
        pinned_bytes: 10,
    });
    let a = m.try_reserve(req(60, 5)).unwrap();
    // Pinned fits, VRAM does not: nothing may be partially reserved.
    assert!(matches!(
        m.try_reserve(req(50, 1)),
        Err(AdmissionError::Insufficient {
            pool: Pool::Vram,
            available: 40,
            ..
        })
    ));
    assert_eq!(m.in_use(), (60, 5));
    assert!(matches!(
        m.try_reserve(req(1, 11)),
        Err(AdmissionError::ExceedsBudget {
            pool: Pool::Pinned,
            ..
        })
    ));
    assert_eq!(
        m.try_reserve(req(0, 0)).unwrap_err(),
        AdmissionError::EmptyRequest
    );
    let b = m.try_reserve(req(40, 5)).unwrap();
    assert_eq!(m.in_use(), (100, 10));
    drop(a);
    assert_eq!(m.in_use(), (40, 5));
    drop(b);
    assert_eq!(m.in_use(), (0, 0));
    assert!(m.try_reserve(req(100, 10)).is_ok());
}

struct Recorder {
    order: Vec<StageId>,
    issued: HashSet<StageId>,
    synced: HashSet<StageId>,
    fail_on: Option<StageKind>,
    fail_sync_on: Option<StageKind>,
}
impl StageExecutor for Recorder {
    fn issue(&mut self, s: &Stage) -> Result<(), CudaError> {
        assert!(
            s.waits_on.iter().all(|d| self.issued.contains(d)),
            "stage issued before its dependency events were recorded"
        );
        if Some(s.kind) == self.fail_on {
            return Err(CudaError::InvalidInput("injected"));
        }
        self.order.push(s.id);
        self.issued.insert(s.id);
        Ok(())
    }

    fn synchronize(&mut self, s: &Stage) -> Result<(), CudaError> {
        assert!(self.issued.contains(&s.id));
        if Some(s.kind) == self.fail_sync_on {
            return Err(CudaError::DriverCallFailed {
                fn_name: "cuStreamSynchronize",
                code: 700,
            });
        }
        self.synced.insert(s.id);
        Ok(())
    }
}

#[test]
fn pipeline_orders_stages_by_event_dependencies() {
    let plan = ExecutionPlan::pipeline(3).unwrap();
    let mut r = Recorder {
        order: vec![],
        issued: HashSet::new(),
        synced: HashSet::new(),
        fail_on: None,
        fail_sync_on: None,
    };
    let rep = execute_plan(&plan, &mut r).unwrap();
    assert!(rep.first_error().is_none());
    assert_eq!(r.order.len(), 1 + 3 * 3);
    assert_eq!(r.synced.len(), 3);
    assert!((0..3).all(|b| rep.batch_readable(&plan, b)));
    // Kernel waits on grid + its own upload; readout only on its kernel.
    let k = &plan.stages()[2];
    assert_eq!(k.kind, StageKind::Kernel { batch: 0 });
    assert_eq!(k.waits_on, vec![StageId(0), StageId(1)]);
    assert!(ExecutionPlan::pipeline(0).is_err());
}

#[test]
fn failure_propagates_to_dependents_only_without_fallback() {
    let plan = ExecutionPlan::pipeline(2).unwrap();
    let mut r = Recorder {
        order: vec![],
        issued: HashSet::new(),
        synced: HashSet::new(),
        fail_on: Some(StageKind::Kernel { batch: 0 }),
        fail_sync_on: None,
    };
    let rep = execute_plan(&plan, &mut r).unwrap();
    let (id, err) = rep.first_error().unwrap();
    assert_eq!(plan.stages()[id.0].kind, StageKind::Kernel { batch: 0 });
    assert_eq!(err, &CudaError::InvalidInput("injected"));
    assert!(!rep.batch_readable(&plan, 0));
    assert!(matches!(rep.outcomes[3], StageOutcome::Skipped { caused_by } if caused_by == id));
    assert!(
        rep.batch_readable(&plan, 1),
        "independent batch still completes"
    );

    // Deferred async error on synchronize makes batch 0 unreadable while batch 1 remains valid.
    let mut r_sync = Recorder {
        order: vec![],
        issued: HashSet::new(),
        synced: HashSet::new(),
        fail_on: None,
        fail_sync_on: Some(StageKind::D2hReadout { batch: 0 }),
    };
    let rep_sync = execute_plan(&plan, &mut r_sync).unwrap();
    assert!(!rep_sync.batch_readable(&plan, 0));
    assert!(rep_sync.batch_readable(&plan, 1));
    assert!(matches!(
        rep_sync.first_error(),
        Some((sid, CudaError::DriverCallFailed { code: 700, .. }))
            if plan.stages()[sid.0].kind == StageKind::D2hReadout { batch: 0 }
    ));

    // Failed D2H readout issue must still drain all previously issued stages.
    let plan1 = ExecutionPlan::pipeline(1).unwrap();
    let mut r_d2h_fail = Recorder {
        order: vec![],
        issued: HashSet::new(),
        synced: HashSet::new(),
        fail_on: Some(StageKind::D2hReadout { batch: 0 }),
        fail_sync_on: None,
    };
    let rep_d2h_fail = execute_plan(&plan1, &mut r_d2h_fail).unwrap();
    assert!(!rep_d2h_fail.batch_readable(&plan1, 0));
    assert!(rep_d2h_fail.all_synchronized());
    assert_eq!(r_d2h_fail.synced.len(), 3);

    // A failed grid upload skips every kernel and readout.
    let mut r = Recorder {
        order: vec![],
        issued: HashSet::new(),
        synced: HashSet::new(),
        fail_on: Some(StageKind::H2dGrid),
        fail_sync_on: None,
    };
    let rep = execute_plan(&plan, &mut r).unwrap();
    assert!(!rep.batch_readable(&plan, 0) && !rep.batch_readable(&plan, 1));
}
