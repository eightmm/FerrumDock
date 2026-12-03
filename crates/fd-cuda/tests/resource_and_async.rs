use fd_cuda::async_exec::*;
use fd_cuda::resource_mgr::*;
use fd_cuda::CudaError;
use std::{cell::Cell, collections::HashSet, rc::Rc};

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
        self.order.push(s.id);
        self.issued.insert(s.id);
        if Some(s.kind) == self.fail_on {
            return Err(CudaError::InvalidInput("injected"));
        }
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
    assert!(!rep_sync.all_synchronized());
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
    assert_eq!(r_d2h_fail.synced.len(), 4);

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

struct PartialUpload {
    pending: bool,
    can_drain: Rc<Cell<bool>>,
    dropped: Rc<Cell<bool>>,
}

impl StageExecutor for PartialUpload {
    fn issue(&mut self, stage: &Stage) -> Result<(), CudaError> {
        assert_eq!(stage.kind, StageKind::H2dGrid);
        self.pending = true;
        Err(CudaError::InvalidInput("event record failed after upload"))
    }

    fn synchronize(&mut self, stage: &Stage) -> Result<(), CudaError> {
        assert_eq!(stage.kind, StageKind::H2dGrid);
        assert!(self.pending);
        if !self.can_drain.get() {
            return Err(CudaError::InvalidInput("upload drain failed"));
        }
        self.pending = false;
        Ok(())
    }
}

impl Drop for PartialUpload {
    fn drop(&mut self) {
        assert!(!self.pending, "in-flight upload resources were released");
        self.dropped.set(true);
    }
}

#[test]
fn partial_upload_preserves_resources_and_credits_until_drain() {
    let budget = ResourceBudget::from_device_free(128, 64, 32);
    let plan = ExecutionPlan::pipeline(1).unwrap();
    for keep_handle in [true, false] {
        let manager = ResourceManager::new(budget);
        let can_drain = Rc::new(Cell::new(false));
        let dropped = Rc::new(Cell::new(false));
        let executor = PartialUpload {
            pending: false,
            can_drain: Rc::clone(&can_drain),
            dropped: Rc::clone(&dropped),
        };
        let reservation = manager.try_reserve(req(64, 32)).unwrap();
        let mut execution = execute_plan_with_lease(&plan, executor, reservation).unwrap();
        assert!(matches!(
            execution.report().outcomes[0],
            StageOutcome::Undrained {
                error: CudaError::InvalidInput("event record failed after upload"),
                drain_error: CudaError::InvalidInput("upload drain failed"),
            }
        ));
        assert!(!execution.report().batch_readable(&plan, 0));
        assert!(matches!(
            execution.report().outcomes[1],
            StageOutcome::Skipped {
                caused_by: StageId(0)
            }
        ));
        assert_eq!(manager.in_use(), (64, 32));
        assert!(execution.drain().is_err());

        if keep_handle {
            let Err(mut execution) = execution.into_drained_parts() else {
                panic!("undrained executor and credits were released");
            };
            can_drain.set(true);
            execution.drain().unwrap();
            assert!(execution.report().all_synchronized());
            assert!(!execution.report().batch_readable(&plan, 0));
            let Ok((executor, reservation)) = execution.into_drained_parts() else {
                panic!("drained executor and credits could not be recovered");
            };
            drop(executor);
            assert!(dropped.get());
            assert_eq!(manager.in_use(), (64, 32));
            drop(reservation);
            assert_eq!(manager.in_use(), (0, 0));
        } else {
            drop(execution);
            assert_eq!(manager.in_use(), (64, 32));
            assert!(!dropped.get());
            assert!(manager.try_reserve(req(1, 1)).is_err());
        }
    }
}

#[test]
fn device_budget_saturates_and_process_rss_is_optional() {
    assert_eq!(ResourceBudget::from_device_free(8, 9, 7).vram_bytes, 0);
    let rss = read_process_rss_bytes();
    #[cfg(target_os = "linux")]
    if std::fs::read("/proc/self/status")
        .is_ok_and(|status| status.windows(7).any(|field| field == b"\nVmRSS:"))
    {
        assert!(rss.is_some_and(|bytes| bytes % 1024 == 0));
    }
    #[cfg(not(target_os = "linux"))]
    assert!(rss.is_none());
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[test]
#[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
fn live_ws06_context_memory_info_and_budget() {
    let session = fd_cuda::CudaSession::new(0).unwrap();
    let info = session.context().memory_info().unwrap();
    assert!(info.total_bytes > 0 && info.free_bytes <= info.total_bytes);
    assert!(info.total_bytes <= session.device_info().total_memory_bytes as u64);
    let budget = ResourceBudget::from_live_context(session.context(), 0, 4096).unwrap();
    assert!(budget.vram_bytes <= info.total_bytes);
    assert_eq!(budget.pinned_bytes, 4096);
    assert_eq!(
        ResourceBudget::from_live_context(session.context(), u64::MAX, 0)
            .unwrap()
            .vram_bytes,
        0
    );
}
