//! FD-010/FD-011 integration tests: multi-GPU pool and cross-ligand batching.
//!
//! CPU tests need no GPU. `#[ignore]` tests run live on ordinal 0 against the
//! prepared `3ptb`, `1stp` and `10gs` fixtures; serialize them with `flock`.
//! The benchmarks and these tests share fixture parsing and FP64 pair terms.
#![cfg(all(target_os = "linux", target_pointer_width = "64"))]

use fd_cuda::cross_ligand::{
    plan_buckets, run_plan, solve_on_device, BatchMode, BatchReport, BucketSpec, LigandRequest,
};
use fd_cuda::multi_gpu::{
    AffinityExecutor, AffinityPolicy, AffinityTask, CudaDeviceWorker, DeviceExecutor,
    DeviceMemoryBudget, DeviceStatus, FailureKind, GridDemand, GridKey, MultiGpuConfig,
    MultiGpuError, MultiGpuPool, PartitionMode, TaskError,
};
use fd_cuda::GpuReceptorGrid;
use fd_cuda::{
    probe_cuda_devices, CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession,
    FdGridHeaderF32, LocalOptOptions, LocalOptVariantParams,
};
use std::cell::Cell;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::{Duration, Instant};

const OPT_REPEATS: usize = 3;

#[path = "../test-support/fixture.rs"]
mod fixture;
#[path = "../test-support/optimizer_fixture.rs"]
mod optimizer_fixture;
use optimizer_fixture::*;

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

const LIVE_IDS: [&str; 3] = ["3ptb", "1stp", "10gs"];

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes")
}

fn load(id: &'static str) -> Fixture {
    load_fixture(&fixture_root(), id)
}

fn request(task_id: u64, ligand: &Fixture, box_fx: &Fixture, n: usize, seed: u64) -> LigandRequest {
    let profile = CudaScoringProfile::Vina;
    LigandRequest {
        task_id,
        profile,
        ligand: build_ligand_desc(ligand, profile),
        poses: poses_in_box(ligand, box_fx, n, seed),
        options: LocalOptOptions {
            max_evaluations: 128,
            ..LocalOptOptions::default()
        },
        variant: CudaLocalOptimizerVariant::Opt00Bfgs,
        params: LocalOptVariantParams::default(),
    }
}

const SPEC: BucketSpec = BucketSpec {
    max_atoms: 512,
    max_torsions: 64,
    max_intra_pairs: 1 << 16,
    max_total_poses: 256,
    max_workspace_bytes: 1 << 30,
};

#[test]
fn real_fixture_ligands_bucket_deterministically_on_cpu() {
    let fx: Vec<Fixture> = LIVE_IDS.iter().map(|id| load(id)).collect();
    // Counts pinned from the independent fixture reader before switching to fd-chem.
    for (f, (heavy, pairs)) in fx.iter().zip([(9, 6), (16, 55), (33, 403)]) {
        assert_eq!(f.dir.file_name().unwrap(), f.id);
        assert!(f.receptor_pdbqt_atoms >= f.receptor_sites.len());
        assert_eq!(f.ligand.heavy_atom_indices.len(), heavy, "{}", f.id);
        assert_eq!(f.ligand.intra_pairs.len(), pairs, "{}", f.id);
    }
    let reqs = vec![
        request(100, &fx[0], &fx[0], 8, 1),
        request(101, &fx[1], &fx[0], 8, 2),
        request(102, &fx[0], &fx[0], 8, 3),
        request(103, &fx[2], &fx[0], 8, 4),
    ];
    let a = plan_buckets(&reqs, &SPEC, CudaScoringProfile::Vina, BatchMode::Packed).unwrap();
    let b = plan_buckets(&reqs, &SPEC, CudaScoringProfile::Vina, BatchMode::Packed).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.len(), 1);
    assert_eq!(a[0].groups[0].requests, vec![0, 2]); // same 3ptb ligand packed
    assert_eq!(a[0].groups.len(), 3);
    let mut vinardo = reqs[1].clone();
    vinardo.profile = CudaScoringProfile::Vinardo;
    assert!(plan_buckets(
        &[vinardo],
        &SPEC,
        CudaScoringProfile::Vina,
        BatchMode::Packed
    )
    .is_err());
}

#[test]
fn simulated_pool_over_real_cache_accounting_rejects_bad_config() {
    for (devs, want_dup) in [(vec![0, 1, 1], true), (vec![0, 9], false)] {
        let err =
            MultiGpuPool::with_available_ordinals(MultiGpuConfig::new(devs, 1 << 20), &[0, 1])
                .unwrap_err();
        assert_eq!(matches!(err, MultiGpuError::DuplicateOrdinal(1)), want_dup);
    }
}

fn affinity_task(
    label: &str,
    profile: CudaScoringProfile,
    grid_bytes: u64,
    build_workspace_bytes: u64,
    execution_workspace_bytes: u64,
    payload: u64,
) -> AffinityTask<u64> {
    AffinityTask {
        demand: GridDemand {
            key: GridKey::new(label, profile),
            grid_bytes,
            build_workspace_bytes,
            execution_workspace_bytes,
        },
        payload,
    }
}

// The non-Send state checks that both the executor and its grids stay on
// their creating thread. Grid drop makes each subsequent allocation's
// phase limit independently observable.
struct SimGrid {
    key: GridKey,
    bytes: u64,
    resident: Rc<Cell<u64>>,
}

impl Drop for SimGrid {
    fn drop(&mut self) {
        self.resident.set(self.resident.get() - self.bytes);
    }
}

struct RouteSim<'a, F> {
    ordinal: i32,
    limit: u64,
    resident: Rc<Cell<u64>>,
    builds: &'a Mutex<Vec<(i32, GridKey)>>,
    on_task: F,
}

impl<F> AffinityExecutor<u64, u64> for RouteSim<'_, F>
where
    F: FnMut(usize) -> Result<(), TaskError>,
{
    type Grid = SimGrid;

    fn build_grid(&mut self, task: &AffinityTask<u64>) -> Result<SimGrid, TaskError> {
        let bytes = task.demand.grid_bytes;
        let total = self.resident.get().checked_add(bytes).unwrap();
        assert!(total <= self.limit - task.demand.build_workspace_bytes);
        self.resident.set(total);
        self.builds
            .lock()
            .unwrap()
            .push((self.ordinal, task.demand.key.clone()));
        Ok(SimGrid {
            key: task.demand.key.clone(),
            bytes,
            resident: Rc::clone(&self.resident),
        })
    }

    fn execute(
        &mut self,
        index: usize,
        task: &AffinityTask<u64>,
        grid: &SimGrid,
    ) -> Result<u64, TaskError> {
        assert_eq!(grid.key, task.demand.key);
        assert!(Rc::ptr_eq(&grid.resident, &self.resident));
        assert!(self.resident.get() <= self.limit - task.demand.execution_workspace_bytes);
        (self.on_task)(index)?;
        Ok(task.payload)
    }
}

#[test]
fn affinity_prefers_exact_residency_until_cold_work_ages() {
    let profile = CudaScoringProfile::Vina;
    let tasks = [
        affinity_task("receptor:box-a", profile, 30, 0, 0, 100),
        affinity_task("receptor:box-b", profile, 30, 0, 0, 101),
        affinity_task("receptor:box-a", profile, 30, 0, 0, 102),
        affinity_task("receptor:box-a", profile, 30, 0, 0, 103),
        affinity_task("receptor:box-a", profile, 30, 0, 0, 104),
        affinity_task("receptor:box-a", CudaScoringProfile::Vinardo, 30, 0, 0, 105),
    ];
    let pool =
        MultiGpuPool::with_available_ordinals(MultiGpuConfig::new(vec![1], 100), &[1]).unwrap();
    let order = Mutex::new(Vec::new());
    let builds = Mutex::new(Vec::new());
    let report = pool
        .run_affinity(
            &tasks,
            &[DeviceMemoryBudget {
                ordinal: 1,
                bytes: 100,
            }],
            AffinityPolicy {
                max_wait_ticks: 3,
                ..AffinityPolicy::default()
            },
            |slot| {
                Ok(RouteSim {
                    ordinal: slot.ordinal,
                    limit: 100,
                    resident: Rc::default(),
                    builds: &builds,
                    on_task: |index| {
                        order.lock().unwrap().push(index);
                        Ok(())
                    },
                })
            },
        )
        .unwrap();
    assert_eq!(order.into_inner().unwrap(), [0, 2, 3, 1, 4, 5]);
    assert_eq!(
        builds.into_inner().unwrap(),
        [0, 1, 5].map(|index| (1, tasks[index].demand.key.clone()))
    );
    assert!(report.all_succeeded());
    for (index, row) in report.records.iter().enumerate() {
        assert_eq!(row.task_index, index);
        assert_eq!(row.device, Some(1));
        assert_eq!(row.result, Ok(tasks[index].payload));
    }
}

#[test]
fn idle_devices_take_remaining_work_on_two_and_four_ordinals() {
    for count in [2, 4] {
        let ordinals: Vec<i32> = (0..count).collect();
        let budgets: Vec<_> = ordinals
            .iter()
            .map(|&ordinal| DeviceMemoryBudget {
                ordinal,
                bytes: if ordinal == 0 { 150 } else { 100 },
            })
            .collect();
        let pool = MultiGpuPool::with_available_ordinals(
            MultiGpuConfig::new(ordinals.clone(), 100),
            &ordinals,
        )
        .unwrap();
        let profile = CudaScoringProfile::Vina;
        let mut tasks = vec![affinity_task("slow", profile, 80, 40, 40, 0)];
        tasks.extend((1..=11).map(|id| affinity_task("fast", profile, 30, 0, 0, id)));
        let seen = AtomicUsize::new(0);
        let (done_tx, done_rx) = mpsc::channel();
        let done_rx = Mutex::new(done_rx);
        let builds = Mutex::new(Vec::new());
        let report = pool
            .run_affinity(&tasks, &budgets, AffinityPolicy::default(), |slot| {
                let ordinal = slot.ordinal;
                let seen = &seen;
                let done_rx = &done_rx;
                let done_tx = done_tx.clone();
                Ok(RouteSim {
                    ordinal,
                    limit: budgets[slot.index].bytes,
                    resident: Rc::default(),
                    builds: &builds,
                    on_task: move |index| {
                        if index == 0 {
                            assert_eq!(ordinal, 0);
                            done_rx
                                .lock()
                                .unwrap()
                                .recv_timeout(Duration::from_secs(30))
                                .unwrap();
                        } else {
                            assert_ne!(ordinal, 0);
                            if seen.fetch_add(1, Ordering::Relaxed) == 10 {
                                done_tx.send(()).unwrap();
                            }
                        }
                        Ok(())
                    },
                })
            })
            .unwrap();
        assert!(report.all_succeeded());
        assert_eq!(report.records.len(), 12);
        for (index, record) in report.records.iter().enumerate() {
            assert_eq!(record.task_index, index);
            assert_eq!(record.result, Ok(index as u64));
        }
        assert!(report.devices.iter().all(|device| device.completed >= 1));
    }
}

#[test]
fn affinity_reserves_workspace_and_rejects_impossible_demands() {
    let profile = CudaScoringProfile::Vina;
    let tasks = [
        affinity_task("old", profile, 40, 10, 0, 0),
        affinity_task("hot", profile, 30, 0, 0, 1),
        // Same grid is resident. Only execution workspace is extra, and
        // keeping "old" would exceed the device limit even though both grids
        // fit the independently configured cache budget.
        affinity_task("hot", profile, 30, 0, 40, 2),
        affinity_task("old", profile, 40, 10, 0, 3),
        affinity_task("cold", profile, 35, 45, 0, 4),
        affinity_task("oversize", profile, 60, 50, 0, 5),
        affinity_task("overflow", profile, 1, 0, u64::MAX, 6),
    ];
    let pool =
        MultiGpuPool::with_available_ordinals(MultiGpuConfig::new(vec![0], 100), &[0]).unwrap();
    let builds = Mutex::new(Vec::new());
    let report = pool
        .run_affinity(
            &tasks,
            &[DeviceMemoryBudget {
                ordinal: 0,
                bytes: 100,
            }],
            AffinityPolicy {
                lookahead: NonZeroUsize::new(1).unwrap(),
                max_wait_ticks: 0,
            },
            |slot| {
                Ok(RouteSim {
                    ordinal: slot.ordinal,
                    limit: 100,
                    resident: Rc::default(),
                    builds: &builds,
                    on_task: |_| Ok(()),
                })
            },
        )
        .unwrap();
    assert_eq!(
        builds.into_inner().unwrap(),
        [0, 1, 3, 4].map(|i| (0, tasks[i].demand.key.clone()))
    );
    assert!(report.records[..5].iter().all(|r| r.result.is_ok()));
    for row in &report.records[5..] {
        assert_eq!(row.device, None);
        assert_eq!(
            row.result.as_ref().unwrap_err().kind,
            FailureKind::CapacityExceeded
        );
    }
}

#[test]
fn affinity_isolates_fatal_workers_and_reports_outages() {
    let ordinals = [0, 1, 2];
    let pool = MultiGpuPool::with_available_ordinals(
        MultiGpuConfig::new(ordinals.to_vec(), 100),
        &ordinals,
    )
    .unwrap();
    let budgets = ordinals.map(|ordinal| DeviceMemoryBudget {
        ordinal,
        bytes: 100,
    });
    let tasks: Vec<_> = (0..10)
        .map(|id| affinity_task("grid", CudaScoringProfile::Vina, 40, 0, 0, id))
        .collect();
    let builds = Mutex::new(Vec::new());
    let run = |all_unavailable| {
        pool.run_affinity(&tasks, &budgets, AffinityPolicy::default(), |slot| {
            let ordinal = slot.ordinal;
            if all_unavailable || ordinal == 2 {
                return Err("ordinal unavailable".into());
            }
            Ok(RouteSim {
                ordinal,
                limit: 100,
                resident: Rc::default(),
                builds: &builds,
                on_task: move |_| {
                    if ordinal == 0 {
                        Err(TaskError::fatal("device lost"))
                    } else {
                        Ok(())
                    }
                },
            })
        })
        .unwrap()
    };
    let report = run(false);
    let first = &report.records[0];
    assert_eq!(first.device, Some(0));
    assert_eq!(
        first.result.as_ref().unwrap_err().kind,
        FailureKind::DeviceFault
    );
    assert!(report.records[1..]
        .iter()
        .all(|r| r.device == Some(1) && r.result.is_ok()));
    assert!(matches!(
        report.devices[2].status,
        DeviceStatus::InitFailed(_)
    ));

    let unavailable = run(true);
    assert!(unavailable.records.iter().all(|r| {
        r.device.is_none() && r.result.as_ref().unwrap_err().kind == FailureKind::NoHealthyDevice
    }));
}

#[test]
fn affinity_validates_budgets_and_key_sizes_before_starting_workers() {
    let pool =
        MultiGpuPool::with_available_ordinals(MultiGpuConfig::new(vec![0], 64), &[0]).unwrap();
    let builds = Mutex::new(Vec::new());
    let started = AtomicUsize::new(0);
    let make = |slot: &fd_cuda::multi_gpu::DeviceSlot| {
        started.fetch_add(1, Ordering::Relaxed);
        Ok(RouteSim {
            ordinal: slot.ordinal,
            limit: 64,
            resident: Rc::default(),
            builds: &builds,
            on_task: |_| Ok(()),
        })
    };
    let tasks = [affinity_task("grid", CudaScoringProfile::Vina, 32, 0, 0, 0)];
    for (budgets, ordinal) in [
        (vec![], 0),
        (
            vec![DeviceMemoryBudget {
                ordinal: 7,
                bytes: 64,
            }],
            7,
        ),
        (
            vec![DeviceMemoryBudget {
                ordinal: 0,
                bytes: 0,
            }],
            0,
        ),
        (
            vec![
                DeviceMemoryBudget {
                    ordinal: 0,
                    bytes: 64
                };
                2
            ],
            0,
        ),
    ] {
        assert!(matches!(
            pool.run_affinity(&tasks, &budgets, AffinityPolicy::default(), make),
            Err(MultiGpuError::InvalidDeviceBudget(actual)) if actual == ordinal
        ));
    }
    let inconsistent = [tasks[0].demand.grid_bytes, 33]
        .map(|bytes| affinity_task("grid", CudaScoringProfile::Vina, bytes, 0, 0, 0));
    assert!(matches!(
        pool.run_affinity(
            &inconsistent,
            &[DeviceMemoryBudget {
                ordinal: 0,
                bytes: 64
            }],
            AffinityPolicy::default(),
            make,
        ),
        Err(MultiGpuError::InvalidGridDemand(_))
    ));
    assert_eq!(started.load(Ordering::Relaxed), 0);
}

fn spec_bytes(fx: &Fixture) -> (FdGridHeaderF32, u64) {
    let (h, ..) = grid_layout(fx.box_center, fx.box_size);
    (h, CudaDeviceWorker::grid_bytes(&h).unwrap())
}

struct LiveTask {
    complex: usize,
    seed: u64,
}

struct LiveExec<'a> {
    worker: CudaDeviceWorker,
    fixtures: &'a [Fixture],
    headers: &'a [FdGridHeaderF32],
    /// Fatal fault injected at this task index.
    inject_fatal_at: Option<usize>,
}

/// (best energy, total evaluations, cache hits, misses, evictions)
type LiveOut = (f32, u64, u64, u64, u64);

impl DeviceExecutor<LiveTask, LiveOut> for LiveExec<'_> {
    fn execute(&mut self, i: usize, t: &LiveTask) -> Result<LiveOut, TaskError> {
        if self.inject_fatal_at == Some(i) {
            return Err(TaskError::fatal("injected device fault"));
        }
        let fx = &self.fixtures[t.complex];
        let profile = CudaScoringProfile::Vina;
        let key = GridKey::new(fx.id, profile);
        let (best, evals) = self
            .worker
            .with_grid(
                &key,
                self.headers[t.complex],
                &sites_of(fx, profile),
                profile.default_weights(),
                profile,
                |session, grid| evaluate_live_task(session, grid, i, fx, t.seed),
            )
            .map_err(|e| TaskError::task(e.to_string()))??;
        let s = self.worker.cache_stats();
        Ok((best, evals, s.hits, s.misses, s.evictions))
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0; serialize with flock"]
fn live_pool_ordinal0_cache_eviction_and_failure_isolation() {
    let devices = probe_cuda_devices().expect("probe");
    assert!(devices.iter().any(|d| d.ordinal == 0));
    let dup = MultiGpuPool::new(MultiGpuConfig::new(vec![0, 0], 1 << 30)).unwrap_err();
    assert_eq!(dup, MultiGpuError::DuplicateOrdinal(0));
    let oob = MultiGpuPool::new(MultiGpuConfig::new(vec![0, 4096], 1 << 30)).unwrap_err();
    assert!(matches!(
        oob,
        MultiGpuError::OrdinalOutOfRange { ordinal: 4096, .. }
    ));

    let fixtures: Vec<Fixture> = LIVE_IDS.iter().map(|id| load(id)).collect();
    let (headers, sizes): (Vec<_>, Vec<_>) = fixtures.iter().map(spec_bytes).unzip();
    let budget = *sizes.iter().max().unwrap();
    println!("grid bytes {sizes:?}, per-device cache budget {budget}");
    let pool = MultiGpuPool::new(MultiGpuConfig::new(vec![0], budget)).unwrap();
    let tasks: Vec<LiveTask> = [0, 0, 1, 1, 2, 2]
        .iter()
        .enumerate()
        .map(|(i, &complex)| LiveTask {
            complex,
            seed: 7 + i as u64,
        })
        .collect();

    let run = |fatal: Option<usize>| {
        let t = Instant::now();
        let r = pool.run(&tasks, |slot| {
            Ok(LiveExec {
                worker: CudaDeviceWorker::new(slot).map_err(|e| e.to_string())?,
                fixtures: &fixtures,
                headers: &headers,
                inject_fatal_at: fatal,
            })
        });
        (r, t.elapsed().as_secs_f64() * 1000.0)
    };

    let (r, wall) = run(None);
    assert!(r.all_succeeded(), "{:?}", r.records);
    let last = r.records.last().unwrap().result.as_ref().unwrap();
    println!(
        "live pool wall {wall:.1} ms; last task (best, evals, hits, misses, evictions) = {last:?}"
    );
    assert_eq!((last.2, last.3, last.4), (3, 3, 2));
    assert!(r
        .records
        .iter()
        .all(|x| x.result.as_ref().unwrap().0.is_finite()));

    // Fault injected at task 2: tasks 0,1 succeed; 2 is a fault; 3..5 are
    // explicitly failed as retired, never silently re-run elsewhere.
    let (r, _) = run(Some(2));
    assert!(r.records[0].result.is_ok() && r.records[1].result.is_ok());
    let kinds: Vec<FailureKind> = r.records[2..]
        .iter()
        .map(|x| x.result.as_ref().unwrap_err().kind)
        .collect();
    assert_eq!(kinds[0], FailureKind::DeviceFault);
    assert!(kinds[1..].iter().all(|k| *k == FailureKind::DeviceRetired));
    assert!(matches!(r.devices[0].status, DeviceStatus::Retired(_)));

    // Work-queue mode on the single device also completes everything.
    let mut cfg = MultiGpuConfig::new(vec![0], budget);
    cfg.partition = PartitionMode::WorkQueue;
    let wq = MultiGpuPool::new(cfg).unwrap();
    let r = wq.run(&tasks, |slot| {
        Ok(LiveExec {
            worker: CudaDeviceWorker::new(slot).map_err(|e| e.to_string())?,
            fixtures: &fixtures,
            headers: &headers,
            inject_fatal_at: None,
        })
    });
    assert!(r.all_succeeded());
}

fn evaluate_live_task(
    session: &CudaSession,
    grid: &GpuReceptorGrid,
    index: usize,
    fixture: &Fixture,
    seed: u64,
) -> Result<(f32, u64), TaskError> {
    let req = request(index as u64, fixture, fixture, 16, seed);
    let result = session
        .minimize_poses_grid(
            grid,
            &req.ligand,
            &req.poses,
            CudaScoringProfile::Vina.default_weights(),
            req.options,
        )
        .map_err(|error| TaskError::task(error.to_string()))?;
    let best = result
        .results
        .iter()
        .map(|pose| pose.total_energy)
        .fold(f32::INFINITY, f32::min);
    let evaluations = result
        .results
        .iter()
        .map(|pose| u64::from(pose.evaluations))
        .sum();
    Ok((best, evaluations))
}

struct LiveAffinityExec<'a> {
    session: CudaSession,
    fixtures: &'a [Fixture],
    headers: &'a [FdGridHeaderF32],
}

impl AffinityExecutor<LiveTask, (f32, u64)> for LiveAffinityExec<'_> {
    type Grid = GpuReceptorGrid;

    fn build_grid(&mut self, task: &AffinityTask<LiveTask>) -> Result<Self::Grid, TaskError> {
        let index = task.payload.complex;
        let profile = CudaScoringProfile::Vina;
        self.session
            .build_grid_on_device(
                self.headers[index],
                &sites_of(&self.fixtures[index], profile),
                profile.default_weights(),
                profile,
            )
            .map(|(grid, _)| grid)
            .map_err(|error| TaskError::task(error.to_string()))
    }

    fn execute(
        &mut self,
        index: usize,
        task: &AffinityTask<LiveTask>,
        grid: &Self::Grid,
    ) -> Result<(f32, u64), TaskError> {
        evaluate_live_task(
            &self.session,
            grid,
            index,
            &self.fixtures[task.payload.complex],
            task.payload.seed,
        )
    }
}

#[test]
#[ignore = "requires two assigned visible NVIDIA ordinals; set FD_AFFINITY_TEST_DEVICES and serialize GPU use"]
fn live_two_ordinals_affinity_matches_static() {
    let ordinals: Vec<i32> = match std::env::var("FD_AFFINITY_TEST_DEVICES") {
        Ok(raw) => {
            let parsed: Vec<i32> = raw
                .split(',')
                .map(|value| value.trim().parse().expect("valid ordinal integer"))
                .collect();
            assert_eq!(
                parsed.len(),
                2,
                "assign exactly two ordinals as ordinal,ordinal"
            );
            assert_ne!(parsed[0], parsed[1], "assign two distinct GPU ordinals");
            parsed
        }
        Err(_) => {
            let devices = match fd_cuda::probe_cuda_devices() {
                Ok(d) => d,
                Err(
                    fd_cuda::CudaError::DriverLibraryUnavailable | fd_cuda::CudaError::NoDevices,
                ) => {
                    eprintln!(
                        "skipping live_two_ordinals_affinity_matches_static: fewer than 2 usable CUDA devices"
                    );
                    return;
                }
                Err(e) => panic!("unexpected probe_cuda_devices failure: {e}"),
            };
            if devices.len() < 2 {
                eprintln!(
                    "skipping live_two_ordinals_affinity_matches_static: {} visible CUDA device(s) (< 2 required)",
                    devices.len()
                );
                return;
            }
            vec![devices[0].ordinal, devices[1].ordinal]
        }
    };
    let fixtures: Vec<_> = LIVE_IDS.iter().map(|id| load(id)).collect();
    let (headers, sizes): (Vec<_>, Vec<_>) = fixtures.iter().map(spec_bytes).unzip();
    let cache_bytes = *sizes.iter().max().unwrap();
    let pool = MultiGpuPool::new(MultiGpuConfig::new(ordinals.clone(), cache_bytes)).unwrap();
    let baseline_tasks: Vec<_> = [0, 0, 1, 2, 1, 2]
        .into_iter()
        .enumerate()
        .map(|(index, complex)| LiveTask {
            complex,
            seed: 7 + index as u64,
        })
        .collect();
    let baseline = pool.run(&baseline_tasks, |slot| {
        Ok(LiveExec {
            worker: CudaDeviceWorker::new(slot).map_err(|error| error.to_string())?,
            fixtures: &fixtures,
            headers: &headers,
            inject_fatal_at: None,
        })
    });
    assert!(baseline.all_succeeded(), "{:?}", baseline.records);
    // Conservative workspace ceiling for these fixture-sized jobs.
    let workspace = 1 << 30;
    let budgets: Vec<_> = ordinals
        .into_iter()
        .map(|ordinal| DeviceMemoryBudget {
            ordinal,
            bytes: cache_bytes + workspace,
        })
        .collect();
    let tasks: Vec<_> = baseline_tasks
        .into_iter()
        .map(|task| AffinityTask {
            demand: GridDemand {
                key: GridKey::new(fixtures[task.complex].id, CudaScoringProfile::Vina),
                grid_bytes: sizes[task.complex],
                build_workspace_bytes: workspace,
                execution_workspace_bytes: workspace,
            },
            payload: task,
        })
        .collect();
    let routed = pool
        .run_affinity(&tasks, &budgets, AffinityPolicy::default(), |slot| {
            Ok(LiveAffinityExec {
                session: CudaSession::new(slot.ordinal).map_err(|error| error.to_string())?,
                fixtures: &fixtures,
                headers: &headers,
            })
        })
        .unwrap();
    assert!(routed.all_succeeded(), "{:?}", routed.records);
    assert!(routed.devices.iter().all(|device| device.completed > 0));
    for (index, (static_row, affinity_row)) in
        baseline.records.iter().zip(&routed.records).enumerate()
    {
        assert_eq!(affinity_row.task_index, index);
        let a = static_row.result.as_ref().unwrap().0;
        let b = affinity_row.result.as_ref().unwrap().0;
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() < 1e-3,
            "{index}: {a} vs {b}"
        );
    }
}

fn same_poses(a: &BatchReport, b: &BatchReport) {
    assert_eq!(a.outcomes.len(), b.outcomes.len());
    for (x, y) in a.outcomes.iter().zip(&b.outcomes) {
        assert_eq!(x.task_id, y.task_id);
        assert_eq!(x.num_atoms, y.num_atoms);
        let (x, y) = (x.result.as_ref().unwrap(), y.result.as_ref().unwrap());
        assert_eq!(x.best_index, y.best_index);
        assert_eq!(x.total_evaluations, y.total_evaluations);
        for (p, q) in x.poses.iter().zip(&y.poses) {
            assert_eq!(p.pose, q.pose);
            assert_eq!(p.total_energy, q.total_energy);
            assert_eq!(p.evaluations, q.evaluations);
            assert_eq!(p.termination, q.termination);
        }
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0; serialize with flock"]
fn live_cross_ligand_packed_matches_per_ligand_3ptb_1stp_10gs() {
    let session = CudaSession::new(0).expect("session");
    let info = probe_cuda_devices().unwrap().remove(0);
    println!(
        "device: {} cc{}.{}",
        info.name, info.compute_major, info.compute_minor
    );
    let profile = CudaScoringProfile::Vina;
    let weights = profile.default_weights();
    let fixtures: Vec<Fixture> = LIVE_IDS.iter().map(|id| load(id)).collect();

    for (gi, fx) in fixtures.iter().enumerate() {
        let (header, cpu_values) =
            build_cpu_grid(&fx.receptor_sites, fx.box_center, fx.box_size, profile);
        let (grid, _) = session
            .build_grid_on_device(header, &sites_of(fx, profile), weights, profile)
            .expect("grid");
        let gpu_values = grid.read_values().unwrap();
        let max_rel = gpu_values
            .iter()
            .zip(&cpu_values)
            .map(|(g, c)| (f64::from(*g) - f64::from(*c)).abs() / f64::from(*c).abs().max(1.0))
            .fold(0.0, f64::max);
        println!(
            "{}: device grid vs CPU FP64 max rel err {max_rel:.3e}",
            fx.id
        );
        // FP32 storage near repulsive cores; 3ptb Vina 2.94e-3 equals the
        // value recorded in benchmarks/fd009_manifest.json.
        assert!(max_rel < 1e-2);

        // Heterogeneous requests sharing this receptor grid; tasks 0 and 2 have
        // the same ligand and are packed into one launch.
        let (a, b, c) = (gi, (gi + 1) % 3, (gi + 2) % 3);
        let reqs = vec![
            request(1000, &fixtures[a], fx, 32, 11),
            request(1001, &fixtures[b], fx, 32, 12),
            request(1002, &fixtures[a], fx, 32, 13),
            request(1003, &fixtures[c], fx, 32, 14),
        ];
        let buckets = plan_buckets(&reqs, &SPEC, profile, BatchMode::Packed).unwrap();
        assert_eq!(buckets[0].groups.len(), 3);

        let mut best = [(f64::MAX, f64::MAX); 2]; // (wall, kernel) min per mode
        let mut last: Vec<BatchReport> = Vec::new();
        for (m, mode) in [BatchMode::Sequential, BatchMode::Packed]
            .into_iter()
            .enumerate()
        {
            solve_on_device(&session, &grid, weights, &reqs, &SPEC, mode).expect("warm-up");
            for _ in 0..OPT_REPEATS {
                let r = solve_on_device(&session, &grid, weights, &reqs, &SPEC, mode).unwrap();
                best[m].0 = best[m].0.min(r.timing.wall_ms);
                best[m].1 = best[m].1.min(r.timing.kernel_ms);
                if last.len() == m {
                    last.push(r);
                } else {
                    last[m] = r;
                }
            }
        }
        same_poses(&last[0], &last[1]);
        for (m, name) in ["sequential", "packed"].iter().enumerate() {
            let t = last[m].timing;
            println!(
                "{} grid {name:>10}: launches {} wall {:.2} ms (min {:.2}) kernel {:.2} ms (min {:.2}) setup {:.2} pack {:.3} unpack {:.3}",
                fx.id, t.launches, t.wall_ms, best[m].0, t.kernel_ms, best[m].1, t.setup_ms, t.pack_ms, t.unpack_ms
            );
        }
        assert_eq!(last[0].timing.launches, 4);
        assert_eq!(last[1].timing.launches, 3);

        // Independent per-ligand reference through the public one-shot API.
        let r0 = &reqs[0];
        let solo = session
            .minimize_poses_grid(&grid, &r0.ligand, &r0.poses, weights, r0.options)
            .unwrap();
        let packed0 = last[1].outcomes[0].result.as_ref().unwrap();
        assert_eq!(packed0.poses.len(), solo.results.len());
        for (p, s) in packed0.poses.iter().zip(&solo.results) {
            assert_eq!(p.pose, s.pose);
            assert_eq!(p.total_energy, s.total_energy);
            assert_eq!(p.termination, s.termination);
        }
        for o in &last[1].outcomes {
            let s = o.result.as_ref().unwrap();
            assert!(s.poses.iter().all(|p| p.total_energy.is_finite()));
            assert!(s
                .poses
                .iter()
                .all(|p| s.poses[s.best_index].total_energy <= p.total_energy));
        }
    }
    let _ = run_plan::<fd_cuda::cross_ligand::CudaLauncher>;
}

#[test]
fn grid_cache_separates_kernel_and_ptx_provenance() {
    use fd_cuda::multi_gpu::{GridCache, GridCachePolicy};
    let canonical = GridKey::new("receptor", CudaScoringProfile::Vina);
    let bundled_digest = fd_chem::sha256_hex(include_bytes!(
        "../../../kernels/rust-ptx/fd_cuda_kernels.ptx"
    ));
    assert_eq!(canonical.kernel_impl, "rust");
    assert_eq!(canonical.ptx_sha256, bundled_digest);
    assert_eq!(fd_cuda::grid_ptx_sha256(), bundled_digest);
    let other_kernel = GridKey::with_kernel(
        "receptor",
        CudaScoringProfile::Vina,
        "alternate",
        &bundled_digest,
    );
    let other_digest =
        GridKey::with_kernel("receptor", CudaScoringProfile::Vina, "rust", "different");
    let mut cache = GridCache::new(GridCachePolicy {
        max_grid_cache_bytes: 100,
    });
    for key in [&canonical, &other_kernel, &other_digest, &canonical] {
        cache
            .get_or_build::<MultiGpuError>(key, 1, || Ok(()))
            .unwrap();
    }
    assert_eq!((cache.stats().hits, cache.stats().misses), (1, 3));
}
