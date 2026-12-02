//! Invariants of stage telemetry aggregation.

use fd_optim::telemetry::{
    Stage, TaskRecorder, TaskTelemetry, TelemetryAggregator, TelemetryError as E,
};

fn task(id: &str, bucket: &str, stages: &[(Stage, u64)], wall: u64, evals: u64) -> TaskTelemetry {
    let mut r = TaskRecorder::new(id, bucket);
    for &(s, ns) in stages {
        r.add_ns(s, ns).unwrap();
    }
    r.set_wall_ns(wall);
    r.add_evaluations(evals);
    r.finish()
}

fn agg(tasks: Vec<TaskTelemetry>) -> TelemetryAggregator {
    let mut a = TelemetryAggregator::new(10_000).unwrap();
    for t in tasks {
        a.record(t).unwrap();
    }
    a
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, m: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % m
    }
}

fn random_tasks(n: usize, seed: u64) -> Vec<TaskTelemetry> {
    let mut g = Lcg(seed);
    (0..n)
        .map(|i| {
            let mut r = TaskRecorder::new(format!("t{i}"), format!("bucket{}", g.next(3)));
            for s in Stage::ALL {
                if g.next(4) != 0 {
                    r.add_ns(s, g.next(1_000_000)).unwrap();
                }
            }
            r.set_wall_ns(g.next(5_000_000));
            r.add_evaluations(g.next(1000));
            r.finish()
        })
        .collect()
}

#[test]
fn stage_names_and_order_are_the_schema() {
    let names: Vec<_> = Stage::ALL.iter().map(|s| s.name()).collect();
    assert_eq!(
        names,
        [
            "prepare",
            "grid_build",
            "mc_search",
            "local_opt",
            "direct_refine",
            "write",
            "idle"
        ]
    );
}

#[test]
fn nearest_rank_percentiles_are_observed_values_and_count_zero_stages() {
    // 1..=100 in one stage: p50 = 50th, p95 = 95th, max = 100th value.
    let tasks: Vec<_> = (1..=100u64)
        .map(|v| task(&format!("t{v}"), "b", &[(Stage::McSearch, v)], v, 0))
        .collect();
    let s = agg(tasks).summary().unwrap();
    let mc = s
        .overall
        .stages
        .iter()
        .find(|x| x.stage == Stage::McSearch)
        .unwrap()
        .dist;
    assert_eq!((mc.p50, mc.p95, mc.max, mc.total), (50, 95, 100, 5050));
    // A stage no task ran is all zeros, not absent.
    let write = s
        .overall
        .stages
        .iter()
        .find(|x| x.stage == Stage::Write)
        .unwrap();
    assert_eq!(
        (write.dist.total, write.dist.p95, write.share),
        (0, 0, Some(0.0))
    );

    // n=1: every statistic equals the one sample. n=20: p95 is the 19th value.
    let one = agg(vec![task("a", "b", &[(Stage::Prepare, 7)], 9, 1)])
        .summary()
        .unwrap();
    let p = one.overall.stages[0].dist;
    assert_eq!((p.p50, p.p95, p.max), (7, 7, 7));
    let twenty: Vec<_> = (1..=20u64)
        .map(|v| task(&format!("t{v}"), "b", &[(Stage::Prepare, v)], v, 0))
        .collect();
    let p = agg(twenty).summary().unwrap().overall.stages[0].dist;
    assert_eq!((p.p50, p.p95, p.max), (10, 19, 20));

    // A task that skipped the stage counts as zero in the distribution.
    let mixed = agg(vec![
        task("a", "b", &[(Stage::Write, 100)], 1, 0),
        task("b", "b", &[], 1, 0),
        task("c", "b", &[], 1, 0),
    ]);
    let w = mixed.summary().unwrap().overall.stages[5].dist;
    assert_eq!((w.p50, w.max, w.total), (0, 100, 100));
}

#[test]
fn percentiles_match_a_brute_force_reference_on_random_data() {
    for seed in 0..20 {
        let n = 1 + (seed as usize * 7) % 60;
        let tasks = random_tasks(n, seed);
        let s = agg(tasks.clone()).summary().unwrap();
        for st in &s.overall.stages {
            let mut v: Vec<u64> = tasks
                .iter()
                .map(|t| t.stage_ns[st.stage as usize])
                .collect();
            v.sort_unstable();
            let rank = |p: usize| (p * n).div_ceil(100).max(1) - 1;
            assert_eq!(st.dist.p50, v[rank(50)], "seed {seed} {:?}", st.stage);
            assert_eq!(st.dist.p95, v[rank(95)]);
            assert_eq!(st.dist.max, *v.last().unwrap());
            assert!(st.dist.p50 <= st.dist.p95 && st.dist.p95 <= st.dist.max);
            assert_eq!(
                st.dist.total,
                v.iter().map(|&x| u128::from(x)).sum::<u128>()
            );
        }
    }
}

#[test]
fn aggregate_and_json_are_independent_of_record_order() {
    let tasks = random_tasks(40, 99);
    let mut shuffled = tasks.clone();
    let mut g = Lcg(5);
    for i in (1..shuffled.len()).rev() {
        shuffled.swap(i, g.next(i as u64 + 1) as usize);
    }
    assert_ne!(tasks, shuffled);
    let (mut a, mut b) = (agg(tasks), agg(shuffled));
    for x in [&mut a, &mut b] {
        x.set_bucket_wall_ns("bucket2", 3_000_000_000).unwrap();
        x.set_bucket_wall_ns("bucket0", 1_000_000_000).unwrap();
    }
    assert_eq!(
        a.summary().unwrap().to_json(),
        b.summary().unwrap().to_json()
    );
}

#[test]
fn rejected_records_leave_the_aggregate_unchanged() {
    let mut a = TelemetryAggregator::new(2).unwrap();
    a.record(task("a", "b", &[(Stage::Write, 5)], 5, 1))
        .unwrap();
    let before = a.summary().unwrap().to_json();
    assert_eq!(
        a.record(task("a", "other", &[(Stage::Write, 99)], 9, 9)),
        Err(E::DuplicateTask("a".into()))
    );
    assert_eq!(a.record(task("", "b", &[], 0, 0)), Err(E::EmptyTaskId));
    assert_eq!(a.record(task("x", "", &[], 0, 0)), Err(E::EmptyBucket));
    assert_eq!(a.summary().unwrap().to_json(), before);
    a.record(task("b", "b", &[], 1, 0)).unwrap();
    assert_eq!(
        a.record(task("c", "b", &[], 1, 0)),
        Err(E::TooManyTasks { limit: 2 })
    );
    assert_eq!(a.len(), 2);
    assert_eq!(TelemetryAggregator::new(0).err(), Some(E::InvalidLimit));
}

#[test]
fn large_values_neither_overflow_nor_lose_precision() {
    let mut r = TaskRecorder::new("t", "b");
    r.add_ns(Stage::Prepare, u64::MAX).unwrap();
    assert_eq!(
        r.add_ns(Stage::Prepare, 1),
        Err(E::StageOverflow(Stage::Prepare))
    );
    assert!(
        r.add_ns(Stage::Write, 1).is_ok(),
        "other stages unaffected by the overflow"
    );
    let big = |id: &str| task(id, "b", &[(Stage::Prepare, u64::MAX)], u64::MAX, u64::MAX);
    let s = agg(vec![big("a"), big("b"), big("c")]).summary().unwrap();
    let p = s.overall.stages[0].dist;
    assert_eq!(p.total, 3 * u128::from(u64::MAX));
    assert_eq!(s.overall.evaluations, 3 * u128::from(u64::MAX));
    assert!(s
        .to_json()
        .contains(&format!("\"total_ns\":{}", 3 * u128::from(u64::MAX))));
}

#[test]
fn shares_are_finite_fractions_that_sum_to_one() {
    for seed in 0..10 {
        let s = agg(random_tasks(30, seed)).summary().unwrap();
        for g in std::iter::once(&s.overall).chain(s.buckets.iter().map(|b| &b.group)) {
            let shares: Vec<f64> = g.stages.iter().filter_map(|x| x.share).collect();
            if g.stages.iter().all(|x| x.dist.total == 0) {
                assert!(shares.is_empty());
                continue;
            }
            assert_eq!(shares.len(), 7);
            assert!(shares
                .iter()
                .all(|x| x.is_finite() && (0.0..=1.0).contains(x)));
            assert!((shares.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        }
    }
    // No stage time at all: shares are absent, never NaN.
    let s = agg(vec![task("a", "b", &[], 10, 0)]).summary().unwrap();
    assert!(s.overall.stages.iter().all(|x| x.share.is_none()));
    assert!(s.to_json().contains("\"share\":null"));
    assert!(!s.to_json().contains("NaN") && !s.to_json().contains("inf"));
}

#[test]
fn throughput_uses_the_bucket_wall_and_is_null_without_one() {
    let mut a = agg((0..10)
        .map(|i| task(&format!("t{i}"), "fast", &[(Stage::LocalOpt, 1)], 1, 50))
        .chain([task("s", "slow", &[], 1, 7)])
        .collect());
    a.set_bucket_wall_ns("fast", 2_000_000_000).unwrap();
    let s = a.summary().unwrap();
    let fast = s.buckets.iter().find(|b| b.name == "fast").unwrap();
    assert_eq!(fast.tasks_per_s, Some(5.0));
    assert_eq!(fast.evals_per_s, Some(250.0));
    let slow = s.buckets.iter().find(|b| b.name == "slow").unwrap();
    assert_eq!(
        (slow.wall_ns, slow.tasks_per_s, slow.evals_per_s),
        (None, None, None)
    );
    assert!(s
        .to_json()
        .contains("\"tasks_per_s\":null,\"evals_per_s\":null"));

    assert_eq!(
        a.set_bucket_wall_ns("fast", 0),
        Err(E::ZeroBucketWall("fast".into()))
    );
    a.set_bucket_wall_ns("ghost", 1).unwrap();
    assert_eq!(a.summary().unwrap_err(), E::UnknownBucket("ghost".into()));
}

#[test]
fn json_summary_is_pinned_and_buckets_are_sorted() {
    let mut a = agg(vec![
        task(
            "t2",
            "b",
            &[
                (Stage::Prepare, 300),
                (Stage::McSearch, 100),
                (Stage::Write, 50),
            ],
            600,
            30,
        ),
        task(
            "t1",
            "b",
            &[(Stage::Prepare, 100), (Stage::McSearch, 300)],
            500,
            10,
        ),
    ]);
    a.set_bucket_wall_ns("b", 2_000_000_000).unwrap();
    let zero = |n: &str| {
        format!(
            "\"{n}\":{{\"total_ns\":0,\"p50_ns\":0,\"p95_ns\":0,\"max_ns\":0,\"share\":0.000000}}"
        )
    };
    let group = format!(
        "\"tasks\":2,\"evaluations\":40,\"wall_ns\":{{\"total\":1100,\"p50\":500,\"p95\":600,\"max\":600}},\"stages\":{{\
\"prepare\":{{\"total_ns\":400,\"p50_ns\":100,\"p95_ns\":300,\"max_ns\":300,\"share\":0.470588}},{},\
\"mc_search\":{{\"total_ns\":400,\"p50_ns\":100,\"p95_ns\":300,\"max_ns\":300,\"share\":0.470588}},{},{},\
\"write\":{{\"total_ns\":50,\"p50_ns\":0,\"p95_ns\":50,\"max_ns\":50,\"share\":0.058824}},{}}}",
        zero("grid_build"), zero("local_opt"), zero("direct_refine"), zero("idle")
    );
    let want = format!(
        "{{\"schema\":\"fd-telemetry/1\",\"overall\":{{{group}}},\"buckets\":{{\"b\":{{{group},\"bucket_wall_ns\":2000000000,\"tasks_per_s\":1.000000,\"evals_per_s\":20.000000}}}}}}"
    );
    assert_eq!(a.summary().unwrap().to_json(), want);

    // Names are escaped; bucket order is by name, not insertion.
    let b = agg(vec![
        task("1", "z", &[], 1, 0),
        task("2", "a\"q\\", &[], 1, 0),
        task("3", "m", &[], 1, 0),
    ]);
    let json = b.summary().unwrap().to_json();
    let pos = |needle: &str| json.find(needle).unwrap_or_else(|| panic!("{needle}"));
    assert!(pos("\"a\\\"q\\\\\":{") < pos("\"m\":{") && pos("\"m\":{") < pos("\"z\":{"));
}

#[test]
fn empty_aggregate_summarizes_without_nan() {
    let json = TelemetryAggregator::new(1)
        .unwrap()
        .summary()
        .unwrap()
        .to_json();
    assert!(json.contains("\"tasks\":0") && json.contains("\"buckets\":{}"));
    assert!(!json.contains("NaN"));
}

#[test]
fn timed_section_charges_only_its_stage_and_returns_the_value() {
    let mut r = TaskRecorder::new("t", "b");
    let v = r
        .time(Stage::Write, || {
            std::thread::sleep(std::time::Duration::from_millis(2));
            41 + 1
        })
        .unwrap();
    let t = r.finish();
    assert_eq!(v, 42);
    assert!(
        t.stage_ns[Stage::Write as usize] >= 1_000_000,
        "monotonic clock saw the sleep"
    );
    for s in Stage::ALL {
        if s != Stage::Write {
            assert_eq!(t.stage_ns[s as usize], 0);
        }
    }
}
