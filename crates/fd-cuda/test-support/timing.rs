pub(super) struct DistStats {
    pub(super) median: f64,
    pub(super) p95: f64,
    count: usize,
    pub(super) min: f64,
    pub(super) max: f64,
    pub(super) sum: f64,
}

impl DistStats {
    pub(super) fn mean(&self) -> f64 {
        self.sum / self.count as f64
    }
}

pub(super) fn summarize(samples: &[f64]) -> DistStats {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    let p95_idx = ((n as f64) * 0.95).ceil() as usize;
    let p95 = sorted[p95_idx.saturating_sub(1).min(n - 1)];
    let sum: f64 = sorted.iter().sum();
    DistStats {
        median,
        p95,
        count: n,
        min: sorted[0],
        max: sorted[n - 1],
        sum,
    }
}
