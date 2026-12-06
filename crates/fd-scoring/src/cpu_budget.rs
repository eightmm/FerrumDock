//! Allocation-aware defaults for CPU grids and search workers.

/// Safe upper bound on CPU worker threads spawned for grid build or local search.
pub const MAX_CPU_THREADS: usize = 1024;

/// The input that determined a resolved CPU thread count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuThreadSource {
    Explicit,
    SlurmCpusPerTask,
    SlurmCpusOnNode,
    CgroupV2,
    CgroupV1,
    Affinity,
    AvailableParallelism,
    Maximum,
    Fallback,
}

impl CpuThreadSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::SlurmCpusPerTask => "slurm-cpus-per-task",
            Self::SlurmCpusOnNode => "slurm-cpus-on-node",
            Self::CgroupV2 => "cgroup-v2",
            Self::CgroupV1 => "cgroup-v1",
            Self::Affinity => "affinity",
            Self::AvailableParallelism => "available-parallelism",
            Self::Maximum => "maximum",
            Self::Fallback => "fallback",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuThreadBudget {
    pub threads: usize,
    pub source: CpuThreadSource,
}

fn positive_count(value: &str) -> Option<usize> {
    value.trim().parse().ok().filter(|&value| value > 0)
}

fn select_budget(
    limits: impl IntoIterator<Item = (Option<usize>, CpuThreadSource)>,
) -> CpuThreadBudget {
    let smallest = limits
        .into_iter()
        .filter_map(|(threads, source)| {
            Some(CpuThreadBudget {
                threads: threads?,
                source,
            })
        })
        .min_by_key(|budget| budget.threads);
    match smallest {
        Some(budget) if budget.threads <= MAX_CPU_THREADS => budget,
        Some(_) => CpuThreadBudget {
            threads: MAX_CPU_THREADS,
            source: CpuThreadSource::Maximum,
        },
        None => CpuThreadBudget {
            threads: 1,
            source: CpuThreadSource::Fallback,
        },
    }
}

/// Resolve a default worker count from the current process allocation.
/// Equal limits prefer Slurm, cgroup, affinity, then Rust's portable estimate.
/// `SLURM_CPUS_ON_NODE` applies to the node allocation as a whole. Tasks in a
/// shared allocation need a per-task count, affinity, or a cgroup limit to
/// resolve their own share.
pub fn default_cpu_thread_budget() -> CpuThreadBudget {
    use CpuThreadSource::*;

    let slurm = |key| {
        std::env::var(key)
            .ok()
            .and_then(|value| positive_count(&value))
    };
    let mut limits = vec![
        (slurm("SLURM_CPUS_PER_TASK"), SlurmCpusPerTask),
        (slurm("SLURM_CPUS_ON_NODE"), SlurmCpusOnNode),
    ];
    #[cfg(target_os = "linux")]
    limits.extend(linux::process_limits());
    limits.push((
        std::thread::available_parallelism().ok().map(|n| n.get()),
        AvailableParallelism,
    ));
    select_budget(limits)
}

/// Default CPU thread count used when callers do not pass an explicit override.
pub fn default_cpu_threads() -> usize {
    default_cpu_thread_budget().threads
}

#[cfg(target_os = "linux")]
mod linux {
    use std::fs;
    use std::path::{Component, Path, PathBuf};

    use super::CpuThreadSource;

    fn affinity_count(status: &str) -> Option<usize> {
        let list = status
            .lines()
            .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
        let mut last_end = None;
        let mut count = 0usize;
        for range in list.trim().split(',') {
            let (start, end) = range.split_once('-').unwrap_or((range, range));
            let start = start.parse::<usize>().ok()?;
            let end = end.parse::<usize>().ok()?;
            if last_end.is_some_and(|last| start <= last) {
                return None;
            }
            count = count.checked_add(end.checked_sub(start)?.checked_add(1)?)?;
            last_end = Some(end);
        }
        Some(count)
    }

    #[derive(Clone, Copy)]
    enum Version {
        V1,
        V2,
    }

    fn kernel_path(value: &str) -> Option<&Path> {
        let path = Path::new(value);
        (path.is_absolute()
            && path
                .components()
                .all(|part| matches!(part, Component::RootDir | Component::Normal(_))))
        .then_some(path)
    }

    fn mount_path(value: &str) -> Option<PathBuf> {
        // mountinfo escapes spaces, tabs, newlines and backslashes in path fields.
        let mut pieces = value.split('\\');
        let mut decoded = pieces.next()?.to_owned();
        for piece in pieces {
            let escape = match piece.get(..3)? {
                "040" => ' ',
                "011" => '\t',
                "012" => '\n',
                "134" => '\\',
                _ => return None,
            };
            decoded.push(escape);
            decoded.push_str(&piece[3..]);
        }
        kernel_path(&decoded).map(Path::to_owned)
    }

    fn memberships(cgroup: &str) -> (Option<&Path>, Option<&Path>) {
        let mut unified = None;
        let mut cpu = None;
        for line in cgroup.lines() {
            let mut fields = line.splitn(3, ':');
            if let (Some(id), Some(controllers), Some(path)) =
                (fields.next(), fields.next(), fields.next())
            {
                if id == "0" && controllers.is_empty() {
                    unified = kernel_path(path);
                } else if controllers.split(',').any(|controller| controller == "cpu") {
                    cpu = kernel_path(path);
                }
            }
        }
        (unified, cpu)
    }

    fn mounted_membership(
        line: &str,
        unified: Option<&Path>,
        cpu: Option<&Path>,
    ) -> Option<(Version, PathBuf, PathBuf)> {
        let (left, right) = line.split_once(" - ")?;
        let mut fs = right.split_ascii_whitespace();
        let (version, membership) = match fs.next()? {
            "cgroup2" => (Version::V2, unified?),
            "cgroup" if fs.nth(1)?.split(',').any(|controller| controller == "cpu") => {
                (Version::V1, cpu?)
            }
            _ => return None,
        };
        let mut mount = left.split_ascii_whitespace().skip(3);
        let root = mount_path(mount.next()?)?;
        let point = mount_path(mount.next()?)?;
        let relative = membership.strip_prefix(root).ok()?;
        Some((version, point.join(relative), point))
    }

    fn quota_width(quota: &str, period: &str) -> Option<usize> {
        let quota = quota.trim().parse::<u64>().ok().filter(|&n| n > 0)?;
        let period = period.trim().parse::<u64>().ok().filter(|&n| n > 0)?;
        Some(usize::try_from((quota / period).max(1)).unwrap_or(usize::MAX))
    }

    fn cgroup_limits(
        cgroup: &str,
        mountinfo: &str,
        read: impl Fn(&Path) -> Option<String>,
    ) -> (Option<usize>, Option<usize>) {
        let (unified, cpu) = memberships(cgroup);
        let mut v2 = None;
        let mut v1 = None;
        for line in mountinfo.lines() {
            let Some((version, member, mount)) = mounted_membership(line, unified, cpu) else {
                continue;
            };
            for group in member.ancestors().take_while(|dir| dir.starts_with(&mount)) {
                let width = match version {
                    Version::V2 => read(&group.join("cpu.max")).and_then(|value| {
                        let mut fields = value.split_ascii_whitespace();
                        let width = quota_width(fields.next()?, fields.next()?);
                        if fields.next().is_some() {
                            None
                        } else {
                            width
                        }
                    }),
                    Version::V1 => read(&group.join("cpu.cfs_quota_us")).and_then(|quota| {
                        quota_width(&quota, &read(&group.join("cpu.cfs_period_us"))?)
                    }),
                };
                if let Some(width) = width {
                    let best = match version {
                        Version::V2 => &mut v2,
                        Version::V1 => &mut v1,
                    };
                    *best = Some(best.map_or(width, |best: usize| best.min(width)));
                }
            }
        }
        (v2, v1)
    }

    pub(super) fn process_limits() -> [(Option<usize>, CpuThreadSource); 3] {
        let (v2, v1) = match (
            fs::read_to_string("/proc/self/cgroup"),
            fs::read_to_string("/proc/self/mountinfo"),
        ) {
            (Ok(cgroup), Ok(mountinfo)) => {
                cgroup_limits(&cgroup, &mountinfo, |path| fs::read_to_string(path).ok())
            }
            _ => (None, None),
        };
        let affinity = fs::read_to_string("/proc/thread-self/status")
            .or_else(|_| fs::read_to_string("/proc/self/status"))
            .ok()
            .and_then(|status| affinity_count(&status));
        [
            (v2, CpuThreadSource::CgroupV2),
            (v1, CpuThreadSource::CgroupV1),
            (affinity, CpuThreadSource::Affinity),
        ]
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn affinity_accepts_disjoint_ranges_and_rejects_bad_counts() {
            assert_eq!(affinity_count("Cpus_allowed_list:\t0-3,8,16-18\n"), Some(8));
            for value in ["", "3-1", "0-8,4", "0,,2", "x", "0-"] {
                assert_eq!(
                    affinity_count(&format!("Cpus_allowed_list:\t{value}")),
                    None
                );
            }
        }

        #[test]
        fn cgroup_uses_matching_mount_roots_and_all_visible_ancestors() {
            let cgroup =
                "0::/user.slice/user-42.slice/job/step\n3:cpuacct,cpu:/slurm/cluster/task\n";
            let mounts = concat!(
                "1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
                "2 0 0:1 /user.slice/user-42.slice/job /alternate rw - cgroup2 cgroup rw\n",
                "3 0 0:2 /slurm/cluster /v1\\040cpu rw - cgroup cgroup rw,cpu,cpuacct\n",
                "4 0 0:3 /slurm /other rw - cgroup cgroup rw,cpuset\n",
                "5 0 0:1 /user.slice/user-42.slice/jobs /unrelated rw - cgroup2 cgroup rw\n",
            );
            let read = |path: &Path| {
                let value = match path.to_str().unwrap() {
                    "/sys/fs/cgroup/user.slice/user-42.slice/job/step/cpu.max" => "max 100000",
                    "/sys/fs/cgroup/user.slice/user-42.slice/job/cpu.max" => "malformed",
                    "/sys/fs/cgroup/user.slice/user-42.slice/cpu.max" => "450000 100000",
                    "/sys/fs/cgroup/user.slice/cpu.max" => "800000 100000",
                    "/alternate/step/cpu.max" => "800000 100000",
                    "/v1 cpu/task/cpu.cfs_quota_us" => "-1",
                    "/v1 cpu/cpu.cfs_quota_us" => "250000",
                    "/v1 cpu/task/cpu.cfs_period_us" | "/v1 cpu/cpu.cfs_period_us" => "100000",
                    path if path.starts_with("/other/") || path.starts_with("/unrelated/") => {
                        panic!("read outside the matching process mounts: {path}")
                    }
                    _ => return None,
                };
                Some(value.to_owned())
            };
            assert_eq!(cgroup_limits(cgroup, mounts, read), (Some(4), Some(2)));
        }

        #[test]
        fn malformed_or_unlimited_cgroup_quotas_do_not_cap() {
            for (quota, period) in [
                ("max", "100"),
                ("-1", "100"),
                ("0", "100"),
                ("1", "0"),
                ("1", "bad"),
            ] {
                assert_eq!(quota_width(quota, period), None);
            }
            assert_eq!(quota_width("99", "100"), Some(1));
            assert_eq!(quota_width("299", "100"), Some(2));
            assert!(memberships("0::/../outside").0.is_none());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_uses_the_smallest_observed_positive_limit_and_explicit_fallbacks() {
        use CpuThreadSource::*;
        let limits = [
            (positive_count("2"), SlurmCpusPerTask),
            (positive_count("malformed"), SlurmCpusOnNode),
            (Some(4), CgroupV2),
            (Some(24), Affinity),
            (Some(2), AvailableParallelism),
        ];
        assert_eq!(
            select_budget(limits),
            CpuThreadBudget {
                threads: 2,
                source: SlurmCpusPerTask
            }
        );
        assert_eq!(
            select_budget(limits.into_iter().skip(1).take(3)),
            CpuThreadBudget {
                threads: 4,
                source: CgroupV2
            }
        );
        assert_eq!(
            select_budget([(Some(MAX_CPU_THREADS + 1), AvailableParallelism)]).source,
            Maximum
        );
        assert_eq!(
            select_budget([(positive_count("0"), SlurmCpusOnNode)]),
            CpuThreadBudget {
                threads: 1,
                source: Fallback
            }
        );
    }
}
