//! Bounded, allocation-visible CUDA discovery and an opt-in numerical smoke.
use super::{capability, CliError, Operation, Options};
use crate::manifest::json_escape;
use fd_cuda::{CudaDeviceInfo, CudaError, FdAtomSiteF32, FdVinaWeightsF32};
use fd_scoring::default_cpu_thread_budget;

struct Problem {
    kind: &'static str,
    stage: &'static str,
    detail: String,
    code: Option<i32>,
    remedy: &'static str,
}

impl Problem {
    fn cuda(err: CudaError, stage: &'static str) -> Self {
        use CudaError::*;
        let mut code = None;
        let (kind, remedy) = match &err {
            DriverLibraryUnavailable => (
                "missing_driver",
                "Check that the NVIDIA driver is available to this process.",
            ),
            SymbolMissing(_) => ("missing_symbol", "Check the installed NVIDIA driver API."),
            NoDevices => (
                "no_visible_devices",
                "Check the assigned device visibility.",
            ),
            UnsupportedDevice(_) => ("unsupported_device", "Select a compatible visible device."),
            LaunchLimit(_) => (
                "resource_limit",
                "Check the requested launch against the selected device limits.",
            ),
            DriverCallFailed {
                fn_name,
                code: number,
            } => {
                code = Some(*number);
                match (*fn_name, *number) {
                    ("cuInit" | "cuDeviceGetCount", 100) => (
                        "no_visible_devices",
                        "Check the assigned device visibility.",
                    ),
                    ("cuModuleLoadDataEx", _) => (
                        "module_failure",
                        "Check the driver JIT and bundled PTX compatibility.",
                    ),
                    ("cuModuleGetFunction", _) => (
                        "kernel_symbol_failure",
                        "Check the required kernel exports in the bundled module.",
                    ),
                    ("cuLaunchKernel", _) => (
                        "launch_failure",
                        "Check the selected device and launch resources.",
                    ),
                    _ => (
                        "driver_error",
                        "Check the driver error code and device allocation.",
                    ),
                }
            }
            InvalidInput(_) => (
                "invalid_input",
                "Check the device ordinal and command options.",
            ),
        };
        Self {
            kind,
            stage,
            detail: err.to_string(),
            code,
            remedy,
        }
    }

    fn json(&self) -> String {
        format!(
            r#"{{"kind":"{}","stage":"{}","detail":{},"driver_code":{},"remedy":{}}}"#,
            self.kind,
            self.stage,
            json_escape(&self.detail),
            self.code.map_or_else(|| "null".into(), |x| x.to_string()),
            json_escape(self.remedy)
        )
    }
}

// Two sites of radius 1 at separation 1 have overlap 1. With only the
// repulsive weight set to 1 the exact energy and gradient are (1, +2, 0, 0).
fn smoke(ordinal: i32) -> Result<(), Problem> {
    let left = FdAtomSiteF32 {
        radius: 1.0,
        ..Default::default()
    };
    let right = FdAtomSiteF32 { x: 1.0, ..left };
    let weights = FdVinaWeightsF32 {
        repulsion: 1.0,
        cutoff: 8.0,
        ..Default::default()
    };
    let batch = fd_cuda::evaluate_pair_batch_gpu(ordinal, &[left], &[right], weights)
        .map_err(|err| Problem::cuda(err, "pair_smoke"))?;
    if matches!(batch.outputs.as_slice(), [p] if p.status == 0 && p.energy == 1.0
        && p.grad_x == 2.0 && p.grad_y == 0.0 && p.grad_z == 0.0)
    {
        Ok(())
    } else {
        Err(Problem {
            kind: "numerical_mismatch",
            stage: "pair_smoke",
            detail: "pair energy, gradient or status differed from the exact repulsion reference"
                .into(),
            code: None,
            remedy: "Check the bundled artifact and rerun device conformance.",
        })
    }
}

#[derive(Default)]
struct Report {
    devices: Vec<CudaDeviceInfo>,
    selected: Option<i32>,
    problem: Option<Problem>,
    module_state: &'static str,
    smoke_state: &'static str,
    discovery: &'static str,
}

fn device_json(device: &CudaDeviceInfo) -> String {
    let limits = device.launch_limits;
    let occupancy = device.launch_profile.map_or_else(|| "null".to_owned(), |p| {
        format!(r#"{{"max_threads_per_sm":{},"max_blocks_per_sm":{},"shared_bytes_per_sm":{},"registers_per_sm":{}}}"#,
            p.max_threads_per_sm,p.max_blocks_per_sm,p.shared_mem_per_sm_bytes,p.registers_per_sm)
    });
    let target = match device.check_bundled_target() {
        Ok(()) => "compatible_unqualified",
        Err(_) => "unsupported",
    };
    format!(
        r#"{{"ordinal":{},"name":{},"compute_capability":[{},{}],"driver_api_version":{},"total_memory_bytes":{},"multiprocessors":{},"warp_size":{},"target_status":"{}","max_threads_per_block":{},"max_block_x":{},"max_grid_x":{},"max_grid_y":{},"max_shared_bytes":{},"multiprocessor_limits":{}}}"#,
        device.ordinal,
        json_escape(&device.name),
        device.compute_major,
        device.compute_minor,
        device.driver_version,
        device.total_memory_bytes,
        device.multiprocessor_count,
        device.warp_size,
        target,
        limits.max_threads_per_block,
        limits.max_block_x,
        limits.max_grid_x,
        limits.max_grid_y,
        limits.max_shared_bytes,
        occupancy
    )
}

impl Report {
    fn print(&self, json: bool) {
        let cpu_budget = default_cpu_thread_budget();
        let (major, minor) = fd_cuda::BUNDLED_MIN_CC;
        let hash = fd_cuda::grid_ptx_sha256();
        if json {
            use Operation::*;
            let operations =
                capability::descriptions(&[Score, Minimize, Dock, Screen, Ensemble, ResearchApi])
                    .map(|line| json_escape(line.trim()))
                    .collect::<Vec<_>>()
                    .join(",");
            println!(
                r#"{{"schema":"fd-doctor-v1","version":"{}","source_revision":{},"os":"{}","arch":"{}","cpu_threads":{},"cpu_threads_source":"{}","cuda_compiled":{},"ptx":{{"sha256":"{}","target":"sm_{}{}","isa":"{}"}},"discovery":"{}","devices":[{}],"selected_ordinal":{},"module_load":"{}","pair_smoke":"{}","build_operations":[{}],"problem":{}}}"#,
                env!("CARGO_PKG_VERSION"),
                option_env!("FD_BUILD_REVISION").map_or_else(|| "null".into(), json_escape),
                std::env::consts::OS,
                std::env::consts::ARCH,
                cpu_budget.threads,
                cpu_budget.source.as_str(),
                fd_cuda::status().implemented,
                hash,
                major,
                minor,
                fd_cuda::BUNDLED_PTX_VERSION,
                self.discovery,
                self.devices
                    .iter()
                    .map(device_json)
                    .collect::<Vec<_>>()
                    .join(","),
                self.selected
                    .map_or_else(|| "null".into(), |n| n.to_string()),
                self.module_state,
                self.smoke_state,
                operations,
                self.problem
                    .as_ref()
                    .map_or_else(|| "null".into(), Problem::json)
            );
        } else {
            println!(
                "FerrumDock {}  {} {}  CPU threads {} ({})",
                env!("CARGO_PKG_VERSION"),
                std::env::consts::OS,
                std::env::consts::ARCH,
                cpu_budget.threads,
                cpu_budget.source.as_str()
            );
            println!(
                "Bundled PTX ISA {} sm_{major}{minor}  SHA-256 {hash}",
                fd_cuda::BUNDLED_PTX_VERSION
            );
            println!(
                "CUDA discovery {}  module {}  pair smoke {}",
                self.discovery, self.module_state, self.smoke_state
            );
            for device in &self.devices {
                println!(
                    "Device {}: {}  CC {}.{}  driver API {}  memory {} bytes  {}",
                    device.ordinal,
                    device.name,
                    device.compute_major,
                    device.compute_minor,
                    device.driver_version,
                    device.total_memory_bytes,
                    device.check_bundled_target().map_or_else(
                        |err| err.to_string(),
                        |()| "target compatible; scientific qualification separate".into()
                    )
                );
            }
            if let Some(problem) = &self.problem {
                println!("{}: {}. {}", problem.stage, problem.detail, problem.remedy);
            }
        }
    }
}

pub(super) fn run(args: &[String]) -> Result<(), CliError> {
    let (report, json, exit) = diagnose(args, fd_cuda::probe_cuda_devices, smoke)?;
    report.print(json);
    if exit != 0 {
        return Err(CliError {
            code: exit,
            message: report.problem.expect("failed diagnosis has reason").detail,
        });
    }
    Ok(())
}

fn diagnose(
    args: &[String],
    probe: impl FnOnce() -> Result<Vec<CudaDeviceInfo>, CudaError>,
    smoke: impl FnOnce(i32) -> Result<(), Problem>,
) -> Result<(Report, bool, u8), CliError> {
    let opts = Options::parse(
        args,
        &["--backend", "--device-ordinal"],
        &["--json", "--smoke"],
    )?;
    let cpu_only = opts.values.contains_key("--backend")
        && opts.choice("--backend", "cpu", &["cpu", "cuda"])? == "cpu";
    let explicit_device = opts.values.contains_key("--device-ordinal");
    let run_smoke = opts.switches.contains("--smoke");
    if cpu_only && (explicit_device || run_smoke) {
        return Err(CliError::usage(
            "--device-ordinal and --smoke require CUDA discovery",
        ));
    }
    let ordinal = i32::try_from(opts.unsigned("--device-ordinal", 0, false)?)
        .map_err(|_| CliError::usage("--device-ordinal exceeds the supported range"))?;
    let json = opts.switches.contains("--json");
    let require_cuda = opts.values.contains_key("--backend") || explicit_device || run_smoke;
    let mut report = Report {
        discovery: "not_probed",
        module_state: "not_probed",
        smoke_state: "not_run",
        ..Report::default()
    };
    if cpu_only {
        return Ok((report, json, 0));
    }
    match probe() {
        Err(err) => {
            report.discovery = "unavailable";
            report.problem = Some(Problem::cuda(err, "discovery"));
        }
        Ok(devices) => {
            report.discovery = "discovered";
            report.devices = devices;
            if require_cuda {
                report.selected = Some(ordinal);
                let Some(device) = report.devices.iter().find(|d| d.ordinal == ordinal) else {
                    report.problem = Some(Problem::cuda(
                        CudaError::InvalidInput(
                            "selected ordinal is outside the visible CUDA allocation",
                        ),
                        "selection",
                    ));
                    return Ok((report, json, 2));
                };
                if let Err(err) = device.check_bundled_target() {
                    report.problem = Some(Problem::cuda(err, "target_check"));
                } else if run_smoke {
                    match smoke(ordinal) {
                        Ok(()) => {
                            report.module_state = "loaded";
                            report.smoke_state = "passed";
                        }
                        Err(err) => {
                            report.module_state = match err.kind {
                                "numerical_mismatch"
                                | "launch_failure"
                                | "kernel_symbol_failure" => "loaded",
                                "module_failure" => "failed",
                                _ => "unknown",
                            };
                            report.smoke_state = "failed";
                            report.problem = Some(err);
                        }
                    }
                }
            }
        }
    }
    let exit = u8::from(require_cuda && report.problem.is_some());
    Ok((report, json, exit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_cuda::CudaLaunchLimits;

    fn args(words: &str) -> Vec<String> {
        words.split_whitespace().map(String::from).collect()
    }
    fn device(ordinal: i32, major: i32, minor: i32) -> CudaDeviceInfo {
        CudaDeviceInfo {
            ordinal,
            name: "mock \"device\"".into(),
            compute_major: major,
            compute_minor: minor,
            driver_version: 12000,
            multiprocessor_count: 8,
            warp_size: 32,
            total_memory_bytes: 1 << 30,
            launch_profile: Some(fd_cuda::coop_dispatch::DeviceLaunchProfile {
                sm_count: 8,
                ..Default::default()
            }),
            launch_limits: CudaLaunchLimits {
                max_threads_per_block: 1024,
                max_block_x: 1024,
                max_grid_x: i32::MAX as u32,
                max_grid_y: 65535,
                max_shared_bytes: 49152,
            },
        }
    }

    #[test]
    fn cpu_and_invalid_arguments_do_not_touch_driver() {
        let forbidden = || panic!("driver invoked");
        let never_smoke = |_| panic!("smoke invoked");
        let (r, _, code) = diagnose(&args("--backend cpu --json"), forbidden, never_smoke).unwrap();
        assert_eq!((r.discovery, code), ("not_probed", 0));
        for argv in [
            "--backend cpu --smoke",
            "--backend cpu --device-ordinal 0",
            "--backend auto",
            "--device-ordinal -1",
            "--device-ordinal 2147483648",
            "--smoke --smoke",
        ] {
            assert_eq!(
                diagnose(&args(argv), forbidden, never_smoke)
                    .err()
                    .unwrap()
                    .code,
                2
            );
        }
    }

    #[test]
    fn missing_driver_and_target_fail_only_when_cuda_requested() {
        for (argv, code) in [("", 0), ("--backend cuda", 1), ("--smoke", 1)] {
            let (report, _, actual) = diagnose(
                &args(argv),
                || Err(CudaError::DriverLibraryUnavailable),
                |_| panic!(),
            )
            .unwrap();
            assert_eq!(actual, code);
            assert_eq!(report.problem.unwrap().kind, "missing_driver");
        }
        for (major, minor, expected) in [
            (7, 0, 1),
            (7, 5, 0),
            (8, 6, 0),
            (8, 9, 0),
            (9, 0, 0),
            (10, 0, 0),
            (12, 0, 0),
        ] {
            let (report, _, code) = diagnose(
                &args("--backend cuda"),
                || Ok(vec![device(0, major, minor)]),
                |_| panic!(),
            )
            .unwrap();
            assert_eq!(code, expected);
            assert_eq!(report.module_state, "not_probed");
            assert!(
                super::super::json_min::Parser::new(&device_json(&report.devices[0]))
                    .parse_document()
                    .is_ok()
            );
        }
    }

    #[test]
    fn missing_limits_reject_only_the_affected_device_without_launching() {
        let devices = || {
            let mut old = device(0, 8, 0);
            old.launch_profile = None;
            Ok(vec![old, device(1, 8, 6)])
        };
        let (report, _, code) = diagnose(&args("--smoke"), devices, |_| panic!()).unwrap();
        assert_eq!(code, 1);
        assert_eq!(report.problem.unwrap().kind, "unsupported_device");
        let (_, _, code) = diagnose(
            &args("--backend cuda --device-ordinal 1"),
            devices,
            |_| panic!(),
        )
        .unwrap();
        assert_eq!(code, 0);
    }

    #[test]
    fn smoke_runs_only_on_selected_visible_ordinal_and_preserves_driver_error() {
        let devices = || Ok(vec![device(0, 7, 0), device(1, 8, 6)]);
        let (r, _, code) = diagnose(&args("--smoke --device-ordinal 1"), devices, |ordinal| {
            assert_eq!(ordinal, 1);
            Ok(())
        })
        .unwrap();
        assert_eq!(
            (r.module_state, r.smoke_state, code),
            ("loaded", "passed", 0)
        );
        let (_, _, bad) = diagnose(&args("--device-ordinal 2"), devices, |_| panic!()).unwrap();
        assert_eq!(bad, 2);
        let (r, _, code) = diagnose(&args("--smoke --device-ordinal 1"), devices, |_| {
            Err(Problem::cuda(
                CudaError::DriverCallFailed {
                    fn_name: "cuModuleLoadDataEx",
                    code: 222,
                },
                "pair_smoke",
            ))
        })
        .unwrap();
        assert_eq!(
            (r.module_state, r.smoke_state, code),
            ("failed", "failed", 1)
        );
        assert_eq!(r.problem.unwrap().code, Some(222));
    }
}
