#![deny(unsafe_code)]

use fd_cuda::coop_dispatch::{
    select_execution_mapping, CoopWorkloadSpec, DeviceLaunchProfile, ExecutionMapping,
};
use fd_cuda::{CudaDeviceInfo, CudaError, CudaLaunchLimits, CudaLocalOptimizerVariant};

fn bfgs_workload(atoms: u32, torsions: u32, pairs: u32, poses: u32) -> CoopWorkloadSpec {
    CoopWorkloadSpec::new(
        atoms,
        torsions,
        pairs,
        poses,
        CudaLocalOptimizerVariant::Opt00Bfgs,
    )
    .unwrap()
}

#[test]
fn shared_memory_limits_exclude_the_preferred_block_shape() {
    let workload = bfgs_workload(130, 22, 420, 64);
    let device = DeviceLaunchProfile::default();
    let baseline = select_execution_mapping(workload, device).unwrap();
    let block = baseline.selected_metrics;
    assert_eq!(block.mapping, ExecutionMapping::BlockPerPose);
    assert_eq!(block.dynamic_shared_bytes, 2560);

    let exact = select_execution_mapping(
        workload,
        DeviceLaunchProfile {
            shared_mem_per_block_bytes: 2560,
            shared_mem_per_sm_bytes: 2560,
            ..device
        },
    )
    .unwrap();
    assert_eq!(exact.selected, ExecutionMapping::BlockPerPose);
    assert_eq!(exact.selected_metrics.estimated_active_warps_per_sm, 8);

    for constrained in [
        DeviceLaunchProfile {
            shared_mem_per_block_bytes: 2559,
            ..device
        },
        DeviceLaunchProfile {
            shared_mem_per_sm_bytes: 2559,
            ..device
        },
    ] {
        let plan = select_execution_mapping(workload, constrained).unwrap();
        let [thread, warp, block] = plan.candidates;
        assert!(thread.estimated_active_warps_per_sm > 0);
        assert!(warp.estimated_active_warps_per_sm > 0);
        assert_eq!(block.estimated_active_warps_per_sm, 0);
        assert_eq!(block.estimated_occupancy, 0.0);
        assert_eq!(plan.selected_metrics, warp);
    }
}

#[test]
fn per_block_and_per_sm_register_limits_include_exact_fit() {
    let workload = bfgs_workload(14, 2, 6, 8);
    let exact = DeviceLaunchProfile {
        registers_per_block: 2048,
        registers_per_sm: 2048,
        ..DeviceLaunchProfile::default()
    };
    let plan = select_execution_mapping(workload, exact).unwrap();
    assert_eq!(plan.selected, ExecutionMapping::WarpPerPose);
    assert_eq!(plan.selected_metrics.block_dim_x, 32);
    assert_eq!(plan.selected_metrics.estimated_regs_per_thread, 64);
    assert_eq!(plan.selected_metrics.estimated_active_warps_per_sm, 1);

    for constrained in [
        DeviceLaunchProfile {
            registers_per_block: 2047,
            ..exact
        },
        DeviceLaunchProfile {
            registers_per_sm: 2047,
            ..exact
        },
    ] {
        assert!(matches!(
            select_execution_mapping(workload, constrained),
            Err(CudaError::LaunchLimit(_))
        ));
    }
}

#[test]
fn register_estimates_round_up_to_a_warp_allocation() {
    // 65 registers per thread need 72 allocated registers per thread, or
    // 2304 per 32-lane warp, even though the raw estimate is 2080 per warp.
    let workload = bfgs_workload(14, 3, 6, 8);
    let exact = DeviceLaunchProfile {
        registers_per_block: 2304,
        registers_per_sm: 2304,
        ..DeviceLaunchProfile::default()
    };
    let plan = select_execution_mapping(workload, exact).unwrap();
    assert_eq!(plan.selected, ExecutionMapping::WarpPerPose);
    assert_eq!(plan.selected_metrics.block_dim_x, 32);
    assert_eq!(plan.selected_metrics.estimated_regs_per_thread, 65);
    assert_eq!(plan.selected_metrics.estimated_active_warps_per_sm, 1);

    for constrained in [
        DeviceLaunchProfile {
            registers_per_block: 2303,
            ..exact
        },
        DeviceLaunchProfile {
            registers_per_sm: 2303,
            ..exact
        },
    ] {
        assert!(matches!(
            select_execution_mapping(workload, constrained),
            Err(CudaError::LaunchLimit(_))
        ));
    }
}

#[test]
fn grid_limit_includes_exact_fit_and_rejects_all_larger_grids() {
    let workload = bfgs_workload(14, 2, 6, 65_536);
    let exact = DeviceLaunchProfile {
        max_grid_x: 512,
        ..DeviceLaunchProfile::default()
    };
    let plan = select_execution_mapping(workload, exact).unwrap();
    assert_eq!(plan.selected, ExecutionMapping::ThreadPerPose);
    assert_eq!(plan.selected_metrics.grid_dim_x, 512);
    assert_eq!(plan.candidates[1].estimated_active_warps_per_sm, 0);
    assert_eq!(plan.candidates[2].estimated_active_warps_per_sm, 0);
    assert!(matches!(
        select_execution_mapping(
            workload,
            DeviceLaunchProfile {
                max_grid_x: 511,
                ..exact
            }
        ),
        Err(CudaError::LaunchLimit(_))
    ));
}

#[test]
fn constrained_block_geometry_retains_whole_warps_for_cooperative_shapes() {
    let workload = bfgs_workload(130, 22, 420, 300);
    let device = DeviceLaunchProfile {
        max_threads_per_block: 95,
        ..DeviceLaunchProfile::default()
    };
    let plan = select_execution_mapping(workload, device).unwrap();
    let [thread, warp, block] = plan.candidates;
    assert_eq!(thread.block_dim_x, 95);
    assert_eq!(warp.block_dim_x, 64);
    assert_eq!(warp.poses_per_block, 2);
    assert_eq!(block.block_dim_x, 64);
    assert_eq!(plan.selected, ExecutionMapping::BlockPerPose);
}

#[test]
fn oversized_scratch_cannot_wrap_into_a_feasible_shape() {
    let workload = bfgs_workload(1, u32::MAX - 6, 0, 1);
    let plan = select_execution_mapping(
        workload,
        DeviceLaunchProfile {
            shared_mem_per_block_bytes: u32::MAX,
            shared_mem_per_sm_bytes: u32::MAX,
            ..DeviceLaunchProfile::default()
        },
    )
    .unwrap();
    assert_eq!(plan.selected, ExecutionMapping::ThreadPerPose);
    for candidate in &plan.candidates[1..] {
        assert_eq!(candidate.dynamic_shared_bytes, u32::MAX);
        assert_eq!(candidate.estimated_active_warps_per_sm, 0);
    }
}

#[test]
fn bundled_target_gate_rejects_sub_sm75_with_typed_error() {
    let mut device = CudaDeviceInfo {
        ordinal: 0,
        name: "mock device".into(),
        total_memory_bytes: 1 << 30,
        compute_major: 7,
        compute_minor: 5,
        multiprocessor_count: 64,
        driver_version: 12_000,
        warp_size: 32,
        launch_limits: CudaLaunchLimits {
            max_threads_per_block: 1024,
            max_block_x: 1024,
            max_grid_x: i32::MAX as u32,
            max_grid_y: 65_535,
            max_shared_bytes: 49_152,
        },
        launch_profile: Some(DeviceLaunchProfile::default()),
    };

    for (major, minor) in [(6, 1), (7, 0)] {
        device.compute_major = major;
        device.compute_minor = minor;
        assert!(matches!(
            device.check_bundled_target(),
            Err(CudaError::UnsupportedDevice(_))
        ));
    }
    for (major, minor) in [(7, 5), (8, 9), (9, 0), (10, 0), (12, 0)] {
        device.compute_major = major;
        device.compute_minor = minor;
        assert!(device.check_bundled_target().is_ok());
    }
}
