"""Resolve a single Slurm GPU to the physical GPU used by CUDA logical device zero."""

import csv
import ctypes
import os
import re
import subprocess
import uuid


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def logical_uuid():
    # These driver queries need no CUDA context, allocation, kernel launch or PTX compilation.
    cuda = ctypes.CDLL("libcuda.so.1")
    require(cuda.cuInit(0) == 0, "cuda_init_failed")
    count = ctypes.c_int()
    require(cuda.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value == 1, "expected_single_cuda_device")
    device = ctypes.c_int()
    require(cuda.cuDeviceGet(ctypes.byref(device), 0) == 0, "cuda_device_query_failed")
    value = (ctypes.c_ubyte * 16)()
    require(cuda.cuDeviceGetUuid_v2(ctypes.byref(value), device) == 0, "cuda_uuid_query_failed")
    return "GPU-" + str(uuid.UUID(bytes=bytes(value)))


def select_device(rows, assigned, visible, actual_uuid):
    require(re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", assigned) and
            re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", visible), "expected_one_assigned_visible_gpu")
    actual = [row for row in rows if row["uuid"].lower() == actual_uuid.lower()]
    require(len(actual) == 1, "cuda_device_absent_or_duplicate")
    dev = actual[0]
    if visible.startswith("GPU-"):
        require(dev["uuid"].lower().startswith(visible.lower()), "cuda_visibility_uuid_mismatch")
    if assigned.startswith("GPU-"):
        matches = [r for r in rows if r["uuid"].lower().startswith(assigned.lower())]
        require(matches == [dev], "slurm_uuid_mismatch")
        method = "slurm-uuid-and-cuda-uuid"
    else:
        matches = [r for r in rows if r["minor_number"] == int(assigned)]
        if matches:
            require(matches == [dev], "slurm_minor_cuda_uuid_disagree")
            method = "physical-minor-and-cuda-uuid"
        else:
            require(len(rows) == 1, "ambiguous_slurm_gpu_remap")
            method = "single-visible-nvml-and-cuda-uuid"
    return dict(dev, binding_method=method)


def assigned_gpu():
    assigned = os.environ.get("SLURM_JOB_GPUS", "")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(assigned and visible and "," not in assigned and "," not in visible and visible != "-1",
            "expected_one_assigned_visible_gpu")
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version,compute_cap,memory.total",
         "--format=csv,noheader,nounits"], text=True, timeout=20)
    nvml = ctypes.CDLL("libnvidia-ml.so.1")
    require(nvml.nvmlInit_v2() == 0, "nvml_init_failed")
    rows = []
    try:
        for values in csv.reader(output.splitlines(), skipinitialspace=True):
            gpu_uuid, name, driver, capability, mem = (v.strip() for v in values)
            handle = ctypes.c_void_p()
            require(nvml.nvmlDeviceGetHandleByUUID(gpu_uuid.encode(), ctypes.byref(handle)) == 0, "nvml_handle_failed")
            minor = ctypes.c_uint()
            require(nvml.nvmlDeviceGetMinorNumber(handle, ctypes.byref(minor)) == 0, "nvml_minor_failed")
            rows.append(dict(uuid=gpu_uuid, name=name, driver=driver, compute_capability=capability,
                             memory_mib=int(mem), minor_number=minor.value))
    finally:
        nvml.nvmlShutdown()
    return select_device(rows, assigned, visible, logical_uuid())
