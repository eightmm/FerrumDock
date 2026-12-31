//! Dynamically loaded CUDA Driver API probing. No context is created by probing.
//! The library stays open while any of its function pointers are used.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaError {
    DriverLibraryUnavailable,
    SymbolMissing(&'static str),
    DriverCallFailed { fn_name: &'static str, code: i32 },
    InvalidInput(&'static str),
    NoDevices,
    UnsupportedDevice(&'static str),
    LaunchLimit(&'static str),
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DriverLibraryUnavailable => f.write_str("CUDA driver library unavailable"),
            Self::SymbolMissing(name) => write!(f, "CUDA driver symbol missing: {name}"),
            Self::DriverCallFailed { fn_name, code } => {
                write!(f, "{fn_name} failed with CUDA error {code}")
            }
            Self::InvalidInput(message) => f.write_str(message),
            Self::UnsupportedDevice(reason) | Self::LaunchLimit(reason) => f.write_str(reason),
            Self::NoDevices => f.write_str("no CUDA devices found"),
        }
    }
}
impl std::error::Error for CudaError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub total_memory_bytes: usize,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub multiprocessor_count: i32,
    pub driver_version: i32,
    pub warp_size: i32,
    pub launch_limits: CudaLaunchLimits,
    /// Occupancy-model inputs observed on this visible device.
    pub launch_profile: Option<crate::coop_dispatch::DeviceLaunchProfile>,
}

impl CudaDeviceInfo {
    /// Necessary hardware conditions only. The driver must still JIT the module.
    pub fn check_bundled_target(&self) -> Result<(), CudaError> {
        if (self.compute_major, self.compute_minor) < crate::BUNDLED_MIN_CC {
            return Err(CudaError::UnsupportedDevice(
                "bundled sm_75 PTX requires compute capability 7.5 or newer",
            ));
        }
        if self.warp_size != 32 {
            return Err(CudaError::UnsupportedDevice(
                "bundled kernels require 32-lane warps",
            ));
        }
        if self.compute_minor < 0
            || self.driver_version <= 0
            || self.total_memory_bytes == 0
            || self.multiprocessor_count <= 0
            || self.launch_limits.max_shared_bytes == 0
        {
            return Err(CudaError::UnsupportedDevice(
                "invalid CUDA device attributes",
            ));
        }
        self.launch_profile
            .ok_or(CudaError::UnsupportedDevice(
                "CUDA driver does not report the required multiprocessor limits",
            ))?
            .validate()
            .map_err(|_| CudaError::UnsupportedDevice("invalid CUDA multiprocessor resources"))?;
        self.launch_limits.check(1, 1, 1, 0)
    }
}

/// Driver limits for the one-dimensional thread blocks and 1D/2D grids used by the bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaLaunchLimits {
    pub max_threads_per_block: u32,
    pub max_block_x: u32,
    pub max_grid_x: u32,
    pub max_grid_y: u32,
    pub max_shared_bytes: u32,
}

impl CudaLaunchLimits {
    fn check(&self, grid_x: u32, grid_y: u32, threads: u32, shared: u32) -> Result<(), CudaError> {
        if grid_x == 0 || grid_y == 0 || grid_x > self.max_grid_x || grid_y > self.max_grid_y {
            return Err(CudaError::LaunchLimit(
                "CUDA grid dimensions exceed device limits",
            ));
        }
        if threads == 0 || threads > self.max_threads_per_block || threads > self.max_block_x {
            return Err(CudaError::LaunchLimit(
                "CUDA block dimensions exceed device limits",
            ));
        }
        if shared > self.max_shared_bytes {
            return Err(CudaError::LaunchLimit(
                "CUDA dynamic shared memory exceeds device limit",
            ));
        }
        Ok(())
    }
}

/// Point-in-time memory figures reported by the active CUDA context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaMemoryInfo {
    pub free_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum McChunkMode {
    Legacy,
    Steric,
    Exchange,
    Warp1,
    Warp2,
    Warp4,
    Warp4Opt00,
    Warp8,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl McChunkMode {
    pub(crate) fn warps_per_block(self) -> u32 {
        match self {
            Self::Legacy | Self::Steric | Self::Exchange | Self::Warp4 | Self::Warp4Opt00 => 4,
            Self::Warp1 => 1,
            Self::Warp2 => 2,
            Self::Warp8 => 8,
        }
    }
}

/// Test-only tally of copy wrapper calls whose driver call returned success.
/// This counts accepted API submissions on the calling thread, not bytes observed
/// on the PCIe bus; async copies may still be pending when recorded.
#[cfg(test)]
pub(crate) mod copy_trace {
    use std::cell::Cell;

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub(crate) struct CopyTrace {
        pub(crate) async_htod_bytes: u64,
        pub(crate) async_htod_copies: u32,
        pub(crate) async_dtoh_bytes: u64,
        pub(crate) async_dtoh_copies: u32,
        pub(crate) sync_htod_bytes: u64,
        pub(crate) sync_dtoh_bytes: u64,
        pub(crate) sync_htod_copies: u32,
        pub(crate) sync_dtoh_copies: u32,
    }

    thread_local! {
        static TRACE: Cell<CopyTrace> = const { Cell::new(CopyTrace {
            async_htod_bytes: 0,
            async_htod_copies: 0,
            async_dtoh_bytes: 0,
            async_dtoh_copies: 0,
            sync_htod_bytes: 0,
            sync_dtoh_bytes: 0,
            sync_htod_copies: 0,
            sync_dtoh_copies: 0,
        }) };
    }

    /// Successful driver calls on this thread. Allocation payloads are cumulative,
    /// not peak memory, and sync counts exclude waits implicit in other calls.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub(crate) struct Activity {
        pub(crate) device_allocations: u32,
        pub(crate) device_bytes: usize,
        pub(crate) pinned_allocations: u32,
        pub(crate) pinned_bytes: usize,
        pub(crate) launches: u32,
        pub(crate) event_syncs: u32,
        pub(crate) stream_syncs: u32,
        pub(crate) context_syncs: u32,
    }

    thread_local! {
        static ACTIVITY: Cell<Activity> = Cell::default();
    }

    pub(crate) fn take_activity() -> Activity {
        ACTIVITY.with(Cell::take)
    }

    pub(super) fn record_activity(update: impl FnOnce(&mut Activity)) {
        ACTIVITY.with(|cell| {
            let mut activity = cell.get();
            update(&mut activity);
            cell.set(activity);
        });
    }

    pub(crate) fn take() -> CopyTrace {
        TRACE.with(Cell::take)
    }

    pub(super) fn record(update: impl FnOnce(&mut CopyTrace)) {
        TRACE.with(|cell| {
            let mut trace = cell.get();
            update(&mut trace);
            cell.set(trace);
        });
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[allow(clippy::arc_with_non_send_sync)] // Arc is required for resource ownership; handles remain thread-affine.
mod linux {
    use super::*;

    use crate::population::lga::{
        LgaAcceptedDetails, LgaCandidateRef, LgaPrepareConfigF64, LgaPreparePopulation,
        LgaPrepareReceipt, LgaStageBuffers, LgaStagePlan, LgaUpdateAttestation, LgaUpdateChild,
        LgaUpdateConfig, LgaUpdateReceipt, LgaValueReceiptF32,
    };
    use crate::population::resident_abi::{
        CsaAcceptedBoxF64, CsaAcceptedBuffers, CsaAcceptedPlan, CsaAcceptedReceipt, CsaBankState,
        CsaBankUpdateBuffers, CsaBankUpdatePlan, CsaBankUpdateReceipt, CsaPrepareBuffers,
        CsaPreparePlan, CsaPrepareReceipt, CsaRank, CsaRoundConfigF64, CsaSettleBuffers,
        CsaSettlePlan, CsaSettleReceipt, CSA_WORK_SLOT_WORDS, CSA_WORK_WORDS,
    };
    use std::{
        cell::{Cell, OnceCell, RefCell},
        marker::PhantomData,
        mem,
        rc::Rc,
        sync::Arc,
    };

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }
    type Init = unsafe extern "C" fn(u32) -> c_int;
    type Version = unsafe extern "C" fn(*mut c_int) -> c_int;
    type Count = unsafe extern "C" fn(*mut c_int) -> c_int;
    type Device = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
    type Name = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
    type Memory = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
    type Attribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;

    type PrimaryRetain = unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int;
    type PrimaryRelease = unsafe extern "C" fn(c_int) -> c_int;
    type HandleCall = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CtxSync = unsafe extern "C" fn() -> c_int;
    type MemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
    type Alloc = unsafe extern "C" fn(*mut u64, usize) -> c_int;
    type Free = unsafe extern "C" fn(u64) -> c_int;
    type AllocHost = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
    type FreeHost = unsafe extern "C" fn(*mut c_void) -> c_int;
    type HtoD = unsafe extern "C" fn(u64, *const c_void, usize) -> c_int;
    type DtoH = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;
    type HtoDAsync = unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> c_int;
    type DtoHAsync = unsafe extern "C" fn(*mut c_void, u64, usize, *mut c_void) -> c_int;
    type ModuleLoad = unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_void,
        u32,
        *mut c_int,
        *mut *mut c_void,
    ) -> c_int;
    type ModuleGet = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int;
    type Launch = unsafe extern "C" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int;
    type Create = unsafe extern "C" fn(*mut *mut c_void, u32) -> c_int;
    type EventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    type EventElapsed = unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> c_int;
    fn check(name: &'static str, code: i32) -> Result<(), CudaError> {
        if code == 0 {
            #[cfg(test)]
            copy_trace::record_activity(|t| match name {
                "cuCtxSynchronize" => t.context_syncs += 1,
                "cuEventSynchronize" => t.event_syncs += 1,
                "cuStreamSynchronize" => t.stream_syncs += 1,
                op if op == "cuLaunchKernel" || op.starts_with("cuLaunchKernel(") => {
                    t.launches += 1
                }
                _ => {}
            });
            Ok(())
        } else {
            Err(CudaError::DriverCallFailed {
                fn_name: name,
                code,
            })
        }
    }
    pub struct CudaDriver {
        handle: *mut c_void,
        init: Init,
        version: Version,
        count: Count,
        device: Device,
        name: Name,
        memory: Memory,
        attribute: Attribute,
        primary_retain: PrimaryRetain,
        primary_release: PrimaryRelease,
        ctx_sync: CtxSync,
        mem_get_info: MemGetInfo,
        ctx_set: HandleCall,
        alloc: Alloc,
        free: Free,
        alloc_host: AllocHost,
        free_host: FreeHost,
        htod: HtoD,
        dtoh: DtoH,
        htod_async: HtoDAsync,
        dtoh_async: DtoHAsync,
        module_load: ModuleLoad,
        module_unload: HandleCall,
        module_get: ModuleGet,
        launch: Launch,
        stream_create: Create,
        stream_sync: HandleCall,
        stream_destroy: HandleCall,
        event_create: Create,
        event_record: EventRecord,
        event_sync: HandleCall,
        event_query: HandleCall,
        event_elapsed: EventElapsed,
        event_destroy: HandleCall,
    }
    struct Library(*mut c_void);
    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: the handle was returned by dlopen and is closed exactly once.
            unsafe {
                dlclose(self.0);
            }
        }
    }
    impl CudaDriver {
        pub fn load() -> Result<Self, CudaError> {
            // SAFETY: the filename is NUL-terminated and RTLD_LAZY is a valid flag.
            let handle = unsafe { dlopen(c"libcuda.so.1".as_ptr(), 1) };
            if handle.is_null() {
                return Err(CudaError::DriverLibraryUnavailable);
            }
            let library = Library(handle);
            fn symbol(handle: *mut c_void, name: &'static str) -> Result<*mut c_void, CudaError> {
                let c_name = CString::new(name).expect("static symbol name contains no NUL");
                // SAFETY: handle is a live dlopen handle and name is NUL-terminated.
                let pointer = unsafe { dlsym(handle, c_name.as_ptr()) };
                if pointer.is_null() {
                    Err(CudaError::SymbolMissing(name))
                } else {
                    Ok(pointer)
                }
            }
            macro_rules! load {
                ($name:literal, $ty:ty) => {{
                    let pointer = symbol(handle, $name)?;
                    // SAFETY: CUDA specifies this symbol with the declared function signature;
                    // Linux represents function and data pointers with equal sizes.
                    unsafe { mem::transmute::<*mut c_void, $ty>(pointer) }
                }};
            }
            let driver = Self {
                handle,
                init: load!("cuInit", Init),
                version: load!("cuDriverGetVersion", Version),
                count: load!("cuDeviceGetCount", Count),
                device: load!("cuDeviceGet", Device),
                name: load!("cuDeviceGetName", Name),
                memory: load!("cuDeviceTotalMem_v2", Memory),
                attribute: load!("cuDeviceGetAttribute", Attribute),
                primary_retain: load!("cuDevicePrimaryCtxRetain", PrimaryRetain),
                primary_release: load!("cuDevicePrimaryCtxRelease_v2", PrimaryRelease),
                ctx_sync: load!("cuCtxSynchronize", CtxSync),
                mem_get_info: load!("cuMemGetInfo_v2", MemGetInfo),
                ctx_set: load!("cuCtxSetCurrent", HandleCall),
                alloc: load!("cuMemAlloc_v2", Alloc),
                free: load!("cuMemFree_v2", Free),
                alloc_host: load!("cuMemAllocHost_v2", AllocHost),
                free_host: load!("cuMemFreeHost", FreeHost),
                htod: load!("cuMemcpyHtoD_v2", HtoD),
                dtoh: load!("cuMemcpyDtoH_v2", DtoH),
                htod_async: load!("cuMemcpyHtoDAsync_v2", HtoDAsync),
                dtoh_async: load!("cuMemcpyDtoHAsync_v2", DtoHAsync),
                module_load: load!("cuModuleLoadDataEx", ModuleLoad),
                module_unload: load!("cuModuleUnload", HandleCall),
                module_get: load!("cuModuleGetFunction", ModuleGet),
                launch: load!("cuLaunchKernel", Launch),
                stream_create: load!("cuStreamCreate", Create),
                stream_sync: load!("cuStreamSynchronize", HandleCall),
                stream_destroy: load!("cuStreamDestroy_v2", HandleCall),
                event_create: load!("cuEventCreate", Create),
                event_record: load!("cuEventRecord", EventRecord),
                event_sync: load!("cuEventSynchronize", HandleCall),
                event_query: load!("cuEventQuery", HandleCall),
                event_elapsed: load!("cuEventElapsedTime", EventElapsed),
                event_destroy: load!("cuEventDestroy_v2", HandleCall),
            };
            mem::forget(library);
            Ok(driver)
        }
        fn inventory(&self) -> Result<(i32, i32), CudaError> {
            // SAFETY: driver is live; both outputs point to writable integers.
            unsafe {
                check("cuInit", (self.init)(0))?;
                let mut version = 0;
                check("cuDriverGetVersion", (self.version)(&mut version))?;
                let mut count = 0;
                check("cuDeviceGetCount", (self.count)(&mut count))?;
                if count <= 0 {
                    return Err(CudaError::NoDevices);
                }
                Ok((version, count))
            }
        }

        pub fn devices(&self) -> Result<Vec<CudaDeviceInfo>, CudaError> {
            let (version, count) = self.inventory()?;
            (0..count)
                .map(|ordinal| self.describe(ordinal, version))
                .collect()
        }

        pub fn selected_device(&self, ordinal: i32) -> Result<CudaDeviceInfo, CudaError> {
            let (version, count) = self.inventory()?;
            if !(0..count).contains(&ordinal) {
                return Err(CudaError::InvalidInput("device ordinal out of range"));
            }
            self.describe(ordinal, version)
        }

        fn describe(&self, ordinal: i32, version: i32) -> Result<CudaDeviceInfo, CudaError> {
            // SAFETY: the driver is live, each output is writable and the bounded name is terminated.
            unsafe {
                let mut device = 0;
                check("cuDeviceGet", (self.device)(&mut device, ordinal))?;
                let mut name = [0 as c_char; 256];
                check(
                    "cuDeviceGetName",
                    (self.name)(name.as_mut_ptr(), name.len() as i32, device),
                )?;
                name[255] = 0;
                let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
                let mut memory = 0;
                check("cuDeviceTotalMem_v2", (self.memory)(&mut memory, device))?;
                let attribute = |id| {
                    let mut value = 0;
                    check(
                        "cuDeviceGetAttribute",
                        (self.attribute)(&mut value, id, device),
                    )?;
                    Ok(value)
                };
                let limit = |id| {
                    u32::try_from(attribute(id)?)
                        .map_err(|_| CudaError::UnsupportedDevice("negative CUDA launch limit"))
                };
                let multiprocessors = attribute(16)?;
                let launch_limits = CudaLaunchLimits {
                    max_threads_per_block: limit(1)?,
                    max_block_x: limit(2)?,
                    max_grid_x: limit(5)?,
                    max_grid_y: limit(6)?,
                    max_shared_bytes: limit(8)?,
                };
                Ok(CudaDeviceInfo {
                    ordinal,
                    name,
                    total_memory_bytes: memory,
                    compute_major: attribute(75)?,
                    compute_minor: attribute(76)?,
                    multiprocessor_count: multiprocessors,
                    driver_version: version,
                    warp_size: attribute(10)?,
                    launch_limits,
                    launch_profile: match (|| {
                        Ok(crate::coop_dispatch::DeviceLaunchProfile {
                            sm_count: u32::try_from(multiprocessors).map_err(|_| {
                                CudaError::UnsupportedDevice("negative CUDA multiprocessor count")
                            })?,
                            max_threads_per_sm: limit(39)?,
                            max_blocks_per_sm: limit(106)?,
                            max_threads_per_block: launch_limits
                                .max_threads_per_block
                                .min(launch_limits.max_block_x),
                            max_grid_x: launch_limits.max_grid_x,
                            shared_mem_per_block_bytes: launch_limits.max_shared_bytes,
                            shared_mem_per_sm_bytes: limit(81)?,
                            registers_per_block: limit(12)?,
                            registers_per_sm: limit(82)?,
                        })
                    })() {
                        Ok(profile) => Some(profile),
                        // Older drivers may not implement every occupancy attribute.
                        // Keep this ordinal visible to discovery and other devices usable.
                        Err(CudaError::DriverCallFailed {
                            fn_name: "cuDeviceGetAttribute",
                            code: 1,
                        }) => None,
                        Err(error) => return Err(error),
                    },
                })
            }
        }
    }
    // CUDA resources are thread-affine; Rc marker prevents moving them across threads.
    pub struct CudaContext {
        driver: Arc<CudaDriver>,
        handle: *mut c_void,
        device: c_int,
        launch_limits: CudaLaunchLimits,
        multiprocessor_count: u32,
        submissions_stopped: Cell<bool>,
        drain_epoch: Cell<u64>,
        retired: RefCell<Vec<(ResourceUses, Allocation)>>,
        module: OnceCell<CudaModule>,
        _thread: PhantomData<Rc<()>>,
    }
    impl CudaContext {
        pub(crate) fn create(
            driver: Arc<CudaDriver>,
            info: &CudaDeviceInfo,
        ) -> Result<Arc<Self>, CudaError> {
            info.check_bundled_target()?;
            let ordinal = info.ordinal;
            let mut device = 0;
            let mut handle = std::ptr::null_mut();
            // SAFETY: driver is live and output pointers are valid; retain does not push a context.
            unsafe {
                check("cuDeviceGet", (driver.device)(&mut device, ordinal))?;
                check(
                    "cuDevicePrimaryCtxRetain",
                    (driver.primary_retain)(&mut handle, device),
                )?;
            }
            Ok(Arc::new(Self {
                driver,
                handle,
                device,
                launch_limits: info.launch_limits,
                multiprocessor_count: info.multiprocessor_count as u32,
                submissions_stopped: Cell::new(false),
                drain_epoch: Cell::new(0),
                retired: RefCell::default(),
                module: OnceCell::new(),
                _thread: PhantomData,
            }))
        }
        /// Resolve a kernel in this owner's lazily loaded bundled module.
        pub(crate) fn function(self: &Arc<Self>, name: &str) -> Result<CudaFunction, CudaError> {
            let c_name = CString::new(name)
                .map_err(|_| CudaError::InvalidInput("function name contains NUL"))?;
            self.set_current()?;
            let module = match self.module.get() {
                Some(module) => module,
                None => {
                    let loaded = CudaModule::load(&self.driver)?;
                    self.module.get_or_init(|| loaded)
                }
            };
            let mut handle = std::ptr::null_mut();
            // SAFETY: module is live, name is NUL-terminated, and output is writable.
            check("cuModuleGetFunction", unsafe {
                (self.driver.module_get)(&mut handle, module.handle, c_name.as_ptr())
            })?;
            Ok(CudaFunction {
                context: Arc::clone(self),
                handle,
                name: name.to_owned(),
            })
        }
        #[cfg(test)]
        pub(crate) fn module_is_loaded(&self) -> bool {
            self.module.get().is_some()
        }
        pub(crate) fn ensure_submissions(&self) -> Result<(), CudaError> {
            if self.submissions_stopped.get() {
                return Err(CudaError::InvalidInput(
                    "CUDA session is unusable after a failed synchronization",
                ));
            }
            Ok(())
        }
        pub(crate) fn set_current(&self) -> Result<(), CudaError> {
            self.ensure_submissions()?;
            self.set_current_for_cleanup()
        }
        pub(crate) fn stop_submissions(&self) {
            self.submissions_stopped.set(true);
        }
        // Cleanup may still establish completion after the owner stops accepting work.
        fn set_current_for_cleanup(&self) -> Result<(), CudaError> {
            // SAFETY: context and driver remain alive.
            check("cuCtxSetCurrent", unsafe {
                (self.driver.ctx_set)(self.handle)
            })
        }
        /// Sample free and total device memory with this context current.
        pub fn memory_info(&self) -> Result<CudaMemoryInfo, CudaError> {
            self.set_current()?;
            let (mut free, mut total) = (0, 0);
            // SAFETY: Both output pointers refer to writable size_t storage.
            check("cuMemGetInfo_v2", unsafe {
                (self.driver.mem_get_info)(&mut free, &mut total)
            })?;
            Ok(CudaMemoryInfo {
                free_bytes: free as u64,
                total_bytes: total as u64,
            })
        }

        pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
            let epoch = self
                .drain_epoch
                .get()
                .checked_add(1)
                .ok_or(CudaError::InvalidInput("CUDA drain epoch exhausted"))?;
            let result = self.set_current_for_cleanup().and_then(|()| {
                // SAFETY: The context is current and its driver remains alive.
                check("cuCtxSynchronize", unsafe { (self.driver.ctx_sync)() })
            });
            if result.is_ok() {
                self.drain_epoch.set(epoch);
                self.reclaim_retired();
            } else {
                self.stop_submissions();
            }
            result
        }

        fn retire(&self, uses: &mut ResourceUses, allocation: Allocation) {
            if uses.is_complete(self.drain_epoch.get()) && self.set_current_for_cleanup().is_ok() {
                allocation.release(&self.driver);
            } else {
                self.retired
                    .borrow_mut()
                    .push((mem::take(uses), allocation));
            }
        }

        // Called only after a successful wait, with the context current.
        fn reclaim_retired(&self) {
            self.retired.borrow_mut().retain(|(uses, allocation)| {
                if uses.is_complete(self.drain_epoch.get()) {
                    allocation.release(&self.driver);
                    false
                } else {
                    true
                }
            });
        }
    }
    impl Drop for CudaContext {
        fn drop(&mut self) {
            if let Some(mut module) = self.module.take() {
                self.retire(&mut module.uses, Allocation::Module(module.handle));
            }
            if !self.retired.get_mut().is_empty() && self.synchronize().is_err() {
                // The driver may still access retired allocations. Preserve the primary
                // context retain and library as well as the underlying allocations.
                mem::forget(Arc::clone(&self.driver));
                return;
            }
            // SAFETY: this balances the retain; child resources retain this owner.
            unsafe {
                (self.driver.primary_release)(self.device);
            }
        }
    }

    #[derive(Clone)]
    struct CompletionLease {
        progress: Rc<StreamProgress>,
        sequence: u64,
        epoch: u64,
    }

    impl CompletionLease {
        fn is_complete(&self, epoch: u64) -> bool {
            self.epoch != epoch || self.progress.completed.get() >= self.sequence
        }

        fn complete(&self) {
            let completed = &self.progress.completed;
            completed.set(completed.get().max(self.sequence));
        }
    }

    #[derive(Default)]
    struct StreamProgress {
        submitted: Cell<u64>,
        completed: Cell<u64>,
        epoch: Cell<u64>,
    }

    #[derive(Default)]
    struct ResourceUses(RefCell<Vec<CompletionLease>>);

    impl ResourceUses {
        fn is_complete(&self, epoch: u64) -> bool {
            self.0.borrow().iter().all(|lease| lease.is_complete(epoch))
        }

        fn is_complete_or_on_stream(&self, stream: &CudaStream, epoch: u64) -> bool {
            self.0.borrow().iter().all(|lease| {
                lease.is_complete(epoch) || Rc::ptr_eq(&lease.progress, &stream.progress)
            })
        }

        fn track(&self, lease: &CompletionLease) {
            let mut uses = self.0.borrow_mut();
            uses.retain(|previous| {
                !Rc::ptr_eq(&previous.progress, &lease.progress)
                    && !previous.is_complete(lease.epoch)
            });
            uses.push(lease.clone());
        }
    }

    enum Allocation {
        Device(u64),
        Pinned(*mut c_void),
        Module(*mut c_void),
    }

    impl Allocation {
        fn release(&self, driver: &CudaDriver) {
            // SAFETY: The context is current, all uses have completed, and this is
            // the only owner authorized to release the original allocation.
            unsafe {
                match *self {
                    Self::Device(ptr) => (driver.free)(ptr),
                    Self::Pinned(ptr) => (driver.free_host)(ptr),
                    Self::Module(handle) => (driver.module_unload)(handle),
                }
            };
        }
    }

    pub struct CudaStream {
        context: Arc<CudaContext>,
        handle: *mut c_void,
        progress: Rc<StreamProgress>,
    }
    impl CudaStream {
        pub fn create(context: Arc<CudaContext>) -> Result<Self, CudaError> {
            context.set_current()?;
            let mut handle = std::ptr::null_mut();
            // SAFETY: current context and writable output pointer are valid.
            check("cuStreamCreate", unsafe {
                (context.driver.stream_create)(&mut handle, 0)
            })?;
            Ok(Self {
                context,
                handle,
                progress: Rc::default(),
            })
        }

        fn track_submission(
            &self,
            resources: &[&ResourceUses],
        ) -> Result<CompletionLease, CudaError> {
            self.track_resources(resources.iter().copied())
        }

        fn track_resources<'a>(
            &self,
            resources: impl IntoIterator<Item = &'a ResourceUses>,
        ) -> Result<CompletionLease, CudaError> {
            let sequence = self
                .progress
                .submitted
                .get()
                .checked_add(1)
                .ok_or(CudaError::InvalidInput("CUDA stream sequence exhausted"))?;
            let epoch = self.context.drain_epoch.get();
            let lease = CompletionLease {
                progress: Rc::clone(&self.progress),
                sequence,
                epoch,
            };
            self.progress.submitted.set(sequence);
            self.progress.epoch.set(epoch);
            // A CUDA call can report an earlier async error. Register uses before
            // the call, including the operation whose submission returned an error.
            for resource in resources {
                resource.track(&lease);
            }
            Ok(lease)
        }

        fn has_pending_work(&self) -> bool {
            self.progress.epoch.get() == self.context.drain_epoch.get()
                && self.progress.completed.get() < self.progress.submitted.get()
        }

        /// Cleanup may establish completion even after the owner has been quarantined.
        pub fn synchronize(&self) -> Result<(), CudaError> {
            let result = self.context.set_current_for_cleanup().and_then(|()| {
                // SAFETY: The stream belongs to this live, current context.
                check("cuStreamSynchronize", unsafe {
                    (self.context.driver.stream_sync)(self.handle)
                })
            });
            if result.is_ok() {
                self.progress.completed.set(self.progress.submitted.get());
                self.context.reclaim_retired();
            } else {
                let _ = self.context.synchronize();
            }
            result
        }

        /// A successful context fallback can retire leases after a failed stream
        /// wait. It cannot certify the uploaded state for workspace reuse.
        pub(crate) fn drain(&self) -> bool {
            !self.has_pending_work() || self.synchronize().is_ok()
        }
    }
    impl Drop for CudaStream {
        fn drop(&mut self) {
            self.drain();
            if self.context.set_current_for_cleanup().is_ok() {
                // SAFETY: CUDA destroys an unfinished stream asynchronously after its
                // work completes. Its allocations stay in the context's retirement queue.
                unsafe {
                    (self.context.driver.stream_destroy)(self.handle);
                }
            }
        }
    }
    pub struct CudaEvent {
        context: Arc<CudaContext>,
        handle: *mut c_void,
        recorded: RefCell<Option<CompletionLease>>,
    }
    impl CudaEvent {
        pub fn create(context: Arc<CudaContext>) -> Result<Self, CudaError> {
            context.set_current()?;
            let mut handle = std::ptr::null_mut();
            // SAFETY: current context and writable output pointer are valid.
            check("cuEventCreate", unsafe {
                (context.driver.event_create)(&mut handle, 0)
            })?;
            Ok(Self {
                context,
                handle,
                recorded: RefCell::default(),
            })
        }
        pub fn record(&self, stream: &CudaStream) -> Result<(), CudaError> {
            if !Arc::ptr_eq(&self.context, &stream.context) {
                return Err(CudaError::InvalidInput("different CUDA contexts"));
            }
            self.context.set_current()?;
            let lease = stream.track_submission(&[])?;
            self.recorded.replace(None);
            // SAFETY: both handles belong to the current live context.
            check("cuEventRecord", unsafe {
                (self.context.driver.event_record)(self.handle, stream.handle)
            })?;
            self.recorded.replace(Some(lease));
            Ok(())
        }
        /// Scheduling hint only. Leave completion leases to the normal drain path.
        pub(crate) fn ready(&self) -> Result<bool, CudaError> {
            self.context.set_current()?;
            // SAFETY: this live event belongs to the current owner context.
            match unsafe { (self.context.driver.event_query)(self.handle) } {
                600 => Ok(false), // CUDA_ERROR_NOT_READY
                code => check("cuEventQuery", code).map(|()| true),
            }
        }
        pub fn synchronize(&self) -> Result<(), CudaError> {
            let result = self.context.set_current_for_cleanup().and_then(|()| {
                // SAFETY: the event belongs to the current live context.
                check("cuEventSynchronize", unsafe {
                    (self.context.driver.event_sync)(self.handle)
                })
            });
            if result.is_ok() {
                if let Some(lease) = self.recorded.borrow().as_ref() {
                    lease.complete();
                }
                self.context.reclaim_retired();
            } else {
                let _ = self.context.synchronize();
            }
            result
        }
        pub fn elapsed_ms(&self, end: &Self) -> Result<f32, CudaError> {
            if !Arc::ptr_eq(&self.context, &end.context) {
                return Err(CudaError::InvalidInput("different CUDA contexts"));
            }
            self.context.set_current()?;
            let mut result = 0.0;
            // SAFETY: both event handles and the output pointer are valid.
            check("cuEventElapsedTime", unsafe {
                (self.context.driver.event_elapsed)(&mut result, self.handle, end.handle)
            })?;
            Ok(result)
        }
    }
    impl Drop for CudaEvent {
        fn drop(&mut self) {
            if self.context.set_current_for_cleanup().is_ok() {
                // SAFETY: event and context remain live until this call returns.
                unsafe {
                    (self.context.driver.event_destroy)(self.handle);
                }
            }
        }
    }
    fn validate_ptx(ptx: &str) -> Result<(), CudaError> {
        if !ptx
            .bytes()
            .all(|b| b.is_ascii_graphic() || matches!(b, b' ' | b'\n' | b'\r' | b'\t'))
            || !ptx
                .lines()
                .any(|line| line.trim_start().starts_with(".version "))
        {
            return Err(CudaError::InvalidInput("invalid PTX text"));
        }
        Ok(())
    }
    #[cfg(test)]
    mod tests {
        use super::*;

        thread_local! {
            static TEST_DRAIN_CODE: Cell<i32> = const { Cell::new(700) };
            static TEST_CONTEXT_DRAINS: Cell<usize> = const { Cell::new(0) };
            static TEST_FREES: Cell<usize> = const { Cell::new(0) };
            static TEST_MODULE_LOADS: Cell<usize> = const { Cell::new(0) };
            static TEST_MODULE_UNLOADS: Cell<usize> = const { Cell::new(0) };
        }

        const MOCK_LAUNCH_LIMITS: CudaLaunchLimits = CudaLaunchLimits {
            max_threads_per_block: 1024,
            max_block_x: 1024,
            max_grid_x: i32::MAX as u32,
            max_grid_y: 65_535,
            max_shared_bytes: 49_152,
        };

        fn failing_dma_driver() -> Arc<CudaDriver> {
            macro_rules! unused {
                ($($ty:ty),*) => {{
                    unsafe extern "C" fn unused($(_: $ty),*) -> c_int { -1 }
                    unused
                }};
            }
            unsafe extern "C" fn ok_handle(_: *mut c_void) -> c_int {
                0
            }
            unsafe extern "C" fn sync_context() -> c_int {
                TEST_CONTEXT_DRAINS.set(TEST_CONTEXT_DRAINS.get() + 1);
                TEST_DRAIN_CODE.get()
            }
            unsafe extern "C" fn sync_stream(_: *mut c_void) -> c_int {
                TEST_DRAIN_CODE.get()
            }
            unsafe extern "C" fn free_device(_: u64) -> c_int {
                TEST_FREES.set(TEST_FREES.get() + 1);
                0
            }
            unsafe extern "C" fn free_host(ptr: *mut c_void) -> c_int {
                // SAFETY: Mock pinned allocations come from Box::into_raw below.
                unsafe { drop(Box::from_raw(ptr.cast::<u32>())) };
                TEST_FREES.set(TEST_FREES.get() + 1);
                0
            }
            unsafe extern "C" fn upload(
                _: u64,
                _: *const c_void,
                _: usize,
                _: *mut c_void,
            ) -> c_int {
                0
            }
            unsafe extern "C" fn readback(
                _: *mut c_void,
                _: u64,
                _: usize,
                _: *mut c_void,
            ) -> c_int {
                // Model a call that reports an async error after possible submission.
                700
            }
            // SAFETY: A null filename opens the main program as a closable handle.
            let handle = unsafe { dlopen(std::ptr::null(), 1) };
            assert!(!handle.is_null());
            Arc::new(CudaDriver {
                handle,
                init: unused!(u32),
                version: unused!(*mut c_int),
                count: unused!(*mut c_int),
                device: unused!(*mut c_int, c_int),
                name: unused!(*mut c_char, c_int, c_int),
                memory: unused!(*mut usize, c_int),
                attribute: unused!(*mut c_int, c_int, c_int),
                primary_retain: unused!(*mut *mut c_void, c_int),
                primary_release: unused!(c_int),
                ctx_sync: sync_context,
                mem_get_info: unused!(*mut usize, *mut usize),
                ctx_set: ok_handle,
                alloc: unused!(*mut u64, usize),
                free: free_device,
                alloc_host: unused!(*mut *mut c_void, usize),
                free_host,
                htod: unused!(u64, *const c_void, usize),
                dtoh: unused!(*mut c_void, u64, usize),
                htod_async: upload,
                dtoh_async: readback,
                module_load: unused!(
                    *mut *mut c_void,
                    *const c_void,
                    u32,
                    *mut c_int,
                    *mut *mut c_void
                ),
                module_unload: unused!(*mut c_void),
                module_get: unused!(*mut *mut c_void, *mut c_void, *const c_char),
                launch: unused!(
                    *mut c_void,
                    u32,
                    u32,
                    u32,
                    u32,
                    u32,
                    u32,
                    u32,
                    *mut c_void,
                    *mut *mut c_void,
                    *mut *mut c_void
                ),
                stream_create: unused!(*mut *mut c_void, u32),
                stream_sync: sync_stream,
                stream_destroy: ok_handle,
                event_create: unused!(*mut *mut c_void, u32),
                event_record: unused!(*mut c_void, *mut c_void),
                event_sync: unused!(*mut c_void),
                event_query: unused!(*mut c_void),
                event_elapsed: unused!(*mut f32, *mut c_void, *mut c_void),
                event_destroy: unused!(*mut c_void),
            })
        }

        #[test]
        fn sub_sm75_is_rejected_before_context_driver_calls() {
            let driver = failing_dma_driver();
            let info = CudaDeviceInfo {
                ordinal: 0,
                name: "mock device".into(),
                total_memory_bytes: 1 << 30,
                compute_major: 6,
                compute_minor: 1,
                multiprocessor_count: 64,
                driver_version: 12_000,
                warp_size: 32,
                launch_limits: MOCK_LAUNCH_LIMITS,
                launch_profile: Some(crate::coop_dispatch::DeviceLaunchProfile::default()),
            };
            // The mock's device and context retain calls would both return a driver error.
            assert!(matches!(
                CudaContext::create(driver, &info),
                Err(CudaError::UnsupportedDevice(_))
            ));
        }

        fn mock_context(driver: Arc<CudaDriver>) -> Arc<CudaContext> {
            Arc::new(CudaContext {
                driver,
                handle: std::ptr::null_mut(),
                device: 0,
                launch_limits: MOCK_LAUNCH_LIMITS,
                multiprocessor_count: 64,
                submissions_stopped: Cell::new(false),
                drain_epoch: Cell::new(0),
                retired: RefCell::default(),
                module: OnceCell::new(),
                _thread: PhantomData,
            })
        }

        #[test]
        fn opt02_spreads_small_thread_batches_within_device_limits() {
            use crate::GridKernelMapping::{BlockPerPose, ThreadPerPose, WarpPerPose};

            let opt02 = crate::CudaLocalOptimizerVariant::Opt02CautiousLbfgs;
            let shape = |entry, mapping, poses| {
                local_opt_launch_shape(entry, mapping, poses, 64, MOCK_LAUNCH_LIMITS).unwrap()
            };
            assert_eq!(shape(opt02.kernel_name(), ThreadPerPose, 1), (1, 1));
            assert_eq!(shape(opt02.kernel_name(), ThreadPerPose, 8), (8, 1));
            assert_eq!(shape(opt02.kernel_name(), ThreadPerPose, 64), (64, 1));
            assert_eq!(shape(opt02.kernel_name(), ThreadPerPose, 65), (1, 128));
            assert_eq!(shape(opt02.kernel_name(), ThreadPerPose, 129), (2, 128));
            assert_eq!(shape(opt02.kernel_name(), WarpPerPose, 8), (2, 128));
            assert_eq!(shape(opt02.kernel_name(), BlockPerPose, 8), (8, 128));
            for variant in crate::CudaLocalOptimizerVariant::ALL {
                if variant != opt02 {
                    assert_eq!(shape(variant.kernel_name(), ThreadPerPose, 8), (1, 128));
                }
            }

            assert_eq!(
                shape(CudaFunction::POPULATION_SOLVE_ENTRY, ThreadPerPose, 8),
                (1, 128)
            );

            let small_grid = CudaLaunchLimits {
                max_grid_x: 7,
                ..MOCK_LAUNCH_LIMITS
            };
            assert_eq!(
                local_opt_launch_shape(opt02.kernel_name(), ThreadPerPose, 8, 64, small_grid)
                    .unwrap(),
                (1, 128)
            );
            let one_block = CudaLaunchLimits {
                max_grid_x: 1,
                ..MOCK_LAUNCH_LIMITS
            };
            assert!(matches!(
                local_opt_launch_shape(opt02.kernel_name(), ThreadPerPose, 129, 64, one_block),
                Err(CudaError::LaunchLimit(_))
            ));
        }

        fn buffer<T: CudaValue>(context: &Arc<CudaContext>, len: usize) -> CudaBuffer<T> {
            CudaBuffer {
                context: Arc::clone(context),
                ptr: 1,
                len,
                uses: ResourceUses::default(),
                _type: PhantomData,
            }
        }

        fn mock_launch_contexts() -> (Arc<CudaContext>, Arc<CudaContext>, CudaStream) {
            TEST_DRAIN_CODE.set(0);
            let driver = failing_dma_driver();
            let context = mock_context(Arc::clone(&driver));
            let other = mock_context(driver);
            context.module.get_or_init(|| CudaModule {
                handle: std::ptr::null_mut(),
                uses: ResourceUses::default(),
            });
            let stream = CudaStream {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                progress: Rc::default(),
            };
            (context, other, stream)
        }

        #[test]
        fn steric_grid_checks_entry_and_buffer_ownership_before_submission() {
            use crate::CudaScoringProfile::{Vina, Vinardo};
            use crate::GridKernelMapping::ThreadPerPose;

            let (context, other, stream) = mock_launch_contexts();
            let _ = copy_trace::take_activity();
            let grid = buffer(&context, 8);
            let input = |owner, len, ptr| {
                let mut value = buffer(owner, len);
                value.ptr = ptr;
                value
            };
            let repulsion = input(&context, grid.len, 4096);
            let scale = input(&context, 1, 8192);
            let launch = |name: &str, profile, correction| {
                let function = CudaFunction {
                    context: Arc::clone(&context),
                    handle: std::ptr::null_mut(),
                    name: name.to_owned(),
                };
                function.launch_grid(
                    &stream,
                    &grid,
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    1,
                    0,
                    1,
                    profile,
                    ThreadPerPose,
                    correction,
                )
            };
            let legacy = "fd_vina_grid_pose_thread_f32";
            let steric = "fd_vina_steric_grid_pose_thread_f32";
            let valid = Some((&repulsion, &scale));
            let mismatch = Err(CudaError::InvalidInput("grid launch ABI mismatch"));
            assert_eq!(launch(legacy, Vina, valid), mismatch);
            assert_eq!(launch(steric, Vina, None), mismatch);
            let short = input(&context, grid.len - 1, repulsion.ptr);
            let foreign = input(&other, grid.len, repulsion.ptr);
            let bad_scale = input(&context, 2, scale.ptr);
            let foreign_scale = input(&other, 1, scale.ptr);
            for (profile, rep, lambda) in [
                (Vinardo, &repulsion, &scale),
                (Vina, &short, &scale),
                (Vina, &grid, &scale),
                (Vina, &repulsion, &bad_scale),
                (Vina, &foreign, &scale),
                (Vina, &repulsion, &foreign_scale),
            ] {
                assert_eq!(
                    launch(steric, profile, Some((rep, lambda))),
                    Err(CudaError::InvalidInput("invalid steric grid buffers"))
                );
            }
            assert_eq!(stream.progress.submitted.get(), 0);
            assert_eq!(
                launch(steric, Vina, valid),
                Err(CudaError::DriverCallFailed {
                    fn_name: "cuLaunchKernel",
                    code: -1
                })
            );
            assert_eq!(stream.progress.submitted.get(), 1);
            let buffers = [&grid, &repulsion, &scale];
            assert!(buffers
                .iter()
                .all(|b| !b.uses.is_complete(context.drain_epoch.get())));
            stream.synchronize().unwrap();
            assert_eq!(
                copy_trace::take_activity(),
                copy_trace::Activity {
                    stream_syncs: 1,
                    ..Default::default()
                }
            );
            assert!(buffers
                .iter()
                .all(|b| b.uses.is_complete(context.drain_epoch.get())));
        }

        #[test]
        fn population_solve_requires_owned_caps_and_thread_mapping() {
            use crate::GridKernelMapping::{ThreadPerPose, WarpPerPose};

            let (context, other, stream) = mock_launch_contexts();
            let function = |name: &str| CudaFunction {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                name: name.to_owned(),
            };
            let legacy = function("fd_vina_local_opt_bfgs_thread_f32");
            let capped = function(CudaFunction::POPULATION_SOLVE_ENTRY);
            let caps = buffer(&context, 1);
            let empty_caps = buffer(&context, 0);
            let oversized_caps = buffer(&context, 2);
            let foreign_caps = buffer(&other, 1);
            let launch = |function: &CudaFunction, mapping, caps| {
                function.launch_local_opt(
                    &stream,
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 48),
                    &buffer(&context, 98),
                    1,
                    0,
                    0,
                    1,
                    0,
                    mapping,
                    caps,
                    None,
                )
            };
            for (function, mapping, caps) in [
                (&legacy, ThreadPerPose, Some(&caps)),
                (&capped, ThreadPerPose, None),
                (&capped, WarpPerPose, Some(&caps)),
                (&capped, ThreadPerPose, Some(&empty_caps)),
                (&capped, ThreadPerPose, Some(&oversized_caps)),
                (&capped, ThreadPerPose, Some(&foreign_caps)),
            ] {
                assert!(matches!(
                    launch(function, mapping, caps),
                    Err(CudaError::InvalidInput(_))
                ));
            }
            assert_eq!(stream.progress.submitted.get(), 0);

            let mock_launch = Err(CudaError::DriverCallFailed {
                fn_name: "cuLaunchKernel",
                code: -1,
            });
            assert_eq!(launch(&legacy, ThreadPerPose, None), mock_launch);
            assert_eq!(launch(&capped, ThreadPerPose, Some(&caps)), mock_launch);
            assert!(!caps.uses.is_complete(context.drain_epoch.get()));
            stream.synchronize().unwrap();
            assert!(caps.uses.is_complete(context.drain_epoch.get()));
        }

        #[test]
        fn block_incident_is_uploaded_once_and_retries_after_each_failure() {
            use crate::local_opt::reserve_block_incident;
            use crate::FdIntraPairU32;

            thread_local! {
                static FAIL: Cell<&'static str> = const { Cell::new("") };
                static UPLOADED: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
            }
            unsafe extern "C" fn alloc(ptr: *mut u64, _: usize) -> c_int {
                if FAIL.get() == "alloc" {
                    return 2;
                }
                // SAFETY: The caller passes a writable device pointer.
                unsafe { ptr.write(8192) };
                0
            }
            unsafe extern "C" fn upload(_: u64, source: *const c_void, bytes: usize) -> c_int {
                if FAIL.get() == "upload" {
                    return 1;
                }
                // SAFETY: This mock only receives u32 index uploads of `bytes` bytes.
                let words = unsafe { std::slice::from_raw_parts(source.cast::<u32>(), bytes / 4) };
                UPLOADED.set(words.to_vec());
                0
            }
            unsafe extern "C" fn readback(target: *mut c_void, _: u64, bytes: usize) -> c_int {
                let pairs = [0u32, 1, 1, 2];
                if FAIL.get() == "readback" || bytes != std::mem::size_of_val(&pairs) {
                    return 1;
                }
                // SAFETY: The destination holds two pairs, four u32 words.
                unsafe { target.cast::<[u32; 4]>().write(pairs) };
                0
            }

            let mut driver = failing_dma_driver();
            let mock = Arc::get_mut(&mut driver).unwrap();
            mock.alloc = alloc;
            mock.htod = upload;
            mock.dtoh = readback;
            let context = mock_context(driver);
            let pairs: CudaBuffer<FdIntraPairU32> = buffer(&context, 2);
            let mut slot = None;
            let _ = copy_trace::take();
            let _ = copy_trace::take_activity();
            let frees = TEST_FREES.get();

            for (failure, call) in [
                ("readback", "cuMemcpyDtoH_v2"),
                ("alloc", "cuMemAlloc_v2"),
                ("upload", "cuMemcpyHtoD_v2"),
            ] {
                FAIL.set(failure);
                let result = reserve_block_incident(&context, &pairs, 3, 2, &mut slot);
                assert!(
                    matches!(
                        result,
                        Err(CudaError::DriverCallFailed { fn_name, .. }) if fn_name == call
                    ),
                    "{failure}: {result:?}"
                );
                assert!(slot.is_none(), "{failure}");
            }
            // Only the failed upload had an allocation to release.
            assert_eq!(TEST_FREES.get(), frees + 1);

            FAIL.set("");
            let _ = copy_trace::take();
            let _ = copy_trace::take_activity();
            reserve_block_incident(&context, &pairs, 3, 2, &mut slot).unwrap();
            assert_eq!(UPLOADED.take(), [0, 1, 3, 4, 0, 1, 2, 3]);
            let copies = copy_trace::take();
            assert_eq!((copies.sync_dtoh_copies, copies.sync_htod_copies), (1, 1));
            assert_eq!(copy_trace::take_activity().device_allocations, 1);

            reserve_block_incident(&context, &pairs, 3, 2, &mut slot).unwrap();
            assert_eq!(copy_trace::take(), Default::default());
            assert_eq!(copy_trace::take_activity(), Default::default());
            assert_eq!(slot.unwrap().len(), 8);

            // The unwritten placeholder pair of an empty ligand is never read.
            FAIL.set("readback");
            let empty: CudaBuffer<FdIntraPairU32> = buffer(&context, 1);
            let mut slot = None;
            reserve_block_incident(&context, &empty, 3, 0, &mut slot).unwrap();
            assert_eq!(UPLOADED.take(), [0; 4]);
            assert_eq!(copy_trace::take().sync_dtoh_copies, 0);
        }

        #[test]
        fn pinned_byte_staging_aligns_checks_bounds_and_submits_async() {
            static mut BUF: [u8; 64] = [0; 64];
            unsafe extern "C" fn static_alloc_host(ptr: *mut *mut c_void, len: usize) -> c_int {
                assert!(len <= 64);
                *ptr = std::ptr::addr_of_mut!(BUF).cast();
                0
            }
            unsafe extern "C" fn noop_free_host(_: *mut c_void) -> c_int {
                0
            }
            unsafe extern "C" fn htod_async(
                _: u64,
                _: *const c_void,
                _: usize,
                _: *mut c_void,
            ) -> c_int {
                0
            }
            unsafe extern "C" fn stream_sync(_: *mut c_void) -> c_int {
                0
            }
            let mut driver = failing_dma_driver();
            let mock = Arc::get_mut(&mut driver).unwrap();
            mock.alloc_host = static_alloc_host;
            mock.free_host = noop_free_host;
            mock.htod_async = htod_async;
            mock.stream_sync = stream_sync;
            let context = mock_context(driver);
            let stream = CudaStream {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                progress: Rc::default(),
            };
            let other_stream = CudaStream {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                progress: Rc::default(),
            };
            let mut staging = CudaHostPinned::<u8>::alloc_zeroed(Arc::clone(&context), 32).unwrap();
            let (off_u8, len_u8) = staging.stage_slice(0, &[0xAAu8]).unwrap();
            assert_eq!((off_u8, len_u8), (0, 1));
            let (off_u32, len_u32) = staging
                .stage_slice(1, &[0x11223344u32, 0x55667788])
                .unwrap();
            assert_eq!((off_u32, len_u32), (4, 2));
            let dev: CudaBuffer<u32> = buffer(&context, 2);
            let dev_u8: CudaBuffer<u8> = buffer(&context, 1);
            let _ = copy_trace::take();
            dev.copy_from_pinned_bytes_async(&staging, off_u32, 0, &stream)
                .unwrap();
            assert_eq!(copy_trace::take().async_htod_copies, 0);
            assert!(dev
                .copy_from_pinned_bytes_async(&staging, off_u32, 3, &stream)
                .is_err());
            assert!(dev
                .copy_from_pinned_bytes_async(&staging, 28, 2, &stream)
                .is_err());
            dev.copy_from_pinned_bytes_async(&staging, off_u32, len_u32, &stream)
                .unwrap();
            let trace = copy_trace::take();
            assert_eq!((trace.async_htod_copies, trace.async_htod_bytes), (1, 8));
            // Same-stream successive disjoint upload is permitted.
            dev_u8
                .copy_from_pinned_bytes_async(&staging, off_u8, len_u8, &stream)
                .unwrap();
            let trace = copy_trace::take();
            assert_eq!((trace.async_htod_copies, trace.async_htod_bytes), (1, 1));
            // Validation still runs before the cross-stream idle check.
            assert_eq!(
                dev.copy_from_pinned_bytes_async(&staging, off_u32, 3, &other_stream),
                Err(CudaError::InvalidInput("copy exceeds device buffer"))
            );
            // Cross-stream upload is rejected before submission while `stream` is pending.
            assert_eq!(
                dev_u8.copy_from_pinned_bytes_async(&staging, off_u8, len_u8, &other_stream),
                Err(CudaError::InvalidInput(
                    "pinned buffer has pending DMA on another stream",
                ))
            );
            assert_eq!(copy_trace::take().async_htod_copies, 0);
            assert_eq!(other_stream.progress.submitted.get(), 0);
            assert!(staging.stage_slice(0, &[0u8]).is_err());
            stream.synchronize().unwrap();
            assert_eq!(staging.stage_slice(0, &[0xBBu8]).unwrap(), (0, 1));
            // After stream completion, another stream may use `staging`.
            dev_u8
                .copy_from_pinned_bytes_async(&staging, off_u8, len_u8, &other_stream)
                .unwrap();
            let trace = copy_trace::take();
            assert_eq!((trace.async_htod_copies, trace.async_htod_bytes), (1, 1));
            assert_eq!(
                dev.copy_from_pinned_bytes_async(&staging, off_u32, len_u32, &stream),
                Err(CudaError::InvalidInput(
                    "pinned buffer has pending DMA on another stream",
                ))
            );
            // Context drain also clears pending cross-stream leases.
            TEST_DRAIN_CODE.set(0);
            context.synchronize().unwrap();
            dev.copy_from_pinned_bytes_async(&staging, off_u32, len_u32, &stream)
                .unwrap();
            let trace = copy_trace::take();
            assert_eq!((trace.async_htod_copies, trace.async_htod_bytes), (1, 8));
            stream.synchronize().unwrap();
        }

        #[test]
        fn same_stream_pinned_reuse_allows_own_stream_and_rejects_other_stream() {
            static mut BUF: [u32; 4] = [0; 4];
            unsafe extern "C" fn static_alloc_host(ptr: *mut *mut c_void, len: usize) -> c_int {
                assert!(len <= 16);
                *ptr = std::ptr::addr_of_mut!(BUF).cast();
                0
            }
            unsafe extern "C" fn noop_free_host(_: *mut c_void) -> c_int {
                0
            }
            unsafe extern "C" fn htod_async(
                _: u64,
                _: *const c_void,
                _: usize,
                _: *mut c_void,
            ) -> c_int {
                0
            }
            unsafe extern "C" fn dtoh_async(
                _: *mut c_void,
                _: u64,
                _: usize,
                _: *mut c_void,
            ) -> c_int {
                0
            }
            unsafe extern "C" fn stream_sync(_: *mut c_void) -> c_int {
                0
            }
            let mut driver = failing_dma_driver();
            let mock = Arc::get_mut(&mut driver).unwrap();
            mock.alloc_host = static_alloc_host;
            mock.free_host = noop_free_host;
            mock.htod_async = htod_async;
            mock.dtoh_async = dtoh_async;
            mock.stream_sync = stream_sync;
            let context = mock_context(driver);
            let s1 = CudaStream {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                progress: Rc::default(),
            };
            let s2 = CudaStream {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                progress: Rc::default(),
            };
            let dev: CudaBuffer<u32> = buffer(&context, 2);
            let mut pinned = CudaHostPinned::<u32>::alloc_zeroed(Arc::clone(&context), 2).unwrap();
            let _ = copy_trace::take();
            dev.copy_from_pinned_async(&pinned, 2, &s1).unwrap();
            assert!(pinned.as_slice().is_err());
            let mut best: CudaBuffer<u32> = buffer(&context, 2);
            best.ptr = 2;
            assert!(best.copy_from_pinned_async(&pinned, 2, &s1).is_err());
            assert!(best
                .copy_from_pinned_same_stream_async(&pinned, 2, &s2)
                .is_err());
            assert!(best
                .copy_from_pinned_same_stream_async(&pinned, 3, &s1)
                .is_err());
            best.copy_from_pinned_same_stream_async(&pinned, 2, &s1)
                .unwrap();
            assert!(pinned.as_mut_slice().is_err());
            best.copy_from_pinned_same_stream_async(&pinned, 0, &s2)
                .unwrap();
            let trace = copy_trace::take();
            assert_eq!(trace.async_htod_copies, 2);
            assert_eq!(trace.async_htod_bytes, 16);
            assert_eq!(s1.progress.submitted.get(), 2);
            assert_eq!(s2.progress.submitted.get(), 0);
            // Completing only the first copy must not release its shared source.
            s1.progress.completed.set(1);
            assert!(dev.uses.is_complete(context.drain_epoch.get()));
            assert!(!best.uses.is_complete(context.drain_epoch.get()));
            assert!(pinned.as_mut_slice().is_err());
            assert!(dev.copy_to_pinned_async(&mut pinned, 2, &s1).is_err());
            assert!(dev
                .copy_to_pinned_same_stream_async(&mut pinned, 2, &s2)
                .is_err());
            dev.copy_to_pinned_same_stream_async(&mut pinned, 2, &s1)
                .unwrap();
            assert!(pinned.as_slice().is_err());
            s1.synchronize().unwrap();
            assert_eq!(pinned.as_slice().unwrap().len(), 2);
        }

        #[test]
        fn block_local_opt_requires_exact_entry_mapping_and_incident_pairs() {
            use crate::GridKernelMapping::{BlockPerPose, ThreadPerPose, WarpPerPose};

            // 3 atoms and 2 pairs: 4 offsets and 4 entries.
            const LEN: usize = 8;
            const INCIDENT_PTR: u64 = 4096;

            unsafe extern "C" fn check_args(
                _: *mut c_void,
                _: u32,
                _: u32,
                _: u32,
                block_x: u32,
                _: u32,
                _: u32,
                _: u32,
                _: *mut c_void,
                args: *mut *mut c_void,
                _: *mut *mut c_void,
            ) -> c_int {
                // SAFETY: This mock is only reached by block launches, which pass
                // 23 shared arguments and the appended CSR.
                let args = unsafe { std::slice::from_raw_parts(args, 24) };
                // SAFETY: Arguments 19..23 are the four u32 dimensions.
                let dims = [19, 20, 21, 22].map(|i| unsafe { args[i].cast::<u32>().read() });
                // SAFETY: The trailing argument is a u64 device address.
                let trailing = unsafe { args[23].cast::<u64>().read() };
                if block_x != 128 || dims != [3, 0, 2, 1] || trailing != INCIDENT_PTR {
                    return -2;
                }
                0
            }

            TEST_DRAIN_CODE.set(0);
            let mut driver = failing_dma_driver();
            Arc::get_mut(&mut driver).unwrap().launch = check_args;
            let context = mock_context(Arc::clone(&driver));
            let other = mock_context(driver);
            context.module.get_or_init(|| CudaModule {
                handle: std::ptr::null_mut(),
                uses: ResourceUses::default(),
            });
            let stream = CudaStream {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                progress: Rc::default(),
            };
            let incident = |owner, len| {
                let mut value: CudaBuffer<u32> = buffer(owner, len);
                value.ptr = INCIDENT_PTR;
                value
            };
            let valid = incident(&context, LEN);
            let short = incident(&context, LEN - 1);
            let long = incident(&context, LEN + 1);
            let foreign = incident(&other, LEN);
            let launch = |name: &str, mapping, caps, incident| {
                let function = CudaFunction {
                    context: Arc::clone(&context),
                    handle: std::ptr::null_mut(),
                    name: name.to_owned(),
                };
                function.launch_local_opt(
                    &stream,
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 3),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 2),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 1),
                    &buffer(&context, 3),
                    &buffer(&context, 3),
                    &buffer(&context, 48),
                    &buffer(&context, 98),
                    3,
                    0,
                    2,
                    1,
                    0,
                    mapping,
                    caps,
                    incident,
                )
            };
            let bfgs = CudaFunction::BLOCK_BFGS_ENTRY;
            let lbfgs = CudaFunction::BLOCK_LBFGS_ENTRY;
            let thread = "fd_vina_local_opt_bfgs_thread_f32";
            let warp = "fd_vina_local_opt_lbfgs_warp_f32";
            for (name, mapping, incident) in [
                (bfgs, BlockPerPose, None),
                (lbfgs, BlockPerPose, None),
                (bfgs, ThreadPerPose, Some(&valid)),
                (lbfgs, WarpPerPose, Some(&valid)),
                (bfgs, ThreadPerPose, None),
                (thread, ThreadPerPose, Some(&valid)),
                (thread, BlockPerPose, Some(&valid)),
                (thread, BlockPerPose, None),
                (warp, WarpPerPose, Some(&valid)),
                (
                    CudaFunction::POPULATION_SOLVE_ENTRY,
                    ThreadPerPose,
                    Some(&valid),
                ),
                (bfgs, BlockPerPose, Some(&short)),
                (bfgs, BlockPerPose, Some(&long)),
                (lbfgs, BlockPerPose, Some(&foreign)),
            ] {
                assert!(
                    matches!(
                        launch(name, mapping, None, incident),
                        Err(CudaError::InvalidInput(_))
                    ),
                    "{name} {mapping:?}"
                );
            }
            // Caps stay exclusive to the thread population entry.
            let caps: CudaBuffer<u32> = buffer(&context, 1);
            assert!(matches!(
                launch(bfgs, BlockPerPose, Some(&caps), Some(&valid)),
                Err(CudaError::InvalidInput(_))
            ));
            assert_eq!(stream.progress.submitted.get(), 0);
            assert!(valid.uses.is_complete(context.drain_epoch.get()));

            for name in [bfgs, lbfgs] {
                assert_eq!(launch(name, BlockPerPose, None, Some(&valid)), Ok(()));
                assert!(!valid.uses.is_complete(context.drain_epoch.get()));
                stream.synchronize().unwrap();
                assert!(valid.uses.is_complete(context.drain_epoch.get()));
            }
        }

        #[test]
        fn csa_bank_launch_checks_spans_and_submits_the_typed_abi() {
            use crate::population::resident_abi::CsaBankPoseBuffers;

            unsafe extern "C" fn check_args(
                _: *mut c_void,
                grid_x: u32,
                grid_y: u32,
                grid_z: u32,
                block_x: u32,
                block_y: u32,
                block_z: u32,
                shared: u32,
                _: *mut c_void,
                args: *mut *mut c_void,
                _: *mut *mut c_void,
            ) -> c_int {
                if [grid_x, grid_y, grid_z, block_x, block_y, block_z, shared]
                    != [1, 1, 1, 1, 1, 1, 0]
                {
                    return -1;
                }
                // SAFETY: This mock receives the bank launch's 24-entry argument array.
                let args = unsafe { std::slice::from_raw_parts(args, 24) };
                for (i, arg) in args[..19].iter().enumerate() {
                    // SAFETY: Device addresses in the driver ABI are u64.
                    if unsafe { arg.cast::<u64>().read() } != 4096 * (i as u64 + 1) {
                        return -2;
                    }
                }
                for (arg, expected) in args[19..23].iter().zip([2u32, 3, 7, 3]) {
                    // SAFETY: The four dimensions in the bank ABI are u32.
                    if unsafe { arg.cast::<u32>().read() } != expected {
                        return -3;
                    }
                }
                // SAFETY: The final bank ABI argument is the f64 cutoff.
                if unsafe { args[23].cast::<f64>().read() } != 1.5 {
                    return -4;
                }
                0
            }

            TEST_DRAIN_CODE.set(0);
            let mut driver = failing_dma_driver();
            Arc::get_mut(&mut driver).unwrap().launch = check_args;
            let context = mock_context(Arc::clone(&driver));
            let other = mock_context(driver);
            context.module.get_or_init(|| CudaModule {
                handle: std::ptr::null_mut(),
                uses: ResourceUses::default(),
            });
            let stream = CudaStream {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                progress: Rc::default(),
            };
            let mut function = CudaFunction {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                name: CudaFunction::CSA_BANK_UPDATE_ENTRY.to_owned(),
            };
            let mut address = 0;
            macro_rules! buffer {
                ($len:expr) => {{
                    address += 4096;
                    CudaBuffer {
                        context: Arc::clone(&context),
                        ptr: address,
                        len: $len,
                        uses: ResourceUses::default(),
                        _type: PhantomData,
                    }
                }};
            }
            let mut buffers = CsaBankUpdateBuffers {
                round: CsaBankPoseBuffers {
                    trans: &buffer!(2),
                    quat: &buffer!(2),
                    torsions: &buffer!(6),
                    summary: &buffer!(2),
                    rank: &buffer!(2),
                    violation: &buffer!(2),
                },
                dispositions: &buffer!(2),
                accepted: &buffer!(1),
                resident: CsaBankPoseBuffers {
                    trans: &buffer!(4),
                    quat: &buffer!(4),
                    torsions: &buffer!(12),
                    summary: &buffer!(4),
                    rank: &buffer!(4),
                    violation: &buffer!(4),
                },
                xyz: &buffer!(105),
                used: &buffer!(3),
                distances: &buffer!(3),
                state: &buffer!(1),
                receipt: &buffer!(1),
            };
            let plan = CsaBankUpdatePlan {
                round_rows: 2,
                capacity: 3,
                heavy_atoms: 7,
                torsions: 3,
                cutoff: 1.5,
            };
            for plan in [
                CsaBankUpdatePlan {
                    round_rows: 3,
                    ..plan
                },
                CsaBankUpdatePlan {
                    capacity: u32::MAX,
                    ..plan
                },
                CsaBankUpdatePlan {
                    heavy_atoms: u32::MAX,
                    ..plan
                },
                CsaBankUpdatePlan {
                    heavy_atoms: u32::MAX / 3,
                    ..plan
                },
                CsaBankUpdatePlan {
                    torsions: u32::MAX,
                    ..plan
                },
                CsaBankUpdatePlan {
                    cutoff: f64::NAN,
                    ..plan
                },
            ] {
                assert!(function
                    .launch_csa_bank_update(&stream, &buffers, plan)
                    .is_err());
            }

            let distances = buffers.distances;
            buffers.distances = buffers.xyz;
            assert!(function
                .launch_csa_bank_update(&stream, &buffers, plan)
                .is_err());
            buffers.distances = distances;

            let xyz = buffers.xyz;
            let overflowing_xyz = CudaBuffer {
                context: Arc::clone(&context),
                ptr: u64::MAX - 7,
                len: xyz.len(),
                uses: ResourceUses::default(),
                _type: PhantomData,
            };
            buffers.xyz = &overflowing_xyz;
            assert!(function
                .launch_csa_bank_update(&stream, &buffers, plan)
                .is_err());
            buffers.xyz = xyz;

            let used = buffers.used;
            let foreign_used = CudaBuffer {
                context: other,
                ptr: 1 << 20,
                len: 3,
                uses: ResourceUses::default(),
                _type: PhantomData,
            };
            buffers.used = &foreign_used;
            assert!(function
                .launch_csa_bank_update(&stream, &buffers, plan)
                .is_err());
            buffers.used = used;

            let bank_entry = mem::replace(&mut function.name, "fd_population_diversity_f64".into());
            assert!(function
                .launch_csa_bank_update(&stream, &buffers, plan)
                .is_err());
            function.name = bank_entry;
            assert_eq!(stream.progress.submitted.get(), 0);

            function
                .launch_csa_bank_update(&stream, &buffers, plan)
                .unwrap();
            let epoch = context.drain_epoch.get();
            for uses in [
                function.module_uses(),
                &buffers.round.rank.uses,
                &buffers.xyz.uses,
                &buffers.receipt.uses,
            ] {
                assert!(!uses.is_complete(epoch));
            }
            stream.synchronize().unwrap();
            assert!(buffers.receipt.uses.is_complete(epoch));
        }

        #[test]
        fn csa_prepare_accepted_launch_uses_the_checked_xyz_suffix() {
            use crate::population::resident_abi::CsaBankPoseBuffers;

            const PROPOSAL_INDEX: u64 = 0x0102_0304_0506_0708;
            unsafe extern "C" fn check_args(
                _: *mut c_void,
                grid_x: u32,
                grid_y: u32,
                grid_z: u32,
                block_x: u32,
                block_y: u32,
                block_z: u32,
                shared: u32,
                _: *mut c_void,
                args: *mut *mut c_void,
                _: *mut *mut c_void,
            ) -> c_int {
                if [grid_x, grid_y, grid_z, block_x, block_y, block_z, shared]
                    != [1, 1, 1, 1, 1, 1, 0]
                {
                    return -1;
                }
                // SAFETY: The accepted-pose launch passes a 26-entry argument array.
                let args = unsafe { std::slice::from_raw_parts(args, 26) };
                for (i, arg) in args[..20].iter().enumerate() {
                    let base = 4096 * (i as u64 + 1);
                    let expected = if i == 14 { base + 3 * 5 * 3 * 8 } else { base };
                    // SAFETY: The first twenty parameters are u64 device pointers.
                    if unsafe { arg.cast::<u64>().read() } != expected {
                        return -2;
                    }
                }
                for (arg, expected) in args[20..25].iter().zip([7u32, 2, 5, 5, 2]) {
                    // SAFETY: The five dimensions are u32.
                    if unsafe { arg.cast::<u32>().read() } != expected {
                        return -3;
                    }
                }
                // SAFETY: The last argument is the u64 proposal index.
                if unsafe { args[25].cast::<u64>().read() } != PROPOSAL_INDEX {
                    return -4;
                }
                0
            }

            TEST_DRAIN_CODE.set(0);
            let mut driver = failing_dma_driver();
            Arc::get_mut(&mut driver).unwrap().launch = check_args;
            let context = mock_context(Arc::clone(&driver));
            let other = mock_context(driver);
            context.module.get_or_init(|| CudaModule {
                handle: std::ptr::null_mut(),
                uses: ResourceUses::default(),
            });
            let stream = CudaStream {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                progress: Rc::default(),
            };
            let mut function = CudaFunction {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                name: CudaFunction::CSA_PREPARE_ACCEPTED_ENTRY.to_owned(),
            };
            macro_rules! buffer {
                ($index:expr, $len:expr) => {
                    CudaBuffer {
                        context: Arc::clone(&context),
                        ptr: 4096 * ($index + 1),
                        len: $len,
                        uses: ResourceUses::default(),
                        _type: PhantomData,
                    }
                };
            }
            let mut buffers = CsaAcceptedBuffers {
                atoms: &buffer!(0, 7),
                joints: &buffer!(1, 2),
                moving_atoms: &buffer!(2, 5),
                heavy_indices: &buffer!(3, 5),
                pivot: &buffer!(4, 1),
                search_box: &buffer!(5, 1),
                evaluation_caps: &buffer!(6, 2),
                chain_ids: &buffer!(7, 2),
                settled: &buffer!(8, 1),
                round: CsaBankPoseBuffers {
                    trans: &buffer!(9, 2),
                    quat: &buffer!(10, 2),
                    torsions: &buffer!(11, 4),
                    summary: &buffer!(12, 2),
                    rank: &buffer!(15, 2),
                    violation: &buffer!(16, 2),
                },
                coords: &buffer!(13, 7),
                xyz: &buffer!(14, 75),
                dispositions: &buffer!(17, 2),
                next_candidate_id: &buffer!(18, 1),
                receipt: &buffer!(19, 1),
            };
            let plan = CsaAcceptedPlan {
                num_atoms: 7,
                num_torsions: 2,
                num_moving_atoms: 5,
                num_heavy_atoms: 5,
                round_rows: 2,
                proposal_index: PROPOSAL_INDEX,
                bank_capacity: 3,
            };
            for plan in [
                CsaAcceptedPlan {
                    num_heavy_atoms: 8,
                    ..plan
                },
                CsaAcceptedPlan {
                    round_rows: 3,
                    ..plan
                },
                CsaAcceptedPlan {
                    bank_capacity: u32::MAX,
                    ..plan
                },
            ] {
                assert!(function
                    .launch_csa_prepare_accepted(&stream, &buffers, plan)
                    .is_err());
            }
            let xyz = buffers.xyz;
            let short_xyz = buffer!(20, 74);
            buffers.xyz = &short_xyz;
            assert!(function
                .launch_csa_prepare_accepted(&stream, &buffers, plan)
                .is_err());
            buffers.xyz = xyz;

            let violation = buffers.round.violation;
            let overlapping_violation = CudaBuffer {
                context: Arc::clone(&context),
                ptr: xyz.ptr + 3 * 5 * 3 * 8,
                len: 2,
                uses: ResourceUses::default(),
                _type: PhantomData,
            };
            buffers.round.violation = &overlapping_violation;
            assert_eq!(
                function.launch_csa_prepare_accepted(&stream, &buffers, plan),
                Err(CudaError::InvalidInput("overlapping CSA launch spans"))
            );
            buffers.round.violation = violation;

            let dispositions = buffers.dispositions;
            buffers.dispositions = buffers.evaluation_caps;
            assert_eq!(
                function.launch_csa_prepare_accepted(&stream, &buffers, plan),
                Err(CudaError::InvalidInput("overlapping CSA launch spans"))
            );
            buffers.dispositions = dispositions;

            let caps = buffers.evaluation_caps;
            let foreign_caps = CudaBuffer {
                context: other,
                ptr: 1 << 20,
                len: 2,
                uses: ResourceUses::default(),
                _type: PhantomData,
            };
            buffers.evaluation_caps = &foreign_caps;
            assert_eq!(
                function.launch_csa_prepare_accepted(&stream, &buffers, plan),
                Err(CudaError::InvalidInput("different CSA launch contexts"))
            );
            buffers.evaluation_caps = caps;

            let entry = mem::replace(
                &mut function.name,
                CudaFunction::CSA_BANK_UPDATE_ENTRY.into(),
            );
            assert!(function
                .launch_csa_prepare_accepted(&stream, &buffers, plan)
                .is_err());
            function.name = entry;
            assert_eq!(stream.progress.submitted.get(), 0);

            function
                .launch_csa_prepare_accepted(&stream, &buffers, plan)
                .unwrap();
            let epoch = context.drain_epoch.get();
            for uses in [function.module_uses(), &xyz.uses, &buffers.receipt.uses] {
                assert!(!uses.is_complete(epoch));
            }
            stream.synchronize().unwrap();
            assert!(xyz.uses.is_complete(epoch));
        }

        #[test]
        fn csa_prepare_and_settle_submit_the_device_abi_and_lease_storage() {
            use crate::population::resident_abi::CsaBankPoseBuffers;

            const ROUND: u64 = 0x0102_0304_0506_0708;
            const TASK: u64 = 0x0102_0304_0506_0709;
            const ATTEMPT: u64 = 0x0102_0304_0506_0710;
            unsafe extern "C" fn check_args(
                handle: *mut c_void,
                grid_x: u32,
                grid_y: u32,
                grid_z: u32,
                block_x: u32,
                block_y: u32,
                block_z: u32,
                shared: u32,
                _: *mut c_void,
                args: *mut *mut c_void,
                _: *mut *mut c_void,
            ) -> c_int {
                if [grid_x, grid_y, grid_z, block_x, block_y, block_z, shared]
                    != [1, 1, 1, 1, 1, 1, 0]
                {
                    return -1;
                }
                // SAFETY: The mock handle distinguishes the two launches. Each
                // launch supplies the checked pointer and scalar parameter array.
                unsafe {
                    if handle.is_null() {
                        let args = std::slice::from_raw_parts(args, 25);
                        for (i, arg) in args[..21].iter().enumerate() {
                            if arg.cast::<u64>().read() != 4096 * (i as u64 + 1) {
                                return -2;
                            }
                        }
                        for (arg, expected) in args[21..24].iter().zip([5u32, 3, 2]) {
                            if arg.cast::<u32>().read() != expected {
                                return -3;
                            }
                        }
                        if args[24].cast::<u64>().read() != ROUND {
                            return -4;
                        }
                    } else {
                        let args = std::slice::from_raw_parts(args, 9);
                        for (arg, index) in args[..6].iter().zip([8u64, 9, 21, 18, 20, 12]) {
                            if arg.cast::<u64>().read() != 4096 * index {
                                return -5;
                            }
                        }
                        if args[6].cast::<u32>().read() != 5
                            || args[7].cast::<u64>().read() != TASK
                            || args[8].cast::<u64>().read() != ATTEMPT
                        {
                            return -6;
                        }
                    }
                }
                0
            }

            TEST_DRAIN_CODE.set(0);
            let mut driver = failing_dma_driver();
            Arc::get_mut(&mut driver).unwrap().launch = check_args;
            let context = mock_context(driver);
            context.module.get_or_init(|| CudaModule {
                handle: std::ptr::null_mut(),
                uses: ResourceUses::default(),
            });
            let stream = CudaStream {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                progress: Rc::default(),
            };
            let prepare = CudaFunction {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                name: CudaFunction::CSA_PREPARE_ROUND_ENTRY.to_owned(),
            };
            let settle = CudaFunction {
                context: Arc::clone(&context),
                handle: std::ptr::dangling_mut::<u8>().cast(),
                name: CudaFunction::CSA_SETTLE_OPT00_ENTRY.to_owned(),
            };
            macro_rules! buffer {
                ($index:expr, $len:expr) => {
                    CudaBuffer {
                        context: Arc::clone(&context),
                        ptr: 4096 * ($index + 1),
                        len: $len,
                        uses: ResourceUses::default(),
                        _type: PhantomData,
                    }
                };
            }
            let mut buffers = CsaPrepareBuffers {
                resident: CsaBankPoseBuffers {
                    trans: &buffer!(0, 4),
                    quat: &buffer!(1, 4),
                    torsions: &buffer!(2, 8),
                    rank: &buffer!(3, 4),
                    summary: &buffer!(21, 4),
                    violation: &buffer!(22, 4),
                },
                used: &buffer!(4, 3),
                state: &buffer!(5, 1),
                config: &buffer!(6, 1),
                work_storage: &buffer!(7, 9),
                slots_storage: &buffer!(8, 30),
                kinds_storage: &buffer!(9, 5),
                parents: &buffer!(10, 3),
                settled: &buffer!(11, 1),
                accepted: &buffer!(12, 1),
                bank_update: &buffer!(13, 1),
                in_trans: &buffer!(14, 5),
                in_quat: &buffer!(15, 5),
                in_torsions: &buffer!(16, 10),
                evaluation_caps: &buffer!(17, 5),
                chain_ids: &buffer!(18, 5),
                solver_summary: &buffer!(19, 5),
                receipt: &buffer!(20, 1),
            };
            let prep_plan = CsaPreparePlan {
                round_rows: 5,
                capacity: 3,
                torsions: 2,
                round: ROUND,
            };
            let parents = buffers.parents;
            let short_parents = buffer!(23, 2);
            buffers.parents = &short_parents;
            assert!(prepare
                .launch_csa_prepare_round(&stream, &buffers, prep_plan)
                .is_err());
            buffers.parents = parents;
            let used = buffers.used;
            buffers.used = buffers.kinds_storage;
            assert_eq!(
                prepare.launch_csa_prepare_round(&stream, &buffers, prep_plan),
                Err(CudaError::InvalidInput("overlapping CSA launch spans"))
            );
            buffers.used = used;

            let mut settle_buffers = CsaSettleBuffers {
                work_storage: buffers.work_storage,
                slots_storage: buffers.slots_storage,
                prepared: buffers.receipt,
                evaluation_caps: buffers.evaluation_caps,
                summaries: buffers.solver_summary,
                receipt: buffers.settled,
            };
            let settle_plan = CsaSettlePlan {
                round_rows: 5,
                task_id: TASK,
                attempt_id: ATTEMPT,
            };
            let invalid_receipts = buffer!(23, 2);
            settle_buffers.prepared = &invalid_receipts;
            assert!(settle
                .launch_csa_settle_opt00(&stream, &settle_buffers, settle_plan)
                .is_err());
            settle_buffers.prepared = buffers.receipt;
            assert!(settle
                .launch_csa_settle_opt00(
                    &stream,
                    &settle_buffers,
                    CsaSettlePlan {
                        round_rows: u32::MAX,
                        ..settle_plan
                    },
                )
                .is_err());
            assert_eq!(stream.progress.submitted.get(), 0);
            prepare
                .launch_csa_prepare_round(&stream, &buffers, prep_plan)
                .unwrap();
            settle
                .launch_csa_settle_opt00(&stream, &settle_buffers, settle_plan)
                .unwrap();
            let epoch = context.drain_epoch.get();
            assert!(!buffers.work_storage.uses.is_complete(epoch));
            assert!(!buffers.settled.uses.is_complete(epoch));
            stream.synchronize().unwrap();
            assert!(buffers.work_storage.uses.is_complete(epoch));
            assert!(buffers.settled.uses.is_complete(epoch));
        }

        #[test]
        fn bundled_module_loads_once_per_owner_and_retires_after_completion() {
            unsafe extern "C" fn load_module(
                out: *mut *mut c_void,
                _: *const c_void,
                _: u32,
                _: *mut c_int,
                _: *mut *mut c_void,
            ) -> c_int {
                let previous = TEST_MODULE_LOADS.get();
                TEST_MODULE_LOADS.set(previous + 1);
                if previous == 0 {
                    return 218;
                }
                // SAFETY: The mock call receives a writable output pointer.
                unsafe { *out = std::ptr::dangling_mut::<u8>().cast() };
                0
            }
            unsafe extern "C" fn get_function(
                out: *mut *mut c_void,
                _: *mut c_void,
                _: *const c_char,
            ) -> c_int {
                // SAFETY: The mock call receives a writable output pointer.
                unsafe { *out = std::ptr::dangling_mut::<u8>().cast() };
                0
            }
            unsafe extern "C" fn unload_module(_: *mut c_void) -> c_int {
                TEST_MODULE_UNLOADS.set(TEST_MODULE_UNLOADS.get() + 1);
                0
            }
            TEST_MODULE_LOADS.set(0);
            TEST_MODULE_UNLOADS.set(0);
            TEST_CONTEXT_DRAINS.set(0);
            TEST_DRAIN_CODE.set(0);
            let mut driver = failing_dma_driver();
            let mock = Arc::get_mut(&mut driver).unwrap();
            mock.module_load = load_module;
            mock.module_get = get_function;
            mock.module_unload = unload_module;
            let first = mock_context(Arc::clone(&driver));
            let second = mock_context(driver);
            let owner = Arc::downgrade(&first);
            assert_eq!(TEST_MODULE_LOADS.get(), 0);

            let pair_entry = "fd_vina_pair_batch_f32";
            assert!(matches!(
                first.function(pair_entry),
                Err(CudaError::DriverCallFailed {
                    fn_name: "cuModuleLoadDataEx",
                    code: 218
                })
            ));
            assert!(!first.module_is_loaded());
            let pair = first.function(pair_entry).unwrap();
            let grid = first.function("fd_vina_build_grid_checked_f32").unwrap();
            assert_eq!(TEST_MODULE_LOADS.get(), 2);
            let other = second.function(pair_entry).unwrap();
            assert_eq!(TEST_MODULE_LOADS.get(), 3);

            drop(first);
            drop(pair);
            assert_eq!(TEST_MODULE_UNLOADS.get(), 0);
            grid.module_uses().track(&CompletionLease {
                progress: Rc::default(),
                sequence: 1,
                epoch: 0,
            });
            drop(grid);
            assert!(owner.upgrade().is_none());
            assert_eq!(TEST_CONTEXT_DRAINS.get(), 1);
            assert_eq!(TEST_MODULE_UNLOADS.get(), 1);

            drop(other);
            assert_eq!(TEST_MODULE_UNLOADS.get(), 1);
            drop(second);
            assert_eq!(TEST_MODULE_UNLOADS.get(), 2);
        }

        #[test]
        fn recovery_wait_preserves_stream_error_after_successful_context_drain() {
            unsafe extern "C" fn failed_wait(_: *mut c_void) -> c_int {
                700
            }
            TEST_DRAIN_CODE.set(0);
            let mut driver = failing_dma_driver();
            Arc::get_mut(&mut driver).unwrap().stream_sync = failed_wait;
            let stream = CudaStream {
                context: mock_context(driver),
                handle: std::ptr::null_mut(),
                progress: Rc::default(),
            };
            stream.track_resources([]).unwrap();
            assert!(stream.has_pending_work());
            assert!(!stream.drain());
            assert!(!stream.has_pending_work());
            stream.context.ensure_submissions().unwrap();
            assert!(stream.drain());
        }

        #[test]
        fn failed_dma_wait_quarantines_the_owner_and_retires_allocations() {
            TEST_DRAIN_CODE.set(700);
            TEST_FREES.set(0);
            let context = mock_context(failing_dma_driver());
            assert_eq!(
                context.memory_info(),
                Err(CudaError::DriverCallFailed {
                    fn_name: "cuMemGetInfo_v2",
                    code: -1,
                })
            );
            let stream = CudaStream {
                context: Arc::clone(&context),
                handle: std::ptr::null_mut(),
                progress: Rc::default(),
            };
            let pinned = || CudaHostPinned {
                context: Arc::clone(&context),
                ptr: Box::into_raw(Box::new(0u32)),
                len: 1,
                uses: ResourceUses::default(),
                _type: PhantomData,
            };
            let source = pinned();
            let mut dest = pinned();
            let device = CudaBuffer {
                context: Arc::clone(&context),
                ptr: 1,
                len: 1,
                uses: ResourceUses::default(),
                _type: PhantomData,
            };
            device.copy_from_pinned_async(&source, 1, &stream).unwrap();
            assert!(device.copy_to_pinned_async(&mut dest, 1, &stream).is_err());
            drop(source);
            assert!(stream.synchronize().is_err());
            let stopped = context.ensure_submissions().unwrap_err();
            assert_eq!(dest.as_slice(), Err(stopped.clone()));
            assert_eq!(device.copy_to_slice(&mut [0]), Err(stopped.clone()));
            assert_eq!(
                device.copy_to_pinned_async(&mut dest, 1, &stream),
                Err(stopped)
            );
            drop(dest);
            drop(device);
            drop(stream);
            assert_eq!(TEST_FREES.get(), 0);
            assert_eq!(context.retired.borrow().len(), 3);

            TEST_DRAIN_CODE.set(0);
            context.synchronize().unwrap();
            assert_eq!(TEST_FREES.get(), 3);
            assert!(context.retired.borrow().is_empty());
            assert!(context.ensure_submissions().is_err());
        }

        #[test]
        fn completion_leases_require_the_right_stream_prefix_or_context_drain() {
            let first = Rc::<StreamProgress>::default();
            let second = Rc::<StreamProgress>::default();
            let lease = |progress: &Rc<StreamProgress>, sequence| CompletionLease {
                progress: Rc::clone(progress),
                sequence,
                epoch: 0,
            };
            let upload = lease(&first, 1);
            let readback = lease(&first, 2);
            let other_stream = lease(&second, 1);
            let staging = ResourceUses::default();
            let device = ResourceUses::default();
            staging.track(&upload);
            device.track(&upload);
            device.track(&readback);
            device.track(&other_stream);
            upload.complete();
            assert!(staging.is_complete(0));
            assert!(!device.is_complete(0));
            readback.complete();
            assert!(!device.is_complete(0));
            // Losing the completion handle cannot turn a failed wait into a proof.
            drop(other_stream);
            assert!(!device.is_complete(0));
            // A successful context drain also proves completion across streams.
            assert!(device.is_complete(1));
        }

        #[test]
        #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
        fn live_ws06_pinned_dma_leases_both_sides_until_their_waits() {
            let session = crate::CudaSession::new(0).unwrap();
            let context = &session.context;
            let stream = CudaStream::create(Arc::clone(context)).unwrap();
            let upload_done = CudaEvent::create(Arc::clone(context)).unwrap();
            let device = CudaBuffer::<u32>::alloc(Arc::clone(context), 2).unwrap();
            let mut source = CudaHostPinned::alloc_zeroed(Arc::clone(context), 2).unwrap();
            let mut dest = CudaHostPinned::alloc_zeroed(Arc::clone(context), 2).unwrap();
            source.as_mut_slice().unwrap().copy_from_slice(&[1, 7]);
            device.copy_from_pinned_async(&source, 2, &stream).unwrap();
            upload_done.record(&stream).unwrap();
            device.copy_to_pinned_async(&mut dest, 2, &stream).unwrap();
            assert!(source.as_mut_slice().is_err());
            assert!(dest.as_slice().is_err());

            drop(source);
            drop(device);
            assert_eq!(context.retired.borrow().len(), 2);
            upload_done.synchronize().unwrap();
            assert_eq!(context.retired.borrow().len(), 1);
            assert!(dest.as_slice().is_err());
            drop(upload_done);
            // The stream owner can drain and release both sides without an event handle.
            drop(stream);
            assert!(context.retired.borrow().is_empty());
            assert_eq!(dest.as_slice().unwrap(), &[1, 7]);
        }

        #[test]
        #[ignore = "requires live NVIDIA GPU and libcuda.so.1"]
        #[allow(clippy::arc_with_non_send_sync)]
        fn overlapping_contexts_survive_both_drop_orders() {
            use super::{CudaBuffer, CudaContext, CudaDriver};
            use std::sync::Arc;
            let driver = Arc::new(CudaDriver::load().unwrap());
            let info = driver.selected_device(0).unwrap();
            for fifo in [true, false] {
                let first = CudaContext::create(Arc::clone(&driver), &info).unwrap();
                let second = CudaContext::create(Arc::clone(&driver), &info).unwrap();
                let exercise = |context: &Arc<CudaContext>| {
                    let buffer = CudaBuffer::<f32>::alloc(Arc::clone(context), 1).unwrap();
                    buffer.copy_from_slice(&[3.0]).unwrap();
                    let mut result = [0.0];
                    buffer.copy_to_slice(&mut result).unwrap();
                    assert_eq!(result, [3.0]);
                };
                exercise(&first);
                exercise(&second);
                if fifo {
                    drop(first);
                    exercise(&second);
                    drop(second);
                } else {
                    drop(second);
                    exercise(&first);
                    drop(first);
                }
                let next = CudaContext::create(Arc::clone(&driver), &info).unwrap();
                exercise(&next);
            }
        }
        #[test]
        fn rejects_binary_and_non_ptx() {
            for input in [
                "\x7fELF",
                "hello",
                ".version 7.8\n\0",
                ".version 7.8\n\x7fELF",
            ] {
                assert!(validate_ptx(input).is_err());
            }
            assert!(validate_ptx(".version 7.8\n.target sm_75").is_ok());
        }
    }
    struct CudaModule {
        handle: *mut c_void,
        uses: ResourceUses,
    }
    impl CudaModule {
        /// Load the module with its owning context already current.
        fn load(driver: &CudaDriver) -> Result<Self, CudaError> {
            let ptx = crate::RUST_BUNDLED_PTX;
            validate_ptx(ptx)?;
            let ptx = CString::new(ptx).map_err(|_| CudaError::InvalidInput("PTX contains NUL"))?;
            let mut handle = std::ptr::null_mut();
            // SAFETY: PTX is NUL-terminated, options count is zero and output is writable.
            check("cuModuleLoadDataEx", unsafe {
                (driver.module_load)(
                    &mut handle,
                    ptx.as_ptr().cast(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            })?;
            Ok(Self {
                handle,
                uses: ResourceUses::default(),
            })
        }
    }
    fn local_opt_launch_shape(
        entry: &str,
        mapping: crate::GridKernelMapping,
        num_poses: u32,
        multiprocessor_count: u32,
        limits: CudaLaunchLimits,
    ) -> Result<(u32, u32), CudaError> {
        use crate::GridKernelMapping::{BlockPerPose, ThreadPerPose, WarpPerPose};

        const BLOCK_THREADS: u32 = 128;
        let (block_threads, poses_per_block) = match mapping {
            // This thread entry uses independent per-pose state. Separate
            // CTAs let a small cohort run across multiple multiprocessors.
            ThreadPerPose
                if entry == crate::CudaLocalOptimizerVariant::Opt02CautiousLbfgs.kernel_name()
                    && num_poses <= multiprocessor_count
                    && num_poses <= limits.max_grid_x =>
            {
                (1, 1)
            }
            ThreadPerPose => (BLOCK_THREADS, BLOCK_THREADS),
            WarpPerPose => (BLOCK_THREADS, 4),
            BlockPerPose => (BLOCK_THREADS, 1),
        };
        let blocks = num_poses.div_ceil(poses_per_block);
        limits.check(blocks, 1, block_threads, 0)?;
        Ok((blocks, block_threads))
    }

    pub struct CudaFunction {
        context: Arc<CudaContext>,
        handle: *mut c_void,
        name: String,
    }
    impl CudaFunction {
        pub(crate) const POPULATION_SOLVE_ENTRY: &'static str =
            "fd_vina_population_solve_bfgs_thread_f32";
        pub(crate) const BLOCK_BFGS_ENTRY: &'static str = "fd_vina_local_opt_bfgs_block_f32";
        pub(crate) const BLOCK_LBFGS_ENTRY: &'static str = "fd_vina_local_opt_lbfgs_block_f32";

        fn module_uses(&self) -> &ResourceUses {
            // Function creation requires the module, and retains its owner until drop.
            &self
                .context
                .module
                .get()
                .expect("function owns context")
                .uses
        }
    }
    // Only these plain C ABI records may be copied to and from device memory.
    pub trait CudaValue: Copy + private::Sealed {}
    mod private {
        pub trait Sealed {}
    }
    impl private::Sealed for crate::FdAtomSiteF32 {}
    impl CudaValue for crate::FdAtomSiteF32 {}
    impl private::Sealed for crate::FdVinaWeightsF32 {}
    impl CudaValue for crate::FdVinaWeightsF32 {}
    impl private::Sealed for crate::FdPairEvalOutF32 {}
    impl CudaValue for crate::FdPairEvalOutF32 {}
    macro_rules! cuda_values {
        ($($ty:ty),* $(,)?) => { $(impl private::Sealed for $ty {} impl CudaValue for $ty {})* };
    }
    cuda_values!(
        f64,
        f32,
        u8,
        u32,
        u64,
        CsaAcceptedBoxF64,
        CsaAcceptedReceipt,
        CsaPrepareReceipt,
        CsaRoundConfigF64,
        CsaSettleReceipt,
        CsaRank,
        CsaBankState,
        CsaBankUpdateReceipt,
        LgaAcceptedDetails,
        LgaCandidateRef,
        LgaPrepareConfigF64,
        LgaPreparePopulation,
        LgaPrepareReceipt,
        LgaUpdateAttestation,
        LgaUpdateChild,
        LgaUpdateConfig,
        LgaUpdateReceipt,
        LgaValueReceiptF32,
        crate::vina127_abi::Model,
        crate::vina127_abi::Start,
        crate::vina127_abi::Bank,
        crate::direct::FdDirectConfig,
        crate::ad4::abi::Site,
        crate::ad4::abi::Params,
        crate::ad4::abi::GridParams,
        crate::ad4::abi::GridAtom,
        crate::ad4::abi::PoseGrid,
        crate::ad4::abi::AtomResult,
        crate::neighbor_abi::Neighbor,
        crate::FdGridHeaderF32,
        crate::FdLigandAtomTemplateF32,
        crate::FdIntraPairU32,
        crate::FdVec3F32,
        crate::FdPoseEnergyGradOutF32,
        crate::FdVec4F32,
        crate::FdLocalOptAtomF32,
        crate::FdTorsionJointU32,
        crate::FdLocalOptConfigF32,
        crate::FdLocalOptSummaryF32,
        crate::heterogeneous::FdRaggedLocalOptPoseU32,
        crate::FdMcConfigF32,
        crate::FdMcChainStateF32,
        crate::mc::steric::observation::FdStericSolveF32
    );
    /// Each per-atom kernel fixes its parameter/output ABI and module symbol.
    pub(crate) trait ScoringSite: CudaValue {
        type Parameters: CudaValue;
        type Row: CudaValue + Default;
        const ENTRY: &'static str;
        fn receptor_count(params: Self::Parameters) -> usize;
    }
    impl ScoringSite for crate::ad4::abi::Site {
        type Parameters = crate::ad4::abi::Params;
        type Row = crate::ad4::abi::AtomResult;
        const ENTRY: &'static str = "fd_ad4_direct_atoms_f32";
        fn receptor_count(p: Self::Parameters) -> usize {
            p.receptor_count as usize
        }
    }

    pub(crate) fn evaluate_atom_rows<S: ScoringSite>(
        session: &crate::CudaSession,
        receptor: &[S],
        ligand: &[S],
        offsets: &[u32],
        edges: &[crate::neighbor_abi::Neighbor],
        params: S::Parameters,
    ) -> Result<Vec<S::Row>, CudaError> {
        if receptor.is_empty() || S::receptor_count(params) != receptor.len() {
            return Err(CudaError::InvalidInput("invalid per-atom receptor count"));
        }
        score_rows(
            session,
            receptor,
            ligand,
            offsets,
            edges,
            params,
            ligand.len(),
            S::ENTRY,
        )
    }

    pub(crate) fn build_ad4_grid(
        session: &crate::CudaSession,
        receptor: &[crate::ad4::abi::Site],
        probes: &[crate::ad4::abi::Site],
        cfg: crate::ad4::abi::GridParams,
        count: u32,
    ) -> Result<Vec<f32>, CudaError> {
        let ctx = &session.context;
        ctx.launch_limits.check(count.div_ceil(128), 1, 128, 0)?;
        let stream = CudaStream::create(ctx.clone())?;
        let kernel = ctx.function("fd_ad4_analytic_grid_f32")?;
        let rec = CudaBuffer::from_slice(ctx, receptor)?;
        let types = CudaBuffer::from_slice(ctx, probes)?;
        let config = CudaBuffer::from_slice(ctx, &[cfg])?;
        let output = CudaBuffer::<f32>::alloc(ctx.clone(), count as usize)?;
        kernel.launch_pose_count(
            &stream,
            [
                rec.kernel_argument(),
                types.kernel_argument(),
                config.kernel_argument(),
                output.kernel_argument(),
            ],
            count,
            128,
        )?;
        stream.synchronize()?;
        let mut values = vec![0.; count as usize];
        output.copy_to_slice(&mut values)?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(CudaError::InvalidInput(
                "singular or nonfinite AD4 grid node",
            ));
        }
        Ok(values)
    }

    pub(crate) type ScalarSolveOutput = (
        crate::FdLocalOptSummaryF32,
        crate::FdVec3F32,
        crate::FdVec4F32,
        Vec<f32>,
    );

    pub(crate) fn ad4_grid_pose(
        session: &crate::CudaSession,
        maps: &[f32],
        p: &crate::ad4::PackedGridOpt,
        coords: &[crate::FdVec3F32],
        joint: bool,
    ) -> Result<([f32; 3], Vec<crate::FdVec3F32>), CudaError> {
        let ctx = &session.context;
        let stream = CudaStream::create(ctx.clone())?;
        let kernel = ctx.function("fd_ad4_grid_pose_f32")?;
        let maps = CudaBuffer::from_slice(ctx, maps)?;
        let lig = CudaBuffer::from_slice(ctx, &p.ligand)?;
        let offsets = CudaBuffer::from_slice(ctx, &p.offsets)?;
        let edges = CudaBuffer::from_slice(ctx, &p.edges)?;
        let score = CudaBuffer::from_slice(ctx, &[p.score])?;
        let len = coords.len();
        let coords = CudaBuffer::from_slice(ctx, coords)?;
        let dims = CudaBuffer::from_slice(ctx, &[len as u32, u32::from(joint)])?;
        let grads =
            CudaBuffer::<crate::FdVec3F32>::alloc(ctx.clone(), if joint { len } else { 1 })?;
        let output = CudaBuffer::<f32>::alloc(ctx.clone(), 3)?;
        kernel.launch_counted(
            &stream,
            [
                maps.kernel_argument(),
                lig.kernel_argument(),
                offsets.kernel_argument(),
                edges.kernel_argument(),
                score.kernel_argument(),
                coords.kernel_argument(),
                grads.kernel_argument(),
                dims.kernel_argument(),
                output.kernel_argument(),
            ],
            1,
            1,
            1,
        )?;
        stream.synchronize()?;
        let mut values = [0.; 3];
        output.copy_to_slice(&mut values)?;
        let mut gradients = Vec::new();
        if joint {
            gradients.resize(len, crate::FdVec3F32::default());
            grads.copy_to_slice(&mut gradients)?;
        }
        Ok((values, gradients))
    }

    pub(crate) fn ad4_grid_opt00(
        session: &crate::CudaSession,
        maps: &[f32],
        p: &crate::ad4::PackedGridOpt,
    ) -> Result<ScalarSolveOutput, CudaError> {
        let ctx = &session.context;
        let stream = CudaStream::create(ctx.clone())?;
        let kernel = ctx.function("fd_ad4_grid_opt00_f32")?;
        let maps = CudaBuffer::from_slice(ctx, maps)?;
        let lig = CudaBuffer::from_slice(ctx, &p.ligand)?;
        let offsets = CudaBuffer::from_slice(ctx, &p.offsets)?;
        let edges = CudaBuffer::from_slice(ctx, &p.edges)?;
        let score = CudaBuffer::from_slice(ctx, &[p.score])?;
        let (atoms, joints, moving, config) = &p.chart;
        let na = atoms.len();
        let nt = joints.len();
        let dims = CudaBuffer::from_slice(ctx, &[na as u32, nt as u32])?;
        let atoms = CudaBuffer::from_slice(ctx, atoms)?;
        let joints = CudaBuffer::from_slice(ctx, joints)?;
        let moving = CudaBuffer::from_slice(ctx, moving)?;
        let config = CudaBuffer::from_slice(ctx, &[*config])?;
        let trans = CudaBuffer::from_slice(ctx, &[crate::FdVec3F32::default()])?;
        let quat = CudaBuffer::from_slice(ctx, &[p.quat])?;
        let theta = CudaBuffer::from_slice(ctx, &p.torsions)?;
        let ot = CudaBuffer::<crate::FdVec3F32>::alloc(ctx.clone(), 1)?;
        let oq = CudaBuffer::<crate::FdVec4F32>::alloc(ctx.clone(), 1)?;
        let oa = CudaBuffer::<f32>::alloc(ctx.clone(), nt.max(1))?;
        let result = CudaBuffer::<crate::FdLocalOptSummaryF32>::alloc(ctx.clone(), 1)?;
        let coords = CudaBuffer::<crate::FdVec3F32>::alloc(ctx.clone(), na)?;
        let grads = CudaBuffer::<crate::FdVec3F32>::alloc(ctx.clone(), na)?;
        let vectors = CudaBuffer::<f32>::alloc(ctx.clone(), p.vectors)?;
        let hessian = CudaBuffer::<f32>::alloc(ctx.clone(), p.hessian)?;
        kernel.launch_counted(
            &stream,
            [
                maps.kernel_argument(),
                lig.kernel_argument(),
                offsets.kernel_argument(),
                edges.kernel_argument(),
                score.kernel_argument(),
                atoms.kernel_argument(),
                joints.kernel_argument(),
                moving.kernel_argument(),
                config.kernel_argument(),
                trans.kernel_argument(),
                quat.kernel_argument(),
                theta.kernel_argument(),
                ot.kernel_argument(),
                oq.kernel_argument(),
                oa.kernel_argument(),
                result.kernel_argument(),
                coords.kernel_argument(),
                grads.kernel_argument(),
                vectors.kernel_argument(),
                hessian.kernel_argument(),
                dims.kernel_argument(),
            ],
            1,
            1,
            1,
        )?;
        stream.synchronize()?;
        let mut summary = [crate::FdLocalOptSummaryF32::default()];
        let mut t = [crate::FdVec3F32::default()];
        let mut q = [crate::FdVec4F32::default()];
        let mut angles = vec![0.; nt];
        result.copy_to_slice(&mut summary)?;
        ot.copy_to_slice(&mut t)?;
        oq.copy_to_slice(&mut q)?;
        if nt != 0 {
            oa.copy_to_slice(&mut angles)?;
        }
        Ok((summary[0], t[0], q[0], angles))
    }

    #[allow(clippy::too_many_arguments)]
    fn score_rows<S: CudaValue, P: CudaValue, R: CudaValue + Default>(
        session: &crate::CudaSession,
        receptor: &[S],
        ligand: &[S],
        offsets: &[u32],
        edges: &[crate::neighbor_abi::Neighbor],
        params: P,
        atoms: usize,
        entry: &str,
    ) -> Result<Vec<R>, CudaError> {
        let count = u32::try_from(ligand.len())
            .map_err(|_| CudaError::InvalidInput("row count exceeds u32"))?;
        if count == 0
            || atoms == 0
            || !ligand.len().is_multiple_of(atoms)
            || atoms.checked_add(1) != Some(offsets.len())
            || offsets.first() != Some(&0)
            || offsets.last().map(|&v| v as usize) != Some(edges.len())
            || offsets.windows(2).any(|w| w[0] > w[1])
            || edges.iter().any(|e| e.atom as usize >= atoms)
        {
            return Err(CudaError::InvalidInput("invalid per-atom scoring spans"));
        }
        let ctx = &session.context;
        ctx.launch_limits.check(count, 1, 128, 0)?;
        ligand
            .len()
            .checked_mul(mem::size_of::<R>())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(CudaError::InvalidInput(
                "row output exceeds addressable bytes",
            ))?;
        let stream = CudaStream::create(ctx.clone())?;
        let function = ctx.function(entry)?;
        let rec = CudaBuffer::from_slice(ctx, receptor)?;
        let lig = CudaBuffer::from_slice(ctx, ligand)?;
        let starts = CudaBuffer::from_slice(ctx, offsets)?;
        let neighbors = CudaBuffer::from_slice(ctx, edges)?;
        let config = CudaBuffer::from_slice(ctx, &[params])?;
        let output = CudaBuffer::<R>::alloc(ctx.clone(), ligand.len())?;
        function.launch_pose_count(
            &stream,
            [
                rec.kernel_argument(),
                lig.kernel_argument(),
                starts.kernel_argument(),
                neighbors.kernel_argument(),
                config.kernel_argument(),
                output.kernel_argument(),
            ],
            count,
            1,
        )?;
        stream.synchronize()?;
        let mut rows = vec![R::default(); ligand.len()];
        output.copy_to_slice(&mut rows)?;
        Ok(rows)
    }
    pub struct CudaHostPinned<T: CudaValue> {
        context: Arc<CudaContext>,
        ptr: *mut T,
        len: usize,
        uses: ResourceUses,
        _type: PhantomData<T>,
    }
    impl<T: CudaValue> CudaHostPinned<T> {
        pub fn alloc_zeroed(context: Arc<CudaContext>, len: usize) -> Result<Self, CudaError> {
            let bytes = len
                .checked_mul(mem::size_of::<T>())
                .filter(|&n| n > 0 && n <= isize::MAX as usize)
                .ok_or(CudaError::InvalidInput("invalid pinned allocation size"))?;
            context.set_current()?;
            let mut raw = std::ptr::null_mut();
            // SAFETY: output pointer is writable and allocation byte length was checked.
            check("cuMemAllocHost_v2", unsafe {
                (context.driver.alloc_host)(&mut raw, bytes)
            })?;
            if raw.is_null() {
                return Err(CudaError::DriverCallFailed {
                    fn_name: "cuMemAllocHost_v2",
                    code: -1,
                });
            }
            #[cfg(test)]
            copy_trace::record_activity(|t| {
                t.pinned_allocations += 1;
                t.pinned_bytes += bytes;
            });
            // SAFETY: cuMemAllocHost_v2 returns page-aligned writable host memory of `bytes`
            // bytes and all bit patterns of sealed `CudaValue` types are valid.
            unsafe {
                std::ptr::write_bytes(raw.cast::<u8>(), 0, bytes);
            }
            Ok(Self {
                context,
                ptr: raw.cast(),
                len,
                uses: ResourceUses::default(),
                _type: PhantomData,
            })
        }
        fn ensure_idle(&self) -> Result<(), CudaError> {
            self.context.ensure_submissions()?;
            if !self.uses.is_complete(self.context.drain_epoch.get()) {
                return Err(CudaError::InvalidInput("pinned buffer has pending DMA"));
            }
            Ok(())
        }

        fn ensure_idle_or_on_stream(&self, stream: &CudaStream) -> Result<(), CudaError> {
            self.context.ensure_submissions()?;
            if !self
                .uses
                .is_complete_or_on_stream(stream, self.context.drain_epoch.get())
            {
                return Err(CudaError::InvalidInput(
                    "pinned buffer has pending DMA on another stream",
                ));
            }
            Ok(())
        }

        pub fn as_slice(&self) -> Result<&[T], CudaError> {
            self.ensure_idle()?;
            // SAFETY: The allocation is initialized and no pending DMA can write
            // it. A new D2H copy requires an exclusive borrow of this buffer.
            Ok(unsafe { std::slice::from_raw_parts(self.ptr, self.len) })
        }

        pub fn as_mut_slice(&mut self) -> Result<&mut [T], CudaError> {
            self.ensure_idle()?;
            // SAFETY: No DMA is pending and the exclusive borrow prevents new copies.
            Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) })
        }
    }
    impl CudaHostPinned<u8> {
        /// Stage a slice of `CudaValue` records into an idle byte-pinned buffer,
        /// returning the `(byte_offset, element_len)` span for
        /// [`CudaBuffer::copy_from_pinned_bytes_async`]. Callers must stage every
        /// slice before enqueueing the first async upload from this buffer.
        pub(crate) fn stage_slice<T: CudaValue>(
            &mut self,
            offset_bytes: usize,
            values: &[T],
        ) -> Result<(usize, usize), CudaError> {
            self.ensure_idle()?;
            let align = mem::align_of::<T>();
            let aligned = offset_bytes
                .checked_add(align - 1)
                .map(|n| n & !(align - 1))
                .ok_or(CudaError::InvalidInput("pinned staging offset overflow"))?;
            let bytes = mem::size_of_val(values);
            let end = aligned
                .checked_add(bytes)
                .ok_or(CudaError::InvalidInput("pinned staging end overflow"))?;
            if end > self.len {
                return Err(CudaError::InvalidInput("pinned staging buffer too small"));
            }
            if bytes != 0 {
                // SAFETY: `self` is idle, uniquely borrowed, initialized, and
                // `[aligned, aligned + bytes)` lies within `self.len`.
                // `values` is a valid initialized slice of plain `CudaValue` ABI records.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        values.as_ptr().cast::<u8>(),
                        self.ptr.add(aligned),
                        bytes,
                    );
                }
            }
            Ok((aligned, values.len()))
        }
    }
    impl<T: CudaValue> Drop for CudaHostPinned<T> {
        fn drop(&mut self) {
            self.context
                .retire(&mut self.uses, Allocation::Pinned(self.ptr.cast()));
        }
    }
    pub struct CudaBuffer<T: CudaValue> {
        context: Arc<CudaContext>,
        ptr: u64,
        len: usize,
        uses: ResourceUses,
        _type: PhantomData<T>,
    }
    impl<T: CudaValue> CudaBuffer<T> {
        pub fn alloc(context: Arc<CudaContext>, len: usize) -> Result<Self, CudaError> {
            let bytes = len
                .checked_mul(mem::size_of::<T>())
                .filter(|&n| n > 0)
                .ok_or(CudaError::InvalidInput("invalid allocation size"))?;
            context.set_current()?;
            let mut ptr = 0;
            // SAFETY: output pointer is writable and allocation size was checked.
            check("cuMemAlloc_v2", unsafe {
                (context.driver.alloc)(&mut ptr, bytes)
            })?;
            #[cfg(test)]
            copy_trace::record_activity(|t| {
                t.device_allocations += 1;
                t.device_bytes += bytes;
            });
            Ok(Self {
                context,
                ptr,
                len,
                uses: ResourceUses::default(),
                _type: PhantomData,
            })
        }
        pub(crate) fn from_slice(
            context: &Arc<CudaContext>,
            values: &[T],
        ) -> Result<Self, CudaError> {
            let buffer = Self::alloc(context.clone(), values.len().max(1))?;
            if !values.is_empty() {
                buffer.copy_from_slice(values)?;
            }
            Ok(buffer)
        }
        pub fn len(&self) -> usize {
            self.len
        }
        pub fn copy_from_slice(&self, values: &[T]) -> Result<(), CudaError> {
            self.copy_from_slice_at(0, values)
        }
        pub(crate) fn copy_from_slice_at(
            &self,
            offset: usize,
            values: &[T],
        ) -> Result<(), CudaError> {
            if offset
                .checked_add(values.len())
                .is_none_or(|end| end > self.len)
            {
                return Err(CudaError::InvalidInput("copy exceeds buffer"));
            }
            let destination = offset
                .checked_mul(mem::size_of::<T>())
                .and_then(|n| u64::try_from(n).ok())
                .and_then(|n| self.ptr.checked_add(n))
                .ok_or(CudaError::InvalidInput("device copy offset overflow"))?;
            self.context.set_current()?;
            // SAFETY: initialized host data and the checked subrange lie within their allocations.
            check("cuMemcpyHtoD_v2", unsafe {
                (self.context.driver.htod)(
                    destination,
                    values.as_ptr().cast(),
                    mem::size_of_val(values),
                )
            })?;
            #[cfg(test)]
            copy_trace::record(|t| {
                t.sync_htod_copies += 1;
                t.sync_htod_bytes += mem::size_of_val(values) as u64;
            });
            Ok(())
        }
        pub fn copy_to_slice(&self, values: &mut [T]) -> Result<(), CudaError> {
            self.copy_to_slice_at(0, values)
        }
        pub(crate) fn copy_to_slice_at(
            &self,
            offset: usize,
            values: &mut [T],
        ) -> Result<(), CudaError> {
            if offset
                .checked_add(values.len())
                .is_none_or(|end| end > self.len)
            {
                return Err(CudaError::InvalidInput("copy exceeds buffer"));
            }
            let source = offset
                .checked_mul(mem::size_of::<T>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .and_then(|bytes| self.ptr.checked_add(bytes))
                .ok_or(CudaError::InvalidInput("device copy offset overflow"))?;
            self.context.set_current()?;
            // SAFETY: All bit patterns of the sealed record types are valid
            // and the checked source and destination lie within their allocations.
            check("cuMemcpyDtoH_v2", unsafe {
                (self.context.driver.dtoh)(
                    values.as_mut_ptr().cast(),
                    source,
                    mem::size_of_val(values),
                )
            })?;
            #[cfg(test)]
            copy_trace::record(|t| {
                t.sync_dtoh_copies += 1;
                t.sync_dtoh_bytes += mem::size_of_val(values) as u64;
            });
            Ok(())
        }
        pub fn copy_from_pinned_async(
            &self,
            src: &CudaHostPinned<T>,
            len: usize,
            stream: &CudaStream,
        ) -> Result<(), CudaError> {
            self.copy_from_pinned_async_impl(src, len, stream, false)
        }

        /// Reuse immutable initialization data for a second upload on the
        /// same FIFO. The source stays leased through the later submission.
        pub(crate) fn copy_from_pinned_same_stream_async(
            &self,
            src: &CudaHostPinned<T>,
            len: usize,
            stream: &CudaStream,
        ) -> Result<(), CudaError> {
            self.copy_from_pinned_async_impl(src, len, stream, true)
        }

        fn copy_from_pinned_async_impl(
            &self,
            src: &CudaHostPinned<T>,
            len: usize,
            stream: &CudaStream,
            same_stream: bool,
        ) -> Result<(), CudaError> {
            if len == 0 {
                return Ok(());
            }
            if len > self.len || len > src.len {
                return Err(CudaError::InvalidInput("copy exceeds buffer"));
            }
            if !Arc::ptr_eq(&self.context, &stream.context)
                || !Arc::ptr_eq(&self.context, &src.context)
            {
                return Err(CudaError::InvalidInput(
                    "pinned buffer, device buffer, and stream must share one CUDA context",
                ));
            }
            let bytes = len
                .checked_mul(mem::size_of::<T>())
                .ok_or(CudaError::InvalidInput("copy byte size overflow"))?;
            if same_stream {
                src.ensure_idle_or_on_stream(stream)?;
            } else {
                src.ensure_idle()?;
            }
            self.context.set_current()?;
            stream.track_submission(&[&self.uses, &src.uses])?;
            // SAFETY: `src` is page-locked CUDA host memory with at least `len` elements,
            // device buffer holds at least `len` elements, and stream shares context.
            check("cuMemcpyHtoDAsync_v2", unsafe {
                (self.context.driver.htod_async)(self.ptr, src.ptr.cast(), bytes, stream.handle)
            })?;
            #[cfg(test)]
            copy_trace::record(|t| {
                t.async_htod_bytes += bytes as u64;
                t.async_htod_copies += 1;
            });
            Ok(())
        }
        /// Enqueue an async H2D copy from a byte range staged in `src` via
        /// [`CudaHostPinned<u8>::stage_slice`]. Enforces
        /// `src.ensure_idle_or_on_stream(stream)` so multiple disjoint ranges
        /// staged before the first upload can be submitted back-to-back on the
        /// same stream while rejecting concurrent cross-stream use; callers
        /// must still ensure `src` is idle before mutating it again.
        pub(crate) fn copy_from_pinned_bytes_async(
            &self,
            src: &CudaHostPinned<u8>,
            offset_bytes: usize,
            len: usize,
            stream: &CudaStream,
        ) -> Result<(), CudaError> {
            if len == 0 {
                return Ok(());
            }
            if len > self.len {
                return Err(CudaError::InvalidInput("copy exceeds device buffer"));
            }
            let bytes = len
                .checked_mul(mem::size_of::<T>())
                .ok_or(CudaError::InvalidInput("copy byte size overflow"))?;
            let end = offset_bytes
                .checked_add(bytes)
                .ok_or(CudaError::InvalidInput("pinned copy range overflow"))?;
            if end > src.len {
                return Err(CudaError::InvalidInput("copy exceeds pinned buffer"));
            }
            if !Arc::ptr_eq(&self.context, &stream.context)
                || !Arc::ptr_eq(&self.context, &src.context)
            {
                return Err(CudaError::InvalidInput(
                    "pinned buffer, device buffer, and stream must share one CUDA context",
                ));
            }
            src.ensure_idle_or_on_stream(stream)?;
            self.context.set_current()?;
            stream.track_submission(&[&self.uses, &src.uses])?;
            // SAFETY: `[offset_bytes, offset_bytes + bytes)` lies within page-locked
            // `src`, `len` elements lie within `self`, and both remain leased until
            // `stream` completes.
            check("cuMemcpyHtoDAsync_v2", unsafe {
                (self.context.driver.htod_async)(
                    self.ptr,
                    src.ptr.add(offset_bytes).cast(),
                    bytes,
                    stream.handle,
                )
            })?;
            #[cfg(test)]
            copy_trace::record(|t| {
                t.async_htod_bytes += bytes as u64;
                t.async_htod_copies += 1;
            });
            Ok(())
        }
        pub fn copy_to_pinned_async(
            &self,
            dst: &mut CudaHostPinned<T>,
            len: usize,
            stream: &CudaStream,
        ) -> Result<(), CudaError> {
            self.copy_to_pinned_async_impl(dst, len, stream, false)
        }

        /// Like [`Self::copy_to_pinned_async`], permitting `dst` to carry a
        /// pending lease on the *same* FIFO `stream` (e.g. an H2D init upload
        /// enqueued immediately before the kernel on this stream). Host reads
        /// and writes still require full stream completion via `ensure_idle`.
        pub(crate) fn copy_to_pinned_same_stream_async(
            &self,
            dst: &mut CudaHostPinned<T>,
            len: usize,
            stream: &CudaStream,
        ) -> Result<(), CudaError> {
            self.copy_to_pinned_async_impl(dst, len, stream, true)
        }

        fn copy_to_pinned_async_impl(
            &self,
            dst: &mut CudaHostPinned<T>,
            len: usize,
            stream: &CudaStream,
            allow_same_stream: bool,
        ) -> Result<(), CudaError> {
            if len == 0 {
                return Ok(());
            }
            if len > self.len || len > dst.len {
                return Err(CudaError::InvalidInput("copy exceeds buffer"));
            }
            if !Arc::ptr_eq(&self.context, &stream.context)
                || !Arc::ptr_eq(&self.context, &dst.context)
            {
                return Err(CudaError::InvalidInput(
                    "pinned buffer, device buffer, and stream must share one CUDA context",
                ));
            }
            let bytes = len
                .checked_mul(mem::size_of::<T>())
                .ok_or(CudaError::InvalidInput("copy byte size overflow"))?;
            if allow_same_stream {
                dst.ensure_idle_or_on_stream(stream)?;
            } else {
                dst.ensure_idle()?;
            }
            self.context.set_current()?;
            stream.track_submission(&[&self.uses, &dst.uses])?;
            // SAFETY: `dst` is page-locked CUDA host memory with at least `len` elements,
            // all bit patterns of sealed `CudaValue` types are valid, and both allocations
            // remain leased until completion is confirmed.
            check("cuMemcpyDtoHAsync_v2", unsafe {
                (self.context.driver.dtoh_async)(dst.ptr.cast(), self.ptr, bytes, stream.handle)
            })?;
            #[cfg(test)]
            copy_trace::record(|t| {
                t.async_dtoh_bytes += bytes as u64;
                t.async_dtoh_copies += 1;
            });
            Ok(())
        }
    }
    impl<T: CudaValue> Drop for CudaBuffer<T> {
        fn drop(&mut self) {
            self.context
                .retire(&mut self.uses, Allocation::Device(self.ptr));
        }
    }
    #[derive(Clone, Copy)]
    struct CheckedKernelArgument<'a> {
        start: u64,
        end: u64,
        owner: &'a Arc<CudaContext>,
        uses: &'a ResourceUses,
    }

    impl CheckedKernelArgument<'_> {
        fn overlaps(self, other: Self) -> bool {
            self.start != self.end
                && other.start != other.end
                && self.start < other.end
                && other.start < self.end
        }
    }

    const LGA_SPAN_ERROR: CudaError = CudaError::InvalidInput("invalid resident LGA kernel span");

    fn lga_span(rows: u32, stride: u32) -> Result<u32, CudaError> {
        rows.checked_mul(stride).ok_or(LGA_SPAN_ERROR)
    }

    impl CudaFunction {
        pub(crate) const LGA_PREPARE_ENTRY: &'static str =
            "fd_population_lga_prepare_generation_f32";
        pub(crate) const LGA_MATERIALIZE_ENTRY: &'static str =
            "fd_population_lga_materialize_value_f32";
        pub(crate) const LGA_VALUE_ENTRY: &'static str = "fd_vina_population_lga_value_thread_f32";
        pub(crate) const LGA_SETTLE_ENTRY: &'static str = "fd_population_lga_settle_opt00";
        pub(crate) const LGA_REPLAY_ENTRY: &'static str = "fd_population_lga_replay_accepted_f32";
        pub(crate) const LGA_UPDATE_ENTRY: &'static str = "fd_population_lga_update_opt00";

        pub(crate) fn launch_lga_prepare(
            &self,
            stream: &CudaStream,
            b: &LgaStageBuffers<'_>,
            mut p: LgaStagePlan,
        ) -> Result<(), CudaError> {
            if self.name != Self::LGA_PREPARE_ENTRY || p.rows == 0 || p.atoms == 0 {
                return Err(CudaError::InvalidInput(
                    "invalid resident LGA prepare launch",
                ));
            }
            let local = b.local;
            let round_torsions = lga_span(p.rows, p.torsions)?;
            let resident_torsions = lga_span(p.resident_rows, p.torsions)?;
            let rank_words = lga_span(p.rows, 5)?;
            let root_words = lga_span(p.rows, 7)?;
            let slot_words = lga_span(p.rows, CSA_WORK_SLOT_WORDS)?;
            const N: usize = 23;
            let device_args: [_; N] = [
                b.resident_ranks.checked_kernel_argument(rank_words)?,
                b.resident_trans.checked_kernel_argument(p.resident_rows)?,
                b.resident_quat.checked_kernel_argument(p.resident_rows)?,
                b.resident_torsions
                    .checked_kernel_argument(resident_torsions)?,
                b.state.checked_kernel_argument(1)?,
                b.config.checked_kernel_argument(1)?,
                b.settled.checked_kernel_argument(1)?,
                b.work_storage.checked_kernel_argument(CSA_WORK_WORDS)?,
                b.slots_storage.checked_kernel_argument(slot_words)?,
                b.kinds.checked_kernel_argument(p.rows)?,
                b.sorted_parents.checked_kernel_argument(rank_words)?,
                b.snapshot_roots.checked_kernel_argument(root_words)?,
                b.snapshot_torsions
                    .checked_kernel_argument(round_torsions)?,
                b.trial_torsions.checked_kernel_argument(p.torsions)?,
                local.in_trans.checked_kernel_argument(p.rows)?,
                local.in_quat.checked_kernel_argument(p.rows)?,
                local.in_torsions.checked_kernel_argument(round_torsions)?,
                b.combined_caps.checked_kernel_argument(p.rows)?,
                b.local_caps.checked_kernel_argument(p.rows)?,
                b.chain_ids.checked_kernel_argument(p.rows)?,
                local.out_summary.checked_kernel_argument(p.rows)?,
                b.value_receipts.checked_kernel_argument(p.rows)?,
                b.prepared.checked_kernel_argument(1)?,
            ];
            let mut args = [std::ptr::null_mut(); N + 4];
            args[N..].copy_from_slice(&[
                (&mut p.rows as *mut u32).cast(),
                (&mut p.resident_rows as *mut u32).cast(),
                (&mut p.torsions as *mut u32).cast(),
                (&mut p.generation as *mut u64).cast(),
            ]);
            self.launch_checked_population::<N, true>(
                stream,
                device_args,
                7..N,
                &mut args,
                (1, 1),
                "cuLaunchKernel(LGA prepare)",
            )
        }

        pub(crate) fn launch_lga_materialize(
            &self,
            stream: &CudaStream,
            b: &LgaStageBuffers<'_>,
            mut p: LgaStagePlan,
        ) -> Result<(), CudaError> {
            if self.name != Self::LGA_MATERIALIZE_ENTRY || p.rows == 0 || p.atoms == 0 {
                return Err(CudaError::InvalidInput(
                    "invalid resident LGA materialize launch",
                ));
            }
            let local = b.local;
            let torsions = lga_span(p.rows, p.torsions)?;
            let coords = lga_span(p.rows, p.atoms)?;
            const N: usize = 11;
            let device_args: [_; N] = [
                local.atoms.checked_kernel_argument(p.atoms)?,
                local.joints.checked_kernel_argument(p.torsions)?,
                local.moving_atoms.checked_kernel_argument(p.moving_atoms)?,
                b.pivot.checked_kernel_argument(1)?,
                b.kinds.checked_kernel_argument(p.rows)?,
                b.combined_caps.checked_kernel_argument(p.rows)?,
                local.in_trans.checked_kernel_argument(p.rows)?,
                local.in_quat.checked_kernel_argument(p.rows)?,
                local.in_torsions.checked_kernel_argument(torsions)?,
                local.work_coords.checked_kernel_argument(coords)?,
                b.geometry_ready.checked_kernel_argument(p.rows)?,
            ];
            let mut args = [std::ptr::null_mut(); N + 3];
            args[N..].copy_from_slice(&[
                (&mut p.atoms as *mut u32).cast(),
                (&mut p.torsions as *mut u32).cast(),
                (&mut p.rows as *mut u32).cast(),
            ]);
            self.launch_checked_population::<N, true>(
                stream,
                device_args,
                [7, 9, 10],
                &mut args,
                (p.rows.div_ceil(128), 128),
                "cuLaunchKernel(LGA materialize)",
            )
        }

        pub(crate) fn launch_lga_value(
            &self,
            stream: &CudaStream,
            b: &LgaStageBuffers<'_>,
            grid: &crate::GpuReceptorGrid,
            local: &crate::local_opt::LocalOptCudaResources,
            mut p: LgaStagePlan,
        ) -> Result<(), CudaError> {
            if self.name != Self::LGA_VALUE_ENTRY || p.rows == 0 || p.atoms == 0 {
                return Err(CudaError::InvalidInput("invalid resident LGA value launch"));
            }
            let coords = lga_span(p.rows, p.atoms)?;
            let grid_values = u32::try_from(grid.values().len()).map_err(|_| LGA_SPAN_ERROR)?;
            let mut profile = grid.profile() as u32;
            const N: usize = 10;
            let device_args: [_; N] = [
                grid.values().checked_kernel_argument(grid_values)?,
                grid.header().checked_kernel_argument(1)?,
                local.atoms.checked_kernel_argument(p.atoms)?,
                local.pairs.checked_kernel_argument(p.pairs)?,
                local.weights.checked_kernel_argument(1)?,
                local.work_coords.checked_kernel_argument(coords)?,
                b.kinds.checked_kernel_argument(p.rows)?,
                b.combined_caps.checked_kernel_argument(p.rows)?,
                b.geometry_ready.checked_kernel_argument(p.rows)?,
                b.value_receipts.checked_kernel_argument(p.rows)?,
            ];
            let mut args = [std::ptr::null_mut(); N + 4];
            args[N..].copy_from_slice(&[
                (&mut p.atoms as *mut u32).cast(),
                (&mut p.pairs as *mut u32).cast(),
                (&mut p.rows as *mut u32).cast(),
                (&mut profile as *mut u32).cast(),
            ]);
            self.launch_checked_population::<N, true>(
                stream,
                device_args,
                9..N,
                &mut args,
                (p.rows.div_ceil(128), 128),
                "cuLaunchKernel(LGA value)",
            )
        }

        pub(crate) fn launch_lga_settle(
            &self,
            stream: &CudaStream,
            b: &LgaStageBuffers<'_>,
            mut p: LgaStagePlan,
        ) -> Result<(), CudaError> {
            if self.name != Self::LGA_SETTLE_ENTRY || p.rows == 0 || p.atoms == 0 {
                return Err(CudaError::InvalidInput(
                    "invalid resident LGA settle launch",
                ));
            }
            let slots = lga_span(p.rows, CSA_WORK_SLOT_WORDS)?;
            const N: usize = 8;
            let device_args: [_; N] = [
                b.work_storage.checked_kernel_argument(CSA_WORK_WORDS)?,
                b.slots_storage.checked_kernel_argument(slots)?,
                b.prepared.checked_kernel_argument(1)?,
                b.combined_caps.checked_kernel_argument(p.rows)?,
                b.kinds.checked_kernel_argument(p.rows)?,
                b.local.out_summary.checked_kernel_argument(p.rows)?,
                b.value_receipts.checked_kernel_argument(p.rows)?,
                b.settled.checked_kernel_argument(1)?,
            ];
            let mut args = [std::ptr::null_mut(); N + 3];
            args[N..].copy_from_slice(&[
                (&mut p.rows as *mut u32).cast(),
                (&mut p.task_id as *mut u64).cast(),
                (&mut p.attempt_id as *mut u64).cast(),
            ]);
            self.launch_checked_population::<N, true>(
                stream,
                device_args,
                [0, 1, 7],
                &mut args,
                (1, 1),
                "cuLaunchKernel(LGA settle)",
            )
        }

        pub(crate) fn launch_lga_replay(
            &self,
            stream: &CudaStream,
            b: &LgaStageBuffers<'_>,
            mut p: LgaStagePlan,
        ) -> Result<(), CudaError> {
            if self.name != Self::LGA_REPLAY_ENTRY || p.rows == 0 || p.atoms == 0 {
                return Err(CudaError::InvalidInput(
                    "invalid resident LGA replay launch",
                ));
            }
            let local = b.local;
            let torsions = lga_span(p.rows, p.torsions)?;
            let coords = lga_span(p.rows, p.atoms)?;
            let heavy = lga_span(p.rows, p.heavy_atoms)?;
            const N: usize = 23;
            let device_args: [_; N] = [
                local.atoms.checked_kernel_argument(p.atoms)?,
                local.joints.checked_kernel_argument(p.torsions)?,
                local.moving_atoms.checked_kernel_argument(p.moving_atoms)?,
                b.heavy_indices.checked_kernel_argument(p.heavy_atoms)?,
                b.pivot.checked_kernel_argument(1)?,
                b.bounds.checked_kernel_argument(1)?,
                b.kinds.checked_kernel_argument(p.rows)?,
                b.combined_caps.checked_kernel_argument(p.rows)?,
                b.chain_ids.checked_kernel_argument(p.rows)?,
                b.settled.checked_kernel_argument(1)?,
                local.in_trans.checked_kernel_argument(p.rows)?,
                local.in_quat.checked_kernel_argument(p.rows)?,
                local.in_torsions.checked_kernel_argument(torsions)?,
                local.out_trans.checked_kernel_argument(p.rows)?,
                local.out_quat.checked_kernel_argument(p.rows)?,
                local.out_torsions.checked_kernel_argument(torsions)?,
                local.out_summary.checked_kernel_argument(p.rows)?,
                b.value_receipts.checked_kernel_argument(p.rows)?,
                local.work_coords.checked_kernel_argument(coords)?,
                b.round_heavy.checked_kernel_argument(heavy)?,
                b.round_details.checked_kernel_argument(p.rows)?,
                b.ranked.checked_kernel_argument(p.rows)?,
                b.replayed.checked_kernel_argument(1)?,
            ];
            let mut args = [std::ptr::null_mut(); N + 5];
            args[N..].copy_from_slice(&[
                (&mut p.atoms as *mut u32).cast(),
                (&mut p.torsions as *mut u32).cast(),
                (&mut p.heavy_atoms as *mut u32).cast(),
                (&mut p.rows as *mut u32).cast(),
                (&mut p.generation as *mut u64).cast(),
            ]);
            self.launch_checked_population::<N, true>(
                stream,
                device_args,
                (13..16).chain(18..N),
                &mut args,
                (1, 1),
                "cuLaunchKernel(LGA replay)",
            )
        }

        pub(crate) fn launch_lga_update(
            &self,
            stream: &CudaStream,
            b: &LgaStageBuffers<'_>,
            mut p: LgaStagePlan,
        ) -> Result<(), CudaError> {
            if self.name != Self::LGA_UPDATE_ENTRY || p.rows == 0 || p.atoms == 0 {
                return Err(CudaError::InvalidInput(
                    "invalid resident LGA update launch",
                ));
            }
            let local = b.local;
            let round_torsions = lga_span(p.rows, p.torsions)?;
            let resident_torsions = lga_span(p.resident_rows, p.torsions)?;
            let round_heavy = lga_span(p.rows, p.heavy_atoms)?;
            let resident_heavy = lga_span(p.resident_rows, p.heavy_atoms)?;
            let rank_words = lga_span(p.rows, 5)?;
            let scratch_words = u32::try_from(p.scratch_words).map_err(|_| LGA_SPAN_ERROR)?;
            const N: usize = 22;
            let device_args: [_; N] = [
                b.config.checked_kernel_argument(1)?,
                b.update_config.checked_kernel_argument(1)?,
                b.prepared.checked_kernel_argument(1)?,
                b.settled.checked_kernel_argument(1)?,
                b.replayed.checked_kernel_argument(1)?,
                b.ranked.checked_kernel_argument(p.rows)?,
                local.out_trans.checked_kernel_argument(p.rows)?,
                local.out_quat.checked_kernel_argument(p.rows)?,
                local.out_torsions.checked_kernel_argument(round_torsions)?,
                b.round_heavy.checked_kernel_argument(round_heavy)?,
                b.round_details.checked_kernel_argument(p.rows)?,
                b.resident_trans.checked_kernel_argument(p.resident_rows)?,
                b.resident_quat.checked_kernel_argument(p.resident_rows)?,
                b.resident_torsions
                    .checked_kernel_argument(resident_torsions)?,
                b.resident_heavy.checked_kernel_argument(resident_heavy)?,
                b.resident_details
                    .checked_kernel_argument(p.resident_rows)?,
                b.sorted_parents.checked_kernel_argument(rank_words)?,
                b.resident_ranks.checked_kernel_argument(rank_words)?,
                b.archive.checked_kernel_argument(p.archive_capacity)?,
                b.update_scratch.checked_kernel_argument(scratch_words)?,
                b.state.checked_kernel_argument(1)?,
                b.updated.checked_kernel_argument(1)?,
            ];
            let mut args = [std::ptr::null_mut(); N + 2];
            args[N..].copy_from_slice(&[
                (&mut p.scratch_words as *mut u64).cast(),
                (&mut p.generation as *mut u64).cast(),
            ]);
            self.launch_checked_population::<N, true>(
                stream,
                device_args,
                (11..16).chain(17..N),
                &mut args,
                (1, 1),
                "cuLaunchKernel(LGA update)",
            )
        }
    }

    impl CudaFunction {
        pub(crate) const CSA_BANK_UPDATE_ENTRY: &'static str = "fd_population_csa_bank_update_f64";

        pub(crate) const CSA_PREPARE_ROUND_ENTRY: &'static str =
            "fd_population_csa_prepare_round_f32";

        pub(crate) const CSA_SETTLE_OPT00_ENTRY: &'static str = "fd_population_csa_settle_opt00";

        /// Admit uploaded seeds in round zero or generate one round of children.
        /// The caller initializes and orders the stage receipts and preserves
        /// their identity through solve and settlement.
        pub(crate) fn launch_csa_prepare_round(
            &self,
            stream: &CudaStream,
            buffers: &CsaPrepareBuffers<'_>,
            mut plan: CsaPreparePlan,
        ) -> Result<(), CudaError> {
            const SHAPE_ERROR: CudaError = CudaError::InvalidInput("invalid CSA round shape");
            if self.name != Self::CSA_PREPARE_ROUND_ENTRY {
                return Err(CudaError::InvalidInput(
                    "invalid CSA round preparation entry",
                ));
            }
            if plan.capacity == 0
                || (plan.round == 0 && plan.capacity > plan.round_rows)
                || buffers.state.len() != 1
                || buffers.config.len() != 1
                || buffers.work_storage.len() != CSA_WORK_WORDS as usize
                || buffers.settled.len() != 1
                || buffers.accepted.len() != 1
                || buffers.bank_update.len() != 1
                || buffers.receipt.len() != 1
            {
                return Err(SHAPE_ERROR);
            }

            let resident_rows = plan.capacity.checked_add(1).ok_or(SHAPE_ERROR)?;
            let resident_torsions = resident_rows
                .checked_mul(plan.torsions)
                .ok_or(SHAPE_ERROR)?;
            let in_torsions = plan
                .round_rows
                .checked_mul(plan.torsions)
                .ok_or(SHAPE_ERROR)?;
            let slots = plan
                .round_rows
                .checked_mul(CSA_WORK_SLOT_WORDS)
                .ok_or(SHAPE_ERROR)?;
            const DEVICE_ARGS: usize = 21;
            let resident = &buffers.resident;
            let device_args: [_; DEVICE_ARGS] = [
                resident.trans.checked_kernel_argument(resident_rows)?,
                resident.quat.checked_kernel_argument(resident_rows)?,
                resident
                    .torsions
                    .checked_kernel_argument(resident_torsions)?,
                resident.rank.checked_kernel_argument(resident_rows)?,
                buffers.used.checked_kernel_argument(plan.capacity)?,
                buffers.state.checked_kernel_argument(1)?,
                buffers.config.checked_kernel_argument(1)?,
                buffers
                    .work_storage
                    .checked_kernel_argument(CSA_WORK_WORDS)?,
                buffers.slots_storage.checked_kernel_argument(slots)?,
                buffers
                    .kinds_storage
                    .checked_kernel_argument(plan.round_rows)?,
                // The device policy may select up to capacity parents.
                buffers.parents.checked_kernel_argument(plan.capacity)?,
                buffers.settled.checked_kernel_argument(1)?,
                buffers.accepted.checked_kernel_argument(1)?,
                buffers.bank_update.checked_kernel_argument(1)?,
                buffers.in_trans.checked_kernel_argument(plan.round_rows)?,
                buffers.in_quat.checked_kernel_argument(plan.round_rows)?,
                buffers.in_torsions.checked_kernel_argument(in_torsions)?,
                buffers
                    .evaluation_caps
                    .checked_kernel_argument(plan.round_rows)?,
                buffers.chain_ids.checked_kernel_argument(plan.round_rows)?,
                buffers
                    .solver_summary
                    .checked_kernel_argument(plan.round_rows)?,
                buffers.receipt.checked_kernel_argument(1)?,
            ];
            let mut args = [std::ptr::null_mut(); DEVICE_ARGS + 4];
            args[DEVICE_ARGS..].copy_from_slice(&[
                (&mut plan.round_rows as *mut u32).cast(),
                (&mut plan.capacity as *mut u32).cast(),
                (&mut plan.torsions as *mut u32).cast(),
                (&mut plan.round as *mut u64).cast(),
            ]);
            self.launch_csa_serial(
                stream,
                device_args,
                [4].into_iter().chain(7..11).chain(14..DEVICE_ARGS),
                &mut args,
                "cuLaunchKernel(CSA prepare round)",
            )
        }

        /// Settle the original slots and caps after OPT-00 completes.
        /// The caller preserves the initialized work and receipts from preparation.
        pub(crate) fn launch_csa_settle_opt00(
            &self,
            stream: &CudaStream,
            buffers: &CsaSettleBuffers<'_>,
            mut plan: CsaSettlePlan,
        ) -> Result<(), CudaError> {
            const SHAPE_ERROR: CudaError = CudaError::InvalidInput("invalid CSA settlement shape");
            if self.name != Self::CSA_SETTLE_OPT00_ENTRY {
                return Err(CudaError::InvalidInput("invalid CSA settlement entry"));
            }
            if buffers.work_storage.len() != CSA_WORK_WORDS as usize
                || buffers.prepared.len() != 1
                || buffers.receipt.len() != 1
            {
                return Err(SHAPE_ERROR);
            }
            let slots = plan
                .round_rows
                .checked_mul(CSA_WORK_SLOT_WORDS)
                .ok_or(SHAPE_ERROR)?;
            const DEVICE_ARGS: usize = 6;
            let device_args: [_; DEVICE_ARGS] = [
                buffers
                    .work_storage
                    .checked_kernel_argument(CSA_WORK_WORDS)?,
                buffers.slots_storage.checked_kernel_argument(slots)?,
                buffers.prepared.checked_kernel_argument(1)?,
                buffers
                    .evaluation_caps
                    .checked_kernel_argument(plan.round_rows)?,
                buffers.summaries.checked_kernel_argument(plan.round_rows)?,
                buffers.receipt.checked_kernel_argument(1)?,
            ];
            let mut args = [std::ptr::null_mut(); DEVICE_ARGS + 3];
            args[DEVICE_ARGS..].copy_from_slice(&[
                (&mut plan.round_rows as *mut u32).cast(),
                (&mut plan.task_id as *mut u64).cast(),
                (&mut plan.attempt_id as *mut u64).cast(),
            ]);
            self.launch_csa_serial(
                stream,
                device_args,
                [0, 1, 5],
                &mut args,
                "cuLaunchKernel(CSA settle OPT-00)",
            )
        }

        pub(crate) const CSA_PREPARE_ACCEPTED_ENTRY: &'static str =
            "fd_population_csa_prepare_accepted_f64";

        /// Materialize accepted geometry and rank into the bank's round rows.
        /// The caller validates topology, orders producers and consumers, and
        /// stops the task on any nonzero receipt status.
        pub(crate) fn launch_csa_prepare_accepted(
            &self,
            stream: &CudaStream,
            buffers: &CsaAcceptedBuffers<'_>,
            mut plan: CsaAcceptedPlan,
        ) -> Result<(), CudaError> {
            const SHAPE_ERROR: CudaError =
                CudaError::InvalidInput("invalid CSA accepted-pose shape");
            if self.name != Self::CSA_PREPARE_ACCEPTED_ENTRY {
                return Err(CudaError::InvalidInput("invalid CSA accepted-pose entry"));
            }
            if plan.num_heavy_atoms == 0
                || plan.num_heavy_atoms > plan.num_atoms
                || plan.bank_capacity == 0
                || buffers.pivot.len() != 1
                || buffers.search_box.len() != 1
                || buffers.settled.len() != 1
                || buffers.next_candidate_id.len() != 1
                || buffers.receipt.len() != 1
            {
                return Err(SHAPE_ERROR);
            }

            let out_torsions = plan
                .round_rows
                .checked_mul(plan.num_torsions)
                .ok_or(SHAPE_ERROR)?;
            let xyz_stride = plan.num_heavy_atoms.checked_mul(3).ok_or(SHAPE_ERROR)?;
            let xyz_offset = plan
                .bank_capacity
                .checked_mul(xyz_stride)
                .ok_or(SHAPE_ERROR)?;
            let xyz_count = plan.round_rows.checked_mul(xyz_stride).ok_or(SHAPE_ERROR)?;

            const DEVICE_ARGS: usize = 20;
            const READ_ONLY_ARGS: usize = 13;
            let round = &buffers.round;
            let device_args: [_; DEVICE_ARGS] = [
                buffers.atoms.checked_kernel_argument(plan.num_atoms)?,
                buffers.joints.checked_kernel_argument(plan.num_torsions)?,
                buffers
                    .moving_atoms
                    .checked_kernel_argument(plan.num_moving_atoms)?,
                buffers
                    .heavy_indices
                    .checked_kernel_argument(plan.num_heavy_atoms)?,
                buffers.pivot.checked_kernel_argument(1)?,
                buffers.search_box.checked_kernel_argument(1)?,
                buffers
                    .evaluation_caps
                    .checked_kernel_argument(plan.round_rows)?,
                buffers.chain_ids.checked_kernel_argument(plan.round_rows)?,
                buffers.settled.checked_kernel_argument(1)?,
                round.trans.checked_kernel_argument(plan.round_rows)?,
                round.quat.checked_kernel_argument(plan.round_rows)?,
                round.torsions.checked_kernel_argument(out_torsions)?,
                round.summary.checked_kernel_argument(plan.round_rows)?,
                buffers.coords.checked_kernel_argument(plan.num_atoms)?,
                buffers
                    .xyz
                    .checked_kernel_argument_at(xyz_offset, xyz_count)?,
                round.rank.checked_kernel_argument(plan.round_rows)?,
                round.violation.checked_kernel_argument(plan.round_rows)?,
                buffers
                    .dispositions
                    .checked_kernel_argument(plan.round_rows)?,
                buffers.next_candidate_id.checked_kernel_argument(1)?,
                buffers.receipt.checked_kernel_argument(1)?,
            ];
            let mut args = [std::ptr::null_mut(); DEVICE_ARGS + 6];
            args[DEVICE_ARGS..].copy_from_slice(&[
                (&mut plan.num_atoms as *mut u32).cast(),
                (&mut plan.num_torsions as *mut u32).cast(),
                (&mut plan.num_moving_atoms as *mut u32).cast(),
                (&mut plan.num_heavy_atoms as *mut u32).cast(),
                (&mut plan.round_rows as *mut u32).cast(),
                (&mut plan.proposal_index as *mut u64).cast(),
            ]);
            self.launch_csa_serial(
                stream,
                device_args,
                READ_ONLY_ARGS..DEVICE_ARGS,
                &mut args,
                "cuLaunchKernel(CSA accepted poses)",
            )
        }

        /// Apply the ordered candidate rows to one bank. The caller orders
        /// producers and consumers, preserves atom order and state across
        /// rounds, and stops the task on any nonzero receipt status.
        pub(crate) fn launch_csa_bank_update(
            &self,
            stream: &CudaStream,
            buffers: &CsaBankUpdateBuffers<'_>,
            mut plan: CsaBankUpdatePlan,
        ) -> Result<(), CudaError> {
            const SHAPE_ERROR: CudaError = CudaError::InvalidInput("invalid CSA bank update shape");
            if self.name != Self::CSA_BANK_UPDATE_ENTRY {
                return Err(CudaError::InvalidInput("invalid CSA bank update entry"));
            }
            if plan.capacity == 0
                || plan.heavy_atoms == 0
                || !plan.cutoff.is_finite()
                || plan.cutoff <= 0.0
                || buffers.accepted.len() != 1
                || buffers.state.len() != 1
                || buffers.receipt.len() != 1
            {
                return Err(SHAPE_ERROR);
            }

            let round_torsions = plan
                .round_rows
                .checked_mul(plan.torsions)
                .ok_or(SHAPE_ERROR)?;
            let resident_rows = plan.capacity.checked_add(1).ok_or(SHAPE_ERROR)?;
            let resident_torsions = resident_rows
                .checked_mul(plan.torsions)
                .ok_or(SHAPE_ERROR)?;
            let xyz_stride = plan.heavy_atoms.checked_mul(3).ok_or(SHAPE_ERROR)?;
            let xyz_count = plan
                .capacity
                .checked_add(plan.round_rows)
                .and_then(|n| n.checked_mul(xyz_stride))
                .ok_or(SHAPE_ERROR)?;

            const DEVICE_ARGS: usize = 19;
            const READ_ONLY_ARGS: usize = 8;
            let round = &buffers.round;
            let resident = &buffers.resident;
            let device_args: [_; DEVICE_ARGS] = [
                round.trans.checked_kernel_argument(plan.round_rows)?,
                round.quat.checked_kernel_argument(plan.round_rows)?,
                round.torsions.checked_kernel_argument(round_torsions)?,
                round.summary.checked_kernel_argument(plan.round_rows)?,
                round.rank.checked_kernel_argument(plan.round_rows)?,
                round.violation.checked_kernel_argument(plan.round_rows)?,
                buffers
                    .dispositions
                    .checked_kernel_argument(plan.round_rows)?,
                buffers.accepted.checked_kernel_argument(1)?,
                resident.trans.checked_kernel_argument(resident_rows)?,
                resident.quat.checked_kernel_argument(resident_rows)?,
                resident
                    .torsions
                    .checked_kernel_argument(resident_torsions)?,
                resident.summary.checked_kernel_argument(resident_rows)?,
                resident.rank.checked_kernel_argument(resident_rows)?,
                resident.violation.checked_kernel_argument(resident_rows)?,
                buffers.xyz.checked_kernel_argument(xyz_count)?,
                buffers.used.checked_kernel_argument(plan.capacity)?,
                buffers.distances.checked_kernel_argument(plan.capacity)?,
                buffers.state.checked_kernel_argument(1)?,
                buffers.receipt.checked_kernel_argument(1)?,
            ];
            let mut args = [std::ptr::null_mut(); DEVICE_ARGS + 5];
            args[DEVICE_ARGS..].copy_from_slice(&[
                (&mut plan.round_rows as *mut u32).cast(),
                (&mut plan.capacity as *mut u32).cast(),
                (&mut plan.heavy_atoms as *mut u32).cast(),
                (&mut plan.torsions as *mut u32).cast(),
                (&mut plan.cutoff as *mut f64).cast(),
            ]);
            self.launch_csa_serial(
                stream,
                device_args,
                READ_ONLY_ARGS..DEVICE_ARGS,
                &mut args,
                "cuLaunchKernel(CSA bank update)",
            )
        }

        /// Callers check the entry identity and supply the scalar tail in its ABI order.
        fn launch_csa_serial<const N: usize>(
            &self,
            stream: &CudaStream,
            device_args: [CheckedKernelArgument<'_>; N],
            writable: impl IntoIterator<Item = usize>,
            args: &mut [*mut c_void],
            operation: &'static str,
        ) -> Result<(), CudaError> {
            self.launch_checked_population::<N, false>(
                stream,
                device_args,
                writable,
                args,
                (1, 1),
                operation,
            )
        }

        fn launch_checked_population<const N: usize, const LGA: bool>(
            &self,
            stream: &CudaStream,
            device_args: [CheckedKernelArgument<'_>; N],
            writable: impl IntoIterator<Item = usize>,
            args: &mut [*mut c_void],
            shape: (u32, u32),
            operation: &'static str,
        ) -> Result<(), CudaError> {
            let context = &self.context;
            if !Arc::ptr_eq(context, &stream.context)
                || device_args
                    .iter()
                    .any(|arg| !Arc::ptr_eq(context, arg.owner))
            {
                return Err(CudaError::InvalidInput(if LGA {
                    "different LGA launch contexts"
                } else {
                    "different CSA launch contexts"
                }));
            }
            if writable.into_iter().any(|index| {
                device_args
                    .iter()
                    .enumerate()
                    .any(|(other, arg)| other != index && device_args[index].overlaps(*arg))
            }) {
                return Err(CudaError::InvalidInput(if LGA {
                    "overlapping LGA launch spans"
                } else {
                    "overlapping CSA launch spans"
                }));
            }

            let mut addresses = device_args.map(|arg| arg.start);
            for (arg, ptr) in args[..N].iter_mut().zip(&mut addresses) {
                *arg = (ptr as *mut u64).cast();
            }
            let (grid_x, threads) = shape;
            context.launch_limits.check(grid_x, 1, threads, 0)?;
            context.set_current()?;
            let lease = stream.track_submission(&[self.module_uses()])?;
            for arg in device_args {
                arg.uses.track(&lease);
            }
            // SAFETY: The checked entry takes these device arguments in order.
            // Typed spans, disjoint writes, contexts and lifetimes are validated.
            // Each writer owns its row or the single controller block. The caller
            // orders access on the device.
            check(operation, unsafe {
                (context.driver.launch)(
                    self.handle,
                    grid_x,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    stream.handle,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        }

        pub(crate) fn launch_shortlist(
            &self,
            stream: &CudaStream,
            energies: &CudaBuffer<f32>,
            cells: &CudaBuffer<u32>,
            output: &CudaBuffer<u32>,
        ) -> Result<(), CudaError> {
            use crate::shortlist::{MAX_CANDIDATES, MAX_KEEP};
            let n = energies.len();
            let k = output.len();
            if self.name != "fd_shortlist_f32"
                || !(1..=MAX_CANDIDATES).contains(&n)
                || cells.len() != n
                || !(1..=MAX_KEEP.min(n)).contains(&k)
                || [
                    &stream.context,
                    &energies.context,
                    &cells.context,
                    &output.context,
                ]
                .iter()
                .any(|ctx| !Arc::ptr_eq(&self.context, ctx))
                || cells.ptr == output.ptr
            {
                return Err(CudaError::InvalidInput("invalid shortlist launch"));
            }
            let mut count = n as u32;
            let mut keep = k as u32;
            let mut energies_ptr = energies.ptr;
            let mut cells_ptr = cells.ptr;
            let mut output_ptr = output.ptr;
            let mut args = [
                (&mut energies_ptr as *mut u64).cast(),
                (&mut cells_ptr as *mut u64).cast(),
                (&mut output_ptr as *mut u64).cast(),
                (&mut count as *mut u32).cast(),
                (&mut keep as *mut u32).cast(),
            ];
            self.context.launch_limits.check(1, 1, 128, 512)?;
            self.context.set_current()?;
            stream.track_submission(&[
                self.module_uses(),
                &energies.uses,
                &cells.uses,
                &output.uses,
            ])?;
            // SAFETY: the named kernel takes these three checked, disjoint
            // typed spans and two u32 lengths. The stream tracks all uses.
            check("cuLaunchKernel(shortlist)", unsafe {
                (self.context.driver.launch)(
                    self.handle,
                    1,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream.handle,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_population_diversity(
            &self,
            stream: &CudaStream,
            xyz: &CudaBuffer<f64>,
            rows: &CudaBuffer<u32>,
            ranks: &CudaBuffer<u32>,
            slots: &CudaBuffer<u32>,
            distances: &CudaBuffer<f64>,
            decisions: &CudaBuffer<u32>,
            mut plan: crate::population::DiversityPlan,
            mut count: u32,
        ) -> Result<(), CudaError> {
            let max_rows = rows.len();
            let coordinate_count = |n: usize| {
                n.checked_mul(plan.atoms as usize)
                    .and_then(|n| n.checked_mul(3))
            };
            let logical_coords = coordinate_count(count as usize).ok_or(
                CudaError::InvalidInput("population coordinate count overflow"),
            )?;
            plan.validate(count as usize, logical_coords)?;
            let mut row_capacity = u32::try_from(max_rows)
                .map_err(|_| CudaError::InvalidInput("population capacity overflow"))?;
            if self.name != "fd_population_diversity_f64"
                || count > row_capacity
                || ranks.len() < count as usize
                || coordinate_count(max_rows) != Some(xyz.len())
                || slots.len() < plan.capacity as usize
                || distances.len() < plan.capacity as usize
                || decisions.len() < (count - plan.initial) as usize
                || [
                    &stream.context,
                    &xyz.context,
                    &rows.context,
                    &ranks.context,
                    &slots.context,
                    &distances.context,
                    &decisions.context,
                ]
                .iter()
                .any(|ctx| !Arc::ptr_eq(&self.context, ctx))
            {
                return Err(CudaError::InvalidInput(
                    "invalid population selection launch",
                ));
            }
            let mut mode = plan.mode as u32;
            let mut addresses = [
                xyz.ptr,
                rows.ptr,
                ranks.ptr,
                slots.ptr,
                distances.ptr,
                decisions.ptr,
            ];
            let mut args = [
                (&mut addresses[0] as *mut u64).cast(),
                (&mut addresses[1] as *mut u64).cast(),
                (&mut addresses[2] as *mut u64).cast(),
                (&mut addresses[3] as *mut u64).cast(),
                (&mut addresses[4] as *mut u64).cast(),
                (&mut addresses[5] as *mut u64).cast(),
                (&mut count as *mut u32).cast(),
                (&mut row_capacity as *mut u32).cast(),
                (&mut plan.atoms as *mut u32).cast(),
                (&mut plan.capacity as *mut u32).cast(),
                (&mut plan.initial as *mut u32).cast(),
                (&mut plan.cutoff as *mut f64).cast(),
                (&mut mode as *mut u32).cast(),
            ];
            self.context.launch_limits.check(1, 1, 128, 0)?;
            self.context.set_current()?;
            stream.track_submission(&[
                self.module_uses(),
                &xyz.uses,
                &rows.uses,
                &ranks.uses,
                &slots.uses,
                &distances.uses,
                &decisions.uses,
            ])?;
            // SAFETY: The buffers and dimensions above match the kernel ABI.
            // One block owns all bank updates and the stream tracks every allocation.
            check("cuLaunchKernel(population diversity)", unsafe {
                (self.context.driver.launch)(
                    self.handle,
                    1,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream.handle,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_grid(
            &self,
            stream: &CudaStream,
            grid: &CudaBuffer<f32>,
            header: &CudaBuffer<crate::FdGridHeaderF32>,
            atoms: &CudaBuffer<crate::FdLigandAtomTemplateF32>,
            pairs: &CudaBuffer<crate::FdIntraPairU32>,
            weights: &CudaBuffer<crate::FdVinaWeightsF32>,
            coords: &CudaBuffer<crate::FdVec3F32>,
            out: &CudaBuffer<crate::FdPoseEnergyGradOutF32>,
            grads: &CudaBuffer<crate::FdVec3F32>,
            num_atoms: u32,
            num_pairs: u32,
            num_poses: u32,
            profile: crate::CudaScoringProfile,
            mapping: crate::GridKernelMapping,
            steric: Option<(&CudaBuffer<f32>, &CudaBuffer<f32>)>,
        ) -> Result<(), CudaError> {
            let context = &self.context;
            if self.name != mapping.entry(steric.is_some())? {
                return Err(CudaError::InvalidInput("grid launch ABI mismatch"));
            }
            // Keep the legacy parameter list intact. Only the steric entry
            // reads the trailing lattice and pose-major lambda pointers.
            let (mut rep, mut scale) = if let Some((repulsion, lambdas)) = steric {
                if profile != crate::CudaScoringProfile::Vina
                    || repulsion.len != grid.len
                    || repulsion.ptr == grid.ptr
                    || lambdas.len != num_poses as usize
                    || !Arc::ptr_eq(context, &repulsion.context)
                    || !Arc::ptr_eq(context, &lambdas.context)
                {
                    return Err(CudaError::InvalidInput("invalid steric grid buffers"));
                }
                (repulsion.ptr, lambdas.ptr)
            } else {
                (0, 0)
            };
            let count = (num_atoms as usize)
                .checked_mul(num_poses as usize)
                .ok_or(CudaError::InvalidInput("launch size overflow"))?;
            if num_atoms == 0
                || num_poses == 0
                || header.len != 1
                || weights.len != 1
                || atoms.len < num_atoms as usize
                || pairs.len < (num_pairs as usize).max(1)
                || coords.len < count
                || grads.len < count
                || out.len < num_poses as usize
                || ![
                    &stream.context,
                    &grid.context,
                    &header.context,
                    &atoms.context,
                    &pairs.context,
                    &weights.context,
                    &coords.context,
                    &out.context,
                    &grads.context,
                ]
                .iter()
                .all(|c| Arc::ptr_eq(context, c))
            {
                return Err(CudaError::InvalidInput(
                    "invalid launch buffers or contexts",
                ));
            }
            context.set_current()?;
            let (mut g, mut h, mut a, mut p, mut w, mut x, mut o, mut d) = (
                grid.ptr,
                header.ptr,
                atoms.ptr,
                pairs.ptr,
                weights.ptr,
                coords.ptr,
                out.ptr,
                grads.ptr,
            );
            let (mut na, mut np, mut ns) = (num_atoms, num_pairs, num_poses);
            let mut profile_id = profile as u32;
            let mut args = [
                (&mut g as *mut u64).cast(),
                (&mut h as *mut u64).cast(),
                (&mut a as *mut u64).cast(),
                (&mut p as *mut u64).cast(),
                (&mut w as *mut u64).cast(),
                (&mut x as *mut u64).cast(),
                (&mut o as *mut u64).cast(),
                (&mut d as *mut u64).cast(),
                (&mut na as *mut u32).cast(),
                (&mut np as *mut u32).cast(),
                (&mut ns as *mut u32).cast(),
                (&mut profile_id as *mut u32).cast(),
                (&mut rep as *mut u64).cast(),
                (&mut scale as *mut u64).cast(),
            ];
            let per_block = match mapping {
                crate::GridKernelMapping::ThreadPerPose => 128,
                crate::GridKernelMapping::WarpPerPose => 4,
                crate::GridKernelMapping::BlockPerPose => 1,
            };
            context
                .launch_limits
                .check(num_poses.div_ceil(per_block), 1, 128, 0)?;
            let resources = [
                self.module_uses(),
                &grid.uses,
                &header.uses,
                &atoms.uses,
                &pairs.uses,
                &weights.uses,
                &coords.uses,
                &out.uses,
                &grads.uses,
            ];
            let corrections = steric
                .into_iter()
                .flat_map(|(repulsion, lambdas)| [&repulsion.uses, &lambdas.uses]);
            stream.track_resources(resources.into_iter().chain(corrections))?;
            // SAFETY: Parameters match the grid kernel ABI and the buffers share the
            // current context. The caller supplies the validated grid and its matching
            // header from GpuReceptorGrid and keeps every buffer alive until completion.
            // The sizes for all other validated counts are checked above.
            check("cuLaunchKernel", unsafe {
                (context.driver.launch)(
                    self.handle,
                    num_poses.div_ceil(per_block),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream.handle,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        }
        /// Launch `fd_vina_build_grid_checked_f32` with a 4-byte non-finite atomic flag.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_grid_build_checked(
            &self,
            stream: &CudaStream,
            receptor: &CudaBuffer<crate::FdAtomSiteF32>,
            num_receptor_atoms: u32,
            header: crate::FdGridHeaderF32,
            weights: crate::FdVinaWeightsF32,
            profile_id: u32,
            out: &CudaBuffer<f32>,
            nonfinite_flag: &CudaBuffer<u32>,
        ) -> Result<(), CudaError> {
            let context = &self.context;
            let nodes = (header.nx as usize)
                .checked_mul(header.ny as usize)
                .and_then(|n| n.checked_mul(header.nz as usize))
                .ok_or(CudaError::InvalidInput("grid build size overflow"))?;
            let values = nodes
                .checked_mul(header.num_types as usize)
                .ok_or(CudaError::InvalidInput("grid build size overflow"))?;
            let blocks = u32::try_from(nodes.div_ceil(128))
                .map_err(|_| CudaError::InvalidInput("grid build size overflow"))?;
            if self.name != "fd_vina_build_grid_checked_f32" {
                return Err(CudaError::InvalidInput(
                    "grid build kernel signature mismatch",
                ));
            }
            if nodes == 0
                || header.num_types == 0
                || header.num_types > 19
                || profile_id > 1
                || receptor.len < (num_receptor_atoms as usize).max(1)
                || out.len < values
                || nonfinite_flag.len == 0
                || ![
                    &stream.context,
                    &receptor.context,
                    &out.context,
                    &nonfinite_flag.context,
                ]
                .iter()
                .all(|c| Arc::ptr_eq(context, c))
            {
                return Err(CudaError::InvalidInput(
                    "invalid grid build buffers or contexts",
                ));
            }
            context.set_current()?;
            let (mut n, mut r, mut h, mut w, mut p, mut o) = (
                num_receptor_atoms,
                receptor.ptr,
                header,
                weights,
                profile_id,
                out.ptr,
            );
            let mut nf = nonfinite_flag.ptr;
            let mut args = [
                (&mut n as *mut u32).cast(),
                (&mut r as *mut u64).cast(),
                (&mut h as *mut crate::FdGridHeaderF32).cast(),
                (&mut w as *mut crate::FdVinaWeightsF32).cast(),
                (&mut p as *mut u32).cast(),
                (&mut o as *mut u64).cast(),
                (&mut nf as *mut u64).cast(),
            ];
            context
                .launch_limits
                .check(blocks, header.num_types, 128, 0)?;
            stream.track_submission(&[
                self.module_uses(),
                &receptor.uses,
                &out.uses,
                &nonfinite_flag.uses,
            ])?;
            // SAFETY: Arguments match the checked Rust grid kernel ABI. The receptor
            // holds the declared sites (or a dummy), the output holds num_types * nodes
            // floats, and the flag holds at least one u32. All buffers share the stream's
            // context and are leased through completion.
            check("cuLaunchKernel", unsafe {
                (context.driver.launch)(
                    self.handle,
                    blocks,
                    header.num_types,
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream.handle,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn launch_pair_batch(
            &self,
            stream: &CudaStream,
            left: &CudaBuffer<crate::FdAtomSiteF32>,
            right: &CudaBuffer<crate::FdAtomSiteF32>,
            weights: &CudaBuffer<crate::FdVinaWeightsF32>,
            out: &CudaBuffer<crate::FdPairEvalOutF32>,
            count: u32,
        ) -> Result<(), CudaError> {
            let context = &self.context;
            if count == 0
                || count as usize > left.len
                || count as usize > right.len
                || count as usize > out.len
                || weights.len == 0
                || ![
                    &stream.context,
                    &left.context,
                    &right.context,
                    &weights.context,
                    &out.context,
                ]
                .iter()
                .all(|c| Arc::ptr_eq(context, c))
            {
                return Err(CudaError::InvalidInput(
                    "invalid launch buffers or contexts",
                ));
            }
            context.set_current()?;
            let (mut l, mut r, mut w, mut o, mut n) =
                (left.ptr, right.ptr, weights.ptr, out.ptr, count);
            let mut args = [
                (&mut l as *mut u64).cast(),
                (&mut r as *mut u64).cast(),
                (&mut w as *mut u64).cast(),
                (&mut o as *mut u64).cast(),
                (&mut n as *mut u32).cast(),
            ];
            let blocks = count.div_ceil(256);
            context.launch_limits.check(blocks, 1, 256, 0)?;
            stream.track_submission(&[
                self.module_uses(),
                &left.uses,
                &right.uses,
                &weights.uses,
                &out.uses,
            ])?;
            // SAFETY: arguments match the kernel ABI; resources are live and sized for count.
            check("cuLaunchKernel", unsafe {
                (context.driver.launch)(
                    self.handle,
                    blocks,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream.handle,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        }
        /// The population caller must order cap and pose writes before launch
        /// and check row admission before consuming solver outputs.
        /// `block_incident` is required by, and only by, the two block entries.
        /// Its contents must be the incident-pair CSR of `pairs`.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_local_opt(
            &self,
            stream: &CudaStream,
            grid: &CudaBuffer<f32>,
            header: &CudaBuffer<crate::FdGridHeaderF32>,
            atoms: &CudaBuffer<crate::FdLocalOptAtomF32>,
            joints: &CudaBuffer<crate::FdTorsionJointU32>,
            moving_atoms: &CudaBuffer<u32>,
            pairs: &CudaBuffer<crate::FdIntraPairU32>,
            weights: &CudaBuffer<crate::FdVinaWeightsF32>,
            config: &CudaBuffer<crate::FdLocalOptConfigF32>,
            in_trans: &CudaBuffer<crate::FdVec3F32>,
            in_quat: &CudaBuffer<crate::FdVec4F32>,
            in_torsions: &CudaBuffer<f32>,
            out_trans: &CudaBuffer<crate::FdVec3F32>,
            out_quat: &CudaBuffer<crate::FdVec4F32>,
            out_torsions: &CudaBuffer<f32>,
            out_summary: &CudaBuffer<crate::FdLocalOptSummaryF32>,
            work_coords: &CudaBuffer<crate::FdVec3F32>,
            work_atom_grads: &CudaBuffer<crate::FdVec3F32>,
            work_vecs: &CudaBuffer<f32>,
            work_hessian: &CudaBuffer<f32>,
            num_atoms: u32,
            num_torsions: u32,
            num_pairs: u32,
            num_poses: u32,
            total_moving: usize,
            mapping: crate::GridKernelMapping,
            evaluation_caps: Option<&CudaBuffer<u32>>,
            block_incident: Option<&CudaBuffer<u32>>,
        ) -> Result<(), CudaError> {
            let context = &self.context;
            let block_entry = matches!(
                self.name.as_str(),
                Self::BLOCK_BFGS_ENTRY | Self::BLOCK_LBFGS_ENTRY
            );
            if block_entry != (mapping == crate::GridKernelMapping::BlockPerPose)
                || block_entry != block_incident.is_some()
                || block_incident.is_some_and(|incident| {
                    crate::local_opt::block_incident_len(num_atoms as usize, num_pairs as usize)
                        != Some(incident.len)
                        || !Arc::ptr_eq(context, &incident.context)
                })
            {
                return Err(CudaError::InvalidInput(
                    "invalid block local opt entry, mapping or incident pairs",
                ));
            }
            if (self.name == Self::POPULATION_SOLVE_ENTRY) != evaluation_caps.is_some()
                || evaluation_caps.is_some_and(|caps| {
                    mapping != crate::GridKernelMapping::ThreadPerPose
                        || caps.len == 0
                        || caps.len != num_poses as usize
                        || !Arc::ptr_eq(context, &caps.context)
                })
            {
                return Err(CudaError::InvalidInput(
                    "invalid population solve entry, mapping or evaluation caps",
                ));
            }
            let dim = 6usize
                .checked_add(num_torsions as usize)
                .ok_or(CudaError::InvalidInput("local opt dimension overflow"))?;
            let atom_work = (num_atoms as usize)
                .checked_mul(num_poses as usize)
                .ok_or(CudaError::InvalidInput("local opt atom work overflow"))?;
            let tor_work = (num_torsions as usize)
                .checked_mul(num_poses as usize)
                .ok_or(CudaError::InvalidInput("local opt torsion work overflow"))?;
            let vec_work = (num_poses as usize)
                .checked_mul(8)
                .and_then(|n| n.checked_mul(dim))
                .ok_or(CudaError::InvalidInput("local opt vector work overflow"))?;
            let hess_work = crate::local_opt::local_opt_aux_stride(dim)
                .and_then(|n| n.checked_mul(num_poses as usize))
                .ok_or(CudaError::InvalidInput("local opt hessian work overflow"))?;
            if num_atoms == 0
                || num_poses == 0
                || header.len != 1
                || weights.len != 1
                || config.len != 1
                || atoms.len < num_atoms as usize
                || joints.len < (num_torsions as usize).max(1)
                || moving_atoms.len < total_moving.max(1)
                || pairs.len < (num_pairs as usize).max(1)
                || in_trans.len < num_poses as usize
                || in_quat.len < num_poses as usize
                || in_torsions.len < tor_work.max(1)
                || out_trans.len < num_poses as usize
                || out_quat.len < num_poses as usize
                || out_torsions.len < tor_work.max(1)
                || out_summary.len < num_poses as usize
                || work_coords.len < atom_work
                || work_atom_grads.len < atom_work
                || work_vecs.len < vec_work
                || work_hessian.len < hess_work
                || ![
                    &stream.context,
                    &grid.context,
                    &header.context,
                    &atoms.context,
                    &joints.context,
                    &moving_atoms.context,
                    &pairs.context,
                    &weights.context,
                    &config.context,
                    &in_trans.context,
                    &in_quat.context,
                    &in_torsions.context,
                    &out_trans.context,
                    &out_quat.context,
                    &out_torsions.context,
                    &out_summary.context,
                    &work_coords.context,
                    &work_atom_grads.context,
                    &work_vecs.context,
                    &work_hessian.context,
                ]
                .iter()
                .all(|c| Arc::ptr_eq(context, c))
            {
                return Err(CudaError::InvalidInput(
                    "invalid local opt launch buffers or contexts",
                ));
            }
            context.set_current()?;
            let (
                mut p_grid,
                mut p_hdr,
                mut p_atoms,
                mut p_joints,
                mut p_moving,
                mut p_pairs,
                mut p_weights,
                mut p_cfg,
                mut p_in_t,
                mut p_in_q,
                mut p_in_tor,
                mut p_out_t,
                mut p_out_q,
                mut p_out_tor,
                mut p_out_sum,
                mut p_wcoords,
                mut p_wgrads,
                mut p_wvecs,
                mut p_whess,
            ) = (
                grid.ptr,
                header.ptr,
                atoms.ptr,
                joints.ptr,
                moving_atoms.ptr,
                pairs.ptr,
                weights.ptr,
                config.ptr,
                in_trans.ptr,
                in_quat.ptr,
                in_torsions.ptr,
                out_trans.ptr,
                out_quat.ptr,
                out_torsions.ptr,
                out_summary.ptr,
                work_coords.ptr,
                work_atom_grads.ptr,
                work_vecs.ptr,
                work_hessian.ptr,
            );
            let (mut na, mut nt, mut np, mut nposes) =
                (num_atoms, num_torsions, num_pairs, num_poses);
            const LEGACY_ARG_COUNT: usize = 23;
            let mut args: [*mut c_void; LEGACY_ARG_COUNT + 1] = [
                (&mut p_grid as *mut u64).cast(),
                (&mut p_hdr as *mut u64).cast(),
                (&mut p_atoms as *mut u64).cast(),
                (&mut p_joints as *mut u64).cast(),
                (&mut p_moving as *mut u64).cast(),
                (&mut p_pairs as *mut u64).cast(),
                (&mut p_weights as *mut u64).cast(),
                (&mut p_cfg as *mut u64).cast(),
                (&mut p_in_t as *mut u64).cast(),
                (&mut p_in_q as *mut u64).cast(),
                (&mut p_in_tor as *mut u64).cast(),
                (&mut p_out_t as *mut u64).cast(),
                (&mut p_out_q as *mut u64).cast(),
                (&mut p_out_tor as *mut u64).cast(),
                (&mut p_out_sum as *mut u64).cast(),
                (&mut p_wcoords as *mut u64).cast(),
                (&mut p_wgrads as *mut u64).cast(),
                (&mut p_wvecs as *mut u64).cast(),
                (&mut p_whess as *mut u64).cast(),
                (&mut na as *mut u32).cast(),
                (&mut nt as *mut u32).cast(),
                (&mut np as *mut u32).cast(),
                (&mut nposes as *mut u32).cast(),
                std::ptr::null_mut(),
            ];
            let (blocks, block_size) = local_opt_launch_shape(
                &self.name,
                mapping,
                num_poses,
                context.multiprocessor_count,
                context.launch_limits,
            )?;
            let lease = stream.track_submission(&[
                self.module_uses(),
                &grid.uses,
                &header.uses,
                &atoms.uses,
                &joints.uses,
                &moving_atoms.uses,
                &pairs.uses,
                &weights.uses,
                &config.uses,
                &in_trans.uses,
                &in_quat.uses,
                &in_torsions.uses,
                &out_trans.uses,
                &out_quat.uses,
                &out_torsions.uses,
                &out_summary.uses,
                &work_coords.uses,
                &work_atom_grads.uses,
                &work_vecs.uses,
                &work_hessian.uses,
            ])?;
            // The entry checks above make these two trailing arrays exclusive.
            let mut p_trailing;
            let args = if let Some(trailing) = evaluation_caps.or(block_incident) {
                trailing.uses.track(&lease);
                p_trailing = trailing.ptr;
                args[LEGACY_ARG_COUNT] = (&mut p_trailing as *mut u64).cast();
                &mut args[..]
            } else {
                &mut args[..LEGACY_ARG_COUNT]
            };
            // SAFETY: The local opt entries share the first 23 parameters. Only the checked
            // population solve entry receives the appended per-pose cap array, and only the
            // checked block entries receive the appended incident-pair CSR. Every buffer
            // belongs to the active context and has the checked length, including work_hessian
            // sized by FD_LOCAL_OPT_AUX_STRIDE. All uses are tracked through stream completion.
            // The caller validated the optimizer config for the selected variant.
            check("cuLaunchKernel", unsafe {
                (context.driver.launch)(
                    self.handle,
                    blocks,
                    1,
                    1,
                    block_size,
                    1,
                    1,
                    0,
                    stream.handle,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        }
    }

    impl<T: CudaValue> CudaBuffer<T> {
        fn kernel_argument(&self) -> (u64, &Arc<CudaContext>, &ResourceUses) {
            (self.ptr, &self.context, &self.uses)
        }

        fn checked_kernel_argument(
            &self,
            count: u32,
        ) -> Result<CheckedKernelArgument<'_>, CudaError> {
            self.checked_kernel_argument_at(0, count)
        }

        fn checked_kernel_argument_at(
            &self,
            offset: u32,
            count: u32,
        ) -> Result<CheckedKernelArgument<'_>, CudaError> {
            const SPAN_ERROR: CudaError =
                CudaError::InvalidInput("invalid kernel argument buffer span");
            let end = offset.checked_add(count).ok_or(SPAN_ERROR)? as usize;
            let end_bytes = end
                .checked_mul(mem::size_of::<T>())
                .filter(|&bytes| bytes <= isize::MAX as usize)
                .ok_or(SPAN_ERROR)?;
            if self.len < end
                || self.ptr == 0
                || !self.ptr.is_multiple_of(mem::align_of::<T>() as u64)
            {
                return Err(SPAN_ERROR);
            }
            let end = self.ptr.checked_add(end_bytes as u64).ok_or(SPAN_ERROR)?;
            // The checked end address also bounds this offset.
            let start = self.ptr + (offset as usize * mem::size_of::<T>()) as u64;
            Ok(CheckedKernelArgument {
                start,
                end,
                owner: &self.context,
                uses: &self.uses,
            })
        }
    }

    impl CudaFunction {
        pub(crate) fn launch_ragged_local_opt(
            &self,
            stream: &CudaStream,
            grid: &crate::grid::GpuGridBufferLease,
            buffers: &crate::cross_ligand::RaggedDeviceBuffers,
        ) -> Result<(), CudaError> {
            let context = &self.context;
            let num_poses = u32::try_from(buffers.poses.len)
                .map_err(|_| CudaError::InvalidInput("ragged local opt pose count exceeds u32"))?;
            let n = num_poses as usize;
            if self.name != crate::cross_ligand::RAGGED_LOCAL_OPT_ENTRY
                || n == 0
                || grid.header().len != 1
                || buffers.weights.len != 1
                || buffers.in_trans.len != n
                || buffers.in_quat.len != n
                || buffers.out_trans.len != n
                || buffers.out_quat.len != n
                || buffers.out_summary.len != n
                || !Arc::ptr_eq(context, &stream.context)
            {
                return Err(CudaError::InvalidInput("invalid ragged local opt launch"));
            }
            let device_args = [
                grid.values().kernel_argument(),
                grid.header().kernel_argument(),
                buffers.atoms.kernel_argument(),
                buffers.joints.kernel_argument(),
                buffers.moving_atoms.kernel_argument(),
                buffers.pairs.kernel_argument(),
                buffers.weights.kernel_argument(),
                buffers.configs.kernel_argument(),
                buffers.in_trans.kernel_argument(),
                buffers.in_quat.kernel_argument(),
                buffers.in_torsions.kernel_argument(),
                buffers.out_trans.kernel_argument(),
                buffers.out_quat.kernel_argument(),
                buffers.out_torsions.kernel_argument(),
                buffers.out_summary.kernel_argument(),
                buffers.work_coords.kernel_argument(),
                buffers.work_atom_grads.kernel_argument(),
                buffers.work_vecs.kernel_argument(),
                buffers.work_hessian.kernel_argument(),
                buffers.poses.kernel_argument(),
            ];
            self.launch_pose_count(stream, device_args, num_poses, 128)
        }

        pub(crate) fn launch_ragged_mc(
            &self,
            stream: &CudaStream,
            grid: &crate::grid::GpuGridBufferLease,
            base: &crate::cross_ligand::RaggedDeviceBuffers,
            mc: &crate::cross_ligand::resident::ResidentBuffers,
        ) -> Result<(), CudaError> {
            let n = u32::try_from(base.poses.len)
                .map_err(|_| CudaError::InvalidInput("ragged chain count exceeds u32"))?;
            if self.name != crate::cross_ligand::resident::ENTRY
                || n == 0
                || mc.states.len != n as usize
                || grid.header().len != 1
                || base.weights.len != 1
                || mc.configs.len != base.configs.len
            {
                return Err(CudaError::InvalidInput("invalid ragged MC launch"));
            }
            let device_args = [
                grid.values().kernel_argument(),
                grid.header().kernel_argument(),
                base.atoms.kernel_argument(),
                base.joints.kernel_argument(),
                base.moving_atoms.kernel_argument(),
                base.pairs.kernel_argument(),
                base.weights.kernel_argument(),
                mc.configs.kernel_argument(),
                mc.states.kernel_argument(),
                mc.cur_t.kernel_argument(),
                mc.cur_q.kernel_argument(),
                mc.cur_tor.kernel_argument(),
                mc.best_t.kernel_argument(),
                mc.best_q.kernel_argument(),
                mc.best_tor.kernel_argument(),
                base.in_trans.kernel_argument(),
                base.in_quat.kernel_argument(),
                base.in_torsions.kernel_argument(),
                base.out_trans.kernel_argument(),
                base.out_quat.kernel_argument(),
                base.out_torsions.kernel_argument(),
                base.out_summary.kernel_argument(),
                base.work_coords.kernel_argument(),
                base.work_atom_grads.kernel_argument(),
                base.work_vecs.kernel_argument(),
                base.work_hessian.kernel_argument(),
                base.poses.kernel_argument(),
            ];
            self.launch_pose_count(stream, device_args, n, 4)
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_direct(
            &self,
            stream: &CudaStream,
            receptor: &CudaBuffer<crate::FdAtomSiteF32>,
            atoms: &CudaBuffer<crate::FdLigandAtomTemplateF32>,
            pairs: &CudaBuffer<crate::FdIntraPairU32>,
            coords: &CudaBuffer<crate::FdVec3F32>,
            weights: &CudaBuffer<crate::FdVinaWeightsF32>,
            params: &CudaBuffer<crate::direct::FdDirectConfig>,
            output: &CudaBuffer<crate::FdPoseEnergyGradOutF32>,
            config: crate::direct::FdDirectConfig,
        ) -> Result<(), CudaError> {
            let poses = u32::try_from(output.len())
                .map_err(|_| CudaError::InvalidInput("direct pose count exceeds u32"))?;
            if self.name != "fd_direct_pose_energy_f32"
                || poses == 0
                || params.len() != 1
                || weights.len() != 1
                || receptor.len() != config.receptors as usize
                || atoms.len() != config.atoms as usize
                || pairs.len() != (config.pairs as usize).max(1)
                || atoms.len().checked_mul(output.len()) != Some(coords.len())
            {
                return Err(CudaError::InvalidInput(
                    "invalid direct scoring launch spans",
                ));
            }
            self.launch_pose_count(
                stream,
                [
                    receptor.kernel_argument(),
                    atoms.kernel_argument(),
                    pairs.kernel_argument(),
                    coords.kernel_argument(),
                    weights.kernel_argument(),
                    params.kernel_argument(),
                    output.kernel_argument(),
                ],
                poses,
                1,
            )
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_vina127(
            &self,
            stream: &CudaStream,
            begin: &CudaEvent,
            models: &[crate::vina127_abi::Model],
            rows: &[crate::vina127_abi::Start],
            map: &CudaBuffer<f64>,
            small: &CudaBuffer<f32>,
            tables: &CudaBuffer<f64>,
            starts: &CudaBuffer<crate::vina127_abi::Start>,
            banks: &CudaBuffer<crate::vina127_abi::Bank>,
            config: &CudaBuffer<crate::vina127_abi::Model>,
            mapping: crate::vina127::Mapping,
        ) -> Result<(), CudaError> {
            use crate::vina127_abi::{ATOMS, BEST_ONLY, MIXED_MAPS, TABLE, TYPES};
            let n = starts.len();
            if self.name != mapping.symbol()
                || !(1..=fd_scoring::vina127::MAX_BATCH_CHAINS).contains(&n)
                || banks.len() != n
                || rows.len() != n
                || config.len() != models.len()
                || rows.iter().any(|r| r.model >= models.len() as u64)
                || models.iter().any(|m| {
                    !m.nodes.iter().all(|d| (2..=513).contains(d))
                        || m.flags & !(MIXED_MAPS | BEST_ONLY) != 0
                        || m.table_count as usize * TABLE != tables.len()
                        || m.site.iter().enumerate().any(|(i, &[ty, degree])| {
                            (ty != u32::MAX
                                && ty as usize
                                    + m.nodes.iter().fold(1usize, |n, &d| n * d as usize)
                                    > if m.flags & MIXED_MAPS == 0 {
                                        map.len()
                                    } else {
                                        small.len()
                                    })
                                || degree as usize >= ATOMS
                                || m.neighbors[..degree as usize].iter().any(|row| {
                                    row[i] as usize >= ATOMS * m.table_count as usize
                                        || row[i] as usize % ATOMS >= m.atoms as usize
                                })
                        })
                })
                || tables.len() > TYPES * TYPES * TABLE
            {
                return Err(CudaError::InvalidInput(
                    "invalid Vina reference launch spans",
                ));
            }
            config.copy_from_slice(models)?;
            starts.copy_from_slice(rows)?;
            begin.record(stream)?;
            self.launch_counted(
                stream,
                [
                    config.kernel_argument(),
                    map.kernel_argument(),
                    small.kernel_argument(),
                    tables.kernel_argument(),
                    starts.kernel_argument(),
                    banks.kernel_argument(),
                ],
                n as u32,
                1,
                mapping.threads(),
            )
        }

        fn launch_pose_count<const N: usize>(
            &self,
            stream: &CudaStream,
            device_args: [(u64, &Arc<CudaContext>, &ResourceUses); N],
            count: u32,
            items_per_block: u32,
        ) -> Result<(), CudaError> {
            self.launch_counted(stream, device_args, count, items_per_block, 128)
        }

        fn launch_counted<const N: usize>(
            &self,
            stream: &CudaStream,
            device_args: [(u64, &Arc<CudaContext>, &ResourceUses); N],
            mut count: u32,
            items_per_block: u32,
            threads: u32,
        ) -> Result<(), CudaError> {
            let context = &self.context;
            if !Arc::ptr_eq(context, &stream.context)
                || !device_args
                    .iter()
                    .all(|(_, owner, _)| Arc::ptr_eq(context, owner))
            {
                return Err(CudaError::InvalidInput("different CUDA launch contexts"));
            }
            let mut pointers = device_args.map(|(ptr, _, _)| ptr);
            let mut args: Vec<*mut c_void> = pointers
                .iter_mut()
                .map(|ptr| (ptr as *mut u64).cast())
                .collect();
            args.push((&mut count as *mut u32).cast());
            let blocks = count.div_ceil(items_per_block);
            context.set_current()?;
            let uses: Vec<_> = std::iter::once(self.module_uses())
                .chain(device_args.into_iter().map(|(_, _, resource)| resource))
                .collect();
            context.launch_limits.check(blocks, 1, threads, 0)?;
            stream.track_submission(&uses)?;
            // SAFETY: the named kernel takes the device pointers above followed
            // by a u32 pose count. The caller checks each span and the
            // workspace allocates/uploads those exact arrays. All buffers are
            // in this context and the caller retains them until completion.
            check("cuLaunchKernel", unsafe {
                (context.driver.launch)(
                    self.handle,
                    blocks,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    stream.handle,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        }
    }

    struct McLaunchGeometry {
        atom_scratch: usize,
        blocks: u32,
        threads: u32,
        shared_bytes: u32,
    }

    impl McChunkMode {
        fn symbol(self) -> &'static str {
            match self {
                Self::Legacy => "fd_vina_mc_chunk_f32",
                Self::Steric => "fd_vina_steric_mc_chunk_f32",
                Self::Exchange => "fd_vina_steric_exchange_f32",
                Self::Warp4Opt00 => "fd_vina_mc_chunk_warp_opt00_f32",
                Self::Warp1 | Self::Warp2 | Self::Warp4 | Self::Warp8 => {
                    "fd_vina_mc_chunk_warp_f32"
                }
            }
        }

        fn validate_specialization(
            self,
            config: &crate::FdMcConfigF32,
            staged: bool,
        ) -> Result<(), CudaError> {
            if self == Self::Warp4Opt00
                && (!staged
                    || config.optimizer_variant != 0
                    || config.opt.profile_id != crate::CudaScoringProfile::Vina as u32
                    || config.opt.lbfgs_history & crate::mc::ORDERED_PAIR_FLAG == 0
                    || config
                        .max_init_attempts
                        .checked_add(config.chunk_steps)
                        .is_none())
            {
                return Err(CudaError::InvalidInput("invalid staged Vina OPT00 launch"));
            }
            Ok(())
        }

        fn geometry(self, num_atoms: u32, num_chains: u32) -> Result<McLaunchGeometry, CudaError> {
            use std::mem::{align_of, size_of};
            const ATOM_BYTES: u32 = size_of::<crate::FdLocalOptAtomF32>() as u32;
            const VEC3_BYTES: u32 = size_of::<crate::FdVec3F32>() as u32;
            const _: () = {
                assert!(ATOM_BYTES == 32 && align_of::<crate::FdLocalOptAtomF32>() <= 16);
                assert!(VEC3_BYTES == 16 && align_of::<crate::FdVec3F32>() <= 16);
            };

            // Only these full-warp block sizes are supported by the MC entry points.
            let warps = self.warps_per_block();
            let blocks = num_chains.div_ceil(warps);
            if num_atoms == 0 || blocks == 0 || blocks > i32::MAX as u32 {
                return Err(CudaError::InvalidInput(
                    "invalid MC chunk launch dimensions",
                ));
            }
            if matches!(self, Self::Steric | Self::Exchange) && num_chains != 16 {
                return Err(CudaError::InvalidInput(
                    "steric MC requires exactly 16 slots",
                ));
            }
            let shared_bytes = if !matches!(self, Self::Legacy | Self::Steric | Self::Exchange)
                && num_atoms <= 64
            {
                // Contiguous atoms, then per-warp coordinates, then per-warp gradients.
                num_atoms
                    .checked_mul(warps * 2 * VEC3_BYTES + ATOM_BYTES)
                    .ok_or(CudaError::InvalidInput(
                        "MC chunk shared memory size overflow",
                    ))?
            } else {
                0
            };
            // Only K3a with its full dynamic shared layout can accept the
            // two one-element ABI placeholders instead of global scratch.
            let atom_scratch = crate::mc::mc_atom_scratch(
                num_chains as usize,
                num_atoms as usize,
                self == Self::Warp4Opt00 && shared_bytes != 0,
            )
            .ok_or(CudaError::InvalidInput("mc atom work overflow"))?;
            Ok(McLaunchGeometry {
                atom_scratch,
                blocks,
                threads: warps * crate::coop_dispatch::CUDA_WARP_SIZE,
                shared_bytes,
            })
        }
    }

    pub(crate) struct CudaMcKernel {
        function: CudaFunction,
        mode: McChunkMode,
    }

    impl CudaMcKernel {
        pub(crate) fn load(
            context: &Arc<CudaContext>,
            mode: McChunkMode,
        ) -> Result<Self, CudaError> {
            Ok(Self {
                function: context.function(mode.symbol())?,
                mode,
            })
        }

        pub(crate) fn select(&mut self, mode: McChunkMode) -> Result<(), CudaError> {
            if self.mode != mode {
                *self = Self::load(&self.function.context, mode)?;
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn launch_mc_chunk(
            &self,
            stream: &CudaStream,
            grid: &CudaBuffer<f32>,
            repulsion: Option<&CudaBuffer<f32>>,
            observations: Option<&crate::mc::steric::observation::ObservationBuffers>,
            exchange: Option<&crate::mc::steric::exchange::Buffers>,
            config: &crate::FdMcConfigF32,
            header: &CudaBuffer<crate::FdGridHeaderF32>,
            atoms: &CudaBuffer<crate::FdLocalOptAtomF32>,
            joints: &CudaBuffer<crate::FdTorsionJointU32>,
            moving_atoms: &CudaBuffer<u32>,
            pairs: &CudaBuffer<crate::FdIntraPairU32>,
            weights: &CudaBuffer<crate::FdVinaWeightsF32>,
            mc_config: &CudaBuffer<crate::FdMcConfigF32>,
            chain_states: &CudaBuffer<crate::FdMcChainStateF32>,
            cur_trans: &CudaBuffer<crate::FdVec3F32>,
            cur_quat: &CudaBuffer<crate::FdVec4F32>,
            cur_torsions: &CudaBuffer<f32>,
            best_trans: &CudaBuffer<crate::FdVec3F32>,
            best_quat: &CudaBuffer<crate::FdVec4F32>,
            best_torsions: &CudaBuffer<f32>,
            trial_in_trans: &CudaBuffer<crate::FdVec3F32>,
            trial_in_quat: &CudaBuffer<crate::FdVec4F32>,
            trial_in_torsions: &CudaBuffer<f32>,
            trial_out_trans: &CudaBuffer<crate::FdVec3F32>,
            trial_out_quat: &CudaBuffer<crate::FdVec4F32>,
            trial_out_torsions: &CudaBuffer<f32>,
            trial_out_summary: &CudaBuffer<crate::FdLocalOptSummaryF32>,
            work_coords: &CudaBuffer<crate::FdVec3F32>,
            work_atom_grads: &CudaBuffer<crate::FdVec3F32>,
            work_vecs: &CudaBuffer<f32>,
            work_hessian: &CudaBuffer<f32>,
            // Experimental deferred ordered pair-gradient staging and the
            // torsion plan. Bound together, only for an ordered OPT-00 warp
            // launch; every other mode passes None and the warp entry sees
            // null pointers it never dereferences.
            ordered: Option<(&CudaBuffer<f32>, &CudaBuffer<u32>)>,
            num_atoms: u32,
            num_torsions: u32,
            num_pairs: u32,
            num_chains: u32,
            total_moving: usize,
        ) -> Result<(), CudaError> {
            self.mode
                .validate_specialization(config, ordered.is_some())?;
            let context = &self.function.context;
            let dim = 6usize
                .checked_add(num_torsions as usize)
                .ok_or(CudaError::InvalidInput("mc dimension overflow"))?;
            let geometry = self.mode.geometry(num_atoms, num_chains)?;
            let atom_work = geometry.atom_scratch;
            let tor_work = (num_torsions as usize)
                .checked_mul(num_chains as usize)
                .ok_or(CudaError::InvalidInput("mc torsion work overflow"))?;
            let vec_work = (num_chains as usize)
                .checked_mul(8)
                .and_then(|n| n.checked_mul(dim))
                .ok_or(CudaError::InvalidInput("mc vector work overflow"))?;
            let hess_work = crate::local_opt::local_opt_aux_stride(dim)
                .and_then(|n| n.checked_mul(num_chains as usize))
                .ok_or(CudaError::InvalidInput("mc hessian work overflow"))?;
            let nc = num_chains as usize;
            let (p_log, mut p_angles) = if let Some(x) = exchange {
                if observations.is_some()
                    || config.chunk_steps > 1
                    || x.thresholds.len != nc
                    || x.outcomes.len != nc
                    || !Arc::ptr_eq(context, &x.thresholds.context)
                    || !Arc::ptr_eq(context, &x.outcomes.context)
                {
                    return Err(CudaError::InvalidInput("invalid steric exchange buffers"));
                }
                (x.thresholds.ptr, x.outcomes.ptr)
            } else if let Some(log) = observations {
                let (count, angles) = crate::mc::steric::observation::shape(
                    config.chunk_steps,
                    config.max_init_attempts,
                    num_torsions as usize,
                )?;
                if self.mode != McChunkMode::Steric
                    || log.entries.len < count
                    || log.angles.len < angles.max(1)
                    || !Arc::ptr_eq(context, &log.entries.context)
                    || !Arc::ptr_eq(context, &log.angles.context)
                {
                    return Err(CudaError::InvalidInput(
                        "invalid steric observation buffers",
                    ));
                }
                (log.entries.ptr, log.angles.ptr)
            } else {
                (0, 0)
            };
            if (self.mode == McChunkMode::Exchange) != exchange.is_some()
                || matches!(self.mode, McChunkMode::Steric | McChunkMode::Exchange)
                    != repulsion.is_some()
                || repulsion.is_some_and(|r| {
                    r.len != grid.len || r.ptr == grid.ptr || !Arc::ptr_eq(context, &r.context)
                })
                || num_atoms == 0
                || num_chains == 0
                || header.len != 1
                || weights.len != 1
                || mc_config.len != 1
                || atoms.len < num_atoms as usize
                || joints.len < (num_torsions as usize).max(1)
                || moving_atoms.len < total_moving.max(1)
                || pairs.len < (num_pairs as usize).max(1)
                || chain_states.len < nc
                || cur_trans.len < nc
                || cur_quat.len < nc
                || cur_torsions.len < tor_work.max(1)
                || best_trans.len < nc
                || best_quat.len < nc
                || best_torsions.len < tor_work.max(1)
                || trial_in_trans.len < nc
                || trial_in_quat.len < nc
                || trial_in_torsions.len < tor_work.max(1)
                || trial_out_trans.len < nc
                || trial_out_quat.len < nc
                || trial_out_torsions.len < tor_work.max(1)
                || trial_out_summary.len < nc
                || work_coords.len < atom_work
                || work_atom_grads.len < atom_work
                || work_vecs.len < vec_work
                || work_hessian.len < hess_work
                || ![
                    &stream.context,
                    &grid.context,
                    &header.context,
                    &atoms.context,
                    &joints.context,
                    &moving_atoms.context,
                    &pairs.context,
                    &weights.context,
                    &mc_config.context,
                    &chain_states.context,
                    &cur_trans.context,
                    &cur_quat.context,
                    &cur_torsions.context,
                    &best_trans.context,
                    &best_quat.context,
                    &best_torsions.context,
                    &trial_in_trans.context,
                    &trial_in_quat.context,
                    &trial_in_torsions.context,
                    &trial_out_trans.context,
                    &trial_out_quat.context,
                    &trial_out_torsions.context,
                    &trial_out_summary.context,
                    &work_coords.context,
                    &work_atom_grads.context,
                    &work_vecs.context,
                    &work_hessian.context,
                ]
                .iter()
                .all(|c| Arc::ptr_eq(context, c))
            {
                return Err(CudaError::InvalidInput(
                    "invalid mc chunk launch buffers or contexts",
                ));
            }
            // The ordered buffers are additional device memory, not a substitute
            // for any live optimizer state. Check the full per-chain staging
            // product and the plan length, their contexts, and that each is a
            // distinct allocation from every buffer the kernel writes or reads.
            if let Some((stage, plan)) = ordered {
                let needed = crate::mc::ordered_pair_stage_elements(nc, num_pairs as usize)
                    .ok_or(CudaError::InvalidInput("mc pair stage overflow"))?;
                let plan_words = crate::mc::torsion_plan_words(num_torsions as usize, total_moving)
                    .ok_or(CudaError::InvalidInput("mc torsion plan overflow"))?;
                let buffers = [
                    grid.ptr,
                    header.ptr,
                    atoms.ptr,
                    joints.ptr,
                    moving_atoms.ptr,
                    pairs.ptr,
                    weights.ptr,
                    mc_config.ptr,
                    chain_states.ptr,
                    cur_trans.ptr,
                    cur_quat.ptr,
                    cur_torsions.ptr,
                    best_trans.ptr,
                    best_quat.ptr,
                    best_torsions.ptr,
                    trial_in_trans.ptr,
                    trial_in_quat.ptr,
                    trial_in_torsions.ptr,
                    trial_out_trans.ptr,
                    trial_out_quat.ptr,
                    trial_out_torsions.ptr,
                    trial_out_summary.ptr,
                    work_coords.ptr,
                    work_atom_grads.ptr,
                    work_vecs.ptr,
                    work_hessian.ptr,
                ];
                let aliased = buffers.contains(&stage.ptr)
                    || buffers.contains(&plan.ptr)
                    || stage.ptr == plan.ptr;
                if !matches!(
                    self.mode,
                    McChunkMode::Warp1
                        | McChunkMode::Warp2
                        | McChunkMode::Warp4
                        | McChunkMode::Warp4Opt00
                        | McChunkMode::Warp8
                ) || repulsion.is_some()
                    || observations.is_some()
                    || exchange.is_some()
                    || stage.len < needed
                    || plan.len < plan_words
                    || aliased
                    || !Arc::ptr_eq(context, &stage.context)
                    || !Arc::ptr_eq(context, &plan.context)
                {
                    return Err(CudaError::InvalidInput(
                        "invalid ordered pair gradient staging or torsion plan buffer",
                    ));
                }
            }
            context.set_current()?;
            let (
                mut p_grid,
                mut p_hdr,
                mut p_atoms,
                mut p_joints,
                mut p_moving,
                mut p_pairs,
                mut p_weights,
                mut p_cfg,
                mut p_states,
                mut p_cur_t,
                mut p_cur_q,
                mut p_cur_tor,
                mut p_best_t,
                mut p_best_q,
                mut p_best_tor,
                mut p_tin_t,
                mut p_tin_q,
                mut p_tin_tor,
                mut p_tout_t,
                mut p_tout_q,
                mut p_tout_tor,
                mut p_tout_sum,
                mut p_wcoords,
                mut p_wgrads,
                mut p_wvecs,
                mut p_whess,
            ) = (
                grid.ptr,
                header.ptr,
                atoms.ptr,
                joints.ptr,
                moving_atoms.ptr,
                pairs.ptr,
                weights.ptr,
                mc_config.ptr,
                chain_states.ptr,
                cur_trans.ptr,
                cur_quat.ptr,
                cur_torsions.ptr,
                best_trans.ptr,
                best_quat.ptr,
                best_torsions.ptr,
                trial_in_trans.ptr,
                trial_in_quat.ptr,
                trial_in_torsions.ptr,
                trial_out_trans.ptr,
                trial_out_quat.ptr,
                trial_out_torsions.ptr,
                trial_out_summary.ptr,
                work_coords.ptr,
                work_atom_grads.ptr,
                work_vecs.ptr,
                work_hessian.ptr,
            );
            let (mut na, mut nt, mut np, mut nchains) =
                (num_atoms, num_torsions, num_pairs, num_chains);
            // Parameter 31 is the repulsion grid for the two steric entries and
            // the deferred ordered staging pointer for the warp entry. The
            // checks above make those cases mutually exclusive, and the entries
            // that declare neither never read this slot.
            let mut p_tail0 = repulsion
                .map(|r| r.ptr)
                .or_else(|| ordered.map(|(stage, _)| stage.ptr))
                .unwrap_or(0);
            // Parameter 32 is the steric or exchange log pointer, and for the
            // warp entry the torsion plan. Those are mutually exclusive too,
            // and without ordered buffers a warp launch passes null here.
            let mut p_tail1 = ordered.map_or(p_log, |(_, plan)| plan.ptr);
            let mut args = [
                (&mut p_grid as *mut u64).cast(),
                (&mut p_hdr as *mut u64).cast(),
                (&mut p_atoms as *mut u64).cast(),
                (&mut p_joints as *mut u64).cast(),
                (&mut p_moving as *mut u64).cast(),
                (&mut p_pairs as *mut u64).cast(),
                (&mut p_weights as *mut u64).cast(),
                (&mut p_cfg as *mut u64).cast(),
                (&mut p_states as *mut u64).cast(),
                (&mut p_cur_t as *mut u64).cast(),
                (&mut p_cur_q as *mut u64).cast(),
                (&mut p_cur_tor as *mut u64).cast(),
                (&mut p_best_t as *mut u64).cast(),
                (&mut p_best_q as *mut u64).cast(),
                (&mut p_best_tor as *mut u64).cast(),
                (&mut p_tin_t as *mut u64).cast(),
                (&mut p_tin_q as *mut u64).cast(),
                (&mut p_tin_tor as *mut u64).cast(),
                (&mut p_tout_t as *mut u64).cast(),
                (&mut p_tout_q as *mut u64).cast(),
                (&mut p_tout_tor as *mut u64).cast(),
                (&mut p_tout_sum as *mut u64).cast(),
                (&mut p_wcoords as *mut u64).cast(),
                (&mut p_wgrads as *mut u64).cast(),
                (&mut p_wvecs as *mut u64).cast(),
                (&mut p_whess as *mut u64).cast(),
                (&mut na as *mut u32).cast(),
                (&mut nt as *mut u32).cast(),
                (&mut np as *mut u32).cast(),
                (&mut nchains as *mut u32).cast(),
                (&mut p_tail0 as *mut u64).cast(),
                (&mut p_tail1 as *mut u64).cast(),
                (&mut p_angles as *mut u64).cast(),
            ];
            context.launch_limits.check(
                geometry.blocks,
                1,
                geometry.threads,
                geometry.shared_bytes,
            )?;
            let resources = [
                self.function.module_uses(),
                &grid.uses,
                &header.uses,
                &atoms.uses,
                &joints.uses,
                &moving_atoms.uses,
                &pairs.uses,
                &weights.uses,
                &mc_config.uses,
                &chain_states.uses,
                &cur_trans.uses,
                &cur_quat.uses,
                &cur_torsions.uses,
                &best_trans.uses,
                &best_quat.uses,
                &best_torsions.uses,
                &trial_in_trans.uses,
                &trial_in_quat.uses,
                &trial_in_torsions.uses,
                &trial_out_trans.uses,
                &trial_out_quat.uses,
                &trial_out_torsions.uses,
                &trial_out_summary.uses,
                &work_coords.uses,
                &work_atom_grads.uses,
                &work_vecs.uses,
                &work_hessian.uses,
            ];
            let log_uses = observations
                .into_iter()
                .flat_map(|log| [&log.entries.uses, &log.angles.uses]);
            stream.track_resources(
                resources
                    .into_iter()
                    .chain(repulsion.map(|r| &r.uses))
                    .chain(
                        ordered
                            .into_iter()
                            .flat_map(|(stage, plan)| [&stage.uses, &plan.uses]),
                    )
                    .chain(log_uses)
                    .chain(
                        exchange
                            .into_iter()
                            .flat_map(|x| [&x.thresholds.uses, &x.outcomes.uses]),
                    ),
            )?;
            // SAFETY: Exchange takes checked f64 thresholds and u32 receipts
            // in place of Steric's log pointers. A warp launch may instead pass
            // checked per-chain staging floats for deferred ordered pair
            // gradients and a checked torsion plan in the first two trailing
            // slots; the kernel reads them only under the private ordered
            // policy bit. Only these modes read the trailing pointers. The
            // paired
            // lattice matches the hard header. The host config just enqueued on
            // this stream determines both checked log strides, or both pointers
            // are null. Every buffer shares the context and is leased through
            // stream completion. The bound mode determines the launch shape.
            check("cuLaunchKernel", unsafe {
                (context.driver.launch)(
                    self.function.handle,
                    geometry.blocks,
                    1,
                    1,
                    geometry.threads,
                    1,
                    1,
                    geometry.shared_bytes,
                    stream.handle,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        }
    }
    impl Drop for CudaDriver {
        fn drop(&mut self) {
            // SAFETY: the handle belongs to this driver and all calls have ended.
            unsafe {
                dlclose(self.handle);
            }
        }
    }

    #[cfg(test)]
    mod mc_launch_tests {
        use super::*;

        #[test]
        fn specialized_mc_refuses_mismatched_launch_contracts() {
            let mode = McChunkMode::Warp4Opt00;
            let mut config = crate::FdMcConfigF32::default();
            config.opt.lbfgs_history = crate::mc::ORDERED_PAIR_FLAG;
            config.max_init_attempts = 4;
            mode.validate_specialization(&config, true).unwrap();
            assert!(mode.validate_specialization(&config, false).is_err());
            for bad in 0..4 {
                let mut other = config;
                match bad {
                    0 => other.opt.lbfgs_history = 0,
                    1 => other.opt.profile_id = crate::CudaScoringProfile::Vinardo as u32,
                    2 => other.optimizer_variant = 1,
                    _ => other.chunk_steps = u32::MAX,
                }
                assert!(mode.validate_specialization(&other, true).is_err());
            }
        }

        #[test]
        fn mc_launch_geometry_matches_each_entry_and_shared_layout() {
            let cases = [
                (McChunkMode::Legacy, 3, 128, 0),
                (McChunkMode::Warp1, 9, 32, 4096),
                (McChunkMode::Warp2, 5, 64, 6144),
                (McChunkMode::Warp4, 3, 128, 10240),
                (McChunkMode::Warp4Opt00, 3, 128, 10240),
                (McChunkMode::Warp8, 2, 256, 18432),
            ];
            for (mode, blocks, threads, bytes_at_64) in cases {
                let expected_symbol = match mode {
                    McChunkMode::Legacy => "fd_vina_mc_chunk_f32",
                    McChunkMode::Warp4Opt00 => "fd_vina_mc_chunk_warp_opt00_f32",
                    _ => "fd_vina_mc_chunk_warp_f32",
                };
                assert_eq!(mode.symbol(), expected_symbol);
                for (atoms, bytes) in [(1, bytes_at_64 / 64), (64, bytes_at_64), (65, 0)] {
                    let g = mode.geometry(atoms, 9).unwrap();
                    let shared_only = mode == McChunkMode::Warp4Opt00 && atoms <= 64;
                    assert_eq!(
                        g.atom_scratch,
                        if shared_only { 1 } else { 9 * atoms as usize }
                    );
                    assert_eq!(
                        (g.blocks, g.threads, g.shared_bytes),
                        (blocks, threads, bytes)
                    );
                }
            }
        }

        #[test]
        fn mc_launch_geometry_rejects_invalid_dimensions() {
            for mode in [McChunkMode::Steric, McChunkMode::Exchange] {
                assert_eq!(mode.geometry(64, 16).unwrap().atom_scratch, 1024);
            }
            assert!(McChunkMode::Warp4Opt00
                .geometry(64, u32::MAX / 64 + 1)
                .is_err());
            let steric = McChunkMode::Steric;
            assert_eq!(steric.symbol(), "fd_vina_steric_mc_chunk_f32");
            let launch = steric.geometry(64, 16).unwrap();
            assert_eq!(
                (launch.blocks, launch.threads, launch.shared_bytes),
                (4, 128, 0)
            );
            for count in [0, 1, 15, 17, u32::MAX] {
                assert!(steric.geometry(64, count).is_err());
            }
            let mode = McChunkMode::Warp1;
            assert!(mode.geometry(1, 0).is_err());
            assert!(mode.geometry(0, 1).is_err());
            let max_blocks = i32::MAX as u32;
            assert!(mode.geometry(1, max_blocks + 1).is_err());
            assert_eq!(mode.geometry(1, max_blocks).unwrap().blocks, max_blocks);
            assert_eq!(
                McChunkMode::Legacy.geometry(1, u32::MAX).unwrap().blocks,
                1 << 30
            );
        }
    }
}
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub use linux::CudaContext;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) use linux::{
    ad4_grid_opt00, ad4_grid_pose, build_ad4_grid, evaluate_atom_rows, CudaBuffer, CudaDriver,
    CudaEvent, CudaFunction, CudaHostPinned, CudaMcKernel, CudaStream,
};

/// Explicitly load the driver, initialize it and enumerate hardware.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub fn probe_cuda_devices() -> Result<Vec<CudaDeviceInfo>, CudaError> {
    CudaDriver::load()?.devices()
}
#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
pub fn probe_cuda_devices() -> Result<Vec<CudaDeviceInfo>, CudaError> {
    Err(CudaError::DriverLibraryUnavailable)
}

#[cfg(test)]
mod launch_limits_tests {
    use super::*;

    #[test]
    fn checks_all_kernel_dimensions_and_dynamic_memory() {
        let limits = CudaLaunchLimits {
            max_threads_per_block: 256,
            max_block_x: 128,
            max_grid_x: 4,
            max_grid_y: 2,
            max_shared_bytes: 8192,
        };
        assert!(limits.check(4, 2, 128, 8192).is_ok());
        for (x, y, threads, shared) in [
            (5, 1, 32, 0),
            (1, 3, 32, 0),
            (1, 1, 129, 0),
            (1, 1, 32, 8193),
            (0, 1, 32, 0),
            (1, 0, 32, 0),
            (1, 1, 0, 0),
        ] {
            assert!(matches!(
                limits.check(x, y, threads, shared),
                Err(CudaError::LaunchLimit(_))
            ));
        }
        let constrained = CudaLaunchLimits {
            max_threads_per_block: 32,
            ..limits
        };
        assert!(constrained.check(1, 1, 33, 0).is_err());
    }
}
