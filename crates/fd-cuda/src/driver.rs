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
    Warp1,
    Warp2,
    Warp4,
    Warp8,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl McChunkMode {
    pub(crate) fn warps_per_block(self) -> u32 {
        match self {
            Self::Legacy | Self::Warp4 => 4,
            Self::Warp1 => 1,
            Self::Warp2 => 2,
            Self::Warp8 => 8,
        }
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[allow(clippy::arc_with_non_send_sync)] // Arc is required for resource ownership; handles remain thread-affine.
mod linux {
    use super::*;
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

        pub(crate) fn drain(&self) -> bool {
            if self.has_pending_work() {
                let _ = self.synchronize();
            }
            !self.has_pending_work()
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
                submissions_stopped: Cell::new(false),
                drain_epoch: Cell::new(0),
                retired: RefCell::default(),
                module: OnceCell::new(),
                _thread: PhantomData,
            })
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
    pub struct CudaFunction {
        context: Arc<CudaContext>,
        handle: *mut c_void,
        name: String,
    }
    impl CudaFunction {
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
        u32,
        crate::direct::FdDirectConfig,
        crate::ad4::abi::Site,
        crate::ad4::abi::Params,
        crate::ad4::abi::AtomResult,
        crate::ferrum::abi::Site,
        crate::ferrum::abi::Neighbor,
        crate::ferrum::abi::AtomResult,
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
        crate::FdMcChainStateF32
    );
    /// Each per-atom kernel fixes its parameter/output ABI and module symbol.
    pub(crate) trait ScoringSite: CudaValue {
        type Parameters: CudaValue;
        type Row: CudaValue + Default;
        const ENTRY: &'static str;
        fn receptor_count(params: Self::Parameters) -> usize;
    }
    impl ScoringSite for crate::ferrum::abi::Site {
        type Parameters = u32;
        type Row = crate::ferrum::abi::AtomResult;
        const ENTRY: &'static str = "fd_ferrum_s0_atoms_f32";
        fn receptor_count(count: u32) -> usize {
            count as usize
        }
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
        edges: &[crate::ferrum::abi::Neighbor],
        params: S::Parameters,
    ) -> Result<Vec<S::Row>, CudaError> {
        let count = u32::try_from(ligand.len())
            .map_err(|_| CudaError::InvalidInput("ligand length exceeds u32"))?;
        if count == 0
            || receptor.is_empty()
            || S::receptor_count(params) != receptor.len()
            || offsets.len() != ligand.len() + 1
            || offsets.first() != Some(&0)
            || offsets.last().map(|&v| v as usize) != Some(edges.len())
            || offsets.windows(2).any(|w| w[0] > w[1])
            || edges.iter().any(|e| e.atom >= count)
        {
            return Err(CudaError::InvalidInput("invalid per-atom scoring spans"));
        }
        let ctx = &session.context;
        let stream = CudaStream::create(ctx.clone())?;
        let function = ctx.function(S::ENTRY)?;
        let rec = CudaBuffer::from_slice(ctx, receptor)?;
        let lig = CudaBuffer::from_slice(ctx, ligand)?;
        let starts = CudaBuffer::from_slice(ctx, offsets)?;
        let neighbors = CudaBuffer::from_slice(ctx, edges)?;
        let config = CudaBuffer::from_slice(ctx, &[params])?;
        let output = CudaBuffer::<S::Row>::alloc(ctx.clone(), ligand.len())?;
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
        let mut rows = vec![S::Row::default(); ligand.len()];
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
        #[allow(dead_code)]
        pub fn is_empty(&self) -> bool {
            self.len == 0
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
            })
        }
        pub fn copy_to_slice(&self, values: &mut [T]) -> Result<(), CudaError> {
            if values.len() > self.len {
                return Err(CudaError::InvalidInput("copy exceeds buffer"));
            }
            self.context.set_current()?;
            // SAFETY: all bit patterns of the sealed record types are valid, and size is bounded.
            check("cuMemcpyDtoH_v2", unsafe {
                (self.context.driver.dtoh)(
                    values.as_mut_ptr().cast(),
                    self.ptr,
                    mem::size_of_val(values),
                )
            })
        }
        pub fn copy_from_pinned_async(
            &self,
            src: &CudaHostPinned<T>,
            len: usize,
            stream: &CudaStream,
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
            src.ensure_idle()?;
            self.context.set_current()?;
            stream.track_submission(&[&self.uses, &src.uses])?;
            // SAFETY: `src` is page-locked CUDA host memory with at least `len` elements,
            // device buffer holds at least `len` elements, and stream shares context.
            check("cuMemcpyHtoDAsync_v2", unsafe {
                (self.context.driver.htod_async)(self.ptr, src.ptr.cast(), bytes, stream.handle)
            })
        }
        pub fn copy_to_pinned_async(
            &self,
            dst: &mut CudaHostPinned<T>,
            len: usize,
            stream: &CudaStream,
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
            dst.ensure_idle()?;
            self.context.set_current()?;
            stream.track_submission(&[&self.uses, &dst.uses])?;
            // SAFETY: `dst` is page-locked CUDA host memory with at least `len` elements,
            // all bit patterns of sealed `CudaValue` types are valid, and both allocations
            // remain leased until completion is confirmed.
            check("cuMemcpyDtoHAsync_v2", unsafe {
                (self.context.driver.dtoh_async)(dst.ptr.cast(), self.ptr, bytes, stream.handle)
            })
        }
    }
    impl<T: CudaValue> Drop for CudaBuffer<T> {
        fn drop(&mut self) {
            self.context
                .retire(&mut self.uses, Allocation::Device(self.ptr));
        }
    }
    impl CudaFunction {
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
        ) -> Result<(), CudaError> {
            let context = &self.context;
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
            ];
            let per_block = match mapping {
                crate::GridKernelMapping::ThreadPerPose => 128,
                crate::GridKernelMapping::WarpPerPose => 4,
                crate::GridKernelMapping::BlockPerPose => 1,
            };
            context
                .launch_limits
                .check(num_poses.div_ceil(per_block), 1, 128, 0)?;
            stream.track_submission(&[
                self.module_uses(),
                &grid.uses,
                &header.uses,
                &atoms.uses,
                &pairs.uses,
                &weights.uses,
                &coords.uses,
                &out.uses,
                &grads.uses,
            ])?;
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
        ) -> Result<(), CudaError> {
            let context = &self.context;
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
            let mut args = [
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
            ];
            let block_size = 128u32;
            let per_block = match mapping {
                crate::GridKernelMapping::ThreadPerPose => 128u32,
                crate::GridKernelMapping::WarpPerPose => 4u32,
                crate::GridKernelMapping::BlockPerPose => 1,
            };
            let blocks = num_poses.div_ceil(per_block);
            context.launch_limits.check(blocks, 1, block_size, 0)?;
            stream.track_submission(&[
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
            // SAFETY: Parameters match the shared ABI of every fd_vina_local_opt_*_thread_f32
            // entry point (this function handle is one of them). Every buffer belongs to the
            // active context and has the checked length, including work_hessian sized with the
            // kernel's FD_LOCAL_OPT_AUX_STRIDE rule; the caller keeps all buffers alive until
            // stream synchronization completes. Variant fields of the config were validated.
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

        fn launch_pose_count<const N: usize>(
            &self,
            stream: &CudaStream,
            device_args: [(u64, &Arc<CudaContext>, &ResourceUses); N],
            mut count: u32,
            items_per_block: u32,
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
            const THREADS: u32 = 128;
            let blocks = count.div_ceil(items_per_block);
            context.set_current()?;
            let uses: Vec<_> = std::iter::once(self.module_uses())
                .chain(device_args.into_iter().map(|(_, _, resource)| resource))
                .collect();
            context.launch_limits.check(blocks, 1, THREADS, 0)?;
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
                    THREADS,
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
        blocks: u32,
        threads: u32,
        shared_bytes: u32,
    }

    impl McChunkMode {
        fn symbol(self) -> &'static str {
            match self {
                Self::Legacy => "fd_vina_mc_chunk_f32",
                Self::Warp1 | Self::Warp2 | Self::Warp4 | Self::Warp8 => {
                    "fd_vina_mc_chunk_warp_f32"
                }
            }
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
            let shared_bytes = if self != Self::Legacy && num_atoms <= 64 {
                // Contiguous atoms, then per-warp coordinates, then per-warp gradients.
                num_atoms
                    .checked_mul(warps * 2 * VEC3_BYTES + ATOM_BYTES)
                    .ok_or(CudaError::InvalidInput(
                        "MC chunk shared memory size overflow",
                    ))?
            } else {
                0
            };
            Ok(McLaunchGeometry {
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
            num_atoms: u32,
            num_torsions: u32,
            num_pairs: u32,
            num_chains: u32,
            total_moving: usize,
        ) -> Result<(), CudaError> {
            let context = &self.function.context;
            let dim = 6usize
                .checked_add(num_torsions as usize)
                .ok_or(CudaError::InvalidInput("mc dimension overflow"))?;
            let atom_work = (num_atoms as usize)
                .checked_mul(num_chains as usize)
                .ok_or(CudaError::InvalidInput("mc atom work overflow"))?;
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
            if num_atoms == 0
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
            let geometry = self.mode.geometry(num_atoms, num_chains)?;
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
            ];
            context.launch_limits.check(
                geometry.blocks,
                1,
                geometry.threads,
                geometry.shared_bytes,
            )?;
            stream.track_submission(&[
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
            ])?;
            // SAFETY: Both MC entry points share this ABI. The bound mode supplies the
            // matching block geometry and shared memory, every buffer shares the active
            // context and satisfies checked stride bounds, and callers synchronize the
            // stream before reading/releasing buffers.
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
        fn mc_launch_geometry_matches_each_entry_and_shared_layout() {
            let cases = [
                (McChunkMode::Legacy, 3, 128, 0),
                (McChunkMode::Warp1, 9, 32, 4096),
                (McChunkMode::Warp2, 5, 64, 6144),
                (McChunkMode::Warp4, 3, 128, 10240),
                (McChunkMode::Warp8, 2, 256, 18432),
            ];
            for (mode, blocks, threads, bytes_at_64) in cases {
                let expected_symbol = if mode == McChunkMode::Legacy {
                    "fd_vina_mc_chunk_f32"
                } else {
                    "fd_vina_mc_chunk_warp_f32"
                };
                assert_eq!(mode.symbol(), expected_symbol);
                for (atoms, bytes) in [(1, bytes_at_64 / 64), (64, bytes_at_64), (65, 0)] {
                    let g = mode.geometry(atoms, 9).unwrap();
                    assert_eq!(
                        (g.blocks, g.threads, g.shared_bytes),
                        (blocks, threads, bytes)
                    );
                }
            }
        }

        #[test]
        fn mc_launch_geometry_rejects_invalid_dimensions() {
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
    evaluate_atom_rows, CudaBuffer, CudaDriver, CudaEvent, CudaFunction, CudaHostPinned,
    CudaMcKernel, CudaStream,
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
