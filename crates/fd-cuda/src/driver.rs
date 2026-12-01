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
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::mem;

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

    pub struct CudaDriver {
        handle: *mut c_void,
        init: Init,
        version: Version,
        count: Count,
        device: Device,
        name: Name,
        memory: Memory,
        attribute: Attribute,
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
            };
            mem::forget(library);
            Ok(driver)
        }
        pub fn devices(&self) -> Result<Vec<CudaDeviceInfo>, CudaError> {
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
            // SAFETY: all function pointers have CUDA's declared ABI, the library is
            // live, and each output pointer references valid writable storage.
            unsafe {
                check("cuInit", (self.init)(0))?;
                let mut version = 0;
                check("cuDriverGetVersion", (self.version)(&mut version))?;
                let mut count = 0;
                check("cuDeviceGetCount", (self.count)(&mut count))?;
                if count <= 0 {
                    return Err(CudaError::NoDevices);
                }
                let mut devices = Vec::new();
                for ordinal in 0..count {
                    let mut device = 0;
                    check("cuDeviceGet", (self.device)(&mut device, ordinal))?;
                    let mut name = [0 as c_char; 256];
                    check(
                        "cuDeviceGetName",
                        (self.name)(name.as_mut_ptr(), name.len() as i32, device),
                    )?;
                    // Force termination even if a faulty driver does not provide it.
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
                    devices.push(CudaDeviceInfo {
                        ordinal,
                        name,
                        total_memory_bytes: memory,
                        compute_major: attribute(75)?,
                        compute_minor: attribute(76)?,
                        multiprocessor_count: attribute(16)?,
                        driver_version: version,
                    });
                }
                Ok(devices)
            }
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
}
#[cfg(target_os = "linux")]
pub use linux::CudaDriver;

/// Explicitly load the driver, initialize it and enumerate hardware.
#[cfg(target_os = "linux")]
pub fn probe_cuda_devices() -> Result<Vec<CudaDeviceInfo>, CudaError> {
    CudaDriver::load()?.devices()
}
#[cfg(not(target_os = "linux"))]
pub fn probe_cuda_devices() -> Result<Vec<CudaDeviceInfo>, CudaError> {
    Err(CudaError::DriverLibraryUnavailable)
}
