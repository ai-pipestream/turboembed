//! Verify that backend enumeration and device probe failures reach callers
//! instead of disappearing into log warnings behind `DEVICE_NOT_FOUND`.

use super::*;
use std::ffi::c_char;

unsafe extern "C" fn count_one(out: *mut u32, _err: *mut turbo_error) -> i32 {
    unsafe { *out = 1 };
    status::OK
}

unsafe extern "C" fn count_zero(out: *mut u32, _err: *mut turbo_error) -> i32 {
    unsafe { *out = 0 };
    status::OK
}

unsafe extern "C" fn count_old_driver(_out: *mut u32, err: *mut turbo_error) -> i32 {
    unsafe {
        backend::refuse(
            err,
            status::DEVICE_UNAVAILABLE,
            "the driver runs CUDA 11.8, older than the 12.6 runtime this build linked",
        )
    }
}

unsafe extern "C" fn info_oom(_ordinal: u32, _out: *mut turbo_device_info, err: *mut turbo_error) -> i32 {
    unsafe { backend::refuse(err, status::OUT_OF_MEMORY, "cudaMemGetInfo: cudaErrorMemoryAllocation: out of memory") }
}

fn empty_runtime(warnings: &RuntimeWarnings) -> Runtime {
    let desc = warnings.runtime_desc();
    Runtime {
        log: desc.log,
        log_user_data: desc.log_user_data as usize,
        devices: Vec::new(),
        probe_failures: Vec::new(),
        tune_cache: tuning::Cache::default(),
    }
}

#[test]
fn device_info_failure_turns_lookup_into_device_unavailable_with_reason() {
    static OOM_CUDA: backend::turbo_backend = backend::turbo_backend {
        name: c"cuda".as_ptr() as *const c_char,
        device_count: count_one,
        device_info: info_oom,
        ..crate::cpu::BACKEND
    };
    let warnings = RuntimeWarnings::new();
    let mut inner = empty_runtime(&warnings);
    inner.enumerate_backends(&[&OOM_CUDA, &crate::cpu::BACKEND]).unwrap();

    assert_eq!(inner.devices.len(), 1);
    assert_eq!(inner.devices[0].backend.name(), "cpu");

    let e = inner.backend_device("cuda").unwrap_err();
    assert_eq!(e.code, status::DEVICE_UNAVAILABLE, "{e:?}");
    assert!(e.message.contains("no cuda device is listed among 1"), "{e:?}");
    assert!(e.message.contains("cudaMemGetInfo: cudaErrorMemoryAllocation: out of memory"), "{e:?}");

    let (_, select_why) = runtime_api::select(&inner, TURBO_TASK_EMBED).unwrap();
    assert!(select_why.contains("a CPU is never selected"), "{select_why}");
    assert!(select_why.contains("cudaMemGetInfo: cudaErrorMemoryAllocation: out of memory"), "{select_why}");

    let mut rt = turbo_runtime { magic: RUNTIME_MAGIC, inner: Arc::new(inner) };
    let api_err = unsafe { runtime_backend_device(&mut rt, "cuda") }.unwrap_err();
    assert_eq!(api_err, e);
    assert!(unsafe { runtime_device_probe_failure(&mut rt, "cuda", 4096) }.unwrap().is_none());
    let recorded = unsafe { runtime_probe_failure(&mut rt, "cuda") }.unwrap().unwrap();
    assert_eq!(
        unsafe { runtime_device_probe_failure(&mut rt, "cuda", 0) }.unwrap().as_deref(),
        Some(recorded.as_str())
    );
    assert!(recorded.contains("cudaMemGetInfo: cudaErrorMemoryAllocation: out of memory"), "{recorded}");
    assert!(warnings.snapshot().iter().any(|w| w.contains("cudaMemGetInfo")));
}

#[test]
fn device_count_failure_turns_lookup_into_device_unavailable_with_reason() {
    static OLD_DRIVER: backend::turbo_backend = backend::turbo_backend {
        name: c"cuda".as_ptr() as *const c_char,
        device_count: count_old_driver,
        ..crate::cpu::BACKEND
    };
    let warnings = RuntimeWarnings::new();
    let mut inner = empty_runtime(&warnings);
    inner.enumerate_backends(&[&OLD_DRIVER, &crate::cpu::BACKEND]).unwrap();

    let e = inner.backend_device("cuda").unwrap_err();
    assert_eq!(e.code, status::DEVICE_UNAVAILABLE, "{e:?}");
    assert!(e.message.contains("the driver runs CUDA 11.8"), "{e:?}");
    assert!(inner.device_probe_failure("cuda", 4096).unwrap().contains("the driver runs CUDA 11.8"));
    assert!(inner.device_probe_failure("cpu", 0).is_none());
}

#[test]
fn zero_devices_without_failure_stays_device_not_found() {
    static EMPTY_CUDA: backend::turbo_backend = backend::turbo_backend {
        name: c"cuda".as_ptr() as *const c_char,
        device_count: count_zero,
        ..crate::cpu::BACKEND
    };
    let warnings = RuntimeWarnings::new();
    let mut inner = empty_runtime(&warnings);
    inner.enumerate_backends(&[&EMPTY_CUDA, &crate::cpu::BACKEND]).unwrap();

    assert!(inner.probe_failure("cuda").is_none());
    let e = inner.backend_device("cuda").unwrap_err();
    assert_eq!(e.code, status::DEVICE_NOT_FOUND, "{e:?}");
    assert_eq!(e.message, "no cuda device is listed among 1");
}

#[test]
fn lookup_only_reports_the_requested_ordinals_probe() {
    unsafe extern "C" fn count(out: *mut u32, _err: *mut turbo_error) -> i32 {
        unsafe { *out = 4 };
        status::OK
    }
    unsafe extern "C" fn info(ordinal: u32, out: *mut turbo_device_info, err: *mut turbo_error) -> i32 {
        if ordinal == 0 || ordinal == 3 {
            let rc = unsafe { (crate::cpu::BACKEND.device_info)(0, out, err) };
            if rc == status::OK {
                unsafe { (*out).ordinal = ordinal };
            }
            return rc;
        }
        unsafe { backend::refuse(err, status::DEVICE_UNAVAILABLE, &format!("ordinal {ordinal} failed")) }
    }
    static PARTIAL: backend::turbo_backend = backend::turbo_backend {
        name: c"cuda".as_ptr(),
        device_count: count,
        device_info: info,
        ..crate::cpu::BACKEND
    };
    let warnings = RuntimeWarnings::new();
    let mut inner = empty_runtime(&warnings);
    inner.enumerate_backends(&[&PARTIAL]).unwrap();
    assert_eq!(inner.backend_device("cuda"), Ok(0));
    assert_eq!(inner.named_device("cuda"), Ok(0));
    assert_eq!(inner.named_device("cuda:0"), Ok(0));
    assert_eq!(inner.named_device("cuda:3"), Ok(1));
    assert_eq!(inner.named_device("cuda:4").unwrap_err().code, status::DEVICE_NOT_FOUND);
    for ordinal in [0, 3] {
        assert_eq!(inner.device_probe_failure("cuda", ordinal), None);
    }
    for ordinal in [1, 2] {
        let expected = format!("cuda backend, device_info: ordinal {ordinal} failed");
        assert_eq!(inner.device_probe_failure("cuda", ordinal), Some(expected.as_str()));
        let err = inner.named_device(&format!("cuda:{ordinal}")).unwrap_err();
        assert_eq!(err.code, status::DEVICE_UNAVAILABLE);
        assert!(err.message.contains(&expected), "{err:?}");
    }
}

#[test]
fn device_identity_survives_a_live_probe_failure() {
    use std::sync::atomic::{AtomicU32, Ordering};

    static CALLS: AtomicU32 = AtomicU32::new(0);
    unsafe extern "C" fn count_two(out: *mut u32, _err: *mut turbo_error) -> i32 {
        unsafe { *out = 2 };
        status::OK
    }

    unsafe extern "C" fn info(ordinal: u32, out: *mut turbo_device_info, err: *mut turbo_error) -> i32 {
        if ordinal == 1 {
            return unsafe { backend::refuse(err, status::DEVICE_UNAVAILABLE, "ordinal 1 failed enumeration") };
        }
        if CALLS.fetch_add(1, Ordering::Relaxed) == 0 {
            return unsafe { (crate::cpu::BACKEND.device_info)(ordinal, out, err) };
        }
        unsafe { info_oom(ordinal, out, err) }
    }

    static TRANSIENT: backend::turbo_backend = backend::turbo_backend {
        name: c"cuda".as_ptr(),
        device_count: count_two,
        device_info: info,
        ..crate::cpu::BACKEND
    };
    let warnings = RuntimeWarnings::new();
    let mut inner = empty_runtime(&warnings);
    inner.enumerate_backends(&[&TRANSIENT, &crate::cpu::BACKEND]).unwrap();
    let mut rt = turbo_runtime { magic: RUNTIME_MAGIC, inner: Arc::new(inner) };
    let mut out: turbo_device_info = unsafe { std::mem::zeroed() };
    out.struct_size = size_of::<turbo_device_info>() as u32;
    let mut err = turbo_error::empty();
    assert_eq!(unsafe { turbo_runtime_device_info(&mut rt, 0, &mut out, &mut err) }, status::OUT_OF_MEMORY);
    assert_eq!(unsafe { runtime_device_identity(&mut rt, 0) }, Ok(("cuda", 0)));
    assert_eq!(unsafe { runtime_device_identity(&mut rt, 1) }, Ok(("cpu", 0)));
    assert_eq!(unsafe { runtime_device_identity(&mut rt, 2) }.unwrap_err().code, status::INVALID_ARGUMENT);
    assert!(
        unsafe { runtime_device_probe_failure(&mut rt, "cuda", 1) }
            .unwrap()
            .unwrap()
            .contains("ordinal 1 failed enumeration")
    );
    assert_eq!(CALLS.load(Ordering::Relaxed), 2);
}
