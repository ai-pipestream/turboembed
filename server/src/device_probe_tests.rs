// SPDX-License-Identifier: Apache-2.0

use super::{Named, Runtime, linked, resolve};
use crate::config::Device;
use std::sync::atomic::{AtomicU32, Ordering};
use turbo::backend::{refuse, turbo_backend};
use turbo::{status, turbo_device_info, turbo_error};

static PROBES: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" fn count_two(out: *mut u32, _err: *mut turbo_error) -> i32 {
    unsafe { *out = 2 };
    status::OK
}

unsafe extern "C" fn info(ordinal: u32, out: *mut turbo_device_info, err: *mut turbo_error) -> i32 {
    if ordinal == 1 {
        return unsafe { refuse(err, status::DEVICE_UNAVAILABLE, "ordinal 1 failed enumeration") };
    }
    if PROBES.fetch_add(1, Ordering::Relaxed) == 0 {
        return unsafe { (turbo::cpu::BACKEND.device_info)(ordinal, out, err) };
    }
    unsafe { refuse(err, status::OUT_OF_MEMORY, "ordinal 0 live probe failed") }
}

static NPU: turbo_backend =
    turbo_backend { name: c"npu".as_ptr(), device_count: count_two, device_info: info, ..turbo::cpu::BACKEND };

#[test]
fn resolve_uses_enumeration_when_a_live_probe_fails() {
    let rt = unsafe { Runtime::with_test_backends(&[&NPU, &turbo::cpu::BACKEND]) }.unwrap();
    assert_eq!(rt.device_info(0).unwrap_err().code, status::OUT_OF_MEMORY);

    let named = |name| resolve(&rt, Device::Named(Named::parse(name).unwrap()), 0);
    assert_eq!(named("cpu").unwrap(), 1);
    let missing = named("npu:1").unwrap_err();
    assert_eq!(missing.code, status::DEVICE_UNAVAILABLE);
    assert!(missing.message.contains("ordinal 1 failed enumeration"), "{}", missing.message);

    let position = resolve(&rt, Device::Position(1), 0);
    if linked() == ["npu", "cpu"] {
        assert_eq!(position.unwrap(), 1);
    } else {
        // The fixture lists no devices for any other linked accelerator.
        let shifted = position.unwrap_err();
        assert_eq!(shifted.code, status::DEVICE_NOT_FOUND);
        assert!(shifted.message.contains("device numbers have moved"), "{}", shifted.message);
    }
    assert_eq!(PROBES.load(Ordering::Relaxed), 2);
}
