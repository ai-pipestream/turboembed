use std::ffi::{c_char, c_int};
use std::ptr;

use super::field;

// HailoRT, which the library links, for what the tests check from the
// caller's side.
#[repr(C)]
#[derive(Clone, Copy)]
struct HailoDeviceId {
    id: [c_char; 32],
}

unsafe extern "C" {
    fn hailo_scan_devices(params: *mut std::ffi::c_void, ids: *mut HailoDeviceId, len: *mut usize) -> c_int;
}

/// The device ids HailoRT scans, as it prints them: a PCIe device's BDF.
pub(super) fn scanned() -> Vec<String> {
    let mut ids = [HailoDeviceId { id: [0; 32] }; 32];
    let mut n = ids.len();
    let rc = unsafe { hailo_scan_devices(ptr::null_mut(), ids.as_mut_ptr(), &mut n) };
    // HAILO_DRIVER_NOT_INSTALLED: no driver, so nothing is scanned.
    if rc == 64 {
        return Vec::new();
    }
    assert_eq!(rc, 0, "hailo_scan_devices");
    ids[..n].iter().map(|d| field(&d.id)).collect()
}

/// The architecture label the PCI device id of a scanned device gives,
/// read from sysfs: 1e60:45c4 is a Hailo-10H; 1e60:2864 is a Hailo-8 or a
/// Hailo-8L, which only the device tells apart.
pub(super) fn labels_by_pci_id(bdf: &str) -> Option<&'static [&'static str]> {
    let dir = format!("/sys/bus/pci/devices/{bdf}");
    let read = |f: &str| std::fs::read_to_string(format!("{dir}/{f}")).ok().map(|s| s.trim().to_owned());
    match (read("vendor")?.as_str(), read("device")?.as_str()) {
        ("0x1e60", "0x45c4") => Some(&["hailo10h"]),
        ("0x1e60", "0x2864") => Some(&["hailo8", "hailo8l"]),
        _ => None,
    }
}
