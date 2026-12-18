//! Free device memory for Level Zero GPUs.
//!
//! On Linux, Intel's `libze_intel_gpu.so.1` closes its render-node file
//! descriptor twice during `zesInit`. In a multithreaded process another
//! thread can receive that descriptor number in between and have its owned
//! file or socket closed underneath it, tripping Rust's IO-safety abort on
//! drop. Linux therefore skips `zesInit` and queries free VRAM directly from
//! the DRM `xe` or `i915` kernel driver on the device's render node (the same
//! ioctl Sysman calls). Other platforms keep Sysman.

use super::ze;

#[cfg(target_os = "linux")]
mod platform {
    use std::fs::File;
    use std::os::fd::AsRawFd;
    use std::path::{Path, PathBuf};

    use super::ze;

    const DRM_IOCTL_XE_DEVICE_QUERY: libc::Ioctl = 0xc028_6440u32 as libc::Ioctl;
    const DRM_XE_DEVICE_QUERY_MEM_REGIONS: u32 = 1;
    const DRM_XE_MEM_REGION_CLASS_VRAM: u16 = 1;

    const DRM_IOCTL_I915_QUERY: libc::Ioctl = 0xc010_6479u32 as libc::Ioctl;
    const DRM_I915_QUERY_MEMORY_REGIONS: u64 = 4;
    const I915_MEMORY_CLASS_DEVICE: u16 = 1;

    /// Cap on kernel query response buffers to prevent runaway allocation.
    const MAX_QUERY_BYTES: usize = 64 * 1024;

    #[repr(C)]
    struct XeDeviceQuery {
        extensions: u64,
        query: u32,
        size: u32,
        data: u64,
        reserved: [u64; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct XeMemRegion {
        mem_class: u16,
        instance: u16,
        min_page_size: u32,
        total_size: u64,
        used: u64,
        cpu_visible_size: u64,
        cpu_visible_used: u64,
        reserved: [u64; 6],
    }

    #[repr(C)]
    struct I915Query {
        num_items: u32,
        flags: u32,
        items_ptr: u64,
    }

    #[repr(C)]
    struct I915QueryItem {
        query_id: u64,
        length: i32,
        flags: u32,
        data_ptr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct I915MemoryRegionInfo {
        memory_class: u16,
        memory_instance: u16,
        rsvd0: u32,
        probed_size: u64,
        unallocated_size: u64,
        rsvd1: [u64; 8],
    }

    pub(crate) struct Probe;

    pub(crate) struct Handle {
        render_node: Option<PathBuf>,
    }

    impl Probe {
        pub(crate) fn open(_api: &ze::Api) -> Self {
            Self
        }

        pub(crate) fn for_device(&self, api: &ze::Api, dev: ze::Handle, _uuid: &[u8; 16]) -> Handle {
            let render_node = pci_bdf(api, dev).and_then(|bdf| find_render_node(&bdf));
            Handle { render_node }
        }
    }

    impl Handle {
        pub(crate) fn memory_free(&self, _api: &ze::Api) -> Option<u64> {
            let path = self.render_node.as_deref()?;
            let file = File::open(path).ok()?;
            let fd = file.as_raw_fd();
            xe_vram_free(fd).or_else(|| i915_vram_free(fd))
        }
    }

    fn pci_bdf(api: &ze::Api, dev: ze::Handle) -> Option<String> {
        let get_pci = api.device_pci_get_properties_ext?;
        let mut props = ze::PciExtProperties { stype: ze::STRUCTURE_TYPE_PCI_EXT_PROPERTIES, ..Default::default() };
        if unsafe { get_pci(dev, &mut props) } != 0 {
            return None;
        }
        Some(format_bdf(&props.address))
    }

    pub(super) fn format_bdf(a: &ze::PciAddressExt) -> String {
        format!("{:04x}:{:02x}:{:02x}.{:x}", a.domain, a.bus, a.device, a.function)
    }

    fn find_render_node(bdf: &str) -> Option<PathBuf> {
        let by_path = PathBuf::from(format!("/dev/dri/by-path/pci-{bdf}-render"));
        if by_path.exists() {
            return Some(by_path);
        }
        find_render_node_in(Path::new("/sys/class/drm"), Path::new("/dev/dri"), bdf)
    }

    pub(super) fn find_render_node_in(sys_drm: &Path, dev_dri: &Path, bdf: &str) -> Option<PathBuf> {
        let entries = std::fs::read_dir(sys_drm).ok()?;
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else { continue };
            if !name_str.starts_with("renderD") {
                continue;
            }
            let Ok(uevent) = std::fs::read_to_string(entry.path().join("device/uevent")) else {
                continue;
            };
            if uevent_pci_slot(&uevent).is_some_and(|slot| slot.eq_ignore_ascii_case(bdf)) {
                let candidate = dev_dri.join(name_str);
                if candidate.exists() {
                    return Some(candidate);
                }
            }
        }
        None
    }

    pub(super) fn uevent_pci_slot(uevent: &str) -> Option<&str> {
        uevent.lines().find_map(|line| line.strip_prefix("PCI_SLOT_NAME=")).map(str::trim)
    }

    fn xe_vram_free(fd: libc::c_int) -> Option<u64> {
        let mut q =
            XeDeviceQuery { extensions: 0, query: DRM_XE_DEVICE_QUERY_MEM_REGIONS, size: 0, data: 0, reserved: [0; 2] };
        if unsafe { libc::ioctl(fd, DRM_IOCTL_XE_DEVICE_QUERY, &mut q) } != 0 {
            return None;
        }
        let size = q.size as usize;
        if !(8..=MAX_QUERY_BYTES).contains(&size) {
            return None;
        }
        let mut buf = vec![0u64; size.div_ceil(8)];
        q.data = buf.as_mut_ptr() as u64;
        if unsafe { libc::ioctl(fd, DRM_IOCTL_XE_DEVICE_QUERY, &mut q) } != 0 {
            return None;
        }
        let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, size) };
        let count = u32::from_ne_bytes(bytes[0..4].try_into().ok()?) as usize;
        let stride = size_of::<XeMemRegion>();
        if 8usize.checked_add(count.checked_mul(stride)?)? > size {
            return None;
        }
        let mut free = 0u64;
        let mut found = false;
        for i in 0..count {
            let region = unsafe { std::ptr::read_unaligned(bytes[8 + i * stride..].as_ptr() as *const XeMemRegion) };
            if region.mem_class == DRM_XE_MEM_REGION_CLASS_VRAM {
                free = free.saturating_add(region.total_size.saturating_sub(region.used));
                found = true;
            }
        }
        found.then_some(free)
    }

    fn i915_vram_free(fd: libc::c_int) -> Option<u64> {
        let mut item = I915QueryItem { query_id: DRM_I915_QUERY_MEMORY_REGIONS, length: 0, flags: 0, data_ptr: 0 };
        let mut q = I915Query { num_items: 1, flags: 0, items_ptr: &mut item as *mut _ as u64 };
        if unsafe { libc::ioctl(fd, DRM_IOCTL_I915_QUERY, &mut q) } != 0 || item.length < 16 {
            return None;
        }
        let size = item.length as usize;
        if size > MAX_QUERY_BYTES {
            return None;
        }
        let mut buf = vec![0u64; size.div_ceil(8)];
        item.data_ptr = buf.as_mut_ptr() as u64;
        if unsafe { libc::ioctl(fd, DRM_IOCTL_I915_QUERY, &mut q) } != 0 || item.length < 16 {
            return None;
        }
        let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, size) };
        let count = u32::from_ne_bytes(bytes[0..4].try_into().ok()?) as usize;
        let stride = size_of::<I915MemoryRegionInfo>();
        if 16usize.checked_add(count.checked_mul(stride)?)? > size {
            return None;
        }
        let mut free = 0u64;
        let mut found = false;
        for i in 0..count {
            let info =
                unsafe { std::ptr::read_unaligned(bytes[16 + i * stride..].as_ptr() as *const I915MemoryRegionInfo) };
            if info.memory_class == I915_MEMORY_CLASS_DEVICE {
                free = free.saturating_add(info.unallocated_size);
                found = true;
            }
        }
        found.then_some(free)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn drm_uapi_layouts_match_kernel_headers() {
            assert_eq!(size_of::<XeDeviceQuery>(), 40);
            assert_eq!(size_of::<XeMemRegion>(), 88);
            assert_eq!(std::mem::offset_of!(XeMemRegion, mem_class), 0);
            assert_eq!(std::mem::offset_of!(XeMemRegion, total_size), 8);
            assert_eq!(std::mem::offset_of!(XeMemRegion, used), 16);

            assert_eq!(size_of::<I915Query>(), 16);
            assert_eq!(size_of::<I915QueryItem>(), 24);
            assert_eq!(size_of::<I915MemoryRegionInfo>(), 88);
            assert_eq!(std::mem::offset_of!(I915MemoryRegionInfo, memory_class), 0);
            assert_eq!(std::mem::offset_of!(I915MemoryRegionInfo, unallocated_size), 16);
        }

        #[test]
        fn bdf_formatting_and_sysfs_fallback_match_render_node() {
            let addr = ze::PciAddressExt { domain: 0, bus: 3, device: 0, function: 0 };
            assert_eq!(format_bdf(&addr), "0000:03:00.0");
            assert_eq!(uevent_pci_slot("DRIVER=xe\nPCI_SLOT_NAME=0000:03:00.0\n"), Some("0000:03:00.0"));

            let root = std::env::temp_dir().join(format!("turbo-lz-drm-test-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            let sys = root.join("sys");
            let dev = root.join("dev");
            std::fs::create_dir_all(sys.join("renderD128/device")).unwrap();
            std::fs::create_dir_all(&dev).unwrap();
            std::fs::write(sys.join("renderD128/device/uevent"), "DRIVER=xe\nPCI_SLOT_NAME=0000:03:00.0\n").unwrap();
            std::fs::write(dev.join("renderD128"), b"").unwrap();
            assert_eq!(find_render_node_in(&sys, &dev, "0000:03:00.0"), Some(dev.join("renderD128")));
            assert_eq!(find_render_node_in(&sys, &dev, "0000:04:00.0"), None);
            let _ = std::fs::remove_dir_all(&root);
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod platform {
    use super::ze;

    pub(crate) struct Probe {
        devices: Vec<ze::Handle>,
    }

    pub(crate) struct Handle {
        memory_modules: Vec<ze::Handle>,
    }

    impl Probe {
        pub(crate) fn open(api: &ze::Api) -> Self {
            let devices = Self::try_open(api).unwrap_or_default();
            Self { devices }
        }

        fn try_open(api: &ze::Api) -> Option<Vec<ze::Handle>> {
            let s = api.sysman.as_ref()?;
            if unsafe { (s.init)(0) } != 0 {
                return None;
            }
            let drivers = ze::list("zesDriverGet", |n, out| unsafe { (s.driver_get)(n, out) }).ok()?;
            let mut devices = Vec::new();
            for drv in drivers {
                devices.extend(ze::list("zesDeviceGet", |n, out| unsafe { (s.device_get)(drv, n, out) }).ok()?);
            }
            Some(devices)
        }

        pub(crate) fn for_device(&self, api: &ze::Api, _dev: ze::Handle, uuid: &[u8; 16]) -> Handle {
            let Some(s) = api.sysman.as_ref() else {
                return Handle { memory_modules: Vec::new() };
            };
            let found = self.devices.iter().copied().find(|&d| {
                let mut p = ze::SysmanDeviceProperties {
                    stype: ze::ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES,
                    ..Default::default()
                };
                unsafe { (s.device_get_properties)(d, &mut p) == 0 && p.core.uuid == *uuid }
            });
            let Some(dev) = found else {
                return Handle { memory_modules: Vec::new() };
            };
            let Ok(mems) =
                ze::list("zesDeviceEnumMemoryModules", |n, out| unsafe { (s.device_enum_memory_modules)(dev, n, out) })
            else {
                return Handle { memory_modules: Vec::new() };
            };
            let memory_modules = mems
                .into_iter()
                .filter(|&m| {
                    let mut p =
                        ze::MemProperties { stype: ze::ZES_STRUCTURE_TYPE_MEM_PROPERTIES, ..Default::default() };
                    unsafe { (s.memory_get_properties)(m, &mut p) == 0 && p.location == ze::ZES_MEM_LOC_DEVICE }
                })
                .collect();
            Handle { memory_modules }
        }
    }

    impl Handle {
        pub(crate) fn memory_free(&self, api: &ze::Api) -> Option<u64> {
            let sysman = api.sysman.as_ref()?;
            let mut free = 0u64;
            for &m in &self.memory_modules {
                let mut state = ze::MemState { stype: ze::ZES_STRUCTURE_TYPE_MEM_STATE, ..Default::default() };
                if unsafe { (sysman.memory_get_state)(m, &mut state) } != 0 {
                    return None;
                }
                free += state.free;
            }
            (!self.memory_modules.is_empty()).then_some(free)
        }
    }
}

pub(crate) use platform::{Handle, Probe};
