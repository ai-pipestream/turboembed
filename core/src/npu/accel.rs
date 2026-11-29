//! Linux device evidence for NPU loader and driver diagnostics.

/// The warning for a driver that is present and did not initialize.
pub(super) const UNINITIALIZED: &str = "npu: zeInitDrivers returned ZE_RESULT_ERROR_UNINITIALIZED. The loader is \
     present and the driver did not initialize, which on Linux is no access to the accel device node, not an absent NPU";

/// Whether `dir` (on Linux, `/dev/accel`) holds an accel device node.
/// A directory that is missing or cannot be listed holds none.
#[cfg(any(target_os = "linux", test))]
pub(super) fn node_in(dir: &std::path::Path) -> bool {
    std::fs::read_dir(dir)
        .is_ok_and(|mut entries| entries.any(|e| e.is_ok_and(|e| e.file_name().to_string_lossy().starts_with("accel"))))
}

/// Whether this machine has an accel device node. Off Linux there are
/// no such nodes to look at, so the driver is taken as present.
pub(super) fn node_present() -> bool {
    #[cfg(target_os = "linux")]
    return node_in(std::path::Path::new("/dev/accel"));
    #[cfg(not(target_os = "linux"))]
    true
}

/// An unopened loader gives no driver-type information. Warn only for a
/// visible character device whose bound kernel driver identifies an Intel NPU.
#[cfg(target_os = "linux")]
pub(super) fn loader_error(error: libloading::Error) -> Option<String> {
    use std::path::Path;
    loader_error_in(Path::new("/dev/accel"), Path::new("/sys/dev/char"), error)
}

#[cfg(not(target_os = "linux"))]
pub(super) fn loader_error(_: libloading::Error) -> Option<String> {
    None
}

#[cfg(target_os = "linux")]
fn loader_error_in(
    accel_dir: &std::path::Path,
    sys_char: &std::path::Path,
    error: libloading::Error,
) -> Option<String> {
    use std::fs;
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    let entries = fs::read_dir(accel_dir).ok()?;
    let mut nodes = entries.flatten().filter_map(|entry| fs::metadata(entry.path()).ok());
    let intel_npu = nodes.any(|node| {
        if !node.file_type().is_char_device() {
            return false;
        }
        let dev = node.rdev();
        let uevent = sys_char.join(format!("{}:{}/device/uevent", libc::major(dev), libc::minor(dev)));
        fs::read_to_string(uevent).is_ok_and(|s| s.lines().any(|line| line == "DRIVER=intel_vpu"))
    });
    intel_npu.then(|| {
        let cause = std::error::Error::source(&error).unwrap_or(&error);
        format!("npu: an Intel NPU accel device node is visible but {} could not be opened: {cause}", crate::ze::LOADER)
    })
}

/// The answer to UNINITIALIZED: Ok(None) (no NPU) without a node, the
/// warning with one.
pub(super) fn uninitialized<T>(node_present: bool) -> Result<Option<T>, String> {
    if node_present { Err(UNINITIALIZED.into()) } else { Ok(None) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct Dir(PathBuf);
    impl Dir {
        fn new(tag: &str) -> Dir {
            let p = std::env::temp_dir().join(format!("turbo-npu-accel-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Dir(p)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_missing_accel_directory_holds_no_node() {
        let d = Dir::new("missing");
        assert!(!node_in(&d.0.join("accel")));
    }

    #[test]
    fn an_empty_accel_directory_holds_no_node() {
        let d = Dir::new("empty");
        assert!(!node_in(&d.0));
    }

    #[test]
    fn only_a_by_path_entry_is_not_a_node() {
        let d = Dir::new("bypath");
        std::fs::create_dir(d.0.join("by-path")).unwrap();
        assert!(!node_in(&d.0));
    }

    #[test]
    fn an_accel0_entry_is_a_node() {
        let d = Dir::new("accel0");
        std::fs::create_dir(d.0.join("by-path")).unwrap();
        std::fs::write(d.0.join("accel0"), b"").unwrap();
        assert!(node_in(&d.0));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn loader_warning_requires_a_visible_node_bound_to_intel_vpu() {
        let d = Dir::new("loader-driver");
        let nodes = d.0.join("nodes");
        let sys = d.0.join("sys");
        let warning = || {
            let error = libloading::Error::DlOpen { source: c"missing dependency".into() };
            loader_error_in(&nodes, &sys, error)
        };
        std::fs::create_dir(&nodes).unwrap();
        // /dev/null supplies a character-device ID (1:3) without opening a device.
        std::os::unix::fs::symlink("/dev/null", nodes.join("accel0")).unwrap();
        assert_eq!(warning(), None); // No visible sysfs.
        let parent = sys.join("1:3/device");
        std::fs::create_dir_all(&parent).unwrap();
        let uevent = parent.join("uevent");
        for record in ["PCI_ID=8086:7D1D\n", "DRIVER=amdxdna\n", "DRIVER=intel_vpu_extra\n"] {
            std::fs::write(&uevent, record).unwrap();
            assert_eq!(warning(), None, "{record}");
        }
        std::fs::write(&uevent, "DRIVER=intel_vpu\nPCI_ID=8086:7D1D\n").unwrap();
        let message = warning().unwrap();
        assert!(message.contains("Intel NPU"), "{message}");
        assert!(message.contains("libze_loader.so.1"), "{message}");
        assert!(message.contains("missing dependency"), "{message}");

        std::fs::remove_file(nodes.join("accel0")).unwrap();
        assert_eq!(warning(), None); // sysfs alone does not make the node visible.
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn off_linux_an_unopenable_loader_is_quiet() {
        assert_eq!(loader_error(libloading::Error::DlOpenUnknown), None);
    }

    #[test]
    fn uninitialized_with_a_node_is_the_accel_warning() {
        let err = uninitialized::<()>(true).unwrap_err();
        assert!(err.contains("ZE_RESULT_ERROR_UNINITIALIZED"), "{err}");
        assert!(err.contains("accel device node"), "{err}");
    }

    #[test]
    fn uninitialized_without_a_node_lists_nothing_and_warns_nothing() {
        assert_eq!(uninitialized::<()>(false), Ok(None));
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn off_linux_uninitialized_is_always_the_warning() {
        assert!(node_present());
        assert!(uninitialized::<()>(node_present()).is_err());
    }
}
