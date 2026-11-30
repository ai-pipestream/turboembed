//! Linux device evidence for NPU loader and driver diagnostics.

#[cfg(target_os = "linux")]
const ACCEL_DIR: &str = "/dev/accel";

#[cfg(target_os = "linux")]
const SYS_CHAR: &str = "/sys/dev/char";

#[cfg(target_os = "linux")]
const INTEL_DRIVER_LINE: &str = "DRIVER=intel_vpu";

/// The warning for a driver that is present and did not initialize.
pub(super) const UNINITIALIZED: &str = "npu: zeInitDrivers returned ZE_RESULT_ERROR_UNINITIALIZED. The loader is \
     present and the driver did not initialize, which on Linux is no access to the accel device node, not an absent NPU";

/// Whether `accel_dir` holds a visible character device whose `sys_char`
/// uevent record binds it to `intel_vpu`. A directory that is missing or
/// cannot be listed holds none.
#[cfg(target_os = "linux")]
fn intel_node_in(accel_dir: &std::path::Path, sys_char: &std::path::Path) -> bool {
    use std::fs;
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    let Ok(entries) = fs::read_dir(accel_dir) else {
        return false;
    };
    let mut nodes = entries.flatten().filter_map(|entry| fs::metadata(entry.path()).ok());
    nodes.any(|node| {
        if !node.file_type().is_char_device() {
            return false;
        }
        let dev = node.rdev();
        let uevent = sys_char.join(format!("{}:{}/device/uevent", libc::major(dev), libc::minor(dev)));
        fs::read_to_string(uevent).is_ok_and(|s| s.lines().any(|line| line == INTEL_DRIVER_LINE))
    })
}

/// Device and sysfs roots consulted when classifying loader and driver errors.
/// Off Linux there are no `/dev/accel` nodes to inspect, so the driver is taken
/// as present when `zeInitDrivers` answers `UNINITIALIZED`.
#[derive(Clone, Copy)]
pub(super) struct Roots<'a> {
    #[cfg(target_os = "linux")]
    accel_dir: &'a std::path::Path,
    #[cfg(target_os = "linux")]
    sys_char: &'a std::path::Path,
    #[cfg(not(target_os = "linux"))]
    _host: std::marker::PhantomData<&'a ()>,
}

impl<'a> Roots<'a> {
    /// Host device and sysfs paths used in production.
    pub(super) fn host() -> Roots<'static> {
        Roots {
            #[cfg(target_os = "linux")]
            accel_dir: std::path::Path::new(ACCEL_DIR),
            #[cfg(target_os = "linux")]
            sys_char: std::path::Path::new(SYS_CHAR),
            #[cfg(not(target_os = "linux"))]
            _host: std::marker::PhantomData,
        }
    }

    #[cfg(all(test, target_os = "linux"))]
    pub(super) fn new(accel_dir: &'a std::path::Path, sys_char: &'a std::path::Path) -> Self {
        Self { accel_dir, sys_char }
    }

    /// Whether these roots expose a visible Intel NPU accel device node.
    pub(super) fn node_present(self) -> bool {
        #[cfg(target_os = "linux")]
        return intel_node_in(self.accel_dir, self.sys_char);
        #[cfg(not(target_os = "linux"))]
        true
    }
}

/// Opens the Level Zero loader for the npu backend. A loader that cannot
/// open is reported only when loader_error says an Intel NPU is visible.
pub(super) fn open_api() -> Result<Option<crate::ze::Api>, String> {
    #[cfg(target_os = "linux")]
    return open_api_in(std::ffi::OsStr::new(crate::ze::LOADER), Roots::host());
    #[cfg(not(target_os = "linux"))]
    crate::ze::Api::load("npu", loader_error)
}

/// open_api with the loader name and device evidence passed in.
#[cfg(target_os = "linux")]
fn open_api_in(loader: &std::ffi::OsStr, roots: Roots<'_>) -> Result<Option<crate::ze::Api>, String> {
    crate::ze::Api::load_from(loader, "npu", |error| loader_error_in(roots, error))
}

/// An unopened loader gives no driver-type information, and off Linux
/// there is no device evidence to read, so nothing is reported.
#[cfg(not(target_os = "linux"))]
fn loader_error(_: libloading::Error) -> Option<String> {
    None
}

/// Warn only for a visible character device whose bound kernel driver
/// identifies an Intel NPU.
#[cfg(target_os = "linux")]
fn loader_error_in(roots: Roots<'_>, error: libloading::Error) -> Option<String> {
    roots.node_present().then(|| {
        let cause = std::error::Error::source(&error).unwrap_or(&error);
        format!("npu: an Intel NPU accel device node is visible but {} could not be opened: {cause}", crate::ze::LOADER)
    })
}

/// The answer to UNINITIALIZED: Ok(None) (no NPU) without a visible Intel NPU
/// node, the warning with one.
pub(super) fn uninitialized<T>(roots: Roots<'_>) -> Result<Option<T>, String> {
    if roots.node_present() { Err(UNINITIALIZED.into()) } else { Ok(None) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu::Driver;

    #[test]
    fn uninitialized_warning_names_status_and_accel_node() {
        assert!(UNINITIALIZED.contains("ZE_RESULT_ERROR_UNINITIALIZED"), "{UNINITIALIZED}");
        assert!(UNINITIALIZED.contains("accel device node"), "{UNINITIALIZED}");
    }

    #[test]
    fn init_count_passes_positive_counts_drops_zero_and_reports_other_errors() {
        let host = Roots::host();
        assert_eq!(Driver::init_count(0, 2, host), Ok(Some(2)));
        assert_eq!(Driver::init_count(0, 0, host), Ok(None));
        let err = Driver::init_count(crate::ze::RESULT_ERROR_OUT_OF_HOST_MEMORY, 3, host).unwrap_err();
        assert_eq!(err, "npu: zeInitDrivers failed with 0x70000002");
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn off_linux_an_unopenable_loader_is_quiet() {
        assert_eq!(loader_error(libloading::Error::DlOpenUnknown), None);
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn off_linux_uninitialized_is_always_the_warning() {
        let host = Roots::host();
        assert!(host.node_present());
        assert_eq!(Driver::init_count(crate::ze::RESULT_ERROR_UNINITIALIZED, 0, host), Err(UNINITIALIZED.into()));
    }

    #[cfg(target_os = "linux")]
    mod linux {
        use super::*;
        use std::path::{Path, PathBuf};

        /// A library name no system carries, so opening it always fails with
        /// the dynamic linker's own message.
        const ABSENT: &str = "libturbo_absent_ze_loader.so.1";

        const NON_INTEL_UEVENTS: [&str; 4] =
            ["PCI_ID=8086:7D1D\n", "DRIVER=amdxdna\n", "DRIVER=intel_vpu_extra\n", "OTHER_DRIVER=intel_vpu\n"];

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

        /// Writes `sys/<id>/device/uevent` with `record`.
        fn uevent(sys: &Path, id: &str, record: &str) {
            let dir = sys.join(id).join("device");
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("uevent"), record).unwrap();
        }

        fn dl_error() -> libloading::Error {
            libloading::Error::DlOpen { source: c"missing dependency".into() }
        }

        /// Runs the production `zeInitDrivers` count-status handler on synthetic
        /// `ZE_RESULT_ERROR_UNINITIALIZED` against `roots`.
        fn init_uninitialized(roots: Roots<'_>) -> Result<Option<u32>, String> {
            Driver::init_count(crate::ze::RESULT_ERROR_UNINITIALIZED, 0, roots)
        }

        #[test]
        fn missing_empty_or_non_device_accel_entries_hold_no_intel_node() {
            let d = Dir::new("non-device");
            let (nodes, sys) = (d.0.join("nodes"), d.0.join("sys"));
            let roots = Roots::new(&nodes, &sys);
            let check_absent = |label: &str| {
                assert!(!roots.node_present(), "{label}");
                assert_eq!(init_uninitialized(roots), Ok(None), "{label}");
                assert_eq!(loader_error_in(roots, dl_error()), None, "{label}");
            };

            check_absent("missing accel directory");
            std::fs::create_dir(&nodes).unwrap();
            check_absent("empty accel directory");
            std::fs::create_dir(nodes.join("by-path")).unwrap();
            check_absent("by-path directory only");
            std::os::unix::fs::symlink(d.0.join("missing-target"), nodes.join("accel0")).unwrap();
            check_absent("dangling accel0 symlink");
        }

        #[test]
        fn loader_warning_requires_a_visible_node_bound_to_intel_vpu() {
            let d = Dir::new("loader-driver");
            let nodes = d.0.join("nodes");
            let sys = d.0.join("sys");
            let roots = Roots::new(&nodes, &sys);
            let warning = || loader_error_in(roots, dl_error());
            std::fs::create_dir(&nodes).unwrap();
            // /dev/null supplies a character-device ID (1:3) without opening a device.
            std::os::unix::fs::symlink("/dev/null", nodes.join("accel0")).unwrap();
            assert_eq!(warning(), None); // No visible sysfs.
            for record in NON_INTEL_UEVENTS {
                uevent(&sys, "1:3", record);
                assert_eq!(warning(), None, "{record}");
            }
            uevent(&sys, "1:3", "DRIVER=intel_vpu\nPCI_ID=8086:7D1D\n");
            let message = warning().unwrap();
            assert!(message.contains("Intel NPU"), "{message}");
            assert!(message.contains("libze_loader.so.1"), "{message}");
            assert!(message.contains("missing dependency"), "{message}");

            std::fs::remove_file(nodes.join("accel0")).unwrap();
            assert_eq!(warning(), None); // sysfs alone does not make the node visible.
        }

        #[test]
        fn uninitialized_requires_a_visible_node_bound_to_intel_vpu() {
            let d = Dir::new("uninit-driver");
            let (nodes, sys) = (d.0.join("nodes"), d.0.join("sys"));
            let roots = Roots::new(&nodes, &sys);
            assert_eq!(init_uninitialized(roots), Ok(None)); // Missing accel directory.
            std::fs::create_dir_all(nodes.join("by-path")).unwrap();
            assert_eq!(init_uninitialized(roots), Ok(None)); // No device nodes.
            std::os::unix::fs::symlink("/dev/null", nodes.join("accel0")).unwrap();
            assert_eq!(init_uninitialized(roots), Ok(None)); // No visible sysfs.
            for record in NON_INTEL_UEVENTS {
                uevent(&sys, "1:3", record);
                assert_eq!(init_uninitialized(roots), Ok(None), "{record}");
            }
            uevent(&sys, "1:3", "DRIVER=intel_vpu\nPCI_ID=8086:7D1D\n");
            let err = init_uninitialized(roots).unwrap_err();
            assert_eq!(err, UNINITIALIZED);

            std::fs::remove_file(nodes.join("accel0")).unwrap();
            assert_eq!(init_uninitialized(roots), Ok(None)); // sysfs alone does not make the node visible.
        }

        // Real /dev/accel holds by-path beside its nodes, and a host can carry
        // a foreign accelerator or stale link beside the Intel NPU. Both
        // diagnostics must reach the Intel node wherever readdir puts it, so
        // the Intel node takes every name and is created both first and last.
        #[test]
        fn loader_and_uninitialized_find_the_intel_node_among_by_path_and_foreign_nodes() {
            let names = ["accel0", "accel1", "accel2"];
            for intel in 0..names.len() {
                for intel_first in [true, false] {
                    let d = Dir::new(&format!("multi-{intel}-{intel_first}"));
                    let (nodes, sys) = (d.0.join("nodes"), d.0.join("sys"));
                    let roots = Roots::new(&nodes, &sys);
                    std::fs::create_dir_all(nodes.join("by-path")).unwrap();
                    std::os::unix::fs::symlink(d.0.join("missing-target"), nodes.join("accel9")).unwrap();
                    // /dev/null is 1:3 and /dev/zero is 1:5.
                    uevent(&sys, "1:3", "DRIVER=intel_vpu\n");
                    uevent(&sys, "1:5", "DRIVER=amdxdna\n");
                    let link = |i: usize| {
                        let target = if i == intel { "/dev/null" } else { "/dev/zero" };
                        std::os::unix::fs::symlink(target, nodes.join(names[i])).unwrap();
                    };
                    let mut order: Vec<usize> = (0..names.len()).filter(|&i| i != intel).collect();
                    if intel_first {
                        order.insert(0, intel)
                    } else {
                        order.push(intel)
                    }
                    order.into_iter().for_each(link);
                    let case = format!("intel={} first={intel_first}", names[intel]);
                    assert!(loader_error_in(roots, dl_error()).is_some(), "{case}");
                    assert_eq!(init_uninitialized(roots), Err(UNINITIALIZED.into()), "{case}");
                    std::fs::remove_file(nodes.join(names[intel])).unwrap();
                    assert_eq!(loader_error_in(roots, dl_error()), None, "foreign only, {case}");
                    assert_eq!(init_uninitialized(roots), Ok(None), "foreign only, {case}");
                }
            }
        }

        // A regular file has no device ID: its rdev is 0, which reads as 0:0.
        // Matching sysfs for 0:0 must not make it an Intel NPU.
        #[test]
        fn a_regular_file_is_not_an_intel_node_even_with_matching_sysfs() {
            let d = Dir::new("regular");
            let (nodes, sys) = (d.0.join("nodes"), d.0.join("sys"));
            let roots = Roots::new(&nodes, &sys);
            std::fs::create_dir_all(&nodes).unwrap();
            std::fs::write(nodes.join("accel0"), b"").unwrap();
            std::os::unix::fs::symlink(nodes.join("accel0"), nodes.join("accel1")).unwrap();
            uevent(&sys, "0:0", "DRIVER=intel_vpu\n");
            assert_eq!(loader_error_in(roots, dl_error()), None);
            assert_eq!(init_uninitialized(roots), Ok(None));
        }

        // The loader-open arm of Api::load_from: the callback's Some is the
        // Err, its None lists no devices, and it receives the real open error.
        #[test]
        fn an_unopenable_loader_is_the_callbacks_answer() {
            let absent = std::ffi::OsStr::new(ABSENT);
            let quiet = crate::ze::Api::load_from(absent, "npu", |_| None);
            assert!(matches!(quiet, Ok(None)), "quiet callback must list no devices");
            let mut seen = String::new();
            let loud = crate::ze::Api::load_from(absent, "npu", |error| {
                seen = std::error::Error::source(&error).map(ToString::to_string).unwrap_or_default();
                Some("reported".into())
            });
            assert!(matches!(&loud, Err(e) if e == "reported"), "callback's message must be the Err");
            assert!(seen.contains(ABSENT), "{seen}");
        }

        // The npu backend's open path: an absent loader is an Err naming the
        // loader and the OS cause only beside a visible intel_vpu node.
        #[test]
        fn the_npu_open_path_reports_an_absent_loader_only_for_an_intel_node() {
            let d = Dir::new("open-api");
            let (nodes, sys) = (d.0.join("nodes"), d.0.join("sys"));
            let roots = Roots::new(&nodes, &sys);
            let open = || open_api_in(std::ffi::OsStr::new(ABSENT), roots);
            assert!(matches!(open(), Ok(None)), "missing accel dir");
            std::fs::create_dir_all(nodes.join("by-path")).unwrap();
            assert!(matches!(open(), Ok(None)), "accel dir without nodes");
            std::os::unix::fs::symlink("/dev/null", nodes.join("accel0")).unwrap();
            uevent(&sys, "1:3", "DRIVER=amdxdna\n");
            assert!(matches!(open(), Ok(None)), "foreign node");
            uevent(&sys, "1:3", "DRIVER=intel_vpu\n");
            match open() {
                Err(message) => {
                    assert!(message.contains(crate::ze::LOADER), "{message}");
                    assert!(message.contains(ABSENT), "OS cause: {message}");
                }
                Ok(_) => panic!("an absent loader beside an Intel NPU must be reported"),
            }
        }

        #[test]
        fn host_roots_read_dev_accel_and_sys_dev_char() {
            let host = Roots::host();
            assert_eq!(host.accel_dir, Path::new("/dev/accel"));
            assert_eq!(host.sys_char, Path::new("/sys/dev/char"));
            assert_eq!(host.node_present(), intel_node_in(Path::new(ACCEL_DIR), Path::new(SYS_CHAR)));
        }
    }
}
