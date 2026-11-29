//! What a ZE_RESULT_ERROR_UNINITIALIZED from zeInitDrivers means. The
//! loader answers it both when it has no driver of the NPU type at all
//! and when a driver is there and did not start. On Linux the accel
//! device nodes tell the two apart: no node, no NPU, nothing to list and
//! nothing to warn about; a node, a driver that could not reach it.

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
