//! How the tests of the C interface link a C program against libturbo
//! with the C compiler on PATH (`cc`).

use std::path::{Path, PathBuf};
use std::process::Command;

/// Cargo puts the shared library in the profile's deps directory. The
/// test executable can live there or in build/<package>/<hash>/out.
pub(super) fn library_dir(exe: &Path) -> PathBuf {
    exe.ancestors()
        .find(|a| matches!(a.file_name().and_then(|n| n.to_str()), Some("deps" | "build")))
        .and_then(Path::parent)
        .unwrap_or_else(|| panic!("{} is not under a cargo profile directory", exe.display()))
        .join("deps")
}

/// Link the cdylib from this test build. A nested Cargo build with
/// different features can replace the rlib that rustdoc still needs.
/// MSVC names the import library turbo.dll.lib and finds the DLL on PATH.
pub fn link_turbo(cmd: &mut Command) -> &mut Command {
    let lib_dir = library_dir(&std::env::current_exe().unwrap());
    let lib = format!("{}turbo{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX);
    assert!(lib_dir.join(&lib).is_file(), "{lib} is not in {}", lib_dir.display());
    if cfg!(target_env = "msvc") {
        cmd.arg(lib_dir.join("turbo.dll.lib"))
    } else {
        cmd.arg("-L").arg(&lib_dir).arg(format!("-Wl,-rpath,{}", lib_dir.display())).arg("-lturbo")
    }
}
