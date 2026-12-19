//! How the tests of the C interface link a C program against libturbo
//! with the C compiler on PATH (`cc`).

use std::path::Path;
use std::process::Command;

/// Adds to `cmd` the arguments that link its program against the turbo
/// library cargo wrote to `lib_dir`. On an MSVC target that library's
/// import library is `turbo.dll.lib`, which `-lturbo` does not name for a
/// compiler that targets MSVC (clang looks for `turbo.lib`), so it goes by
/// path, and there is no rpath: the program finds `turbo.dll` on PATH,
/// where cargo puts the profile directory for a test.
pub fn link_turbo<'a>(cmd: &'a mut Command, lib_dir: &Path) -> &'a mut Command {
    if cfg!(target_env = "msvc") {
        cmd.arg(lib_dir.join("turbo.dll.lib"))
    } else {
        cmd.arg("-L").arg(lib_dir).arg(format!("-Wl,-rpath,{}", lib_dir.display())).arg("-lturbo")
    }
}
