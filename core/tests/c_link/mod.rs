//! Build and run the C callers against a CPU-only library.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// A test executable can live in deps or in build/<package>/<hash>/out.
/// Keep the fixture next to the profile so it follows the workspace cache.
pub(super) fn fixture_dir(exe: &Path) -> PathBuf {
    let profile = exe
        .ancestors()
        .find(|a| matches!(a.file_name().and_then(|n| n.to_str()), Some("deps" | "build")))
        .and_then(Path::parent)
        .unwrap_or_else(|| panic!("{} is not under a cargo profile directory", exe.display()));
    profile.with_file_name("c-abi").join(profile.file_name().unwrap())
}

fn cpu_library() -> &'static Path {
    static LIB: OnceLock<PathBuf> = OnceLock::new();
    LIB.get_or_init(|| {
        let dir = fixture_dir(&env::current_exe().unwrap());
        let target = dir.parent().unwrap();
        let profile = match dir.file_name().unwrap().to_str().unwrap() {
            "debug" => "dev",
            name => name,
        };
        // The outer test build may enable internals or accelerators.
        // Isolate intermediates too: rustdoc still needs its libturbo.rlib.
        let build = Command::new(env!("CARGO"))
            .args(["build", "--locked", "--lib", "--profile", profile, "--manifest-path"])
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"))
            .env("CARGO_TARGET_DIR", target)
            .env("CARGO_BUILD_BUILD_DIR", target)
            .output()
            .expect("build the CPU library");
        assert!(build.status.success(), "{}", String::from_utf8_lossy(&build.stderr));
        let lib = format!("{}turbo{}", env::consts::DLL_PREFIX, env::consts::DLL_SUFFIX);
        assert!(dir.join(&lib).is_file(), "{lib} is not in {}", dir.display());
        dir
    })
}

/// MSVC names the import library turbo.dll.lib, which -lturbo cannot find.
pub fn link_turbo(cmd: &mut Command) -> &mut Command {
    let dir = cpu_library();
    if cfg!(target_env = "msvc") { cmd.arg(dir.join("turbo.dll.lib")) } else { cmd.arg("-L").arg(dir).arg("-lturbo") }
}

/// Put the fixture ahead of the test build on the child's library path.
pub fn c_program(exe: &Path) -> Command {
    let key = if cfg!(windows) {
        "PATH"
    } else if cfg!(target_os = "macos") {
        "DYLD_LIBRARY_PATH"
    } else {
        "LD_LIBRARY_PATH"
    };
    let existing = env::var_os(key);
    let paths = existing.iter().flat_map(env::split_paths);
    let search = env::join_paths(std::iter::once(cpu_library().to_path_buf()).chain(paths)).unwrap();
    let mut cmd = Command::new(exe);
    cmd.env(key, search);
    cmd
}
