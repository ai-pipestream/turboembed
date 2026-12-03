//! Host-only Hailo reservation accounting. No SDK, HEF or device required.
#![cfg(target_os = "linux")]

use std::path::Path;
use std::process::Command;
use turbo_scratch::Scratch;

#[test]
fn submitted_frames_survive_the_session_within_the_shared_budget() {
    let core = Path::new(env!("CARGO_MANIFEST_DIR"));
    let temp = Scratch::at(std::env::temp_dir().join(format!("turbo-hailo-ownership-{}", std::process::id())));
    std::fs::create_dir_all(&temp).unwrap();
    let exe = temp.join("frame-reservations");
    let build = Command::new("c++")
        .args(["-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread", "-I"])
        .arg(core.join("hailo"))
        .arg(core.join("tests/hailo_host/frame_reservations.cpp"))
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    assert!(build.status.success(), "{}", String::from_utf8_lossy(&build.stderr));
    assert!(Command::new(exe).status().unwrap().success());
}

/// Link the real C++ session with host job/binding stubs. Only the fixture
/// needs access to construct a model without a device and observe buffer lifetime.
#[test]
#[ignore = "needs HailoRT C++ headers; set TURBO_HAILORT_ROOT"]
fn session_release_and_reopen_follow_job_completion() {
    let core = Path::new(env!("CARGO_MANIFEST_DIR"));
    let sdk = std::path::PathBuf::from(std::env::var_os("TURBO_HAILORT_ROOT").expect("set TURBO_HAILORT_ROOT"));
    let include = sdk.join("include").canonicalize().expect("HailoRT SDK include directory");
    assert!(include.join("hailo/hailort.hpp").is_file(), "HailoRT C++ headers not found in {}", include.display());
    let temp = Scratch::at(std::env::temp_dir().join(format!("turbo-hailo-session-{}", std::process::id())));
    std::fs::create_dir_all(&temp).unwrap();
    let compile = |source: &str, object: &str, fixture: bool| {
        let mut cxx = Command::new("c++");
        cxx.args(["-std=c++17", "-Wall", "-Wextra", "-Werror", "-ffunction-sections", "-fdata-sections"]);
        // GCC needs its default /usr/include order for libstdc++ include_next.
        if include != Path::new("/usr/include") {
            cxx.arg("-isystem").arg(&include);
        }
        cxx.arg("-I").arg(core.join("../include")).arg("-I").arg(core.join("hailo"));
        if fixture {
            cxx.arg("-fno-access-control");
        }
        assert!(cxx.arg("-c").arg(core.join(source)).arg("-o").arg(temp.join(object)).status().unwrap().success());
    };
    compile("hailo/embed.cpp", "embed.o", false);
    compile("tests/hailo_host/session.cpp", "fixture.o", true);
    let exe = temp.join("session");
    assert!(
        Command::new("c++")
            .args(["-pthread", "-Wl,--gc-sections"])
            .arg(temp.join("embed.o"))
            .arg(temp.join("fixture.o"))
            .arg("-ldl")
            .arg("-o")
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    assert!(Command::new(exe).env("TURBO_HAILO_FRAME_TIMEOUT_MS", "0").status().unwrap().success());
}

/// glibc unloads an unused DSO. Exercise a clean close before and after
/// registration without ever invoking a callback in a closed library.
#[cfg(target_env = "gnu")]
#[test]
fn callback_image_stays_resident_across_clean_loader_close() {
    let core = Path::new(env!("CARGO_MANIFEST_DIR"));
    let temp = Scratch::at(std::env::temp_dir().join(format!("turbo-hailo-image-{}", std::process::id())));
    std::fs::create_dir_all(&temp).unwrap();
    let lib = temp.join("callbacks.so");
    let exe = temp.join("loader");
    for (output, flags) in [(&lib, &["-shared", "-fPIC", "-DTEST_DSO"][..]), (&exe, &[][..])] {
        let status = Command::new("c++")
            .args(["-std=c++17", "-Wall", "-Wextra", "-Werror"])
            .args(flags)
            .arg("-I")
            .arg(core.join("hailo"))
            .arg(core.join("tests/hailo_host/callback_image.cpp"))
            .arg("-ldl")
            .arg("-o")
            .arg(output)
            .status()
            .unwrap();
        assert!(status.success());
    }
    assert!(Command::new(exe).arg(lib).status().unwrap().success());
}
