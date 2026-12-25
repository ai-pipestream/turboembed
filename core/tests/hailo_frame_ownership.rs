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

/// Compile the real C++ session code and a host fixture that stubs the
/// HailoRT calls it reaches, and link them. Only the fixture gets access
/// to private members, to construct a model without a device.
fn link_with_embed(fixture: &str, name: &str) -> (Scratch, std::path::PathBuf) {
    let core = Path::new(env!("CARGO_MANIFEST_DIR"));
    let sdk = std::path::PathBuf::from(std::env::var_os("TURBO_HAILORT_ROOT").expect("set TURBO_HAILORT_ROOT"));
    let include = sdk.join("include").canonicalize().expect("HailoRT SDK include directory");
    assert!(include.join("hailo/hailort.hpp").is_file(), "HailoRT C++ headers not found in {}", include.display());
    let vdevice_creates_sessions = std::fs::read_to_string(include.join("hailo/vdevice.hpp"))
        .expect("HailoRT vdevice.hpp")
        .contains("create_session(");
    let temp = Scratch::at(std::env::temp_dir().join(format!("turbo-hailo-{name}-{}", std::process::id())));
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
            // HailoRT 5.3 adds the virtual VDevice::create_session, which
            // libhailort defines; the devices fixture defines it in its place.
            if vdevice_creates_sessions {
                cxx.arg("-DTURBO_HAILORT_VDEVICE_CREATE_SESSION");
            }
        }
        assert!(cxx.arg("-c").arg(core.join(source)).arg("-o").arg(temp.join(object)).status().unwrap().success());
    };
    compile("hailo/embed.cpp", "embed.o", false);
    compile("hailo/frames.cpp", "frames.o", false);
    compile("hailo/devices.cpp", "devices.o", false);
    compile(fixture, "fixture.o", true);
    let exe = temp.join(name);
    assert!(
        Command::new("c++")
            .args(["-pthread", "-Wl,--gc-sections"])
            .arg(temp.join("embed.o"))
            .arg(temp.join("frames.o"))
            .arg(temp.join("devices.o"))
            .arg(temp.join("fixture.o"))
            .arg("-ldl")
            .arg("-o")
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    (temp, exe)
}

/// The real session with host job and binding stubs: buffer lifetime
/// follows job completion across release and reopen.
#[test]
#[ignore = "needs HailoRT C++ headers; set TURBO_HAILORT_ROOT"]
fn session_release_and_reopen_follow_job_completion() {
    let (_temp, exe) = link_with_embed("tests/hailo_host/session.cpp", "session");
    assert!(Command::new(exe).env("TURBO_HAILO_FRAME_TIMEOUT_MS", "0").status().unwrap().success());
}

/// The real model and session over a stand-in that ends frames as HailoRT
/// does. Whatever goes wrong with whichever frame of a run, the same session
/// and every other one run rightly afterwards (#5022).
#[test]
#[ignore = "needs HailoRT C++ headers; set TURBO_HAILORT_ROOT"]
fn a_failed_run_leaves_nothing_to_the_next() {
    let (_temp, exe) = link_with_embed("tests/hailo_host/failed_run.cpp", "failed-run");
    assert!(Command::new(exe).status().unwrap().success());
}

/// The backend's device registry with HailoRT's scan and VDevice creation
/// stubbed: each physical device ID reaches its own frame table, a second
/// handle and a reopen reach the same one, and the retired count covers
/// every device. Listing the devices has HailoRT 4 wait for a run's frames,
/// unless there are none or the caller has said otherwise; HailoRT 5 needs no
/// telling.
#[test]
#[ignore = "needs HailoRT C++ headers; set TURBO_HAILORT_ROOT"]
fn backend_gives_each_physical_device_its_own_frame_table() {
    let (_temp, exe) = link_with_embed("tests/hailo_host/devices.cpp", "devices");
    let runs =
        [("5", None, "", None), ("4", None, "1", None), ("4", Some("0"), "0", None), ("4", None, "", Some("none"))];
    for (hailort, given, after, scan) in runs {
        let mut run = Command::new(&exe);
        run.args([hailort, after]).args(scan).env_remove("HAILO_DISABLE_IDLE_OPT");
        if let Some(value) = given {
            run.env("HAILO_DISABLE_IDLE_OPT", value);
        }
        let status = run.status().unwrap();
        assert!(status.success(), "HailoRT {hailort}, HAILO_DISABLE_IDLE_OPT {given:?}, devices {scan:?}");
    }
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
