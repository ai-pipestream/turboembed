//! Embeds the embedding, rerank and QA benchmark records in every
//! build, and builds the backends written in another language for the
//! features that are on.
//!
//! The CUDA backend (core/cuda/), for `cuda`. docs/cuda.md says what it
//! needs and which variables it reads:
//!
//! - TURBO_CUDA_ROOT: the toolkit's directory, with bin/nvcc, include/ and
//!   lib64/ (or lib/, targets/<arch>-linux/lib/, or lib/<arch>-linux-gnu/,
//!   where a distribution's package puts it, so /usr serves). Else
//!   CUDA_PATH, else CUDA_HOME, else /usr/local/cuda.
//! - TURBO_CUDA_ARCH: the SM architectures to compile for, comma
//!   separated, as nvcc numbers them (89 for sm_89). Default 89. Each gets
//!   its machine code, and the highest its PTX too, so a newer device can
//!   compile that when it loads the library.
//!
//! The kernels and the host side are compiled by nvcc into a static
//! library linked into libturbo, with the toolkit's static cudart, so
//! the library needs the driver alone to run. With `cuda-cublas` the host
//! side is compiled with TURBO_CUDA_CUBLAS and linked against the
//! toolkit's shared cuBLAS as well, with the toolkit's library directory
//! as a run path.
//!
//! The Metal backend (core/metal/), for `metal`, on macOS: its host side
//! compiled by the Xcode command line tools' clang into a static library
//! linked into libturbo with the Metal and Foundation frameworks. Its
//! kernels, core/metal/kernels.metal, go into the library as source, and
//! Metal compiles them for the device a context is made on. docs/metal.md
//! says more.
//!
//! The Hailo backend (core/hailo/), for `hailo`: C++ compiled by the host
//! C++ compiler (CXX, else c++) into a static library linked into libturbo
//! against HailoRT's shared library. TURBO_HAILORT_ROOT is the prefix with
//! include/hailo/hailort.h and lib/libhailort.so (or lib/<arch>-linux-gnu/),
//! default /usr. docs/hailo.md says more.
//!
//! The levelzero backend's kernels (core/levelzero/), for `levelzero`:
//! OpenCL C compiled to SPIR-V by clang, which TURBO_CLANG names when the
//! one on the PATH is not the one to use. docs/levelzero.md says more.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "build_cuda.rs"]
mod build_cuda;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for dir in ["records", "rerank", "qa"] {
        records(dir);
    }
    kernels_id();
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        // The library's install name, which a program linked to it loads it
        // by: through the program's rpath, not the directory it was built in.
        println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libturbo.dylib");
    }
    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        build_cuda::cuda();
    }
    if env::var_os("CARGO_FEATURE_LEVELZERO").is_some() {
        levelzero();
    }
    if env::var_os("CARGO_FEATURE_LEVELZERO_ONEDNN").is_some() {
        onednn();
    }
    if env::var_os("CARGO_FEATURE_METAL").is_some() {
        metal();
    }
    if env::var_os("CARGO_FEATURE_HAILO").is_some() {
        hailo();
    }
}

/// The kernel sources the backends compile, whose hash names this
/// build's kernels in a tuning cache's key: kernels changed are a new
/// entry, and nothing else retires one.
const KERNEL_DIRS: [&str; 4] = ["cuda", "metal", "hailo", "levelzero"];

/// TURBO_KERNELS_ID: the FNV-1a hash of every file under KERNEL_DIRS, by
/// name and bytes in name order, as 16 hex digits.
fn kernels_id() {
    let mut files = Vec::new();
    for d in KERNEL_DIRS {
        println!("cargo:rerun-if-changed={d}");
        if let Ok(entries) = std::fs::read_dir(d) {
            files.extend(entries.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_file()));
        }
    }
    files.sort();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for f in &files {
        let name = f.to_string_lossy().replace('\\', "/");
        for b in name.bytes().chain(std::fs::read(f).unwrap_or_default()) {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    println!("cargo:rustc-env=TURBO_KERNELS_ID={h:016x}");
}

/// The levelzero backend's kernels, core/levelzero/encoder.cl, compiled to
/// SPIR-V by clang 20 or newer (TURBO_CLANG, else clang on the PATH) into
/// OUT_DIR, where the backend includes them. The driver builds them for the
/// device when a context first needs them.
fn levelzero() {
    compile_opencl_spirv("levelzero/encoder.cl", "levelzero_encoder.spv");
    compile_opencl_spirv("levelzero/heads.cl", "levelzero_heads.spv");
}

fn compile_opencl_spirv(source: &str, output_name: &str) {
    println!("cargo:rerun-if-changed={source}");
    println!("cargo:rerun-if-env-changed=TURBO_CLANG");
    let clang = env::var_os("TURBO_CLANG").unwrap_or_else(|| "clang".into());
    let shown = Path::new(&clang).display().to_string();
    let needs = "the levelzero feature needs clang 20 or newer, which compiles OpenCL C to SPIR-V with its own \
                 SPIR-V backend (--target=spirv64): set TURBO_CLANG to one";
    let version = Command::new(&clang)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| fail(&format!("{needs}; {shown} did not run: {e}")));
    // A compiler that names no clang version is let try with the flags
    // alone.
    let major = clang_major(&String::from_utf8_lossy(&version.stdout));
    if let Some(major) = major.filter(|&m| m < 20) {
        fail(&format!("{needs}; {shown} is clang {major}, whose SPIR-V target takes no --spirv-ext"));
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(output_name);
    let mut cmd = Command::new(&clang);
    // The kernels read a sub-group's operands with Intel's block reads.
    cmd.args(["-cl-std=CL3.0", "--target=spirv64", "-O2", "-mllvm", "--spirv-ext=+SPV_INTEL_subgroups"]);
    // Clang 20 hands spirv64 objects to llvm-spirv unless told to emit them
    // itself; clang 21 emits them itself, and the flag changes nothing.
    if major.is_some() {
        cmd.arg("-fintegrated-objemitter");
    }
    cmd.args(["-c", source]).arg("-o").arg(&out);
    let done = cmd.output().unwrap_or_else(|e| fail(&format!("{needs}; {shown} did not run: {e}")));
    let stderr = String::from_utf8_lossy(&done.stderr);
    if !done.status.success() {
        fail(&format!("{needs}; {cmd:?} failed:\n{stderr}"));
    }
    for line in stderr.lines().filter(|l| !l.trim().is_empty()) {
        println!("cargo:warning={line}");
    }
}

/// The major version in clang's --version output: "Ubuntu clang version
/// 20.1.2 (0ubuntu1~24.04.3)" is 20.
fn clang_major(version: &str) -> Option<u32> {
    let (_, rest) = version.split_once("clang version ")?;
    rest.split('.').next()?.trim().parse().ok()
}

/// For `levelzero-onednn`: core/levelzero/onednn.cpp, oneDNN's kernels
/// behind a C interface, built by the oneAPI compiler (TURBO_ICPX, else
/// icpx on the PATH) into a shared library in OUT_DIR, whose path the
/// library is compiled with (TURBO_ONEDNN_LIB) and opens at run time
/// (src/levelzero/onednn.rs). It is not linked: a link's run-time path
/// would reach only this package's own binaries and tests, so a binary of
/// another crate (turbo-bench) would not start. The oneAPI lib directory
/// next to the compiler is the shared library's run-time path for oneDNN
/// and the SYCL runtime.
fn onednn() {
    const SOURCE: &str = "levelzero/onednn.cpp";
    println!("cargo:rerun-if-changed={SOURCE}");
    println!("cargo:rerun-if-env-changed=TURBO_ICPX");
    let icpx = env::var_os("TURBO_ICPX").unwrap_or_else(|| "icpx".into());
    let needs = "the levelzero-onednn feature needs the oneAPI compiler (icpx) with oneDNN: set TURBO_ICPX to it";
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let lib = out_dir.join("libturbo_onednn.so");
    let resolved = Command::new("sh")
        .args(["-c", &format!("command -v {}", Path::new(&icpx).display())])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_else(|| fail(&format!("{needs}; {} is not on the PATH", Path::new(&icpx).display())));
    let oneapi_lib = Path::new(&resolved).parent().and_then(Path::parent).map(|p| p.join("lib"));
    let mut cmd = Command::new(&icpx);
    cmd.args(["-fsycl", "-O2", "-std=c++17", "-fPIC", "-shared", SOURCE, "-ldnnl", "-lze_loader", "-o"]).arg(&lib);
    if let Some(l) = &oneapi_lib {
        cmd.arg(format!("-Wl,-rpath,{}", l.display()));
    }
    let done =
        cmd.output().unwrap_or_else(|e| fail(&format!("{needs}; {} did not run: {e}", Path::new(&icpx).display())));
    if !done.status.success() {
        fail(&format!("{needs}; {cmd:?} failed:\n{}", String::from_utf8_lossy(&done.stderr)));
    }
    println!("cargo:rustc-env=TURBO_ONEDNN_LIB={}", lib.display());
}

const METAL_SOURCES: [&str; 1] = ["metal/backend.mm"];
const METAL_DEPENDS: [&str; 3] =
    ["metal/kernels.metal", "../include/turbo/turbo.h", "../include/turbo/turbo_backend.h"];

fn metal() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        fail("the metal feature builds only for macOS");
    }
    for f in METAL_SOURCES.iter().chain(&METAL_DEPENDS) {
        println!("cargo:rerun-if-changed={f}");
    }
    let sdk = Command::new("xcrun")
        .args(["--sdk", "macosx", "--show-sdk-version"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| {
            fail("xcrun --sdk macosx --show-sdk-version failed: the metal feature needs the Xcode command line tools")
        });
    let arch = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("aarch64") => "arm64",
        Ok("x86_64") => "x86_64",
        a => fail(&format!("the metal feature builds for arm64 and x86_64 Macs, not {a:?}")),
    };

    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    // The kernels' source as a C string the backend hands to Metal.
    let kernels = std::fs::read_to_string(manifest.join("metal/kernels.metal")).unwrap();
    let mut header = String::from("/* Written by build.rs. */\n");
    header += &format!("#define TURBO_METAL_SDK \"{sdk}\"\n");
    header += "static const char TURBO_METAL_KERNELS[] =\n";
    for line in kernels.lines() {
        header += &format!("    \"{}\\n\"\n", line.replace('\\', "\\\\").replace('"', "\\\""));
    }
    header += "    ;\n";
    std::fs::write(out.join("turbo_metal_build.h"), header).unwrap();

    let clang = Command::new("xcrun")
        .args(["--sdk", "macosx", "--find", "clang++"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()))
        .unwrap_or_else(|| fail("xcrun --find clang++ failed: the metal feature needs the Xcode command line tools"));
    let sysroot = Command::new("xcrun")
        .args(["--sdk", "macosx", "--show-sdk-path"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .filter(|p| !p.is_empty())
        .unwrap_or_else(|| {
            fail("xcrun --sdk macosx --show-sdk-path failed: the metal feature needs the Xcode command line tools")
        });
    let mut objects = Vec::new();
    for src in METAL_SOURCES {
        let obj = object(&out, src);
        run(Command::new(&clang)
            .args(["-c", "-O2", "-std=gnu++17", "-fobjc-arc", "-fobjc-arc-exceptions", "-fPIC", "-Wall", "-Wextra"])
            // The oldest macOS with what backend.mm calls and that the
            // SDK's libc++ still supports; rustc's x86_64 default is older.
            .args(["-arch", arch, "-mmacosx-version-min=11.0", "-isysroot", &sysroot])
            .arg("-I")
            .arg(manifest.join("../include"))
            .arg("-I")
            .arg(&out)
            .arg("-o")
            .arg(&obj)
            .arg(manifest.join(src)));
        objects.push(obj);
    }
    let archive = out.join("libturbo_metal.a");
    let _ = std::fs::remove_file(&archive);
    run(Command::new("xcrun").args(["ar", "crs"]).arg(&archive).args(&objects));

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=turbo_metal");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=dylib=c++");
}

const HAILO_SOURCES: [&str; 4] = ["hailo/backend.cpp", "hailo/devices.cpp", "hailo/embed.cpp", "hailo/frames.cpp"];
const HAILO_DEPENDS: [&str; 7] = [
    "hailo/devices.h",
    "hailo/embed.h",
    "hailo/quantize.h",
    "hailo/callback_image.h",
    "hailo/frame_reservations.h",
    "../include/turbo/turbo.h",
    "../include/turbo/turbo_backend.h",
];

fn hailo() {
    for f in HAILO_SOURCES.iter().chain(&HAILO_DEPENDS) {
        println!("cargo:rerun-if-changed={f}");
    }
    for v in ["TURBO_HAILORT_ROOT", "CXX"] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let root = env::var_os("TURBO_HAILORT_ROOT").filter(|s| !s.is_empty()).map_or_else(|| "/usr".into(), PathBuf::from);
    let header = root.join("include/hailo/hailort.h");
    if !header.is_file() {
        fail(&format!(
            "the hailo feature needs HailoRT's headers, and {} is not there: set TURBO_HAILORT_ROOT to the prefix \
             HailoRT is installed under",
            header.display()
        ));
    }
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_else(|_| env::consts::ARCH.to_owned());
    let lib = ["lib".to_owned(), format!("lib/{arch}-linux-gnu"), "lib64".to_owned()]
        .iter()
        .map(|d| root.join(d))
        .find(|d| d.join("libhailort.so").exists())
        .unwrap_or_else(|| {
            fail(&format!("no libhailort.so under {}/lib, lib/{arch}-linux-gnu or lib64", root.display()))
        });

    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let cxx = env::var_os("CXX").unwrap_or_else(|| "c++".into());
    let mut objects = Vec::new();
    for src in HAILO_SOURCES {
        let obj = object(&out, src);
        run(Command::new(&cxx)
            .args(["-c", "-O2", "-std=c++17", "-fPIC", "-Wall", "-Wextra"])
            .arg("-I")
            .arg(manifest.join("../include"))
            .arg("-I")
            .arg(root.join("include"))
            .arg("-o")
            .arg(&obj)
            .arg(manifest.join(src)));
        objects.push(obj);
    }
    let archive = out.join("libturbo_hailo.a");
    let _ = std::fs::remove_file(&archive);
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_owned());
    run(Command::new(ar).arg("crs").arg(&archive).args(&objects));

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=turbo_hailo");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=dylib=hailort");
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
}

/// Every `*.json` file in the benchmark directory, its file name
/// and its text, sorted by name, in OUT_DIR/<dir>.rs. The core parses
/// them when a capability is first asked for; the library opens no file.
fn records(directory: &str) {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let dir = manifest.join("../benchmarks").join(directory);
    // A directory: cargo looks at every file under it.
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut files: Vec<PathBuf> =
        std::fs::read_dir(&dir).map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default();
    files.retain(|p| p.is_file() && p.extension().is_some_and(|e| e == "json"));
    files.sort();
    let mut code = String::from("/* Written by build.rs. */\npub static EMBEDDED: &[(&str, &str)] = &[\n");
    for p in files {
        let name = p.file_name().unwrap().to_str().unwrap_or_else(|| fail(&format!("{}: not UTF-8", p.display())));
        let path = p.canonicalize().unwrap_or_else(|e| fail(&format!("{}: {e}", p.display())));
        let path = path.to_str().unwrap_or_else(|| fail(&format!("{}: not UTF-8", p.display())));
        // A record that is not even JSON fails the build here, by name; the
        // core's parser judges the rest when a capability is asked for.
        let bytes = std::fs::read(&p).unwrap_or_else(|e| fail(&format!("benchmarks/{directory}/{name}: {e}")));
        let text = std::str::from_utf8(&bytes)
            .unwrap_or_else(|e| fail(&format!("benchmarks/{directory}/{name}: not UTF-8: {e}")));
        if let Err(e) = serde_json::from_str::<serde_json::Value>(text) {
            fail(&format!("benchmarks/{directory}/{name}: not JSON: {e}"));
        }
        code.push_str(&format!("    ({name:?}, include_str!({path:?})),\n"));
    }
    code.push_str("];\n");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    std::fs::write(out.join(format!("{directory}.rs")), code).unwrap();
}

/// A source's object in OUT_DIR, named for its whole path under core/
/// (cuda/backend.cpp is cuda_backend.o), so no backend's object is
/// another's when several features are on.
pub(crate) fn object(out: &Path, src: &str) -> PathBuf {
    out.join(Path::new(src).with_extension("o").to_string_lossy().replace('/', "_"))
}

/// Run a compiler step; its warnings are shown, and a failure stops the build.
pub(crate) fn run(cmd: &mut Command) {
    let out = cmd.output().unwrap_or_else(|e| fail(&format!("{cmd:?}: {e}")));
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        fail(&format!("{cmd:?} failed:\n{}{stderr}", String::from_utf8_lossy(&out.stdout)));
    }
    for line in stderr.lines().filter(|l| !l.trim().is_empty()) {
        println!("cargo:warning={line}");
    }
    // MSVC's cl.exe writes its warnings to stdout, after the source's name.
    for line in String::from_utf8_lossy(&out.stdout).lines().filter(|l| l.contains(": warning ")) {
        println!("cargo:warning={line}");
    }
}

pub(crate) fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1);
}
