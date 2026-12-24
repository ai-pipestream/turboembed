//! The header against the library: turbo.h compiles standalone as C11 and
//! C++17, the Rust mirrors of its structs have the C compiler's layout, and
//! a C program linked against libturbo makes a context and buffers on the
//! CPU, loads a model there, gets the upstream ids, and embeds two texts;
//! another returns int8 and ubinary codes and checks them itself; a third
//! calls every analyzer and analysis result function.

#[path = "../c_link/mod.rs"]
mod c_link;
#[path = "../common/mod.rs"]
mod common;

mod analyzer;
mod constants;
mod embed_example;
mod header;
mod program;
mod quantized;

use c_link::link_turbo;
use std::path::{Path, PathBuf};
use std::process::Command;
use turbo_scratch::Scratch;

fn include() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../include")
}

fn scratch(name: &str) -> Scratch {
    let d = Scratch::at(std::env::temp_dir().join(format!("turbo-abi-{}-{name}", std::process::id())));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(cmd: &mut Command) -> String {
    let out = cmd.output().unwrap_or_else(|e| panic!("{cmd:?}: {e} (a C compiler is required)"));
    assert!(
        out.status.success(),
        "{cmd:?} failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    // A C program's stdout is in text mode: on Windows each \n is \r\n.
    String::from_utf8(out.stdout).unwrap().replace("\r\n", "\n")
}

#[test]
fn c_library_has_a_separate_target_for_both_cargo_layouts() {
    for test in ["debug/deps/abi-test", "debug/build/turbo/abc/out/abi-test"] {
        assert_eq!(c_link::fixture_dir(Path::new(test)), Path::new("c-abi/debug"));
    }
    let test = Path::new("build/project/target/release/deps/abi-test");
    assert_eq!(c_link::fixture_dir(test), Path::new("build/project/target/c-abi/release"));
}

/// `source` built as a C11 program linked against libturbo as it is now,
/// in a scratch directory, which is returned with the program's path.
fn compile(name: &str, source: &str) -> (Scratch, PathBuf) {
    let d = scratch(name);
    std::fs::write(d.join("p.c"), source).unwrap();
    let mut cc = Command::new("cc");
    cc.args(["-std=c11", "-Wall", "-Werror", "-o"]).arg(d.join("p")).arg(d.join("p.c")).arg("-I").arg(include());
    link_turbo(&mut cc);
    // The MSVC C runtime has the math functions; there is no libm.
    if !cfg!(target_env = "msvc") {
        cc.arg("-lm");
    }
    run(&mut cc);
    let program = d.join("p");
    (d, program)
}
