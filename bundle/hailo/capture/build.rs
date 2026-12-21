#[cfg(not(feature = "hailo"))]
fn main() {}

#[cfg(feature = "hailo")]
fn main() {
    use std::{env, path::PathBuf};
    println!("cargo:rerun-if-env-changed=TURBO_HAILORT_ROOT");
    println!("cargo:rerun-if-changed=infer.cpp");
    let root = PathBuf::from(env::var_os("TURBO_HAILORT_ROOT").unwrap_or_else(|| "/usr".into()));
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let lib = ["lib".to_owned(), format!("lib/{arch}-linux-gnu"), "lib64".to_owned()]
        .into_iter()
        .map(|dir| root.join(dir))
        .find(|dir| dir.join("libhailort.so").is_file())
        .expect("set TURBO_HAILORT_ROOT to the installation prefix containing libhailort.so");
    println!("cargo:rerun-if-changed={}", root.join("include/hailo").display());
    println!("cargo:rerun-if-changed={}", lib.join("libhailort.so").display());
    cc::Build::new().cpp(true).std("c++17").include(root.join("include")).file("infer.cpp").compile("capture");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=dylib=hailort");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
}
