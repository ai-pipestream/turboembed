//! The conformance check: a bundle's reference cases run through the C
//! interface on one device, and compared with the vectors the upstream
//! pipeline produced. The same test serves every backend; docs/conformance.md
//! says how to run it and what it checks.
//!
//! TURBO_TEST_BUNDLE names the bundle directory, absolute or relative to
//! the workspace root; without it, the small sealed bundle in
//! testdata/tiny-bert-bundle, and the sealed tiny ModernBERT and
//! nomic-bert besides. TURBO_TEST_DEVICE names the device, as a
//! runtime device index or a backend name (the first device that backend
//! lists). TURBO_TEST_REQUIRE_<BACKEND>=1 requires a matching selection.
//! Otherwise the default is CPU. TURBO_TEST_PRECISION names the session's
//! precision, model, fastest or exact; without it, model. The checks of
//! rerank, extractive QA, token vectors and sparse terms are in
//! conformance/tasks.rs.

mod common;
#[path = "qa/common.rs"]
mod qa_common;
#[path = "rerank/common.rs"]
mod rerank_common;
#[path = "conformance/scores.rs"]
mod scores;
#[path = "conformance/tasks.rs"]
mod tasks;

use std::path::{Path, PathBuf};
use std::ptr;
use turbo_scratch::Scratch;

use common::*;
use serde_json::Value;
use turbo::*;

/// TURBO_TEST_BUNDLE, a relative path read from the workspace root (cargo
/// runs tests in the package directory), or None.
fn named_bundle() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("TURBO_TEST_BUNDLE")?);
    Some(turbo_pins::require(if p.is_absolute() {
        p
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(p)
    }))
}

fn bundle() -> PathBuf {
    named_bundle().unwrap_or_else(tiny_bundle)
}

/// Check the backend at the selected runtime index, even for a numeric selector.
fn select_device(
    named: Option<&str>,
    backends: &[impl AsRef<str>],
    required: impl IntoIterator<Item = &'static str>,
) -> Result<u32, String> {
    let name = named.unwrap_or("cpu");
    let index = match name.parse::<u32>() {
        Ok(index) => index as usize,
        Err(_) => backends
            .iter()
            .position(|backend| backend.as_ref() == name)
            .ok_or_else(|| format!("TURBO_TEST_DEVICE={name}: no device of that backend is listed"))?,
    };
    let actual = backends.get(index).ok_or_else(|| format!("TURBO_TEST_DEVICE={name}: no such device index"))?;
    for backend in required {
        turbo_pins::check_test_device(named.map(|_| actual.as_ref()), Some(backend))?;
    }
    Ok(index as u32)
}

fn backend_at(rt: *mut turbo_runtime, index: u32) -> String {
    let mut info: turbo_device_info = unsafe { std::mem::zeroed() };
    info.struct_size = size_of::<turbo_device_info>() as u32;
    assert_eq!(unsafe { turbo_runtime_device_info(rt, index, &mut info, ptr::null_mut()) }, 0);
    field(&info.backend)
}

fn device(rt: *mut turbo_runtime) -> u32 {
    let named = std::env::var_os("TURBO_TEST_DEVICE");
    let name = named.as_ref().map(|s| s.to_str().expect("invalid TURBO_TEST_DEVICE"));
    let mut n = 0;
    assert_eq!(unsafe { turbo_runtime_device_count(rt, &mut n, ptr::null_mut()) }, 0);
    let backends: Vec<_> = (0..n).map(|index| backend_at(rt, index)).collect();
    let required = ["npu", "cuda", "levelzero", "metal", "hailo"]
        .into_iter()
        .filter_map(|backend| turbo_pins::device_required(&[backend]));
    select_device(name, &backends, required).unwrap_or_else(|e| panic!("{e}"))
}

fn device_backend() -> String {
    let mut rt = ptr::null_mut();
    assert_eq!(unsafe { turbo_runtime_create(ptr::null(), &mut rt, ptr::null_mut()) }, 0);
    let backend = backend_at(rt, device(rt));
    unsafe { turbo_runtime_release(rt) };
    backend
}

#[test]
fn required_backend_checks_the_resolved_device() {
    let devices = ["npu", "cpu", "levelzero", "npu"];
    assert_eq!(select_device(None, &devices, []), Ok(1));
    assert_eq!(select_device(Some("npu"), &devices, ["npu"]), Ok(0));
    assert_eq!(select_device(Some("3"), &devices, ["npu"]), Ok(3));
    assert_eq!(select_device(Some("2"), &devices, ["levelzero"]), Ok(2));
    for named in [None, Some("cpu"), Some("1"), Some("levelzero")] {
        let error = select_device(named, &devices, ["npu"]).unwrap_err();
        assert!(error.contains("TURBO_TEST_REQUIRE_NPU"), "{error}");
    }
    assert!(select_device(Some("npu"), &devices, ["npu", "cuda"]).is_err());
    assert!(select_device(Some("4"), &devices, []).is_err());
    assert!(select_device(Some("npu"), &["cpu"], ["npu"]).is_err());
}

/// The precision TURBO_TEST_PRECISION names, or MODEL.
fn precision() -> u32 {
    match std::env::var("TURBO_TEST_PRECISION").as_deref() {
        Err(_) | Ok("model") => TURBO_PRECISION_MODEL,
        Ok("fastest") => TURBO_PRECISION_FASTEST,
        Ok("exact") => TURBO_PRECISION_EXACT,
        Ok(p) => panic!("TURBO_TEST_PRECISION={p}: model, fastest or exact"),
    }
}

#[test]
fn every_reference_case_matches_upstream() {
    conformance::check(&bundle(), device, precision());
}

/// The sealed tiny ModernBERT and nomic-bert (#1461) on the device, when
/// its backend runs those families; a backend that does not is held to
/// refusing them by core/tests/rotary_load.rs.
#[test]
fn the_rotary_bundles_match_upstream() {
    let backend = device_backend();
    if turbo::model::runs_family(&backend, backend::TURBO_FAMILY_MODERNBERT).is_err() {
        eprintln!("skipped: the {backend} backend runs no rotary family");
        return;
    }
    for name in ["tiny-modernbert-bundle", "tiny-nomic-bundle"] {
        conformance::check(&testdata().join(name), device, precision());
    }
}

/// The small bundle as a fixed-shape artifact of 32 tokens would have it:
/// the cases longer than that are refused with TURBO_E_CAPACITY, and the
/// rest still match.
#[test]
fn a_fixed_shape_refuses_the_cases_it_cannot_hold() {
    // The bundle is the small one's raw weights, which a backend that loads
    // only compiled artifacts never takes; a real bundle covers it there.
    let backend = device_backend();
    let raw = backend::format_bit(backend::TURBO_FORMAT_SAFETENSORS);
    if let Some(b) = backend::linked().iter().find(|b| b.name() == backend)
        && b.formats() & raw == 0
    {
        eprintln!("skipped: the {backend} backend does not load FORMAT_SAFETENSORS");
        return;
    }
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-conformance-{}-fixed", std::process::id())));
    for f in ["tokenizer.json", "reference/reference.safetensors", "weights/model.safetensors"] {
        std::fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
        std::fs::copy(tiny_bundle().join(f), dir.join(f)).unwrap();
    }
    let mut m: Value = serde_json::from_slice(&std::fs::read(tiny_bundle().join("manifest.json")).unwrap()).unwrap();
    m["artifacts"][0]["fixed_seq"] = 32.into();
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    let long = conformance::check(&dir, device, precision());
    assert!(long > 0, "some case is longer than 32 tokens");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "needs a real bundle directory in TURBO_TEST_BUNDLE"]
fn a_real_bundle_matches_its_reference() {
    conformance::check(&named_bundle().expect("TURBO_TEST_BUNDLE is not set"), device, precision());
}
