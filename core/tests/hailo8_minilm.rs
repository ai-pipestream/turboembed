//! Longer MiniLM passages from Chapter I of Pride and Prejudice (#3236).
//! Run with a pinned all-MiniLM-L6-v2 bundle containing a Hailo-8 HEF.

#![cfg(feature = "hailo")]

mod common;
#[path = "common/vector_agreement.rs"]
mod vector_agreement;

use std::path::PathBuf;
use std::ptr;

use common::*;
use turbo::*;

#[test]
#[ignore = "requires Hailo-8 and TURBO_TEST_BUNDLE containing MiniLM S128"]
fn long_passages_match_cpu_exact() {
    let bundle = turbo_pins::require(PathBuf::from(std::env::var_os("TURBO_TEST_BUNDLE").expect("TURBO_TEST_BUNDLE")));
    let texts: Vec<_> = include_str!("../../testdata/hailo8-minilm/chapter-i.txt").lines().collect();
    assert_eq!(texts.len(), 4);
    let reference = Loaded::load_on(&bundle, cpu).unwrap();
    let exact = Session::create(reference.m, Some(&session_desc(4, 128, TURBO_PRECISION_EXACT))).unwrap();
    assert_eq!(exact.info().compute_dtype, TURBO_DTYPE_F32);
    let expected = exact.embed(&texts, None).unwrap();

    let accelerator = Loaded::load_on(&bundle, |rt| {
        let device = first_of(rt, "hailo").expect("a Hailo device");
        let mut info: turbo_device_info = unsafe { std::mem::zeroed() };
        info.struct_size = size_of::<turbo_device_info>() as u32;
        assert_eq!(unsafe { turbo_runtime_device_info(rt, device, &mut info, ptr::null_mut()) }, 0);
        assert_eq!(field(&info.arch), "hailo8");
        device
    })
    .unwrap();
    let model = Session::create(accelerator.m, Some(&session_desc(4, 128, TURBO_PRECISION_MODEL))).unwrap();
    assert_eq!(model.info().compute_dtype, TURBO_DTYPE_I8);
    model.write_text(&texts, None).unwrap();
    let result = model.run().unwrap();
    assert_eq!(result.info().stage[TURBO_EMBED_STAGE_ENCODE], TURBO_STAGE_DEVICE);
    let actual = result.rows();
    assert_eq!(actual.len(), texts.len());
    assert!(actual.iter().all(|v| v.len() == 384));
    let cosine = vector_agreement::least_cosine(&actual, &expected);
    assert!(cosine >= conformance::I8_MIN_COSINE, "minimum same-passage cosine to CPU Exact: {cosine}");
}
