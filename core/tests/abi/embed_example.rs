//! Run the documented C example with the CPU between two accelerators.
//! Only device discovery and index translation are simulated. The ABI
//! harness links a CPU build and the embedding uses that real device.

use crate::{common::tiny_bundle, compile, run};
use std::process::Command;

const EMBED: &str = include_str!("../../../docs/setup/embed.c");
const DEVICES: &str = r#"
#include <stdio.h>
#include <turbo/turbo.h>

static int32_t devices(turbo_runtime *rt, uint32_t *count, turbo_error *err) {
    (void)rt;
    (void)err;
    *count = DEVICE_COUNT;
    return TURBO_OK;
}

static int32_t device_info(turbo_runtime *rt, uint32_t i, turbo_device_info *info, turbo_error *err) {
    if (i == 1) return turbo_runtime_device_info(rt, 0, info, err);
    info->kind = i == 0 ? TURBO_DEVICE_NPU : TURBO_DEVICE_GPU;
    snprintf(info->backend, sizeof info->backend, "%s", i == 0 ? "npu" : "cuda");
    return TURBO_OK;
}

static int32_t context(turbo_runtime *rt, uint32_t i, turbo_context **out, turbo_error *err) {
    printf("requested index %u\n", i);
    return turbo_context_create(rt, i == 1 ? 0 : UINT32_MAX, out, err);
}

#define turbo_runtime_device_count devices
#define turbo_runtime_device_info device_info
#define turbo_context_create context
"#;

#[test]
fn embed_selects_cpu_by_device_info_and_honors_explicit_indices() {
    let source = ["#define DEVICE_COUNT 3\n", DEVICES, EMBED].concat();
    let (_scratch, program) = compile("embed-example", &source);
    let example = |selector: &str| {
        let mut cmd = Command::new(&program);
        cmd.arg(tiny_bundle()).args([selector, "model"]);
        cmd
    };
    for selector in ["cpu", "1"] {
        let out = run(&mut example(selector));
        assert!(out.contains("requested index 1\n"), "{out}");
        assert!(out.contains("2 vectors of 32 values;"), "{out}");
    }

    // The macOS archive smoke uses the largest valid index to list devices.
    for index in ["0", "4294967295"] {
        let explicit = example(index).output().unwrap();
        assert_eq!(explicit.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&explicit.stdout).contains(&format!("requested index {index}")));
        assert!(String::from_utf8_lossy(&explicit.stderr).contains("turbo_context_create"));
    }

    for invalid in ["", "-1", "+1", " 1", "1x", "4294967296", "cpu0"] {
        let failure = example(invalid).output().unwrap();
        assert_eq!(failure.status.code(), Some(2), "{invalid:?}");
        assert!(String::from_utf8_lossy(&failure.stderr).starts_with("usage: "));
    }
}

#[test]
fn embed_refuses_cpu_on_an_npu_only_runtime() {
    let source = ["#define DEVICE_COUNT 1\n", DEVICES, EMBED].concat();
    let (_scratch, program) = compile("embed-npu-only", &source);
    let missing = Command::new(program).arg(tiny_bundle()).args(["cpu", "model"]).output().unwrap();
    assert_eq!(missing.status.code(), Some(1));
    assert!(!String::from_utf8_lossy(&missing.stdout).contains("requested index"));
    assert!(String::from_utf8_lossy(&missing.stderr).contains("no CPU device"));
}
