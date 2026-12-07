//! Public context and model lifetime checks on Hailo-10H.

#![cfg(feature = "hailo")]

mod common;

use std::{path::PathBuf, ptr};

use common::*;
use turbo::*;

const KEY: &str = "TURBO_HAILO10H_SCHEDULER_BURST";

fn select(mode: Option<&str>) {
    // This binary runs a single test. Context creation reads the setting
    // synchronously, and no other context creation or inference is in flight.
    unsafe {
        match mode {
            None => std::env::remove_var(KEY),
            Some(value) => std::env::set_var(KEY, value),
        }
    }
}

fn vector(model: &Loaded) -> Vec<f32> {
    let s = Session::create(model.m, Some(&session_desc(1, 0, TURBO_PRECISION_MODEL))).unwrap();
    let v = s.embed(&["sentence number 3 about item 8"], None).unwrap().remove(0);
    assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| *x != 0.0));
    v
}

#[test]
#[ignore = "needs Hailo-10H and TURBO_TEST_BUNDLE with a HEF for it"]
fn a_shared_device_rejects_mode_changes_until_released() {
    let path = turbo_pins::require(PathBuf::from(std::env::var_os("TURBO_TEST_BUNDLE").unwrap()));
    let device = |rt| first_of(rt, "hailo").expect("no Hailo device");
    let open = || Loaded::load_on(&path, device).unwrap();
    select(None);
    let default = open();
    select(Some("32"));
    assert_eq!(vector(&default), vector(&open()));
    drop(default);
    let modes = [Some("direct"), Some("1"), Some("32")];
    for from in modes {
        for to in modes {
            if from == to {
                continue;
            }
            select(from);
            let held = open();
            let expected = vector(&held);
            select(to);
            let mut ctx = ptr::null_mut();
            let mut err = new_error();
            let rc = unsafe { turbo_context_create(held.rt, device(held.rt), &mut ctx, &mut err) };
            assert_eq!(rc, turbo::status::INVALID_STATE, "{from:?} -> {to:?}");
            assert!(ctx.is_null());
            assert_eq!(vector(&held), expected);
            drop(held);
            assert_eq!(vector(&open()), expected);
        }
    }
}
