//! Probe (not for merge): captures beside session and buffer releases on
//! another thread.

#![cfg(feature = "cuda")]

mod common;
#[path = "cuda_support/mod.rs"]
mod cuda_support;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use common::*;
use cuda_support::*;
use turbo::*;

fn open_beside(test: &str, churn: impl Fn() + Sync) {
    let l = on_cuda(&tiny_bundle());
    let m = l.m as usize;
    let done = AtomicBool::new(false);
    let laps = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                churn();
                laps.fetch_add(1, Ordering::Relaxed);
            }
        });
        for i in 0..200 {
            let opened = Session::create(m as *mut turbo_model, None);
            if opened.is_err() {
                done.store(true, Ordering::Relaxed);
            }
            assert!(opened.is_ok(), "{test} session {i}: {:?}", opened.err());
        }
        done.store(true, Ordering::Relaxed);
    });
    println!("{test}: churn laps {}", laps.load(Ordering::Relaxed));
}

#[test]
fn sessions_open_while_other_sessions_close() {
    let _t = turn();
    let test = "sessions_open_while_other_sessions_close";
    let Some(_) = cuda_device(test) else { return };
    let other = on_cuda(&tiny_bundle());
    let om = other.m as usize;
    open_beside(test, || drop(Session::create(om as *mut turbo_model, None).unwrap()));
}

#[test]
fn sessions_open_while_buffers_come_and_go() {
    let _t = turn();
    let test = "sessions_open_while_buffers_come_and_go";
    let Some(device) = cuda_device(test) else { return };
    let rt = Rt::new();
    let ctx = context(&rt, device);
    let c = ctx.0 as usize;
    open_beside(test, || {
        let ctx = Ctx(c as *mut turbo_context, false);
        drop(ctx.alloc(TURBO_PLACE_PINNED, 1 << 16).unwrap());
        drop(ctx.alloc(TURBO_PLACE_DEVICE, 1 << 16).unwrap());
    });
}

#[test]
fn sessions_open_while_models_come_and_go() {
    let _t = turn();
    let test = "sessions_open_while_models_come_and_go";
    let Some(_) = cuda_device(test) else { return };
    let dir = tiny_bundle();
    open_beside(test, || drop(on_cuda(&dir)));
}
