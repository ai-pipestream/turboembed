//! Public CPU calls must report allocator refusal even when it persists.

mod common;
#[path = "common/deberta.rs"]
mod deberta_common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ffi::CStr;
use std::ptr;

use common::*;
use turbo::*;

struct FailingAllocator;

#[derive(Clone, Copy)]
enum State {
    Allow,
    FailAt(usize, usize),
    Refusing,
}

thread_local! {
    static STATE: Cell<State> = const { Cell::new(State::Allow) };
}

fn refuse(size: usize, align: usize) -> bool {
    STATE
        .try_with(|state| match state.get() {
            State::Allow => false,
            State::FailAt(bytes, alignment) if size == bytes && align == alignment => {
                state.set(State::Refusing);
                true
            }
            State::FailAt(..) => false,
            State::Refusing => true,
        })
        .unwrap_or(false)
}

unsafe impl GlobalAlloc for FailingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if refuse(layout.size(), layout.align()) { ptr::null_mut() } else { unsafe { System.alloc(layout) } }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if refuse(layout.size(), layout.align()) { ptr::null_mut() } else { unsafe { System.alloc_zeroed(layout) } }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if refuse(size, layout.align()) { ptr::null_mut() } else { unsafe { System.realloc(ptr, layout, size) } }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: FailingAllocator = FailingAllocator;

fn with_refusal(bytes: usize, align: usize, call: impl FnOnce() -> i32) -> i32 {
    STATE.set(State::FailAt(bytes, align));
    let rc = call();
    assert!(matches!(STATE.replace(State::Allow), State::Refusing));
    rc
}

fn check_error(rc: i32, err: &turbo_error, expected: &str) {
    assert_eq!(rc, status::OUT_OF_MEMORY);
    assert_eq!((err.code, err.field), (rc, 0));
    assert_eq!(field(&err.message), expected);
    assert_eq!(unsafe { CStr::from_ptr(turbo_last_error_message()) }.to_str().unwrap(), expected);
}

#[test]
fn cpu_buffer_reports_persistent_allocation_refusal() {
    let loaded = tiny();
    let desc = turbo_buffer_desc {
        struct_size: size_of::<turbo_buffer_desc>() as u32,
        placement: TURBO_PLACE_HOST,
        dtype: TURBO_DTYPE_F32,
        ndim: 1,
        shape: [257, 0],
        bytes: 0,
    };
    let mut err = new_error();
    let sentinel = ptr::dangling_mut();
    let mut out = sentinel;
    let expected = "cpu backend, buffer_alloc: 1028 bytes of host memory";
    let rc = with_refusal(1028, 64, || unsafe { turbo_buffer_alloc(loaded.ctx, &desc, &mut out, &mut err) });
    check_error(rc, &err, expected);
    assert_eq!(out, sentinel);

    let rc = with_refusal(1028, 64, || unsafe { turbo_buffer_alloc(loaded.ctx, &desc, &mut out, ptr::null_mut()) });
    assert_eq!(rc, status::OUT_OF_MEMORY);
    assert_eq!(unsafe { CStr::from_ptr(turbo_last_error_message()) }.to_str().unwrap(), expected);
    assert_eq!(out, sentinel);
}

#[test]
fn cpu_session_reports_persistent_allocation_refusal() {
    let loaded = tiny();
    let desc = turbo_session_desc {
        struct_size: size_of::<turbo_session_desc>() as u32,
        max_batch: 3,
        max_seq: 8,
        precision: TURBO_PRECISION_EXACT,
        tuning: TURBO_AUTOTUNE_OFF,
        tuning_budget_ms: 0,
        cpu_threads: 1,
        max_ranges: 0,
    };
    let mut err = new_error();
    let sentinel = ptr::dangling_mut();
    let mut out = sentinel;
    let bytes = 3 * loaded.info().dim as usize * size_of::<f32>();
    let expected = format!("cpu backend, session_open: {bytes} bytes for the session's vectors");
    let rc = with_refusal(bytes, 64, || unsafe { turbo_session_create(loaded.m, &desc, &mut out, &mut err) });
    check_error(rc, &err, &expected);
    assert_eq!(out, sentinel);
}

#[test]
fn cpu_session_reports_packed_weight_refusal() {
    let loaded = tiny();
    let mut desc = session_desc(1, 8, TURBO_PRECISION_EXACT);
    desc.cpu_threads = 1;
    let bytes = 3 * loaded.info().dim as usize * size_of::<f32>();
    check_session_refusal(&loaded, &desc, bytes, align_of::<f32>(), "for the model's packed weights");
}

#[test]
fn cpu_session_reports_scratch_refusal() {
    let loaded = tiny();
    let mut desc = session_desc(64, 64, TURBO_PRECISION_EXACT);
    desc.cpu_threads = 1;
    let bytes = 64 * 64 * loaded.info().dim as usize * size_of::<f32>();
    check_session_refusal(&loaded, &desc, bytes, align_of::<f32>(), "of scratch for the session");
}

#[test]
fn static_session_reports_row_refusal() {
    let loaded = Loaded::load(&testdata().join("tiny-static-bundle")).unwrap();
    let mut desc = session_desc(3, 7, TURBO_PRECISION_EXACT);
    desc.cpu_threads = 1;
    check_session_refusal(&loaded, &desc, 3 * 7 * size_of::<u32>(), align_of::<u32>(), "for the session's rows");
}

#[test]
fn cold_deberta_session_retries_weight_packing_after_refusal() {
    let shape = &deberta_common::TINY;
    let fixture = deberta_common::fixture("deberta-weight-allocation-failure", shape);
    let loaded = fixture.load().unwrap();
    let mut desc = session_desc(2, 13, TURBO_PRECISION_EXACT);
    desc.cpu_threads = 1;
    let bytes = (2 * shape.buckets * 3 * shape.hidden) as usize * size_of::<f32>();
    check_session_refusal(&loaded, &desc, bytes, align_of::<f32>(), "for the DeBERTa weights");
}

#[test]
fn deberta_session_reports_workspace_refusal() {
    let fixture = deberta_common::fixture("deberta-allocation-failure", &deberta_common::TINY);
    let loaded = fixture.load().unwrap();
    let mut desc = session_desc(2, 13, TURBO_PRECISION_EXACT);
    desc.cpu_threads = 1;
    drop(Session::create(loaded.m, Some(&desc)).unwrap());
    check_session_refusal(&loaded, &desc, 13, align_of::<bool>(), "for the DeBERTa workspace");
}

fn check_session_refusal(loaded: &Loaded, desc: &turbo_session_desc, bytes: usize, align: usize, reason: &str) {
    let mut err = new_error();
    let sentinel = ptr::dangling_mut();
    let mut out = sentinel;
    let rc = with_refusal(bytes, align, || unsafe { turbo_session_create(loaded.m, desc, &mut out, &mut err) });
    let expected = format!("cpu backend, session_open: {bytes} bytes {reason}");
    check_error(rc, &err, &expected);
    assert_eq!(out, sentinel);
    assert_eq!(unsafe { turbo_session_create(loaded.m, desc, &mut out, &mut err) }, status::OK);
    assert!(!out.is_null() && out != sentinel);
    unsafe { turbo_session_release(out) };
}
