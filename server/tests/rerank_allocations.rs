//! An oversized or mismatched rerank result is refused before either
//! column is copied.

#![cfg(feature = "full")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use turbo_analysis::{Ix, Key, ModelRef};
use turbo_analysis_embed::Reranked;
use turbo_analysis_layers::Chunks;
use turbo_kserve::api::{TURBO_E_CAPACITY, TURBO_E_INVALID_ARGUMENT};
use turbo_kserve::proto::result::RerankScoresResult;
use turbo_kserve::results::{MAX_RERANK_ITEMS, Wire, rerank::RerankScores};

/// Records the largest single allocation this thread makes.
struct Largest;
thread_local! { static LARGEST: Cell<usize> = const { Cell::new(0) }; }
fn note(size: usize) {
    LARGEST.with(|c| c.set(c.get().max(size)));
}
unsafe impl GlobalAlloc for Largest {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        note(size);
        unsafe { System.realloc(ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: Largest = Largest;

/// The largest allocation `f` makes; the refusal's own message is small.
fn largest<T>(f: impl FnOnce() -> T) -> (T, usize) {
    LARGEST.with(|c| c.set(0));
    let out = f();
    (out, LARGEST.with(Cell::get))
}

const SMALL: usize = 4096;

#[test]
fn over_the_limit_or_mismatched_copies_no_column() {
    let n = MAX_RERANK_ITEMS as usize + 1;
    let model = ModelRef { id: "org/reranker".into(), revision: "v1".into(), sha256: String::new() };
    let over = Reranked {
        source: Key::<Chunks>::DEFAULT,
        items: (0..n as u32).map(Ix::new).collect(),
        scores: vec![1.0; n],
        model: model.clone(),
        query_tokens: None,
    };
    let (e, size) = largest(|| RerankScores::new(&over).unwrap_err());
    assert_eq!(e.code, TURBO_E_CAPACITY);
    assert!(size < SMALL, "new copied {size} bytes before refusing");

    let mismatched = Reranked { items: vec![Ix::new(0)], query_tokens: None, ..over };
    let (e, size) = largest(|| RerankScores::new(&mismatched).unwrap_err());
    assert_eq!(e.code, TURBO_E_INVALID_ARGUMENT);
    assert!(size < SMALL, "new copied {size} bytes before refusing");

    let msg = RerankScoresResult { item: vec![1; n], score: vec![1.0; n], ..Default::default() };
    let (e, size) = largest(|| RerankScores::from_msg(&msg).unwrap_err());
    assert_eq!(e.code, TURBO_E_CAPACITY);
    assert!(size < SMALL, "from_msg copied {size} bytes before refusing");

    let msg = RerankScoresResult { item: vec![1], score: vec![1.0; n], ..Default::default() };
    let (e, size) = largest(|| RerankScores::from_msg(&msg).unwrap_err());
    assert_eq!(e.code, TURBO_E_INVALID_ARGUMENT);
    assert!(size < SMALL, "from_msg copied {size} bytes before refusing");
}
