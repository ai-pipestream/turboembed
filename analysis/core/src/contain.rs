//! Which panics this library contains.
//!
//! An annotator, a predicate, a projection or a DAG step that panics fails
//! only the documents it was running on: the library catches the panic and
//! reports it as that document's error. A host that ends its process on a
//! panic, from a panic hook, would otherwise end it before the library's
//! `catch_unwind` runs, because a hook runs first.
//!
//! [`panic_is_contained`] lets such a hook tell the two apart. Every catch
//! of this library runs its closure with a per-thread depth raised, so a
//! panic raised inside it, on that thread, sees `true`. A step this library
//! runs on another thread (a pool worker, a scoped thread for a stage with
//! several steps) goes through one of these catches on that thread, so it
//! is covered too. A panic anywhere else sees `false`.

use std::cell::Cell;
use std::panic::UnwindSafe;

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Whether a panic raised now, on this thread, would be caught by this
/// library and turned into a document's or a query's error. Meant to be
/// called from a panic hook.
pub fn panic_is_contained() -> bool {
    DEPTH.with(Cell::get) > 0
}

/// Lowers the depth when the closure returns or its panic unwinds past it.
struct Raised;

impl Raised {
    fn new() -> Self {
        DEPTH.with(|d| d.set(d.get() + 1));
        Raised
    }
}

impl Drop for Raised {
    fn drop(&mut self) {
        DEPTH.with(|d| d.set(d.get() - 1));
    }
}

/// `std::panic::catch_unwind` with the depth raised for `f`. Every catch
/// that turns a panic into a document's error uses this one.
pub(crate) fn catch_unwind<R>(f: impl FnOnce() -> R + UnwindSafe) -> std::thread::Result<R> {
    std::panic::catch_unwind(move || {
        let _raised = Raised::new();
        f()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::AssertUnwindSafe;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    static HOOK: Mutex<()> = Mutex::new(());

    /// Runs `f` with a hook that records what `panic_is_contained` said.
    fn seen_by_hook(f: impl FnOnce() + UnwindSafe) -> bool {
        let _one = HOOK.lock().unwrap_or_else(|e| e.into_inner());
        static SEEN: AtomicBool = AtomicBool::new(false);
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| SEEN.store(panic_is_contained(), Ordering::SeqCst)));
        let _ = std::panic::catch_unwind(f);
        std::panic::set_hook(previous);
        SEEN.load(Ordering::SeqCst)
    }

    #[test]
    fn a_panic_inside_a_library_catch_is_contained() {
        assert!(seen_by_hook(|| {
            let _ = catch_unwind(|| panic!("annotator"));
        }));
    }

    #[test]
    fn a_panic_outside_every_library_catch_is_not() {
        assert!(!seen_by_hook(|| panic!("host")));
    }

    #[test]
    fn the_depth_comes_back_down_after_a_caught_panic_and_after_a_return() {
        let _ = catch_unwind(|| panic!("annotator"));
        assert!(!panic_is_contained());
        assert_eq!(catch_unwind(|| 7).ok(), Some(7));
        assert!(!panic_is_contained());
        let nested = catch_unwind(AssertUnwindSafe(|| {
            let _ = catch_unwind(|| panic!("inner"));
            panic_is_contained()
        }));
        assert_eq!(nested.ok(), Some(true));
        assert!(!panic_is_contained());
    }

    #[test]
    fn another_thread_is_not_contained_by_this_one() {
        let other = catch_unwind(|| std::thread::spawn(panic_is_contained).join().unwrap());
        assert_eq!(other.ok(), Some(false));
    }
}
