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
//!
//! The answer is for the thread that asks. A thread an annotator starts
//! for itself is not inside a catch of this library, so a panic there sees
//! `false` even when the annotator hands it on to the thread that is. The
//! worker pool's own backstop catch is left out on purpose: it drops a
//! panic without making it any document's error.

use std::cell::Cell;
use std::panic::UnwindSafe;

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Whether a panic raised now, on this thread, would be caught by this
/// library instead of unwinding into its caller: it becomes the error of
/// the document it was raised for. Meant to be called from a panic hook.
/// It says nothing about a build with `panic = "abort"`, where nothing is
/// caught.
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
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::{Arc, Mutex};

    static HOOK: Mutex<()> = Mutex::new(());

    /// Runs `f` with a hook that records what `panic_is_contained` said for
    /// a panic on this thread: `None` when it saw none. Panics of other
    /// tests, on their threads, go to the hook that was there before.
    fn seen_by_hook(f: impl FnOnce() + UnwindSafe) -> Option<bool> {
        let _one = HOOK.lock().unwrap_or_else(|e| e.into_inner());
        let seen = Arc::new(AtomicU8::new(0));
        let previous = Arc::new(std::panic::take_hook());
        let (record, forward, me) = (Arc::clone(&seen), Arc::clone(&previous), std::thread::current().id());
        std::panic::set_hook(Box::new(move |info| {
            if std::thread::current().id() == me {
                record.store(1 + u8::from(panic_is_contained()), Ordering::SeqCst);
            } else {
                forward(info);
            }
        }));
        let _ = std::panic::catch_unwind(f);
        drop(std::panic::take_hook());
        std::panic::set_hook(Box::new(move |info| previous(info)));
        match seen.load(Ordering::SeqCst) {
            0 => None,
            said => Some(said == 2),
        }
    }

    #[test]
    fn a_panic_inside_a_library_catch_is_contained() {
        let seen = seen_by_hook(|| {
            let _ = catch_unwind(|| panic!("annotator"));
        });
        assert_eq!(seen, Some(true));
    }

    #[test]
    fn a_panic_outside_every_library_catch_is_not() {
        assert_eq!(seen_by_hook(|| panic!("host")), Some(false));
    }

    #[test]
    fn a_panic_after_a_caught_one_is_not_contained() {
        let seen = seen_by_hook(|| {
            let caught: std::thread::Result<()> = catch_unwind(|| panic!("annotator"));
            assert!(caught.is_err());
            panic!("host, after the library caught one");
        });
        assert_eq!(seen, Some(false));
    }

    #[test]
    fn a_panic_in_the_outer_catch_after_a_nested_one_is_still_contained() {
        let seen = seen_by_hook(|| {
            let outer = catch_unwind(|| {
                let inner = catch_unwind(|| 7);
                assert_eq!(inner.ok(), Some(7));
                panic!("annotator, after a nested catch returned");
            });
            assert!(outer.is_err());
        });
        assert_eq!(seen, Some(true));
    }

    #[test]
    fn the_depth_comes_back_down_after_a_caught_panic_and_after_a_return() {
        let _ = catch_unwind(|| panic!("annotator"));
        assert!(!panic_is_contained());
        assert_eq!(catch_unwind(|| 7).ok(), Some(7));
        assert!(!panic_is_contained());
        let nested = catch_unwind(AssertUnwindSafe(|| {
            let before = panic_is_contained();
            let _ = catch_unwind(|| panic!("inner"));
            let inside = catch_unwind(panic_is_contained).ok();
            (before, inside, panic_is_contained())
        }));
        assert_eq!(nested.ok(), Some((true, Some(true), true)));
        assert!(!panic_is_contained());
    }

    #[test]
    fn another_thread_is_not_contained_by_this_one() {
        let other = catch_unwind(|| std::thread::spawn(panic_is_contained).join().unwrap());
        assert_eq!(other.ok(), Some(false));
    }

    /// Every catch in this crate's sources goes through [`catch_unwind`]
    /// above, so that none is added without the depth. The worker pool's
    /// backstop is the one exception (see the module text).
    #[test]
    fn every_catch_in_this_crate_raises_the_depth() {
        fn sources(dir: &std::path::Path, into: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    sources(&path, into);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    into.push(path);
                }
            }
        }
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        sources(&src, &mut files);
        let exempt = [src.join("contain.rs"), src.join("analyzer").join("pool.rs")];
        let mut catching = 0;
        for file in files.iter().filter(|f| !exempt.contains(f)) {
            let text = std::fs::read_to_string(file).unwrap();
            if !text.contains("catch_unwind") {
                continue;
            }
            catching += 1;
            assert!(text.contains("use crate::contain::catch_unwind;"), "{} catches without the depth", file.display());
            for line in text.lines().filter(|l| l.contains("catch_unwind")) {
                assert!(!line.contains("panic::"), "{}: {line}", file.display());
            }
        }
        assert!(catching >= 5, "found {catching} catching files; the walk is broken");
    }
}
