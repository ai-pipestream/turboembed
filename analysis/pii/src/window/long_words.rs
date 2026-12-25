//! Where the long words of a text start and end, kept while one detector reads
//! that text.
//!
//! `a_b_c` is one word however long it gets, and so are base64, `1'2'3` and a
//! Thai sentence. The search for the label of a number has to find the end of
//! such a word to go on past it. With thousands of numbers in one word, or next
//! to it, each search would read all of it again, and the work would grow with
//! the square of the text. So a search that has read [`LONG`] bytes of a word
//! asks here for its end, and leaves here what it found. It finds the same words
//! with or without this.

use std::cell::RefCell;
use std::collections::BTreeMap;

/// Bytes of a word from which its end is kept.
pub(super) const LONG: usize = 128;

thread_local! {
    static KNOWN: RefCell<Known> = const { RefCell::new(Known::new(0, 0)) };
}

/// The text by its address, which no other text has while it is borrowed. The
/// positions are addresses too, so a slice from the start of the text, or up to
/// its end, shares them.
struct Known {
    start: usize,
    end: usize,
    /// Where a word starts, and how far it is known to go on.
    starts: BTreeMap<usize, usize>,
    /// Where a word ends, and from where on it is known.
    ends: BTreeMap<usize, usize>,
}

impl Known {
    const fn new(start: usize, end: usize) -> Known {
        Known { start, end, starts: BTreeMap::new(), ends: BTreeMap::new() }
    }
}

/// Keeps the words of `text` until it is dropped.
pub(crate) struct Kept<'t> {
    outer: Known,
    text: std::marker::PhantomData<&'t str>,
}

pub(crate) fn keep(text: &str) -> Kept<'_> {
    let start = text.as_ptr() as usize;
    Kept { outer: KNOWN.replace(Known::new(start, start + text.len())), text: std::marker::PhantomData }
}

impl Drop for Kept<'_> {
    fn drop(&mut self) {
        KNOWN.set(std::mem::replace(&mut self.outer, Known::new(0, 0)));
    }
}

/// Where the word around byte `at` of `before` starts, for a slice from the
/// start of the text.
pub(super) fn start_of(before: &str, at: usize) -> Option<usize> {
    let base = before.as_ptr() as usize;
    KNOWN.with_borrow(|known| {
        let (&start, &to) = known.starts.range(..base + at).next_back()?;
        (known.start == base && base + at <= to).then(|| start - base)
    })
}

/// Keeps that the word around byte `at` of `before` starts at `start`.
pub(super) fn starts_at(before: &str, at: usize, start: usize) {
    let base = before.as_ptr() as usize;
    KNOWN.with_borrow_mut(|known| {
        if known.start == base && base + before.len() <= known.end {
            let to = known.starts.entry(base + start).or_default();
            *to = (*to).max(base + at);
        }
    });
}

/// Where the word around byte `at` of `after` ends, for a slice up to the end of
/// the text.
pub(super) fn end_of(after: &str, at: usize) -> Option<usize> {
    let base = after.as_ptr() as usize;
    KNOWN.with_borrow(|known| {
        let (&end, &from) = known.ends.range(base + at + 1..).next()?;
        (known.end == base + after.len() && from <= base + at).then(|| end - base)
    })
}

/// Keeps that the word around byte `at` of `after` ends at `end`.
pub(super) fn ends_at(after: &str, at: usize, end: usize) {
    let base = after.as_ptr() as usize;
    KNOWN.with_borrow_mut(|known| {
        if known.end == base + after.len() && known.start <= base {
            let from = known.ends.entry(base + end).or_insert(usize::MAX);
            *from = (*from).min(base + at);
        }
    });
}
