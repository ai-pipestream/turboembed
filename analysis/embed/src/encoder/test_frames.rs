//! Test only: an encoder taken for one compiled at several lengths. Only a
//! device's compiled graph has them, so a test of a crate that reads an
//! encoder names the lengths and gets back the widths the encoder ran at.

use std::cell::RefCell;

thread_local! {
    /// The lengths given to this thread's encoders, and the widths they
    /// have run ranges at since.
    static GIVEN: RefCell<Option<(Vec<u32>, Vec<u32>)>> = const { RefCell::new(None) };
}

/// `pass`, for whose encoder runs on this thread every session has a frame
/// of each of `lengths`, shortest first: the width of each run, in order.
pub fn with_frames(lengths: &[u32], pass: impl FnOnce()) -> Vec<u32> {
    GIVEN.set(Some((lengths.to_vec(), Vec::new())));
    pass();
    GIVEN.take().expect("no pass inside this one").1
}

/// The lengths a test gave, if one did.
pub(super) fn given() -> Option<Vec<u32>> {
    GIVEN.with_borrow(|given| given.as_ref().map(|(lengths, _)| lengths.clone()))
}

/// Notes a run of rows `width` tokens wide.
pub(super) fn ran(width: u32) {
    GIVEN.with_borrow_mut(|given| given.iter_mut().for_each(|(_, ran)| ran.push(width)));
}
