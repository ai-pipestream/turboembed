//! A session's part on each of its model's shorter frames
//! (model::shorter_frames), and which of them a write runs in.

use super::*;

/// The backend's session on one shorter frame of the model, made with the
/// session and released with it.
pub(super) struct FrameSession {
    raw: *mut c_void,
    release: unsafe extern "C" fn(*mut c_void),
    max_seq: u32,
    max_ranges: u32,
    artifact_sha256: [c_char; 72],
}

impl Drop for FrameSession {
    fn drop(&mut self) {
        unsafe { (self.release)(self.raw) };
    }
}

type SessionOpen = unsafe extern "C" fn(
    *mut c_void,
    *const backend::turbo_backend_session_desc,
    *mut backend::turbo_backend_tuning,
    *mut u32,
    *mut *mut c_void,
    *mut turbo_error,
) -> i32;

/// A session on each of `m`'s shorter frames that `whole`, the description
/// of the session on the model itself, has rows for, computing in
/// `compute_dtype` as that one does. A frame that holds the session's
/// longest row is the last one made: no row needs a longer.
pub(super) fn open_shorter(
    m: &Model,
    open: SessionOpen,
    release: unsafe extern "C" fn(*mut c_void),
    whole: &backend::turbo_backend_session_desc,
    compute_dtype: u32,
    failure: &mut ffi::BackendError,
) -> std::result::Result<Vec<FrameSession>, ffi::CallError> {
    let b = m.context.backend;
    let mut made: Vec<FrameSession> = Vec::with_capacity(m.shorter.len());
    for f in &m.shorter {
        if made.last().is_some_and(|last| last.max_seq == whole.max_seq) {
            break;
        }
        let max_seq = f.seq.min(whole.max_seq);
        let desc = backend::turbo_backend_session_desc {
            max_seq,
            // At most a range a token, as for every session.
            max_ranges: whole.max_ranges.min(whole.max_batch.saturating_mul(max_seq)),
            ..*whole
        };
        let mut t: backend::turbo_backend_tuning = unsafe { std::mem::zeroed() };
        t.struct_size = size_of::<backend::turbo_backend_tuning>() as u32;
        t.mode = TURBO_AUTOTUNE_OFF;
        let (mut dtype, mut raw) = (0, std::ptr::null_mut());
        failure.check(b, "session_open", |err| unsafe { open(f.raw, &desc, &mut t, &mut dtype, &mut raw, err) })?;
        let artifact_sha256 = f.artifact_sha256;
        made.push(FrameSession { raw, release, max_seq, max_ranges: desc.max_ranges, artifact_sha256 });
        if dtype != compute_dtype {
            return Err(Error::new(
                INTERNAL,
                format!(
                    "{} backend: a frame of {max_seq} tokens computes in dtype {dtype}, and the model in \
                     {compute_dtype}",
                    b.name()
                ),
            )
            .into());
        }
    }
    Ok(made)
}

/// The lengths of the frames `s` runs rows in, shortest first: one, its
/// max_seq, unless its model was compiled at several. A write runs in the
/// first that holds its batch's `seq`, padding included.
///
/// # Safety
/// `s` is NULL or a live handle returned by [`turbo_session_create`].
pub unsafe fn session_frames(s: *mut turbo_session) -> Result<Vec<u32>> {
    let s = &unsafe { session(s) }?.inner;
    let mut lengths: Vec<u32> = s.shorter.iter().map(|f| f.max_seq).chain([s.info.max_seq]).collect();
    lengths.dedup();
    Ok(lengths)
}

impl SessionInner {
    /// The shortest frame that holds rows of `seq` tokens and `ranges`
    /// ranges, by its place in `shorter`; None is the model's own.
    pub(super) fn frame_for(&self, seq: u32, ranges: u32) -> Option<usize> {
        self.shorter.iter().position(|f| seq <= f.max_seq && ranges <= f.max_ranges)
    }

    /// The backend's session on `frame`.
    pub(super) fn raw_on(&self, frame: Option<usize>) -> *mut c_void {
        frame.map_or(self.raw, |i| self.shorter[i].raw)
    }

    /// The hash of the artifact that runs `frame`.
    pub(super) fn artifact_on(&self, frame: Option<usize>) -> [c_char; 72] {
        frame.map_or(self.model.info.artifact_sha256, |i| self.shorter[i].artifact_sha256)
    }
}

#[cfg(test)]
#[path = "frames_tests.rs"]
mod tests;
