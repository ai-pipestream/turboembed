//! Reading a run's result and its row token counts, the same way for a
//! stream's batch and for the single calls both builds serve.

use turbo::{TURBO_PLACE_HOST, TURBO_PLACE_PINNED, TURBO_PLACE_SHARED};

use crate::api::{Failure, Output, Result, TURBO_E_INTERNAL};
use crate::proto::result::InputTokens;

/// Validates one `turbo_row_tokens` entry against the `turbo.h` contract and
/// converts it to wire `InputTokens`.
pub(crate) fn input_tokens(t: &turbo::turbo_row_tokens) -> Result<InputTokens> {
    let (seen, truncated) = match (t.seen_known, t.truncated) {
        (0, 1) if t.seen == 0 => (None, true),
        (1, 0) if t.kept == t.seen => (Some(t.seen), false),
        (1, 1) if t.kept < t.seen => (Some(t.seen), true),
        _ => return Err(Failure::new(TURBO_E_INTERNAL, 0, "row token counts disagree")),
    };
    Ok(InputTokens { kept: t.kept, seen, truncated })
}

/// The result's whole bytes and dim, read the way the single-document
/// call reads them, whatever placement the backend produced.
pub(crate) fn read_output(result: &Output, want_rows: usize) -> Result<(u32, u32, Vec<u8>)> {
    let first = result.info()?;
    let data = match first.placement {
        TURBO_PLACE_HOST | TURBO_PLACE_PINNED | TURBO_PLACE_SHARED => {
            let buffer = result.buffer()?;
            let ptr = buffer.host_ptr()?;
            let bytes = first.bytes as usize;
            if bytes == 0 {
                Vec::new()
            } else {
                let v = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), bytes) }.to_vec();
                drop(buffer);
                v
            }
        }
        _ => result.read(first.bytes)?,
    };
    let info = result.info()?;
    if info.batch as usize != want_rows {
        return Err(Failure::new(
            TURBO_E_INTERNAL,
            0,
            format!("the result carries {} rows for {} documents", info.batch, want_rows),
        ));
    }
    Ok((info.dim, info.dtype, data))
}
