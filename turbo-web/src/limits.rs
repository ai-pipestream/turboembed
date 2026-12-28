//! The bridge's message limits, each defaulting to the server's default
//! (docs/grpc.md). A Connect request carries one message, so its body is
//! held whole up to the request limit and refused at once, before it is
//! read, when it says it is larger. An upload (upload.rs) is read a frame
//! at a time, each frame under the request limit, up to the streamed
//! ceiling in all.

/// The largest request message forwarded: the server's default
/// `--max-message-bytes`, 64 MiB.
pub const MAX_REQUEST_BYTES: usize = 64 << 20;

/// The largest reply message forwarded: the server's default reply limit,
/// 256 MiB.
pub const MAX_REPLY_BYTES: usize = 256 << 20;

/// The most one upload forwards to the server in all, gRPC's five-byte
/// prefixes included: the server's default `--max-stream-bytes`, 2 GiB.
pub const MAX_STREAM_BYTES: u64 = 2 << 30;

/// The size of the chunks a dictionary's raw bytes are cut into: the
/// server's recommended frame, 4 MiB.
pub const FRAME_BYTES: usize = 4 << 20;

/// Room for the field an upload wraps a header or document in.
const WRAP_BYTES: usize = 16;

/// The largest frame payload an upload may carry by default.
pub const MAX_FRAME_BYTES: usize = MAX_REQUEST_BYTES - WRAP_BYTES;

/// The gRPC limits of the server the bridge calls.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// One request message, without its prefix.
    pub max_request_bytes: usize,
    /// One reply message, without its prefix.
    pub max_reply_bytes: usize,
    /// All request messages of one call, including their prefixes.
    pub max_stream_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_request_bytes: MAX_REQUEST_BYTES,
            max_reply_bytes: MAX_REPLY_BYTES,
            max_stream_bytes: MAX_STREAM_BYTES,
        }
    }
}

impl Limits {
    /// A Connect call sends exactly one gRPC message. Even an empty
    /// message needs five bytes of the stream limit for its prefix.
    pub(crate) fn connect_limit(self) -> Option<usize> {
        let room = self.max_stream_bytes.checked_sub(5)?;
        Some(self.max_request_bytes.min(usize::try_from(room).unwrap_or(usize::MAX)))
    }

    pub(crate) fn frame_limit(self) -> usize {
        self.max_request_bytes.saturating_sub(WRAP_BYTES)
    }
}

/// What the body of a request may be: the message, and for the streaming
/// protocol its five-byte envelope.
pub(crate) fn body_limit(message_limit: usize, enveloped: bool) -> usize {
    message_limit.saturating_add(if enveloped { 5 } else { 0 })
}

/// Why a body declaring `length` bytes is refused before it is read.
pub(crate) fn declared(length: Option<u64>, limit: usize) -> Result<(), String> {
    match length {
        Some(n) if n > limit as u64 => Err(format!("the request is over {limit} bytes")),
        _ => Ok(()),
    }
}

/// Why an envelope declaring a message of `length` bytes is refused
/// before the message is read.
pub(crate) fn enveloped(length: u32, limit: usize) -> Result<(), String> {
    match length as usize > limit {
        true => Err(format!("the request message is over {limit} bytes")),
        false => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_declared_size_over_the_limit_is_refused() {
        assert!(declared(None, 10).is_ok());
        assert!(declared(Some(10), 10).is_ok());
        assert!(declared(Some(11), 10).is_err());
        let limit = Limits::default().connect_limit().unwrap();
        assert_eq!(limit, MAX_REQUEST_BYTES);
        assert!(enveloped(MAX_REQUEST_BYTES as u32, limit).is_ok());
        assert!(enveloped(MAX_REQUEST_BYTES as u32 + 1, limit).is_err());
        assert_eq!(body_limit(limit, true), body_limit(limit, false) + 5);
        assert_eq!(body_limit(usize::MAX, true), usize::MAX);
    }

    #[test]
    fn the_grpc_prefix_counts_even_for_one_message() {
        for (stream, room) in [(4, None), (5, Some(0)), (10, Some(5))] {
            let limits = Limits { max_stream_bytes: stream, ..Limits::default() };
            assert_eq!(limits.connect_limit(), room);
        }
    }
}
