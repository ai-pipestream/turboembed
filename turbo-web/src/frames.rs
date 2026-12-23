//! An upload's body cut into the request messages of its RPC as it
//! arrives: frames in the Connect envelope layout, `[flags: u8 = 0]
//! [length: u32 BE][payload]`, each a message, and for ImportDictionary
//! one header frame and then the file's raw bytes, cut into `chunk`
//! messages of at most `FRAME_BYTES`. A header or document is wrapped in its
//! request's oneof field as bytes, never decoded. At most one frame, and
//! the body chunk it arrived in, is held at a time.

use bytes::{Buf, BufMut, Bytes, BytesMut};
use futures_util::{Stream, StreamExt};
use tonic::Code;

use crate::limits::{FRAME_BYTES, Limits};

/// How a method's body becomes its messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Each frame is a request message (IndexDocuments, StreamDocuments).
    Messages,
    /// The first frame is the header (field 1), each after a document
    /// (field 2): LearnVocabulary.
    HeaderThenDocuments,
    /// The first frame is the header (field 1), then raw bytes, cut into
    /// chunks (field 2): ImportDictionary.
    HeaderThenRaw,
}

impl Kind {
    pub(crate) fn of(path: &str) -> Kind {
        match path.rsplit('/').next() {
            Some("ImportDictionary") => Kind::HeaderThenRaw,
            Some("LearnVocabulary") => Kind::HeaderThenDocuments,
            _ => Kind::Messages,
        }
    }
}

/// Why an upload is refused: the gRPC code, and 413 in place of its HTTP
/// status when the body is over the streamed ceiling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Refusal {
    pub code: Code,
    pub message: String,
    pub too_large: bool,
}

impl Refusal {
    pub(crate) fn new(code: Code, message: impl Into<String>) -> Refusal {
        Refusal { code, message: message.into(), too_large: false }
    }

    pub(crate) fn too_large(limit: u64) -> Refusal {
        let message = format!("the upload is over {limit} bytes");
        Refusal { code: Code::ResourceExhausted, message, too_large: true }
    }
}

/// The messages of one upload, read from `body` as they are asked for.
pub(crate) struct Frames<B> {
    body: B,
    kind: Kind,
    limits: Limits,
    buf: BytesMut,
    frames: u64,
    raw: bool,
    forwarded: u64,
    ended: bool,
}

impl<B, E> Frames<B>
where
    B: Stream<Item = Result<Bytes, E>> + Unpin,
    E: std::fmt::Display,
{
    pub(crate) fn new(body: B, kind: Kind, limits: Limits) -> Frames<B> {
        Frames { body, kind, limits, buf: BytesMut::new(), frames: 0, raw: false, forwarded: 0, ended: false }
    }

    /// The next request message; `None` at the body's end.
    pub(crate) async fn next(&mut self) -> Result<Option<Bytes>, Refusal> {
        loop {
            if let Some(m) = self.cut()? {
                let wire = 5 + m.len() as u64;
                if wire > self.limits.max_stream_bytes - self.forwarded {
                    return Err(Refusal::too_large(self.limits.max_stream_bytes));
                }
                self.forwarded += wire;
                return Ok(Some(m));
            }
            if self.ended {
                return if self.buf.is_empty() {
                    Ok(None)
                } else {
                    Err(Refusal::new(Code::InvalidArgument, "the body ends inside a frame"))
                };
            }
            match self.body.next().await {
                Some(Ok(data)) => self.buf.extend_from_slice(&data),
                Some(Err(e)) => return Err(Refusal::new(Code::InvalidArgument, format!("the request body: {e}"))),
                None => self.ended = true,
            }
        }
    }

    /// A whole message from what is held, if there is one yet.
    fn cut(&mut self) -> Result<Option<Bytes>, Refusal> {
        let limit = self.limits.frame_limit();
        if self.raw {
            let len = self.buf.len();
            let chunk = FRAME_BYTES.min(limit);
            if len == 0 {
                return Ok(None);
            }
            if chunk == 0 {
                let msg = format!("no room for a dictionary chunk under {} bytes", self.limits.max_request_bytes);
                return Err(Refusal::new(Code::ResourceExhausted, msg));
            }
            return Ok((self.ended || len >= chunk).then(|| self.chunk(len.min(chunk))));
        }
        if self.buf.len() < 5 {
            return Ok(None);
        }
        if self.buf[0] != 0 {
            let msg =
                format!("frame {} has flags {}: compressed or other frames are refused", self.frames, self.buf[0]);
            return Err(Refusal::new(Code::InvalidArgument, msg));
        }
        let len = u32::from_be_bytes([self.buf[1], self.buf[2], self.buf[3], self.buf[4]]) as usize;
        if len > limit {
            let msg = format!("frame {} of {len} bytes is over {limit}", self.frames);
            return Err(Refusal::new(Code::ResourceExhausted, msg));
        }
        // Even wrapping an empty payload needs a tag and a length byte.
        if self.kind != Kind::Messages && self.limits.max_request_bytes < 2 {
            let msg = format!("the wrapped message is over {} bytes", self.limits.max_request_bytes);
            return Err(Refusal::new(Code::ResourceExhausted, msg));
        }
        if self.buf.len() - 5 < len {
            return Ok(None);
        }
        self.buf.advance(5);
        let payload = self.buf.split_to(len).freeze();
        let first = self.frames == 0;
        self.frames += 1;
        Ok(Some(match self.kind {
            Kind::Messages => payload,
            Kind::HeaderThenDocuments => wrap(if first { 1 } else { 2 }, &payload),
            Kind::HeaderThenRaw => {
                self.raw = true;
                wrap(1, &payload)
            }
        }))
    }

    fn chunk(&mut self, n: usize) -> Bytes {
        let raw = self.buf.split_to(n);
        wrap(2, &raw)
    }
}

/// `payload` as length-delimited field `field` of a message.
fn wrap(field: u8, payload: &[u8]) -> Bytes {
    let mut out = BytesMut::with_capacity(payload.len() + 11);
    out.put_u8((field << 3) | 2);
    let mut n = payload.len() as u64;
    while n >= 0x80 {
        out.put_u8((n as u8) | 0x80);
        n >>= 7;
    }
    out.put_u8(n as u8);
    out.put_slice(payload);
    out.freeze()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limits::{MAX_FRAME_BYTES, MAX_REQUEST_BYTES, MAX_STREAM_BYTES};
    use std::convert::Infallible;

    fn frame(flags: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![flags];
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(payload);
        out
    }

    /// Every message of `body`, delivered in pieces of `piece` bytes.
    async fn all(body: &[u8], piece: usize, kind: Kind) -> Result<Vec<Vec<u8>>, Refusal> {
        let pieces: Vec<Result<Bytes, Infallible>> =
            body.chunks(piece).map(|c| Ok(Bytes::copy_from_slice(c))).collect();
        let mut f = Frames::new(futures_util::stream::iter(pieces), kind, Limits::default());
        let mut out = Vec::new();
        while let Some(m) = f.next().await? {
            out.push(m.to_vec());
        }
        Ok(out)
    }

    #[tokio::test]
    async fn frames_become_messages_however_the_body_arrives() {
        let body = [frame(0, b"one"), frame(0, b""), frame(0, b"three")].concat();
        for piece in [1, 2, 7, 1000] {
            assert_eq!(all(&body, piece, Kind::Messages).await.unwrap(), [b"one".to_vec(), vec![], b"three".to_vec()]);
            let learn = all(&body, piece, Kind::HeaderThenDocuments).await.unwrap();
            assert_eq!(learn, [b"\x0a\x03one".to_vec(), b"\x12\x00".to_vec(), b"\x12\x05three".to_vec()]);
        }
        let body = [frame(0, b"head"), b"raw bytes".to_vec()].concat();
        let import = all(&body, 3, Kind::HeaderThenRaw).await.unwrap();
        assert_eq!(import, [b"\x0a\x04head".to_vec(), b"\x12\x09raw bytes".to_vec()]);
        assert_eq!(all(b"", 1, Kind::Messages).await.unwrap(), Vec::<Vec<u8>>::new());
    }

    #[tokio::test]
    async fn raw_bytes_are_cut_into_frame_sized_chunks() {
        let raw = vec![7u8; FRAME_BYTES * 2 + 3];
        let body = [frame(0, b"h"), raw].concat();
        let got = all(&body, 65536, Kind::HeaderThenRaw).await.unwrap();
        let sizes: Vec<usize> = got.iter().map(Vec::len).collect();
        assert_eq!(sizes, [3, FRAME_BYTES + 5, FRAME_BYTES + 5, 5]);
    }

    #[tokio::test]
    async fn dictionary_chunks_shrink_and_count_their_wrapping() {
        let body = [frame(0, b"h"), b"abcd".to_vec()].concat();
        for ceiling in [25, 26] {
            let limits = Limits { max_request_bytes: 19, max_stream_bytes: ceiling, ..Limits::default() };
            let pieces = [Ok::<_, Infallible>(Bytes::copy_from_slice(&body))];
            let mut f = Frames::new(futures_util::stream::iter(pieces), Kind::HeaderThenRaw, limits);
            assert_eq!(f.next().await.unwrap().unwrap().as_ref(), b"\x0a\x01h");
            assert_eq!(f.next().await.unwrap().unwrap().as_ref(), b"\x12\x03abc");
            let last = f.next().await;
            if ceiling == 26 {
                assert_eq!(last.unwrap().unwrap().as_ref(), b"\x12\x01d");
                assert!(f.next().await.unwrap().is_none());
            } else {
                assert_eq!(last.unwrap_err(), Refusal::too_large(25));
            }
        }
    }

    #[tokio::test]
    async fn tiny_limits_never_wrap_an_oversized_header_or_emit_a_zero_length_chunk() {
        for max_request_bytes in [0, 1, 2, 16] {
            let limits = Limits { max_request_bytes, ..Limits::default() };
            let body = [frame(0, b""), vec![1]].concat();
            let pieces = [Ok::<_, Infallible>(Bytes::from(body))];
            let mut f = Frames::new(futures_util::stream::iter(pieces), Kind::HeaderThenRaw, limits);
            if max_request_bytes >= 2 {
                assert_eq!(f.next().await.unwrap().unwrap().as_ref(), b"\x0a\x00");
            }
            assert_eq!(f.next().await.unwrap_err().code, Code::ResourceExhausted);
        }
    }

    /// The browser's tiny positive limit test uses these same frame bytes.
    #[tokio::test]
    async fn empty_wrapped_headers_require_two_message_bytes() {
        for kind in [Kind::HeaderThenRaw, Kind::HeaderThenDocuments, Kind::Messages] {
            for max_request_bytes in [1, 2] {
                for max_stream_bytes in [6, 7] {
                    let limits = Limits { max_request_bytes, max_stream_bytes, ..Limits::default() };
                    let pieces = [Ok::<_, Infallible>(Bytes::from(frame(0, b"")))];
                    let mut f = Frames::new(futures_util::stream::iter(pieces), kind, limits);
                    let got = f.next().await;
                    if kind == Kind::Messages {
                        assert_eq!(got.unwrap().unwrap().as_ref(), b"");
                        assert!(f.next().await.unwrap().is_none());
                    } else if max_request_bytes == 1 {
                        let error = got.unwrap_err();
                        assert_eq!(error.code, Code::ResourceExhausted);
                        assert_eq!(error.message, "the wrapped message is over 1 bytes");
                    } else if max_stream_bytes == 6 {
                        assert_eq!(got.unwrap_err(), Refusal::too_large(6));
                    } else {
                        assert_eq!(got.unwrap().unwrap().as_ref(), b"\x0a\x00");
                        assert!(f.next().await.unwrap().is_none());
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn final_partial_raw_chunk_obeys_the_stream_cap() {
        let body = [frame(0, b"h"), b"raw".to_vec()].concat();
        for extra in [1, 0] {
            let pieces = [Ok::<_, Infallible>(Bytes::copy_from_slice(&body))];
            let mut f = Frames::new(futures_util::stream::iter(pieces), Kind::HeaderThenRaw, Limits::default());
            // Seed the running total so this test only needs the header and final chunk.
            f.forwarded = MAX_STREAM_BYTES - 18 + extra;
            assert_eq!(f.next().await.unwrap().unwrap().as_ref(), b"\x0a\x01h");
            let last = f.next().await;
            if extra == 0 {
                assert_eq!(last.unwrap().unwrap().as_ref(), b"\x12\x03raw");
                assert_eq!(f.forwarded, MAX_STREAM_BYTES);
                assert!(f.next().await.unwrap().is_none());
            } else {
                let error = last.unwrap_err();
                assert!(error.code == Code::ResourceExhausted && error.too_large);
            }
        }
    }

    /// The cap is on what is forwarded, which for a wrapped header,
    /// document or chunk is more than the body that carried it. The page's
    /// upload builder counts the same bytes for the same three bodies
    /// (demo/web/test/frames.test.ts), so the two move together.
    #[tokio::test]
    async fn the_stream_cap_is_on_what_is_forwarded() {
        // An empty header and a 54-byte document: a 64-byte body, 68 forwarded.
        let document = [b"\x0a\x34".as_slice(), &[b'x'; 52]].concat();
        let learn = [frame(0, b""), frame(0, &document)].concat();
        // An empty header and 20 raw bytes under an 8-byte frame limit: a
        // 25-byte body, 48 forwarded.
        let import = [frame(0, b""), vec![b'r'; 20]].concat();
        assert_eq!((learn.len(), import.len()), (64, 25));
        for (body, kind, max_request_bytes, forwarded) in [
            (&learn, Kind::HeaderThenDocuments, MAX_REQUEST_BYTES, 68),
            (&import, Kind::HeaderThenRaw, 24, 48),
            // Forwarded as it is: the body's own size.
            (&learn, Kind::Messages, MAX_REQUEST_BYTES, 64),
        ] {
            for ceiling in [forwarded, forwarded - 1] {
                let limits = Limits { max_request_bytes, max_stream_bytes: ceiling, ..Limits::default() };
                let pieces = [Ok::<_, Infallible>(Bytes::copy_from_slice(body))];
                let mut f = Frames::new(futures_util::stream::iter(pieces), kind, limits);
                let mut sent = 0;
                let end = loop {
                    match f.next().await {
                        Ok(Some(m)) => sent += 5 + m.len() as u64,
                        Ok(None) => break Ok(()),
                        Err(e) => break Err(e),
                    }
                };
                if ceiling == forwarded {
                    assert_eq!((end, sent), (Ok(()), forwarded), "{kind:?}");
                } else {
                    assert_eq!(end, Err(Refusal::too_large(ceiling)), "{kind:?}");
                }
            }
        }
    }

    #[tokio::test]
    async fn flagged_truncated_and_oversized_frames_are_refused() {
        let e = all(&frame(1, b"x"), 10, Kind::Messages).await.unwrap_err();
        assert_eq!(e.code, Code::InvalidArgument);
        let e = all(&frame(0, b"xyz")[..6], 10, Kind::Messages).await.unwrap_err();
        assert_eq!((e.code, e.message.as_str()), (Code::InvalidArgument, "the body ends inside a frame"));
        let mut over = vec![0u8];
        over.extend_from_slice(&(MAX_FRAME_BYTES as u32 + 1).to_be_bytes());
        let e = all(&over, 10, Kind::Messages).await.unwrap_err();
        assert!(e.code == Code::ResourceExhausted && !e.too_large);
        assert_eq!(wrap(2, &vec![0u8; 300])[..3], [0x12, 0xac, 0x02]);
    }
}
