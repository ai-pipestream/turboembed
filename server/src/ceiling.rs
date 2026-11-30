//! The ceiling on one call's request body: every frame of a stream
//! counted as it arrives, gRPC's five-byte prefixes included, and the call
//! refused RESOURCE_EXHAUSTED once the total passes the ceiling. Nothing
//! is held: each frame goes on to the service as it came, so memory
//! follows the frame, not the request.
//!
//! The same wrapper notes a body that ended in an error ([`InputFailed`]),
//! which a streaming call cannot learn from tonic when the error is the
//! client's cancel.

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};

use http_body::{Body as HttpBody, Frame, SizeHint};
use tonic::Status;
use tonic::body::Body;
use tonic::codegen::{Bytes, http};

/// Whether a call's request body ended in an error. tonic hands a
/// request stream the body error of code CANCELLED, which is what a
/// client's `RST_STREAM` arrives as, as the end of the stream, the same
/// as the client's half-close. The reader of a stream asks here which
/// of the two the end it was given is. A request that did not pass
/// through [`cap`] carries none, and a default one never reads as failed.
#[derive(Clone, Default)]
pub(crate) struct InputFailed(Arc<AtomicBool>);

impl InputFailed {
    /// True once the body has yielded an error.
    pub(crate) fn is_set(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// A request body counted against `ceiling`.
pub(crate) struct Capped {
    inner: Body,
    seen: u64,
    ceiling: u64,
    failed: InputFailed,
}

/// The request with its body counted against `ceiling`, and the body's
/// [`InputFailed`] among its extensions.
pub(crate) fn cap(ceiling: u64) -> impl Fn(http::Request<Body>) -> http::Request<Body> + Clone {
    move |mut r: http::Request<Body>| {
        let failed = InputFailed::default();
        r.extensions_mut().insert(failed.clone());
        r.map(|inner| Body::new(Capped { inner, seen: 0, ceiling, failed }))
    }
}

impl HttpBody for Capped {
    type Data = Bytes;
    type Error = Status;

    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Status>>> {
        let this = &mut *self;
        if this.seen > this.ceiling {
            return Poll::Ready(None);
        }
        match Pin::new(&mut this.inner).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    this.seen += data.len() as u64;
                    if this.seen > this.ceiling {
                        let msg = format!("the request stream is over max_stream_bytes {}", this.ceiling);
                        return Poll::Ready(Some(Err(Status::resource_exhausted(msg))));
                    }
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(Some(Err(status))) => {
                this.failed.0.store(true, Ordering::Release);
                Poll::Ready(Some(Err(status)))
            }
            other => other,
        }
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn read(body: &mut Capped) -> Vec<Result<usize, Status>> {
        let mut out = Vec::new();
        while let Some(f) = std::future::poll_fn(|cx| Pin::new(&mut *body).poll_frame(cx)).await {
            out.push(f.map(|f| f.into_data().map(|d| d.len()).unwrap_or(0)));
        }
        out
    }

    #[tokio::test]
    async fn a_body_at_the_ceiling_passes_and_one_byte_over_is_refused() {
        let at = capped(http_body_full(10), 10);
        let mut at = at;
        assert_eq!(read(&mut at).await.into_iter().map(|r| r.unwrap()).collect::<Vec<_>>(), vec![10]);
        let mut over = capped(http_body_full(11), 10);
        let got = read(&mut over).await;
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].as_ref().unwrap_err().code(), tonic::Code::ResourceExhausted);
    }

    #[tokio::test]
    async fn a_body_that_ends_in_an_error_is_marked_and_a_clean_end_is_not() {
        let mut clean = capped(ending(None), 10);
        let mark = clean.failed.clone();
        assert!(read(&mut clean).await.is_empty());
        assert!(!mark.is_set());
        let mut reset = capped(ending(Some(Status::cancelled("reset"))), 10);
        let mark = reset.failed.clone();
        assert!(!mark.is_set(), "nothing is marked before the body is read");
        let got = std::future::poll_fn(|cx| Pin::new(&mut reset).poll_frame(cx)).await;
        assert_eq!(got.unwrap().unwrap_err().code(), tonic::Code::Cancelled);
        assert!(mark.is_set());
        // The ceiling's own refusal is an error the service is given as
        // one: it needs no mark.
        let mut over = capped(http_body_full(11), 10);
        let mark = over.failed.clone();
        assert_eq!(read(&mut over).await.len(), 1);
        assert!(!mark.is_set());
    }

    /// Why the mark exists: tonic ends a request stream whose body was
    /// cancelled the way it ends one the client half-closed, and gives
    /// any other body error as an error.
    #[tokio::test]
    async fn tonic_ends_a_cancelled_request_stream_like_a_half_closed_one() {
        use tonic::codec::Codec;

        use crate::proto::result::AnalyzeStreamRequest;
        type Wire = tonic_prost::ProstCodec<AnalyzeStreamRequest, AnalyzeStreamRequest>;
        for (error, marked) in [(None, false), (Some(Status::cancelled("reset")), true)] {
            let body = capped(ending(error), 10);
            let mark = body.failed.clone();
            let mut stream = tonic::Streaming::new_request(Wire::default().decoder(), body, None, None);
            assert!(stream.message().await.unwrap().is_none());
            assert_eq!(mark.is_set(), marked);
        }
        let body = capped(ending(Some(Status::unavailable("gone"))), 10);
        let mut stream = tonic::Streaming::new_request(Wire::default().decoder(), body, None, None);
        assert_eq!(stream.message().await.unwrap_err().code(), tonic::Code::Unavailable);
    }

    fn capped<B>(inner: B, ceiling: u64) -> Capped
    where
        B: HttpBody<Data = Bytes> + Send + 'static,
        B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        Capped { inner: Body::new(inner), seen: 0, ceiling, failed: InputFailed::default() }
    }

    /// A body with no frame, that ends cleanly or in `error`.
    fn ending(error: Option<Status>) -> impl HttpBody<Data = Bytes, Error = Status> + Send + 'static {
        struct Ending(Option<Status>);
        impl HttpBody for Ending {
            type Data = Bytes;
            type Error = Status;
            fn poll_frame(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Status>>> {
                Poll::Ready(self.0.take().map(Err))
            }
        }
        Ending(error)
    }

    /// A body of `n` bytes in one frame.
    fn http_body_full(n: usize) -> impl HttpBody<Data = Bytes, Error = std::convert::Infallible> + Send + 'static {
        struct One(Option<Bytes>);
        impl HttpBody for One {
            type Data = Bytes;
            type Error = std::convert::Infallible;
            fn poll_frame(
                mut self: Pin<&mut Self>,
                _: &mut Context<'_>,
            ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
                Poll::Ready(self.0.take().map(|b| Ok(Frame::data(b))))
            }
        }
        One(Some(Bytes::from(vec![0u8; n])))
    }
}
