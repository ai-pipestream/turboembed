//! How a stream's input ended (#2711). tonic hands a request stream
//! the body error of code CANCELLED, which is what a client's
//! `RST_STREAM` arrives as, as the end of the stream, the same
//! `Ok(None)` as the client's half-close. The reader of a stream has to
//! tell the two apart: a half-close drains what is queued, a cancel
//! drops it. So the body of a stream call is wrapped to note that it
//! ended in an error ([`InputFailed`]), and the note travels with the
//! request.
//!
//! Only a request of the stream call is wrapped. The wrap sits around
//! the one service that has the call ([`marked`]), so a call of another
//! service does not pass through it, and another call of the same
//! service pays the comparison of its path and nothing else.

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};

use http_body::{Body as HttpBody, Frame, SizeHint};
use tonic::Status;
use tonic::body::Body;
use tonic::codegen::{Bytes, http};
use tonic::service::{LayerExt, Layered};
use tower::util::{MapRequest, MapRequestLayer};

use crate::stream::METHOD_PATH;

/// Whether a call's request body ended in an error.
#[derive(Clone, Default)]
pub(crate) struct InputFailed(Arc<AtomicBool>);

impl InputFailed {
    /// The mark among a request's extensions. A request [`mark`] did
    /// not wrap carries none, and the default one given for it never
    /// reads as failed.
    pub(crate) fn of(extensions: &http::Extensions) -> InputFailed {
        extensions.get::<InputFailed>().cloned().unwrap_or_default()
    }

    /// True once the body has yielded an error.
    pub(crate) fn is_set(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// A request body that notes its own error.
struct Marked {
    inner: Body,
    failed: InputFailed,
}

/// A request of the stream call with its body's [`InputFailed`] among
/// its extensions; any other request as it came.
pub(crate) fn mark(mut r: http::Request<Body>) -> http::Request<Body> {
    if r.uri().path() != METHOD_PATH {
        return r;
    }
    let failed = InputFailed::default();
    r.extensions_mut().insert(failed.clone());
    r.map(|inner| Body::new(Marked { inner, failed }))
}

/// What [`marked`] maps a request through: [`mark`].
type Mark = fn(http::Request<Body>) -> http::Request<Body>;

/// `service`, the one that has the stream call, with that call's
/// requests marked. It keeps the name it is routed by.
pub(crate) fn marked<S>(service: S) -> Layered<MapRequest<S, Mark>, S> {
    MapRequestLayer::new(mark as Mark).named_layer(service)
}

impl HttpBody for Marked {
    type Data = Bytes;
    type Error = Status;

    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Status>>> {
        let this = &mut *self;
        let frame = Pin::new(&mut this.inner).poll_frame(cx);
        if let Poll::Ready(Some(Err(_))) = &frame {
            this.failed.0.store(true, Ordering::Release);
        }
        frame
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
    use tonic::Code;
    use tonic::codec::Codec;

    use super::*;
    use crate::proto::result::AnalyzeStreamRequest;

    const PATH: &str = METHOD_PATH;

    /// A request to `path` whose body has no frame and ends cleanly or
    /// in `error`.
    fn request(path: &str, error: Option<Status>) -> http::Request<Body> {
        struct Ending(Option<Status>);
        impl HttpBody for Ending {
            type Data = Bytes;
            type Error = Status;
            fn poll_frame(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Status>>> {
                Poll::Ready(self.0.take().map(Err))
            }
        }
        http::Request::builder().uri(path).body(Body::new(Ending(error))).unwrap()
    }

    async fn frame(r: &mut http::Request<Body>) -> Option<Result<Frame<Bytes>, Status>> {
        std::future::poll_fn(|cx| Pin::new(r.body_mut()).poll_frame(cx)).await
    }

    #[tokio::test]
    async fn a_body_that_ends_in_an_error_is_marked_and_a_clean_end_is_not() {
        let mut reset = mark(request(PATH, Some(Status::cancelled("reset"))));
        let mut clean = mark(request(PATH, None));
        assert!(reset.extensions().get::<InputFailed>().is_some());
        assert!(!InputFailed::of(reset.extensions()).is_set(), "nothing is marked before the body is read");
        assert_eq!(frame(&mut reset).await.unwrap().unwrap_err().code(), Code::Cancelled);
        assert!(frame(&mut clean).await.is_none());
        assert!(InputFailed::of(reset.extensions()).is_set());
        assert!(!InputFailed::of(clean.extensions()).is_set(), "one request's mark is not another's");
    }

    /// A request to any other path is not wrapped: it carries no mark,
    /// and its body gives its error as it came.
    #[tokio::test]
    async fn only_a_request_to_the_marked_path_carries_a_mark() {
        let (sibling, longer, shorter) = (PATH.replace("Stream", "Query"), format!("{PATH}/"), &PATH[..PATH.len() - 1]);
        for path in [sibling.as_str(), longer.as_str(), shorter, "/"] {
            let mut r = mark(request(path, Some(Status::cancelled("reset"))));
            assert!(r.extensions().get::<InputFailed>().is_none(), "{path}");
            assert_eq!(frame(&mut r).await.unwrap().unwrap_err().code(), Code::Cancelled, "{path}");
            assert!(!InputFailed::of(r.extensions()).is_set(), "{path}");
        }
    }

    /// Why the mark exists: tonic ends a request stream whose body was
    /// cancelled the way it ends one the client half-closed, and gives
    /// any other body error as an error.
    #[tokio::test]
    async fn tonic_ends_a_cancelled_request_stream_like_a_half_closed_one() {
        type Wire = tonic_prost::ProstCodec<AnalyzeStreamRequest, AnalyzeStreamRequest>;
        for (error, marked) in [(None, false), (Some(Status::cancelled("reset")), true)] {
            let r = mark(request(PATH, error));
            let input = InputFailed::of(r.extensions());
            let mut stream = tonic::Streaming::new_request(Wire::default().decoder(), r.into_body(), None, None);
            assert!(stream.message().await.unwrap().is_none());
            assert_eq!(input.is_set(), marked);
        }
        let r = mark(request(PATH, Some(Status::unavailable("gone"))));
        let mut stream = tonic::Streaming::new_request(Wire::default().decoder(), r.into_body(), None, None);
        assert_eq!(stream.message().await.unwrap_err().code(), Code::Unavailable);
    }
}
