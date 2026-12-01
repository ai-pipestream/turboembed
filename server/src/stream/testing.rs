//! Test support: one stream's input built without a connection, and
//! the reader run over it. The request passes through `input::mark`
//! as a served one does. Nothing here waits on another task, so the
//! tests built on it do not race.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use http_body::{Body as HttpBody, Frame};
use prost::Message;
use tokio::sync::{Semaphore, mpsc};
use tonic::body::Body;
use tonic::codec::Codec;
use tonic::codegen::{Bytes, http};
use tonic::{Status, Streaming};

use crate::proto::result::analyze_stream_request::Kind;
use crate::proto::result::{AnalyzeDocument, AnalyzeOutput, AnalyzeStreamRequest};
use crate::state::State;
use crate::stream::input::{self, InputFailed};
use crate::stream::reader::Reader;
use crate::stream::{Dead, Envelope, MAX_QUEUED_BYTES_PER_STREAM, METHOD_PATH, Shared};

/// The frames of a request body, and then its end: clean, or an error.
struct Frames(VecDeque<Bytes>, Option<Status>);

impl HttpBody for Frames {
    type Data = Bytes;
    type Error = Status;

    fn poll_frame(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Status>>> {
        match self.0.pop_front() {
            Some(frame) => Poll::Ready(Some(Ok(Frame::data(frame)))),
            None => Poll::Ready(self.1.take().map(Err)),
        }
    }
}

/// A request body the client keeps open and sends nothing on: nothing
/// is there when it is first read, and after that only the error it
/// holds, if it holds one.
struct Open(Option<Status>, bool);

impl HttpBody for Open {
    type Data = Bytes;
    type Error = Status;

    fn poll_frame(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Status>>> {
        if !std::mem::replace(&mut self.1, true) {
            return Poll::Pending;
        }
        self.0.take().map_or(Poll::Pending, |status| Poll::Ready(Some(Err(status))))
    }
}

/// One document as gRPC frames it: a zero flag, the length, the message.
fn framed(id: &str, output: AnalyzeOutput) -> Bytes {
    let document =
        AnalyzeDocument { id: id.into(), text: b"some text".to_vec(), output: output as i32, ..Default::default() };
    let message = AnalyzeStreamRequest { kind: Some(Kind::Document(document)) }.encode_to_vec();
    let mut frame = vec![0u8];
    frame.extend_from_slice(&(message.len() as u32).to_be_bytes());
    frame.extend_from_slice(&message);
    frame.into()
}

/// A document that needs no model and is queued.
pub(crate) const QUEUED: (&str, AnalyzeOutput) = ("a", AnalyzeOutput::DocumentGraph);

/// A document that names no model where one is needed and is refused.
pub(crate) const REFUSED: (&str, AnalyzeOutput) = ("b", AnalyzeOutput::Vectors);

/// The input of a stream of `documents` whose body then ends in `end`,
/// and the body's mark.
pub(crate) fn input(
    documents: &[(&str, AnalyzeOutput)],
    end: Option<Status>,
) -> (Streaming<AnalyzeStreamRequest>, InputFailed) {
    let frames = documents.iter().map(|(id, output)| framed(id, *output)).collect();
    input_of(Body::new(Frames(frames, end)))
}

/// The input of a stream whose request the client keeps open and sends
/// nothing on, and the body's mark.
pub(crate) fn open_input() -> (Streaming<AnalyzeStreamRequest>, InputFailed) {
    input_of(Body::new(Open(None, false)))
}

/// The input of a stream whose request has `body`, and the body's mark.
fn input_of(body: Body) -> (Streaming<AnalyzeStreamRequest>, InputFailed) {
    type Wire = tonic_prost::ProstCodec<AnalyzeStreamRequest, AnalyzeStreamRequest>;
    let request = http::Request::builder().uri(METHOD_PATH).body(body).unwrap();
    let request = input::mark(request);
    let mark = InputFailed::of(request.extensions());
    (Streaming::new_request(Wire::default().decoder(), request.into_body(), None, None), mark)
}

/// [`read_of`] the two documents, [`QUEUED`] and then [`REFUSED`].
pub(crate) async fn read(end: Option<Status>) -> (Arc<Shared>, mpsc::Receiver<Envelope>) {
    read_of(&[QUEUED, REFUSED], end).await
}

/// The reader run to its end over a stream of `documents` whose body
/// ends in `end`: the counts of a server of its own, and the queue as
/// the reader left it for the engine.
pub(crate) async fn read_of(
    documents: &[(&str, AnalyzeOutput)],
    end: Option<Status>,
) -> (Arc<Shared>, mpsc::Receiver<Envelope>) {
    let (inbound, mark) = input(documents, end);
    let (reader, queued) = reader();
    let shared = reader.shared.clone();
    reader.run(inbound, mark).await;
    (shared, queued)
}

/// A reader of a server of its own, and the queue it hands over to.
fn reader() -> (Reader, mpsc::Receiver<Envelope>) {
    let state = Arc::new(State::new(Vec::new(), Vec::new()));
    let shared = state.stream.clone();
    let (work, queued) = mpsc::channel(8);
    let room = || Arc::new(Semaphore::new(MAX_QUEUED_BYTES_PER_STREAM));
    (Reader { state, shared, stream_items: room(), stream_bytes: room(), work, dead: Dead::new() }, queued)
}

/// The reader run over a request the client keeps open and sends
/// nothing on, while `stream` runs beside it with the stream's mark of
/// death: the queue as the reader left it.
pub(crate) async fn read_open<F: Future<Output = ()>>(stream: impl FnOnce(Arc<Dead>) -> F) -> mpsc::Receiver<Envelope> {
    let (inbound, mark) = input_of(Body::new(Open(None, false)));
    let (reader, queued) = reader();
    let stream = stream(reader.dead.clone());
    tokio::join!(reader.run(inbound, mark), stream);
    queued
}

/// The reader run over a request that has nothing when first read and
/// fails with `then` after, the stream dying in between: the reader
/// wakes to both at once. The counts of its server, and the queue as
/// the reader left it.
pub(crate) async fn read_dying(then: Status) -> (Arc<Shared>, mpsc::Receiver<Envelope>) {
    let (inbound, mark) = input_of(Body::new(Open(Some(then), false)));
    let (reader, queued) = reader();
    let (shared, dead) = (reader.shared.clone(), reader.dead.clone());
    let mut run = std::pin::pin!(reader.run(inbound, mark));
    assert!(std::future::poll_fn(|cx| Poll::Ready(run.as_mut().poll(cx).is_pending())).await);
    dead.set();
    run.await;
    (shared, queued)
}
