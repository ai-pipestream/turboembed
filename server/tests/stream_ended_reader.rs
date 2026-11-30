//! A stream that has ended while the client keeps its request open
//! (#2830). The reader of an ended stream does not wait for the client's
//! next message: it lets go of the request, and the server tells the
//! client to stop sending. The client here is a bare HTTP/2 one, so it
//! sends exactly the frames the test writes and nothing after them.

mod common;

use std::future::poll_fn;
use std::time::Duration;

use prost::Message as _;
use tonic::codegen::http;
use turbo_kserve::proto::result::AnalyzeStreamRequest;

const WAIT: Duration = Duration::from_secs(10);

/// One message as gRPC frames it: a zero flag, the length, the message.
fn framed(message: &AnalyzeStreamRequest) -> bytes::Bytes {
    let message = message.encode_to_vec();
    let mut frame = vec![0u8];
    frame.extend_from_slice(&(message.len() as u32).to_be_bytes());
    frame.extend_from_slice(&message);
    frame.into()
}

#[tokio::test]
async fn a_stream_ended_by_its_deadline_lets_go_of_a_request_the_client_keeps_open() {
    let (s, _) = common::serve().await;
    let socket = tokio::net::TcpStream::connect(s.local_addr()).await.unwrap();
    let (sender, connection) = h2::client::handshake(socket).await.unwrap();
    let connection = tokio::spawn(connection);
    let mut sender = sender.ready().await.unwrap();
    let request = http::Request::builder()
        .method("POST")
        .uri(format!("http://{}/turbo.result.v1.AnalysisService/AnalyzeStream", s.local_addr()))
        .header("content-type", "application/grpc")
        .header("te", "trailers")
        .header("grpc-timeout", "200m")
        .body(())
        .unwrap();
    // The header is all the client ever sends: the request stays open.
    let (response, mut request) = sender.send_request(request, false).unwrap();
    request.send_data(framed(&common::stream_header(0, 0, 0)), false).unwrap();
    let response = common::within("the response", WAIT, response).await.unwrap();
    assert_eq!(response.status(), 200);
    let mut answers = response.into_body();
    let trailers = common::within("the stream's end", WAIT, answers.trailers()).await.unwrap().expect("trailers");
    assert_eq!(trailers.get("grpc-status").unwrap(), "4");

    // The stream is over and the client has not moved. The server asks it
    // to stop sending: a reset that is no error.
    let reset = common::within("the reset of the request", WAIT, poll_fn(|cx| request.poll_reset(cx))).await;
    assert_eq!(reset.unwrap(), h2::Reason::NO_ERROR);

    drop((request, answers, sender));
    connection.abort();
    s.stop().await;
}
