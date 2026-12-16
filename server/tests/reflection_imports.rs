//! Fresh reflection streams return enough descriptors to resolve imported types.

#![cfg(feature = "full")]

use std::collections::HashSet;

use prost::Message as _;
use prost_reflect::DescriptorPool;
use prost_types::FileDescriptorProto;
use tokio_stream::once;
use tonic::transport::Endpoint;
use tonic_reflection::pb::{v1, v1alpha};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::sink::SinkReceiver;
use turbo_kserve::{Serve, Server};

const FILE: &str = "turbo_sink.proto";
const SYMBOL: &str = "turbo.sink.v1.TurboSinkService";

// The sink imports analysis, which imports typed annotations through multiple paths.
fn check_sink_descriptors(bytes: Vec<Vec<u8>>) {
    let files: Vec<_> = bytes.iter().map(|b| FileDescriptorProto::decode(b.as_slice()).unwrap()).collect();
    assert_eq!(files.first().unwrap().name(), FILE);
    let names: HashSet<_> = files.iter().map(|f| f.name()).collect();
    assert_eq!(names.len(), files.len(), "duplicate descriptor in reply");
    let mut pool = DescriptorPool::new();
    pool.add_file_descriptor_protos(files).expect("one response must resolve every import");
    assert!(pool.get_service_by_name(SYMBOL).is_some());
    assert!(pool.get_message_by_name("turbo.result.v1.TypedDocumentResult").is_some());
    assert!(pool.get_service_by_name("grpc.health.v1.Health").is_none());
}

#[tokio::test]
async fn fresh_reflection_stream_returns_the_import_closure() {
    use v1::server_reflection_request::MessageRequest as V1;
    use v1alpha::server_reflection_request::MessageRequest as Alpha;

    let model = ModelConfig::parse(concat!(
        "bundle=",
        env!("CARGO_MANIFEST_DIR"),
        "/../testdata/tiny-bert-bundle,device=cpu,sessions=1"
    ))
    .unwrap();
    let serve = Serve { sink_receiver: Some(SinkReceiver::new(|_| {})), ..Serve::default() };
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), vec![model], DEFAULT_MAX_MESSAGE_BYTES, serve).await.unwrap();
    let channel = Endpoint::from_shared(format!("http://{}", server.local_addr())).unwrap().connect().await.unwrap();

    let mut client = v1::server_reflection_client::ServerReflectionClient::new(channel.clone());
    for query in [V1::FileByFilename(FILE.into()), V1::FileContainingSymbol(SYMBOL.into())] {
        let request = v1::ServerReflectionRequest { message_request: Some(query), ..Default::default() };
        let mut stream = client.server_reflection_info(once(request)).await.unwrap().into_inner();
        let reply = stream.message().await.unwrap().unwrap();
        let Some(v1::server_reflection_response::MessageResponse::FileDescriptorResponse(files)) =
            reply.message_response
        else {
            panic!("expected v1 descriptors");
        };
        check_sink_descriptors(files.file_descriptor_proto);
    }

    let mut client = v1alpha::server_reflection_client::ServerReflectionClient::new(channel);
    for query in [Alpha::FileByFilename(FILE.into()), Alpha::FileContainingSymbol(SYMBOL.into())] {
        let request = v1alpha::ServerReflectionRequest { message_request: Some(query), ..Default::default() };
        let mut stream = client.server_reflection_info(once(request)).await.unwrap().into_inner();
        let reply = stream.message().await.unwrap().unwrap();
        let Some(v1alpha::server_reflection_response::MessageResponse::FileDescriptorResponse(files)) =
            reply.message_response
        else {
            panic!("expected v1alpha descriptors");
        };
        check_sink_descriptors(files.file_descriptor_proto);
    }
    server.stop().await;
}
