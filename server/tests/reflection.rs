//! Integration tests for gRPC Server Reflection (`v1` and `v1alpha`),
//! verifying mounted service listing, symbol/file descriptor lookup,
//! conditional `TurboSinkService` advertising, TLS/mTLS, bearer auth,
//! and Prometheus metrics labeling (`#2900`).

#![cfg(feature = "full")]

use crate::common;

use std::path::PathBuf;

use prost::Message as _;
use prost_types::FileDescriptorProto;
use tokio_stream::StreamExt as _;
use tonic::metadata::MetadataValue;
use tonic::transport::{Certificate, Channel, ClientTlsConfig, Endpoint, Identity};
use tonic::{Code, Request};
use tonic_reflection::pb::v1::ServerReflectionRequest as V1Request;
use tonic_reflection::pb::v1::server_reflection_client::ServerReflectionClient as V1Client;
use tonic_reflection::pb::v1::server_reflection_request::MessageRequest as V1Req;
use tonic_reflection::pb::v1::server_reflection_response::MessageResponse as V1Resp;
use tonic_reflection::pb::v1alpha::ServerReflectionRequest as V1AlphaRequest;
use tonic_reflection::pb::v1alpha::server_reflection_client::ServerReflectionClient as V1AlphaClient;
use tonic_reflection::pb::v1alpha::server_reflection_request::MessageRequest as V1AlphaReq;
use tonic_reflection::pb::v1alpha::server_reflection_response::MessageResponse as V1AlphaResp;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::sink::SinkReceiver;
use turbo_kserve::tls::TlsConfig;
use turbo_kserve::{AuthConfig, Serve, Server};

use common::*;

const EXPECTED_BASE_SERVICES: &[&str] = &[
    "grpc.health.v1.Health",
    "grpc.reflection.v1.ServerReflection",
    "grpc.reflection.v1alpha.ServerReflection",
    "inference.GRPCInferenceService",
    "turbo.ontology.v1.TurboOntologyTrainerService",
    "turbo.result.v1.AnalysisService",
    "turbo.search.v1.TurboSearchService",
    "turbo.training.v1.TurboCatalogService",
    "turbo.training.v1.TurboTrainingService",
    "turbo.vocabulary.v1.TurboVocabularyService",
];

const SERVER_CA_PEM: &str = "-----BEGIN CERTIFICATE-----\n\
MIIBhDCCASqgAwIBAgIUAVogSpXO+xbeQ4x9o1xRs9pbHo8wCgYIKoZIzj0EAwIw\n\
HzEdMBsGA1UEAwwUdHVyYm8tdGVzdC1zZXJ2ZXItY2EwIBcNMjYxMDI2MDY0NjM3\n\
WhgPMjEyNjEwMDIwNjQ2MzdaMB8xHTAbBgNVBAMMFHR1cmJvLXRlc3Qtc2VydmVy\n\
LWNhMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE9sFFiocjmxKXQ0kCtYZ7tmSY\n\
4hYeE1i66YfvRcbSiufRzGTY7h3xjboIymPNxoeEgvgk1231MfGd0vS3Xc7Qk6NC\n\
MEAwHQYDVR0OBBYEFOFpRbGCcyAKmJ0s5z3Ahii6GYDdMA8GA1UdEwEB/wQFMAMB\n\
Af8wDgYDVR0PAQH/BAQDAgEGMAoGCCqGSM49BAMCA0gAMEUCIQCYhj6qYO018b+k\n\
THo9t4rdisRMQVK5qXp1b3TTiqwu0wIgPFW9G8RUUEgj76ET9gx6m2PWA+7QmoHs\n\
czkEzHeFhYU=\n\
-----END CERTIFICATE-----\n";

const SERVER_CERT_PEM: &str = "-----BEGIN CERTIFICATE-----\n\
MIIBhDCCASugAwIBAgIUMDz+0icDFMibjkseSNPtVqwKB3MwCgYIKoZIzj0EAwIw\n\
HzEdMBsGA1UEAwwUdHVyYm8tdGVzdC1zZXJ2ZXItY2EwIBcNMjYxMDI2MDY0NjM3\n\
WhgPMjEyNjEwMDIwNjQ2MzdaMBQxEjAQBgNVBAMMCWxvY2FsaG9zdDBZMBMGByqG\n\
SM49AgEGCCqGSM49AwEHA0IABOi+ACPVzeNQULfW6uWG0DxJwUaESso6RcyeDKLF\n\
i2luj3jexu9SFUiZAXxeNuiYmD2NblgiY75pp/D2SNGD2BajTjBMMAkGA1UdEwQC\n\
MAAwDgYDVR0PAQH/BAQDAgWgMBMGA1UdJQQMMAoGCCsGAQUFBwMBMBoGA1UdEQQT\n\
MBGCCWxvY2FsaG9zdIcEfwAAATAKBggqhkjOPQQDAgNHADBEAiAyBIr/0nJz51E0\n\
0JHXUsmLmZKA3KgLL/mZu33rcPWbYwIgAgeirtnliflpsQbdl0I3BqLVt3Jo8PuU\n\
3eF5aNpH2eI=\n\
-----END CERTIFICATE-----\n";

const SERVER_KEY_PEM: &str = "-----BEGIN PRIVATE KEY-----\n\
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgXTzexqw3bQIvfaiE\n\
kQgrSussEkBOWa4hXiu6rEivRoahRANCAATovgAj1c3jUFC31urlhtA8ScFGhErK\n\
OkXMngyixYtpbo943sbvUhVImQF8XjbomJg9jW5YImO+aafw9kjRg9gW\n\
-----END PRIVATE KEY-----\n";

const CLIENT_CA_PEM: &str = "-----BEGIN CERTIFICATE-----\n\
MIIBhDCCASqgAwIBAgIUCwI4eaomEa2NQucISG+RmGkANgswCgYIKoZIzj0EAwIw\n\
HzEdMBsGA1UEAwwUdHVyYm8tdGVzdC1jbGllbnQtY2EwIBcNMjYxMDI2MDY0NjM3\n\
WhgPMjEyNjEwMDIwNjQ2MzdaMB8xHTAbBgNVBAMMFHR1cmJvLXRlc3QtY2xpZW50\n\
LWNhMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE8jVI3Hds8oK1Yg/bFVmhD4on\n\
IicKOIljXpmgDbkWCrdQ+vGIWz+QGzaogoxPSEEgSJh2wiXDGjvFOnZEHhfL/qNC\n\
MEAwHQYDVR0OBBYEFBrce0+O9No7TUNZYFQdhqUK2y16MA8GA1UdEwEB/wQFMAMB\n\
Af8wDgYDVR0PAQH/BAQDAgEGMAoGCCqGSM49BAMCA0gAMEUCIQDjkLhdXJhECicj\n\
CqsrrCAAVxBJs/fN0e1ltw/WdwCFewIgBJYooOLNq6lwZDv3cGk8x22fQIQCMmVK\n\
+48ct49bQE0=\n\
-----END CERTIFICATE-----\n";

const CLIENT_CERT_PEM: &str = "-----BEGIN CERTIFICATE-----\n\
MIIBcDCCARegAwIBAgIUMQ8BSBhmrVSddhRHRzewospjnBUwCgYIKoZIzj0EAwIw\n\
HzEdMBsGA1UEAwwUdHVyYm8tdGVzdC1jbGllbnQtY2EwIBcNMjYxMDI2MDY0NjM3\n\
WhgPMjEyNjEwMDIwNjQ2MzdaMBwxGjAYBgNVBAMMEXR1cmJvLXRlc3QtY2xpZW50\n\
MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE4hKHzD/yw8WF02D3olK6XqebknlB\n\
IweseYnw8uJQ42Lureyzoewzgu/abKz2w48EWVasOawgDU92BIetnHODX6MyMDAw\n\
CQYDVR0TBAIwADAOBgNVHQ8BAf8EBAMCB4AwEwYDVR0lBAwwCgYIKwYBBQUHAwIw\n\
CgYIKoZIzj0EAwIDRwAwRAIgIQPpzjXnFD9yNfeudzAerg4a7ec2T1jCANbPtUDw\n\
MKkCIFas6p9vhLm1k80xLmLuJtbOEJFhHhhEaSnv4KGmlTy1\n\
-----END CERTIFICATE-----\n";

const CLIENT_KEY_PEM: &str = "-----BEGIN PRIVATE KEY-----\n\
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgJi4WvkLcjdwN4Jlb\n\
Os9NOaLaxBg5BVnrCfvk/9S66d+hRANCAATiEofMP/LDxYXTYPeiUrpep5uSeUEj\n\
B6x5ifDy4lDjYu6t7LOh7DOC79psrPbDjwRZVqw5rCANT3YEh62cc4Nf\n\
-----END PRIVATE KEY-----\n";

static CERT_SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct CertDir {
    dir: PathBuf,
    cert: PathBuf,
    key: PathBuf,
    client_ca: PathBuf,
}

impl CertDir {
    fn create() -> Self {
        let id =
            format!("refl-{}-{}", std::process::id(), CERT_SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let dir = root.join("target/server-tls-tests").join(id);
        std::fs::create_dir_all(&dir).unwrap();
        let cert = dir.join("server.pem");
        let key = dir.join("server.key");
        let client_ca = dir.join("client_ca.pem");
        std::fs::write(&cert, SERVER_CERT_PEM).unwrap();
        std::fs::write(&key, SERVER_KEY_PEM).unwrap();
        std::fs::write(&client_ca, CLIENT_CA_PEM).unwrap();
        Self { dir, cert, key, client_ca }
    }
}

impl Drop for CertDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn model_cfg() -> ModelConfig {
    ModelConfig {
        bundle: tiny().to_str().unwrap().to_string(),
        name: None,
        device: Device::Index(cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    }
}

fn with_bearer<T>(mut req: Request<T>, token: &str) -> Request<T> {
    let val = MetadataValue::try_from(format!("Bearer {token}")).unwrap();
    req.metadata_mut().insert("authorization", val);
    req
}

async fn call_v1(client: &mut V1Client<Channel>, msg: V1Req, token: Option<&str>) -> Result<V1Resp, tonic::Status> {
    let inner = tokio_stream::once(V1Request { host: String::new(), message_request: Some(msg) });
    let req = match token {
        Some(t) => with_bearer(Request::new(inner), t),
        None => Request::new(inner),
    };
    let mut stream = client.server_reflection_info(req).await?.into_inner();
    let resp = stream.next().await.transpose()?.ok_or_else(|| tonic::Status::internal("empty stream"))?;
    Ok(resp.message_response.expect("message_response"))
}

async fn call_v1alpha(
    client: &mut V1AlphaClient<Channel>,
    msg: V1AlphaReq,
    token: Option<&str>,
) -> Result<V1AlphaResp, tonic::Status> {
    let inner = tokio_stream::once(V1AlphaRequest { host: String::new(), message_request: Some(msg) });
    let req = match token {
        Some(t) => with_bearer(Request::new(inner), t),
        None => Request::new(inner),
    };
    let mut stream = client.server_reflection_info(req).await?.into_inner();
    let resp = stream.next().await.transpose()?.ok_or_else(|| tonic::Status::internal("empty stream"))?;
    Ok(resp.message_response.expect("message_response"))
}

async fn connect_tls(
    addr: std::net::SocketAddr,
    with_client_identity: bool,
) -> Result<Channel, tonic::transport::Error> {
    let mut tls = ClientTlsConfig::new().domain_name("localhost").ca_certificate(Certificate::from_pem(SERVER_CA_PEM));
    if with_client_identity {
        tls = tls.identity(Identity::from_pem(CLIENT_CERT_PEM, CLIENT_KEY_PEM));
    }
    Endpoint::from_shared(format!("https://localhost:{}", addr.port()))
        .unwrap()
        .tls_config(tls)
        .unwrap()
        .connect()
        .await
}

#[tokio::test]
async fn reflection_v1_and_v1alpha_list_and_describe_mounted_services() {
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![model_cfg()], MAX, Serve::default()).await.unwrap();
    s.load().await.unwrap();

    let ch = Endpoint::from_shared(format!("http://{}", s.local_addr())).unwrap().connect().await.unwrap();
    let mut v1 = V1Client::new(ch.clone());
    let mut v1alpha = V1AlphaClient::new(ch);

    let V1Resp::ListServicesResponse(listed_v1) =
        call_v1(&mut v1, V1Req::ListServices(String::new()), None).await.unwrap()
    else {
        panic!("expected ListServicesResponse from v1");
    };
    let mut names_v1: Vec<&str> = listed_v1.service.iter().map(|s| s.name.as_str()).collect();
    names_v1.sort_unstable();
    assert_eq!(names_v1, EXPECTED_BASE_SERVICES);

    let V1AlphaResp::ListServicesResponse(listed_alpha) =
        call_v1alpha(&mut v1alpha, V1AlphaReq::ListServices(String::new()), None).await.unwrap()
    else {
        panic!("expected ListServicesResponse from v1alpha");
    };
    let mut names_alpha: Vec<&str> = listed_alpha.service.iter().map(|s| s.name.as_str()).collect();
    names_alpha.sort_unstable();
    assert_eq!(names_alpha, EXPECTED_BASE_SERVICES);

    // Verify symbol lookup across main services, imported files, and both reflection descriptors.
    for (symbol, expected_pkg) in [
        ("turbo.result.v1.AnalysisService", "turbo.result.v1"),
        ("turbo.result.v1.PiiMention", "turbo.result.v1"),
        ("inference.ModelInferRequest", "inference"),
        ("grpc.health.v1.HealthCheckResponse", "grpc.health.v1"),
        // A method, a field, a oneof, and an enum value, which is named beside its enum.
        ("inference.GRPCInferenceService.ModelInfer", "inference"),
        ("inference.ModelInferRequest.model_name", "inference"),
        ("grpc.reflection.v1.ServerReflectionRequest.message_request", "grpc.reflection.v1"),
        ("grpc.health.v1.HealthCheckResponse.SERVING", "grpc.health.v1"),
        ("grpc.reflection.v1.ServerReflection", "grpc.reflection.v1"),
        ("grpc.reflection.v1alpha.ServerReflection", "grpc.reflection.v1alpha"),
    ] {
        let V1Resp::FileDescriptorResponse(fds) =
            call_v1(&mut v1, V1Req::FileContainingSymbol(symbol.into()), None).await.unwrap()
        else {
            panic!("expected FileDescriptorResponse for {symbol}");
        };
        let fd = FileDescriptorProto::decode(fds.file_descriptor_proto[0].as_slice()).unwrap();
        assert_eq!(fd.package.as_deref(), Some(expected_pkg));
    }

    // Verify v1alpha symbol lookup and file-by-filename transitive lookup.
    let V1AlphaResp::FileDescriptorResponse(alpha_fds) =
        call_v1alpha(&mut v1alpha, V1AlphaReq::FileContainingSymbol("turbo.result.v1.AnalysisService".into()), None)
            .await
            .unwrap()
    else {
        panic!("expected FileDescriptorResponse from v1alpha");
    };
    let alpha_fd = FileDescriptorProto::decode(alpha_fds.file_descriptor_proto[0].as_slice()).unwrap();
    assert!(alpha_fd.service.iter().any(|svc| svc.name.as_deref() == Some("AnalysisService")));

    let V1Resp::FileDescriptorResponse(by_file) =
        call_v1(&mut v1, V1Req::FileByFilename("turbo_typed_annotations.proto".into()), None).await.unwrap()
    else {
        panic!("expected FileDescriptorResponse by filename");
    };
    let typed_fd = FileDescriptorProto::decode(by_file.file_descriptor_proto[0].as_slice()).unwrap();
    assert_eq!(typed_fd.package.as_deref(), Some("turbo.result.v1"));

    // grpcurl queries AllExtensionNumbersOfType; ensure it succeeds cleanly.
    let ext = call_v1(&mut v1, V1Req::AllExtensionNumbersOfType("turbo.result.v1.AnalysisService".into()), None)
        .await
        .unwrap();
    assert!(matches!(ext, V1Resp::AllExtensionNumbersResponse(_)));

    // Unused/unknown symbol returns NotFound.
    let missing = call_v1(&mut v1, V1Req::FileContainingSymbol("no.such.Symbol".into()), None).await.unwrap_err();
    assert_eq!(missing.code(), Code::NotFound);

    assert_reflection_metrics(&s);
    s.stop().await;
}

fn assert_reflection_metrics(s: &Server) {
    let rendered = s.metrics();
    for expected in [
        "turbo_kserve_rpc_requests_total{rpc_system_name=\"grpc\",rpc_method=\"grpc.reflection.v1.ServerReflection/ServerReflectionInfo\",rpc_status_code=\"OK\"} 13",
        "turbo_kserve_rpc_requests_total{rpc_system_name=\"grpc\",rpc_method=\"grpc.reflection.v1.ServerReflection/ServerReflectionInfo\",rpc_status_code=\"NOT_FOUND\"} 1",
        "turbo_kserve_rpc_requests_total{rpc_system_name=\"grpc\",rpc_method=\"grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo\",rpc_status_code=\"OK\"} 2",
    ] {
        assert!(rendered.contains(expected), "expected metric line {expected:?} in:\n{rendered}");
    }
    assert!(!rendered.contains("rpc_method=\"_OTHER\""), "unexpected unknown method in:\n{rendered}");
}

#[tokio::test]
async fn reflection_lists_sink_service_only_when_sink_receiver_is_mounted() {
    let s = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model_cfg()],
        MAX,
        Serve { sink_receiver: Some(SinkReceiver::new(|_| {})), ..Serve::default() },
    )
    .await
    .unwrap();
    s.load().await.unwrap();

    let ch = Endpoint::from_shared(format!("http://{}", s.local_addr())).unwrap().connect().await.unwrap();
    let mut v1 = V1Client::new(ch);
    let V1Resp::ListServicesResponse(listed) =
        call_v1(&mut v1, V1Req::ListServices(String::new()), None).await.unwrap()
    else {
        panic!("expected ListServicesResponse");
    };
    let mut names: Vec<&str> = listed.service.iter().map(|s| s.name.as_str()).collect();
    names.sort_unstable();

    let mut expected: Vec<&str> = EXPECTED_BASE_SERVICES.to_vec();
    expected.push("turbo.sink.v1.TurboSinkService");
    expected.sort_unstable();
    assert_eq!(names, expected);

    s.stop().await;
}

#[tokio::test]
async fn reflection_honors_mtls_and_bearer_authentication() {
    let certs = CertDir::create();
    let auth = AuthConfig::from_tokens(["infer-only"], ["admin-only"]).unwrap();
    let s = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model_cfg()],
        MAX,
        Serve {
            tls: Some(TlsConfig {
                cert: certs.cert.clone(),
                key: certs.key.clone(),
                client_ca: Some(certs.client_ca.clone()),
            }),
            auth: Some(auth),
            ..Serve::default()
        },
    )
    .await
    .unwrap();
    s.load().await.unwrap();

    // Connection without client certificate must fail mTLS handshake.
    let no_cert_failed = match connect_tls(s.local_addr(), false).await {
        Err(_) => true,
        Ok(ch) => {
            let mut v1 = V1Client::new(ch);
            call_v1(&mut v1, V1Req::ListServices(String::new()), Some("infer-only")).await.is_err()
        }
    };
    assert!(no_cert_failed, "mTLS must reject reflection client without a client certificate");

    let ch = connect_tls(s.local_addr(), true).await.expect("mTLS handshake with client cert succeeds");
    let mut v1 = V1Client::new(ch.clone());
    let mut v1alpha = V1AlphaClient::new(ch);

    // Missing bearer token -> Unauthenticated.
    let err_v1 = call_v1(&mut v1, V1Req::ListServices(String::new()), None).await.unwrap_err();
    assert_eq!(err_v1.code(), Code::Unauthenticated);
    let err_alpha = call_v1alpha(&mut v1alpha, V1AlphaReq::ListServices(String::new()), None).await.unwrap_err();
    assert_eq!(err_alpha.code(), Code::Unauthenticated);

    // Infer (read-level) bearer token succeeds on both v1 and v1alpha.
    assert!(matches!(
        call_v1(&mut v1, V1Req::ListServices(String::new()), Some("infer-only")).await.unwrap(),
        V1Resp::ListServicesResponse(_)
    ));
    assert!(matches!(
        call_v1alpha(&mut v1alpha, V1AlphaReq::ListServices(String::new()), Some("infer-only")).await.unwrap(),
        V1AlphaResp::ListServicesResponse(_)
    ));

    // Admin bearer token also succeeds.
    assert!(matches!(
        call_v1(&mut v1, V1Req::FileContainingSymbol("turbo.result.v1.AnalysisService".into()), Some("admin-only"))
            .await
            .unwrap(),
        V1Resp::FileDescriptorResponse(_)
    ));

    s.stop().await;
}

macro_rules! reflection_limits_test {
    ($test:ident, $client:ident, $request:ident, $query:ident, $response:ident, $cumulative:expr) => {
        #[tokio::test]
        async fn $test() {
            let list = |host| $request { host, message_request: Some($query::ListServices(String::new())) };
            let first = list(String::new());
            let at = list("x".repeat(60));
            let over = list("x".repeat(61));
            assert_eq!(over.encoded_len(), at.encoded_len() + 1);
            // Two gRPC frame prefixes count toward the cumulative limit.
            let stream_limit = (first.encoded_len() + at.encoded_len() + 10) as u64;
            let (message_limit, max_stream_bytes) =
                if $cumulative { (MAX, Some(stream_limit)) } else { (at.encoded_len(), None) };

            let s = Server::start(
                "127.0.0.1:0".parse().unwrap(),
                vec![model_cfg()],
                message_limit,
                Serve { max_stream_bytes, ..Serve::default() },
            )
            .await
            .unwrap();
            let channel = Endpoint::from_shared(format!("http://{}", s.local_addr())).unwrap().connect().await.unwrap();
            let mut client = $client::new(channel);
            for (last, exceeds_limit) in [(at.clone(), false), (over, true), (at, false)] {
                let (send, requests) = tokio::sync::mpsc::channel(1);
                send.send(first.clone()).await.unwrap();
                let mut stream = client
                    .server_reflection_info(tokio_stream::wrappers::ReceiverStream::new(requests))
                    .await
                    .unwrap()
                    .into_inner();
                let reply = stream.message().await.unwrap().unwrap();
                assert!(matches!(reply.message_response, Some($response::ListServicesResponse(_))));
                // Wait for the first response so the second request crosses the wire separately.
                send.send(last).await.unwrap();
                drop(send);
                if exceeds_limit {
                    assert_eq!(stream.message().await.unwrap_err().code(), Code::ResourceExhausted);
                } else {
                    let reply = stream.message().await.unwrap().unwrap();
                    assert!(matches!(reply.message_response, Some($response::ListServicesResponse(_))));
                    assert!(stream.message().await.unwrap().is_none());
                }
            }
            s.stop().await;
        }
    };
}

reflection_limits_test!(v1_request_limits_per_message, V1Client, V1Request, V1Req, V1Resp, false);
reflection_limits_test!(v1_request_limits_cumulative, V1Client, V1Request, V1Req, V1Resp, true);
reflection_limits_test!(
    v1alpha_request_limits_per_message,
    V1AlphaClient,
    V1AlphaRequest,
    V1AlphaReq,
    V1AlphaResp,
    false
);
reflection_limits_test!(
    v1alpha_request_limits_cumulative,
    V1AlphaClient,
    V1AlphaRequest,
    V1AlphaReq,
    V1AlphaResp,
    true
);
