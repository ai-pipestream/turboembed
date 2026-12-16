//! Package readiness through named gRPC Health and KServe ModelReady.

#![cfg(feature = "full")]

#[path = "gliner_progressive/fixture.rs"]
mod gliner;
#[path = "gliner2_progressive/fixture.rs"]
mod gliner2;
mod kserve;

use kserve::*;
use turbo_kserve::api::TURBO_E_BUNDLE_NOT_FOUND;
use turbo_kserve::device::Named;
use turbo_kserve::proto::health::HealthCheckRequest;
use turbo_kserve::proto::health::health_check_response::ServingStatus;
use turbo_kserve::proto::health::health_client::HealthClient;

async fn package_readiness(name: &str, path: &Path, revision: &str) {
    let config =
        ModelConfig { name: Some(name.into()), device: Device::Named(Named::parse("cpu").unwrap()), ..model(path, 1) };
    let server = Server::start("127.0.0.1:0".parse().unwrap(), vec![config], MAX, Serve::default()).await.unwrap();
    let mut kserve = client(&server).await;
    let mut health = HealthClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    let service = HealthCheckRequest { service: name.into() };
    let ready = |version: &str| ModelReadyRequest { name: name.into(), version: version.into() };

    assert_eq!(health.check(service.clone()).await.unwrap().into_inner().status(), ServingStatus::NotServing);
    assert!(!kserve.model_ready(ready("unknown")).await.unwrap().into_inner().ready);

    server.load().await.unwrap();
    assert_eq!(health.check(service.clone()).await.unwrap().into_inner().status(), ServingStatus::Serving);
    for version in ["", revision] {
        assert!(kserve.model_ready(ready(version)).await.unwrap().into_inner().ready, "{name} version {version:?}");
    }
    let wrong = kserve.model_ready(ready("wrong")).await.unwrap_err();
    assert_eq!(refusal(&wrong), (Code::NotFound, TURBO_E_BUNDLE_NOT_FOUND, 0));
    let missing = kserve.model_ready(ModelReadyRequest { name: "unregistered".into(), ..ready("") }).await.unwrap_err();
    assert_eq!(refusal(&missing), (Code::NotFound, TURBO_E_BUNDLE_NOT_FOUND, 0));

    server.drain();
    assert_eq!(health.check(service).await.unwrap().into_inner().status(), ServingStatus::NotServing);
    assert!(!kserve.model_ready(ready(revision)).await.unwrap().into_inner().ready);
    server.stop().await;
}

#[tokio::test]
async fn gliner_readiness_matches_named_health() {
    package_readiness("gliner", &gliner::package(), &"1".repeat(40)).await;
}

#[tokio::test]
async fn gliner2_readiness_matches_named_health() {
    package_readiness("gliner2", &gliner2::package(), &"2".repeat(40)).await;
}
