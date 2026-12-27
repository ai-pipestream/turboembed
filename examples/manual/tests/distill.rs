//! A complete training and two inference calls on an isolated server.
use turbo_client::proto::training::{
    ListStaticModelsRequest, turbo_training_service_client::TurboTrainingServiceClient,
};
use turbo_kserve::{
    Serve, Server,
    config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig},
};
use turbo_manual_examples::Settings;
use turbo_scratch::Scratch;

#[allow(dead_code)]
#[path = "../../../manual/examples/distill.rs"]
mod distill;

#[tokio::test]
async fn the_model_is_verified_used_and_removed() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/tiny-bert-bundle");
    let teacher = ModelConfig::parse(&format!("name=small,bundle={path},device=cpu,sessions=1")).unwrap();
    let dir = Scratch::at(std::env::temp_dir().join(format!("distill-lesson-{}", std::process::id())));
    std::fs::create_dir(&dir).unwrap();
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![teacher],
        DEFAULT_MAX_MESSAGE_BYTES,
        Serve { admin: true, training: Some(dir.to_path_buf()), ..Default::default() },
    )
    .await
    .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    let input = Settings::of(&[
        ("server", &at),
        ("teacher", "small"),
        ("text", "hello world"),
        ("text", "world hello"),
        ("text", "hello"),
    ]);
    let got = distill::run(&input).await.unwrap();
    for word in [
        "ADMITTED",
        "KEPT",
        "EMBEDDING",
        "REDUCED 16",
        "MEASURED",
        "SEALED",
        "LOADED",
        "small: 3 vectors",
        "3 vectors of 16 numbers",
        "Removed table-",
    ] {
        assert!(got.contains(word), "{got}");
    }
    let mut client = TurboTrainingServiceClient::connect(at).await.unwrap();
    assert!(client.list_static_models(ListStaticModelsRequest {}).await.unwrap().into_inner().models.is_empty());
    server.stop().await;
}
