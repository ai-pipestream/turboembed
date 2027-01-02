//! The model a program runs on is the one its `--model` names.
use std::path::Path;

use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::book::Model;
use turbo_manual_examples::{Settings, embeds, named_bundle, named_model, served};

#[allow(dead_code)]
#[path = "../../../manual/examples/embed.rs"]
mod embed;

async fn serving(models: &[(&str, &str)]) -> (Server, String) {
    let models = models.iter().map(|(name, bundle)| {
        let bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata").join(bundle);
        ModelConfig::parse(&format!("name={name},bundle={},device=cpu,sessions=1", bundle.display())).unwrap()
    });
    let at = "127.0.0.1:0".parse().unwrap();
    let server = Server::start(at, models.collect(), DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

#[tokio::test]
async fn a_program_told_no_model_stops_with_the_names_of_the_served_ones() {
    let (server, at) = serving(&[("tagger", "tiny-bert-heads-bundle"), ("embedder", "tiny-bert-bundle")]).await;
    server.load().await.unwrap();
    let of =
        |more: &[(&str, &str)]| Settings::of(&[&[("server", at.as_str()), ("text", "A red kite.")], more].concat());
    let why = format!("name a model with --model: the server at {at} serves tagger, embedder");
    assert_eq!(embed::run(&of(&[])).await.unwrap_err().to_string(), why);
    assert_eq!(Model::of(&of(&[])).await.unwrap_err().to_string(), why);
    let parses = |b: &turbo_client::proto::result::BundleCapabilities| !b.head_steps.is_empty();
    let why = named_model(&of(&[]), "model", parses).await.unwrap_err().to_string();
    assert_eq!(why, format!("name a model with --model: the server at {at} serves tagger"));

    let out = embed::run(&of(&[("model", "embedder")])).await.unwrap();
    assert!(out.starts_with("embedder: "), "{out}");
    let listed = async |name| named_bundle(&of(&[("model", name)]), "model", served(&at).await.unwrap(), embeds);
    assert_eq!(listed("embedder").await.unwrap().name, "embedder");
    let why = format!("the server at {at} serves no nobody for --model: it serves tagger, embedder");
    assert_eq!(listed("nobody").await.unwrap_err(), why);
    server.stop().await;
}

#[tokio::test]
async fn a_server_that_has_loaded_no_model_is_an_error_that_says_so() {
    let (server, at) = serving(&[("embedder", "tiny-bert-bundle")]).await;
    let why = named_model(&Settings::of(&[("server", &at)]), "model", embeds).await.unwrap_err().to_string();
    assert_eq!(why, format!("the server at {at} serves no model for --model: load one"));
    server.stop().await;
}
