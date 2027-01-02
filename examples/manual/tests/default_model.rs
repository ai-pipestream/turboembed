//! The model a program embeds with when its block names none.
use std::path::Path;

use turbo_client::proto::result::CapabilitiesResponse;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::book::Model;
use turbo_manual_examples::{Settings, default_embed_bundle, default_embed_model};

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
async fn a_program_told_no_model_embeds_with_the_embedder_and_not_the_tagger_served_first() {
    let (server, at) = serving(&[("tagger", "tiny-bert-heads-bundle"), ("embedder", "tiny-bert-bundle")]).await;
    server.load().await.unwrap();
    assert_eq!(default_embed_model(&at).await.unwrap(), "embedder");
    let settings = Settings::of(&[("server", &at), ("text", "A red kite."), ("text", "A red fox.")]);
    assert_eq!(Model::of(&settings).await.unwrap().name, "embedder");
    let out = embed::run(&settings).await.unwrap();
    assert!(out.contains("embedder") && !out.contains("tagger"), "{out}");
    server.stop().await;
}

#[tokio::test]
async fn a_server_that_has_loaded_no_embedding_model_is_an_error_that_says_so() {
    let (server, at) = serving(&[("embedder", "tiny-bert-bundle")]).await;
    let why = default_embed_model(&at).await.unwrap_err().to_string();
    assert!(why.ends_with("serves no embedding model"), "{why}");
    assert_eq!(default_embed_bundle(CapabilitiesResponse::default()).unwrap_err(), "serves no embedding model");
    server.stop().await;
}

/// A server of taggers, and one that answers without the default's field,
/// serve embedding bundles and name none of them.
#[tokio::test]
async fn a_server_that_names_no_default_is_an_error_that_lists_what_it_serves() {
    let (server, at) = serving(&[("tagger", "tiny-bert-heads-bundle")]).await;
    server.load().await.unwrap();
    let why = default_embed_model(&at).await.unwrap_err().to_string();
    assert!(why.contains("names no default embedding model among those it serves (tagger)"), "{why}");
    server.stop().await;
}
