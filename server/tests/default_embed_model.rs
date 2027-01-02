//! Which embedding model a call that names none runs on, and that
//! Capabilities lists the same one. Real bundles, a real server, a real
//! client.

#![cfg(feature = "full")]

mod common;

use std::path::{Path, PathBuf};

use common::*;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::{AnalyzePipelineRequest, CapabilitiesRequest, DocumentGraphResponse};
use turbo_kserve::{Serve, Server};

const TEXT: &str = "Ada wrote the first program. The engine was never built.";

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata").join(name)
}

/// The bundles served in this order on the CPU, each under its name,
/// none of them loaded yet.
async fn serve_all(models: &[(&str, &Path)]) -> (Server, Analysis) {
    let models = models.iter().map(|(name, bundle)| ModelConfig {
        bundle: bundle.to_str().unwrap().to_string(),
        name: Some((*name).into()),
        device: Device::Index(cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    });
    let s = Server::start("127.0.0.1:0".parse().unwrap(), models.collect(), MAX, Serve::default()).await.unwrap();
    let at = format!("http://{}", s.local_addr());
    let a = turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient::connect(at).await.unwrap();
    (s, a.max_decoding_message_size(MAX))
}

async fn analyzed(a: &mut Analysis, profile: &str, steps: &[&str]) -> DocumentGraphResponse {
    let request = AnalyzePipelineRequest {
        doc_id: "doc".into(),
        text: TEXT.into(),
        profile: profile.into(),
        steps: steps.iter().map(|s| (*s).into()).collect(),
        ..Default::default()
    };
    let mut events = a.analyze_document_progressive(request).await.unwrap().into_inner();
    while let Some(event) = events.message().await.unwrap() {
        if let Some(Event::Complete(done)) = event.event {
            return done;
        }
    }
    panic!("the stream ended without its final answer")
}

/// The manifest digest of the model that wrote `layer`.
fn wrote(done: &DocumentGraphResponse, layer: &str) -> String {
    let info = done.layers.iter().find(|l| l.layer == layer).unwrap_or_else(|| panic!("no {layer}: {:?}", done.layers));
    info.model.as_ref().unwrap_or_else(|| panic!("{layer} names no model")).sha256.clone()
}

/// The digest Capabilities lists for the served `name`.
async fn digest(a: &mut Analysis, name: &str) -> String {
    let listed = a.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    listed.bundles.into_iter().find(|b| b.name == name).unwrap().model.unwrap().sha256
}

/// The model Capabilities says a call naming none embeds with.
async fn listed_default(a: &mut Analysis) -> String {
    a.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner().default_embed_model
}

#[tokio::test]
async fn a_call_naming_no_model_embeds_with_the_embedding_model_and_not_the_tagger_served_first() {
    let (tagger, embedder) = (testdata("tiny-bert-heads-bundle"), testdata("tiny-bert-bundle"));
    let (s, mut a) = serve_all(&[("tagger", &tagger), ("embedder", &embedder), ("second", &embedder)]).await;
    s.load().await.unwrap();
    let (tagger, embedder) = (digest(&mut a, "tagger").await, digest(&mut a, "embedder").await);
    assert_ne!(tagger, embedder);
    assert_eq!(listed_default(&mut a).await, "embedder", "the first served of those that embed");
    let done = analyzed(&mut a, "default-v1", &[]).await;
    for layer in ["turbo:subwords", "turbo:embeddings<turbo:chunks>"] {
        assert_eq!(wrote(&done, layer), embedder, "{layer}");
    }
    // A step that needs a head runs on the model that has it.
    let done = analyzed(&mut a, "annotate-v1", &[]).await;
    assert_eq!(wrote(&done, "turbo:pos"), tagger);
    s.stop().await;
}

#[tokio::test]
async fn the_listed_default_is_the_only_model_there_is_or_none() {
    let tagger = testdata("tiny-bert-heads-bundle");
    let (s, mut a) = serve_all(&[("tagger", &tagger)]).await;
    assert_eq!(listed_default(&mut a).await, "", "listed, and not loaded yet");
    s.load().await.unwrap();
    assert_eq!(listed_default(&mut a).await, "tagger");
    let sha256 = digest(&mut a, "tagger").await;
    let done = analyzed(&mut a, "default-v1", &[]).await;
    assert_eq!(wrote(&done, "turbo:embeddings<turbo:chunks>"), sha256);
    s.stop().await;
}
