//! End-to-end gRPC acceptance tests verifying that learned vocabulary
//! pipeline bindings preserve `#`-prefixed rows after the column header while
//! ignoring `#` metadata lines before it (`#2807`).

#![cfg(feature = "full")]

use crate::vocab;

use tokio_stream::StreamExt;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis::{Document, ViewId};
use turbo_glossary_layers::GlossaryTerms;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::analyze_stream_request::Kind;
use turbo_kserve::proto::result::analyze_stream_response::Outcome;
use turbo_kserve::proto::result::{
    AnalyzeDocument, AnalyzeOutput, AnalyzePipelineRequest, AnalyzeStreamHeader, AnalyzeStreamRequest, DeviceBackend,
    DeviceName, DocumentGraphResponse, LoadBundleRequest, ModelRef, OffsetMode, VocabularyArtifactRef,
    VocabularyBinding,
};
use turbo_kserve::proto::vocabulary::LearnVocabularyHeader;
use turbo_kserve::results::document::codecs;
use turbo_kserve::{Serve, Server};
use vocab::{Client as VocabClient, dir, download, import as upload, learn};

type AnalysisClient = AnalysisServiceClient<tonic::transport::Channel>;

fn tiny_bundle_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-bert-bundle")
}

async fn start_server(vocabulary: std::path::PathBuf) -> (Server, AnalysisClient, VocabClient) {
    let model = ModelConfig {
        bundle: tiny_bundle_path().to_str().unwrap().into(),
        name: Some("base".into()),
        device: Device::Index(0),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };
    let serve = Serve { admin: true, vocabulary: Some(vocabulary), ..Serve::default() };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![model], MAX, serve).await.unwrap();
    s.load().await.unwrap();
    let addr = format!("http://{}", s.local_addr());
    let ac = AnalysisServiceClient::connect(addr.clone()).await.unwrap().max_decoding_message_size(MAX);
    let vc = VocabClient::connect(addr).await.unwrap().max_decoding_message_size(MAX);
    (s, ac, vc)
}

fn art_ref(id: &str, sha256: &str) -> VocabularyArtifactRef {
    VocabularyArtifactRef { artifact_id: id.into(), sha256: sha256.into() }
}

async fn progressive(
    ac: &mut AnalysisClient,
    model: &str,
    text: &str,
    vocabulary: Option<VocabularyBinding>,
) -> (DocumentGraphResponse, Document) {
    let req = AnalyzePipelineRequest {
        doc_id: "doc-hash-vocab".into(),
        text: text.into(),
        offsets: OffsetMode::Utf8 as i32,
        profile: "default".into(),
        model: model.into(),
        vocabulary,
        ..Default::default()
    };
    let mut stream = ac.analyze_document_progressive(req).await.unwrap().into_inner();
    let mut complete = None;
    while let Some(ev) = stream.next().await {
        if let Some(Event::Complete(c)) = ev.unwrap().event {
            complete = Some(c);
        }
    }
    let resp = complete.expect("Complete event");
    let doc = import(&DocumentGraph::from_bytes(&resp.graph).unwrap(), codecs()).unwrap();
    (resp, doc)
}

async fn stream_graph(
    ac: &mut AnalysisClient,
    model: &str,
    text: &str,
    vocabulary: Option<VocabularyBinding>,
) -> (DocumentGraphResponse, Document) {
    let doc = AnalyzeDocument {
        id: "stream-hash-1".into(),
        model: model.into(),
        text: text.as_bytes().to_vec(),
        output: AnalyzeOutput::DocumentGraph as i32,
        offsets: OffsetMode::Utf8 as i32,
        vocabulary,
        ..Default::default()
    };
    let reqs = vec![
        AnalyzeStreamRequest { kind: Some(Kind::Header(AnalyzeStreamHeader::default())) },
        AnalyzeStreamRequest { kind: Some(Kind::Document(doc)) },
    ];
    let mut stream = ac.analyze_stream(tokio_stream::iter(reqs)).await.unwrap().into_inner();
    let resp = stream.next().await.unwrap().unwrap();
    let Some(Outcome::DocumentGraph(dg)) = resp.outcome else {
        panic!("expected DocumentGraph, got {:?}", resp.outcome)
    };
    let doc = import(&DocumentGraph::from_bytes(&dg.graph).unwrap(), codecs()).unwrap();
    (dg, doc)
}

fn glossary_hits(doc: &Document) -> Vec<(String, String)> {
    let (terms, text) = (doc.get::<GlossaryTerms>().expect("turbo:glossary-terms"), doc.text(ViewId::SOURCE));
    terms
        .spans
        .iter()
        .zip(&terms.entry)
        .map(|((_, sp), &ix)| {
            (terms.glossary.get(ix).id.to_owned(), text[sp.start as usize..sp.end as usize].to_owned())
        })
        .collect()
}

fn assert_layer_model(resp: &DocumentGraphResponse, layer: &str, want: &ModelRef) {
    let info = resp.layers.iter().find(|l| l.layer == layer).unwrap_or_else(|| panic!("missing layer {layer}"));
    assert_eq!(info.model.as_ref(), Some(want), "layer {layer} model mismatch");
}

#[tokio::test]
async fn stored_learned_artifacts_with_hash_rows_resolve_in_stopword_and_glossary_bindings() {
    let store_dir = dir("bind-hash-rows");
    let (server, mut ac, mut vc) = start_server(store_dir).await;

    // 1. Seeded learned artifact holding both `apple` and `#hashtag` + `#hash tag`.
    let seed = upload(&mut vc, "plain-word-list", "en", b"#hashtag\n#hash tag\n").await.unwrap();
    let hdr = LearnVocabularyHeader {
        language: "en".into(),
        min_term_frequency: 1,
        lowercase: true,
        include_ngrams: true,
        min_ngram_size: 2,
        max_ngram_size: 2,
        min_pmi: -100.0,
        dictionary_artifact_id: seed.artifact_id,
        ..Default::default()
    };
    let both = learn(&mut vc, hdr, &["apple apple", "apple"]).await.unwrap();
    let (_, raw_bytes, _) = download(&mut vc, &both.artifact_id).await.unwrap();
    let tsv = String::from_utf8(raw_bytes).unwrap();
    assert!(tsv.starts_with("# turbo-vocabulary 1\n# language=en\t"), "{tsv}");
    assert!(
        tsv.contains("\napple\tterm\t") && tsv.contains("\n#hashtag\tterm\t") && tsv.contains("\n#hash tag\tngram\t")
    );

    let both_ref = art_ref(&both.artifact_id, &both.sha256);
    let both_bind = VocabularyBinding { stopwords: Some(both_ref.clone()), glossary: Some(both_ref) };
    let both_model = ModelRef { id: both.artifact_id, revision: "turbo-vocabulary-1".into(), sha256: both.sha256 };

    let (p_resp, p_doc) = progressive(&mut ac, "", "#hashtag and apple", Some(both_bind.clone())).await;
    assert_eq!(glossary_hits(&p_doc), [("#hashtag".into(), "#hashtag".into()), ("apple".into(), "apple".into())]);
    assert_layer_model(&p_resp, "turbo:stopwords", &both_model);
    assert_layer_model(&p_resp, "turbo:keywords", &both_model);
    assert_layer_model(&p_resp, "turbo:glossary-terms", &both_model);

    let (s_resp, s_doc) = stream_graph(&mut ac, "base", "#hash tag and apple", Some(both_bind)).await;
    assert_eq!(glossary_hits(&s_doc), [("#hash tag".into(), "#hash tag".into()), ("apple".into(), "apple".into())]);
    assert_layer_model(&s_resp, "turbo:stopwords", &both_model);
    assert_layer_model(&s_resp, "turbo:glossary-terms", &both_model);

    // 2. Seeded learned artifact where `#hashtag` is the sole row after `#` metadata + header:
    // proves over gRPC that `stopwords` and `glossary` both keep `#hashtag` instead of dropping it.
    let only_seed = upload(&mut vc, "plain-word-list", "en", b"#hashtag\n").await.unwrap();
    let only_hdr = LearnVocabularyHeader {
        language: "en".into(),
        min_term_frequency: 2,
        lowercase: true,
        dictionary_artifact_id: only_seed.artifact_id,
        ..Default::default()
    };
    let only = learn(&mut vc, only_hdr, &["banana"]).await.unwrap();
    let only_ref = art_ref(&only.artifact_id, &only.sha256);
    let only_bind = VocabularyBinding { stopwords: Some(only_ref.clone()), glossary: Some(only_ref) };
    let only_model = ModelRef { id: only.artifact_id, revision: "turbo-vocabulary-1".into(), sha256: only.sha256 };

    ac.load_bundle(LoadBundleRequest {
        name: "hash-bound".into(),
        bundle: tiny_bundle_path().to_str().unwrap().into(),
        sessions: 1,
        device_name: Some(DeviceName { backend: DeviceBackend::Cpu as i32, ordinal: 0 }),
        vocabulary: Some(only_bind),
        ..Default::default()
    })
    .await
    .expect("LoadBundle accepts hash-only learned artifact for both stopwords and glossary");

    let (lp_resp, lp_doc) = progressive(&mut ac, "hash-bound", "#hashtag and banana", None).await;
    assert_eq!(glossary_hits(&lp_doc), [("#hashtag".into(), "#hashtag".into())]);
    assert_layer_model(&lp_resp, "turbo:stopwords", &only_model);
    assert_layer_model(&lp_resp, "turbo:glossary-terms", &only_model);

    let (ls_resp, ls_doc) = stream_graph(&mut ac, "hash-bound", "#hashtag and banana", None).await;
    assert_eq!(glossary_hits(&ls_doc), [("#hashtag".into(), "#hashtag".into())]);
    assert_layer_model(&ls_resp, "turbo:stopwords", &only_model);
    assert_layer_model(&ls_resp, "turbo:glossary-terms", &only_model);

    server.stop().await;
}
