//! Shared SKOS / Ossie schemes, server starter, and seeded `DocumentGraph`
//! helpers for `concepts_served` integration tests.

use std::path::{Path, PathBuf};

use tokio_stream::StreamExt as _;
use turbo_analysis::export::export;
use turbo_analysis::{Document, Ix, IxRange, Key, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{Entities, Pii, PiiEvidence, PiiKind, PiiMention, PosTags, Sentences, Tokens};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::disclosure::PiiOutputPolicy;
use turbo_kserve::results::document::codecs;
use turbo_kserve::{Serve, Server};

pub(super) const ENERGY_SCHEME_TTL: &str = r#"
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix oeo: <https://purl.org/open-energy/skos#> .

oeo:Scheme a skos:ConceptScheme ; skos:prefLabel "Open Energy Scheme"@en .

oeo:PvModule a skos:Concept ;
    skos:prefLabel "Photovoltaic module"@en ;
    skos:altLabel "Solar panel"@en ;
    skos:definition "Framed assembly of solar cells generating electric power."@en .

oeo:BatteryStorage a skos:Concept ;
    skos:prefLabel "Battery energy storage"@en ;
    skos:altLabel "BESS"@en ;
    skos:definition "Stationary rechargeable lithium battery bank for grid balancing."@en .

oeo:WindTurbine a skos:Concept ;
    skos:prefLabel "Wind turbine"@en ;
    skos:altLabel "WTG"@en ;
    skos:definition "Rotary aerodynamic generator extracting kinetic energy from wind."@en .
"#;

pub(super) const NET_OSSIE_YAML: &str = r#"
name: NetOntology
iri: https://vocab.example.org/net#Scheme
language: en
prefixes:
  ex: https://vocab.example.org/net#
ontology:
  - name: Transport Layer Security
    iri: ex:Tls
    aliases: [TLS]
    description: Cryptographic transport protocol securing telemetry streams.
"#;

pub(super) fn test_embed_bundle() -> PathBuf {
    let path = match std::env::var("TURBO_TEST_BUNDLE") {
        Ok(p) if !p.trim().is_empty() => PathBuf::from(p),
        _ => Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-bert-bundle"),
    };
    turbo_pins::require(path)
}

pub(super) fn required_backend() -> Option<DeviceBackend> {
    let set = |v: &str| std::env::var(v).is_ok_and(|s| !s.is_empty() && s != "0");
    [
        ("TURBO_TEST_REQUIRE_CUDA", DeviceBackend::Cuda),
        ("TURBO_TEST_REQUIRE_LEVELZERO", DeviceBackend::Levelzero),
        ("TURBO_TEST_REQUIRE_METAL", DeviceBackend::Metal),
    ]
    .into_iter()
    .find(|(v, _)| set(v))
    .map(|(_, b)| b)
}

pub(super) fn requested_device_name() -> Option<DeviceName> {
    match std::env::var("TURBO_TEST_DEVICE").as_deref() {
        Err(_) | Ok("cpu") => {
            if let Some(req) = required_backend() {
                panic!("{req:?} is required but TURBO_TEST_DEVICE names no accelerator");
            }
            Some(DeviceName { backend: DeviceBackend::Cpu as i32, ordinal: 0 })
        }
        Ok("cuda") => Some(DeviceName { backend: DeviceBackend::Cuda as i32, ordinal: 0 }),
        Ok("levelzero") => Some(DeviceName { backend: DeviceBackend::Levelzero as i32, ordinal: 0 }),
        Ok("metal") => Some(DeviceName { backend: DeviceBackend::Metal as i32, ordinal: 0 }),
        Ok(_) => None,
    }
}

pub(super) async fn start_server(
    admin: bool,
    pii_output: PiiOutputPolicy,
) -> (Server, AnalysisServiceClient<tonic::transport::Channel>) {
    let startup_models = if admin {
        Vec::new()
    } else {
        let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-bert-bundle");
        vec![ModelConfig {
            bundle: tiny.to_string_lossy().into_owned(),
            name: Some("tiny".into()),
            device: Device::Position(0),
            precision: 0,
            max_batch: 0,
            max_seq: 0,
            sessions: 1,
        }]
    };
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        startup_models,
        MAX,
        Serve { admin, pii_output, ..Serve::default() },
    )
    .await
    .unwrap();
    let client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);
    (server, client)
}

pub(super) async fn run_complete(
    client: &mut AnalysisServiceClient<tonic::transport::Channel>,
    req: AnalyzePipelineRequest,
) -> DocumentGraphResponse {
    let mut stream = client.analyze_document_progressive(req).await.unwrap().into_inner();
    let mut complete = None;
    while let Some(ev) = stream.next().await {
        match ev.unwrap().event {
            Some(Event::StepFailed(f)) => panic!("unexpected step failure: {f:?}"),
            Some(Event::Complete(done)) => complete = Some(done),
            _ => {}
        }
    }
    complete.expect("complete event")
}

pub(super) fn build_seeded_graph(with_pii: bool) -> (Document, Vec<u8>) {
    let text = if with_pii {
        "Zoë 🔋 notes Solar panel and sunlight silicon electricity generator power Wind turbine in the TLS. Contact alice@example.com."
    } else {
        "Zoë 🔋 notes Solar panel and sunlight silicon electricity generator power Wind turbine in the TLS."
    };
    let mut doc = Document::new(text);

    let first_end = text.find('.').unwrap() as u32 + 1;
    let mut sent_spans = Spans::<Sentences>::new(ViewId::SOURCE);
    sent_spans.push(Span::new(0, first_end));
    if with_pii {
        sent_spans.push(Span::new(first_end + 1, text.len() as u32));
    }
    doc.add(&Key::DEFAULT, Sentences { spans: sent_spans }, Provenance::by("test:sentences")).unwrap();

    let mut tok_ranges = Vec::new();
    let mut tok_sents = Vec::new();
    let mut at = None;
    for (i, ch) in text.char_indices() {
        if !ch.is_whitespace() && ch != '.' {
            at.get_or_insert(i);
        } else if let Some(s) = at.take() {
            let sp = Span::new(s as u32, i as u32);
            tok_sents.push(Ix::new(u32::from(sp.start >= first_end)));
            tok_ranges.push(sp);
        }
    }
    if let Some(s) = at {
        let sp = Span::new(s as u32, text.len() as u32);
        tok_sents.push(Ix::new(u32::from(sp.start >= first_end)));
        tok_ranges.push(sp);
    }

    let upos = TagSet::new("upos", &["NOUN", "VERB", "ADP", "CCONJ", "SYM"]);
    let mut tok_spans = Spans::<Tokens>::new(ViewId::SOURCE);
    let mut tags = Vec::with_capacity(tok_ranges.len());
    for &sp in &tok_ranges {
        tok_spans.push(sp);
        let surf = &text[sp.range()];
        let tag_label = match surf {
            "Wind" | "turbine" => "NOUN",
            "notes" | "power" | "Contact" => "VERB",
            "and" => "CCONJ",
            "over" => "ADP",
            _ => "SYM",
        };
        tags.push(upos.tag(tag_label).unwrap());
    }
    doc.add(&Key::DEFAULT, Tokens { spans: tok_spans, sentence: Some(tok_sents) }, Provenance::by("test:tokens"))
        .unwrap();
    doc.add(&Key::DEFAULT, PosTags { tagset: upos, tags, prob: None }, Provenance::by("test:pos")).unwrap();

    let find_tok_range = |needle: &str| {
        let start = text.find(needle).unwrap() as u32;
        let end = start + needle.len() as u32;
        let first = tok_ranges.iter().position(|t| t.end > start && t.start < end).unwrap() as u32;
        let last = tok_ranges.iter().rposition(|t| t.end > start && t.start < end).unwrap() as u32;
        (Span::new(start, end), IxRange::new(first, last + 1))
    };
    let (sp_span, sp_toks) = find_tok_range("Solar panel");
    let (dense_span, dense_toks) = find_tok_range("sunlight silicon electricity generator");
    let ent_kinds = TagSet::new("ner", &["CONCEPT"]);
    let ctag = ent_kinds.tag("CONCEPT").unwrap();
    let mut ent_spans = Spans::<Entities>::new(ViewId::SOURCE);
    ent_spans.push(sp_span);
    ent_spans.push(dense_span);
    doc.add(
        &Key::DEFAULT,
        Entities {
            spans: ent_spans,
            tokens: vec![sp_toks, dense_toks],
            kind: vec![ctag, ctag],
            kinds: ent_kinds,
            score: vec![0.95, 0.90],
        },
        Provenance::by("test:entities"),
    )
    .unwrap();

    if with_pii {
        let email_start = text.find("alice@example.com").unwrap() as u32;
        let mut pii = Pii::new(ViewId::SOURCE);
        let det = pii.detector("test", "1").unwrap();
        pii.push(PiiMention {
            span: Span::new(email_start, email_start + 17),
            kind: PiiKind::Email,
            detector: det,
            evidence: &[PiiEvidence::Shape],
            score: None,
            normalized: "alice@example.com",
        });
        doc.add(&Key::DEFAULT, pii, Provenance::by("test:pii")).unwrap();
    }

    let bytes = export(&doc, codecs()).unwrap().to_bytes().unwrap();
    (doc, bytes)
}
