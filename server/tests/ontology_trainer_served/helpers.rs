//! Fixture builders and device helpers for `ontology_trainer_served`.

use std::path::{Path, PathBuf};

use tokio_stream::StreamExt as _;
use turbo_analysis::export::export;
use turbo_analysis::{Document, Ix, IxRange, Key, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{Entities, Pii, PiiEvidence, PiiKind, PiiMention, PosTags, Sentences, Tokens};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::{AnalyzePipelineRequest, DeviceBackend, DeviceName, DocumentGraphResponse};
use turbo_kserve::results::document::codecs;

pub const SEED_ENERGY_TTL: &str = r#"
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix oeo: <https://purl.org/open-energy/skos#> .

oeo:Scheme a skos:ConceptScheme ; skos:prefLabel "Open Energy Scheme"@en .

oeo:SolarInverter a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:prefLabel "Solar inverter"@en ;
    skos:definition "Power electronic converter turning DC solar output into AC grid power."@en .

oeo:BatteryStorage a skos:Concept ;
    skos:inScheme oeo:Scheme ;
    skos:prefLabel "Battery energy storage"@en ;
    skos:definition "Stationary rechargeable electrochemical battery bank for grid balancing."@en .
"#;

pub fn test_embed_bundle() -> PathBuf {
    let path = match std::env::var("TURBO_TEST_BUNDLE") {
        Ok(p) if !p.trim().is_empty() => PathBuf::from(p),
        _ => Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-nomic-bundle"),
    };
    turbo_pins::require(path)
}

pub fn required_backend() -> Option<DeviceBackend> {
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

pub fn requested_device_name() -> Option<DeviceName> {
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

pub async fn run_progressive(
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

pub fn build_ingested_graph(
    text: &str,
    entities: &[(&str, &str)],
    city_pii: Option<&str>,
    email_pii: Option<&str>,
) -> Vec<u8> {
    let mut doc = Document::new(text);

    let mut sent_spans = Spans::<Sentences>::new(ViewId::SOURCE);
    let mut sent_vec = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if ch == '.' && (idx + 1 == text.len() || text[idx + 1..].starts_with(' ')) {
            let end = idx + 1;
            let sp = Span::new(start as u32, end as u32);
            sent_spans.push(sp);
            sent_vec.push(sp);
            start = end;
            while start < text.len() && text.as_bytes()[start] == b' ' {
                start += 1;
            }
        }
    }
    if start < text.len() {
        let sp = Span::new(start as u32, text.len() as u32);
        sent_spans.push(sp);
        sent_vec.push(sp);
    }
    doc.add(&Key::DEFAULT, Sentences { spans: sent_spans }, Provenance::by("test:sentences")).unwrap();

    let mut tok_ranges = Vec::new();
    let mut tok_sents = Vec::new();
    let mut at = None;
    for (i, ch) in text.char_indices() {
        if ch.is_alphanumeric()
            || matches!(ch, '@' | '-')
            || (ch == '.' && at.is_some() && text[i + 1..].starts_with(|c: char| c.is_alphanumeric()))
        {
            at.get_or_insert(i);
        } else if let Some(s) = at.take() {
            let sp = Span::new(s as u32, i as u32);
            let s_ix = sent_vec.partition_point(|sent| sent.end <= sp.start).min(sent_vec.len() - 1);
            tok_ranges.push(sp);
            tok_sents.push(Ix::new(s_ix as u32));
        }
    }
    if let Some(s) = at {
        let sp = Span::new(s as u32, text.len() as u32);
        let s_ix = sent_vec.partition_point(|sent| sent.end <= sp.start).min(sent_vec.len() - 1);
        tok_ranges.push(sp);
        tok_sents.push(Ix::new(s_ix as u32));
    }

    let upos = TagSet::new("upos", &["NOUN", "ADJ", "VERB", "ADP", "DET"]);
    let mut tok_spans = Spans::<Tokens>::new(ViewId::SOURCE);
    let mut tags = Vec::with_capacity(tok_ranges.len());
    for &sp in &tok_ranges {
        tok_spans.push(sp);
        let w = text[sp.range()].to_ascii_lowercase();
        let t = match w.as_str() {
            "a" | "an" | "the" | "each" => "DET",
            "in" | "near" | "for" | "into" => "ADP",
            "converts" | "stabilizes" | "contact" | "email" => "VERB",
            "string" | "microgrid" => "ADJ",
            _ => "NOUN",
        };
        tags.push(upos.tag(t).unwrap());
    }
    doc.add(&Key::DEFAULT, Tokens { spans: tok_spans, sentence: Some(tok_sents) }, Provenance::by("test:tokens"))
        .unwrap();
    doc.add(&Key::DEFAULT, PosTags { tagset: upos, tags, prob: None }, Provenance::by("test:pos")).unwrap();

    if !entities.is_empty() {
        let mut knames: Vec<&str> = entities.iter().map(|&(_, k)| k).collect();
        knames.sort_unstable();
        knames.dedup();
        let kinds = TagSet::new("ner", &knames);
        let mut erows = Vec::new();
        for &(surf, k) in entities {
            let pos = text.find(surf).unwrap() as u32;
            let sp = Span::new(pos, pos + surf.len() as u32);
            let lo = tok_ranges.iter().position(|t| t.end > sp.start && t.start < sp.end).unwrap() as u32;
            let hi = tok_ranges.iter().rposition(|t| t.end > sp.start && t.start < sp.end).unwrap() as u32 + 1;
            erows.push((sp, IxRange::new(lo, hi), kinds.tag(k).unwrap()));
        }
        erows.sort_by_key(|r| (r.0.start, r.0.end));
        let mut esp = Spans::<Entities>::new(ViewId::SOURCE);
        let mut et = Vec::new();
        let mut ek = Vec::new();
        let mut esc = Vec::new();
        for (sp, tr, kt) in erows {
            esp.push(sp);
            et.push(tr);
            ek.push(kt);
            esc.push(0.94);
        }
        doc.add(
            &Key::DEFAULT,
            Entities { spans: esp, tokens: et, kind: ek, kinds, score: esc },
            Provenance::by("test:entities"),
        )
        .unwrap();
    }

    if city_pii.is_some() || email_pii.is_some() {
        let mut pii = Pii::new(ViewId::SOURCE);
        let det = pii.detector("test", "1").unwrap();
        let mut items: Vec<(Span, PiiKind, &str)> = Vec::new();
        if let Some(c) = city_pii {
            let p = text.find(c).unwrap() as u32;
            items.push((Span::new(p, p + c.len() as u32), PiiKind::City, c));
        }
        if let Some(em) = email_pii {
            let p = text.find(em).unwrap() as u32;
            items.push((Span::new(p, p + em.len() as u32), PiiKind::Email, em));
        }
        items.sort_by(|a, b| {
            turbo_analysis_layers::mention_order(a.0.start, a.0.end, a.1)
                .cmp(&turbo_analysis_layers::mention_order(b.0.start, b.0.end, b.1))
        });
        let ev = [PiiEvidence::Shape];
        for (sp, kind, norm) in items {
            pii.push(PiiMention { span: sp, kind, detector: det, evidence: &ev, score: None, normalized: norm });
        }
        doc.add(&Key::DEFAULT, pii, Provenance::by("test:pii")).unwrap();
    }

    export(&doc, codecs()).unwrap().to_bytes().unwrap()
}
