//! Fixture builders and device helpers for `ontology_trainer_served`.

use std::path::{Path, PathBuf};

use tokio::sync::Mutex;
use tokio_stream::StreamExt as _;

/// Serializes served tests within this binary so 6 concurrent full-size GPU
/// embedding sessions do not exhaust VRAM when `TURBO_TEST_BUNDLE` is set.
pub static SERVED_GPU_LOCK: Mutex<()> = Mutex::const_new(());
use turbo_analysis::export::export;
use turbo_analysis::{
    Document, Edge, Edges, Ix, IxRange, Key, Provenance, Span, Spans, TagSet, View, ViewBuilder, ViewId,
};
use turbo_analysis_layers::{
    Dependencies, Entities, Lemmas, Pii, PiiEvidence, PiiKind, PiiMention, PosTags, Sentences, Strs, Tokens,
};
use turbo_entity_linker::layer::{LinkedEntities, NilReason};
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

/// Builds a `DocumentGraph` whose native annotations live on `ViewId::SOURCE` (view 0)
/// starting with a `"[DELETED] "` prefix (`0..10`) carrying Token `0` and Entity `0`,
/// plus a derived child view `"trimmed"` (view 1) that deletes bytes `0..10`.
///
/// Projecting onto view 1 (`SinkTyped { view: 1, .. }`) turns Token `0` and Entity `0`
/// into `SpanOutcome::Deleted` empty spans (`0..0`), testing positional alignment across
/// `PosTags`, `Lemmas`, `Dependencies` (`cop` + `compound`), `LinkedEntities`, `Edges`,
/// and padded determiner spans (`"  the   microgrid controller(s) "`).
pub fn build_deleted_prefix_view_graph(plural: bool) -> (String, Vec<u8>) {
    let prefix = "[DELETED] ";
    let noun = if plural { "controllers" } else { "controller" };
    let cop = if plural { "are" } else { "is" };
    let child_body = format!("  the   microgrid {noun}  {cop} a solar inverter near battery bank and grid alias.");
    let full_text = format!("{prefix}{child_body}");
    let mut doc = Document::new(full_text.as_str());

    let v0 = doc.require(&Key::<View>::DEFAULT).unwrap().clone();
    let mut vb = ViewBuilder::new(v0.text());
    vb.replace(prefix.len(), "");
    let (child_text, align) = vb.finish();
    assert_eq!(child_text, child_body);
    doc.add(
        &Key::<View>::named("trimmed"),
        View::derived(&v0, child_text.clone(), align),
        Provenance {
            annotator: "test:trimmed-view",
            version: "1",
            config: 0,
            model: None,
            execution: None,
            reads: vec![Key::<View>::DEFAULT.id()],
            on: Vec::new(),
        },
    )
    .unwrap();

    let mut sent_spans = Spans::<Sentences>::new(ViewId::SOURCE);
    sent_spans.push(Span::new(0, full_text.len() as u32));
    doc.add(&Key::DEFAULT, Sentences { spans: sent_spans }, Provenance::by("test:sentences")).unwrap();

    let words_spec: &[(&str, &str, &str, Option<usize>, &str)] = &[
        ("[DELETED]", "NOUN", "deleted", Some(7), "dep"), // token 0 -> deleted in view 1
        ("the", "DET", "the", Some(3), "det"),            // token 1
        ("microgrid", "NOUN", "microgrid", Some(3), "compound"), // token 2
        (noun, if plural { "NNS" } else { "NOUN" }, "controller", Some(7), "nsubj"), // token 3
        (cop, "AUX", "be", Some(7), "cop"),               // token 4
        ("a", "DET", "a", Some(7), "det"),                // token 5
        ("solar", "ADJ", "solar", Some(7), "amod"),       // token 6
        ("inverter", "NOUN", "inverter", None, "root"),   // token 7
        ("near", "ADP", "near", Some(10), "case"),        // token 8
        ("battery", "NOUN", "battery", Some(10), "compound"), // token 9
        ("bank", "NOUN", "bank", Some(7), "nmod"),        // token 10
        ("and", "CCONJ", "and", Some(13), "cc"),          // token 11
        ("grid", "NOUN", "grid", Some(13), "compound"),   // token 12
        ("alias", "NOUN", "alias", Some(10), "conj"),     // token 13
    ];

    let upos = TagSet::new("upos", &["NOUN", "NNS", "ADJ", "AUX", "ADP", "DET", "CCONJ"]);
    let rels =
        TagSet::new("ud", &["root", "det", "compound", "nsubj", "cop", "amod", "case", "nmod", "cc", "conj", "dep"]);
    let mut tok_spans = Spans::<Tokens>::new(ViewId::SOURCE);
    let mut tok_sents = Vec::with_capacity(words_spec.len());
    let mut pos_tags = Vec::with_capacity(words_spec.len());
    let mut lemma_strs = Strs::default();
    let mut dep_heads = Vec::with_capacity(words_spec.len());
    let mut dep_rels = Vec::with_capacity(words_spec.len());

    let mut search_from = 0usize;
    for &(surf, ptag, lem, head, rel) in words_spec {
        let rel_off = full_text[search_from..].find(surf).expect("token in full_text");
        let s = search_from + rel_off;
        let e = s + surf.len();
        search_from = e;
        tok_spans.push(Span::new(s as u32, e as u32));
        tok_sents.push(Ix::new(0));
        pos_tags.push(upos.tag(ptag).unwrap());
        lemma_strs.push(lem);
        dep_heads.push(head.map(|h| Ix::new(h as u32)));
        dep_rels.push(rels.tag(rel).unwrap());
    }
    let tok_key_id = Key::<Tokens>::DEFAULT.id();
    doc.add(&Key::DEFAULT, Tokens { spans: tok_spans, sentence: Some(tok_sents) }, Provenance::by("test:tokens"))
        .unwrap();
    let tok_prov = |name: &'static str| Provenance {
        annotator: name,
        version: "1",
        config: 0,
        model: None,
        execution: None,
        reads: vec![tok_key_id],
        on: vec![tok_key_id],
    };
    doc.add(&Key::DEFAULT, PosTags { tagset: upos, tags: pos_tags, prob: None }, tok_prov("test:pos")).unwrap();
    doc.add(&Key::DEFAULT, Lemmas { lemma: lemma_strs }, tok_prov("test:lemmas")).unwrap();
    doc.add(
        &Key::DEFAULT,
        Dependencies::<Tokens> { head: dep_heads, relation: dep_rels, relations: rels },
        tok_prov("test:deps"),
    )
    .unwrap();

    // Entities on ViewId::SOURCE: Entity 0 is deleted on view 1; Entity 1 has leading/multiple whitespace + determiner!
    let padded_mc = format!("  the   microgrid {noun} ");
    let mc_start = full_text.find(&padded_mc).unwrap() as u32;
    let bb_start = full_text.find("battery bank").unwrap() as u32;
    let ga_start = full_text.find("grid alias").unwrap() as u32;
    let kinds = TagSet::new("ner", &["NOISE", "INVERTER", "STORAGE"]);
    let mut esp = Spans::<Entities>::new(ViewId::SOURCE);
    esp.push(Span::new(0, 9)); // Entity 0: "[DELETED]" -> deleted on view 1
    esp.push(Span::new(mc_start, mc_start + padded_mc.len() as u32)); // Entity 1: padded determiner span
    esp.push(Span::new(bb_start, bb_start + "battery bank".len() as u32)); // Entity 2: "battery bank"
    esp.push(Span::new(ga_start, ga_start + "grid alias".len() as u32)); // Entity 3: "grid alias"
    let et = vec![IxRange::new(0, 1), IxRange::new(1, 4), IxRange::new(9, 11), IxRange::new(12, 14)];
    let ek = vec![
        kinds.tag("NOISE").unwrap(),
        kinds.tag("INVERTER").unwrap(),
        kinds.tag("STORAGE").unwrap(),
        kinds.tag("STORAGE").unwrap(),
    ];
    doc.add(
        &Key::DEFAULT,
        Entities { spans: esp, tokens: et, kind: ek, kinds, score: vec![0.5, 0.95, 0.95, 0.95] },
        Provenance::by("test:entities"),
    )
    .unwrap();

    // LinkedEntities aligned 1-to-1 with Entities: row 2 ("battery bank") links to seed BatteryStorage; row 3 ("grid alias") is NIL.
    let ent_key_id = Key::<Entities>::DEFAULT.id();
    let linked = LinkedEntities {
        kb_id: vec![None, None, Some("https://purl.org/open-energy/skos#BatteryStorage".into()), None],
        provider_id: vec!["energy-seed".into(); 4],
        canonical_name: vec![String::new(), String::new(), "Battery energy storage".into(), String::new()],
        matched_alias: vec![String::new(), String::new(), "battery bank".into(), String::new()],
        score: vec![0.0, 0.0, 0.96, 0.0],
        nil_reason: vec![
            Some(NilReason::BelowThreshold),
            Some(NilReason::BelowThreshold),
            None,
            Some(NilReason::BelowThreshold),
        ],
        nil_cluster: vec![Some(0), Some(1), None, Some(2)],
        candidates: vec![Vec::new(); 4],
    };
    doc.add(
        &Key::DEFAULT,
        linked,
        Provenance {
            annotator: "test:linked-entities",
            version: "1",
            config: 0,
            model: None,
            execution: None,
            reads: vec![ent_key_id],
            on: vec![ent_key_id],
        },
    )
    .unwrap();

    // Edge from Entity 1 ("microgrid controller") -> Entity 2 ("battery bank").
    let edge_kinds = TagSet::new("rel", &["stabilizes"]);
    let edges = Edges::<Entities, Entities>::new(
        edge_kinds.clone(),
        [Edge::new(Ix::new(1), Ix::new(2), edge_kinds.tag("stabilizes").unwrap(), 0.91)],
    );
    doc.add(
        &Key::DEFAULT,
        edges,
        Provenance {
            annotator: "test:entity-edges",
            version: "1",
            config: 0,
            model: None,
            execution: None,
            reads: vec![ent_key_id],
            on: vec![ent_key_id],
        },
    )
    .unwrap();

    (child_text, export(&doc, codecs()).unwrap().to_bytes().unwrap())
}
