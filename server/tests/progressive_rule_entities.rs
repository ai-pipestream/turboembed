//! Server integration tests for `"turbo-namefind:rule-entities"` (`"date"`,
//! `"time"`, `"money"`, `"percent"`) and multi-producer `ConsensusEntityMerger`
//! (`PriorityFallback`) in `AnalyzeDocumentProgressive`.

#![cfg(feature = "full")]

#[path = "progressive_heads/bundle.rs"]
mod bundle;
mod common;
#[path = "gliner_progressive/fixture.rs"]
mod gliner_fixture;
#[path = "progressive_rule_entities/support.rs"]
mod support;
#[path = "progressive_rule_entities/times_split.rs"]
mod times_split;

use serde_json::json;
use support::*;
use tonic::Code;
use turbo_analysis::export::export;
use turbo_analysis::{Annotator, Document, Evidence, Ix, Key, Provenance, ViewId};
use turbo_analysis_layers::{Entities, Money, Quantities, Temporals, Times, Tokens};
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::progressive::PLACES;
use turbo_kserve::proto::result::typed_annotation::Value as TypedValue;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;
use turbo_namefind::{DATE_ENTITY, MONEY_ENTITY, PERCENT_ENTITY, RuleEntitiesAnnotator, TIME_ENTITY};
use turbo_tokenize::uax29::UntypedWordTokenizer;

include!("../../analysis/query/tests/support/rule_entities_corpus.rs");

const RULE_ENTITIES_STEP: &str = RuleEntitiesAnnotator::ID;
const RULE_MONEY_INSTANCE: &str = "rule-money";
const RULE_PERCENT_INSTANCE: &str = "rule-percent";
const RULE_TEMPORAL_INSTANCE: &str = "rule-temporal";
const RULE_TIMES_INSTANCE: &str = "rule-times";
const GLINER_ENTITIES_INSTANCE: &str = "gliner";
const TAGGER_ENTITIES_INSTANCE: &str = "tagger";

const MULTISCRIPT_TEXT: &str = "Zo\u{eb} \u{1f680} Caf\u{e9} \u{6771}\u{4eac}: On March 15, 2026 at 3:30 PM, \
    desk settled \u{20ac}1,250.50, \u{a3}75.50, and $42.50 after a 12.5% fee and 4 percent rebate over 80 kg for 2 hours.";

#[tokio::test]
async fn standalone_rule_entities_extracts_four_types_across_all_offset_modes() {
    let (server, mut client) = serve_with(Vec::new()).await;
    let steps = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", RULE_ENTITIES_STEP];

    for mode in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
        let mut req = pipeline_req("standalone-multiscript", MULTISCRIPT_TEXT, &steps);
        req.typed_result = Some(TypedResultOptions { view: 0, offsets: mode as i32, chunk_text: false });
        let (done_steps, complete) = run_progressive(&mut client, req).await;
        assert!(done_steps.iter().any(|s| s == RULE_ENTITIES_STEP), "{done_steps:?}");

        let doc = import_doc(&complete.graph);
        let entities = doc.get::<Entities>().expect("default turbo:entities");
        assert_eq!(entities.spans.view(), ViewId::SOURCE);
        assert_eq!(
            doc.provenance(Key::<Entities>::DEFAULT.id()).unwrap().annotator,
            RULE_ENTITIES_STEP,
            "standalone run writes default turbo:entities directly"
        );
        assert!(doc.get::<Money>().is_some() && doc.get::<Quantities>().is_some());
        assert!(doc.get::<Temporals>().is_some() && doc.get::<Times>().is_some());

        let expected = [
            ("March 15, 2026", DATE_ENTITY, 0.0),
            ("3:30 PM", TIME_ENTITY, 0.0),
            ("\u{20ac}1,250.50", MONEY_ENTITY, 0.0),
            ("\u{a3}75.50", MONEY_ENTITY, 0.0),
            ("$42.50", MONEY_ENTITY, 0.0),
            ("12.5%", PERCENT_ENTITY, 0.0),
            ("4 percent", PERCENT_ENTITY, 0.0),
        ];
        assert_eq!(entity_rows(MULTISCRIPT_TEXT, entities), expected);

        let expected_bytes: Vec<(u32, u32, &str)> = (0..entities.spans.len())
            .map(|i| {
                let sp = entities.spans.get(Ix::new(i as u32));
                (sp.start, sp.end, entities.kinds.label(entities.kind[i]))
            })
            .collect();
        // Ensure astral emoji and multi-byte prefixes make UTF-8, UTF-16, and code-point offsets distinct.
        let (u8_s, _) =
            expected_span_in_mode(MULTISCRIPT_TEXT, expected_bytes[0].0, expected_bytes[0].1, OffsetMode::Utf8);
        let (u16_s, _) =
            expected_span_in_mode(MULTISCRIPT_TEXT, expected_bytes[0].0, expected_bytes[0].1, OffsetMode::Utf16);
        let (cp_s, _) =
            expected_span_in_mode(MULTISCRIPT_TEXT, expected_bytes[0].0, expected_bytes[0].1, OffsetMode::CodePoint);
        assert!(u8_s > u16_s && u16_s > cp_s, "expected distinct offsets: utf8={u8_s}, utf16={u16_s}, cp={cp_s}");

        let inline_typed = complete.typed.as_ref().expect("inline TypedDocumentResult");
        let rt_inline = client.round_trip_typed_document(inline_typed.clone()).await.unwrap().into_inner();
        assert_eq!(&rt_inline, inline_typed);

        if mode == OffsetMode::Utf8 {
            verify_all_graph_rpcs(
                &mut client,
                "standalone-multiscript",
                MULTISCRIPT_TEXT,
                &complete.graph,
                &expected_bytes,
            )
            .await;
        }
    }

    // Verify all 32 gold mentions across the 4 reviewed gold documents over gRPC.
    for (idx, gold) in GOLD_CORPUS.iter().enumerate() {
        let req = pipeline_req(&format!("gold-{idx}"), gold.text, &steps);
        let (_, complete) = run_progressive(&mut client, req).await;
        let doc = import_doc(&complete.graph);
        let entities = doc.get::<Entities>().unwrap();
        let got: Vec<(&str, &str)> =
            entity_rows(gold.text, entities).into_iter().map(|(slice, kind, _)| (slice, kind)).collect();
        assert_eq!(got, gold.expected, "gold corpus mismatch on doc {idx}");
    }

    server.stop().await;
}

#[tokio::test]
async fn normalizer_chains_with_case_fold_and_geo_names_merge_with_exact_source_offsets() {
    let (server, mut client) = serve_with(Vec::new()).await;
    // Decomposed São Paulo, zero-width space inside Zürich and 3:30 PM, case-sensitive EUR 250,
    // astral emoji, and "May 2026" / "May 15, 2026" month mentions alongside cased place names.
    let dirty = "Zo\u{eb} \u{1f680} flew from S\u{61}\u{303}o Paulo to Z\u{fc}\u{200b}rich and Paris: \
                 On May 15, 2026 at 3:\u{200b}30 PM and in May 2026 desk paid EUR 250 and $42.50 (up 12.5%).";

    for norms in [
        &["turbo:normalize", "turbo:normalize:case-fold"][..],
        &["turbo:normalize:case-fold", "turbo:normalize"][..],
        &[
            "turbo:normalize:invisible",
            "turbo:normalize:case-fold",
            "turbo:normalize:nfkc",
            "turbo:normalize:whitespace",
        ][..],
    ] {
        let mut steps: Vec<&str> = norms.to_vec();
        steps.extend(["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", RULE_ENTITIES_STEP, "turbo-geo:names"]);
        let (_, complete) = run_progressive(&mut client, pipeline_req("norm-casefold-geo", dirty, &steps)).await;
        let doc = import_doc(&complete.graph);

        let merged = doc.get_key(&Key::<Entities>::DEFAULT).expect("merged turbo:entities");
        assert_eq!(merged.spans.view(), ViewId::SOURCE);
        assert_eq!(doc.provenance(Key::<Entities>::DEFAULT.id()).unwrap().annotator, "turbo-namefind:consensus");
        assert!(doc.get_key(&Key::<Entities>::named(PLACES)).is_some());
        assert!(doc.get_key(&Key::<Entities>::named(RULE_MONEY_INSTANCE)).is_some());
        assert!(doc.get_key(&Key::<Entities>::named(RULE_PERCENT_INSTANCE)).is_some());
        assert!(doc.get_key(&Key::<Entities>::named(RULE_TEMPORAL_INSTANCE)).is_some());
        assert!(doc.get_key(&Key::<Entities>::named(RULE_TIMES_INSTANCE)).is_some());

        let evidence = doc.get_key(&Key::<Evidence<Entities>>::DEFAULT).expect("consensus Evidence<Entities>");
        evidence.verify(&doc).unwrap();

        let rows = entity_rows(dirty, merged);
        let has = |slice: &str, kind: &str| rows.iter().any(|&(s, k, _)| s == slice && k == kind);
        for (place, kind) in
            [("S\u{61}\u{303}o Paulo", "location"), ("Z\u{fc}\u{200b}rich", "location"), ("Paris", "location")]
        {
            assert!(has(place, kind), "missing place {place:?} ({kind}) in {rows:?} for {norms:?}");
        }
        for (rule_slice, kind, expected_producer) in [
            ("May 15, 2026", DATE_ENTITY, "turbo-numeric:temporal"),
            ("3:\u{200b}30 PM", TIME_ENTITY, "turbo-grammar:times"),
            ("May 2026", DATE_ENTITY, "turbo-numeric:temporal"),
            ("EUR 250", MONEY_ENTITY, "turbo-numeric:money"),
            ("$42.50", MONEY_ENTITY, "turbo-numeric:money"),
            ("12.5%", PERCENT_ENTITY, "turbo-numeric:quantities"),
        ] {
            let pos = rows
                .iter()
                .position(|&(s, k, _)| s == rule_slice && k == kind)
                .unwrap_or_else(|| panic!("missing {rule_slice:?} ({kind}) in {rows:?} for {norms:?}"));
            assert_eq!(evidence.producer_of(pos).annotator, expected_producer);
        }

        let expected_bytes: Vec<(u32, u32, &str)> = (0..merged.spans.len())
            .map(|i| {
                let sp = merged.spans.get(Ix::new(i as u32));
                (sp.start, sp.end, merged.kinds.label(merged.kind[i]))
            })
            .collect();
        verify_all_graph_rpcs(&mut client, "norm-casefold-geo", dirty, &complete.graph, &expected_bytes).await;
    }

    server.stop().await;
}

#[tokio::test]
async fn consensus_merge_with_gliner_and_tagger_corroborates_rule_dates_and_keeps_disjoint_entities() {
    let head_bundle = bundle::bundle("rule-consensus-heads", |m| {
        let heads = m["heads"].as_array_mut().unwrap();
        // Force deterministic BIO NER predictions by giving non-O tags a positive bias on a plain linear head
        // alongside the span classifier head.
        heads[1] = json!({
            "name": "ner",
            "layer": "turboembed:entities",
            "kind": "HEAD_TOKEN_TAGGER",
            "labels": ["O", "B-person", "I-person", "B-date", "I-date"],
            "scheme": "SCHEME_BIO",
            "word_pooling": "WORD_POOLING_FIRST",
            "decode": "DECODE_ARGMAX",
            "artifact": "weights-f32",
            "tensor_prefix": "heads.ner"
        });
        heads.push(bundle::span_head());
    });
    let (server, mut client) = serve_with(vec![model_cfg(&head_bundle, "heads")]).await;
    client
        .load_bundle(LoadBundleRequest {
            name: "gliner".into(),
            bundle: gliner_fixture::package().to_string_lossy().into_owned(),
            sessions: 1,
            select_device: true,
            ..Default::default()
        })
        .await
        .unwrap();

    // 1. Live GLiNER corroboration on "date": threshold 0.0 with label ["date"] guarantees GLiNER predicts
    //    positive-confidence "date" spans (width <= 3 tokens) overlapping "May 15, 2026" (4 tokens) while also
    //    predicting disjoint fallback spans on "Ann met Paris.", proving rule boundary + rule provenance win while
    //    absorbing GLiNER's corroborating vote and model score. Short sentences fit the 32-token test fixture window.
    let gliner_text = "Ann met Paris. May 15, 2026 at 5pm. Paid $5, 2%.";
    let mut gliner_date_req = pipeline_req(
        "gliner-date-corroboration",
        gliner_text,
        &[
            "turbo-sentdetect:rules",
            "turbo-tokenize:uax29-untyped",
            "turbo:subwords",
            "turbo:gliner",
            "turbo-geo:names",
            RULE_ENTITIES_STEP,
        ],
    );
    gliner_date_req.model = "gliner".into();
    gliner_date_req.open_span =
        Some(OpenSpanSchema { labels: vec![DATE_ENTITY.into()], threshold: Some(0.0), ..Default::default() });
    let (_, gliner_complete) = run_progressive(&mut client, gliner_date_req).await;
    let gliner_doc = import_doc(&gliner_complete.graph);
    assert!(gliner_doc.get_key(&Key::<Entities>::named(GLINER_ENTITIES_INSTANCE)).is_some());
    assert!(gliner_doc.get_key(&Key::<Entities>::named(PLACES)).is_some());

    let merged = gliner_doc.get_key(&Key::<Entities>::DEFAULT).unwrap();
    let ev = gliner_doc.get_key(&Key::<Evidence<Entities>>::DEFAULT).unwrap();
    ev.verify(&gliner_doc).unwrap();
    let rows = entity_rows(gliner_text, merged);
    let date_idx = rows
        .iter()
        .position(|&(slice, kind, _)| slice == "May 15, 2026" && kind == DATE_ENTITY)
        .unwrap_or_else(|| panic!("expected exact rule 'May 15, 2026' boundary in {rows:?}"));
    assert_eq!(ev.producer_of(date_idx).annotator, "turbo-numeric:temporal");
    assert_eq!(ev.producer_of(date_idx).model, None);
    assert!(
        ev.support_of(date_idx).len() >= 2,
        "expected rule + GLiNER corroborating votes on 'May 15, 2026', got {:?}",
        ev.support_of(date_idx)
    );
    let corroborated_score = merged.score[date_idx];
    assert!(corroborated_score > 0.0, "expected positive GLiNER corroboration score, got {corroborated_score}");
    assert_eq!(ev.raw_of(date_idx), Some(corroborated_score));
    let places_layer = gliner_doc.get_key(&Key::<Entities>::named(PLACES)).unwrap();
    assert_eq!(entity_rows(gliner_text, places_layer), [("Paris", "location", 0.80)]);
    let gliner_bytes: Vec<(u32, u32, &str)> = (0..merged.spans.len())
        .map(|i| {
            let sp = merged.spans.get(Ix::new(i as u32));
            (sp.start, sp.end, merged.kinds.label(merged.kind[i]))
        })
        .collect();
    verify_all_graph_rpcs(&mut client, "gliner-date-corroboration", gliner_text, &gliner_complete.graph, &gliner_bytes)
        .await;

    // When GLiNER's threshold filters low-confidence spans (0.6 > ~0.493), places ("Paris") fills the gap.
    let mut gliner_fallback_req = pipeline_req(
        "gliner-geo-fallback",
        gliner_text,
        &[
            "turbo-sentdetect:rules",
            "turbo-tokenize:uax29-untyped",
            "turbo:subwords",
            "turbo:gliner",
            "turbo-geo:names",
            RULE_ENTITIES_STEP,
        ],
    );
    gliner_fallback_req.model = "gliner".into();
    gliner_fallback_req.open_span =
        Some(OpenSpanSchema { labels: vec![DATE_ENTITY.into()], threshold: Some(0.6), ..Default::default() });
    let (_, fb_complete) = run_progressive(&mut client, gliner_fallback_req).await;
    let fb_doc = import_doc(&fb_complete.graph);
    assert_eq!(
        entity_rows(gliner_text, fb_doc.get_key(&Key::<Entities>::DEFAULT).unwrap()),
        [
            ("Paris", "location", 0.80),
            ("May 15, 2026", DATE_ENTITY, 0.0),
            ("5pm", TIME_ENTITY, 0.0),
            ("$5", MONEY_ENTITY, 0.0),
            ("2%", PERCENT_ENTITY, 0.0),
        ]
    );

    // InspectDocumentGraph surfaces both the winning rule voter and the corroborating GLiNER voter with model_ref.
    let typed = client
        .inspect_document_graph(InspectDocumentGraphRequest {
            doc_id: "gliner-date-corroboration".into(),
            graph: gliner_complete.graph.to_vec(),
            view: 0,
            offsets: OffsetMode::Utf8 as i32,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let default_layer = typed.layers.iter().find(|l| l.id == "turbo:entities" && l.instance.is_empty()).unwrap();
    let date_ann = &default_layer.annotations[date_idx];
    assert_eq!(date_ann.probability, Some(corroborated_score));
    let Some(TypedValue::Entity(date_ent)) = &date_ann.value else {
        panic!("expected EntityAnnotation");
    };
    assert_eq!(date_ent.votes.len(), 1);
    assert_eq!(date_ent.votes[0].annotator, "turbo-numeric:temporal");
    assert_eq!(date_ent.votes[0].probability, Some(corroborated_score));
    assert!(
        date_ent.votes[0].spans[0].members.len() >= 2,
        "expected coalesced rule + GLiNER vote members: {:?}",
        date_ent.votes[0]
    );

    // 2. Live GLiNER with disjoint ["person", "org"] labels: disjoint learned spans on "Ann met Paris."
    //    pass through into default turbo:entities while overlapping cross-type predictions on rule spans are suppressed.
    let mut gliner_ner_req = pipeline_req(
        "gliner-disjoint-ner",
        gliner_text,
        &[
            "turbo-sentdetect:rules",
            "turbo-tokenize:uax29-untyped",
            "turbo:subwords",
            "turbo:gliner",
            RULE_ENTITIES_STEP,
        ],
    );
    gliner_ner_req.model = "gliner".into();
    gliner_ner_req.open_span = Some(OpenSpanSchema {
        labels: vec!["person".into(), "org".into()],
        threshold: Some(0.0),
        ..Default::default()
    });
    let (_, ner_complete) = run_progressive(&mut client, gliner_ner_req).await;
    let ner_doc = import_doc(&ner_complete.graph);
    let ner_merged = ner_doc.get_key(&Key::<Entities>::DEFAULT).unwrap();
    let ner_rows = entity_rows(gliner_text, ner_merged);
    assert!(
        ner_rows.iter().any(|&(_, kind, score)| matches!(kind, "person" | "org") && score > 0.0),
        "expected disjoint GLiNER person/org entities in {ner_rows:?}"
    );
    for (rule_slice, kind) in
        [("May 15, 2026", DATE_ENTITY), ("5pm", TIME_ENTITY), ("$5", MONEY_ENTITY), ("2%", PERCENT_ENTITY)]
    {
        assert!(ner_rows.iter().any(|&(s, k, _)| s == rule_slice && k == kind), "missing {rule_slice} in {ner_rows:?}");
    }
    let ner_bytes: Vec<(u32, u32, &str)> = (0..ner_merged.spans.len())
        .map(|i| {
            let sp = ner_merged.spans.get(Ix::new(i as u32));
            (sp.start, sp.end, ner_merged.kinds.label(ner_merged.kind[i]))
        })
        .collect();
    verify_all_graph_rpcs(&mut client, "gliner-disjoint-ner", gliner_text, &ner_complete.graph, &ner_bytes).await;

    // 3. Live bundle HeadStep::Entities ("turbo-tagger:entities") + HeadStep::Spans ("turbo-tagger:spans")
    //    + "turbo-geo:names" + "turbo-namefind:rule-entities".
    let text = "Ada Lovelace visited Paris on March 15, 2026 at 3:30 PM and paid $42.50 (up 12.5%).";
    let mut tagger_req = pipeline_req(
        "tagger-rule-consensus",
        text,
        &[
            "turbo-sentdetect:rules",
            "turbo-tokenize:uax29-untyped",
            "turbo-tagger:entities",
            "turbo-tagger:spans",
            "turbo-geo:names",
            RULE_ENTITIES_STEP,
        ],
    );
    tagger_req.model = "heads".into();
    let (_, tagger_complete) = run_progressive(&mut client, tagger_req).await;
    let tagger_doc = import_doc(&tagger_complete.graph);
    assert!(tagger_doc.get_key(&Key::<Entities>::named(TAGGER_ENTITIES_INSTANCE)).is_some());
    assert!(tagger_doc.get_key(&Key::<Entities>::named("spans")).is_some());
    assert!(tagger_doc.get_key(&Key::<Entities>::named(PLACES)).is_some());

    let tagger_merged = tagger_doc.get_key(&Key::<Entities>::DEFAULT).unwrap();
    let tagger_ev = tagger_doc.get_key(&Key::<Evidence<Entities>>::DEFAULT).unwrap();
    tagger_ev.verify(&tagger_doc).unwrap();
    let tagger_rows = entity_rows(text, tagger_merged);
    for (rule_slice, kind) in
        [("March 15, 2026", DATE_ENTITY), ("3:30 PM", TIME_ENTITY), ("$42.50", MONEY_ENTITY), ("12.5%", PERCENT_ENTITY)]
    {
        assert!(
            tagger_rows.iter().any(|&(s, k, _)| s == rule_slice && k == kind),
            "missing rule entity {rule_slice} in {tagger_rows:?}"
        );
    }
    let tagger_bytes: Vec<(u32, u32, &str)> = (0..tagger_merged.spans.len())
        .map(|i| {
            let sp = tagger_merged.spans.get(Ix::new(i as u32));
            (sp.start, sp.end, tagger_merged.kinds.label(tagger_merged.kind[i]))
        })
        .collect();
    verify_all_graph_rpcs(&mut client, "tagger-rule-consensus", text, &tagger_complete.graph, &tagger_bytes).await;

    server.stop().await;
}

#[tokio::test]
async fn refuses_missing_tokens_or_duplicate_step_and_coexists_with_explicit_rule_layers() {
    let (server, mut client) = serve_with(Vec::new()).await;

    // 1. Missing tokenizer step is refused with TURBO_E_INVALID_ARGUMENT naming turbo:tokens.
    for bad_steps in [&[RULE_ENTITIES_STEP][..], &["turbo-sentdetect:rules", RULE_ENTITIES_STEP][..]] {
        let err = client
            .analyze_document_progressive(pipeline_req("no-tokens", "Paid $42.50 on 2026-03-15.", bad_steps))
            .await
            .unwrap_err();
        assert_eq!(common::refusal(&err), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT));
        assert!(err.message().contains("turbo:tokens"), "unexpected message: {}", err.message());
    }

    // 2. Duplicate turbo-namefind:rule-entities step is refused with TURBO_E_INVALID_ARGUMENT.
    let dup_err = client
        .analyze_document_progressive(pipeline_req(
            "dup-rule-entities",
            "Paid $42.50.",
            &["turbo-tokenize:uax29-untyped", RULE_ENTITIES_STEP, RULE_ENTITIES_STEP],
        ))
        .await
        .unwrap_err();
    assert_eq!(common::refusal(&dup_err), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT));
    assert!(dup_err.message().contains("ambiguous output"), "unexpected message: {}", dup_err.message());

    // 3. Explicit numeric/temporal/times/document-date steps coexist cleanly without duplicate-writer collisions,
    //    regardless of whether they are listed before or after turbo-namefind:rule-entities.
    let text = "On March 15, 2026 at 3:30 PM, Acme paid $42.50 after a 12.5% rebate.";
    let expected = [
        ("March 15, 2026", DATE_ENTITY, 0.0),
        ("3:30 PM", TIME_ENTITY, 0.0),
        ("$42.50", MONEY_ENTITY, 0.0),
        ("12.5%", PERCENT_ENTITY, 0.0),
    ];
    for steps in [
        &[
            "turbo-tokenize:uax29-untyped",
            "turbo-numeric:money",
            "turbo-numeric:quantities",
            "turbo-numeric:temporal",
            "turbo-numeric:document-date",
            "turbo-grammar:times",
            RULE_ENTITIES_STEP,
        ][..],
        &[
            "turbo-tokenize:uax29-untyped",
            RULE_ENTITIES_STEP,
            "turbo:money",
            "turbo:quantities",
            "turbo:temporal",
            "turbo:times",
        ][..],
    ] {
        let (_, complete) = run_progressive(&mut client, pipeline_req("explicit-coexist", text, steps)).await;
        let doc = import_doc(&complete.graph);
        assert_eq!(entity_rows(text, doc.get::<Entities>().unwrap()), expected, "steps={steps:?}");
    }

    // 4. An initial_graph that already carries Tokens allows turbo-namefind:rule-entities without a tokenizer step,
    //    while an initial_graph that already carries default turbo:entities is refused cleanly as ambiguous output.
    let mut seeded = Document::new(text);
    let view = seeded.get::<turbo_analysis::View>().unwrap().clone();
    let (toks,) = turbo_analysis::Annotator::annotate(&UntypedWordTokenizer::default(), (&view, None)).unwrap();
    seeded.add(&Key::<Tokens>::DEFAULT, toks, Provenance::by("turbo-tokenize:uax29-untyped")).unwrap();
    let mut seeded_req = pipeline_req("initial-tokens", "", &[RULE_ENTITIES_STEP]);
    seeded_req.initial_graph = export(&seeded, codecs()).unwrap().to_bytes().unwrap();
    let (_, seeded_complete) = run_progressive(&mut client, seeded_req).await;
    let seeded_doc = import_doc(&seeded_complete.graph);
    assert_eq!(entity_rows(text, seeded_doc.get::<Entities>().unwrap()), expected);

    let mut clash_req = pipeline_req("initial-entities-clash", "", &[RULE_ENTITIES_STEP]);
    clash_req.initial_graph = seeded_complete.graph.to_vec();
    let clash_err = client.analyze_document_progressive(clash_req).await.unwrap_err();
    assert_eq!(common::refusal(&clash_err), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT));
    assert!(clash_err.message().contains("ambiguous output"), "unexpected message: {}", clash_err.message());

    server.stop().await;
}
