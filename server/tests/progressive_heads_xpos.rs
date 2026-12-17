//! The language-specific tag step `turbo-tagger:xpos` (#4477) on the
//! small BERT in testdata with a second tag head beside the universal
//! one: the step writes that head's tags as the `xpos` instance of the
//! part-of-speech layer, exactly as the tagger crate writes them, and
//! leaves the default instance as it was; `Capabilities`, the all-heads
//! step and `annotate-v1` carry it; `FormatDocument` `conllu` fills
//! column 5 from it; and it adds no encoder read.

#![cfg(feature = "full")]

#[path = "progressive_heads/bundle.rs"]
mod bundle;
mod common;
#[path = "progressive_heads/harness.rs"]
mod harness;

use std::path::Path;

use bundle::*;
use harness::*;
use serde_json::json;
use tonic::Code;
use turbo_analysis::{Analyzer, Bound, Document, Key, Layer as _, View};
use turbo_analysis_layers::{PosTags, Sentences, Tokens, XPOS_INSTANCE};
use turbo_kserve::api::{TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_ARGUMENT, TURBO_E_UNSUPPORTED_TASK};
use turbo_kserve::progressive::heads::{GroupStep, HeadGroup, HeadStep, XposStep};
use turbo_kserve::proto::result::typed_annotation::Value;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::typed::inspect_document_graph;
use turbo_scratch::Scratch;
use turbo_sentdetect::RuleSentenceDetector;
use turbo_tagger::MultiTask;
use turbo_tokenize::uax29::UntypedWordTokenizer;

const DOC: &str = "Ann met Bob in Paris, and the quiet old dog slept by the river. Bob walked the dog while Ann \
                   watched the river and the old dog.";

const UPOS: [&str; 5] = ["NOUN", "VERB", "DET", "ADJ", "PUNCT"];
const PENN: [&str; 8] = ["NNP", "VBD", "IN", "DT", "JJ", "NN", "CC", ","];

const POS: &str = "turbo-tagger:pos";
const XPOS: &str = "turbo-tagger:xpos";

/// The rule steps every request here runs before its head steps.
fn steps(heads: &[&'static str]) -> Vec<&'static str> {
    ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped"].iter().chain(heads).copied().collect()
}

/// The four seeded heads and the second tag head.
fn with_xpos(name: &str) -> Scratch {
    bundle(name, |m| m["heads"].as_array_mut().unwrap().push(xpos_head()))
}

/// One tag head's tags as the tagger crate's own annotator writes them
/// over the document's view, tokens and sentences.
fn tagger_tags(dir: &Path, head: Option<&str>, doc: &Document) -> PosTags {
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let (tokens, sentences) = (doc.get::<Tokens>().unwrap(), doc.get::<Sentences>().unwrap());
    let multi = MultiTask::<(PosTags,)>::open(dir, &[head], &encoder_options(0)).unwrap();
    multi.layers(view, tokens, Some(sentences), None).unwrap().0
}

fn same_tags(got: &PosTags, want: &PosTags, what: &str) {
    assert_eq!((&got.tags, &got.prob), (&want.tags, &want.prob), "{what}");
    assert_eq!(got.tagset.labels(), want.tagset.labels(), "{what}");
    assert_eq!(got.tagset.name, want.tagset.name, "{what}");
}

fn xpos_of(doc: &Document) -> &PosTags {
    doc.require(&Key::<PosTags>::named(XPOS_INSTANCE)).unwrap()
}

/// The labels of the layer's tag set.
fn set(tags: &PosTags) -> Vec<&str> {
    tags.tagset.labels().iter().map(|l| &**l).collect()
}

/// The label of each token's tag.
fn labels(tags: &PosTags) -> Vec<String> {
    tags.tags.iter().map(|&t| tags.tagset.label(t).to_owned()).collect()
}

async fn refused(client: &mut common::Analysis, heads: &[&'static str]) -> tonic::Status {
    client.analyze_document_progressive(request(DOC, "", &steps(heads))).await.unwrap_err()
}

#[tokio::test]
async fn the_xpos_step_writes_its_head_s_tags_beside_the_universal_ones() {
    let dir = with_xpos("xpos-step");
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", 0)]).await;

    let alone = run(&mut client, request(DOC, "", &steps(&[POS]))).await;
    let alone = document(complete(&alone));
    assert!(alone.get_key(&Key::<PosTags>::named(XPOS_INSTANCE)).is_none(), "no step, no language-specific tags");

    let events = run(&mut client, request(DOC, "", &steps(&[POS, XPOS]))).await;
    assert!(started(&events).iter().any(|s| s == XPOS), "{:?}", started(&events));
    let complete = complete(&events);
    let written = layers(complete);
    assert!(written.contains(&(PosTags::ID.into(), String::new())), "{written:?}");
    assert!(written.contains(&(PosTags::ID.into(), XPOS_INSTANCE.into())), "{written:?}");

    // The second head's tags, field for field what the tagger crate
    // writes from that head, under the head's name as the tag set.
    let doc = document(complete);
    let xpos = xpos_of(&doc);
    same_tags(xpos, &tagger_tags(&dir, Some("xpos"), &doc), "the xpos head's tags");
    assert_eq!(xpos.tagset.name, "xpos");
    assert_eq!(set(xpos), PENN);
    assert_eq!(xpos.tags.len(), doc.get::<Tokens>().unwrap().spans.len());
    assert!(xpos.tags.len() > 20, "a tag a token");

    // The default instance is the universal head's, and what it was
    // without the step.
    let upos = doc.get::<PosTags>().unwrap();
    same_tags(upos, &tagger_tags(&dir, None, &doc), "the universal tags");
    same_tags(upos, alone.get::<PosTags>().unwrap(), "the universal tags beside the xpos step");
    assert_eq!(set(upos), UPOS);

    // The typed answer carries the instance as its own layer, the tag
    // set named on each annotation.
    let typed = inspect_document_graph(&InspectDocumentGraphRequest {
        doc_id: "heads".into(),
        graph: complete.graph.to_vec(),
        view: 0,
        offsets: OffsetMode::Utf8 as i32,
        pii_output: None,
        binding: None,
        operation_key: String::new(),
        pii_policy: None,
    })
    .unwrap();
    let tags_of = |instance: &str| -> Vec<(String, String)> {
        let layer = typed.layers.iter().find(|l| l.id == PosTags::ID && l.instance == instance).unwrap();
        assert_eq!(layer.status, LayerWireStatus::Ok as i32);
        let tag = |a: &TypedAnnotation| match &a.value {
            Some(Value::PosTag(t)) => (t.tagset.clone(), t.tag.clone()),
            other => panic!("not a part-of-speech tag: {other:?}"),
        };
        layer.annotations.iter().map(tag).collect()
    };
    let typed_xpos = tags_of(XPOS_INSTANCE);
    assert_eq!(typed_xpos.iter().map(|(_, t)| t.clone()).collect::<Vec<_>>(), labels(xpos));
    assert!(typed_xpos.iter().all(|(set, _)| set == "xpos"), "{typed_xpos:?}");
    assert_eq!(tags_of("").iter().map(|(_, t)| t.clone()).collect::<Vec<_>>(), labels(upos));
    assert!(tags_of("").iter().all(|(set, _)| set == "pos"));

    server.stop().await;
}

#[tokio::test]
async fn capabilities_the_all_heads_step_and_annotate_v1_carry_the_xpos_step() {
    let dir = with_xpos("xpos-caps");
    let plain = bundle("xpos-caps-plain", |_| {});
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", 0), model(&plain, "plain", 0)]).await;
    let caps = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let head_steps = |name: &str| caps.bundles.iter().find(|b| b.name == name).unwrap().head_steps.clone();
    let four = ["turbo-tagger:pos", "turbo-tagger:entities", "turbo-tagger:dependencies", "turbo-tagger:lemmas"];
    assert_eq!(head_steps("plain"), four, "no second tag head, no xpos step");
    assert_eq!(head_steps("syntax"), [&four[..], &[XPOS]].concat());

    for (profile, heads) in [("", &["turbo-tagger:heads"][..]), ("annotate-v1", &[])] {
        let mut req = request(DOC, profile, &if heads.is_empty() { Vec::new() } else { steps(heads) });
        req.model = "syntax".into();
        let events = run(&mut client, req).await;
        assert!(started(&events).iter().any(|s| s == XPOS), "{profile:?}: {:?}", started(&events));
        let doc = document(complete(&events));
        same_tags(xpos_of(&doc), &tagger_tags(&dir, Some("xpos"), &doc), "under every head");
        assert_eq!(set(doc.get::<PosTags>().unwrap()), UPOS);
    }

    // The bundle without the head is refused by the step's requirement.
    let mut req = request(DOC, "", &steps(&[XPOS]));
    req.model = "plain".into();
    let err = client.analyze_document_progressive(req).await.unwrap_err();
    assert_eq!(common::refusal(&err), (Code::NotFound, TURBO_E_BUNDLE_NOT_FOUND), "{err:?}");
    assert!(err.message().contains("head.xpos"), "{}", err.message());
    server.stop().await;
}

#[tokio::test]
async fn the_xpos_step_takes_only_a_language_specific_tag_head() {
    let dir = bundle("xpos-select", |m| {
        let mut other = xpos_head();
        other["name"] = json!("stts");
        other["tensor_prefix"] = json!("heads.stts");
        other["labels"] = json!(["NE", "VVFIN", "APPR", "ART", "ADJA", "NN", "KON", "$,"]);
        m["heads"].as_array_mut().unwrap().extend([xpos_head(), other]);
    });
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", 0)]).await;
    let caps = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert_eq!(caps.bundles[0].head_steps.iter().filter(|s| *s == XPOS).count(), 1);

    // Two heads fit: the step needs one named, and writes that one.
    let err = refused(&mut client, &[XPOS]).await;
    assert_eq!(common::refusal(&err), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT), "{err:?}");
    assert!(err.message().contains("ambiguous head"), "{}", err.message());
    assert!(err.message().contains("turbo-tagger:xpos@<head>"), "{}", err.message());
    for head in ["xpos", "stts"] {
        let step: &'static str = if head == "xpos" { "turbo-tagger:xpos@xpos" } else { "turbo-tagger:xpos@stts" };
        let doc = document(complete(&run(&mut client, request(DOC, "", &steps(&[POS, step]))).await));
        same_tags(xpos_of(&doc), &tagger_tags(&dir, Some(head), &doc), head);
        assert_eq!(xpos_of(&doc).tagset.name, head);
        assert_eq!(set(doc.get::<PosTags>().unwrap()), UPOS);
    }

    // The universal head is no language-specific head and the other way
    // round: neither step can be pointed at the other's head.
    for (step, layer) in [("turbo-tagger:xpos@pos", "turboembed:xpos"), ("turbo-tagger:pos@xpos", "turbo:pos")] {
        let err = refused(&mut client, &[step]).await;
        assert_eq!(common::refusal(&err), (Code::Unimplemented, TURBO_E_UNSUPPORTED_TASK), "{step}: {err:?}");
        assert!(err.message().contains("unsupported head"), "{step}: {}", err.message());
        assert!(err.message().contains(&format!("writing {layer} for")), "{step}: {}", err.message());
    }
    let err = refused(&mut client, &["turbo-tagger:xpos@none"]).await;
    assert_eq!(common::refusal(&err), (Code::NotFound, TURBO_E_BUNDLE_NOT_FOUND), "{err:?}");
    assert!(err.message().contains("missing head"), "{}", err.message());

    // The step named twice would write one instance twice.
    let err = refused(&mut client, &["turbo-tagger:xpos@xpos", "turbo-tagger:xpos@stts"]).await;
    assert_eq!(common::refusal(&err), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT), "{err:?}");
    assert!(err.message().contains("ambiguous output"), "{}", err.message());
    assert!(err.message().contains("both write turbo:pos instance xpos"), "{}", err.message());
    server.stop().await;
}

#[tokio::test]
async fn a_bundle_with_only_the_xpos_head_serves_the_step() {
    let dir = bundle("xpos-only", |m| m["heads"] = json!([xpos_head()]));
    let (server, mut client) = serve_models(vec![model(&dir, "penn", 0)]).await;
    let caps = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert_eq!(caps.bundles[0].head_steps, [XPOS]);
    let err = refused(&mut client, &[POS]).await;
    assert_eq!(err.code(), Code::NotFound);
    assert!(err.message().contains("head.pos"), "{}", err.message());

    let doc = document(complete(&run(&mut client, request(DOC, "", &steps(&[XPOS]))).await));
    same_tags(xpos_of(&doc), &tagger_tags(&dir, Some("xpos"), &doc), "the only head");
    assert!(doc.get::<PosTags>().is_none(), "nothing writes the universal tags");
    server.stop().await;
}

/// The data rows of a CoNLL-U file: ten columns each.
fn rows(conllu: &str) -> Vec<Vec<&str>> {
    conllu.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).map(|l| l.split('\t').collect()).collect()
}

async fn conllu(client: &mut common::Analysis, heads: &[&'static str]) -> (Document, String) {
    let events = run(client, request(DOC, "", &steps(heads))).await;
    let complete = complete(&events);
    let formatted = client
        .format_document(FormatDocumentRequest {
            doc_id: String::new(),
            graph: complete.graph.to_vec(),
            format_id: "conllu".into(),
            offsets: OffsetMode::Utf8 as i32,
            pii_output: None,
        })
        .await
        .unwrap()
        .into_inner();
    (document(complete), String::from_utf8(formatted.content).unwrap())
}

#[tokio::test]
async fn format_document_conllu_fills_column_five_from_the_xpos_step() {
    let dir = with_xpos("xpos-conllu");
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", 0)]).await;

    let (_, text) = conllu(&mut client, &[POS]).await;
    let without = rows(&text);
    assert!(without.iter().all(|r| r[4] == "_"), "no xpos step, an empty column:\n{text}");

    let (doc, text) = conllu(&mut client, &[POS, XPOS]).await;
    let with = rows(&text);
    let column = |n: usize| -> Vec<String> { with.iter().map(|r| r[n - 1].to_owned()).collect() };
    assert_eq!(column(5), labels(xpos_of(&doc)), "{text}");
    assert_eq!(column(4), labels(doc.get::<PosTags>().unwrap()), "{text}");
    assert!(column(5).iter().all(|t| PENN.contains(&t.as_str())), "{text}");
    assert!(column(4).iter().all(|t| UPOS.contains(&t.as_str())), "{text}");
    // The step changes column 5 and no other.
    assert_eq!(with.len(), without.len());
    for (a, b) in with.iter().zip(&without) {
        assert_eq!((&a[..4], &a[5..]), (&b[..4], &b[5..]), "{text}");
    }
    server.stop().await;
}

/// The rows a group opened for `heads` reads over the document, each
/// head's step run from it in one analyzer.
fn rows_read(dir: &Path, heads: &[HeadStep]) -> u64 {
    let o = turbo_analysis_embed::EncoderOptions { max_seq: 8, max_batch: 3, ..encoder_options(0) };
    let group = HeadGroup::open(dir, heads, &o).unwrap();
    let mut builder = Analyzer::builder().add(RuleSentenceDetector::new("en")).add(UntypedWordTokenizer::default());
    for &head in heads {
        builder = match head {
            HeadStep::Pos => builder.add(GroupStep::<PosTags>::new(group.clone())),
            HeadStep::Xpos => builder.step(Bound::new(XposStep { group: group.clone() }).write(0, XPOS_INSTANCE)),
            other => panic!("{other:?} is not a tag step"),
        };
    }
    let mut docs = vec![Document::new(DOC)];
    for r in builder.build().unwrap().run(&mut docs) {
        r.unwrap();
    }
    if heads.contains(&HeadStep::Xpos) {
        assert_eq!(xpos_of(&docs[0]).tags.len(), docs[0].get::<Tokens>().unwrap().spans.len());
    }
    group.rows()
}

#[test]
fn the_xpos_step_adds_no_encoder_read() {
    let dir = with_xpos("xpos-rows");
    let one = rows_read(&dir, &[HeadStep::Pos]);
    assert!(one > 2, "the sentences are read in windows: {one} rows");
    assert_eq!(rows_read(&dir, &[HeadStep::Pos, HeadStep::Xpos]), one);
    assert_eq!(rows_read(&dir, &[HeadStep::Xpos]), one);
}
