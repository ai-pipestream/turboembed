//! Served `ProjectSearchDocument`, `InspectDocumentWindow` and
//! `turbo-stem:terms` (+ `turbo-keywords:yake`) over a bundle whose token
//! split head writes word-anchored tagging layers (`turbo:pos<turbo:words>`,
//! `turbo:lemmas<turbo:words>`, `turbo:dependencies<turbo:words>`).

#![cfg(feature = "full")]

#[path = "progressive_heads/bundle.rs"]
mod bundle;
mod common;
#[path = "progressive_heads/harness.rs"]
mod harness;

use bundle::*;
use harness::*;
use serde_json::{Value, json};
use turbo_analysis::export::export;
use turbo_analysis::{
    Analyzer, Bound, Document, Ix, IxRange, Key, Layer as _, Provenance, Span, Spans, Tag, TagSet, ViewId,
};
use turbo_analysis_layers::{
    Entities, Sentences, Strs, Terms, Tokens, WordDependencies, WordLemmas, WordPosTags, Words,
};
use turbo_keywords::Keywords;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::disclosure::{Disclosure, PiiOutputPolicy};
use turbo_kserve::results::document::codecs;
use turbo_kserve::results::search_projection::project_search_document_under;
use turbo_pii::PiiDetector;
use turbo_pii::rewrite::{REDACTED, RedactedView, RewritePolicy, StaticReplacer};
use turbo_sentdetect::RuleSentenceDetector;
use turbo_tokenize::uax29::UntypedWordTokenizer;

const DOC: &str = "Zoë didn't answered the second question. Ann met Bob in Paris.";

fn split_reader_bundle(name: &str) -> turbo_scratch::Scratch {
    bundle(name, |m| {
        let mut h = heads();
        h[3]["seen_lookup"] = json!({
            "min_freq": 1,
            "entries": [
                {"form": "answered", "lemma": "answer"},
                {"form": "did", "lemma": "do"},
                {"form": "met", "lemma": "meet"},
                {"form": "n't", "lemma": "not"}
            ]
        });
        let arr = h.as_array_mut().unwrap();
        arr.push(morph_head());
        arr.push(contraction_head());
        m["heads"] = Value::Array(arr.clone());
    })
}

#[tokio::test]
async fn split_head_populates_search_projection_and_stem_terms() {
    let dir = split_reader_bundle("word-readers-proj");
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", 0)]).await;

    let steps = [
        "turbo-sentdetect:rules",
        "turbo-tokenize:uax29-untyped",
        "turbo-tagger:heads",
        "turbo-stem:terms",
        "turbo-keywords:yake",
    ];
    let mut req = request(DOC, "", &steps);
    req.model = "syntax".into();
    let events = run(&mut client, req).await;
    let complete = complete(&events);
    let doc = document(complete);

    assert!(doc.get::<Words>().is_some());
    assert!(doc.get::<WordPosTags>().is_some());
    assert!(doc.get::<WordLemmas>().is_some());
    assert!(doc.get::<WordDependencies>().is_some());

    let terms = doc.get::<Terms>().unwrap();
    assert!(terms.lemma.is_some(), "terms must carry a lemma column from WordLemmas");
    let slots: Vec<(&str, Option<&str>)> = terms.iter().map(|s| (s.surface, s.lemma)).collect();
    assert_eq!(slots[0], ("Zoë", Some("Zoë")));
    assert_eq!(slots[1], ("didn't", Some("do not")));
    assert_eq!(slots[2], ("answered", Some("answer")));
    assert_eq!(slots[7], ("met", Some("meet")));
    let keywords = doc.get::<Keywords>().unwrap();
    assert!(!keywords.is_empty(), "YAKE extracts keywords over word-lemmatized terms");

    for mode in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
        let proj = client
            .project_search_document(ProjectSearchDocumentRequest {
                doc_id: "split-proj".into(),
                graph: complete.graph.to_vec(),
                view: 0,
                offsets: mode as i32,
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let round_tripped = client.round_trip_search_projection(proj.clone()).await.unwrap().into_inner();
        assert_eq!(proj, round_tripped);
        let lex: Vec<&str> = proj.tokens.iter().map(|t| t.term.as_str()).collect();
        assert_eq!(&lex[..3], &["Zoë", "do not", "answer"]);
        assert_eq!(lex[7], "meet");
    }

    server.stop().await;
}

#[tokio::test]
async fn split_head_labels_document_window_tokens_and_words() {
    let dir = split_reader_bundle("word-readers-window");
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", 0)]).await;

    let events = run(&mut client, request(DOC, "annotate-v1", &[])).await;
    let complete = complete(&events);
    let doc = document(complete);
    let wpos = doc.get::<WordPosTags>().unwrap();
    let wtags: Vec<&str> = wpos.tags.iter().map(|&t| wpos.tagset.label(t)).collect();
    let wprobs = wpos.prob.as_ref().unwrap();

    let tok_win = client
        .inspect_document_window(DocumentWindowRequest {
            graph: complete.graph.to_vec(),
            view: 0,
            offsets: OffsetMode::Utf8 as i32,
            filter_layers: vec!["turbo:tokens".into()],
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let tok_anns: Vec<(&str, &str, f64)> = tok_win
        .segments
        .iter()
        .filter(|s| !s.annotations.is_empty())
        .map(|s| (s.text.as_str(), s.annotations[0].label.as_str(), s.annotations[0].score))
        .collect();
    let split_label = format!("did/{} n't/{}", wtags[1], wtags[2]);
    assert_eq!(tok_anns[0], ("Zoë", wtags[0], wprobs[0]));
    assert_eq!(tok_anns[1], ("didn't", split_label.as_str(), wprobs[1].min(wprobs[2])));
    assert_eq!(tok_anns[2], ("answered", wtags[3], wprobs[3]));
    assert!(tok_anns.iter().all(|(_, lbl, _)| *lbl != "token"), "no token falls back to 'token': {tok_anns:?}");

    for mode in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
        let words_win = client
            .inspect_document_window(DocumentWindowRequest {
                graph: complete.graph.to_vec(),
                view: 0,
                offsets: mode as i32,
                filter_layers: vec!["turbo:words".into()],
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let did = words_win.segments.iter().find(|s| s.text == "did").unwrap();
        let nt = words_win.segments.iter().find(|s| s.text == "n't").unwrap();
        assert_eq!((did.annotations[0].item, did.annotations[0].label.as_str()), (1, wtags[1]));
        assert_eq!((nt.annotations[0].item, nt.annotations[0].label.as_str()), (2, wtags[2]));
    }

    server.stop().await;
}

fn build_word_dep_modality_doc(text: &str) -> Document {
    let mut doc = Document::new(text);
    let analyzer =
        Analyzer::builder().add(RuleSentenceDetector::new("en")).add(UntypedWordTokenizer::default()).build().unwrap();
    analyzer.run(std::slice::from_mut(&mut doc))[0].as_ref().unwrap();

    let tok_spans = doc.get::<Tokens>().unwrap().spans.clone();
    let mut words = Words::new();
    for (i, sp) in tok_spans.iter() {
        if &text[sp.range()] == "didn't" {
            let r = IxRange::new(i.get() as u32, i.get() as u32 + 1);
            words.push_word(r, None, Some(Span::new(sp.start, sp.start + 3)));
            words.push_word(r, None, Some(Span::new(sp.start + 3, sp.end)));
        } else {
            words.push_token(i);
        }
    }
    // Words: 0=Globex, 1=did, 2=n't, 3=acquire, 4=Beta, 5=and, 6=Initech, 7=hired, 8=Bob, 9=Acme, 10=found, 11=no, 12=fraud
    assert_eq!(words.len(), 13);
    doc.add(&Key::DEFAULT, words, Provenance::by("split")).unwrap();

    let rels = TagSet::new("ud", &["root", "nsubj", "aux", "advmod", "obj", "cc", "conj", "det"]);
    let word_deps = WordDependencies {
        head: vec![
            Some(Ix::new(3)),  // 0 Globex -> acquire
            Some(Ix::new(3)),  // 1 did -> acquire
            Some(Ix::new(1)),  // 2 n't -> did (intra-token!)
            None,              // 3 acquire (root)
            Some(Ix::new(3)),  // 4 Beta -> acquire
            Some(Ix::new(7)),  // 5 and -> hired
            Some(Ix::new(7)),  // 6 Initech -> hired
            Some(Ix::new(3)),  // 7 hired -> acquire (conj)
            Some(Ix::new(7)),  // 8 Bob -> hired
            Some(Ix::new(10)), // 9 Acme -> found
            None,              // 10 found (root)
            Some(Ix::new(12)), // 11 no -> fraud (det)
            Some(Ix::new(10)), // 12 fraud -> found (obj)
        ],
        relation: vec![
            Tag(1),
            Tag(2),
            Tag(3),
            Tag(0),
            Tag(4),
            Tag(5),
            Tag(1),
            Tag(6),
            Tag(4),
            Tag(1),
            Tag(0),
            Tag(7),
            Tag(4),
        ],
        relations: rels,
    };
    doc.add(&Key::DEFAULT, word_deps, Provenance::by("deps")).unwrap();

    let kinds = TagSet::new("ner", &["ORG", "PER", "CONCEPT"]);
    let mut ent_spans = Spans::new(ViewId::SOURCE);
    let mut ent_tokens = Vec::new();
    let mut ent_kind = Vec::new();
    for (surface, tag) in [("Globex", 0), ("Beta", 0), ("Initech", 0), ("Bob", 1), ("Acme", 0), ("fraud", 2)] {
        let (ti, sp) = tok_spans.iter().find(|(_, sp)| &text[sp.range()] == surface).unwrap();
        ent_spans.push(sp);
        ent_tokens.push(IxRange::new(ti.get() as u32, ti.get() as u32 + 1));
        ent_kind.push(Tag(tag));
    }
    doc.add(
        &Key::DEFAULT,
        Entities { spans: ent_spans, tokens: ent_tokens, kind: ent_kind, kinds, score: vec![0.95; 6] },
        Provenance::by("ner"),
    )
    .unwrap();
    doc
}

#[tokio::test]
async fn word_dependencies_scope_entity_modality_and_drop_intra_token_arcs() {
    let dir = split_reader_bundle("word-deps-proj");
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", 0)]).await;

    let doc = build_word_dep_modality_doc("Globex didn't acquire Beta, and Initech hired Bob. Acme found no fraud.");
    let graph = export(&doc, codecs()).unwrap().to_bytes().unwrap();
    let proj = client
        .project_search_document(ProjectSearchDocumentRequest {
            doc_id: "word-deps".into(),
            graph,
            view: 0,
            offsets: OffsetMode::Utf8 as i32,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let ents = proj.entities.unwrap();
    let affirmed: Vec<&str> = ents.affirmed.iter().map(|e| e.canonical_name.as_str()).collect();
    let negated: Vec<(&str, Option<&str>)> =
        ents.negated.iter().map(|e| (e.canonical_name.as_str(), e.cue.as_deref())).collect();
    assert_eq!(affirmed, ["Initech", "Bob", "Acme"], "{ents:?}");
    assert_eq!(negated, [("Globex", Some("didn't")), ("Beta", Some("didn't")), ("fraud", Some("no"))], "{ents:?}");

    server.stop().await;
}

#[test]
fn pii_disclosure_withholds_source_word_lemmas_and_keeps_rewrite_word_lemmas() {
    let analyzer = Analyzer::builder()
        .add(PiiDetector::cursor())
        .step(RedactedView::new(RewritePolicy::new(StaticReplacer::new("[E]"))).bound())
        .step(Bound::new(RuleSentenceDetector::new("en")).read(0, REDACTED.name))
        .step(Bound::new(UntypedWordTokenizer::default()).read(0, REDACTED.name))
        .build()
        .unwrap();
    let mut docs = vec![Document::new("Contact secret.person@example.com today.")];
    analyzer.run(&mut docs)[0].as_ref().unwrap();
    let mut doc = docs.pop().unwrap();
    assert_eq!(doc.get::<Sentences>().unwrap().spans.view(), ViewId(1));

    let words = Words::from_tokens(doc.get::<Tokens>().unwrap());
    let mut lemmas = Strs::default();
    for s in ["contact", "e", "today"] {
        lemmas.push(s);
    }

    let mut tainted = doc.clone();
    let tainted_reads = vec![Key::<turbo_analysis::View>::DEFAULT.id(), Key::<Tokens>::DEFAULT.id()];
    tainted.add(&Key::DEFAULT, words.clone(), Provenance { reads: tainted_reads, ..Provenance::by("t") }).unwrap();
    tainted
        .add(
            &Key::DEFAULT,
            WordLemmas { lemma: lemmas.clone() },
            Provenance { reads: vec![Key::<Words>::DEFAULT.id()], ..Provenance::by("t") },
        )
        .unwrap();

    let policy = PiiOutputPolicy { full_text: false, detail: false, ..PiiOutputPolicy::ALL };
    let rewritten = Disclosure { rewritten_text: true, full_text: false, detail: false };
    let project = |d: &Document| {
        project_search_document_under(
            &ProjectSearchDocumentRequest {
                doc_id: "d".into(),
                graph: export(d, codecs()).unwrap().to_bytes().unwrap(),
                view: 1,
                pii_output: Some(rewritten.to_options()),
                ..Default::default()
            },
            policy,
        )
        .unwrap()
    };
    let tainted_terms: Vec<String> = project(&tainted).tokens.into_iter().map(|t| t.term).collect();
    assert_eq!(tainted_terms, ["Contact", "E", "today"], "source-tainted WordLemmas must be withheld");

    doc.add(&Key::DEFAULT, words, Provenance { reads: vec![Key::<Tokens>::DEFAULT.id()], ..Provenance::by("c") })
        .unwrap();
    doc.add(
        &Key::DEFAULT,
        WordLemmas { lemma: lemmas },
        Provenance { reads: vec![Key::<Words>::DEFAULT.id()], ..Provenance::by("c") },
    )
    .unwrap();
    let clean_terms: Vec<String> = project(&doc).tokens.into_iter().map(|t| t.term).collect();
    assert_eq!(clean_terms, ["contact", "e", "today"], "rewrite-only WordLemmas may leave");
}

fn build_rewrite_pii_word_dep_fixture() -> (Document, Words, WordDependencies) {
    let analyzer = Analyzer::builder()
        .add(PiiDetector::cursor())
        .step(RedactedView::new(RewritePolicy::new(StaticReplacer::new("[E]"))).bound())
        .step(Bound::new(RuleSentenceDetector::new("en")).read(0, REDACTED.name))
        .step(Bound::new(UntypedWordTokenizer::default()).read(0, REDACTED.name))
        .build()
        .unwrap();
    let mut docs = vec![Document::new("Email secret.person@example.com. Globex didn't fail yet Initech hired Bob.")];
    analyzer.run(&mut docs)[0].as_ref().unwrap();
    let mut doc = docs.pop().unwrap();
    let rewrite_text = doc.text(ViewId(1)).to_owned();
    let tok_spans = doc.get::<Tokens>().unwrap().spans.clone();
    let words = Words::from_tokens(doc.get::<Tokens>().unwrap());
    let tok_ix =
        |w: &str| tok_spans.iter().find_map(|(i, sp)| (&rewrite_text[sp.range()] == w).then_some(i.get())).unwrap();
    let (globex, didnt, fail, yet, initech, hired, bob) = (
        tok_ix("Globex"),
        tok_ix("didn't"),
        tok_ix("fail"),
        tok_ix("yet"),
        tok_ix("Initech"),
        tok_ix("hired"),
        tok_ix("Bob"),
    );

    let rels = TagSet::new("ud", &["root", "nsubj", "advmod", "cc", "conj", "obj", "dep"]);
    let mut head = vec![Some(Ix::new(0)); words.len()];
    let mut relation = vec![Tag(6); words.len()];
    head[0] = None;
    relation[0] = Tag(0);
    head[fail] = None;
    relation[fail] = Tag(0);
    head[globex] = Some(Ix::new(fail as u32));
    relation[globex] = Tag(1);
    head[didnt] = Some(Ix::new(fail as u32));
    relation[didnt] = Tag(2);
    head[hired] = Some(Ix::new(fail as u32));
    relation[hired] = Tag(4);
    head[yet] = Some(Ix::new(hired as u32));
    relation[yet] = Tag(3);
    head[initech] = Some(Ix::new(hired as u32));
    relation[initech] = Tag(1);
    head[bob] = Some(Ix::new(hired as u32));
    relation[bob] = Tag(5);
    let wdeps = WordDependencies { head, relation, relations: rels };

    let kinds = TagSet::new("ner", &["ORG"]);
    let mut ent_spans = Spans::new(ViewId(1));
    let mut ent_toks = Vec::new();
    for &ti in &[globex, initech] {
        ent_spans.push(tok_spans.get(Ix::new(ti as u32)));
        ent_toks.push(IxRange::new(ti as u32, ti as u32 + 1));
    }
    doc.add(
        &Key::DEFAULT,
        Entities { spans: ent_spans, tokens: ent_toks, kind: vec![Tag(0), Tag(0)], kinds, score: vec![0.9; 2] },
        Provenance { reads: vec![Key::<Tokens>::DEFAULT.id()], ..Provenance::by("ner") },
    )
    .unwrap();
    (doc, words, wdeps)
}

#[test]
fn pii_disclosure_withholds_source_word_dependencies_and_keeps_rewrite_word_dependencies() {
    let (doc, words, wdeps) = build_rewrite_pii_word_dep_fixture();
    let policy = PiiOutputPolicy { full_text: false, detail: false, ..PiiOutputPolicy::ALL };
    let rewritten = Disclosure { rewritten_text: true, full_text: false, detail: false };
    let project = |d: &Document| {
        project_search_document_under(
            &ProjectSearchDocumentRequest {
                doc_id: "d".into(),
                graph: export(d, codecs()).unwrap().to_bytes().unwrap(),
                view: 1,
                pii_output: Some(rewritten.to_options()),
                ..Default::default()
            },
            policy,
        )
        .unwrap()
        .entities
        .unwrap()
    };

    let mut clean = doc.clone();
    clean
        .add(
            &Key::DEFAULT,
            words.clone(),
            Provenance { reads: vec![Key::<Tokens>::DEFAULT.id()], ..Provenance::by("c") },
        )
        .unwrap();
    clean
        .add(
            &Key::DEFAULT,
            wdeps.clone(),
            Provenance { reads: vec![Key::<Words>::DEFAULT.id()], ..Provenance::by("c") },
        )
        .unwrap();
    let clean_ents = project(&clean);
    assert_eq!(clean_ents.affirmed.iter().map(|e| e.canonical_name.as_str()).collect::<Vec<_>>(), ["Initech"]);
    assert_eq!(clean_ents.negated.iter().map(|e| e.canonical_name.as_str()).collect::<Vec<_>>(), ["Globex"]);

    let mut tainted = doc;
    let tainted_reads = vec![Key::<turbo_analysis::View>::DEFAULT.id(), Key::<Tokens>::DEFAULT.id()];
    tainted.add(&Key::DEFAULT, words, Provenance { reads: tainted_reads, ..Provenance::by("t") }).unwrap();
    tainted
        .add(&Key::DEFAULT, wdeps, Provenance { reads: vec![Key::<Words>::DEFAULT.id()], ..Provenance::by("t") })
        .unwrap();
    let tainted_ents = project(&tainted);
    // With source-tainted WordDependencies withheld, window fallback scopes forward from "didn't",
    // leaving pre-verbal "Globex" affirmed and negating post-verbal "Initech" (the opposite of the tree).
    assert_eq!(tainted_ents.affirmed.iter().map(|e| e.canonical_name.as_str()).collect::<Vec<_>>(), ["Globex"]);
    assert_eq!(tainted_ents.negated.iter().map(|e| e.canonical_name.as_str()).collect::<Vec<_>>(), ["Initech"]);
}
