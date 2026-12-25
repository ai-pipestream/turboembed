//! The coreference annotator end to end on the small BERT in testdata,
//! with a coreference ranker head of seeded weights: chains and links
//! over an entity layer as the core head decodes them, entities over one
//! range sharing a chain, a mention past `span.max_words` standing alone,
//! determinism, and refusals.

mod common;

use common::*;
use serde_json::{Value, json};
use turbo::bundle::Bundle;
use turbo::head::coref::chains;
use turbo::head::tagger::Work;
use turbo::manifest::WordPooling;
use turbo_analysis::{Annotator, Document, Ix, IxRange, Key, Layer, Span, Spans, TagSet, View, ViewId};
use turbo_analysis_embed::EncoderOptions;
use turbo_analysis_layers::{Entities, Tag};
use turbo_tagger::{CorefHead, CorefTagger, WordEncoder};

fn coref_head(antecedents: u32) -> Value {
    json!({
        "name": "coref", "layer": "turboembed:coref", "kind": "HEAD_COREF_RANKER",
        "labels": ["coref"], "scheme": "SCHEME_TAGS", "word_pooling": "WORD_POOLING_FIRST",
        "decode": "DECODE_ANTECEDENT", "span": {"max_words": 2, "width_dim": 3},
        "coref": {"dim": 6, "antecedents": antecedents},
        "artifact": "weights-f32", "tensor_prefix": "heads.coref"
    })
}

/// Entities over these token ranges (end exclusive) of TEXT, in this
/// order: Ann, Bob, Paris, "the quiet old dog" (four tokens, past
/// max_words), "dog", Ann again, and "the river".
const RANGES: [(u32, u32); 7] = [(0, 1), (2, 3), (4, 5), (7, 11), (10, 11), (0, 1), (14, 16)];

fn entities(toks: &turbo_analysis_layers::Tokens) -> Entities {
    entities_over(toks, toks.spans.view())
}

/// The entities of [`RANGES`] with their spans in `view`.
fn entities_over(toks: &turbo_analysis_layers::Tokens, view: ViewId) -> Entities {
    let mut e = Entities {
        spans: Spans::new(view),
        tokens: Vec::new(),
        kind: Vec::new(),
        kinds: TagSet::new("mentions", &["X"]),
        score: Vec::new(),
    };
    for (a, b) in RANGES {
        e.spans.push(Span::new(toks.spans.get(Ix::new(a)).start, toks.spans.get(Ix::new(b - 1)).end));
        e.tokens.push(IxRange::new(a, b));
        e.kind.push(Tag(0));
        e.score.push(1.0);
    }
    e
}

#[test]
fn the_chains_are_the_core_heads_links_over_the_entities() {
    let dir = bundle("coref", |m| m["heads"] = json!([coref_head(4)]));
    let doc = Document::new(TEXT);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = tokens(TEXT);
    let ents = entities(&toks);
    let tagger = CorefTagger::open(&dir, None, &EncoderOptions::default()).unwrap();
    let (groups, edges) = tagger.annotate((view, &toks, &ents, None)).unwrap();
    groups.check().unwrap();
    edges.check().unwrap();

    // The core head on the distinct ranges of at most two words.
    let scored: Vec<(u32, u32)> = vec![(0, 0), (2, 2), (4, 4), (10, 10), (14, 15)];
    let words: Vec<&str> = TEXT.split(' ').collect();
    let mut enc = WordEncoder::open(&dir, &EncoderOptions::default()).unwrap();
    let f = enc.features(std::slice::from_ref(&words), WordPooling::First).unwrap().remove(0);
    let ids: Vec<u32> = (0..words.len() as u32).collect();
    let (mut g, mut scores, mut best, mut w) = (Vec::new(), Vec::new(), Vec::new(), Work::default());
    tagger.head().mentions(&f, &ids, &scored, &mut g, &mut w).unwrap();
    tagger.head().scores(&g, &mut scores).unwrap();
    tagger.head().decode(&scores, &mut best).unwrap();
    let chain = chains(&best).unwrap();

    // Entity e's scored mention, or None for the long one (entity 3).
    let mention = |e: usize| scored.iter().position(|&(i, j)| (i, j + 1) == RANGES[e]);
    let group_of = |e: usize| groups.groups_containing(Ix::new(e as u32)).map(|(g, _)| g.get()).collect::<Vec<_>>();
    for e in 0..RANGES.len() {
        assert_eq!(group_of(e).len(), 1, "entity {e} is in exactly one chain");
    }
    for (a, ra) in RANGES.iter().enumerate() {
        for (b, rb) in RANGES.iter().enumerate() {
            let same = match (mention(a), mention(b)) {
                (Some(x), Some(y)) => chain[x] == chain[y],
                _ => a == b || ra == rb,
            };
            assert_eq!(group_of(a) == group_of(b), same, "entities {a} and {b}");
        }
    }
    // The two Ann entities share a chain, and the long mention is alone.
    assert_eq!(group_of(0), group_of(5));
    assert_eq!(groups.get(Ix::new(group_of(3)[0] as u32)).len(), 1);
    // One edge from each entity of a linked mention, to an earlier one.
    let want: usize = (0..RANGES.len()).filter(|&e| mention(e).is_some_and(|m| best[m].is_some())).count();
    assert_eq!(edges.from.len(), want);
    for ((from, to), score) in edges.from.iter().zip(&edges.to).zip(&edges.score) {
        let (from, to) = (from.get(), to.get());
        assert!(RANGES[to] < RANGES[from], "{to} before {from}");
        assert!(*score > 0.0 && *score <= 1.0);
    }

    let (again, _) = tagger.annotate((view, &toks, &ents, None)).unwrap();
    let members = |gr: &turbo_analysis::Groups<Entities>| gr.iter().map(|(_, m)| m.to_vec()).collect::<Vec<_>>();
    assert_eq!(members(&again), members(&groups));
}

/// A ranker with a learned mix of the encoder's last two layers loads
/// from its bundle and resolves the entities through the encoder's taps.
#[test]
fn a_ranker_with_a_layer_mix_loads_and_resolves() {
    let mut head = coref_head(4);
    head["layer_mix"] = json!({"layers": 2});
    let dir = bundle("coref-mix", |m| m["heads"] = json!([head]));
    let doc = Document::new(TEXT);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = tokens(TEXT);
    let ents = entities(&toks);
    let tagger = CorefTagger::open(&dir, None, &EncoderOptions::default()).unwrap();
    assert_eq!(tagger.head().taps(), 2);
    let (groups, edges) = tagger.annotate((view, &toks, &ents, None)).unwrap();
    groups.check().unwrap();
    edges.check().unwrap();
    let in_one = (0..RANGES.len()).all(|e| groups.groups_containing(Ix::new(e as u32)).count() == 1);
    assert!(in_one, "every entity is in exactly one chain");
    let (again, _) = tagger.annotate((view, &toks, &ents, None)).unwrap();
    let members = |gr: &turbo_analysis::Groups<Entities>| gr.iter().map(|(_, m)| m.to_vec()).collect::<Vec<_>>();
    assert_eq!(members(&again), members(&groups));
}

#[test]
fn bad_entities_and_wrong_heads_are_refused() {
    let dir = bundle("coref-refuse", |m| m["heads"] = json!([coref_head(2), heads()[0].clone()]));
    let o = EncoderOptions::default();
    assert!(CorefTagger::open(&dir, Some("pos"), &o).is_err());
    let tagger = CorefTagger::open(&dir, None, &o).unwrap();
    let doc = Document::new(TEXT);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = tokens(TEXT);
    let mut ents = entities(&toks);
    ents.tokens[1] = IxRange::new(2, 99);
    assert!(tagger.annotate((view, &toks, &ents, None)).is_err());
    // Entities whose spans are in another view than the tokens'.
    let elsewhere = entities_over(&toks, ViewId(7));
    let Err(err) = tagger.annotate((view, &toks, &elsewhere, None)) else { panic!("another view") };
    assert!(err.to_string().contains("entities over"), "{err}");
    // Entities the layer's own check refuses: no kind per entity.
    let mut kindless = entities(&toks);
    kindless.kind.clear();
    assert!(kindless.check().is_err());
    assert!(tagger.annotate((view, &toks, &kindless, None)).is_err());
    // The same entities as they should be still resolve.
    tagger.annotate((view, &toks, &entities(&toks), None)).unwrap();
}

#[test]
fn an_entity_below_the_least_score_is_a_chain_by_itself() {
    let dir = bundle("coref-least", |m| m["heads"] = json!([coref_head(4)]));
    let doc = Document::new(TEXT);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = tokens(TEXT);
    let mut ents = entities(&toks);
    let bundle = Bundle::open(&dir).unwrap();
    let head = CorefHead::load(&bundle, &bundle.manifest.heads[0]).unwrap();
    let words: Vec<&str> = TEXT.split(' ').collect();
    let resolve = |ents: &Entities, least: f64| {
        let features = |_: &turbo_analysis_layers::Tokens, _: &[Vec<usize>]| {
            let mut enc = WordEncoder::open(&dir, &EncoderOptions::default()).unwrap();
            Ok(vec![enc.features(std::slice::from_ref(&words), WordPooling::First).unwrap().remove(0)])
        };
        let (groups, edges) = head.resolve_with(view, &toks, (ents, least), features).unwrap();
        let chains: Vec<Vec<usize>> = groups.iter().map(|(_, m)| m.iter().map(|e| e.get()).collect()).collect();
        let linked: Vec<usize> = edges.from.iter().chain(&edges.to).map(|e| e.get()).collect();
        (chains, linked)
    };
    let every = resolve(&ents, 0.0);
    // An entity of a link that has its tokens to itself.
    let doubtful = every.1.iter().copied().find(|&e| ![0, 5].contains(&e)).expect("a link");
    ents.score[doubtful] = 0.3;
    assert_eq!(resolve(&ents, 0.0), every);
    assert_eq!(resolve(&ents, 0.3), every);
    assert!(!every.0.contains(&vec![doubtful]));
    let (chains, linked) = resolve(&ents, 0.8);
    assert!(chains.contains(&vec![doubtful]) && !linked.contains(&doubtful), "{chains:?} {linked:?}");
    // Entities over the same tokens are one mention, which the sure one has.
    ents.score[doubtful] = 1.0;
    ents.score[5] = 0.3;
    assert_eq!(resolve(&ents, 0.8), every);
    // Unless they share no text: then the token is the sure one's, though
    // the other is the first of the two.
    (ents.score[0], ents.score[5]) = (0.3, 1.0);
    ents.spans = respanned(&ents, &[(0, Span::new(0, 1)), (5, Span::new(1, 3))]);
    assert!(every.1.contains(&0), "a link to the token");
    let (mut chains, linked) = resolve(&ents, 0.8);
    chains.sort_unstable();
    assert_eq!(chains, by_itself(0, &every.0));
    assert!(linked.contains(&5) && !linked.contains(&0), "{linked:?}");
}

/// The spans of `ents`, with these in place of those of some entities.
fn respanned(ents: &Entities, new: &[(usize, Span)]) -> Spans<Entities> {
    let mut spans = Spans::new(ents.spans.view());
    for (ix, span) in ents.spans.iter() {
        spans.push(new.iter().find(|(e, _)| *e == ix.get()).map_or(span, |&(_, new)| new));
    }
    spans
}

/// `chains` in order, with `entity` in one of its own.
fn by_itself(entity: usize, chains: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let others = |chain: &Vec<usize>| chain.iter().copied().filter(|&e| e != entity).collect();
    let mut out: Vec<Vec<usize>> = chains.iter().map(others).collect();
    out.push(vec![entity]);
    out.sort_unstable();
    out
}

/// Two names in one token, as the words of GLiNER have `Paris-Berlin`, are
/// not one mention: the first is scored and the other is a chain of its own.
#[test]
fn names_of_one_token_that_share_no_text_are_not_one_mention() {
    let dir = bundle("coref-token", |m| m["heads"] = json!([coref_head(4)]));
    let doc = Document::new(TEXT);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = tokens(TEXT);
    let tagger = CorefTagger::open(&dir, None, &EncoderOptions::default()).unwrap();
    let resolve = |ents: &Entities| {
        let (groups, edges) = tagger.annotate((view, &toks, ents, None)).unwrap();
        let chains: Vec<Vec<usize>> = groups.iter().map(|(_, m)| m.iter().map(|e| e.get()).collect()).collect();
        let links: Vec<(usize, usize)> = edges.from.iter().zip(&edges.to).map(|(a, b)| (a.get(), b.get())).collect();
        (chains, links)
    };
    let every = resolve(&entities(&toks));
    // Entities 0 and 5 are over the token `Ann`: give each a part of it.
    let split = |zero: Span, five: Span| {
        let mut ents = entities(&toks);
        ents.spans = respanned(&ents, &[(0, zero), (5, five)]);
        resolve(&ents)
    };
    assert_eq!(split(Span::new(0, 2), Span::new(1, 3)), every, "they share a letter");
    let (mut chains, links) = split(Span::new(0, 1), Span::new(1, 3));
    chains.sort_unstable();
    assert_eq!(chains, by_itself(5, &every.0));
    assert!(links.iter().all(|&(from, to)| from != 5 && to != 5), "{links:?}");

    // So it is for the mention of four tokens, which is not scored: one more
    // entity with its text is in its chain, and one after it is not.
    let mut ents = entities(&toks);
    let long = ents.spans.get(Ix::new(3));
    let mut spans = respanned(&ents, &[(3, Span::new(long.start, long.start + 3))]);
    for span in [Span::new(long.start + 1, long.end), Span::new(long.start + 3, long.end)] {
        spans.push(span);
        ents.tokens.push(ents.tokens[3]);
        ents.kind.push(Tag(0));
        ents.score.push(1.0);
    }
    ents.spans = spans;
    let (chains, _) = resolve(&ents);
    assert!(chains.contains(&vec![3, 7]) && chains.contains(&vec![8]), "{chains:?}");
}
