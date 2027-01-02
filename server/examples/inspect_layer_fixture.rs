//! Writes the graphs the demo browser tests open: the named/default
//! positional token graph, when a second path is given, a graph with
//! entities and the relations between them, and, when a third is given,
//! one whose relations also join two mentions of one name.
use turbo_analysis::{Document, Ix, IxRange, Key, Provenance, Span, Spans, Tag, TagSet, ViewId};
use turbo_analysis_layers::{Entities, Sentences, Tokens};
use turbo_kserve::results::document::codecs;
use turbo_relation::Relations;

type Failure = Box<dyn std::error::Error>;

fn write(path: &str, doc: &Document) -> Result<(), Failure> {
    let graph = turbo_analysis::export::export(doc, codecs())?.to_bytes()?;
    std::fs::write(path, graph)?;
    Ok(())
}

/// `é 😀` with a default token on `é` and a `gold` token on `😀`.
fn tokens() -> Result<Document, Failure> {
    let mut doc = Document::new("é 😀");
    for (instance, span) in [("", Span::new(0, 2)), ("gold", Span::new(3, 7))] {
        let mut spans = Spans::new(ViewId::SOURCE);
        spans.push(span);
        doc.add(&Key::named(instance), Tokens { spans, sentence: None }, Provenance::by("browser-test"))?;
    }
    Ok(doc)
}

const RELATION_TEXT: &str = "Ada Lovelace worked for Charles Babbage in London. Babbage was born in London.";
/// The entities of [`RELATION_TEXT`]: byte span, token range, kind.
const ENTITIES: [(u32, u32, u32, u32, u16); 5] =
    [(0, 12, 0, 2, 0), (24, 39, 4, 6, 0), (43, 49, 7, 8, 1), (51, 58, 9, 10, 0), (71, 77, 13, 14, 1)];
/// The relations between them: subject, object, kind, score. The last
/// repeats the second between the same entities, with a lower score.
const RELATIONS: [(u32, u32, u16, f64); 4] = [(0, 1, 0, 0.9), (1, 2, 1, 0.75), (3, 4, 2, 0.5), (1, 4, 1, 0.6)];

/// The emoji takes four bytes and two UTF-16 units.
const LOOP_TEXT: &str = "😀 Ada met Ada in Rome. Ada taught Ada.";
const LOOP_ENTITIES: [(u32, u32, u32, u32, u16); 5] =
    [(5, 8, 0, 1, 0), (13, 16, 2, 3, 0), (20, 24, 4, 5, 1), (26, 29, 6, 7, 0), (37, 40, 8, 9, 0)];
/// Both directions of one kind between two mentions of Ada, another kind
/// between two others, and one relation to Rome.
const LOOP_RELATIONS: [(u32, u32, u16, f64); 4] = [(0, 1, 0, 0.9), (1, 0, 0, 0.7), (2, 0, 1, 0.8), (3, 4, 2, 0.6)];

fn spans<L>(all: impl IntoIterator<Item = (u32, u32)>) -> Spans<L> {
    let mut spans = Spans::new(ViewId::SOURCE);
    for (start, end) in all {
        spans.push(Span::new(start, end));
    }
    spans
}

/// Two sentences, three people and two places in five mentions, and four
/// relations, as a relation model would write them.
fn relations() -> Result<Document, Failure> {
    graph(RELATION_TEXT, [(0, 50), (51, 78)], &ENTITIES, &RELATIONS, &["works for", "located in", "born in"])
}

/// Two sentences with four mentions of one person and one place, and
/// relations between the person's mentions.
fn loops() -> Result<Document, Failure> {
    graph(LOOP_TEXT, [(0, 25), (26, 41)], &LOOP_ENTITIES, &LOOP_RELATIONS, &["knows", "hosts", "teaches"])
}

fn graph(
    text: &str,
    sentences: [(u32, u32); 2],
    entities: &[(u32, u32, u32, u32, u16)],
    relations: &[(u32, u32, u16, f64)],
    kinds: &[&str],
) -> Result<Document, Failure> {
    let mut doc = Document::new(text);
    let by = || Provenance::by("browser-test");
    doc.add(&Key::DEFAULT, Sentences { spans: spans(sentences) }, by())?;
    // A token per word and per full stop.
    let mut words = Vec::new();
    let mut start = None;
    for (i, c) in text.char_indices() {
        if c.is_alphanumeric() {
            start.get_or_insert(i as u32);
            continue;
        }
        if let Some(s) = start.take() {
            words.push((s, i as u32));
        }
        if c == '.' {
            words.push((i as u32, i as u32 + 1));
        }
    }
    doc.add(&Key::DEFAULT, Tokens { spans: spans(words), sentence: None }, by())?;
    doc.add(
        &Key::DEFAULT,
        Entities {
            spans: spans(entities.iter().map(|e| (e.0, e.1))),
            tokens: entities.iter().map(|e| IxRange::new(e.2, e.3)).collect(),
            kind: entities.iter().map(|e| Tag(e.4)).collect(),
            kinds: TagSet::new("entity", &["person", "location"]),
            score: vec![1.0; entities.len()],
        },
        by(),
    )?;
    let ends = |r: &(u32, u32, u16, f64)| {
        let (a, b) = (entities[r.0 as usize], entities[r.1 as usize]);
        (a.0.min(b.0), a.1.max(b.1))
    };
    doc.add(
        &Key::DEFAULT,
        Relations {
            spans: spans(relations.iter().map(ends)),
            subject: relations.iter().map(|r| Ix::new(r.0)).collect(),
            object: relations.iter().map(|r| Ix::new(r.1)).collect(),
            kind: relations.iter().map(|r| Tag(r.2)).collect(),
            kinds: TagSet::new("relation", kinds),
            score: relations.iter().map(|r| r.3).collect(),
        },
        by(),
    )?;
    Ok(doc)
}

fn main() -> Result<(), Failure> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("expected output graph path")?;
    write(&path, &tokens()?)?;
    if let Some(path) = args.next() {
        write(&path, &relations()?)?;
    }
    if let Some(path) = args.next() {
        write(&path, &loops()?)?;
    }
    Ok(())
}
