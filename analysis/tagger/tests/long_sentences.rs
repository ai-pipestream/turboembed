//! Sentences of any length are parsed: one tree with one root, every token
//! in it, in time and memory that grow with the words and no faster. A text
//! without sentence breaks, such as a page of JSON, is one sentence.

mod common;

use std::time::{Duration, Instant};

use common::*;
use turbo::head::run::MAX_PARSE_WORDS;
use turbo_analysis::{Annotator, Document, Key, Span, Spans, View, ViewId};
use turbo_analysis_embed::EncoderOptions;
use turbo_analysis_layers::{Dependencies, PosTags, Tokens, Words};
use turbo_tagger::{DependencyParser, MultiTask};

/// The time a parse may take: many times what a debug build needs. Without
/// a limit on the words of one parse the texts here took 13 s to over 90 s,
/// or stopped the process for memory.
const TIME: Duration = Duration::from_secs(60);

/// The most memory the process may ever have held, in KiB.
const MEMORY: u64 = 1 << 20;

/// The runs of letters and digits, as the search tokens are.
fn search_tokens(text: &str) -> Tokens {
    let mut spans = Spans::new(ViewId::SOURCE);
    let mut start = None;
    for (i, c) in text.char_indices().chain([(text.len(), ' ')]) {
        match (c.is_alphanumeric(), start) {
            (true, None) => start = Some(i),
            (false, Some(from)) => {
                spans.push(Span::new(from as u32, i as u32));
                start = None;
            }
            _ => {}
        }
    }
    Tokens { spans, sentence: None }
}

/// The peak resident memory of this process, in KiB, where the system tells.
fn peak_memory() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?;
    line.split_whitespace().next()?.parse().ok()
}

/// Parses `text` as one sentence of `tokens` tokens and `words` words, the
/// marks counted, by the parser alone and beside a tagger.
fn parse(name: &str, text: &str, tokens: usize, words: usize) {
    let dir = bundle(name, |_| {});
    let doc = Document::new(text);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = search_tokens(text);
    assert_eq!(toks.spans.len(), tokens);
    assert_eq!(Words::from_tokens_and_marks(text, &toks).unwrap().tokens.len(), words);
    assert!(words > MAX_PARSE_WORDS);

    let o = EncoderOptions::default();
    let parser = DependencyParser::open(&dir, None, &o).unwrap();
    let multi = MultiTask::<(PosTags, Dependencies<Tokens>)>::open(&dir, &[None, None], &o).unwrap();
    let start = Instant::now();
    let (alone,) = parser.annotate((view, &toks, None, None)).unwrap();
    let (_, beside) = multi.annotate((view, &toks, None, None)).unwrap();
    let took = start.elapsed();
    for deps in [&alone, &beside] {
        // Every token has a row, no arc leaves the tokens, and there is no cycle.
        deps.check_forest().unwrap();
        assert_eq!((deps.head.len(), deps.relation.len()), (tokens, tokens));
        assert_eq!(deps.head.iter().filter(|h| h.is_none()).count(), 1, "one root");
    }
    assert_eq!((&alone.head, &alone.relation), (&beside.head, &beside.relation));
    assert!(took < TIME, "{took:?} for {words} words");
    if let Some(peak) = peak_memory() {
        assert!(peak < MEMORY, "{peak} KiB for {words} words");
    }
}

#[test]
fn five_thousand_words_without_a_mark() {
    let text = vec!["Ann met Bob fed the dog and slept"; 625].join(" ");
    parse("long-plain", &text, 5000, 5000);
}

#[test]
fn a_sentence_with_almost_as_many_marks_as_tokens() {
    let text = vec!["Ann, met; Bob: fed (the) dog - and slept!"; 120].join(" ");
    parse("long-marks", &text, 960, 1800);
}

#[test]
fn forty_lines_of_json() {
    let text = vec![r#"{"name": "Ann", "pets": ["dog", "cat"], "age": 30}"#; 40].join("\n");
    parse("long-json", &text, 280, 1160);
}
