//! A parse of any length is chunked in time close to linear in its tokens:
//! a caller can hold a lock for as long as one document takes.

use std::time::{Duration, Instant};

use turbo_phrase_chunker::{ChunkKind, derive};

/// Far above what one pass over the tokens needs in a debug build, far below
/// what a scan of the parse for each of its tokens needs.
const DEADLINE: Duration = Duration::from_secs(60);

#[test]
fn a_verb_group_asks_the_noun_chunks_beside_it_not_all_of_them() {
    // `Busbar converts voltage`, sentence after sentence.
    let sentences = 150_000;
    let n = 3 * sentences;
    let tags: Vec<&str> = ["NOUN", "VERB", "NOUN"].repeat(sentences);
    let rels: Vec<&str> = ["nsubj", "root", "obj"].repeat(sentences);
    let words: Vec<&str> = ["Busbar", "converts", "voltage"].repeat(sentences);
    let heads: Vec<Option<usize>> = (0..n).map(|i| (i % 3 != 1).then_some(i - i % 3 + 1)).collect();

    let started = Instant::now();
    let chunks = derive(&tags, &heads, &rels, &words);
    let took = started.elapsed();

    assert_eq!(chunks.len(), n, "every token is a chunk of its own");
    for (i, c) in chunks.iter().enumerate() {
        let kind = if i % 3 == 1 { ChunkKind::Verb } else { ChunkKind::Noun };
        assert_eq!((c.start, c.end, c.head, c.kind), (i, i + 1, i, kind));
    }
    assert!(took < DEADLINE, "{n} tokens took {took:?}");
}

#[test]
fn a_noun_with_very_many_modifiers_takes_each_of_them_once() {
    // One head, and every other token a `compound` of it.
    let n = 200_000;
    let tags = vec!["NOUN"; n];
    let words = vec!["relay"; n];
    for head in [0, n / 2, n - 1] {
        let heads: Vec<Option<usize>> = (0..n).map(|i| (i != head).then_some(head)).collect();
        let rels: Vec<&str> = (0..n).map(|i| if i == head { "root" } else { "compound" }).collect();

        let started = Instant::now();
        let chunks = derive(&tags, &heads, &rels, &words);
        let took = started.elapsed();

        let [chunk] = &chunks[..] else { panic!("{} chunks for the head at {head}", chunks.len()) };
        assert_eq!((chunk.start, chunk.end, chunk.head, chunk.kind), (0, n, head, ChunkKind::Noun));
        assert!(took < DEADLINE, "{n} modifiers of the head at {head} took {took:?}");
    }
}

#[test]
fn a_chain_of_modifiers_is_followed_to_its_end() {
    // Each token is a `compound` of the next one, and the last is the head.
    let n = 200_000;
    let tags = vec!["NOUN"; n];
    let words = vec!["relay"; n];
    let heads: Vec<Option<usize>> = (0..n).map(|i| (i + 1 < n).then_some(i + 1)).collect();
    let rels: Vec<&str> = (0..n).map(|i| if i + 1 < n { "compound" } else { "root" }).collect();

    let started = Instant::now();
    let chunks = derive(&tags, &heads, &rels, &words);
    let took = started.elapsed();

    let [chunk] = &chunks[..] else { panic!("{} chunks", chunks.len()) };
    assert_eq!((chunk.start, chunk.end, chunk.head, chunk.kind), (0, n, n - 1, ChunkKind::Noun));
    assert!(took < DEADLINE, "a chain of {n} took {took:?}");
}

/// `(tag, head, relation)` rows to `(start, end, kind)` chunks.
fn spans(rows: &[(&str, Option<usize>, &str)]) -> Vec<(usize, usize, &'static str)> {
    let tags: Vec<&str> = rows.iter().map(|r| r.0).collect();
    let heads: Vec<Option<usize>> = rows.iter().map(|r| r.1).collect();
    let rels: Vec<&str> = rows.iter().map(|r| r.2).collect();
    let words = vec!["word"; rows.len()];
    derive(&tags, &heads, &rels, &words).into_iter().map(|c| (c.start, c.end, c.kind.label())).collect()
}

#[test]
fn a_verb_group_stays_between_noun_chunks_and_goes_where_it_meets_one() {
    // noun, verb with its auxiliary, noun: three chunks.
    let apart = [("NOUN", Some(2), "nsubj"), ("AUX", Some(2), "aux"), ("VERB", None, "root"), ("NOUN", Some(2), "obj")];
    assert_eq!(spans(&apart), [(0, 1, "NP"), (1, 3, "VP"), (3, 4, "NP")]);

    // An odd parse: the auxiliary is tagged a noun, so it is a noun chunk and
    // the verb group that would take it in meets that chunk. The later verb,
    // past the last noun chunk, keeps its group.
    let meeting = [
        ("NOUN", Some(2), "nsubj"),
        ("NOUN", Some(2), "aux"),
        ("VERB", None, "root"),
        ("NOUN", Some(2), "obj"),
        ("AUX", Some(5), "aux"),
        ("VERB", Some(2), "conj"),
    ];
    assert_eq!(spans(&meeting), [(0, 1, "NP"), (1, 2, "NP"), (3, 4, "NP"), (4, 6, "VP")]);

    // The same with the noun-tagged auxiliary after its verb.
    let after =
        [("NOUN", Some(1), "nsubj"), ("VERB", None, "root"), ("NOUN", Some(1), "aux"), ("NOUN", Some(1), "obj")];
    assert_eq!(spans(&after), [(0, 1, "NP"), (2, 3, "NP"), (3, 4, "NP")]);
}
