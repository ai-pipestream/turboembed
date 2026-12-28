//! Where a very long sentence is cut, and the one tree its pieces give.

use super::parser::{BiaffineParser, Work, tensors};
use super::pieces::{MAX_PARSE_WORDS, pieces};
use super::run::{Parse, parse_sequences};
use crate::manifest::{Biaffine, Decode, HeadKind, HeadSpec, Scheme, WordPooling};
use crate::status::INVALID_SHAPE;

const HIDDEN: usize = 6;
const N: usize = MAX_PARSE_WORDS;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            ((s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn parser(decode: Decode, labels: &[&str]) -> BiaffineParser {
    let spec = HeadSpec {
        name: "deps".into(),
        layer: "turboembed:dependencies".into(),
        kind: HeadKind::BiaffineParser,
        labels: labels.iter().map(|l| l.to_string()).collect(),
        scheme: Scheme::Tags,
        word_pooling: WordPooling::Mean,
        adapter: None,
        decode,
        biaffine: Some(Biaffine { arc: 5, rel: 3 }),
        pos_input: None,
        seen_lookup: None,
        hash_embed: None,
        language: None,
        seen: None,
        layer_mix: None,
        span: None,
        relation: None,
        coref: None,
        license_class: None,
        artifact: "weights-f32".into(),
        tensor_prefix: "heads.deps".into(),
    };
    let sizes: Vec<(String, u64)> =
        tensors(&spec, HIDDEN).into_iter().map(|(name, shape)| (name, shape.iter().product())).collect();
    let get = |name: &str| {
        let at = sizes.iter().position(|(s, _)| s == name)?;
        Some(values(at as u64 + 1, sizes[at].1 as usize))
    };
    BiaffineParser::from_tensors(&spec, HIDDEN, &get).unwrap()
}

/// `n` words, with the marks `at` these positions.
fn words(n: usize, at: &[(usize, &'static str)]) -> Vec<&'static str> {
    let mut out = vec!["word"; n];
    at.iter().for_each(|&(i, mark)| out[i] = mark);
    out
}

/// The sentence scored and decoded in one go, whatever its length.
fn whole(p: &BiaffineParser, features: &[f32]) -> Parse {
    let ids: Vec<u32> = (0..(features.len() / HIDDEN) as u32).collect();
    let (mut arcs, mut scores, mut work) = (Vec::new(), Vec::new(), Work::default());
    let (mut heads, mut relations) = (Vec::new(), Vec::new());
    let n = p.arcs(features, &ids, &mut arcs, &mut work).unwrap();
    p.decode(&arcs, n, &mut heads).unwrap();
    p.relations(&heads, &mut scores, &work).unwrap();
    p.relation_labels(&scores, n, &mut relations).unwrap();
    Parse { heads, relations }
}

/// Fails unless every word reaches the root and one word hangs from it.
fn assert_tree(heads: &[u32]) {
    assert_eq!(heads.iter().filter(|&&h| h == 0).count(), 1);
    // 0 not looked at, 1 on this walk, 2 reaches the root.
    let mut state = vec![0u8; heads.len() + 1];
    state[0] = 2;
    for start in 1..=heads.len() {
        let mut walk = Vec::new();
        let mut v = start;
        while state[v] == 0 {
            state[v] = 1;
            walk.push(v);
            v = heads[v - 1] as usize;
        }
        assert_eq!(state[v], 2, "word {v} is in a cycle");
        walk.into_iter().for_each(|v| state[v] = 2);
    }
}

#[test]
fn a_sentence_that_fits_is_one_piece_and_parsed_as_before() {
    for n in [0, 1, 2, N - 1, N] {
        assert_eq!(pieces(&words(n, &[])), std::slice::from_ref(&(0..n)), "{n} words");
    }
    let labels = ["root", "nsubj", "parataxis"];
    for decode in [Decode::Mst, Decode::Eisner] {
        let p = parser(decode, &labels);
        // Eisner's search takes seconds at the full length in a debug build.
        for n in if decode == Decode::Mst { vec![0, 1, 7, N] } else { vec![0, 1, 7, 90] } {
            let f = values(n as u64 + 40, n * HIDDEN);
            // Marks in it do not matter.
            let words: Vec<&str> = (0..n).map(|i| if i % 9 == 8 { "." } else { "word" }).collect();
            assert_eq!(parse_sequences(&p, std::slice::from_ref(&f), &[words]).unwrap(), [whole(&p, &f)], "{n} words");
        }
    }
}

#[test]
fn a_longer_one_is_cut_after_a_mark_that_ends_a_sentence_or_a_part_of_one() {
    let first = |n: usize, marks: &[(usize, &'static str)]| pieces(&words(n, marks))[0].end;
    let (half, n) = (N / 2, 3 * N);
    assert_eq!(first(n, &[]), N, "no mark: as many words as fit");
    assert_eq!(first(n, &[(400, "."), (500, "?"), (600, ",")]), 501, "the end of a sentence before a comma");
    assert_eq!(first(n, &[(400, ","), (500, ")"), (600, "(")]), 501, "not after an opening bracket");
    assert_eq!(first(n, &[(half - 2, "."), (half - 1, ",")]), half, "a piece has half the words at least");
    assert_eq!(first(n, &[(N - 1, "!")]), N);
    assert_eq!(first(n, &[(N, "!")]), N);
    assert_eq!(first(n, &[(400, "3."), (500, "..."), (600, "Mr.")]), 501, "marks alone");
    // The last piece is no crumb.
    assert_eq!(pieces(&words(N + 1, &[])), [0..N + 1 - N / 4, N + 1 - N / 4..N + 1]);
    assert_eq!(pieces(&words(N + 1, &[(N - 1, ".")])), [0..N + 1 - N / 4, N + 1 - N / 4..N + 1]);
}

#[test]
fn the_pieces_cover_every_word_once_and_none_is_too_long() {
    for n in (N..N + 5).chain([2 * N - 1, 2 * N, 2 * N + 1, 5000, 100_000]) {
        for every in [2, 9, 700, usize::MAX] {
            let words: Vec<&str> = (1..=n).map(|i| if i % every == 0 { ";" } else { "word" }).collect();
            let pieces = pieces(&words);
            assert_eq!((pieces[0].start, pieces.last().unwrap().end), (0, n));
            assert!(pieces.windows(2).all(|w| w[0].end == w[1].start));
            let least = if n > N { N / 4 } else { n };
            assert!(
                pieces.iter().all(|p| (least..=N).contains(&p.len())),
                "{n} words, a mark every {every}: {pieces:?}"
            );
        }
    }
}

#[test]
fn the_pieces_are_parsed_alone_and_joined_at_the_first_root() {
    let n = 2 * N + 100;
    let f = values(9, n * HIDDEN);
    let words = words(n, &[(599, "."), (1099, ",")]);
    assert_eq!(pieces(&words), [0..600, 600..1100, 1100..n]);
    // With the label for it, and with neither that nor another to choose from.
    for labels in [&["root", "nsubj", "parataxis", "obj"][..], &["root", "nsubj"]] {
        let p = parser(Decode::Mst, labels);
        let got = parse_sequences(&p, std::slice::from_ref(&f), std::slice::from_ref(&words)).unwrap().remove(0);
        assert_eq!((got.heads.len(), got.relations.len()), (n, n));
        assert_tree(&got.heads);
        let first_root = got.heads.iter().position(|&h| h == 0).unwrap() as u32 + 1;
        let joined = if labels.len() == 4 { 2 } else { 1 };
        for piece in pieces(&words) {
            let mut want = whole(&p, &f[piece.start * HIDDEN..piece.end * HIDDEN]);
            for (h, r) in want.heads.iter_mut().zip(&mut want.relations) {
                match (*h, piece.start) {
                    (0, 0) => {}
                    (0, _) => (*h, *r) = (first_root, joined),
                    _ => *h += piece.start as u32,
                }
            }
            assert_eq!(got.heads[piece.clone()], want.heads);
            assert_eq!(got.relations[piece], want.relations);
        }
    }
}

#[test]
fn features_and_forms_must_be_of_the_same_words() {
    let p = parser(Decode::Mst, &["root", "nsubj"]);
    let code = |features: Vec<f32>, n: usize| parse_sequences(&p, &[features], &[words(n, &[])]).unwrap_err().code;
    assert_eq!(code(vec![0.0; 2 * HIDDEN], 3), INVALID_SHAPE);
    for len in [0, N * HIDDEN, (N + 1) * HIDDEN + 1, 2 * (N + 1) * HIDDEN] {
        assert_eq!(code(vec![0.0; len], N + 1), INVALID_SHAPE, "{len} values");
    }
    assert_eq!(parse_sequences(&p, &[], &[vec!["word"]]).unwrap_err().code, INVALID_SHAPE);
}
