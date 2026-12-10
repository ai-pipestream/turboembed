//! Count token-index and chunk-end lookups in ProjectChunks' term stacks and
//! drift curve. Work outside those two sites is not counted.
//! Each test thread measures only the projection it runs.
use std::cell::Cell;

use turbo_analysis::export::export;
use turbo_analysis::{Document, Key, Provenance, Span, Spans, ViewId};
use turbo_analysis_layers::{Chunks, Cut, Sentences, Tokens};

use super::project_chunks;
use crate::proto::result::{OffsetMode, ProjectChunksRequest};
use crate::results::document::codecs;

thread_local! {
    static TOKENS: Cell<usize> = const { Cell::new(0) };
    static CHUNKS: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn visit_tokens(count: usize) {
    TOKENS.set(TOKENS.get().checked_add(count).expect("token visit counter overflow"));
}

pub(super) fn visit_chunks(count: usize) {
    CHUNKS.set(CHUNKS.get().checked_add(count).expect("chunk visit counter overflow"));
}

/// `n` one-byte tokens "a" separated by spaces, one sentence and one
/// level-0 chunk per four tokens.
fn wide_document(n: u32) -> Document {
    let text: String = (0..n).map(|_| "a ").collect();
    let mut d = Document::new(text);
    let (mut s, mut c, mut t) = (Spans::new(ViewId::SOURCE), Spans::new(ViewId::SOURCE), Spans::new(ViewId::SOURCE));
    for i in 0..n {
        t.push(Span::new(2 * i, 2 * i + 1));
    }
    for g in 0..n / 4 {
        s.push(Span::new(8 * g, 8 * g + 7));
        c.push(Span::new(8 * g, 8 * g + 7));
    }
    let units = (n / 4) as usize;
    d.add(&Key::DEFAULT, Sentences { spans: s }, Provenance::by("review-fixture")).unwrap();
    d.add(&Key::DEFAULT, Tokens { spans: t, sentence: None }, Provenance::by("review-fixture")).unwrap();
    let chunks = Chunks {
        spans: c,
        level: vec![0; units],
        parent: vec![None; units],
        sentences: (0..units as u32).map(|g| turbo_analysis::IxRange::new(g, g + 1)).collect(),
        cut: (0..units).map(|g| if g == 0 { Cut::DocumentStart } else { Cut::Sentence }).collect(),
        cost: vec![0; units],
        model_tokens: vec![4; units],
        over_budget: vec![false; units],
        prompt_overhead: 0,
    };
    d.add(&Key::DEFAULT, chunks, Provenance::by("review-fixture")).unwrap();
    d
}

#[test]
fn term_stacks_scale_with_the_document_not_its_square() {
    for n in [4_usize, 4_000, 32_000] {
        let groups = n / 4;
        let req = ProjectChunksRequest {
            graph: export(&wide_document(n as u32), codecs()).unwrap().to_bytes().unwrap(),
            offsets: OffsetMode::Utf8 as i32,
            include_drift_curve: true,
            ..Default::default()
        };
        TOKENS.set(0);
        CHUNKS.set(0);
        let out = project_chunks(&req).unwrap();
        let (tokens, chunks) = (TOKENS.get(), CHUNKS.get());
        eprintln!("{n} tokens: {tokens} token visits, {chunks} chunk visits");

        // Allow up to two probes per level to accommodate different
        // binary search implementations.
        let search = |entries: usize| 2 * (entries.ilog2() as usize + 1);
        // Index each token once and read it for its chunk and the document.
        // Each lookup (one per chunk, one for the document) probes the index
        // at least once, so a start search that skips the counted reads
        // falls below the floor. It needs at most a logarithmic search and
        // one lookahead.
        let lookups = groups + 1;
        let token_floor = 3 * n + lookups;
        let token_limit = 3 * n + lookups * (search(n) + 1);
        assert!(
            (token_floor..=token_limit).contains(&tokens),
            "{n} tokens: {tokens} visits, expected {token_floor}..={token_limit}"
        );
        // Index each chunk once and search the sorted ends once per sentence.
        let chunk_limit = groups * (1 + search(groups));
        assert!((2 * groups..=chunk_limit).contains(&chunks), "{groups} chunks: {chunks} visits, limit {chunk_limit}");

        assert_eq!(out.document_term_stack.unwrap().total_frequency, n as u64);
        assert_eq!(out.chunk_term_stacks.len(), groups);
        let gaps = out.drift_curve.unwrap().gaps;
        assert_eq!(gaps.len(), groups);
        for (i, (stack, gap)) in out.chunk_term_stacks.iter().zip(gaps).enumerate() {
            let start = 8 * i as u32;
            assert_eq!(stack.unit, i as u32);
            assert_eq!(stack.total_frequency, 4);
            assert_eq!(stack.segments[0].occ_start, [start, start + 2, start + 4, start + 6]);
            assert!(gap.is_chunk_cut);
            assert_eq!(gap.gap_offset, start + 7);
        }
    }
}
