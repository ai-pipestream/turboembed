//! Per-document lookups built once and queried per occurrence, so ingesting a
//! document costs about `n log n` in its tokens, sentences, links and PII
//! mentions instead of a scan of every layer for every candidate.

use turbo_analysis::Span;

/// Answers whether any span of a set contains a given span.
#[derive(Clone, Debug, Default)]
pub struct SpanCover {
    /// Spans sorted by start.
    starts: Vec<u32>,
    /// Largest end among the spans up to and including the same position in `starts`.
    reach: Vec<u32>,
}

impl SpanCover {
    /// Builds the cover from spans in any order.
    pub fn new(spans: impl IntoIterator<Item = Span>) -> Self {
        let mut sorted: Vec<Span> = spans.into_iter().collect();
        sorted.sort_unstable();
        let mut reach = Vec::with_capacity(sorted.len());
        let mut furthest = 0;
        for span in &sorted {
            furthest = span.end.max(furthest);
            reach.push(furthest);
        }
        Self { starts: sorted.iter().map(|s| s.start).collect(), reach }
    }

    /// Whether one of the spans contains all of `span`.
    pub fn contains(&self, span: Span) -> bool {
        let starting_before = self.starts.partition_point(|&start| start <= span.start);
        starting_before > 0 && self.reach[starting_before - 1] >= span.end
    }
}

/// Spans merged into sorted intervals that share no byte.
#[derive(Clone, Debug, Default)]
pub(super) struct MergedSpans(Vec<Span>);

impl MergedSpans {
    /// Merges `spans`, given in any order. Empty spans cover nothing and are dropped.
    pub(super) fn new(mut spans: Vec<Span>) -> Self {
        spans.retain(|s| !s.is_empty());
        spans.sort_unstable();
        let mut merged: Vec<Span> = Vec::with_capacity(spans.len());
        for span in spans {
            match merged.last_mut() {
                Some(last) if span.start <= last.end => last.end = last.end.max(span.end),
                _ => merged.push(span),
            }
        }
        Self(merged)
    }

    /// Whether `span` shares a byte with any of the merged spans.
    pub(super) fn overlaps(&self, span: Span) -> bool {
        let at = self.0.partition_point(|m| m.end <= span.start);
        self.0.get(at).is_some_and(|m| m.start < span.end)
    }
}

/// Sentences in text order that share no byte, for finding the one around a term.
#[derive(Clone, Debug, Default)]
pub(super) struct SentenceWindows(Vec<Span>);

impl SentenceWindows {
    /// Orders `sentences`. Where two overlap, the later one starts at the end of the earlier one.
    pub(super) fn new(mut sentences: Vec<Span>) -> Self {
        sentences.sort_unstable();
        let mut windows: Vec<Span> = Vec::with_capacity(sentences.len());
        for sentence in sentences {
            let start = windows.last().map_or(sentence.start, |last| sentence.start.max(last.end));
            if start < sentence.end {
                windows.push(Span::new(start, sentence.end));
            }
        }
        Self(windows)
    }

    /// The first sentence that shares a byte with `term`: the one holding it, or the one it starts in.
    pub(super) fn around(&self, term: Span) -> Option<Span> {
        let at = self.0.partition_point(|s| s.end <= term.start);
        self.0.get(at).copied().filter(|s| s.start < term.end)
    }
}

/// Rows of a layer grouped by their exact span.
#[derive(Clone, Debug, Default)]
pub(super) struct RowsBySpan(Vec<(Span, usize)>);

impl RowsBySpan {
    /// Indexes rows by the span each one stands on, in row order.
    pub(super) fn new(spans: impl IntoIterator<Item = Span>) -> Self {
        let mut rows: Vec<(Span, usize)> = spans.into_iter().enumerate().map(|(row, span)| (span, row)).collect();
        rows.sort_unstable();
        Self(rows)
    }

    /// Rows standing exactly on `a` or `b`, in row order and each once.
    pub(super) fn at_either(&self, a: Span, b: Span) -> Vec<usize> {
        let mut rows: Vec<usize> = self.at(a).collect();
        if a != b {
            rows.extend(self.at(b));
            rows.sort_unstable();
        }
        rows
    }

    fn at(&self, span: Span) -> impl Iterator<Item = usize> + '_ {
        let first = self.0.partition_point(|&(s, _)| s < span);
        self.0[first..].iter().take_while(move |&&(s, _)| s == span).map(|&(_, row)| row)
    }
}

/// What the dependency layer says about each token, read from `heads` and `rels` in one pass.
#[derive(Clone, Debug, Default)]
pub(super) struct DependencyIndex {
    /// `[lo, hi)` from the first to the last nominal modifier of each token, the token included.
    noun_phrase: Vec<(usize, usize)>,
    /// Whether each token has a copula child (`is` in `a busbar is a conductor`).
    has_copula: Vec<bool>,
    /// `(predicate, subject)` token pairs, sorted.
    subjects: Vec<(usize, usize)>,
}

impl DependencyIndex {
    /// Reads every token's relation to its head. A head outside the table is no head.
    pub(super) fn new(heads: &[Option<usize>], rels: &[&str]) -> Self {
        let mut index = Self {
            noun_phrase: (0..heads.len()).map(|i| (i, i + 1)).collect(),
            has_copula: vec![false; heads.len()],
            subjects: Vec::new(),
        };
        for (child, (head, rel)) in heads.iter().zip(rels).enumerate() {
            let Some(head) = head.filter(|&h| h < heads.len()) else { continue };
            match base_rel(rel) {
                "compound" | "amod" | "flat" | "nummod" => {
                    let (lo, hi) = &mut index.noun_phrase[head];
                    *lo = child.min(*lo);
                    *hi = (child + 1).max(*hi);
                }
                "cop" => index.has_copula[head] = true,
                "nsubj" | "nsubjpass" => index.subjects.push((head, child)),
                _ => {}
            }
        }
        index.subjects.sort_unstable();
        index
    }

    /// Token range of the noun phrase headed by `token`.
    pub(super) fn noun_phrase(&self, token: usize) -> Option<(usize, usize)> {
        self.noun_phrase.get(token).copied()
    }

    /// Whether `token` is the predicate of a copula.
    pub(super) fn has_copula(&self, token: usize) -> bool {
        self.has_copula.get(token).copied().unwrap_or(false)
    }

    /// Subjects of `predicate`, in token order.
    pub(super) fn subjects(&self, predicate: usize) -> impl Iterator<Item = usize> + '_ {
        let first = self.subjects.partition_point(|&(p, _)| p < predicate);
        self.subjects[first..].iter().take_while(move |&&(p, _)| p == predicate).map(|&(_, subject)| subject)
    }
}

/// The relation without its subtype: `nsubj` for `nsubj:pass`.
pub(super) fn base_rel(rel: &str) -> &str {
    rel.split(':').next().unwrap_or(rel)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reproducible values below a bound, from a linear congruential generator.
    struct Draw(u64);

    impl Draw {
        fn below(&mut self, bound: usize) -> usize {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as usize % bound
        }

        /// Up to 11 spans within 40 bytes, empty ones included.
        fn spans(&mut self) -> Vec<Span> {
            (0..self.below(12))
                .map(|_| {
                    let start = self.below(36) as u32;
                    Span::new(start, start + self.below(5) as u32)
                })
                .collect()
        }
    }

    fn every_term() -> impl Iterator<Item = Span> {
        (0..40).flat_map(|start| (1..=6).map(move |len| Span::new(start, start + len)))
    }

    #[test]
    fn covers_and_merged_spans_answer_as_a_scan_does() {
        let mut draw = Draw(7);
        for _ in 0..2_000 {
            let spans = draw.spans();
            let (cover, merged) = (SpanCover::new(spans.iter().copied()), MergedSpans::new(spans.clone()));
            for term in every_term() {
                assert_eq!(cover.contains(term), spans.iter().any(|s| s.contains(term)), "{spans:?} {term:?}");
                let shares = |s: &Span| !s.is_empty() && s.start < term.end && term.start < s.end;
                assert_eq!(merged.overlaps(term), spans.iter().any(shares), "{spans:?} {term:?}");
            }
        }
    }

    #[test]
    fn the_sentence_around_a_term_is_the_first_that_holds_or_touches_it() {
        let mut draw = Draw(11);
        for _ in 0..2_000 {
            // Sentences with gaps between them, in text order.
            let mut at = 0;
            let sentences: Vec<Span> = (0..draw.below(8))
                .map(|_| {
                    let start = at + draw.below(3) as u32;
                    at = start + 1 + draw.below(7) as u32;
                    Span::new(start, at)
                })
                .collect();
            let windows = SentenceWindows::new(sentences.iter().rev().copied().collect());
            for term in every_term() {
                let holding = sentences.iter().find(|s| s.contains(term));
                let touching = sentences.iter().find(|s| s.start < term.end && term.start < s.end);
                assert_eq!(windows.around(term), holding.or(touching).copied(), "{sentences:?} {term:?}");
            }
        }
    }

    #[test]
    fn overlapping_sentences_are_cut_where_the_earlier_one_ends() {
        let windows = SentenceWindows::new(vec![Span::new(8, 20), Span::new(0, 10), Span::new(2, 6)]);
        assert_eq!(windows.around(Span::new(3, 5)), Some(Span::new(0, 10)));
        assert_eq!(windows.around(Span::new(12, 14)), Some(Span::new(10, 20)));
        assert_eq!(windows.around(Span::new(20, 22)), None);
    }

    #[test]
    fn rows_come_back_by_span_in_row_order() {
        let mut draw = Draw(13);
        for _ in 0..2_000 {
            let spans = draw.spans();
            let index = RowsBySpan::new(spans.iter().copied());
            for _ in 0..20 {
                let pick = |at: usize| spans.get(at).copied().unwrap_or(Span::new(39, 40));
                let (a, b) = (pick(draw.below(12)), pick(draw.below(12)));
                let scanned: Vec<usize> = (0..spans.len()).filter(|&i| spans[i] == a || spans[i] == b).collect();
                assert_eq!(index.at_either(a, b), scanned, "{spans:?} {a:?} {b:?}");
            }
        }
    }

    #[test]
    fn dependencies_answer_as_a_scan_of_the_columns_does() {
        const RELS: [&str; 9] =
            ["nsubj", "nsubj:pass", "cop", "compound", "amod", "flat:name", "nummod", "det", "appos"];
        let mut draw = Draw(17);
        for _ in 0..2_000 {
            let n = 1 + draw.below(12);
            // Heads one past the table stand for a wire row whose head was deleted.
            let heads: Vec<Option<usize>> = (0..n).map(|_| Some(draw.below(n + 2)).filter(|&h| h <= n)).collect();
            let rels: Vec<&str> = (0..n).map(|_| RELS[draw.below(RELS.len())]).collect();
            let index = DependencyIndex::new(&heads, &rels);
            for token in 0..n {
                let children = |wanted: &[&str]| -> Vec<usize> {
                    (0..n).filter(|&c| heads[c] == Some(token) && wanted.contains(&base_rel(rels[c]))).collect()
                };
                let modifiers = children(&["compound", "amod", "flat", "nummod"]);
                let lo = modifiers.first().map_or(token, |&first| token.min(first));
                let hi = modifiers.last().map_or(token, |&last| token.max(last)) + 1;
                assert_eq!(index.noun_phrase(token), Some((lo, hi)), "{heads:?} {rels:?} {token}");
                assert_eq!(index.has_copula(token), !children(&["cop"]).is_empty());
                assert_eq!(index.subjects(token).collect::<Vec<_>>(), children(&["nsubj", "nsubjpass"]));
            }
        }
    }
}
