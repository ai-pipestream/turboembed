//! Syntax-aware sub-sentence clause boundaries (`Cut::Clause`) for splitting
//! over-budget sentences before falling back to raw token windows.
//!
//! When a single sentence exceeds `Budget::max`, `Chunker` marks it
//! `over_budget`. When `ClauseCuts` (written by `ClauseBoundaries`) is present
//! on the document, `Chunker` splits that over-budget sentence in two stages:
//! 1. **Syntactic clause DP**: runs `segment` over the sentence's candidate
//!    clauses derived from `Dependencies<Tokens>` (`parataxis`, `conj`,
//!    `advcl`, `ccomp`, `acl:relcl`, `acl`, `csubj`, `xcomp`), constituency
//!    `Phrases` (`S`, `SBAR`, `SBARQ`, `SINV`, `SQ`), shallow `PhraseChunks`,
//!    and clause-separating punctuation/coordinators.
//! 2. **Token-window fallback DP**: if an individual clause (or a sentence with
//!    no syntactic clause boundaries) still exceeds `Budget::max`, runs
//!    `segment` over the tokens of that clause, preferring phrase boundaries
//!    over mid-phrase token cuts.

mod detect;
mod punctuation;

use std::ops::Range;

use turbo_analysis::{Anchor, Annotator, Bound, Error, Fnv1a, Ix, Layer, Refs, Span, View};
use turbo_analysis_layers::{Chunks, Cut, Dependencies, PhraseChunks, Phrases, PosTags, Sentences, Tokens};

use crate::{Budget, Lengths, Row, RunCx, no_term, saturate, segment};
use detect::build_sentence_cuts;

/// Boundary costs in `Boundaries::UNIT`s for sub-sentence cuts inside an
/// over-budget sentence.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ClauseCosts {
    /// Coordinate, parataxis, or top-level `S` clause boundary.
    pub clause: i32,
    /// Subordinate, complement, or relative clause boundary (`advcl`, `ccomp`,
    /// `acl:relcl`, `SBAR`).
    pub subordinate: i32,
    /// Phrase chunk, constituent, or comma boundary used when falling back
    /// inside an over-long clause.
    pub phrase: i32,
    /// Ordinary token boundary used when falling back inside an over-long
    /// clause or phrase.
    pub token: i32,
}

impl Default for ClauseCosts {
    fn default() -> Self {
        let u = turbo_analysis_layers::Boundaries::UNIT;
        Self { clause: u * 5 / 10, subordinate: u * 6 / 10, phrase: u * 8 / 10, token: u * 12 / 10 }
    }
}

/// What kind of sub-sentence break lies after token `k` of a sentence.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ClauseBreak {
    /// A syntactic clause boundary with its cut cost.
    Clause(i32),
    /// A phrase or punctuation boundary with its fallback cut cost.
    Phrase(i32),
    /// An ordinary token boundary with its fallback cut cost.
    Token(i32),
    /// Adjacent tokens overlap in bytes (`tok[k].end > tok[k + 1].start`), so
    /// no cut may fall between them.
    Held,
}

impl ClauseBreak {
    /// Returns the cost of cutting at this token gap when used as a fallback
    /// token boundary, or `None` if `Held`.
    pub fn fallback_cost(self) -> Option<i32> {
        match self {
            ClauseBreak::Clause(c) | ClauseBreak::Phrase(c) | ClauseBreak::Token(c) => Some(c),
            ClauseBreak::Held => None,
        }
    }

    pub(super) fn rank(self) -> u8 {
        match self {
            ClauseBreak::Held => 4,
            ClauseBreak::Clause(_) => 3,
            ClauseBreak::Phrase(_) => 2,
            ClauseBreak::Token(_) => 1,
        }
    }

    pub(super) fn upgrade(&mut self, next: ClauseBreak) {
        if *self == ClauseBreak::Held {
            return;
        }
        match (*self, next) {
            (ClauseBreak::Clause(a), ClauseBreak::Clause(b)) => *self = ClauseBreak::Clause(a.min(b)),
            (ClauseBreak::Phrase(a), ClauseBreak::Phrase(b)) => *self = ClauseBreak::Phrase(a.min(b)),
            (ClauseBreak::Token(a), ClauseBreak::Token(b)) => *self = ClauseBreak::Token(a.min(b)),
            _ if next.rank() > self.rank() => *self = next,
            _ => {}
        }
    }
}

/// Candidate clause and token cut points for one sentence.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SentenceClauseCuts {
    /// Token spans in the sentence's view, clamped to the sentence span.
    pub tokens: Vec<Span>,
    /// Break after each token (`breaks.len() == tokens.len().saturating_sub(1)`).
    pub breaks: Vec<ClauseBreak>,
    /// For non-whitespace text omitted by the tokenizer: the token index on the left
    /// and the whitespace interval between the two chunk spans. Other gaps
    /// use the end of the left token and the start of the right token.
    pub cut_gaps: Vec<(usize, Span)>,
    /// Optional whitespace cuts before isolated operators whose preferred cut is after them.
    pub alternate_gaps: Vec<(usize, Span)>,
}

/// Sub-sentence clause cut candidates aligned to [`Sentences`] (`turbo:clause-cuts`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClauseCuts {
    pub sentences: Vec<SentenceClauseCuts>,
}

impl turbo_analysis::Layer for ClauseCuts {
    const ID: &'static str = "turbo:clause-cuts";

    fn anchor() -> Anchor {
        Anchor::aligned::<Sentences>()
    }

    fn len(&self) -> usize {
        self.sentences.len()
    }

    fn check(&self) -> Result<(), String> {
        for (i, s) in self.sentences.iter().enumerate() {
            if s.breaks.len() != s.tokens.len().saturating_sub(1) {
                return Err(format!("sentence {i} has {} breaks for {} tokens", s.breaks.len(), s.tokens.len()));
            }
            if !s.cut_gaps.windows(2).all(|p| p[0].0 < p[1].0)
                || s.cut_gaps.iter().any(|&(k, gap)| {
                    k >= s.breaks.len()
                        || s.breaks[k] == ClauseBreak::Held
                        || gap.start < s.tokens[k].end
                        || gap.start > gap.end
                        || gap.end > s.tokens[k + 1].start
                })
            {
                return Err(format!("sentence {i} has invalid punctuation gap offsets"));
            }
            if !s.alternate_gaps.windows(2).all(|p| p[0].0 < p[1].0)
                || s.alternate_gaps.iter().any(|&(k, gap)| {
                    s.cut_gaps.binary_search_by_key(&k, |&(k, _)| k).map_or(true, |i| {
                        gap.start < s.tokens[k].end || gap.start >= gap.end || gap.end >= s.cut_gaps[i].1.start
                    })
                })
            {
                return Err(format!("sentence {i} has invalid alternate gap offsets"));
            }
            if !s.tokens.windows(2).all(|w| w[0].start <= w[1].start && w[0].end <= w[1].end) {
                return Err(format!("sentence {i} tokens are not in text order"));
            }
        }
        Ok(())
    }
}

/// Derives sub-sentence clause and fallback token cut candidates for every
/// sentence in `sentences`. With a matching view, chunk spans retain source
/// text between tokens, including operators at ordinary token cuts. Clause
/// punctuation may be supplied by a token or by the source between tokens.
#[allow(clippy::too_many_arguments)]
pub fn clause_cuts(
    sentences: &Sentences,
    tokens: &Tokens,
    dependencies: Option<&Dependencies<Tokens>>,
    phrases: Option<&Phrases>,
    phrase_chunks: Option<&PhraseChunks>,
    pos: Option<&PosTags>,
    view: Option<&View>,
    costs: ClauseCosts,
) -> ClauseCuts {
    let view = view.filter(|v| v.id() == sentences.spans.view() && v.id() == tokens.spans.view());
    let n = sentences.spans.len();
    let (tok_starts, tok_ends) = tokens.spans.columns();
    let mut out = Vec::with_capacity(n);
    for (s_ix, sent_span) in sentences.spans.iter() {
        let tok_range = if tokens.sentence.is_some() {
            let r = tokens.of(s_ix);
            r.start.get()..r.end.get()
        } else {
            let a = tok_ends.partition_point(|&e| e <= sent_span.start);
            let b = tok_starts.partition_point(|&x| x < sent_span.end);
            a..b.max(a)
        };
        out.push(build_sentence_cuts(
            sent_span,
            tok_range,
            tokens,
            dependencies,
            phrases,
            phrase_chunks,
            pos,
            view,
            costs,
        ));
    }
    ClauseCuts { sentences: out }
}

/// Annotator that writes [`ClauseCuts`] (`turbo:clause-cuts`) from syntax and
/// token layers so [`Chunker`](crate::Chunker) and
/// [`CohesiveChunker`](crate::CohesiveChunker) split over-budget sentences at
/// syntactic [`Cut::Clause`] boundaries before falling back to token windows.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ClauseBoundaries {
    pub costs: ClauseCosts,
}

impl ClauseBoundaries {
    pub const fn new(costs: ClauseCosts) -> Self {
        Self { costs }
    }

    pub fn bound(self) -> Bound<Self> {
        Bound::new(self)
    }
}

impl Annotator for ClauseBoundaries {
    const ID: &'static str = "turbo:clause-boundaries";
    const VERSION: &'static str = "3";
    type Reads = (
        Sentences,
        Tokens,
        Option<Dependencies<Tokens>>,
        Option<Phrases>,
        Option<PhraseChunks>,
        Option<PosTags>,
        Option<View>,
    );
    type Writes = (ClauseCuts,);

    fn annotate(
        &self,
        (sentences, tokens, deps, phrases, phrase_chunks, pos, view): Refs<'_, Self>,
    ) -> Result<(ClauseCuts,), Error> {
        let v = sentences.spans.view();
        if tokens.spans.view() != v
            || phrases.is_some_and(|p| p.spans.view() != v)
            || phrase_chunks.is_some_and(|p| p.spans.view() != v)
            || view.is_some_and(|vw| vw.id() != v)
        {
            return Err(Error::Annotator { annotator: Self::ID, detail: "its inputs are in different views".into() });
        }
        let n_tok = tokens.spans.len();
        if let Some(d) = deps
            && d.len() != n_tok
        {
            return Err(Error::Annotator {
                annotator: Self::ID,
                detail: format!("{} dependencies for {n_tok} tokens", d.len()),
            });
        }
        if let Some(p) = pos
            && p.len() != n_tok
        {
            return Err(Error::Annotator {
                annotator: Self::ID,
                detail: format!("{} POS tags for {n_tok} tokens", p.len()),
            });
        }
        Ok((clause_cuts(sentences, tokens, deps, phrases, phrase_chunks, pos, view, self.costs),))
    }

    fn config_hash(&self) -> u64 {
        let c = self.costs;
        [c.clause, c.subordinate, c.phrase, c.token]
            .iter()
            .fold(Fnv1a::new(), |mut h, &x| {
                h.u64(u64::from(x as u32));
                h
            })
            .finish()
    }
}

/// Splits an over-budget sentence `sent_ix` into sub-sentence rows using
/// syntactic `ClauseBreak::Clause` boundaries first, falling back to token
/// windows for any single clause that still exceeds `budget.max`.
///
/// Returns `Ok(true)` if the sentence was split into 2 or more rows and pushed
/// to `chunks`, or `Ok(false)` if the sentence has at most one atomic token
/// unit and cannot be split.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_clause_rows(
    id: &'static str,
    cx: &RunCx<'_>,
    sent_ix: usize,
    opening: Cut,
    parent: Option<Ix<Chunks>>,
    budget: Budget,
    clauses: &ClauseCuts,
    chunks: &mut Chunks,
) -> Result<bool, Error> {
    let Some(sc) = clauses.sentences.get(sent_ix) else {
        return Ok(false);
    };
    if sc.tokens.len() <= 1 {
        return Ok(false);
    }
    let sent_span = cx.sentences.spans.get(Ix::new(sent_ix as u32));

    let mut unit_spans: Vec<Span> = Vec::with_capacity(sc.tokens.len());
    let mut unit_breaks: Vec<ClauseBreak> = Vec::with_capacity(sc.breaks.len());
    let mut alternatives = Vec::new();
    let mut alternate_gaps = sc.alternate_gaps.iter().peekable();
    let mut cur_start = sent_span.start;
    let mut cut_gaps = sc.cut_gaps.iter().peekable();
    for (k, &tok) in sc.tokens.iter().enumerate() {
        let mut end = if k + 1 == sc.tokens.len() { sent_span.end } else { tok.end.clamp(cur_start, sent_span.end) };
        if k + 1 < sc.tokens.len() {
            let brk = sc.breaks[k];
            let alternate = alternate_gaps.next_if(|&&(ix, _)| ix == k);
            let mut next_start = sc.tokens[k + 1].start.clamp(end, sent_span.end);
            if let Some(&(_, gap)) = cut_gaps.next_if(|&&(ix, _)| ix == k) {
                end = gap.start.clamp(end, next_start);
                next_start = gap.end.clamp(end, next_start);
            }
            if brk == ClauseBreak::Held
                || sc.tokens[k + 1].start < end
                || end <= cur_start
                || next_start >= sent_span.end
            {
                continue;
            }
            unit_spans.push(Span::new(cur_start, end));
            if let Some(&(_, gap)) = alternate {
                alternatives.push((unit_spans.len(), gap));
            }
            unit_breaks.push(brk);
            cur_start = next_start;
        } else if end > cur_start {
            unit_spans.push(Span::new(cur_start, end));
        } else if let Some(last) = unit_spans.last_mut() {
            last.end = last.end.max(sent_span.end);
            if alternatives.last().is_some_and(|&(ix, _)| ix == unit_spans.len()) {
                alternatives.pop();
            }
            unit_breaks.pop();
        }
    }
    let u_len = unit_spans.len();
    if u_len <= 1 || unit_breaks.len() + 1 != u_len {
        return Ok(false);
    }

    let (sw_starts, sw_ends) = cx.subwords.spans.columns();
    let tok_lengths = Lengths {
        start: unit_spans.iter().map(|s| sw_ends.partition_point(|&e| e <= s.start) as u32).collect(),
        end: unit_spans.iter().map(|s| sw_starts.partition_point(|&x| x < s.end) as u32).collect(),
    };

    let mut clause_ranges: Vec<Range<usize>> = Vec::new();
    let mut clause_costs: Vec<i32> = Vec::new();
    let mut c_start = 0usize;
    for (u_idx, &brk) in unit_breaks.iter().enumerate() {
        if let ClauseBreak::Clause(cost) = brk {
            clause_ranges.push(c_start..u_idx + 1);
            clause_costs.push(cost);
            c_start = u_idx + 1;
        }
    }
    clause_ranges.push(c_start..u_len);
    clause_costs.push(0);

    let clause_segs = segment(
        &clause_costs,
        |i, j| tok_lengths.run(clause_ranges[i].start, clause_ranges[j - 1].end),
        budget,
        no_term,
    );

    let mut final_pieces: Vec<(Range<usize>, u64, i128)> = Vec::new();
    for seg in clause_segs {
        let u_range = clause_ranges[seg.start].start..clause_ranges[seg.end - 1].end;
        if seg.tokens > u64::from(budget.max) && u_range.len() > 1 {
            let mut sub_costs: Vec<i32> = unit_breaks[u_range.start..u_range.end - 1]
                .iter()
                .map(|b| b.fallback_cost().unwrap_or(i32::MAX / 4))
                .collect();
            sub_costs.push(0);
            for t_seg in
                segment(&sub_costs, |i, j| tok_lengths.run(u_range.start + i, u_range.start + j), budget, no_term)
            {
                final_pieces.push((
                    (u_range.start + t_seg.start)..(u_range.start + t_seg.end),
                    t_seg.tokens,
                    t_seg.cost,
                ));
            }
        } else {
            final_pieces.push((u_range, seg.tokens, seg.cost));
        }
    }

    let mut repaired = Vec::new();
    if !alternatives.is_empty() {
        let overflows = final_pieces.iter().filter(|(_, size, _)| *size > u64::from(budget.max)).count();
        if overflows != 0 {
            repaired = super::optimizer::fit_alternate_cuts(
                &unit_spans,
                &unit_breaks,
                &alternatives,
                sw_starts,
                sw_ends,
                budget,
                overflows,
            );
        }
    }
    if final_pieces.len().max(repaired.len()) <= 1 {
        return Ok(false);
    }

    let mut push_row = |idx, span, tok_count, seg_cost| -> Result<(), Error> {
        let tokens = u32::try_from(tok_count).map_err(|_| Error::Annotator {
            annotator: id,
            detail: format!("a chunk of {tok_count} tokens, more than a u32 holds"),
        })?;
        let cut = if idx == 0 { opening } else { Cut::Clause };
        let row = Row { span, level: 0, parent, cut, cost: saturate(seg_cost), tokens };
        row.push(chunks, sent_ix..sent_ix + 1, tok_count > u64::from(budget.max));
        Ok(())
    };
    if repaired.is_empty() {
        for (idx, (range, count, cost)) in final_pieces.into_iter().enumerate() {
            let span = Span::new(unit_spans[range.start].start, unit_spans[range.end - 1].end);
            push_row(idx, span, count, cost)?;
        }
    } else {
        for (idx, (span, count, cost)) in repaired.into_iter().enumerate() {
            push_row(idx, span, count, cost)?;
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use turbo_analysis::{Annotator, Ix, ModelRef, Span, Spans, ViewId};
    use turbo_analysis_layers::{Boundaries, Cut, Sentences, Subwords, Tokens};

    use super::{ClauseBoundaries, ClauseBreak, ClauseCosts, ClauseCuts, SentenceClauseCuts};
    use crate::{Budget, Chunker};

    #[test]
    fn zero_width_trailing_and_clamped_tokens_do_not_panic_in_clause_splitting() {
        let mut s_spans = Spans::new(ViewId::SOURCE);
        s_spans.push(Span::new(0, 7));
        let sentences = Sentences { spans: s_spans };

        let mut sw_spans = Spans::new(ViewId::SOURCE);
        sw_spans.push(Span::new(0, 2));
        sw_spans.push(Span::new(3, 5));
        let subwords = Subwords {
            spans: sw_spans,
            ids: vec![1, 2],
            model: ModelRef { id: "t".into(), revision: "0".into(), sha256: "0".into() },
            token: None,
        };
        let bounds = Boundaries { cost: vec![0], reason: vec![Cut::Sentence] };

        let cuts = ClauseCuts {
            sentences: vec![SentenceClauseCuts {
                cut_gaps: vec![],
                alternate_gaps: vec![],
                tokens: vec![Span::new(0, 2), Span::new(3, 5), Span::new(7, 7)],
                breaks: vec![ClauseBreak::Clause(50), ClauseBreak::Clause(50)],
            }],
        };
        let chunker = Chunker { budget: Budget { target: 1, max: 1, size_weight: 10, overhead: 0 } };
        let (chunks,) = chunker.annotate((&sentences, &subwords, &bounds, None, Some(&cuts), None)).unwrap();
        assert_eq!(chunks.spans.len(), 2);
        assert_eq!(chunks.spans.get(Ix::new(0)), Span::new(0, 2));
        assert_eq!(chunks.spans.get(Ix::new(1)), Span::new(3, 7));

        // Also test ClauseBoundaries when a token span lies past sentence end and gets clamped to 7..7.
        let mut t_spans = Spans::new(ViewId::SOURCE);
        t_spans.push(Span::new(0, 2));
        t_spans.push(Span::new(3, 5));
        t_spans.push(Span::new(8, 10));
        let tokens = Tokens { spans: t_spans, sentence: Some(vec![Ix::new(0); 3]) };
        let (derived_cuts,) = ClauseBoundaries::new(ClauseCosts::default())
            .annotate((&sentences, &tokens, None, None, None, None, None))
            .unwrap();
        assert_eq!(derived_cuts.sentences[0].breaks[1], ClauseBreak::Held);
        let (chunks2,) = chunker.annotate((&sentences, &subwords, &bounds, None, Some(&derived_cuts), None)).unwrap();
        assert_eq!(chunks2.spans.len(), 2);
    }
}
