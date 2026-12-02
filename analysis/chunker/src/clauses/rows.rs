//! Clause and token-window chunk row emission for over-budget sentences.

use std::ops::Range;

use turbo_analysis::{Error, Ix, Span};
use turbo_analysis_layers::{Chunks, Cut};

use super::{ClauseBreak, ClauseCuts, SentenceClauseCuts};
use crate::{Budget, Lengths, Row, RunCx, no_term, saturate, segment};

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
    if !sc.cut_gaps.is_empty() && !sc.alternate_gaps.is_empty() {
        return push_alternate_clause_rows(id, cx, sent_ix, opening, parent, budget, sc, chunks);
    }
    let sent_span = cx.sentences.spans.get(Ix::new(sent_ix as u32));

    let mut unit_spans: Vec<Span> = Vec::with_capacity(sc.tokens.len());
    let mut unit_breaks: Vec<ClauseBreak> = Vec::with_capacity(sc.breaks.len());
    let mut cur_start = sent_span.start;
    let mut cut_gaps = sc.cut_gaps.iter().peekable();
    for (k, &tok) in sc.tokens.iter().enumerate() {
        let mut end = if k + 1 == sc.tokens.len() { sent_span.end } else { tok.end.clamp(cur_start, sent_span.end) };
        if k + 1 < sc.tokens.len() {
            let brk = sc.breaks[k];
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
            unit_breaks.push(brk);
            cur_start = next_start;
        } else if end > cur_start {
            unit_spans.push(Span::new(cur_start, end));
        } else if let Some(last) = unit_spans.last_mut() {
            last.end = last.end.max(sent_span.end);
            unit_breaks.pop();
        }
    }
    let u_len = unit_spans.len();
    if u_len <= 1 || unit_breaks.len() + 1 != u_len {
        return Ok(false);
    }

    let (sw_starts, sw_ends) = cx.subwords.spans.columns();
    let sw_lo = sw_ends.partition_point(|&e| e <= sent_span.start);
    let sw_hi = sw_starts.partition_point(|&x| x < sent_span.end).max(sw_lo);
    let (sent_sw_starts, sent_sw_ends) = (&sw_starts[sw_lo..sw_hi], &sw_ends[sw_lo..sw_hi]);
    let tok_lengths = Lengths {
        start: unit_spans.iter().map(|s| (sw_lo + sent_sw_ends.partition_point(|&e| e <= s.start)) as u32).collect(),
        end: unit_spans.iter().map(|s| (sw_lo + sent_sw_starts.partition_point(|&x| x < s.end)) as u32).collect(),
    };

    // Keep in sync with `select_clause_pieces` and `emit_rows` below (kept inline here on the hot path).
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

    if final_pieces.len() <= 1 {
        return Ok(false);
    }

    for (idx, (u_range, tok_count, seg_cost)) in final_pieces.into_iter().enumerate() {
        let piece_span = Span::new(unit_spans[u_range.start].start, unit_spans[u_range.end - 1].end);
        let tokens = u32::try_from(tok_count).map_err(|_| Error::Annotator {
            annotator: id,
            detail: format!("a chunk of {tok_count} tokens, more than a u32 holds"),
        })?;
        let cut = if idx == 0 { opening } else { Cut::Clause };
        let row = Row { span: piece_span, level: 0, parent, cut, cost: saturate(seg_cost), tokens };
        row.push(chunks, sent_ix..sent_ix + 1, tok_count > u64::from(budget.max));
    }
    Ok(true)
}

fn collect_alternate_units(
    sc: &SentenceClauseCuts,
    sent_span: Span,
) -> (Vec<Span>, Vec<ClauseBreak>, Vec<(usize, Span)>) {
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
    (unit_spans, unit_breaks, alternatives)
}

// Keep in sync with the plain-text loop in `push_clause_rows` above.
fn select_clause_pieces(
    unit_spans: &[Span],
    unit_breaks: &[ClauseBreak],
    sw_starts: &[u32],
    sw_ends: &[u32],
    budget: Budget,
) -> Vec<(Range<usize>, u64, i128)> {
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
    clause_ranges.push(c_start..unit_spans.len());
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
    final_pieces
}

fn emit_rows(
    id: &'static str,
    sent_ix: usize,
    opening: Cut,
    parent: Option<Ix<Chunks>>,
    budget: Budget,
    chunks: &mut Chunks,
    rows: impl Iterator<Item = (Span, u64, i128)>,
) -> Result<bool, Error> {
    for (idx, (span, tok_count, seg_cost)) in rows.enumerate() {
        let tokens = u32::try_from(tok_count).map_err(|_| Error::Annotator {
            annotator: id,
            detail: format!("a chunk of {tok_count} tokens, more than a u32 holds"),
        })?;
        let cut = if idx == 0 { opening } else { Cut::Clause };
        let row = Row { span, level: 0, parent, cut, cost: saturate(seg_cost), tokens };
        row.push(chunks, sent_ix..sent_ix + 1, tok_count > u64::from(budget.max));
    }
    Ok(true)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn push_alternate_clause_rows(
    id: &'static str,
    cx: &RunCx<'_>,
    sent_ix: usize,
    opening: Cut,
    parent: Option<Ix<Chunks>>,
    budget: Budget,
    sc: &SentenceClauseCuts,
    chunks: &mut Chunks,
) -> Result<bool, Error> {
    let sent_span = cx.sentences.spans.get(Ix::new(sent_ix as u32));
    let (unit_spans, unit_breaks, alternatives) = collect_alternate_units(sc, sent_span);
    let u_len = unit_spans.len();
    if u_len <= 1 || unit_breaks.len() + 1 != u_len {
        return Ok(false);
    }

    let (sw_starts, sw_ends) = cx.subwords.spans.columns();
    let final_pieces = select_clause_pieces(&unit_spans, &unit_breaks, sw_starts, sw_ends, budget);

    if !alternatives.is_empty() {
        let overflows = final_pieces.iter().filter(|(_, size, _)| *size > u64::from(budget.max)).count();
        if overflows != 0 {
            let repaired = crate::optimizer::fit_alternate_cuts(
                &unit_spans,
                &unit_breaks,
                &alternatives,
                sw_starts,
                sw_ends,
                budget,
                overflows,
            );
            if !repaired.is_empty() {
                if repaired.len() <= 1 {
                    return Ok(false);
                }
                return emit_rows(id, sent_ix, opening, parent, budget, chunks, repaired.into_iter());
            }
        }
    }
    if final_pieces.len() <= 1 {
        return Ok(false);
    }
    emit_rows(
        id,
        sent_ix,
        opening,
        parent,
        budget,
        chunks,
        final_pieces.into_iter().map(|(range, count, cost)| {
            (Span::new(unit_spans[range.start].start, unit_spans[range.end - 1].end), count, cost)
        }),
    )
}
