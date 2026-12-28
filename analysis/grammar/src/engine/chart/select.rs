use super::*;
use crate::engine::lexer::Lexeme;
use crate::time::range_tail::{RangeHead, RangeTail, is_day_range, range_head, range_tail};
use turbo_analysis::Span;

impl Parser {
    /// Chooses the nodes for `output`: the candidates the grammar keeps
    /// that do not cut a written token, priority times first. Each group
    /// ranks by length, score, fewer applications, earlier start and lower
    /// rule index. Each candidate is taken
    /// when it overlaps none taken before. Appends them to `out` in text
    /// order. `text` must be the source passed to `parse`. An incompatible
    /// byte layout produces no mentions.
    ///
    /// A number that lies inside a chosen ordinal is part of that ordinal,
    /// not a value the text states (`twenty` in `the twenty first`), so it
    /// is left out unless the grammar's [`Grammar::shadows`] says the
    /// ordinal leaves its numbers standing.
    pub fn select(&mut self, text: &str, output: Output, out: &mut Vec<Mention>) {
        if text.len() != self.chart.text_len {
            return;
        }
        self.shadowed.clear();
        if output == Output::Number {
            let mut shadows = std::mem::take(&mut self.shadows);
            shadows.clear();
            self.pick(text, Output::Ordinal, &mut shadows, std::iter::empty(), &|_, _, _, end| Some(end));
            self.shadowed.resize(self.lexed.len(), NONE);
            for (i, m) in shadows.iter().enumerate() {
                let node = &self.chart.nodes[m.node as usize];
                if self.grammar.shadows(node) {
                    self.shadowed[node.start as usize..node.end as usize].fill(i as u32);
                }
            }
            self.shadows = shadows;
        }
        self.pick(text, output, out, std::iter::empty(), &|_, _, _, end| Some(end));
    }

    /// Select time mentions while reserving a recognized suffix during
    /// ranking and overlap checks. Returned mentions retain the original
    /// value span so the caller can resolve the suffix separately. Return
    /// `None` from the callback to exclude a candidate before ranking.
    pub(crate) fn select_time_suffix(
        &mut self,
        text: &str,
        out: &mut Vec<Mention>,
        reserved: impl Iterator<Item = Span>,
        suffix: impl Fn(&Interned, &Value, u32, u32) -> Option<u32>,
    ) {
        if text.len() != self.chart.text_len {
            return;
        }
        self.pick(text, Output::Time, out, reserved, &suffix);
    }

    #[inline]
    fn pick(
        &mut self,
        text: &str,
        output: Output,
        out: &mut Vec<Mention>,
        reserved: impl Iterator<Item = Span>,
        suffix: &impl Fn(&Interned, &Value, u32, u32) -> Option<u32>,
    ) {
        let n = self.lexed.len();
        let lex = &self.lexed.lexemes;
        self.cands.clear();
        let boundary = self.grammar.word_boundary();
        for (id, node) in self.chart.nodes.iter().enumerate() {
            let needs_zone = self.grammar.output(node.dim) != Some(output);
            if node.dim == Dim::DEAD
                || needs_zone && !(output == Output::Time && self.grammar.time_zone_context(node.dim))
            {
                continue;
            }
            let (s, e) = (node.start as usize, node.end as usize);
            // A node may not start or end inside a word glued to a numeral
            // (`29km`, `x10`).
            if lex[s].glued
                && s > 0
                && lex[s - 1].is_alnum()
                && lex[s].is_alnum()
                && boundary.is_none_or(|test| !test(self.lexed.word(s - 1), self.lexed.word(s)))
            {
                continue;
            }
            if e < n
                && lex[e].glued
                && lex[e].is_alnum()
                && lex[e - 1].is_alnum()
                && boundary.is_none_or(|test| !test(self.lexed.word(e - 1), self.lexed.word(e)))
            {
                continue;
            }
            // Chosen ordinals do not overlap, so one index at both ends
            // means one ordinal covers the whole span.
            if output == Output::Number && !self.shadowed.is_empty() {
                let owner = self.shadowed[s];
                if owner != NONE && owner == self.shadowed[e - 1] {
                    continue;
                }
            }
            if !text.is_char_boundary(lex[s].start as usize) || !text.is_char_boundary(lex[e - 1].end as usize) {
                continue;
            }
            let ctx = Ctx { text, lexed: &self.lexed, start: s, end: e, times: &self.times, chart: &self.chart };
            if needs_zone
                && ctx.before().and_then(|i| ctx.punct(i)).is_some_and(|c| {
                    turbo_unicode::category::general_category(c) == turbo_unicode::category::GeneralCategory::Sc
                })
            {
                continue;
            }
            if !self.grammar.keep(output, node, &ctx) {
                continue;
            }
            let Some(end) = suffix(&self.times, &node.value, lex[s].start, lex[e - 1].end) else { continue };
            let reserved = if output == Output::Time { self.grammar.reserve_time(self, id as u32, &ctx) } else { None };
            let end = end.max(reserved.unwrap_or(end));
            if end < lex[e - 1].end
                || needs_zone && end == lex[e - 1].end
                || end as usize > text.len()
                || !text.is_char_boundary(end as usize)
            {
                continue;
            }
            self.cands.push(Cand {
                id: id as u32,
                start: lex[s].start,
                end,
                first: s as u32,
                value: node.value,
                reserved: reserved.is_some(),
            });
        }
        if output == Output::Time {
            yield_to_endpoint_readings(&self.chart, &self.times, &mut self.cands);
            cut_range_tails(&self.chart.nodes, lex, &self.times, &mut self.cands);
        }
        let nodes = &self.chart.nodes;
        // Reserved candidates are taken before all others.
        self.cands.sort_by(|a, b| {
            let (x, y) = (&nodes[a.id as usize], &nodes[b.id as usize]);
            b.reserved
                .cmp(&a.reserved)
                .then((b.end - b.start).cmp(&(a.end - a.start)))
                .then(y.score.cmp(&x.score))
                .then(x.apps.cmp(&y.apps))
                .then(a.start.cmp(&b.start))
                .then(x.rule.cmp(&y.rule))
                .then(a.id.cmp(&b.id))
        });
        self.taken.clear();
        self.taken.resize(n, false);
        for span in reserved {
            let start = lex.partition_point(|l| l.end <= span.start);
            let end = lex.partition_point(|l| l.start < span.end);
            self.taken[start..end].fill(true);
        }
        if output == Output::Time {
            yield_range_heads(nodes, lex, &self.times, &self.taken, &mut self.cands);
        }
        let from = out.len();
        for cand in &self.cands {
            let node = &nodes[cand.id as usize];
            let extended = lex.partition_point(|l| l.start < cand.end);
            let span = cand.first as usize..extended;
            if self.taken[span.clone()].iter().any(|&t| t) {
                continue;
            }
            self.taken[span].fill(true);
            if output == Output::Time
                && let Some(parts) = self.grammar.split_time(self, cand.id, cand.end)
            {
                out.extend(parts);
            } else {
                out.push(Mention {
                    start: cand.start,
                    end: lex[node.end as usize - 1].end,
                    value: cand.value,
                    node: cand.id,
                });
            }
        }
        let selected = &mut out[from..];
        selected.sort_by_key(|p| p.start);
        if output == Output::Time && selected.len() > 1 {
            self.grammar.link_times(text, self, selected);
        }
    }
}

/// Gives the last day of each candidate day range back to the range
/// when a longer candidate reads that day with a time of day
/// (`viernes a las 5 de la tarde` in `de lunes a viernes a las 5 de la
/// tarde`). That candidate then starts at the first word after the
/// range and reads only its time, or is dropped when it is the range's
/// own end bound ([`range_tail`]). A range the grammar reserved
/// ([`Grammar::reserve_time`]) settles the time after it itself.
fn cut_range_tails(nodes: &[Node], lex: &[Lexeme], times: &Interned, cands: &mut Vec<Cand>) {
    // Only a day range cuts a reading, and it holds the reading's start,
    // so each reading looks only at the day ranges that start at most
    // `longest` lexemes before it. A long document holds many candidates
    // and few day ranges.
    let mut ranges: Vec<(u32, u32, usize)> = (0..cands.len())
        .filter(|&j| !cands[j].reserved && cands[j].id != NONE)
        .filter_map(|j| {
            let range = &nodes[cands[j].id as usize];
            times.get(&range.value).is_some_and(is_day_range).then_some((range.start, range.end, j))
        })
        .collect();
    if ranges.is_empty() {
        return;
    }
    ranges.sort_unstable();
    let longest = ranges.iter().map(|&(start, end, _)| end - start).max().unwrap_or(0);
    let mut found = Vec::new();
    let mut dropped = false;
    for i in 0..cands.len() {
        if cands[i].id == NONE {
            continue;
        }
        let reading = &nodes[cands[i].id as usize];
        let Some(value) = times.get(&reading.value) else { continue };
        let before = ranges.partition_point(|&(start, _, _)| start < reading.start);
        let near = ranges[..before].iter().rev().take_while(|&&(start, _, _)| start + longest > reading.start);
        found.clear();
        for &(_, end, j) in near {
            #[cfg(test)]
            tests::LOOKS.set(tests::LOOKS.get() + 1);
            if reading.start < end && end < reading.end {
                found.push(j);
            }
        }
        // The first range in candidate order settles the reading.
        found.sort_unstable();
        for &j in &found {
            if cands[j].id == NONE {
                continue;
            }
            let range = &nodes[cands[j].id as usize];
            let Some(days) = times.get(&range.value) else { continue };
            match range_tail(days, value) {
                RangeTail::Keep => continue,
                RangeTail::Drop => {}
                RangeTail::Rest(rest) => {
                    let first = (range.end..reading.end).find(|&k| lex[k as usize].kind != Kind::Punct);
                    if let Some(first) = first {
                        let cand = &mut cands[i];
                        cand.first = first;
                        cand.start = lex[first as usize].start;
                        cand.value = times.intern(rest);
                        break;
                    }
                }
            }
            cands[i].id = NONE;
            dropped = true;
            break;
        }
    }
    if dropped {
        cands.retain(|c| c.id != NONE);
    }
}

/// Gives the first day of a candidate day range back to the range when
/// a bound candidate starts before the range and reads that day with a
/// time of day joined to it by punctuation (`after 3pm, july 1` in
/// `after 3pm, july 1 to july 5`). The bound is dropped, with each
/// candidate inside it that reaches into the range (`3pm, july 1`), so
/// the bound's cue and time alone (`after 3pm`, [`range_head`]) and the
/// whole range are selected instead.
///
/// The bound keeps the day unless both can stand without it. Its time
/// must be a candidate of its own that starts with the bound and has
/// only punctuation between it and the range: a word (`after 3pm on
/// july 1`) or nothing (`after 3pm tomorrow`) ties the time to the day.
/// The range must be free of the reserved spans and ranked before every
/// other candidate that overlaps it. `cands` is in selection order. A
/// bound or a range the grammar reserved ([`Grammar::reserve_time`]) is
/// left as it is.
fn yield_range_heads(nodes: &[Node], lex: &[Lexeme], times: &Interned, taken: &[bool], cands: &mut Vec<Cand>) {
    // Only a day range takes its first day back, and it starts inside the
    // bound's reading, so each bound looks only at the day ranges that
    // start there. A long document holds many candidates and few day
    // ranges.
    let mut ranges: Vec<(u32, usize)> = (0..cands.len())
        .filter(|&j| !cands[j].reserved && cands[j].id != NONE)
        .filter(|&j| times.get(&cands[j].value).is_some_and(is_day_range))
        .map(|j| (nodes[cands[j].id as usize].start, j))
        .collect();
    if ranges.is_empty() {
        return;
    }
    ranges.sort_unstable();
    let extent = |c: &Cand| c.first as usize..lex.partition_point(|l| l.start < c.end);
    // The checks after a range qualifies read only the candidates that
    // start near it, by first lexeme: no candidate reaches back further
    // than the longest one.
    let mut by_first: Vec<(u32, usize)> = cands.iter().enumerate().map(|(k, c)| (c.first, k)).collect();
    by_first.sort_unstable();
    let longest = cands.iter().map(|c| extent(c).len()).max().unwrap_or(0);
    let starting = |lo: usize, hi: usize| {
        let from = by_first.partition_point(|&(first, _)| (first as usize) < lo);
        let to = by_first.partition_point(|&(first, _)| (first as usize) < hi).max(from);
        by_first[from..to].iter().map(|&(_, k)| {
            #[cfg(test)]
            tests::HEAD_LOOKS.set(tests::HEAD_LOOKS.get() + 1);
            k
        })
    };
    let mut found = Vec::new();
    let mut dropped = false;
    for i in 0..cands.len() {
        let bound = cands[i];
        if bound.id == NONE || bound.reserved {
            continue;
        }
        let Some(value) = times.get(&bound.value) else { continue };
        let reading = &nodes[bound.id as usize];
        let inside = extent(&bound);
        let from = ranges.partition_point(|&(start, _)| start <= bound.first);
        let to = ranges.partition_point(|&(start, _)| start < reading.end).max(from);
        found.clear();
        found.extend(ranges[from..to].iter().map(|&(_, j)| j));
        // The first range in candidate order settles the bound.
        found.sort_unstable();
        for &j in &found {
            #[cfg(test)]
            tests::HEAD_LOOKS.set(tests::HEAD_LOOKS.get() + 1);
            let whole = cands[j];
            if whole.reserved {
                continue;
            }
            let Some(range) = nodes.get(whole.id as usize) else { continue };
            if !(bound.first < range.start && range.start < reading.end && reading.end < range.end) {
                continue;
            }
            let Some(days) = times.get(&whole.value) else { continue };
            let RangeHead::Rest(rest) = range_head(days, value) else { continue };
            let start = range.start as usize;
            let alone = |c: &Cand| {
                let end = extent(c).end;
                c.id != NONE
                    && c.first == bound.first
                    && end < start
                    && lex[end..start].iter().all(|l| l.kind == Kind::Punct)
                    && times.get(&c.value) == Some(rest)
            };
            let span = extent(&whole);
            // A candidate inside the bound goes with it.
            let within = |c: &Cand| !c.reserved && inside.start <= c.first as usize && extent(c).end <= inside.end;
            let beaten = starting(span.start.saturating_sub(longest), span.end).any(|k| {
                let (c, other) = (&cands[k], extent(&cands[k]));
                k < j && c.id != NONE && other.start < span.end && span.start < other.end && !within(c)
            });
            let first = bound.first as usize;
            if beaten || taken[span].iter().any(|&t| t) || !starting(first, first + 1).any(|k| alone(&cands[k])) {
                continue;
            }
            for k in starting(inside.start, start) {
                let c = &mut cands[k];
                if c.id != NONE && within(c) && (c.first as usize) < start && start < extent(c).end {
                    c.id = NONE;
                }
            }
            dropped = true;
            break;
        }
    }
    if dropped {
        cands.retain(|c| c.id != NONE);
    }
}

/// A day-sized number can instead start a clock, duration or shifted date.
/// Let the owning grammar's kept candidate consume that endpoint when it
/// continues beyond the putative last day. A later, separate clock has
/// no shared lexeme and cannot displace a refusal.
fn yield_to_endpoint_readings(chart: &Chart, times: &Interned, candidates: &mut Vec<Cand>) {
    use crate::time::day_pair::{BackwardsDays, backwards_days};
    use crate::time::spec::{DateSpec, TimeOfDay, TimeValue};
    for i in 0..candidates.len() {
        let range = candidates[i];
        let Some(order) = times.get(&range.value).and_then(backwards_days) else { continue };
        if range.id == NONE {
            continue;
        }
        if let Some(other) = candidates.iter().find(|other| {
            other.id != NONE
                && range.start < other.start
                && other.start < range.end
                && range.end < other.end
                && match times.get(&other.value) {
                    Some(TimeValue::Point { point, .. }) => {
                        point.date == DateSpec::None && point.time != TimeOfDay::None || !point.shift.is_zero()
                    }
                    Some(TimeValue::Duration { .. }) => matches!(order, BackwardsDays::Inverted(_)),
                    _ => false,
                }
        }) {
            // The competitor takes the second day. Neither its month on
            // its own nor a shorter range ending on that month survives
            // (`july 31 to july 2 pm`). The first date remains eligible.
            let right = chart
                .children(range.id)
                .iter()
                .map(|&id| &chart.nodes[id as usize])
                .find(|n| n.start <= other.first && other.first < n.end)
                .map_or(other.first, |n| n.start);
            for fragment in candidates.iter_mut() {
                if fragment.id != NONE
                    && range.start <= fragment.start
                    && fragment.end <= range.end
                    && chart.nodes[fragment.id as usize].end > right
                {
                    fragment.id = NONE;
                }
            }
            candidates[i].id = NONE;
        }
    }
    candidates.retain(|c| c.id != NONE);
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use crate::TimeAnnotator;
    use turbo_analysis::ViewId;

    thread_local! {
        /// Day ranges that `cut_range_tails` looked at on this thread.
        pub(super) static LOOKS: Cell<usize> = const { Cell::new(0) };
        /// Day ranges and candidates that `yield_range_heads` read on this
        /// thread.
        pub(super) static HEAD_LOOKS: Cell<usize> = const { Cell::new(0) };
    }

    /// The mentions in `lines` copies of one line, the day ranges the
    /// tail step looked at for them, and the day ranges and candidates the
    /// head step read.
    fn looks(lines: usize) -> (usize, usize, usize) {
        let line = "monday to friday at 5pm, > 2016 and 14 july. after 3pm, july 1 to july 5.\n";
        LOOKS.set(0);
        HEAD_LOOKS.set(0);
        let times = TimeAnnotator::english().find(&line.repeat(lines), ViewId::SOURCE, None);
        (times.spans.len(), LOOKS.get(), HEAD_LOOKS.get())
    }

    /// A reading looks only at the day ranges that can hold its start, and
    /// a bound only at those that start inside it and at the candidates
    /// near them, so the work grows with the document, not with its
    /// square.
    #[test]
    fn a_reading_looks_only_at_the_day_ranges_near_it() {
        let (one, _, _) = looks(1);
        let (short, short_looks, short_heads) = looks(100);
        let (long, long_looks, long_heads) = looks(400);
        assert_eq!((short, long), (100 * one, 400 * one));
        assert!(short_looks > 0 && short_heads > 0, "{short_looks} tail looks, {short_heads} head looks");
        assert!(long_looks <= 4 * short_looks, "{short_looks} looks for 100 lines, {long_looks} for 400");
        assert!(long_heads <= 4 * short_heads, "{short_heads} head looks for 100 lines, {long_heads} for 400");
    }
}
