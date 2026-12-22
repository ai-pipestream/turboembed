use super::*;
use crate::engine::lexer::Lexeme;
use crate::time::range_tail::{RangeHead, RangeTail, range_head, range_tail};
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
            cut_range_heads(&self.chart.nodes, lex, &self.times, &mut self.cands);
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
                    end: cand.end.min(lex[node.end as usize - 1].end),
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
    let mut dropped = false;
    for i in 0..cands.len() {
        if cands[i].id == NONE {
            continue;
        }
        let reading = &nodes[cands[i].id as usize];
        let Some(value) = times.get(&reading.value) else { continue };
        for j in 0..cands.len() {
            if cands[j].reserved {
                continue;
            }
            let Some(range) = nodes.get(cands[j].id as usize) else { continue };
            if !(range.start < reading.start && reading.start < range.end && range.end < reading.end) {
                continue;
            }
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

/// Gives the first day of each candidate day range back to the range
/// when a longer bound candidate starts before the range and reads that
/// day with a time of day (`after 3pm, july 1 to july 5`). The bound then
/// ends before the range and keeps only its time, with its cue
/// ([`range_head`]), so the whole range survives beside it.
fn cut_range_heads(nodes: &[Node], lex: &[Lexeme], times: &Interned, cands: &mut [Cand]) {
    for i in 0..cands.len() {
        if cands[i].id == NONE {
            continue;
        }
        let reading = &nodes[cands[i].id as usize];
        let Some(value) = times.get(&reading.value) else { continue };
        for j in 0..cands.len() {
            if cands[j].reserved {
                continue;
            }
            let Some(range) = nodes.get(cands[j].id as usize) else { continue };
            if !(reading.start < range.start && range.start < reading.end) {
                continue;
            }
            let Some(days) = times.get(&range.value) else { continue };
            let RangeHead::Rest(rest) = range_head(days, value) else { continue };
            let last = (cands[i].first..range.start).rev().find(|&k| lex[k as usize].kind != Kind::Punct);
            let Some(last) = last else { continue };
            let cand = &mut cands[i];
            cand.end = lex[last as usize].end;
            cand.value = times.intern(rest);
            break;
        }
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
