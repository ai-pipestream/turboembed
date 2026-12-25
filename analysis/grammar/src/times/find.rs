use super::*;
use crate::engine::Mention;
use crate::time::day_pair::{BackwardsDays, backwards_days};
use crate::time::duration::MILLI;
use crate::time::spec::Point;

/// Whether `point` moves by a fraction of a calendar unit, the moved
/// bound of a day-instant range (`1.5 days after today`).
fn moves_by_fraction(point: &Point) -> bool {
    let (mut clock, mut fraction) = (false, false);
    for &(unit, n) in point.shift.parts() {
        clock |= unit.is_clock();
        fraction |= n % MILLI != 0;
    }
    !point.shift.is_zero() && !clock && fraction
}

/// Whether `value` is a range between a plain day and a bound moved by
/// such a fraction, modified or not (`antes de mañana a ...` carries
/// its modifier on the range). Only the reference can say whether it
/// runs forward, so an inverted one resolves to nothing; its bounds
/// then read on their own, as they did before such ranges formed
/// (#4007), the modifier kept on the bound it stood before.
fn is_fractional_between(value: &TimeValue) -> bool {
    let TimeValue::Range { range: Range::Between { start, end, .. }, .. } = value else { return false };
    moves_by_fraction(start) != moves_by_fraction(end)
}

/// The two bounds of a fractional range, as the chart nodes of its
/// first and last child that are points.
fn range_bounds(parser: &Parser, mention: &Mention) -> Option<[u32; 2]> {
    let chart = parser.chart();
    // A modified range wraps the bare range node; its own children are
    // the modifier's, so find the unmodified range node inside it.
    let mut stack = vec![mention.node];
    let mut range_node = None;
    while let Some(id) = stack.pop() {
        let node = &chart.nodes[id as usize];
        if let Some(TimeValue::Range { modifier, .. }) = parser.times().get(&node.value)
            && modifier.is_none()
            && chart.children(id).len() >= 2
        {
            range_node = Some(id);
            break;
        }
        stack.extend(chart.children(id).iter().rev());
    }
    // `a partir de` and `de` keep their preposition as the first
    // child, so take the children that are points, not the first
    // and the last.
    let kids = chart.children(range_node.unwrap_or(mention.node));
    let is_point =
        |id: &&u32| matches!(parser.times().get(&chart.nodes[**id as usize].value), Some(TimeValue::Point { .. }));
    let (first, last) = (*kids.iter().find(is_point)?, *kids.iter().rev().find(is_point)?);
    (first != last).then_some([first, last])
}

/// The inclusive end a standalone mention of `value` takes in query
/// mode, as the main mention loop gives it: a day range takes in its
/// named end day, and `year to date` ends on the reference day, which
/// its numeric end takes in like any day endpoint.
fn inclusive_range_end(value: &TimeValue, kind: TimeKind, include_end_day: bool) -> Option<(DateSpec, Edge)> {
    match *value {
        TimeValue::Range { range: Range::Between { end, end_edge, .. }, modifier: Modifier::NONE }
            if include_end_day && kind == TimeKind::DateRange && end.time == TimeOfDay::None =>
        {
            Some((end.date, end_edge))
        }
        TimeValue::Point { point, .. }
            if include_end_day
                && kind == TimeKind::DateRange
                && point.time == TimeOfDay::None
                && matches!(point.date, DateSpec::YearToDate) =>
        {
            Some((DateSpec::CurrentDate, Edge::Start))
        }
        _ => None,
    }
}

/// The longer time the first bound of a fractional range only closes:
/// `por la mañana hasta ...` is the morning, `9am tomorrow to ...`
/// that clock, `a week from Monday to ...` that day, and a range of
/// its own before it (`from 8am to 9am tomorrow to ...`) that range.
/// It starts before the range, or inside a word the range took
/// apart (`vanmorgen`).
fn longer_first_bound(parser: &Parser, text: &str, mention: &Mention, now: DateTime, first: u32) -> Option<u32> {
    let (chart, lex) = (parser.chart(), &parser.lexed().lexemes);
    let inner = &chart.nodes[first as usize];
    let mention_start = chart.nodes[mention.node as usize].start;
    let end = if lex[inner.start as usize].glued { inner.start } else { mention_start };
    let bare = parser.times().get(&inner.value);
    (mention_start.saturating_sub(10)..end)
        .flat_map(|at| chart.starting_at(at as usize))
        .find(|(_, n)| {
            let words = || lex[n.start as usize].start as usize..lex[inner.start as usize].start as usize;
            n.end == inner.end
                && !crate::engine::paragraph_break_in(&text[words()])
                && parser.times().get(&n.value).is_some_and(|v| {
                    let longer = match v {
                        TimeValue::Point { modifier, .. } => n.start < mention_start || modifier.is_none(),
                        TimeValue::Set(..) => true,
                        TimeValue::Range { .. } => n.start < mention_start,
                        _ => false,
                    };
                    // An article alone (`el lunes`) makes no longer time.
                    longer && Some(v) != bare && resolve(&v, now).is_some()
                })
        })
        .map(|(id, _)| id)
}

/// Drops the mentions written from byte `from` on: they read words of
/// a longer time that is written in their place (`9am` in `9am
/// tomorrow`), and mentions never overlap.
fn drop_from(times: &mut Times, from: usize) {
    if times.spans.iter().any(|(_, s)| s.range().end > from) {
        let mut kept = Times::new(times.spans.view());
        for (ix, s) in times.spans.iter() {
            if s.range().end <= from {
                kept.push(times.get(ix));
            }
        }
        *times = kept;
    }
}

/// Writes the two bound mentions of a fractional range that did not
/// resolve, each with its own reading over its own words.
#[allow(clippy::too_many_arguments)]
fn push_declined_bounds(
    parser: &Parser,
    text: &str,
    mention: &Mention,
    reference: Option<DateTime>,
    now: DateTime,
    include_end_day: bool,
    prepared: Option<([u32; 2], Option<u32>)>,
    times: &mut Times,
    timex: &mut String,
) {
    let chart = parser.chart();
    let outer_modifier = match parser.times().get(&mention.value) {
        Some(TimeValue::Range { modifier, .. }) => modifier,
        _ => Modifier::NONE,
    };
    // The caller may already hold the bounds and their longer first
    // reading from its cut check; reuse them instead of searching again.
    let (bounds, prepared_longer) = match prepared {
        Some((bounds, longer)) => (Some(bounds), Some(longer)),
        None => (range_bounds(parser, mention), None),
    };
    let Some([first, last]) = bounds else { return };
    let lex = &parser.lexed().lexemes;
    for (index, kid) in [first, last].iter().enumerate() {
        let kid = *kid;
        // A bound may carry its own relation (`vanaf morgen`,
        // `tot ...`, `until Friday`, `desde ...`, `hasta ...`): the
        // chart holds that longer reading ending where the bound
        // ends, and it is the reading main gives the standalone
        // mention, so write it in place of the bare inner day.
        let inner = &chart.nodes[kid as usize];
        // The first bound may only be the last word of a longer time
        // that starts before the range (`por la mañana hasta ...`,
        // the morning, not tomorrow): that longer reading is the
        // bound main keeps, so write it in place of the last word.
        if index == 0 {
            let longer_id = prepared_longer.unwrap_or_else(|| longer_first_bound(parser, text, mention, now, first));
            let longer = longer_id.map(|id| &chart.nodes[id as usize]);
            if let Some(wide) = longer
                && let Some(value) = parser.times().get(&wide.value)
            {
                // As a standalone mention of the longer time would be
                // held and take in its end day in query mode, so it
                // is here.
                let held = if include_end_day && reference.is_some() { hold_end(&value, now) } else { None };
                let value = held.unwrap_or(value);
                if let Some(r) = resolve(&value, now)
                    && let (Some(head), Some(tail)) = (lex.get(wide.start as usize), lex.get(wide.end as usize - 1))
                {
                    let relative = depends_on_reference(&value);
                    let reading = Reading { relative, unresolved: relative && reference.is_none() };
                    let range_end = inclusive_range_end(&value, r.kind, include_end_day);
                    drop_from(times, head.start as usize);
                    push(times, Span::new(head.start, tail.end), &r, reading, None, range_end, timex);
                    continue;
                }
            }
        }
        let from = if index == 0 { chart.nodes[mention.node as usize].start } else { chart.nodes[first as usize].end };
        let widest = (from..inner.start).flat_map(|at| chart.starting_at(at as usize)).find(|(_, n)| {
            n.end == inner.end
                && parser.times().get(&n.value).is_some_and(|v| {
                    matches!(v, TimeValue::Point { modifier, .. } if modifier.relation != Relation::None)
                        && resolve(&v, now).is_some()
                })
        });
        if let Some((_, wide)) = widest
            && let Some(value) = parser.times().get(&wide.value)
            && let Some(r) = resolve(&value, now)
            && let (Some(head), Some(tail)) = (lex.get(wide.start as usize), lex.get(wide.end as usize - 1))
        {
            let relative = depends_on_reference(&value);
            let reading = Reading { relative, unresolved: relative && reference.is_none() };
            push(times, Span::new(head.start, tail.end), &r, reading, None, None, timex);
            continue;
        }
        let node = inner;
        let Some(value) = parser.times().get(&node.value) else { continue };
        let TimeValue::Point { point, clip, .. } = value else { continue };
        // The range modifier stood before the first bound, so that
        // bound keeps it (`antes de mañana` stays a before bound).
        let modified = index == 0 && !outer_modifier.is_none();
        let value = if modified { TimeValue::Point { point, modifier: outer_modifier, clip } } else { value };
        if crate::time::partial::reads_part(parser, text, kid, &value) {
            continue;
        }
        let Some(r) = resolve(&value, now) else { continue };
        let (s, e) = (node.start as usize, node.end as usize);
        let (Some(head), Some(tail)) = (lex.get(s), e.checked_sub(1).and_then(|i| lex.get(i))) else { continue };
        let start = if modified { mention.start } else { head.start };
        let reading = Reading { relative: depends_on_reference(&value), unresolved: false };
        let reading = Reading { unresolved: reading.relative && reference.is_none(), ..reading };
        push(times, Span::new(start, tail.end), &r, reading, None, None, timex);
    }
}

fn selected_pair(parser: &Parser, mention: &Mention, value: TimeValue) -> Option<InvertedDayPair> {
    let BackwardsDays::Inverted(month) = backwards_days(value)? else { return None };
    Some(InvertedDayPair {
        span: Span::new(mention.start, mention.end),
        shared_month: month
            .and_then(|month| crate::time::day_pair::shared_days(parser, mention.node).map(|days| (days, month))),
        alternative_prefix: crate::time::day_pair::article_prefix(parser, mention),
    })
}

impl TimeAnnotator {
    /// Select the same refusal evidence as `find_with_day_pairs` when
    /// the caller already has its readings from a narrower time window.
    /// A chart with no inverted candidate needs no ranking or resolution.
    pub fn find_day_pairs(&self, text: &str) -> Vec<InvertedDayPair> {
        let mut parser = self.take_parser();
        let (mentions, _) = self.select(&mut parser, text, true);
        let pairs = mentions.iter().filter_map(|m| selected_pair(&parser, m, parser.times().get(&m.value)?)).collect();
        self.return_parser(parser);
        pairs
    }

    fn take_parser(&self) -> Parser {
        self.pool.lock().ok().and_then(|mut p| p.pop()).unwrap_or_else(|| Parser::new(self.grammar))
    }

    fn return_parser(&self, parser: Parser) {
        if let Ok(mut pool) = self.pool.lock() {
            pool.push(parser);
        }
    }

    fn select<'a>(
        &self,
        parser: &mut Parser,
        text: &'a str,
        pairs_only: bool,
    ) -> (Vec<Mention>, Vec<crate::time::iso::Literal<'a>>) {
        let mut mentions = Vec::new();
        let literals = if self.grammar.iso_datetimes() && crate::time::iso::may_contain(text) {
            crate::time::iso::parse(parser, text, self.zones)
        } else {
            parser.parse(text);
            Vec::new()
        };
        if pairs_only && !parser.times().any(|v| matches!(backwards_days(v), Some(BackwardsDays::Inverted(_)))) {
            return (mentions, literals);
        }
        if self.zones.is_some() || !literals.is_empty() {
            let offsets = match self.zones {
                Some(_) => crate::time::zone::signed_offsets(text, parser.lexed()),
                None => Vec::new(),
            };
            parser.select_time_suffix(
                text,
                &mut mentions,
                literals.iter().map(|x| x.span),
                |values, value, start, end| {
                    let Some(region) = self.zones else { return Some(end) };
                    let next = offsets.partition_point(|offset| offset.end <= start);
                    if offsets.get(next).is_some_and(|offset| offset.start < end) {
                        return None;
                    }
                    Some(
                        values
                            .get(value)
                            .and_then(|v| crate::time::zone::for_clock(text, start, end, v, region))
                            .map_or(end, |z| z.end as u32),
                    )
                },
            );
        } else {
            parser.select(text, Output::Time, &mut mentions);
        }
        (mentions, literals)
    }

    /// Returns selected mentions and the byte spans of selected, inverted
    /// same-month day ranges. Both use the coordinates of the input view.
    pub fn find_with_day_pairs(
        &self,
        text: &str,
        view: ViewId,
        reference: Option<DateTime>,
    ) -> (Times, Vec<InvertedDayPair>) {
        let mut refused = Vec::new();
        let mut parser = self.take_parser();
        let (mentions, literals) = self.select(&mut parser, text, false);
        let mut times = Times::new(view);
        let mut timex = String::new();
        let now = reference.unwrap_or_else(neutral);
        let mut literals = literals.iter().peekable();
        let moved_spans: Vec<Span> = literals.clone().filter(|l| l.moved).map(|l| l.span).collect();
        for m in &mentions {
            // A counted move before a timestamp covers the chart's own
            // length mention; the moved instant stands alone (#4759).
            if moved_spans.iter().any(|s| s.start <= m.start && m.end <= s.end) {
                while let Some(literal) = literals.next_if(|l| l.span.start <= m.start) {
                    literal.push(&mut times, &mut timex);
                }
                continue;
            }
            while let Some(literal) = literals.next_if(|l| l.span.start < m.start) {
                literal.push(&mut times, &mut timex);
            }
            let Some(value) = parser.times().get(&m.value) else { continue };
            if let Some(pair) = selected_pair(&parser, m, value) {
                refused.push(pair);
                continue;
            }
            let relative = depends_on_reference(&value);
            let held = if self.include_end_day && reference.is_some() { hold_end(&value, now) } else { None };
            let value = held.unwrap_or(value);
            let partial = crate::time::partial::reads_part(&parser, text, m.node, &value);
            // A range whose first bound only closes a longer time would cut
            // that time apart, so its two bounds are written instead. The
            // bounds and longer reading found here are handed to that
            // writer, so neither search runs twice for one mention.
            let fractional = is_fractional_between(&value);
            let mut prepared = None;
            let cuts = fractional && !partial && {
                prepared = range_bounds(&parser, m)
                    .map(|bounds| (bounds, longer_first_bound(&parser, text, m, now, bounds[0])));
                matches!(prepared, Some((_, Some(_))))
            };
            let Some(r) = (!partial && !cuts).then(|| resolve(&value, now)).flatten() else {
                // An empty strict window owns the whole query phrase. Otherwise
                // a numeric layer could turn "less than 1 day from today" into
                // the open-ended bound "from today".
                if fractional {
                    push_declined_bounds(
                        &parser,
                        text,
                        m,
                        reference,
                        now,
                        self.include_end_day,
                        prepared,
                        &mut times,
                        &mut timex,
                    );
                }
                if self.keep_empty_windows && matches!(value, TimeValue::Range { range: Range::Toward { .. }, .. }) {
                    times.push(TimeMention {
                        span: Span::new(m.start, m.end),
                        kind: TimeKind::DateRange,
                        grain: TimeGrain::Day,
                        modifier: Modifier::relation(Relation::Less),
                        start: None,
                        end: None,
                        duration_ms: None,
                        ambiguous: false,
                        relative,
                        timex: "",
                    });
                }
                continue;
            };
            // Match selection: only an explicit clock can consume a zone.
            let zone = self.zones.and_then(|region| crate::time::zone::for_clock(text, m.start, m.end, value, region));
            let offsets = zone.and_then(|z| crate::time::zone::Offsets::for_resolution(&r, z.zone, reference));
            // An explicit city zone without a resolvable date or during
            // a DST gap/fold stays unresolved, never a guessed offset.
            let unresolved = (relative && reference.is_none()) || (zone.is_some() && offsets.is_none());
            let end = zone.map_or(m.end, |z| z.end as u32);
            let span = Span::new(m.start, end);
            let range_end = inclusive_range_end(&value, r.kind, self.include_end_day);
            let reading = Reading { relative, unresolved };
            push(&mut times, span, &r, reading, offsets, range_end, &mut timex);
        }
        for literal in literals {
            literal.push(&mut times, &mut timex);
        }
        let times = match self.zones {
            Some(region) => crate::time::zone::add_standalone(text, parser.lexed(), times, region, reference),
            None => times,
        };
        self.return_parser(parser);
        (times, refused)
    }
}
