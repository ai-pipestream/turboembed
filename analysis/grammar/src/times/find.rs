use super::*;
use crate::engine::Mention;
use crate::time::day_pair::{BackwardsDays, backwards_days};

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
            let Some(r) = (!partial).then(|| resolve(&value, now)).flatten() else {
                // An empty strict window owns the whole query phrase. Otherwise
                // a numeric layer could turn "less than 1 day from today" into
                // the open-ended bound "from today".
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
            let range_end = match value {
                TimeValue::Range { range: Range::Between { end, end_edge, .. }, modifier: Modifier::NONE }
                    if self.include_end_day && r.kind == TimeKind::DateRange && end.time == TimeOfDay::None =>
                {
                    Some((end.date, end_edge))
                }
                // `year to date` ends on the reference day, which its
                // numeric end takes in like any day endpoint.
                TimeValue::Point { point, .. }
                    if self.include_end_day
                        && r.kind == TimeKind::DateRange
                        && point.time == TimeOfDay::None
                        && matches!(point.date, DateSpec::YearToDate) =>
                {
                    Some((DateSpec::CurrentDate, Edge::Start))
                }
                _ => None,
            };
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
