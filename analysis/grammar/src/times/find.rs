use super::*;

impl TimeAnnotator {
    /// Returns selected mentions and the byte spans of selected, inverted
    /// same-month day ranges. Both use the coordinates of the input view.
    pub fn find_with_day_pairs(
        &self,
        text: &str,
        view: ViewId,
        reference: Option<DateTime>,
    ) -> (Times, Vec<InvertedDayPair>) {
        let mut refused = Vec::new();
        let mut parser = self.pool.lock().ok().and_then(|mut p| p.pop()).unwrap_or_else(|| Parser::new(self.grammar));
        let mut mentions = Vec::new();
        let literals = if self.grammar.iso_datetimes() && crate::time::iso::may_contain(text) {
            crate::time::iso::parse(&mut parser, text, self.zones)
        } else {
            parser.parse(text);
            Vec::new()
        };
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
        let mut times = Times::new(view);
        let mut timex = String::new();
        let now = reference.unwrap_or_else(neutral);
        let mut literals = literals.iter().peekable();
        for m in &mentions {
            while let Some(literal) = literals.next_if(|l| l.span.start < m.start) {
                literal.push(&mut times, &mut timex);
            }
            let Some(value) = parser.times().get(&m.value) else { continue };
            if let Some(crate::time::day_pair::BackwardsDays::Inverted(month)) =
                crate::time::day_pair::backwards_days(value)
            {
                refused.push(InvertedDayPair {
                    span: Span::new(m.start, m.end),
                    shared_month: month
                        .and_then(|mth| Some((crate::time::day_pair::shared_days(&parser, m.node)?, mth))),
                    alternative_prefix: crate::time::day_pair::article_prefix(&parser, m),
                });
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
        if let Ok(mut pool) = self.pool.lock() {
            pool.push(parser);
        }
        (times, refused)
    }
}
