//! Calendar evidence from the two bounds built by a range rule.
use super::spec::{DateSpec, Edge, Range, TimeOfDay, TimeValue, YearRef};
use crate::engine::{Kind, Mention, Parser};
use turbo_analysis::Span;
use turbo_analysis_layers::Date;

/// A selected date range whose two calendar days descend in the same month.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct InvertedDayPair {
    pub span: Span,
    /// A month and day that may stand separately in another language when
    /// the Spanish connector can introduce an English counted noun phrase.
    pub alternative_prefix: Option<Span>,
    /// For two bare days sharing one named month, the written days in
    /// order and the month they inherited from this grammar.
    pub shared_month: Option<([Span; 2], u8)>,
}

/// The annual February 29 reading has a distinct leap-year pairing. It
/// competes with a real clock on the last number like other day ranges.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BackwardsDays {
    Inverted(Option<u8>),
    Leap,
}

pub(crate) fn backwards_days(value: TimeValue) -> Option<BackwardsDays> {
    let TimeValue::Range {
        range: Range::Between { start, start_edge: Edge::Start, end, end_edge: Edge::Start }, ..
    } = value
    else {
        return None;
    };
    if [start, end].iter().any(|p| p.time != TimeOfDay::None || !p.shift.is_zero()) {
        return None;
    }
    match (start.date, end.date) {
        (DateSpec::Cal { year, month, day, weekday: 0 }, DateSpec::Cal { year: y, month: m, day: d, weekday: 0 })
            if year == y && month == m && day > d && d > 0 =>
        {
            let calendar_year = match year {
                YearRef::Abs(y) => i32::from(y),
                _ => 2000,
            };
            Date::new(calendar_year, month, day)?;
            Some(if year == YearRef::Any && (month, day) == (2, 29) {
                BackwardsDays::Leap
            } else {
                BackwardsDays::Inverted(Some(month))
            })
        }
        (DateSpec::RelMonthDay { months, day }, DateSpec::RelMonthDay { months: m, day: d })
            if months == m && day > d =>
        {
            Some(BackwardsDays::Inverted(None))
        }
        _ => None,
    }
}

/// In an abbreviated Spanish month-first range, the actual `to_a` child
/// can also be the English article before a counted noun (`nov 30 a 2
/// person room`). Expose the first endpoint to a competing date reading
/// only when the next word is outside the Spanish time vocabulary.
pub(crate) fn article_prefix(parser: &Parser, mention: &Mention) -> Option<Span> {
    use crate::lang::en::time::{ABBR, term};
    let chart = parser.chart();
    let [month, first, join, last] = *chart.children(mention.node) else { return None };
    let join = &chart.nodes[join as usize];
    if parser.grammar().rules().get(join.rule as usize)?.name != "to_a"
        || term(&chart.nodes[month as usize].value).1 & ABBR == 0
    {
        return None;
    }
    let next = chart.nodes[last as usize].end as usize;
    let lex = parser.lexed();
    if lex.lexemes.get(next)?.kind != Kind::Word || !parser.grammar().lexicon().lookup(lex.word(next)).is_empty() {
        return None;
    }
    let end = chart.nodes[first as usize].end as usize;
    Some(Span::new(mention.start, lex.lexemes[end - 1].end))
}

/// The chart's direct MDAY children identify the same written pair even
/// when another language attaches a different month on its other side.
pub(crate) fn shared_days(parser: &Parser, id: u32) -> Option<[Span; 2]> {
    let day = parser.grammar().calendar_categories()?.day;
    let chart = parser.chart();
    let lex = &parser.lexed().lexemes;
    let mut days = chart
        .children(id)
        .iter()
        .map(|&id| &chart.nodes[id as usize])
        .filter(|n| n.dim == day)
        .map(|n| Span::new(lex[n.start as usize].start, lex[n.end as usize - 1].end));
    Some([days.next()?, days.next()?])
}

#[cfg(test)]
mod tests {
    use crate::TimeAnnotator;
    use turbo_analysis::ViewId;
    use turbo_analysis_layers::DateTime;

    #[test]
    fn selected_pairs_own_their_written_bytes() {
        let reference = DateTime::parse("2026-07-14T00:00:00");
        for (grammar, phrase) in [
            (TimeAnnotator::english(), "july 31 to 2 in 2026"),
            (TimeAnnotator::spanish(), "del treinta y uno al dos de julio del 2026"),
            (TimeAnnotator::dutch(), "van twintig tot vijf mei"),
        ] {
            let text = format!("café: {phrase}; 8pm");
            let (_, pairs) = grammar.find_with_day_pairs(&text, ViewId::SOURCE, reference);
            let [pair] = pairs.as_slice() else { panic!("{text}: {pairs:?}") };
            assert_eq!(&text[pair.span.range()], phrase);
        }
        let grammar = TimeAnnotator::english();
        for text in ["july 2 to 2", "july 2 to 31", "feb 30 to 28", "feb 29 to 28", "july 31 to 2 pm"] {
            let (readings, pairs) = grammar.find_with_day_pairs(text, ViewId::SOURCE, reference);
            assert!(pairs.is_empty(), "{text}: {pairs:?}");
            assert!(!readings.spans.is_empty(), "{text}");
        }
    }
}
