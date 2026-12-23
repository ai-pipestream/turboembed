//! A negated `less than` head after a day: a fraction of a day or a week
//! is that many hours, as after `less than` and `more than`, and a
//! negation on the line before the comparison word is no part of the
//! head.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, Relation};
use turbo_grammar::TimeAnnotator;

fn seconds(text: &str) -> Option<i64> {
    DateTime::parse(text).map(DateTime::local_seconds)
}

/// Every mention of `text` as its surface, relation and bounds.
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, Relation, Option<i64>, Option<i64>)> {
    let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    rows.spans
        .iter()
        .map(|(i, span)| {
            let row = rows.get(i);
            (text[span.range()].to_owned(), row.modifier.relation, row.start, row.end)
        })
        .collect()
}

#[test]
fn a_negated_day_fraction_counts_its_hours() {
    let since = |text: &str, start: &str| vec![(text.to_owned(), Relation::Since, seconds(start), None)];
    for (annotator, text, start) in [
        (TimeAnnotator::english(), "no-less than 1.5 days after today", "2026-07-15T12:00"),
        (TimeAnnotator::english(), "no\u{2060}less than 1.5 days after today", "2026-07-15T12:00"),
        (TimeAnnotator::english(), "no\u{200b}less than 1.5 days after today", "2026-07-15T12:00"),
        (TimeAnnotator::english(), "no-less than 1.5 days after tomorrow", "2026-07-16T12:00"),
        (TimeAnnotator::english(), "no-less than 1.5 days after monday", "2026-07-21T12:00"),
        (TimeAnnotator::english(), "no-less than 1.5 weeks after today", "2026-07-24T12:00"),
        (TimeAnnotator::english(), "no\u{2013}less than 2 days after today", "2026-07-16T00:00"),
        (TimeAnnotator::english(), "not\u{2212}less than 2 days after today", "2026-07-16T00:00"),
        (TimeAnnotator::spanish(), "no\u{058a}menos de 2 días después de hoy", "2026-07-16T00:00"),
        (TimeAnnotator::english(), "no-less than 2 days after today", "2026-07-16T00:00"),
        (TimeAnnotator::english(), "no less than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::spanish(), "no-menos de 1.5 días después de hoy", "2026-07-15T12:00"),
        (TimeAnnotator::spanish(), "no\u{2060}menos de 1,5 días después de hoy", "2026-07-15T12:00"),
        (TimeAnnotator::dutch(), "niet minder dan 1.5 dag na vandaag", "2026-07-15T12:00"),
        (TimeAnnotator::dutch(), "niet minder dan 1,5 dag na vandaag", "2026-07-15T12:00"),
    ] {
        assert_eq!(mentions(&annotator, text), since(text, start), "{text}");
    }
    // A fraction of a month has no fixed length, as after `less than`.
    let text = "no less than 1.5 months after today";
    assert!(mentions(&TimeAnnotator::english(), text).iter().all(|m| m.1 != Relation::Since), "{text}");
}

#[test]
fn a_negation_on_the_line_before_leaves_the_plain_window() {
    for (annotator, text, head, start, end) in [
        (TimeAnnotator::english(), "no\nless than 3 hours after today", "no\n", "2026-07-14T00:00", "2026-07-14T03:00"),
        (
            TimeAnnotator::english(),
            "no \r\nless than 3 hours after today",
            "no \r\n",
            "2026-07-14T00:00",
            "2026-07-14T03:00",
        ),
        (
            TimeAnnotator::english(),
            "not\nless than 30 minutes after tomorrow",
            "not\n",
            "2026-07-15T00:00",
            "2026-07-15T00:30",
        ),
        (
            TimeAnnotator::spanish(),
            "no\nmenos de 3 horas después de hoy",
            "no\n",
            "2026-07-14T00:00",
            "2026-07-14T03:00",
        ),
        (TimeAnnotator::dutch(), "niet\nminder dan 3 uur na vandaag", "niet\n", "2026-07-14T00:00", "2026-07-14T03:00"),
    ] {
        let window = text.strip_prefix(head).unwrap().to_owned();
        assert_eq!(mentions(&annotator, text), [(window, Relation::Before, seconds(start), seconds(end))], "{text:?}");
    }
    // A horizontal gap still joins: a tab, two spaces.
    for text in ["no\tless than 3 hours after today", "no  less than 3 hours after today"] {
        let want = [(text.to_owned(), Relation::Since, seconds("2026-07-14T03:00"), None)];
        assert_eq!(mentions(&TimeAnnotator::english(), text), want, "{text:?}");
    }
}

#[test]
fn dutch_joined_heads_match_the_inclusive_spaced_bound() {
    let dutch = TimeAnnotator::dutch();
    let future = seconds("2026-07-14T03:00");
    let past = seconds("2026-07-13T21:00");
    for (query, relation, start, end) in [
        ("niet-minder-dan 3 uur na vandaag", Relation::Since, future, None),
        ("niet\u{2060}meer dan 3 uur na vandaag", Relation::Until, None, future),
        ("niet meer-dan 3 uur vanaf vandaag", Relation::Until, None, future),
        ("niet-minder\u{feff}dan 3 uur voor vandaag", Relation::Until, None, past),
        ("NIET\u{200b}MEER-DAN 3 UUR VOOR VANDAAG", Relation::Since, past, None),
        ("niet-meer-dan 3 uur geleden", Relation::Since, past, None),
    ] {
        assert_eq!(mentions(&dutch, query), [(query.to_owned(), relation, start, end)]);
    }
}
