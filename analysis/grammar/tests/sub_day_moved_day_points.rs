//! A length in clock units after a day runs from the start of that
//! day. When the day is a weekday and the length crosses more than
//! one day, the end of the range names the weekday it lands on. A
//! length in minutes or seconds reports its own grain, as the
//! `more than` reading of the same length does.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

fn seconds(text: &str) -> Option<i64> {
    DateTime::parse(text).map(DateTime::local_seconds)
}

fn mention(annotator: &TimeAnnotator, text: &str) -> (TimeKind, TimeGrain, String, Option<i64>, Option<i64>) {
    let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    let mentions: Vec<_> = rows
        .spans
        .iter()
        .map(|(i, span)| {
            let row = rows.get(i);
            assert_eq!(&text[span.range()], text, "{text}");
            (row.kind, row.grain, row.timex.to_string(), row.start, row.end)
        })
        .collect();
    assert_eq!(mentions.len(), 1, "{text}: {mentions:?}");
    mentions.into_iter().next().unwrap()
}

#[test]
fn weekday_point_with_length_over_one_day_ends_on_its_real_weekday() {
    let english = TimeAnnotator::english();
    let spanish = TimeAnnotator::spanish();
    let dutch = TimeAnnotator::dutch();
    for (annotator, text, timex, start, end) in [
        (
            &english,
            "less than 60 hours after monday",
            "(XXXX-WXX-1T00,XXXX-WXX-3T12:00:00,PT60H)",
            "2026-07-20T00:00",
            "2026-07-22T12:00",
        ),
        (
            &english,
            "less than 1 business day and 3 hours after saturday",
            "(XXXX-WXX-6T00:00:00,XXXX-WXX-1T03:00:00,P1BDT3H)",
            "2026-07-18T00:00",
            "2026-07-20T03:00",
        ),
        (
            &spanish,
            "menos de 60 horas después del lunes",
            "(XXXX-WXX-1T00,XXXX-WXX-3T12:00:00,PT60H)",
            "2026-07-20T00:00",
            "2026-07-22T12:00",
        ),
        (
            &dutch,
            "minder dan 60 uur na maandag",
            "(XXXX-WXX-1T00,XXXX-WXX-3T12:00:00,PT60H)",
            "2026-07-20T00:00",
            "2026-07-22T12:00",
        ),
        // A length that crosses one day still ends on the next weekday.
        (
            &english,
            "less than 36 hours after monday",
            "(XXXX-WXX-1T00,XXXX-WXX-2T12:00:00,PT36H)",
            "2026-07-20T00:00",
            "2026-07-21T12:00",
        ),
        (
            &english,
            "less than 25 hours after monday",
            "(XXXX-WXX-1T00,XXXX-WXX-2T01:00:00,PT25H)",
            "2026-07-20T00:00",
            "2026-07-21T01:00",
        ),
        // A clock range that ends after midnight keeps its one-day step.
        (&english, "monday 11pm to 1am", "(XXXX-WXX-1T23,XXXX-WXX-2T01,PT2H)", "2026-07-20T23:00", "2026-07-21T01:00"),
        (
            &english,
            "for 3 hours from monday at 11pm",
            "(XXXX-WXX-1T23,XXXX-WXX-2T02:00:00,PT3H)",
            "2026-07-20T23:00",
            "2026-07-21T02:00",
        ),
    ] {
        assert_eq!(
            mention(annotator, text),
            (TimeKind::DateTimeRange, TimeGrain::Hour, timex.to_string(), seconds(start), seconds(end)),
            "{text}",
        );
    }
}

#[test]
fn minute_and_second_lengths_report_their_own_grain() {
    let english = TimeAnnotator::english();
    let spanish = TimeAnnotator::spanish();
    let dutch = TimeAnnotator::dutch();
    for (annotator, text, grain, timex, end) in [
        (
            &english,
            "less than 90 seconds after today",
            TimeGrain::Second,
            "(2026-07-14T00:00:00,2026-07-14T00:01:30,PT1M30S)",
            "2026-07-14T00:01:30",
        ),
        (
            &english,
            "less than 30 minutes after today",
            TimeGrain::Minute,
            "(2026-07-14T00:00,2026-07-14T00:30:00,PT30M)",
            "2026-07-14T00:30",
        ),
        (
            &english,
            "less than 3 hours after today",
            TimeGrain::Hour,
            "(2026-07-14T00,2026-07-14T03:00:00,PT3H)",
            "2026-07-14T03:00",
        ),
        (
            &spanish,
            "menos de 90 segundos después de hoy",
            TimeGrain::Second,
            "(2026-07-14T00:00:00,2026-07-14T00:01:30,PT1M30S)",
            "2026-07-14T00:01:30",
        ),
        (
            &dutch,
            "minder dan 90 seconden na vandaag",
            TimeGrain::Second,
            "(2026-07-14T00:00:00,2026-07-14T00:01:30,PT1M30S)",
            "2026-07-14T00:01:30",
        ),
    ] {
        assert_eq!(
            mention(annotator, text),
            (TimeKind::DateTimeRange, grain, timex.to_string(), seconds("2026-07-14T00:00"), seconds(end)),
            "{text}",
        );
    }
}

#[test]
fn a_negated_clock_length_is_a_lower_bound() {
    use turbo_analysis_layers::Relation;

    for (annotator, text, start) in [
        (TimeAnnotator::english(), "no less than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "no\u{2060}less than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "no\u{feff}less than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "no\u{200b}less than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "not\u{2060}less than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "not\u{200b}less than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "no less-than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "no-less-than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "not less-than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "not-less-than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "no less-than 3 days after today", "2026-07-17T00:00"),
        // A separator in the comparator gap too, alone or beside a hyphen.
        (TimeAnnotator::english(), "no\u{2060}less\u{2060}than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "no\u{feff}less\u{feff}than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "no\u{200b}less\u{200b}than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "no-less\u{2060}than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "not-less\u{2060}than 3 hours after today", "2026-07-14T03:00"),
        (TimeAnnotator::english(), "no\u{2060}less-than 3 hours after today", "2026-07-14T03:00"),
        // Spelled counts fill the look-back, so the joined negation must
        // still reach the grammar (the joined-negation gap).
        (TimeAnnotator::english(), "no-less than twenty five hours after today", "2026-07-15T01:00"),
        (TimeAnnotator::english(), "no\u{2060}less than twenty five hours after today", "2026-07-15T01:00"),
        (TimeAnnotator::english(), "no less-than twenty five hours after today", "2026-07-15T01:00"),
        (TimeAnnotator::english(), "no-less-than twenty five hours after today", "2026-07-15T01:00"),
        (TimeAnnotator::spanish(), "no menos de 3 horas después de hoy", "2026-07-14T03:00"),
        (TimeAnnotator::spanish(), "no\u{2060}menos de 3 horas después de hoy", "2026-07-14T03:00"),
        (TimeAnnotator::spanish(), "no\u{feff}menos de 3 horas después de hoy", "2026-07-14T03:00"),
        (TimeAnnotator::spanish(), "no\u{200b}menos de 3 horas después de hoy", "2026-07-14T03:00"),
        (TimeAnnotator::spanish(), "no menos-de 3 horas después de hoy", "2026-07-14T03:00"),
        (TimeAnnotator::spanish(), "no-menos-de 3 horas después de hoy", "2026-07-14T03:00"),
        (TimeAnnotator::spanish(), "no menos-de tres horas después de hoy", "2026-07-14T03:00"),
        (TimeAnnotator::spanish(), "no-menos de tres horas después de hoy", "2026-07-14T03:00"),
        (TimeAnnotator::spanish(), "no\u{2060}menos de tres horas después de hoy", "2026-07-14T03:00"),
        // The same comparator-gap joinings in Spanish.
        (TimeAnnotator::spanish(), "no\u{2060}menos\u{2060}de 3 horas después de hoy", "2026-07-14T03:00"),
        (TimeAnnotator::spanish(), "no\u{feff}menos\u{feff}de 3 horas después de hoy", "2026-07-14T03:00"),
        (TimeAnnotator::spanish(), "no\u{200b}menos\u{200b}de 3 horas después de hoy", "2026-07-14T03:00"),
        (TimeAnnotator::spanish(), "no\u{2060}menos-de 3 horas después de hoy", "2026-07-14T03:00"),
        (TimeAnnotator::spanish(), "no-menos\u{2060}de 3 horas después de hoy", "2026-07-14T03:00"),
        (TimeAnnotator::dutch(), "niet minder dan 3 uur na vandaag", "2026-07-14T03:00"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let mut spans = rows.spans.iter();
        let (i, span) = spans.next().unwrap();
        assert!(spans.next().is_none(), "{text}");
        let row = rows.get(i);
        assert_eq!(&text[span.range()], text);
        assert_eq!(row.modifier.relation, Relation::Since, "{text}");
        assert_eq!(row.start, seconds(start), "{text}");
    }
}
