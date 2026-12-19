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
    for (annotator, text, kind, grain, timex, start, end) in [
        (
            &english,
            "less than 3.5 days after monday",
            TimeKind::DateTimeRange,
            TimeGrain::Hour,
            "(XXXX-WXX-1T00,XXXX-WXX-4T12:00:00,PT84H)",
            "2026-07-20T00:00",
            "2026-07-23T12:00",
        ),
        (
            &english,
            "less than 60 hours after monday",
            TimeKind::DateTimeRange,
            TimeGrain::Hour,
            "(XXXX-WXX-1T00,XXXX-WXX-3T12:00:00,PT60H)",
            "2026-07-20T00:00",
            "2026-07-22T12:00",
        ),
        // A business-day length is the strict window between the point
        // and the moved day: one business day after saturday lands on
        // monday, so the window is sunday.
        (
            &english,
            "less than 1 business day after saturday",
            TimeKind::DateRange,
            TimeGrain::Day,
            "(2026-07-19,2026-07-20,P1D)",
            "2026-07-19T00:00",
            "2026-07-20T00:00",
        ),
        (
            &spanish,
            "menos de 60 horas después del lunes",
            TimeKind::DateTimeRange,
            TimeGrain::Hour,
            "(XXXX-WXX-1T00,XXXX-WXX-3T12:00:00,PT60H)",
            "2026-07-20T00:00",
            "2026-07-22T12:00",
        ),
        (
            &dutch,
            "minder dan 60 uur na maandag",
            TimeKind::DateTimeRange,
            TimeGrain::Hour,
            "(XXXX-WXX-1T00,XXXX-WXX-3T12:00:00,PT60H)",
            "2026-07-20T00:00",
            "2026-07-22T12:00",
        ),
        // A length that crosses one day still ends on the next weekday.
        (
            &english,
            "less than 36 hours after monday",
            TimeKind::DateTimeRange,
            TimeGrain::Hour,
            "(XXXX-WXX-1T00,XXXX-WXX-2T12:00:00,PT36H)",
            "2026-07-20T00:00",
            "2026-07-21T12:00",
        ),
        (
            &english,
            "less than 25 hours after monday",
            TimeKind::DateTimeRange,
            TimeGrain::Hour,
            "(XXXX-WXX-1T00,XXXX-WXX-2T01:00:00,PT25H)",
            "2026-07-20T00:00",
            "2026-07-21T01:00",
        ),
        // A clock range that ends after midnight keeps its one-day step.
        (
            &english,
            "monday 11pm to 1am",
            TimeKind::DateTimeRange,
            TimeGrain::Hour,
            "(XXXX-WXX-1T23,XXXX-WXX-2T01,PT2H)",
            "2026-07-20T23:00",
            "2026-07-21T01:00",
        ),
        (
            &english,
            "for 3 hours from monday at 11pm",
            TimeKind::DateTimeRange,
            TimeGrain::Hour,
            "(XXXX-WXX-1T23,XXXX-WXX-2T02:00:00,PT3H)",
            "2026-07-20T23:00",
            "2026-07-21T02:00",
        ),
    ] {
        assert_eq!(mention(annotator, text), (kind, grain, timex.to_string(), seconds(start), seconds(end)), "{text}",);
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

/// One mention as its surface, kind, grain, timex and bounds.
type Mention = (String, TimeKind, TimeGrain, String, Option<i64>, Option<i64>);

/// Every mention of `text` as its surface, kind, grain, timex and
/// bounds; the head that does not form leaves its pieces behind.
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<Mention> {
    let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    rows.spans
        .iter()
        .map(|(i, span)| {
            let row = rows.get(i);
            (text[span.range()].to_owned(), row.kind, row.grain, row.timex.to_string(), row.start, row.end)
        })
        .collect()
}

/// A hyphen must touch its link word on both sides. With a space after
/// it (`less- than`, `menos- de`) or around it (`less - than`,
/// `less -than`, `less--than`) the plain head does not form, in the
/// document grammar as in the query: English keeps the length and the
/// day, Spanish the moved clock and the day, and a negated sibling
/// degrades the same way, matching main. The joined heads (`less-than`,
/// `menos-de`, an invisible separator in the gap) still read as one
/// range over the whole text.
#[test]
fn a_hyphen_off_its_link_word_leaves_the_head_unformed() {
    let english = TimeAnnotator::english();
    let spanish = TimeAnnotator::spanish();
    let en_degraded: Vec<Mention> = vec![
        ("3 hours".to_owned(), TimeKind::Duration, TimeGrain::Hour, "PT3H".to_owned(), None, None),
        (
            "after today".to_owned(),
            TimeKind::DateRange,
            TimeGrain::Day,
            "2026-07-14".to_owned(),
            seconds("2026-07-14T00:00"),
            None,
        ),
    ];
    let es_degraded: Vec<Mention> = vec![
        (
            "3 horas después".to_owned(),
            TimeKind::DateTime,
            TimeGrain::Hour,
            "2026-07-14T03:00:00".to_owned(),
            seconds("2026-07-14T03:00"),
            None,
        ),
        ("hoy".to_owned(), TimeKind::Date, TimeGrain::Day, "2026-07-14".to_owned(), seconds("2026-07-14T00:00"), None),
    ];
    for text in [
        "less- than 3 hours after today",
        "less - than 3 hours after today",
        "less -than 3 hours after today",
        "less--than 3 hours after today",
        "no less- than 3 hours after today",
        "not less- than 3 hours after today",
    ] {
        assert_eq!(mentions(&english, text), en_degraded, "{text}");
        assert_eq!(mentions(&spanish, text), Vec::new(), "es {text}");
    }
    for text in [
        "menos- de 3 horas después de hoy",
        "menos - de 3 horas después de hoy",
        "menos -de 3 horas después de hoy",
        "menos--de 3 horas después de hoy",
        "no menos- de 3 horas después de hoy",
    ] {
        assert_eq!(mentions(&spanish, text), es_degraded, "{text}");
        assert_eq!(mentions(&english, text), Vec::new(), "en {text}");
    }
    // The joined heads still read as one range over the whole text.
    for (annotator, text) in [
        (&english, "less-than 3 hours after today"),
        (&english, "less\u{2060}than 3 hours after today"),
        (&spanish, "menos-de 3 horas después de hoy"),
        (&spanish, "menos\u{2060}de 3 horas después de hoy"),
    ] {
        assert_eq!(
            mention(annotator, text),
            (
                TimeKind::DateTimeRange,
                TimeGrain::Hour,
                "(2026-07-14T00,2026-07-14T03:00:00,PT3H)".to_owned(),
                seconds("2026-07-14T00:00"),
                seconds("2026-07-14T03:00"),
            ),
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
    // English keeps the strict upper edge on the grammar window so the
    // query negation step flips `no less than` to `>=`.
    let text = "less than 3 hours after today";
    let rows = TimeAnnotator::english().find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    let mut spans = rows.spans.iter();
    let (i, span) = spans.next().unwrap();
    assert!(spans.next().is_none(), "{text}");
    let row = rows.get(i);
    assert_eq!(&text[span.range()], text);
    assert_eq!(row.modifier.relation, Relation::Before, "{text}");
    assert_eq!(row.start, seconds("2026-07-14T00:00"), "{text}");
    assert_eq!(row.end, seconds("2026-07-14T03:00"), "{text}");
}

/// A `not` joined to `menos` stays outside the grammar mention: the
/// mention is the plain `menos` span, and the query layer extends over
/// the joined negation to the lower bound.
#[test]
fn joined_not_stays_outside_the_grammar_mention() {
    use turbo_analysis_layers::Relation;

    for text in ["not\u{2060}menos de 3 horas después de hoy", "not\u{2060}menos de 3 horas despues de hoy"] {
        let rows = TimeAnnotator::spanish().find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let mut spans = rows.spans.iter();
        let (i, span) = spans.next().unwrap();
        assert!(spans.next().is_none(), "{text}");
        let row = rows.get(i);
        assert_eq!(&text[span.range()], text.strip_prefix("not\u{2060}").unwrap(), "{text}");
        assert_eq!(row.modifier.relation, Relation::Before, "{text}");
        assert_eq!(row.start, seconds("2026-07-14T00:00"), "{text}");
        assert_eq!(row.end, seconds("2026-07-14T03:00"), "{text}");
    }
}

/// A no-less shift the clock cannot show whole is no lower bound: the
/// rule refuses it instead of truncating the inclusive bound, so no
/// mention spans the whole query.
#[test]
fn a_subsecond_no_less_shift_is_no_lower_bound() {
    for (annotator, text) in [
        (TimeAnnotator::english(), "no less than 1.5 seconds after today"),
        (TimeAnnotator::english(), "not less than 1.5 seconds after today"),
        (TimeAnnotator::english(), "no less than 1 day and 1.5 seconds after today"),
        (TimeAnnotator::dutch(), "niet minder dan 1,5 seconde na vandaag"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let whole: Vec<_> = rows.spans.iter().map(|(_, span)| &text[span.range()]).collect();
        assert!(!whole.contains(&text), "{text}: {whole:?}");
    }
}
