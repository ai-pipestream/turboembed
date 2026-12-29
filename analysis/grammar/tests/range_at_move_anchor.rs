//! A range whose start is the anchor day of a move right before it
//! (`36 hours after today to tomorrow`, #4558) forms no range from
//! that day: the moved point and the end bound keep their own
//! mentions, in English, Spanish and Dutch, for clock lengths and
//! fractions of a day. Plain ranges from the same day still form.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Each mention of `text` as (surface, start) in epoch seconds, read
/// on 2026-07-14.
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, Option<i64>)> {
    let rows = annotator.find(text, ViewId::SOURCE, Some(DateTime::parse("2026-07-14T00:00:00").unwrap()));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans.iter().map(|(ix, span)| (text[span.range()].to_string(), rows.get(ix).start)).collect()
}

type Case<'a> = (&'a TimeAnnotator, &'a str, &'a [(&'a str, &'a str)]);

#[test]
fn no_range_starts_at_a_moves_anchor() {
    let cases: &[Case<'_>] = &[
        (
            &TimeAnnotator::english(),
            "36 hours after today to tomorrow",
            &[("36 hours after today", "2026-07-15T12:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "2 hours after today through tomorrow",
            &[("2 hours after today", "2026-07-14T02:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "1.5 days after today to 2 days after today",
            &[("1.5 days after today", "2026-07-15T12:00:00"), ("2 days after today", "2026-07-16T00:00:00")],
        ),
        (
            &TimeAnnotator::spanish(),
            "36 horas después de hoy a mañana",
            &[("36 horas después de hoy", "2026-07-15T12:00:00"), ("mañana", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::dutch(),
            "36 uur na vandaag tot morgen",
            &[("36 uur na vandaag", "2026-07-15T12:00:00"), ("tot morgen", "")],
        ),
    ];
    for (annotator, text, want) in cases {
        let want: Vec<(String, Option<i64>)> =
            want.iter().map(|(s, t)| (s.to_string(), (!t.is_empty()).then(|| at(t)))).collect();
        assert_eq!(mentions(annotator, text), want, "{text}");
    }
}

#[test]
fn plain_ranges_still_form() {
    for (annotator, text, start, end) in [
        (&TimeAnnotator::english(), "today to tomorrow", "2026-07-14T00:00:00", "2026-07-15T00:00:00"),
        (&TimeAnnotator::english(), "from today to tomorrow", "2026-07-14T00:00:00", "2026-07-15T00:00:00"),
        (&TimeAnnotator::spanish(), "hoy a mañana", "2026-07-14T00:00:00", "2026-07-15T00:00:00"),
        (&TimeAnnotator::dutch(), "vandaag tot morgen", "2026-07-14T00:00:00", "2026-07-15T00:00:00"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, Some(DateTime::parse("2026-07-14T00:00:00").unwrap()));
        let got: Vec<_> = rows
            .spans
            .iter()
            .map(|(ix, span)| {
                let m = rows.get(ix);
                (text[span.range()].to_string(), m.start, m.end)
            })
            .collect();
        assert_eq!(got, vec![(text.to_string(), Some(at(start)), Some(at(end)))], "{text}");
    }
}

/// Vague amounts and prefixed relations guard the anchor at the
/// document level too. `few` and `several` have their query twins in
/// analysis/query/tests/range_at_move_anchor.rs (#4768).
#[test]
fn vague_and_prefixed_moves_keep_their_mentions() {
    let cases: &[Case<'_>] = &[
        (
            &TimeAnnotator::english(),
            "36 hours from today to tomorrow",
            &[("36 hours from today", "2026-07-15T12:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "36h after today to tomorrow",
            &[("36h after today", "2026-07-15T12:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "few hours after today to tomorrow",
            &[("few hours after today", "2026-07-14T03:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "a few hours after today to tomorrow",
            &[("a few hours after today", "2026-07-14T03:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "several hours after today to tomorrow",
            &[("several hours after today", "2026-07-14T03:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::spanish(),
            "doce horas después de hoy hasta mañana",
            &[("doce horas después de hoy", "2026-07-14T12:00:00"), ("hasta mañana", "")],
        ),
        (
            &TimeAnnotator::spanish(),
            "36 horas a partir de hoy hasta mañana",
            &[("36 horas a partir de hoy", "2026-07-15T12:00:00"), ("hasta mañana", "")],
        ),
        (
            &TimeAnnotator::dutch(),
            "twaalf uur na vandaag tot morgen",
            &[("twaalf uur na vandaag", "2026-07-14T12:00:00"), ("tot morgen", "")],
        ),
    ];
    for (annotator, text, want) in cases {
        let want: Vec<(String, Option<i64>)> =
            want.iter().map(|(s, t)| (s.to_string(), (!t.is_empty()).then(|| at(t)))).collect();
        assert_eq!(mentions(annotator, text), want, "{text}");
    }
}

/// A range that opens with `from`, `a partir de` or `vanaf` keeps a
/// named day in a document too: the hours of a schedule are a length
/// and its days a range, never a move from the first day.
#[test]
fn a_from_range_keeps_a_named_day() {
    for (annotator, text, range, start, end) in [
        (
            &TimeAnnotator::english(),
            "open 24 hours from Monday to Friday",
            "from Monday to Friday",
            "2026-07-13T00:00:00",
            "2026-07-17T00:00:00",
        ),
        (
            &TimeAnnotator::english(),
            "45 minutes from July 20 to July 25",
            "from July 20 to July 25",
            "2026-07-20T00:00:00",
            "2026-07-25T00:00:00",
        ),
        (
            &TimeAnnotator::spanish(),
            "8 horas a partir del lunes hasta el viernes",
            "a partir del lunes hasta el viernes",
            "2026-07-13T00:00:00",
            "2026-07-17T00:00:00",
        ),
        (
            &TimeAnnotator::dutch(),
            "8 uur vanaf maandag tot vrijdag",
            "vanaf maandag tot vrijdag",
            "2026-07-13T00:00:00",
            "2026-07-17T00:00:00",
        ),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, Some(DateTime::parse("2026-07-14T00:00:00").unwrap()));
        assert_eq!(rows.check(), Ok(()), "{text}");
        let got: Vec<_> = rows
            .spans
            .iter()
            .map(|(ix, span)| (text[span.range()].to_string(), rows.get(ix).start, rows.get(ix).end))
            .filter(|(surface, _, _)| surface == range)
            .collect();
        assert_eq!(got, vec![(range.to_string(), Some(at(start)), Some(at(end)))], "{text}");
    }
}

/// A repeat, a window or cap, and a Dutch clock after `om` are no
/// move: each keeps its own mention and the range after it stays
/// whole, as on main.
#[test]
fn a_repeat_window_or_clock_keeps_its_range() {
    let cases: &[Case<'_>] = &[
        (
            &TimeAnnotator::english(),
            "every 8 hours from today to Friday",
            &[("every 8 hours", ""), ("from today to Friday", "2026-07-14T00:00:00")],
        ),
        (
            &TimeAnnotator::spanish(),
            "cada 8 horas a partir de hoy hasta el viernes",
            &[("cada 8 horas", ""), ("a partir de hoy hasta el viernes", "2026-07-14T00:00:00")],
        ),
        (
            &TimeAnnotator::dutch(),
            "elke 8 uur vanaf vandaag tot vrijdag",
            &[("elke 8 uur", ""), ("vanaf vandaag tot vrijdag", "2026-07-14T00:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "delivery within 24 hours from today to Friday",
            &[("within 24 hours", "2026-07-14T00:00:00"), ("from today to Friday", "2026-07-14T00:00:00")],
        ),
        (
            &TimeAnnotator::dutch(),
            "binnen 24 uur vanaf vandaag tot vrijdag",
            &[("binnen 24 uur", "2026-07-14T00:00:00"), ("vanaf vandaag tot vrijdag", "2026-07-14T00:00:00")],
        ),
    ];
    for (annotator, text, want) in cases {
        let want: Vec<(String, Option<i64>)> =
            want.iter().map(|(s, t)| (s.to_string(), (!t.is_empty()).then(|| at(t)))).collect();
        assert_eq!(mentions(annotator, text), want, "{text}");
    }
    let got = mentions(&TimeAnnotator::dutch(), "winkel open om 9 uur vanaf morgen tot vrijdag");
    assert_eq!(
        got,
        vec![
            ("9 uur".to_string(), Some(32_400)),
            ("vanaf morgen tot vrijdag".to_string(), Some(at("2026-07-15T00:00:00")))
        ]
    );
    let got = mentions(&TimeAnnotator::dutch(), "om 14:30 uur vanaf vandaag tot vrijdag");
    assert_eq!(
        got,
        vec![
            ("14:30 uur".to_string(), Some(52_200)),
            ("vanaf vandaag tot vrijdag".to_string(), Some(at("2026-07-14T00:00:00")))
        ]
    );
}

/// Beyond the listed heads, a length under any word keeps its
/// mention and the range after it: Dutch opening hours with no
/// `om`, a Spanish clock, a period head in each language, a cap
/// spelled out, and a length of two units.
#[test]
fn a_length_under_any_word_keeps_its_range() {
    let tomorrow = "2026-07-15T00:00:00";
    let today = "2026-07-14T00:00:00";
    let nine = "1970-01-01T09:00:00";
    let cases: &[Case<'_>] = &[
        (
            &TimeAnnotator::dutch(),
            "winkel open van 9 tot 17 uur vanaf morgen tot vrijdag",
            &[("van 9 tot 17 uur", nine), ("vanaf morgen tot vrijdag", tomorrow)],
        ),
        (
            &TimeAnnotator::dutch(),
            "tussen 9 en 17 uur vanaf morgen tot vrijdag",
            &[("tussen 9 en 17 uur", nine), ("vanaf morgen tot vrijdag", tomorrow)],
        ),
        (
            &TimeAnnotator::dutch(),
            "9-17 uur vanaf morgen tot vrijdag",
            &[("9-17 uur", nine), ("vanaf morgen tot vrijdag", tomorrow)],
        ),
        (
            &TimeAnnotator::dutch(),
            "rond 9 uur vanaf morgen tot vrijdag",
            &[("rond 9 uur", nine), ("vanaf morgen tot vrijdag", tomorrow)],
        ),
        (
            &TimeAnnotator::spanish(),
            "abre a las 9 horas a partir de mañana hasta el viernes",
            &[("9 horas", nine), ("a partir de mañana hasta el viernes", tomorrow)],
        ),
        (
            &TimeAnnotator::dutch(),
            "de komende 48 uur vanaf vandaag tot vrijdag",
            &[("komende 48 uur", today), ("vanaf vandaag tot vrijdag", today)],
        ),
        (
            &TimeAnnotator::spanish(),
            "próximas 48 horas a partir de hoy hasta el viernes",
            &[("próximas 48 horas", today), ("a partir de hoy hasta el viernes", today)],
        ),
        (
            &TimeAnnotator::spanish(),
            "últimas 48 horas a partir de hoy hasta el viernes",
            &[("últimas 48 horas", "2026-07-12T00:00:00"), ("a partir de hoy hasta el viernes", today)],
        ),
        (
            &TimeAnnotator::english(),
            "upcoming 48 hours from today to Friday",
            &[("upcoming 48 hours", today), ("from today to Friday", today)],
        ),
        (
            &TimeAnnotator::english(),
            "previous 48 hours from today to Friday",
            &[("previous 48 hours", "2026-07-12T00:00:00"), ("from today to Friday", today)],
        ),
        (
            &TimeAnnotator::english(),
            "maximum of 8 hours from today to Friday",
            &[("maximum of 8 hours", ""), ("from today to Friday", today)],
        ),
        (
            &TimeAnnotator::dutch(),
            "maximaal 8 uur vanaf vandaag tot vrijdag",
            &[("maximaal 8 uur", ""), ("vanaf vandaag tot vrijdag", today)],
        ),
        (
            &TimeAnnotator::english(),
            "within 2 hours and 30 minutes from today to Friday",
            &[("within 2 hours and 30 minutes", today), ("from today to Friday", today)],
        ),
        (
            &TimeAnnotator::english(),
            "up to 2 hours and 30 minutes from today to Friday",
            &[("up to 2 hours and 30 minutes", ""), ("from today to Friday", today)],
        ),
        (
            &TimeAnnotator::english(),
            "every 2 hours 30 minutes from today to Friday",
            &[("2 hours 30 minutes", ""), ("from today to Friday", today)],
        ),
    ];
    for (annotator, text, want) in cases {
        let want: Vec<(String, Option<i64>)> =
            want.iter().map(|(s, t)| (s.to_string(), (!t.is_empty()).then(|| at(t)))).collect();
        assert_eq!(mentions(annotator, text), want, "{text}");
    }
}

/// Opening hours whose first clock carries minutes keep the clock
/// range and the day range after it in the document grammar too,
/// as on main: the minutes of `9:00` and the Spanish `a` before
/// `17` are no parts of a length, so `17 horas` builds no move.
#[test]
fn a_clock_with_minutes_keeps_its_ranges() {
    let day = |s: &str| Some(at(s));
    type SpanCase<'a> = (&'a TimeAnnotator, &'a str, &'a [(&'a str, Option<i64>, Option<i64>)]);
    let cases: &[SpanCase<'_>] = &[
        (
            &TimeAnnotator::spanish(),
            "de 9:00 a 17 horas a partir de mañana hasta el viernes",
            &[
                ("de 9:00 a 17", Some(32_400), Some(61_200)),
                ("a partir de mañana hasta el viernes", day("2026-07-15T00:00:00"), day("2026-07-17T00:00:00")),
            ],
        ),
        (
            &TimeAnnotator::spanish(),
            "de 9:30 a 14 horas a partir de hoy hasta el domingo",
            &[
                ("de 9:30 a 14", Some(34_200), Some(50_400)),
                ("a partir de hoy hasta el domingo", day("2026-07-14T00:00:00"), day("2026-07-19T00:00:00")),
            ],
        ),
        (
            &TimeAnnotator::spanish(),
            "de 10:00 a 20h a partir de hoy hasta el domingo",
            &[
                ("de 10:00 a 20h", Some(36_000), Some(72_000)),
                ("a partir de hoy hasta el domingo", day("2026-07-14T00:00:00"), day("2026-07-19T00:00:00")),
            ],
        ),
        (
            &TimeAnnotator::dutch(),
            "tussen 10:00 en 20 uur vanaf vandaag tot zondag",
            &[
                ("tussen 10:00 en 20 uur", Some(36_000), Some(72_000)),
                ("vanaf vandaag tot zondag", day("2026-07-14T00:00:00"), day("2026-07-19T00:00:00")),
            ],
        ),
        // Control: the English spelling already reads this way.
        (
            &TimeAnnotator::english(),
            "from 9:00 to 17 hours from tomorrow to Friday",
            &[
                ("from 9:00 to 17", Some(32_400), Some(61_200)),
                ("from tomorrow to Friday", day("2026-07-15T00:00:00"), day("2026-07-17T00:00:00")),
            ],
        ),
    ];
    for (annotator, text, want) in cases {
        let rows = annotator.find(text, ViewId::SOURCE, Some(DateTime::parse("2026-07-14T00:00:00").unwrap()));
        assert_eq!(rows.check(), Ok(()), "{text}");
        let got: Vec<_> = rows
            .spans
            .iter()
            .map(|(ix, span)| {
                let m = rows.get(ix);
                (text[span.range()].to_string(), m.start, m.end)
            })
            .collect();
        let want: Vec<_> = want.iter().map(|(s, a, b)| (s.to_string(), *a, *b)).collect();
        assert_eq!(got, want, "{text}");
    }
}

/// The article of a vague amount belongs to it, so a cap keeps the whole
/// length and the move does not start at `few`, `couple` or `paar`.
#[test]
fn a_cap_keeps_a_vague_amount_with_its_article() {
    for (annotator, text, want) in [
        (TimeAnnotator::english(), "up to a few hours after 5pm", ["up to a few hours", "after 5pm"]),
        (TimeAnnotator::english(), "up to a couple of hours after 5pm", ["up to a couple of hours", "after 5pm"]),
        (
            TimeAnnotator::english(),
            "less than a few hours before tomorrow",
            ["less than a few hours", "before tomorrow"],
        ),
        (TimeAnnotator::dutch(), "hooguit een paar uur na 17:00", ["hooguit een paar uur", "na 17:00"]),
    ] {
        let got: Vec<String> = mentions(&annotator, text).into_iter().map(|(surface, _)| surface).collect();
        assert_eq!(got, want, "{text}");
    }
}

/// Every cap of the shared table keeps the range from the anchor day,
/// as `at most` and `como máximo` do: the Dutch caps and `a maximum
/// of`. So does a window head over a vague amount, whose move must not
/// start behind the article and leave `within a` unread.
#[test]
fn a_cap_or_a_window_head_keeps_the_range_after_its_length() {
    for (annotator, text, want) in [
        (TimeAnnotator::dutch(), "maximaal 3 uur na vandaag tot morgen", ["maximaal 3 uur", "vandaag tot morgen"]),
        (TimeAnnotator::dutch(), "hoogstens 3 uur na vandaag tot morgen", ["hoogstens 3 uur", "vandaag tot morgen"]),
        (
            TimeAnnotator::dutch(),
            "hooguit een paar uur na vandaag tot vrijdag",
            ["hooguit een paar uur", "vandaag tot vrijdag"],
        ),
        (
            TimeAnnotator::english(),
            "a maximum of 3 hours after today to Friday",
            ["a maximum of 3 hours", "today to Friday"],
        ),
        (
            TimeAnnotator::english(),
            "a maximum of a couple of hours after today to Friday",
            ["a maximum of a couple of hours", "today to Friday"],
        ),
        (
            TimeAnnotator::english(),
            "within a couple of hours after today to Friday",
            ["within a couple of hours", "today to Friday"],
        ),
        (
            TimeAnnotator::english(),
            "within a few hours after today to Friday",
            ["within a few hours", "today to Friday"],
        ),
        // With no range end the window keeps its article and its length too.
        (TimeAnnotator::english(), "within a couple of hours after 5pm", ["within a couple of hours", "after 5pm"]),
    ] {
        let got: Vec<String> = mentions(&annotator, text).into_iter().map(|(surface, _)| surface).collect();
        assert_eq!(got, want, "{text}");
    }
    // A move stands only where the language reads the letter as a
    // unit: English glued to its figure, Spanish the hour, Dutch none.
    // Elsewhere the range keeps the reading main gives it.
    for (annotator, text, want) in [
        (TimeAnnotator::dutch(), "36h na vandaag tot morgen", vec!["vandaag tot morgen"]),
        (TimeAnnotator::dutch(), "36h vanaf vandaag tot morgen", vec!["vanaf vandaag tot morgen"]),
        (TimeAnnotator::english(), "36h after today to tomorrow", vec!["36h after today", "tomorrow"]),
        (TimeAnnotator::english(), "36 h after today to tomorrow", vec!["today to tomorrow"]),
        (TimeAnnotator::spanish(), "36 h después de hoy hasta mañana", vec!["36 h después de hoy", "hasta mañana"]),
        (TimeAnnotator::spanish(), "1,5 d después de hoy hasta el viernes", vec!["después de hoy hasta el viernes"]),
    ] {
        let got: Vec<String> = mentions(&annotator, text).into_iter().map(|(surface, _)| surface).collect();
        assert_eq!(got, want, "{text}");
    }
    // The bare length still moves: the heads above are what keeps the range.
    let bare: Vec<String> = mentions(&TimeAnnotator::dutch(), "3 uur na vandaag tot morgen")
        .into_iter()
        .map(|(surface, _)| surface)
        .collect();
    assert_eq!(bare, ["3 uur na vandaag", "tot morgen"]);
}

/// A move starts at the first word of its amount. Under a head the
/// last word of a longer amount (`five hours after today` of `max
/// twenty five hours after today to Friday`) starts none, so the
/// whole length stands and the range after it keeps its reading.
/// With no head the whole amount moves.
#[test]
fn the_last_word_of_an_amount_starts_no_move_before_a_range() {
    for (text, want) in [
        ("max twenty five hours after today to Friday", ["twenty five hours", "today to Friday"]),
        ("under twenty five hours after today to Friday", ["twenty five hours", "today to Friday"]),
        ("no later than twenty five hours before today to Friday", ["twenty five hours", "today to Friday"]),
        ("twenty five hours after today to Friday", ["twenty five hours after today", "Friday"]),
        ("two and a half hours after today to Friday", ["two and a half hours after today", "Friday"]),
    ] {
        let got: Vec<String> =
            mentions(&TimeAnnotator::english(), text).into_iter().map(|(surface, _)| surface).collect();
        assert_eq!(got, want, "{text}");
    }
    // A match that starts at the first word of its amount is whole: a
    // bare `de` before it is no head, and the move stands as it does alone.
    let whole: Vec<String> = mentions(&TimeAnnotator::spanish(), "un vuelo de tres horas después de hoy a mañana")
        .into_iter()
        .map(|(surface, _)| surface)
        .collect();
    assert_eq!(whole, ["tres horas después de hoy", "mañana"]);
    // The two guards ask the same head, so one reading always stands.
    // Dutch reads only the last word of a spaced `vijf en twintig`, on
    // main too: under a cap the range stays whole, and with no head the
    // move stands and the end reads alone, never a length, a bare `na
    // vandaag` and a bare end.
    let surfaces = |text: &str| -> Vec<String> {
        mentions(&TimeAnnotator::dutch(), text).into_iter().map(|(surface, _)| surface).collect()
    };
    let capped = surfaces("maximaal vijf en twintig uur na vandaag tot vrijdag");
    assert_eq!(capped.last().map(String::as_str), Some("vandaag tot vrijdag"), "{capped:?}");
    let bare = surfaces("vijf en twintig uur na vandaag tot vrijdag");
    assert_eq!(bare.len(), 2, "{bare:?}");
    assert_eq!(bare.last().map(String::as_str), Some("tot vrijdag"), "{bare:?}");
}
