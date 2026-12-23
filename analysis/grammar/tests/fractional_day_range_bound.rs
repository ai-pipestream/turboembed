//! A day range whose one bound is moved by a fraction of a day
//! (#4555) resolves to the end of the hour the move lands in, in
//! English, Spanish and Dutch. A fraction that is no whole number
//! of hours resolves no range and the bounds keep their own mentions.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Each mention of `text` as (surface, start, end) in epoch seconds,
/// read on 2026-07-14.
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, Option<i64>, Option<i64>)> {
    let rows = annotator.find(text, ViewId::SOURCE, Some(DateTime::parse("2026-07-14T00:00:00").unwrap()));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let m = rows.get(ix);
            (text[span.range()].to_string(), m.start, m.end)
        })
        .collect()
}

#[test]
fn a_fractional_day_bound_resolves_the_range() {
    let cases: &[(&TimeAnnotator, &str, &str, &str)] = &[
        (
            &TimeAnnotator::english(),
            "between Monday and 1.5 days after today",
            "2026-07-13T00:00:00",
            "2026-07-15T13:00:00",
        ),
        (
            &TimeAnnotator::english(),
            "from Monday to 1.5 days after today",
            "2026-07-13T00:00:00",
            "2026-07-15T13:00:00",
        ),
        (
            &TimeAnnotator::spanish(),
            "entre el lunes y 1,5 días después de hoy",
            "2026-07-13T00:00:00",
            "2026-07-15T13:00:00",
        ),
        (
            &TimeAnnotator::dutch(),
            "tussen maandag en 1,5 dagen na vandaag",
            "2026-07-13T00:00:00",
            "2026-07-15T13:00:00",
        ),
    ];
    for (annotator, text, start, end) in cases {
        assert_eq!(mentions(annotator, text), vec![(text.to_string(), Some(at(start)), Some(at(end)))], "{text}");
    }
}

#[test]
fn an_unresolvable_bound_keeps_both_mentions() {
    let english = TimeAnnotator::english();
    for text in ["between Monday and 1.1 days after today", "between Monday and 36 hours after today"] {
        let got = mentions(&english, text);
        assert_eq!(got.len(), 2, "{text}: {got:?}");
        assert!(got.iter().all(|(surface, ..)| surface != text), "{text}: read as one range");
    }
    // The whole-day twin still reads its day range.
    assert_eq!(
        mentions(&english, "between Monday and 2 days after today"),
        vec![(
            "between Monday and 2 days after today".to_string(),
            Some(at("2026-07-13T00:00:00")),
            Some(at("2026-07-16T00:00:00"))
        )]
    );
}

fn mentions_at(annotator: &TimeAnnotator, text: &str, reference: &str) -> Vec<(String, Option<i64>, Option<i64>)> {
    let rows = annotator.find(text, ViewId::SOURCE, Some(DateTime::parse(reference).unwrap()));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let m = rows.get(ix);
            (text[span.range()].to_string(), m.start, m.end)
        })
        .collect()
}

/// An inverted fractional range candidate must decline so both
/// standalone mentions survive, as on main under #4007. Building the
/// Between span first shadows both mentions when the resolver then
/// rejects the backward range.
#[test]
fn an_inverted_fractional_bound_keeps_both_mentions() {
    let cases: &[(&TimeAnnotator, &str, &str, &str)] = &[
        (&TimeAnnotator::english(), "between tomorrow and 0.5 days after today", "tomorrow", "0.5 days after today"),
        (&TimeAnnotator::english(), "between Monday and 1.5 days ago", "Monday", "1.5 days ago"),
        (&TimeAnnotator::english(), "between Monday and 1.5 days before today", "Monday", "1.5 days before today"),
        (
            &TimeAnnotator::english(),
            "between 1.5 days after today and last Monday",
            "1.5 days after today",
            "last Monday",
        ),
        (
            &TimeAnnotator::english(),
            "between next Monday and 1.5 days after today",
            "next Monday",
            "1.5 days after today",
        ),
        (&TimeAnnotator::english(), "between 1.5 days after today and today", "1.5 days after today", "today"),
        (&TimeAnnotator::english(), "between 1.5 days after today and yesterday", "1.5 days after today", "yesterday"),
        (
            &TimeAnnotator::english(),
            "between 1.5 days after today and 2026-07-10",
            "1.5 days after today",
            "2026-07-10",
        ),
        (&TimeAnnotator::spanish(), "entre mañana y 0,5 días después de hoy", "mañana", "0,5 días después de hoy"),
        (&TimeAnnotator::dutch(), "tussen morgen en 0,5 dagen na vandaag", "morgen", "0,5 dagen na vandaag"),
        (
            &TimeAnnotator::spanish(),
            "entre el próximo lunes y 1,5 días después de hoy",
            "próximo lunes",
            "1,5 días después de hoy",
        ),
        (
            &TimeAnnotator::dutch(),
            "tussen volgende maandag en 1,5 dagen na vandaag",
            "volgende maandag",
            "1,5 dagen na vandaag",
        ),
    ];
    for (annotator, text, plain, moved) in cases {
        let got = mentions(annotator, text);
        assert_eq!(got.len(), 2, "{text}: {got:?}");
        assert!(got.iter().all(|(surface, ..)| surface != text), "{text}: read as one range {got:?}");
        assert!(got.iter().any(|(surface, ..)| surface.contains(plain)), "{text}: plain bound lost in {got:?}");
        assert!(got.iter().any(|(surface, ..)| surface.contains(moved)), "{text}: moved bound lost in {got:?}");
    }
    // The tomorrow row keeps the July 14 midday point main preserves.
    let got = mentions(&TimeAnnotator::english(), "between tomorrow and 0.5 days after today");
    assert!(got.contains(&("0.5 days after today".to_string(), Some(at("2026-07-14T12:00:00")), None)), "{got:?}");
}

/// A declined range keeps the relation each bound carries on its
/// own (`vanaf morgen`, `tot ...`, `until Friday`, `desde ...`,
/// `hasta ...`), as main reads those standalone mentions.
#[test]
fn a_declined_range_keeps_each_bounds_relation() {
    let cases: &[(&TimeAnnotator, &str, &[&str])] = &[
        (
            &TimeAnnotator::dutch(),
            "vanaf morgen tot 0,5 dagen na vandaag",
            &["vanaf morgen", "tot 0,5 dagen na vandaag"],
        ),
        (
            &TimeAnnotator::english(),
            "from 1.5 weeks after today until Friday",
            &["1.5 weeks after today", "until Friday"],
        ),
        (
            &TimeAnnotator::spanish(),
            "desde el próximo lunes hasta 1,5 días después de hoy",
            &["desde el próximo lunes", "hasta 1,5 días después de hoy"],
        ),
        (
            &TimeAnnotator::spanish(),
            "a partir de mañana hasta 0,5 días después de hoy",
            &["a partir de mañana", "hasta 0,5 días después de hoy"],
        ),
        (
            &TimeAnnotator::spanish(),
            "a partir del próximo lunes hasta 1,5 días después de hoy",
            &["a partir del próximo lunes", "hasta 1,5 días después de hoy"],
        ),
        (
            &TimeAnnotator::spanish(),
            "de mañana hasta 0,5 días después de hoy",
            &["mañana", "hasta 0,5 días después de hoy"],
        ),
        (
            &TimeAnnotator::spanish(),
            "por la mañana hasta 1,5 días antes de hoy",
            &["por la mañana", "hasta 1,5 días antes de hoy"],
        ),
        (
            &TimeAnnotator::english(),
            "starting tomorrow until 0.5 days after today",
            &["starting tomorrow", "until 0.5 days after today"],
        ),
        (&TimeAnnotator::dutch(), "na morgen tot 0,5 dagen na vandaag", &["na morgen", "tot 0,5 dagen na vandaag"]),
        (
            &TimeAnnotator::dutch(),
            "uiterlijk morgen tot 0,5 dagen na vandaag",
            &["uiterlijk morgen", "tot 0,5 dagen na vandaag"],
        ),
    ];
    for (annotator, text, want) in cases {
        let got: Vec<String> = mentions(annotator, text).into_iter().map(|(surface, ..)| surface).collect();
        assert_eq!(got, *want, "{text}");
    }
}

/// A first bound that only closes a longer time (a clock, a part of
/// the day, a counted move, a set) is written once, in full: never
/// cut apart by a forward range and never written over the shorter
/// mention already standing in its words (`mentions` rejects an
/// overlap). The Spanish longer span keeps its article; every other
/// reading is main's. The whole-day twin and a paragraph break keep
/// their readings.
#[test]
fn a_longer_first_time_is_written_once_in_full() {
    type Want = Vec<(&'static str, Option<i64>, Option<i64>)>;
    let point = |surface: &'static str, start: &str| (surface, Some(at(start)), None);
    let upto = |surface: &'static str, end: &str| (surface, None, Some(at(end)));
    let cases: &[(&TimeAnnotator, &str, Want)] = &[
        (
            &TimeAnnotator::english(),
            "9am tomorrow until 0.5 days after today",
            vec![
                point("9am tomorrow", "2026-07-15T09:00:00"),
                upto("until 0.5 days after today", "2026-07-14T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::english(),
            "9am tomorrow until 1.5 days ago",
            vec![point("9am tomorrow", "2026-07-15T09:00:00"), upto("until 1.5 days ago", "2026-07-12T12:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "noon today until 1.5 days ago",
            vec![point("noon today", "2026-07-14T12:00:00"), upto("until 1.5 days ago", "2026-07-12T12:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "the morning of tomorrow to 1.5 days ago",
            vec![
                ("morning of tomorrow", Some(at("2026-07-15T08:00:00")), Some(at("2026-07-15T12:00:00"))),
                point("1.5 days ago", "2026-07-12T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::english(),
            "a week from tomorrow until 1.5 days ago",
            vec![
                point("a week from tomorrow", "2026-07-22T00:00:00"),
                upto("until 1.5 days ago", "2026-07-12T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::english(),
            "9am tomorrow to 1.5 days after today",
            vec![point("9am tomorrow", "2026-07-15T09:00:00"), point("1.5 days after today", "2026-07-15T12:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "noon on Friday to 1.5 days after today",
            vec![point("noon on Friday", "2026-07-17T12:00:00"), point("1.5 days after today", "2026-07-15T12:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "a week from Monday to 1.5 days after today",
            vec![
                point("a week from Monday", "2026-07-27T00:00:00"),
                point("1.5 days after today", "2026-07-15T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::english(),
            "every Friday to 1.5 days after today",
            vec![("every Friday", None, None), point("1.5 days after today", "2026-07-15T12:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "late Friday to 1.5 days after today",
            vec![
                ("late Friday", Some(at("2026-07-17T12:00:00")), Some(at("2026-07-18T00:00:00"))),
                point("1.5 days after today", "2026-07-15T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::spanish(),
            "mañana por la mañana hasta 1,5 días antes de hoy",
            vec![
                ("mañana por la mañana", Some(at("2026-07-15T08:00:00")), Some(at("2026-07-15T12:00:00"))),
                upto("hasta 1,5 días antes de hoy", "2026-07-12T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::spanish(),
            "el lunes por la mañana hasta 1,5 días antes de hoy",
            vec![
                ("el lunes por la mañana", Some(at("2026-07-20T08:00:00")), Some(at("2026-07-20T12:00:00"))),
                upto("hasta 1,5 días antes de hoy", "2026-07-12T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::spanish(),
            "a las 9 de la mañana hasta 0,5 días después de hoy",
            vec![
                ("las 9 de la mañana", Some(32_400), None),
                upto("hasta 0,5 días después de hoy", "2026-07-14T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::spanish(),
            "el lunes por la mañana hasta 1,5 días después de hoy",
            vec![
                ("el lunes por la mañana", Some(at("2026-07-20T08:00:00")), Some(at("2026-07-20T12:00:00"))),
                upto("hasta 1,5 días después de hoy", "2026-07-15T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::spanish(),
            "por la mañana hasta 1,5 días después de hoy",
            vec![
                ("por la mañana", Some(28_800), Some(43_200)),
                upto("hasta 1,5 días después de hoy", "2026-07-15T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::spanish(),
            "esta mañana hasta 1,5 días después de hoy",
            vec![
                ("esta mañana", Some(at("2026-07-14T08:00:00")), Some(at("2026-07-14T12:00:00"))),
                upto("hasta 1,5 días después de hoy", "2026-07-15T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::spanish(),
            "el lunes próximo hasta 1,5 días después de hoy",
            vec![
                point("lunes próximo", "2026-07-20T00:00:00"),
                upto("hasta 1,5 días después de hoy", "2026-07-15T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::dutch(),
            "om 9 uur morgen tot 0,5 dagen na vandaag",
            vec![point("9 uur morgen", "2026-07-15T09:00:00"), upto("tot 0,5 dagen na vandaag", "2026-07-14T12:00:00")],
        ),
        (
            &TimeAnnotator::dutch(),
            "vanmorgen tot 1,5 dagen na vandaag",
            vec![
                ("vanmorgen", Some(at("2026-07-14T08:00:00")), Some(at("2026-07-14T12:00:00"))),
                upto("tot 1,5 dagen na vandaag", "2026-07-15T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::dutch(),
            "vanmorgen tot 0,5 dagen voor vandaag",
            vec![
                ("vanmorgen", Some(at("2026-07-14T08:00:00")), Some(at("2026-07-14T12:00:00"))),
                upto("tot 0,5 dagen voor vandaag", "2026-07-13T12:00:00"),
            ],
        ),
        (
            &TimeAnnotator::english(),
            "9am tomorrow to 2 days after today",
            vec![
                ("9am", Some(32_400), None),
                ("tomorrow to 2 days after today", Some(at("2026-07-15T00:00:00")), Some(at("2026-07-16T00:00:00"))),
            ],
        ),
        (
            &TimeAnnotator::english(),
            "9am\n\ntomorrow to 1.5 days after today",
            vec![
                ("9am", Some(32_400), None),
                ("tomorrow to 1.5 days after today", Some(at("2026-07-15T00:00:00")), Some(at("2026-07-15T13:00:00"))),
            ],
        ),
    ];
    for (annotator, text, want) in cases {
        let want: Vec<(String, Option<i64>, Option<i64>)> =
            want.iter().map(|(s, a, b)| ((*s).to_string(), *a, *b)).collect();
        assert_eq!(mentions(annotator, text), want, "{text}");
    }
}

/// A length before `from <day> to <day>` keeps the length mention
/// and the range mention, as on main: the `from` opens the range,
/// it is not the word the fraction counts from. The counted-from
/// point with no range end keeps its own mention.
#[test]
fn a_length_before_a_range_keeps_both_mentions() {
    type Want = Vec<(&'static str, Option<i64>, Option<i64>)>;
    let cases: &[(&TimeAnnotator, &str, Want)] = &[
        (
            &TimeAnnotator::english(),
            "childcare half day from Monday to Friday",
            vec![
                ("half day", None, None),
                ("from Monday to Friday", Some(at("2026-07-13T00:00:00")), Some(at("2026-07-17T00:00:00"))),
            ],
        ),
        (
            &TimeAnnotator::english(),
            "training 2.5 days from July 20 to July 22",
            vec![
                ("2.5 days", None, None),
                ("from July 20 to July 22", Some(at("2026-07-20T00:00:00")), Some(at("2026-07-22T00:00:00"))),
            ],
        ),
        (
            &TimeAnnotator::english(),
            "every 2.5 days from July 20 to August 20",
            vec![
                ("every 2.5 days", None, None),
                ("from July 20 to August 20", Some(at("2026-07-20T00:00:00")), Some(at("2026-08-20T00:00:00"))),
            ],
        ),
        (
            &TimeAnnotator::spanish(),
            "curso de 2,5 días a partir del lunes hasta el miércoles",
            vec![
                ("2,5 días", None, None),
                (
                    "a partir del lunes hasta el miércoles",
                    Some(at("2026-07-13T00:00:00")),
                    Some(at("2026-07-15T00:00:00")),
                ),
            ],
        ),
        (
            &TimeAnnotator::spanish(),
            "curso de 2,5 días después del lunes hasta el miércoles",
            vec![
                ("2,5 días", None, None),
                (
                    "después del lunes hasta el miércoles",
                    Some(at("2026-07-13T00:00:00")),
                    Some(at("2026-07-15T00:00:00")),
                ),
            ],
        ),
        (
            &TimeAnnotator::spanish(),
            "curso de 2,5 días antes del lunes hasta el miércoles",
            vec![
                ("2,5 días", None, None),
                (
                    "antes del lunes hasta el miércoles",
                    Some(at("2026-07-13T00:00:00")),
                    Some(at("2026-07-15T00:00:00")),
                ),
            ],
        ),
        (
            &TimeAnnotator::dutch(),
            "cursus 1,5 dagen vanaf maandag tot woensdag",
            vec![
                ("1,5 dagen", None, None),
                ("vanaf maandag tot woensdag", Some(at("2026-07-13T00:00:00")), Some(at("2026-07-15T00:00:00"))),
            ],
        ),
        (
            &TimeAnnotator::dutch(),
            "huur 2,5 dagen vanaf vrijdag tot zondag",
            vec![
                ("2,5 dagen", None, None),
                ("vanaf vrijdag tot zondag", Some(at("2026-07-17T00:00:00")), Some(at("2026-07-19T00:00:00"))),
            ],
        ),
        (
            &TimeAnnotator::english(),
            "1.5 days from today",
            vec![("1.5 days from today", Some(at("2026-07-15T12:00:00")), None)],
        ),
    ];
    for (annotator, text, want) in cases {
        let want: Vec<(String, Option<i64>, Option<i64>)> =
            want.iter().map(|(s, a, b)| ((*s).to_string(), *a, *b)).collect();
        assert_eq!(mentions(annotator, text), want, "{text}");
    }
}

/// `now` is no plain day bound of the fractional path: flooring it
/// to midnight would read a range wholly before a non-midnight
/// reference. Both orders keep their standalone mentions.
#[test]
fn a_now_bound_keeps_both_mentions_at_a_non_midnight_reference() {
    let english = TimeAnnotator::english();
    for text in [
        "between now and 0.5 days after today",
        "between 0.5 days after today and now",
        "between 1.5 days after today and now",
    ] {
        let got = mentions_at(&english, text, "2026-07-14T17:51:43");
        assert_eq!(got.len(), 2, "{text}: {got:?}");
        assert!(got.iter().all(|(surface, ..)| surface != text), "{text}: read as one range {got:?}");
        assert!(got.iter().any(|(surface, ..)| surface == "now"), "{text}: now lost in {got:?}");
    }
}

/// A day bound named at its start ends the range at that midnight,
/// as the whole-day twins do, not at the end of that day. The plain
/// day twin still takes in its whole day.
#[test]
fn a_range_ending_at_the_start_of_a_day_ends_there() {
    let (e, s, n) = (TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch());
    let cases: &[(&TimeAnnotator, &str, &str, &str)] = &[
        (&e, "between 1.5 days after today and the start of Friday", "2026-07-15T12:00:00", "2026-07-17T00:00:00"),
        (&e, "from 1.5 days ago to the beginning of tomorrow", "2026-07-12T12:00:00", "2026-07-15T00:00:00"),
        (&s, "entre 1,5 días después de hoy y principios del viernes", "2026-07-15T12:00:00", "2026-07-17T00:00:00"),
        (&n, "van 1,5 dagen na vandaag tot begin vrijdag", "2026-07-15T12:00:00", "2026-07-17T00:00:00"),
        (&e, "between 2 days after today and the start of Friday", "2026-07-16T00:00:00", "2026-07-17T00:00:00"),
        (&e, "between 1.5 days after today and Friday", "2026-07-15T12:00:00", "2026-07-18T00:00:00"),
        (&e, "from the beginning of tomorrow to 1.5 days after today", "2026-07-15T00:00:00", "2026-07-15T13:00:00"),
    ];
    for (a, text, start, end) in cases {
        assert_eq!(mentions(a, text), vec![(text.to_string(), Some(at(start)), Some(at(end)))], "{text}");
    }
}

/// A range of its own before the fractional range stands whole, as
/// on main, beside the moved bound; a counted window before it
/// (`less than ...`) stands beside the closing bound. In query
/// mode the day range keeps its inclusive end day.
#[test]
fn a_range_before_a_fractional_range_stands_whole() {
    let (e, s, n) = (TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch());
    let p = |x: &'static str, a: &str| (x, Some(at(a)), None);
    let u = |x: &'static str, b: &str| (x, None, Some(at(b)));
    let r = |x: &'static str, a: &str, b: &str| (x, Some(at(a)), Some(at(b)));
    let eq = |a: &TimeAnnotator, t: &str, w: Vec<(&str, Option<i64>, Option<i64>)>| {
        let w: Vec<_> = w.into_iter().map(|(x, y, z)| (x.to_string(), y, z)).collect();
        assert_eq!(mentions(a, t), w, "{t}");
    };
    eq(
        &e,
        "from 8am to 9am tomorrow to 1.5 days after today",
        vec![
            r("from 8am to 9am tomorrow", "2026-07-15T08:00:00", "2026-07-15T09:00:00"),
            p("1.5 days after today", "2026-07-15T12:00:00"),
        ],
    );
    eq(
        &n,
        "van 8 tot 9 uur morgen tot 1,5 dagen na vandaag",
        vec![
            r("van 8 tot 9 uur morgen", "2026-07-15T08:00:00", "2026-07-15T09:00:00"),
            u("tot 1,5 dagen na vandaag", "2026-07-15T12:00:00"),
        ],
    );
    eq(
        &s,
        "el lunes de 8 a 9 de la mañana hasta 1,5 días después de hoy",
        vec![
            r("lunes de 8 a 9 de la mañana", "2026-07-20T08:00:00", "2026-07-20T09:00:00"),
            u("hasta 1,5 días después de hoy", "2026-07-15T12:00:00"),
        ],
    );
    eq(
        &e,
        "less than 1.5 days after today until Friday",
        vec![
            r("less than 1.5 days after today", "2026-07-14T00:00:00", "2026-07-15T12:00:00"),
            u("until Friday", "2026-07-17T00:00:00"),
        ],
    );
    eq(
        &e,
        "Monday to Friday to 1.5 days after today",
        vec![
            r("Monday to Friday", "2026-07-13T00:00:00", "2026-07-17T00:00:00"),
            p("1.5 days after today", "2026-07-15T12:00:00"),
        ],
    );
    let inclusive = TimeAnnotator::english_for_queries().with_inclusive_end_day();
    eq(
        &inclusive,
        "Monday to Friday to 1.5 days after today",
        vec![
            r("Monday to Friday", "2026-07-13T00:00:00", "2026-07-18T00:00:00"),
            p("1.5 days after today", "2026-07-15T12:00:00"),
        ],
    );
}
