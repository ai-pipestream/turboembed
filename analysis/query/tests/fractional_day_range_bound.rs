//! A fractional day move as the end of a day range (#4555):
//! `between Monday and 1.5 days after today` reads the range from
//! Monday to the end of the hour the move lands in, as the whole-day
//! twin reads its range to the end of its day. A fraction that is no
//! whole number of hours, and a move in clock units, still make no
//! range: both mentions keep their own readings.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

type ProfileRow = (String, Option<i64>, Option<i64>);

fn both_rows(language: &str, query: &str) -> Vec<Row> {
    let one = analyzer(language);
    let (got, _) = rows(&one, query);
    let profile = QueryAnalysisProfile::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let result = profile.analyze(query).unwrap();
    let prof: Vec<(String, Option<i64>, Option<i64>)> = result
        .temporal_filters()
        .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
        .collect();
    let want_prof: Vec<_> = got.iter().map(|(s, _, a, b)| (s.clone(), *a, *b)).collect();
    assert_eq!(prof, want_prof, "{language} {query:?} profile disagrees with one pass");
    got
}

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

#[test]
fn a_fractional_day_move_bounds_the_range() {
    use QueryComparisonOp::Range;
    let cases: &[(&str, &str, &str, &str)] = &[
        ("en", "between Monday and 1.5 days after today", "2026-07-13T00:00:00", "2026-07-15T13:00:00"),
        ("en", "from Monday to 1.5 days after today", "2026-07-13T00:00:00", "2026-07-15T13:00:00"),
        ("en", "between today and 1.5 days after today", "2026-07-14T00:00:00", "2026-07-15T13:00:00"),
        ("en", "between Monday and 0.5 days after today", "2026-07-13T00:00:00", "2026-07-14T13:00:00"),
        ("en", "between Monday and 2.5 days after today", "2026-07-13T00:00:00", "2026-07-16T13:00:00"),
        ("en", "between Monday and 1.25 days after today", "2026-07-13T00:00:00", "2026-07-15T07:00:00"),
        ("en", "between Monday and 0.5 weeks after today", "2026-07-13T00:00:00", "2026-07-17T13:00:00"),
        ("en", "between 1.5 days after today and Monday", "2026-07-15T12:00:00", "2026-07-21T00:00:00"),
        ("es", "entre el lunes y 1,5 días después de hoy", "2026-07-13T00:00:00", "2026-07-15T13:00:00"),
        ("es", "del lunes a 1,5 días después de hoy", "2026-07-13T00:00:00", "2026-07-15T13:00:00"),
        ("nl", "tussen maandag en 1,5 dagen na vandaag", "2026-07-13T00:00:00", "2026-07-15T13:00:00"),
        ("nl", "van maandag tot 1,5 dag na vandaag", "2026-07-13T00:00:00", "2026-07-15T13:00:00"),
    ];
    let mut failures = Vec::new();
    for &(language, query, start, end) in cases {
        let want = (vec![(query.to_owned(), Range, Some(at(start)), Some(at(end)))], String::new());
        let got = rows(&analyzer(language), query);
        if got != want {
            failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The working twins keep their readings: a whole-day move reads the
/// day range, and without `between` both mentions stand on their own.
#[test]
fn the_working_twins_keep_their_readings() {
    use QueryComparisonOp::Range;
    let analyzer = analyzer("en");
    assert_eq!(
        rows(&analyzer, "between Monday and 2 days after today"),
        (
            vec![(
                "between Monday and 2 days after today".to_owned(),
                Range,
                Some(at("2026-07-13T00:00:00")),
                Some(at("2026-07-17T00:00:00"))
            )],
            String::new()
        )
    );
    assert_eq!(
        rows(&analyzer, "Monday and 1.5 days after today"),
        (
            vec![
                ("Monday".to_owned(), Range, Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
                (
                    "1.5 days after today".to_owned(),
                    Range,
                    Some(at("2026-07-15T12:00:00")),
                    Some(at("2026-07-15T13:00:00"))
                ),
            ],
            String::new()
        )
    );
}

/// A bound the range cannot take (a fraction of a day that is no
/// whole number of hours, a move in clock units) declines the range
/// reading and both mentions survive on their own.
#[test]
fn a_bound_the_range_cannot_take_leaves_both_mentions() {
    let analyzer = analyzer("en");
    for query in [
        "between Monday and 1.1 days after today",
        "between Monday and 36 hours after today",
        "between Monday and 90 minutes after today",
        "between Monday and 3 hours after today",
    ] {
        let (got, _) = rows(&analyzer, query);
        assert_eq!(got.len(), 2, "{query}: {got:?}");
        assert!(got.iter().all(|(surface, ..)| surface != query), "{query}: read as one range {got:?}");
        assert!(got.iter().any(|(surface, ..)| surface == "Monday"), "{query}: Monday lost in {got:?}");
    }
}

/// An inverted fractional range candidate declines to its two
/// standalone filters, as on main under #4007, instead of the built
/// span shadowing both when the resolver rejects it.
#[test]
fn an_inverted_fractional_bound_keeps_both_filters() {
    let cases: &[(&str, &str, &str, &str)] = &[
        ("en", "between tomorrow and 0.5 days after today", "tomorrow", "0.5 days after today"),
        ("en", "between Monday and 1.5 days ago", "Monday", "1.5 days ago"),
        ("en", "between Monday and 1.5 days before today", "Monday", "1.5 days before today"),
        ("en", "between 1.5 days after today and last Monday", "1.5 days after today", "last Monday"),
        ("en", "between next Monday and 1.5 days after today", "next Monday", "1.5 days after today"),
        ("en", "between 1.5 days after today and today", "1.5 days after today", "today"),
        ("en", "between 1.5 days after today and yesterday", "1.5 days after today", "yesterday"),
        ("en", "between 1.5 days after today and 2026-07-10", "1.5 days after today", "2026-07-10"),
        ("es", "entre mañana y 0,5 días después de hoy", "mañana", "0,5 días después de hoy"),
        ("nl", "tussen morgen en 0,5 dagen na vandaag", "morgen", "0,5 dagen na vandaag"),
        ("es", "entre el próximo lunes y 1,5 días después de hoy", "próximo lunes", "1,5 días después de hoy"),
        ("nl", "tussen volgende maandag en 1,5 dagen na vandaag", "volgende maandag", "1,5 dagen na vandaag"),
    ];
    let mut failures = Vec::new();
    for &(language, query, plain, moved) in cases {
        let (got, _) = rows(&analyzer(language), query);
        let temporal: Vec<_> = got.iter().filter(|(surface, ..)| !surface.ends_with("(not temporal)")).collect();
        if temporal.len() != 2
            || got.iter().any(|(surface, ..)| surface == query)
            || !got.iter().any(|(surface, ..)| surface.contains(plain))
            || !got.iter().any(|(surface, ..)| surface.contains(moved))
        {
            failures.push(format!("{language} {query:?}: got {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // The tomorrow row keeps the July 14 12:00-13:00 filter main preserves.
    use QueryComparisonOp::Range as R;
    let (got, _) = rows(&analyzer("en"), "between tomorrow and 0.5 days after today");
    assert!(
        got.contains(&(
            "0.5 days after today".to_owned(),
            R,
            Some(at("2026-07-14T12:00:00")),
            Some(at("2026-07-14T13:00:00"))
        )),
        "{got:?}"
    );
    assert!(
        got.contains(&("tomorrow".to_owned(), R, Some(at("2026-07-15T00:00:00")), Some(at("2026-07-16T00:00:00")))),
        "{got:?}"
    );
}

/// `now` at a non-midnight reference is no plain day bound, and an
/// unrelated filter beside a declined range still survives.
#[test]
fn a_now_bound_and_a_price_control_survive() {
    let dated = OnePassQueryAnalyzer::builder()
        .with_default_language("en")
        .with_reference_datetime(DateTime::parse("2026-07-14T17:51:43").unwrap())
        .build()
        .unwrap();
    for query in [
        "between now and 0.5 days after today",
        "between 0.5 days after today and now",
        "between 1.5 days after today and now",
    ] {
        let (got, _) = rows(&dated, query);
        assert_eq!(got.len(), 2, "{query}: {got:?}");
        assert!(got.iter().all(|(surface, ..)| surface != query), "{query}: read as one range {got:?}");
        assert!(got.iter().any(|(surface, ..)| surface == "now"), "{query}: now lost in {got:?}");
    }
    let (got, _) = rows(&analyzer("en"), "from tomorrow to 0.5 days after today price above $100");
    assert!(got.iter().any(|(surface, ..)| surface.contains("$100") || surface.contains("100")), "price lost: {got:?}");
    assert!(got.iter().any(|(surface, ..)| surface.contains("0.5 days after today")), "moved bound lost: {got:?}");
    assert!(got.iter().any(|(surface, ..)| surface.contains("tomorrow")), "plain bound lost: {got:?}");
}

/// A clock that continues the fractional move (`... at noon`, `a las 9`)
/// declines the shorter fractional bound, so the whole clock-qualified
/// move survives as on main instead of stranding an undated clock.
#[test]
fn a_clock_qualified_fractional_move_survives_whole() {
    use QueryComparisonOp::{Gte, Range};
    let cases: Vec<(&str, &str, Vec<Row>)> = vec![
        (
            "en",
            "between Monday and 1.5 days after today at noon",
            vec![
                ("Monday".into(), Range, Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
                (
                    "1.5 days after today at noon".into(),
                    Range,
                    Some(at("2026-07-16T00:00:00")),
                    Some(at("2026-07-16T01:00:00")),
                ),
            ],
        ),
        (
            "es",
            "entre hoy y 0,5 días después de hoy a las 9",
            vec![
                ("hoy".into(), Range, Some(at("2026-07-14T00:00:00")), Some(at("2026-07-15T00:00:00"))),
                (
                    "0,5 días después de hoy a las 9".into(),
                    Range,
                    Some(at("2026-07-14T21:00:00")),
                    Some(at("2026-07-14T22:00:00")),
                ),
            ],
        ),
    ];
    for (language, query, want) in cases {
        assert_eq!(both_rows(language, query), want, "{language} {query:?}");
    }
    // One pass reads `from Monday` as an open bound and the profile
    // reads Monday itself, as on main; both keep the whole move.
    let (got, _) = rows(&analyzer("en"), "from Monday to 1.5 days after today at 9am");
    assert_eq!(
        got,
        vec![
            ("from Monday".into(), Gte, Some(at("2026-07-20T00:00:00")), None),
            (
                "1.5 days after today at 9am".into(),
                Range,
                Some(at("2026-07-15T21:00:00")),
                Some(at("2026-07-15T22:00:00"))
            ),
        ]
    );
    let profile = QueryAnalysisProfile::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let result = profile.analyze("from Monday to 1.5 days after today at 9am").unwrap();
    let prof: Vec<_> = result
        .temporal_filters()
        .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
        .collect();
    assert_eq!(
        prof,
        vec![
            ("Monday".into(), Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
            ("1.5 days after today at 9am".into(), Some(at("2026-07-15T21:00:00")), Some(at("2026-07-15T22:00:00"))),
        ]
    );
}

/// Beside the bare inverted controls above: a modified Spanish range
/// declines to its two mentions with the modifier kept, not to nothing.
#[test]
fn a_modified_spanish_range_keeps_both_mentions() {
    use QueryComparisonOp::{Lt, Range};
    assert_eq!(
        both_rows("es", "antes de mañana a 0,5 días después de hoy"),
        vec![
            ("antes de mañana".into(), Lt, None, Some(at("2026-07-15T00:00:00"))),
            ("0,5 días después de hoy".into(), Range, Some(at("2026-07-14T12:00:00")), Some(at("2026-07-14T13:00:00"))),
        ]
    );
}

/// Open-ended prefixes keep their own bound and the moved point, as on
/// main, instead of collapsing into one open bound that loses both.
#[test]
fn an_open_ended_prefix_keeps_both_mentions() {
    use QueryComparisonOp::{Gte, Range};
    let moved =
        ("1.5 days after today".to_owned(), Range, Some(at("2026-07-15T12:00:00")), Some(at("2026-07-15T13:00:00")));
    assert_eq!(
        both_rows("en", "after Monday to 1.5 days after today"),
        vec![("after Monday".into(), Gte, Some(at("2026-07-21T00:00:00")), None), moved.clone(),]
    );
    assert_eq!(
        both_rows("en", "since Monday to 1.5 days after today"),
        vec![("since Monday".into(), Gte, Some(at("2026-07-20T00:00:00")), None), moved,]
    );
    // Control: the bare range still reads as one range on both APIs.
    assert_eq!(
        both_rows("en", "between Monday and 1.5 days after today"),
        vec![(
            "between Monday and 1.5 days after today".into(),
            Range,
            Some(at("2026-07-13T00:00:00")),
            Some(at("2026-07-15T13:00:00")),
        )]
    );
}

/// A declined range whose bounds carry their own relation word
/// (`vanaf`, `tot`, `until`, `till`, `desde`, `hasta`, `through`)
/// keeps that relation on each bound, as main reads the standalone
/// mentions, instead of two bare days with the word in free text.
#[test]
fn a_declined_range_keeps_each_bounds_relation() {
    use QueryComparisonOp::{Gte, Lt, Lte, Range};
    let cases: Vec<(&str, &str, Vec<Row>, Vec<ProfileRow>)> = vec![
        (
            "nl",
            "vanaf morgen tot 0,5 dagen na vandaag",
            vec![
                ("vanaf morgen".into(), Gte, Some(at("2026-07-15T00:00:00")), None),
                ("tot 0,5 dagen na vandaag".into(), Lte, None, Some(at("2026-07-14T12:00:00"))),
            ],
            vec![
                ("vanaf morgen".into(), Some(at("2026-07-15T00:00:00")), None),
                ("tot 0,5 dagen na vandaag".into(), None, Some(at("2026-07-14T12:00:00"))),
            ],
        ),
        (
            "nl",
            "van 1,5 weken na vandaag tot vrijdag",
            vec![
                (
                    "1,5 weken na vandaag".into(),
                    Range,
                    Some(at("2026-07-24T12:00:00")),
                    Some(at("2026-07-24T13:00:00")),
                ),
                ("tot vrijdag".into(), Lt, None, Some(at("2026-07-18T00:00:00"))),
            ],
            vec![
                ("1,5 weken na vandaag".into(), Some(at("2026-07-24T12:00:00")), Some(at("2026-07-24T13:00:00"))),
                ("tot vrijdag".into(), None, Some(at("2026-07-18T00:00:00"))),
            ],
        ),
        (
            "nl",
            "van volgende maandag tot 1,5 dagen na vandaag",
            vec![
                ("volgende maandag".into(), Range, Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
                ("tot 1,5 dagen na vandaag".into(), Lte, None, Some(at("2026-07-15T12:00:00"))),
            ],
            vec![
                ("volgende maandag".into(), Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
                ("tot 1,5 dagen na vandaag".into(), None, Some(at("2026-07-15T12:00:00"))),
            ],
        ),
        (
            "en",
            "Monday through 1.5 days ago",
            vec![
                ("Monday".into(), Range, Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
                ("through 1.5 days ago".into(), Lte, None, Some(at("2026-07-12T12:00:00"))),
            ],
            vec![
                ("Monday".into(), Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
                ("through 1.5 days ago".into(), None, Some(at("2026-07-12T12:00:00"))),
            ],
        ),
        (
            "en",
            "from next Monday until 1.5 days after today",
            vec![
                ("from next Monday".into(), Gte, Some(at("2026-07-20T00:00:00")), None),
                ("until 1.5 days after today".into(), Lte, None, Some(at("2026-07-15T12:00:00"))),
            ],
            vec![
                ("next Monday".into(), Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
                ("until 1.5 days after today".into(), None, Some(at("2026-07-15T12:00:00"))),
            ],
        ),
        (
            "en",
            "from 1.5 weeks after today until Friday",
            vec![
                ("from 1.5 weeks after today".into(), Gte, Some(at("2026-07-24T12:00:00")), None),
                ("until Friday".into(), Lt, None, Some(at("2026-07-18T00:00:00"))),
            ],
            vec![
                ("1.5 weeks after today".into(), Some(at("2026-07-24T12:00:00")), Some(at("2026-07-24T13:00:00"))),
                ("until Friday".into(), None, Some(at("2026-07-18T00:00:00"))),
            ],
        ),
        (
            "en",
            "tomorrow till 0.5 days after today",
            vec![
                ("tomorrow".into(), Range, Some(at("2026-07-15T00:00:00")), Some(at("2026-07-16T00:00:00"))),
                ("till 0.5 days after today".into(), Lte, None, Some(at("2026-07-14T12:00:00"))),
            ],
            vec![
                ("tomorrow".into(), Some(at("2026-07-15T00:00:00")), Some(at("2026-07-16T00:00:00"))),
                ("till 0.5 days after today".into(), None, Some(at("2026-07-14T12:00:00"))),
            ],
        ),
        (
            "es",
            "desde el próximo lunes hasta 1,5 días después de hoy",
            vec![
                ("desde el próximo lunes".into(), Gte, Some(at("2026-07-20T00:00:00")), None),
                ("hasta 1,5 días después de hoy".into(), Lte, None, Some(at("2026-07-15T12:00:00"))),
            ],
            vec![
                ("desde el próximo lunes".into(), Some(at("2026-07-20T00:00:00")), None),
                ("hasta 1,5 días después de hoy".into(), None, Some(at("2026-07-15T12:00:00"))),
            ],
        ),
    ];
    let mut failures = Vec::new();
    for (language, query, want_one, want_prof) in cases {
        let (got, free) = rows(&analyzer(language), query);
        if got != want_one || !free.is_empty() {
            failures.push(format!("{language} {query:?} one pass:\n   got {got:?} free={free:?}\n  want {want_one:?}"));
        }
        let profile = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let result = profile.analyze(query).unwrap();
        let prof: Vec<_> = result
            .temporal_filters()
            .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
            .collect();
        if prof != want_prof {
            failures.push(format!("{language} {query:?} profile:\n   got {prof:?}\n  want {want_prof:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // Control: main loses the moved point here; both bounds with their
    // relations is the better reading and must not regress.
    let (got, free) = rows(&analyzer("en"), "from 1.5 days after today until yesterday");
    assert_eq!(
        (got, free),
        (
            vec![
                ("from 1.5 days after today".into(), Gte, Some(at("2026-07-15T12:00:00")), None),
                ("until yesterday".into(), Lt, None, Some(at("2026-07-14T00:00:00"))),
            ],
            String::new()
        )
    );
}
