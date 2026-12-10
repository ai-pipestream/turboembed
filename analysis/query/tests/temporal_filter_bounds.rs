//! Temporal filter bounds that the half-open, relational reading needs: an
//! `after` bound on a named day is the end of that day, and a night ends
//! at the next midnight, not at 23:59:59. An `after` bound at the end of
//! a named period takes that instant in (`gte`); an `after` bound at an
//! instant leaves it out (`gt`).

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (QueryComparisonOp, Option<i64>, Option<i64>, Option<i64>);

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// The comparison, bounds and duration of the query's one temporal filter.
fn row(analyzer: &OnePassQueryAnalyzer, query: &str) -> Row {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    assert_eq!(filter.surface, query, "{query}");
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    (filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms)
}

fn on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

#[test]
fn after_a_day_is_bounded_by_the_end_of_that_day() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    let analyzer = on_2026_07_14();
    for (query, comparison, start, end) in [
        // A named day: the bound is the next midnight.
        ("after yesterday", Gte, Some("2026-07-14T00:00"), None),
        ("after today", Gte, Some("2026-07-15T00:00"), None),
        ("after tomorrow", Gte, Some("2026-07-16T00:00"), None),
        ("after Monday", Gte, Some("2026-07-21T00:00"), None),
        ("after May 5", Gte, Some("2027-05-06T00:00"), None),
        ("after 1/1/2015", Gte, Some("2015-01-02T00:00"), None),
        // A shifted calendar date is still a single day, whatever unit moved it.
        ("after 7 days from today", Gte, Some("2026-07-22T00:00"), None),
        ("after a week from today", Gte, Some("2026-07-22T00:00"), None),
        ("after a week ago", Gte, Some("2026-07-08T00:00"), None),
        ("after in a week", Gte, Some("2026-07-22T00:00"), None),
        ("after a month from today", Gte, Some("2026-08-15T00:00"), None),
        ("after a year from today", Gte, Some("2027-07-15T00:00"), None),
        // A period already ends where it ends.
        ("after 2016", Gte, Some("2017-01-01T00:00"), None),
        ("after next week", Gte, Some("2026-07-27T00:00"), None),
        ("after this month", Gte, Some("2026-08-01T00:00"), None),
        ("after the first 10 days of 2026", Gte, Some("2026-01-11T00:00"), None),
        ("after the end of tomorrow", Gte, Some("2026-07-16T00:00"), None),
        ("after tomorrow morning", Gte, Some("2026-07-15T12:00"), None),
        // A clock is an instant.
        ("after tomorrow at 5pm", Gt, Some("2026-07-15T17:00"), None),
        // Other relations keep the start of the day.
        ("since yesterday", Gte, Some("2026-07-13T00:00"), None),
        ("before tomorrow", Lt, None, Some("2026-07-15T00:00")),
    ] {
        let (got, got_start, got_end, _) = row(&analyzer, query);
        assert_eq!((got, got_start, got_end), (comparison, start.map(local), end.map(local)), "{query}");
    }
    // A clock is a point: `after 3pm` stays at 15:00 local.
    assert_eq!(row(&analyzer, "after 3pm"), (Gt, Some(54_000), None, None));
}

#[test]
fn a_night_ends_at_the_next_midnight() {
    use QueryComparisonOp::{Gte, Lt, Range};
    const FOUR_HOURS_MS: Option<i64> = Some(4 * 3_600_000);
    let analyzer = on_2026_07_14();
    for (query, start, end) in [
        ("tonight", "2026-07-14T20:00", "2026-07-15T00:00"),
        ("tomorrow night", "2026-07-15T20:00", "2026-07-16T00:00"),
        ("Friday night", "2026-07-17T20:00", "2026-07-18T00:00"),
        ("esta noche", "2026-07-14T20:00", "2026-07-15T00:00"),
        ("this evening", "2026-07-14T16:00", "2026-07-14T20:00"),
    ] {
        assert_eq!(row(&analyzer, query), (Range, Some(local(start)), Some(local(end)), FOUR_HOURS_MS), "{query}");
    }
    // A date-free night counts from local midnight and ends at the next one.
    assert_eq!(row(&analyzer, "at night"), (Range, Some(72_000), Some(86_400), FOUR_HOURS_MS));
    // A clock at 23:59:59 is not a night: its second stays its own.
    assert_eq!(row(&analyzer, "23:59:59"), (Range, Some(86_399), Some(86_400), Some(1_000)));
    assert_eq!(row(&analyzer, "after tonight"), (Gte, Some(local("2026-07-15T00:00")), None, None));
    assert_eq!(row(&analyzer, "before tonight"), (Lt, None, Some(local("2026-07-14T20:00")), None));
}

/// `after` a named period is bound at the period's exclusive end, which is
/// already after the period, so that instant is in. `after` an instant
/// leaves the instant out. Each row names the instant at the bound and
/// whether the filter takes it in; the second before is always out and the
/// second after always in.
#[test]
fn after_a_period_includes_its_end_and_after_an_instant_is_strict() {
    let analyzer = on_2026_07_14();
    let misses: Vec<String> = [
        // The end of a named period: a day, a part of a day or a portion of
        // one, a week, a month, a quarter, a year, or a range of days.
        ("after yesterday", local("2026-07-14T00:00"), true),
        ("after tomorrow", local("2026-07-16T00:00"), true),
        ("after the end of tomorrow", local("2026-07-16T00:00"), true),
        ("after the end of today", local("2026-07-15T00:00"), true),
        ("after tonight", local("2026-07-15T00:00"), true),
        ("after this evening", local("2026-07-14T20:00"), true),
        ("after tomorrow morning", local("2026-07-15T12:00"), true),
        ("after this week", local("2026-07-20T00:00"), true),
        ("after the weekend", local("2026-07-20T00:00"), true),
        ("after january", local("2027-02-01T00:00"), true),
        ("after Q1", local("2027-04-01T00:00"), true),
        ("after 2016", local("2017-01-01T00:00"), true),
        ("after the end of 2016", local("2017-01-01T00:00"), true),
        ("after the first 10 days of 2026", local("2026-01-11T00:00"), true),
        // The grammar reads no relation in these; the plan reads `after`
        // off the word before the period and bounds it at the period's end.
        ("after the end of the week", local("2026-07-20T00:00"), true),
        ("after later this week", local("2026-07-20T00:00"), true),
        // An instant: a clock, a clock on a date, a clock moved by hours,
        // or the start of a period, where the grammar keeps the start.
        ("after 3pm", 54_000, false),
        ("after 3:30pm", 55_800, false),
        ("after 3:30:15pm", 55_815, false),
        ("after tomorrow at 5pm", local("2026-07-15T17:00"), false),
        ("after 2 hours from now", local("2026-07-14T02:00"), false),
        ("after the start of 2016", local("2016-01-01T00:00"), false),
        ("after the start of tomorrow", local("2026-07-15T00:00"), false),
    ]
    .into_iter()
    .filter_map(|(query, boundary, includes_boundary)| {
        let (comparison, start, end, _) = row(&analyzer, query);
        let matches = |second| match comparison {
            QueryComparisonOp::Gt => second > boundary,
            QueryComparisonOp::Gte => second >= boundary,
            _ => panic!("{query}: {comparison:?}"),
        };
        let got = (start, end, matches(boundary - 1), matches(boundary), matches(boundary + 1));
        let want = (Some(boundary), None, false, includes_boundary, true);
        (got != want).then(|| format!("{query}: {comparison:?} {start:?} {end:?}, takes the bound in: {}", got.3))
    })
    .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn starting_today_keeps_its_inclusive_lower_bound() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 17).unwrap()).build().unwrap();
    let start = local("2026-07-17T00:00");
    for (phrase, comparison, end) in [
        ("starting today", QueryComparisonOp::Gte, None),
        ("today", QueryComparisonOp::Range, Some(local("2026-07-18T00:00"))),
    ] {
        let query = format!("reports due {phrase}");
        let plan = analyzer.analyze(&query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(&query[filter.span.range()], phrase);
        assert_eq!(filter.surface, phrase);
        assert_eq!(filter.comparison, comparison);
        assert!(t.start_inclusive);
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), end));
    }
}

#[test]
fn a_weekly_schedule_keeps_one_recurring_filter() {
    let analyzer = on_2026_07_14();
    for (schedule, timex) in [
        ("every week on Tuesday at 3pm", "XXXX-WXX-2T15"),
        ("weekly on Tuesday\u{a0}at\t3pm", "XXXX-WXX-2T15"),
        ("weekly on Friday at noon", "XXXX-WXX-5T12"),
        ("each week on Monday", "XXXX-WXX-1"),
        ("once a week on Sunday", "XXXX-WXX-7"),
    ] {
        let query = format!("réunion: {schedule}");
        let plan = analyzer.analyze(&query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(&query[filter.span.range()], schedule);
        assert_eq!(filter.surface, schedule);
        assert_eq!(t.kind, turbo_analysis_layers::TimeKind::Set);
        assert_eq!(t.value_text, timex);
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms), (None, None, None));
    }
}

#[test]
fn a_line_break_or_address_separates_a_clock_from_a_schedule() {
    let analyzer = on_2026_07_14();
    for gap in ["\n", "\r\n", "\u{2028}", " https://x.example/ "] {
        for (day, tail) in [
            ("Tuesday", format!("{gap}at 3pm")),
            ("Tuesday", format!(" at{gap}3pm")),
            ("Tuesdays", format!("{gap}at 3pm")),
            ("Tuesdays", format!(" at{gap}3pm")),
        ] {
            let schedule = format!("weekly on {day}");
            let query = format!("{schedule}{tail}");
            let plan = analyzer.analyze(&query).unwrap();
            let times: Vec<_> = plan
                .filters
                .iter()
                .filter_map(|filter| {
                    let StructuredFilterPayload::Temporal(t) = &filter.payload else { return None };
                    Some((filter.surface.as_str(), t.value_text.as_str()))
                })
                .collect();
            assert_eq!(times, [(schedule.as_str(), "XXXX-WXX-2"), ("3pm", "T15")], "{query:?}");
        }
    }
}

#[test]
fn weekly_schedules_produce_a_filter_for_each_set() {
    use turbo_analysis_layers::TimeKind::{Date, Set};
    let analyzer = on_2026_07_14();
    let check = |text: &str, expected: &[(&str, turbo_analysis_layers::TimeKind, &str)]| {
        let query = format!("réunion 📅 {text}");
        let plan = analyzer.analyze(&query).unwrap();
        let rows: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
                assert_eq!(&query[f.span.range()], f.surface);
                if t.kind == Set {
                    assert_eq!(f.comparison, QueryComparisonOp::Eq);
                    assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms), (None, None, None));
                } else {
                    assert_eq!(f.comparison, QueryComparisonOp::Range);
                    assert_eq!(
                        (t.start_epoch_seconds, t.end_epoch_seconds),
                        (Some(local("2027-03-05T00:00")), Some(local("2027-03-06T00:00")))
                    );
                }
                (f.surface.as_str(), t.kind, t.value_text.as_str())
            })
            .collect();
        assert_eq!(rows, expected, "{query}");
    };
    check("updated weekly on Monday morning", &[("weekly on Monday morning", Set, "XXXX-WXX-1TMO")]);
    check("every Monday morning", &[("every Monday morning", Set, "XXXX-WXX-1TMO")]);
    check("weekly on Tuesday, March 5", &[("weekly", Set, "P1W"), ("on Tuesday, March 5", Date, "XXXX-03-05")]);
    check(
        "weekly on Tuesday and Thursday",
        &[("weekly on Tuesday", Set, "XXXX-WXX-2"), ("Thursday", Set, "XXXX-WXX-4")],
    );

    check(
        "every week on Thursday and Friday at noon",
        &[("every week on Thursday", Set, "XXXX-WXX-4"), ("Friday at noon", Set, "XXXX-WXX-5T12")],
    );
}

#[test]
fn weekly_schedules_stop_at_line_breaks_and_skipped_addresses() {
    use turbo_analysis_layers::TimeKind::{Date, Set, TimeRange};
    let analyzer = on_2026_07_14();
    for gap in ["\n", "\r\n", "\u{2029}", " https://example.org/ "] {
        for (text, tail, kind) in [
            (format!("weekly on Monday{gap}morning"), "morning", TimeRange),
            (format!("weekly on Monday and{gap}Thursday"), "Thursday", Date),
            (format!("weekly on Monday,{gap}March 5"), "March 5", Date),
        ] {
            let plan = analyzer.analyze(&text).unwrap();
            let rows: Vec<_> = plan
                .filters
                .iter()
                .map(|f| {
                    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
                    (&text[f.span.range()], t.kind)
                })
                .collect();
            assert_eq!(rows, [("weekly on Monday", Set), (tail, kind)], "{text}");
        }
    }
}

#[test]
fn dutch_approximation_keeps_the_named_grain() {
    use turbo_analysis_layers::{Relation, TimeGrain};
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let tomorrow = local("2026-07-15T00:00");
    for (phrase, grain, start, end) in [
        ("rond 11 uur", TimeGrain::Hour, 39_600, 43_200),
        ("omstreeks 11 uur", TimeGrain::Hour, 39_600, 43_200),
        ("rond 11:15", TimeGrain::Minute, 40_500, 40_560),
        ("rond morgen", TimeGrain::Day, tomorrow, tomorrow + 86_400),
        ("rond 2016", TimeGrain::Year, local("2016-01-01T00:00"), local("2017-01-01T00:00")),
    ] {
        let query = format!("café 📅 {phrase}");
        let plan = analyzer.analyze(&query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(&query[filter.span.range()], phrase);
        assert_eq!((t.modifier.relation, t.grain), (Relation::Approx, grain), "{phrase}");
        assert_eq!(filter.comparison, QueryComparisonOp::Range, "{phrase}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), Some(end)), "{phrase}");
        assert!(t.start_inclusive && !t.end_inclusive);
        assert_eq!(t.duration_ms, Some((end - start) * 1_000));
    }

    // An explicit direction still controls a clock introduced by `rond`.
    assert_eq!(row(&analyzer, "na rond 11 uur"), (QueryComparisonOp::Gt, Some(39_600), None, None));
    assert_eq!(row(&analyzer, "voor rond 11 uur"), (QueryComparisonOp::Lt, None, Some(39_600), None));
}
