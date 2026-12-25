//! The English present phrases the grammar reads as one point (`right
//! now`, `at the moment` and its family) reach the query grammar whole,
//! as Spanish `ahora mismo` does: a length starting at one of them is
//! one range from the reference instant, and the bare phrase is the
//! one-second range `now` is, with no stray free text either way.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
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

/// Each query reads in both default profiles as the rows and free text
/// given, collecting every mismatch before failing.
fn check(want: &[(&str, Vec<Row>, &str)]) {
    let mut failures = Vec::new();
    for (query, want_rows, free) in want {
        for language in ["en", "es"] {
            let got = rows(&analyzer(language), query);
            let want = (want_rows.clone(), free.to_string());
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn range(surface: &str, start: &str, end: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)))
}

/// The three issue rows: a length starting `right now` or `at the
/// moment` is one range from the reference instant, and bare `right
/// now` is the instant `now` is.
#[test]
fn the_issue_rows_parse_whole_with_no_stray_free_text() {
    check(&[
        (
            "2 hours starting right now",
            vec![range("2 hours starting right now", "2026-07-14T00:00", "2026-07-14T02:00")],
            "",
        ),
        ("right now", vec![range("right now", "2026-07-14T00:00:00", "2026-07-14T00:00:01")], ""),
        (
            "2 hours starting at the moment",
            vec![range("2 hours starting at the moment", "2026-07-14T00:00", "2026-07-14T02:00")],
            "",
        ),
    ]);
}

/// The whole `at the moment` family the grammar reads as the present,
/// bare and after `starting`, reads as `now` does.
#[test]
fn the_at_the_moment_family_reads_as_now_does() {
    let bare = |q: &'static str| (q, vec![range(q, "2026-07-14T00:00:00", "2026-07-14T00:00:01")], "");
    let start = |q: &'static str| (q, vec![range(q, "2026-07-14T00:00", "2026-07-14T02:00")], "");
    check(&[
        bare("at the moment"),
        bare("at the minute"),
        bare("at present"),
        bare("at the present time"),
        bare("at this time"),
        bare("Right Now"),
        bare("At The Moment"),
        start("2 hours starting at the minute"),
        start("2 hours starting at present"),
        start("2 hours starting at the present time"),
        start("2 hours starting at this time"),
        start("2 hours starting from right now"),
        (
            "30 minutes starting right now",
            vec![range("30 minutes starting right now", "2026-07-14T00:00", "2026-07-14T00:30")],
            "",
        ),
        (
            "3 days starting right now",
            vec![range("3 days starting right now", "2026-07-14T00:00", "2026-07-17T00:00")],
            "",
        ),
        (
            "3 days starting at the moment",
            vec![range("3 days starting at the moment", "2026-07-14T00:00", "2026-07-17T00:00")],
            "",
        ),
    ]);
}

/// A comparison head binds a length starting at a present phrase as it
/// binds one starting `now`.
#[test]
fn a_comparison_head_binds_a_length_starting_at_a_present_phrase() {
    use QueryComparisonOp::Gte;
    check(&[
        (
            "less than 2 hours starting right now",
            vec![range("less than 2 hours starting right now", "2026-07-14T00:00", "2026-07-14T02:00")],
            "",
        ),
        (
            "less than 2 hours starting at the moment",
            vec![range("less than 2 hours starting at the moment", "2026-07-14T00:00", "2026-07-14T02:00")],
            "",
        ),
        (
            "more than 2 hours starting right now",
            vec![("more than 2 hours starting right now".to_owned(), Gte, Some(local("2026-07-14T02:00")), None)],
            "",
        ),
    ]);
}

/// A length measured from `right now` under a comparison head reads
/// as it does from `now`: one bounded filter whose value is the
/// length alone.
#[test]
fn a_length_from_right_now_reads_as_from_now() {
    use QueryComparisonOp::{Gt, Gte};
    check(&[
        (
            "less than 2 hours from right now",
            vec![range("less than 2 hours from right now", "2026-07-14T00:00", "2026-07-14T02:00")],
            "",
        ),
        (
            "less than 2 hours from now",
            vec![range("less than 2 hours from now", "2026-07-14T00:00", "2026-07-14T02:00")],
            "",
        ),
        (
            "more than 2 hours from right now",
            vec![("more than 2 hours from right now".to_owned(), Gt, Some(local("2026-07-14T02:00")), None)],
            "",
        ),
        (
            "more than 2 hours from now",
            vec![("more than 2 hours from now".to_owned(), Gt, Some(local("2026-07-14T02:00")), None)],
            "",
        ),
        (
            "at least 3 days starting right now",
            vec![("at least 3 days starting right now".to_owned(), Gte, Some(local("2026-07-17T00:00")), None)],
            "",
        ),
        (
            "at least 3 days starting now",
            vec![("at least 3 days starting now".to_owned(), Gte, Some(local("2026-07-17T00:00")), None)],
            "",
        ),
    ]);
    let analyzer = analyzer("en");
    for (query, value) in [
        ("less than 2 hours from right now", "2 hours"),
        ("more than 2 hours from right now", "2 hours"),
        ("at least 3 days starting right now", "3 days"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert_eq!(&query[filter.value_span.range()], value, "{query}");
    }
}

/// The words of the phrases keep their ordinary readings outside them:
/// no filter is built and the words stay free text.
#[test]
fn the_phrase_words_alone_build_no_filter() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in ["right away", "the right moment", "moment", "a moment ago", "the present time", "this time"] {
            let (got, _) = rows(&analyzer, query);
            // `this time` may or may not read on its own; the pin is that
            // none of these reads as the present instant range.
            assert!(
                got.iter().all(|(_, _, start, end)| !(*start == Some(local("2026-07-14T00:00:00"))
                    && *end == Some(local("2026-07-14T00:00:01")))),
                "{language} {query:?}: {got:?}"
            );
        }
        for query in ["right away", "the right moment", "moment"] {
            let (got, _) = rows(&analyzer, query);
            assert_eq!(got, Vec::new(), "{language} {query:?}");
        }
    }
}

/// No two filters of these share a word, whatever the separator.
#[test]
fn no_two_filters_share_a_word() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "2 hours starting right now",
            "2 hours, starting at the moment",
            "2 hours\nstarting right now",
            "right now",
        ] {
            let plan = analyzer.analyze(query).unwrap();
            for (i, a) in plan.filters.iter().enumerate() {
                for b in &plan.filters[i + 1..] {
                    let (a, b) = (a.span.range(), b.span.range());
                    assert!(a.end <= b.start || b.end <= a.start, "{language} {query:?}: {:?}", plan.filters);
                }
            }
        }
    }
}

/// A following date qualifies "this time": do not add a second, incompatible
/// filter for the reference instant, or start an attached length today.
#[test]
fn date_qualified_time_does_not_add_an_unqualified_now() {
    use turbo_query::QueryAnalysisProfile;
    let reference = DateTime::parse("2026-07-14T17:51:43").unwrap();
    let one = OnePassQueryAnalyzer::builder().with_reference_datetime(reference).build().unwrap();
    let profile = QueryAnalysisProfile::with_reference_datetime(reference);
    let mut failures = Vec::new();
    for (q, date, start, end, length) in [
        ("at this time tomorrow", "tomorrow", "2026-07-15T00:00", "2026-07-16T00:00", false),
        ("at this time on Friday", "Friday", "2026-07-17T00:00", "2026-07-18T00:00", false),
        ("at this time", "at this time", "2026-07-14T17:51:43", "2026-07-14T17:51:44", false),
        ("at this time last trains depart", "at this time", "2026-07-14T17:51:43", "2026-07-14T17:51:44", false),
        ("right now", "right now", "2026-07-14T17:51:43", "2026-07-14T17:51:44", false),
        (
            "2 hours starting right now",
            "2 hours starting right now",
            "2026-07-14T17:51:43",
            "2026-07-14T19:51:43",
            false,
        ),
        (
            "2 hours starting at the moment",
            "2 hours starting at the moment",
            "2026-07-14T17:51:43",
            "2026-07-14T19:51:43",
            false,
        ),
        ("photos at this time last year", "last year", "2025-01-01T00:00", "2026-01-01T00:00", false),
        ("2 hours starting at this time tomorrow", "tomorrow", "2026-07-15T00:00", "2026-07-16T00:00", true),
        ("2 hours starting at present tomorrow", "tomorrow", "2026-07-15T00:00", "2026-07-16T00:00", true),
        ("2 hours starting at the minute tomorrow", "tomorrow", "2026-07-15T00:00", "2026-07-16T00:00", true),
    ] {
        let one_result = one.analyze(q).unwrap();
        let profile_result = profile.analyze(q).unwrap();
        let one_rows: Vec<_> = one_result
            .filters
            .iter()
            .map(|f| {
                assert_eq!(&q[f.span.range()], f.surface);
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{q}: {f:?}") };
                (f.surface.as_str(), t.start_epoch_seconds, t.end_epoch_seconds)
            })
            .collect();
        let profile_rows: Vec<_> = profile_result
            .temporal_filters()
            .map(|(f, t)| {
                assert_eq!(&q[f.span.range()], f.surface);
                (f.surface.as_str(), t.start_epoch_seconds, t.end_epoch_seconds)
            })
            .collect();
        assert_eq!(profile_rows.len(), profile_result.filters.len(), "{q}");
        // One-pass includes the date preposition in its selected span.
        let one_surface = if q == "at this time on Friday" { "on Friday" } else { date };
        for (api, got, surface) in [("one-pass", one_rows, one_surface), ("profile", profile_rows, date)] {
            let mut want = Vec::new();
            if length {
                want.push(("2 hours", None, None));
            }
            want.push((surface, Some(local(start)), Some(local(end))));
            if got != want {
                failures.push(format!("{api}: {q:?} got {got:?}, wanted {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Any following time mention that joins the phrase qualifies it, not
/// only a bare date: an `in` prefix before a year or month and an ago
/// form leave only that mention, with no contradicting now filter. A
/// following `of` with a noun complement is no present phrase at all
/// (`at this time of year` is the season, `at the moment of impact` an
/// event), where the bare phrases still read as now. Every `at`-family
/// rule takes the same guard, and a joining `at` qualifier qualifies
/// like `on` and `in`.
#[test]
fn every_joining_qualifier_and_a_following_of_refuse_the_present() {
    let want_rows: &[(&str, Vec<Row>)] = &[
        // `this time` before a counted offset points at the day it lands on.
        ("photos at this time 2 years ago", vec![range("2 years ago", "2024-07-14T00:00", "2024-07-15T00:00")]),
        ("at this time in 2020", vec![range("in 2020", "2020-01-01T00:00", "2021-01-01T00:00")]),
        ("at this time in march", vec![range("in march", "2027-03-01T00:00", "2027-04-01T00:00")]),
        ("at this time tomorrow", vec![range("tomorrow", "2026-07-15T00:00", "2026-07-16T00:00")]),
        ("at this time at noon", vec![("noon".to_owned(), QueryComparisonOp::Range, Some(43200), Some(46800))]),
        ("at this time at 5pm tomorrow", vec![range("5pm tomorrow", "2026-07-15T17:00", "2026-07-15T18:00")]),
        ("at present in 2020", vec![range("in 2020", "2020-01-01T00:00", "2021-01-01T00:00")]),
        ("at the minute in 2020", vec![range("in 2020", "2020-01-01T00:00", "2021-01-01T00:00")]),
        ("at this time of year", Vec::new()),
        ("at the moment of impact", Vec::new()),
        ("at the present time of year", Vec::new()),
        ("at present of year", Vec::new()),
        ("at this time of spring", Vec::new()),
        ("at this time of morning", vec![("morning".to_owned(), QueryComparisonOp::Range, Some(28800), Some(43200))]),
        ("at this time of evening", vec![("evening".to_owned(), QueryComparisonOp::Range, Some(57600), Some(72000))]),
        ("at this time", vec![range("at this time", "2026-07-14T00:00:00", "2026-07-14T00:00:01")]),
        ("at the moment", vec![range("at the moment", "2026-07-14T00:00:00", "2026-07-14T00:00:01")]),
        ("at present", vec![range("at present", "2026-07-14T00:00:00", "2026-07-14T00:00:01")]),
        ("at the minute", vec![range("at the minute", "2026-07-14T00:00:00", "2026-07-14T00:00:01")]),
    ];
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, want) in want_rows {
            let (got, _) = rows(&analyzer, query);
            if &got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The guard refuses only what it must: a non-time `in` complement, a
/// gerund or dangling `of`, and any joined phrase keep the present
/// reading. The leftover words stay free text (English drops the
/// function word `of`; Spanish keeps it).
#[test]
fn the_guard_does_not_over_refuse_the_present() {
    let bare = range("at this time", "2026-07-14T00:00:00", "2026-07-14T00:00:01");
    let want_rows: &[(&str, Vec<Row>)] = &[
        (
            "at this time in Paris",
            vec![bare.clone(), ("in Paris (not temporal)".to_owned(), QueryComparisonOp::Eq, None, None)],
        ),
        ("at this time of", vec![bare.clone()]),
        (
            "at the present time of writing",
            vec![range("at the present time", "2026-07-14T00:00:00", "2026-07-14T00:00:01")],
        ),
        ("at this time", vec![bare]),
    ];
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, want) in want_rows {
            let (got, _) = rows(&analyzer, query);
            if &got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    let en = analyzer("en");
    let (_, free) = rows(&en, "at this time of");
    assert_eq!(free, "", "at this time of");
    let (_, free) = rows(&en, "at the present time of writing");
    assert_eq!(free, "writing", "at the present time of writing");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// An `-ing` noun of the time lexicon after `of` is a noun complement
/// like `year`, not a gerund: `spring` refuses the present outright
/// and `morning` leaves only its own part of the day, through both
/// public query APIs. A true gerund the time grammar does not list
/// (`writing`) keeps the present, as does every bare phrase of the
/// newly routed rules.
#[test]
fn an_ing_time_noun_after_of_is_no_gerund() {
    use turbo_query::QueryAnalysisProfile;
    let reference = DateTime::parse("2026-07-14T17:51:43").unwrap();
    let one = OnePassQueryAnalyzer::builder().with_reference_datetime(reference).build().unwrap();
    let profile = QueryAnalysisProfile::with_reference_datetime(reference);
    let now = || (Some(local("2026-07-14T17:51:43")), Some(local("2026-07-14T17:51:44")));
    type TemporalRow<'a> = (&'a str, Option<i64>, Option<i64>);
    let cases: &[(&str, Vec<TemporalRow<'_>>)] = &[
        ("at this time of spring", Vec::new()),
        ("at this time of morning", vec![("morning", Some(28800), Some(43200))]),
        ("at the present time of writing", vec![("at the present time", now().0, now().1)]),
        ("at present", vec![("at present", now().0, now().1)]),
        ("at the minute", vec![("at the minute", now().0, now().1)]),
    ];
    let mut failures = Vec::new();
    for (query, want) in cases {
        let one_rows: Vec<_> = one
            .analyze(query)
            .unwrap()
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds)
            })
            .collect();
        let profile_result = profile.analyze(query).unwrap();
        let profile_rows: Vec<_> = profile_result
            .temporal_filters()
            .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
            .collect();
        let want: Vec<(String, Option<i64>, Option<i64>)> =
            want.iter().map(|&(s, a, b)| (s.to_owned(), a, b)).collect();
        for (api, got) in [("one-pass", one_rows), ("profile", profile_rows)] {
            if got != want {
                failures.push(format!("{api} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
