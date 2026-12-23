//! Bounds are whole seconds. A move by a length that comes to no whole
//! number of seconds (`1.5 seconds ago`, `in 2.5 seconds`) reads the
//! second that holds the moved instant, as `2026-07-14T00:00:01.5`
//! reads 00:00:01: `1.5 seconds ago` is 23:59:58. A window of such a
//! length (`within 1.5 seconds`, `less than 1.5 seconds ago`) has no end
//! inside a second, so it is refused: no time filter reads the length. A
//! fraction of a minute or an hour that comes to whole seconds reads
//! exactly (`1.5 minutes ago` is 23:58:30).

use turbo_analysis_layers::Origin;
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

/// Each filter of `query` as its surface, comparison and bounds, with
/// the free text left over. A filter that is not temporal says so in its
/// surface and has no bounds.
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

/// No temporal filter of `query` reads `length`, in any of `languages`.
fn check_refused(languages: &[&str], want: &[(&str, &str)]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language);
        for &(query, length) in want {
            let plan = analyzer.analyze(query).unwrap();
            let read: Vec<_> = plan
                .filters
                .iter()
                .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)) && f.surface.contains(length))
                .collect();
            if !read.is_empty() {
                failures.push(format!("{language} {query:?}: {length:?} read as {:?}", rows(&analyzer, query)));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A window of a fraction of a second has no end inside a second, so it
/// is refused: no time filter reads the length.
#[test]
fn a_window_of_a_fraction_of_a_second_is_refused() {
    check_refused(
        &["en", "es"],
        &[
            ("less than 1.5 seconds ago", "1.5 seconds"),
            ("within 1.5 seconds", "1.5 seconds"),
            ("next 1.5 seconds", "1.5 seconds"),
            ("last 1.5 seconds", "1.5 seconds"),
            ("for 1.5 seconds from 5pm", "1.5 seconds"),
            ("dentro de 1,5 segundos", "1,5 segundos"),
        ],
    );
    check_refused(&["nl"], &[("binnen 1,5 seconde", "1,5 seconde"), ("de komende 1,5 seconde", "1,5 seconde")]);
}

/// A span of a fraction of a second from a day has no end inside a
/// second, so none is built: the length and the day read apart, as a
/// head before them does, and no word is lost to the span. A lower head
/// bounds the second the moved instant lands in, 0.001 days being 86.4
/// seconds.
#[test]
fn a_span_of_a_fraction_of_a_second_reads_its_length_and_day_apart() {
    use QueryComparisonOp::{Eq, Gte, Lt};
    let tomorrow = Some(local("2026-07-15T00:00"));
    let monday = Some(local("2026-07-20T00:00"));
    let mut failures = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, want) in [
            (
                "0.5 seconds starting tomorrow",
                vec![("0.5 seconds", Eq, None, None), ("starting tomorrow", Gte, tomorrow, None)],
            ),
            (
                "less than 0.5 seconds starting tomorrow",
                vec![("less than 0.5 seconds", Lt, None, None), ("starting tomorrow", Gte, tomorrow, None)],
            ),
            (
                "0.001 days starting 2026-07-20",
                vec![("0.001 days", Eq, None, None), ("starting 2026-07-20", Gte, monday, None)],
            ),
            (
                "more than 0.5 seconds starting tomorrow",
                vec![("more than 0.5 seconds starting tomorrow", Gte, tomorrow, None)],
            ),
            (
                "more than 0.001 days starting 2026-07-20",
                vec![("more than 0.001 days starting 2026-07-20", Gte, Some(local("2026-07-20T00:01:26")), None)],
            ),
        ] {
            let want: Vec<Row> = want.into_iter().map(|(surface, op, a, b)| (surface.to_owned(), op, a, b)).collect();
            let got = rows(&analyzer, query);
            if got != (want.clone(), String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Each query is one filter over the whole query, in both profiles.
fn check(want: &[(&str, QueryComparisonOp, Option<&str>, Option<&str>)]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for &(query, op, start, end) in want {
            let row = (query.to_owned(), op, start.map(local), end.map(local));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn whole_seconds_still_read() {
    use QueryComparisonOp::Range;
    check(&[
        ("1.5 minutes ago", Range, Some("2026-07-13T23:58:30"), Some("2026-07-13T23:59:30")),
        ("in 2.5 minutes", Range, Some("2026-07-14T00:02:30"), Some("2026-07-14T00:03:30")),
        ("in 0.25 minutes", Range, Some("2026-07-14T00:00:15"), Some("2026-07-14T00:01:15")),
        ("in 2 seconds", Range, Some("2026-07-14T00:00:02"), Some("2026-07-14T00:00:03")),
        ("2 seconds ago", Range, Some("2026-07-13T23:59:58"), Some("2026-07-13T23:59:59")),
    ]);
}

/// A move by a fraction of a second reads the second the moved instant
/// falls in, never the second after it: `0.5 seconds ago` is the second
/// before now, and `in 1.001 minutes`, 60.06 seconds on, is 00:01:00.
#[test]
fn a_fraction_of_a_second_reads_the_second_it_lands_in() {
    use QueryComparisonOp::Range;
    check(&[
        ("1.5 seconds ago", Range, Some("2026-07-13T23:59:58"), Some("2026-07-13T23:59:59")),
        ("0.5 seconds ago", Range, Some("2026-07-13T23:59:59"), Some("2026-07-14T00:00")),
        ("in 2.5 seconds", Range, Some("2026-07-14T00:00:02"), Some("2026-07-14T00:00:03")),
        ("2.5 seconds from now", Range, Some("2026-07-14T00:00:02"), Some("2026-07-14T00:00:03")),
        ("1.5 seconds later", Range, Some("2026-07-14T00:00:01"), Some("2026-07-14T00:00:02")),
        ("in 1.001 minutes", Range, Some("2026-07-14T00:01"), Some("2026-07-14T00:01:01")),
        ("in 0.001 hours", Range, Some("2026-07-14T00:00:03"), Some("2026-07-14T00:00:04")),
        ("0.001 hours ago", Range, Some("2026-07-13T23:59:56"), Some("2026-07-13T23:59:57")),
        ("hace 1,5 segundos", Range, Some("2026-07-13T23:59:58"), Some("2026-07-13T23:59:59")),
        ("1.01 minutes and 1.5 seconds ago", Range, Some("2026-07-13T23:58:57"), Some("2026-07-13T23:58:58")),
        ("hace 1,01 minutos y 1,5 segundos", Range, Some("2026-07-13T23:58:57"), Some("2026-07-13T23:58:58")),
        ("en 2,5 segundos", Range, Some("2026-07-14T00:00:02"), Some("2026-07-14T00:00:03")),
    ]);
    let analyzer = analyzer("nl");
    for (query, start, end) in [
        ("1,5 seconde geleden", "2026-07-13T23:59:58", "2026-07-13T23:59:59"),
        ("over 2,5 seconden", "2026-07-14T00:00:02", "2026-07-14T00:00:03"),
    ] {
        let row = (query.to_owned(), Range, Some(local(start)), Some(local(end)));
        assert_eq!(rows(&analyzer, query), (vec![row], String::new()), "nl {query:?}");
    }
}

#[test]
fn a_multi_day_length_from_an_undated_clock_uses_the_reference_day() {
    use QueryComparisonOp::Range;
    check(&[
        ("for 1.5 days from 5pm", Range, Some("2026-07-14T17:00"), Some("2026-07-16T05:00")),
        ("from 5pm for 24 hours", Range, Some("2026-07-14T17:00"), Some("2026-07-15T17:00")),
    ]);
}

#[test]
fn fractional_weeks_from_a_clock_keep_their_full_length_in_either_order() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (weeks, days, end) in [
            ("0.5 weeks", "3.5 days", "2026-07-18T05:00"),
            ("1.5 weeks", "10.5 days", "2026-07-25T05:00"),
            ("1.25 weeks", "8.75 days", "2026-07-23T11:00"),
            ("0.5 weeks and 1 day", "4.5 days", "2026-07-19T05:00"),
        ] {
            for length in [weeks, days] {
                for query in [format!("for {length} from 5pm"), format!("from 5pm for {length}")] {
                    let expected =
                        (query.clone(), QueryComparisonOp::Range, Some(local("2026-07-14T17:00")), Some(local(end)));
                    assert_eq!(rows(&analyzer, &query), (vec![expected], String::new()), "{language} {query}");
                }
            }
        }
    }
    check_refused(
        &["en", "es", "nl"],
        &[("for 1.001 weeks from 5pm", "1.001 weeks"), ("from 5pm for 1.001 weeks", "1.001 weeks")],
    );
}

#[test]
fn an_implicit_start_day_uses_the_same_calendar_as_today() {
    for language in ["en", "es", "nl"] {
        for (year, month, day, length, end) in [
            (2026, 1, 31, "1 month", "2026-02-28T17:00"),
            (2024, 1, 31, "1 month", "2024-02-29T17:00"),
            (2023, 7, 14, "1 year", "2024-07-14T17:00"),
            (2026, 7, 14, "1 month", "2026-08-14T17:00"),
        ] {
            let analyzer = OnePassQueryAnalyzer::builder()
                .with_default_language(language)
                .with_reference_date(Date::new(year, month, day).unwrap())
                .build()
                .unwrap();
            let read = |start: &str| {
                let query = format!("for {length} from {start}");
                let plan = analyzer.analyze(&query).unwrap();
                let [filter] = plan.filters.as_slice() else { panic!("{language} {query}: {:?}", plan.filters) };
                assert_eq!(filter.surface, query);
                assert!(plan.free_text.is_empty(), "{query}");
                assert_eq!(filter.comparison, QueryComparisonOp::Range);
                let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}") };
                assert_eq!(t.origin, Origin::Relative, "{query}");
                assert_eq!(t.end_epoch_seconds, Some(local(end)), "{language} {query}");
                t.clone()
            };
            assert_eq!(read("5pm"), read("today at 5pm"), "{language} {length}");
        }
    }
}

/// A length is checked as a whole: `1.01 minutes and 1.4 seconds` is 62
/// seconds, though neither part is a whole number of seconds on its own,
/// so it moves, with a date and without one.
#[test]
fn a_length_of_whole_seconds_moves_though_its_parts_are_not() {
    use QueryComparisonOp::Range;
    check(&[
        ("1.01 minutes and 1.4 seconds ago", Range, Some("2026-07-13T23:58:58"), Some("2026-07-13T23:58:59")),
        ("in 1.01 minutes and 1.4 seconds", Range, Some("2026-07-14T00:01:02"), Some("2026-07-14T00:01:03")),
        ("hace 1,01 minutos y 1,4 segundos", Range, Some("2026-07-13T23:58:58"), Some("2026-07-13T23:58:59")),
        (
            "for 1.01 minutes and 1.4 seconds from 5pm tomorrow",
            Range,
            Some("2026-07-15T17:00"),
            Some("2026-07-15T17:01:02"),
        ),
        (
            "today from 5pm for 1.01 minutes and 1.4 seconds",
            Range,
            Some("2026-07-14T17:00"),
            Some("2026-07-14T17:01:02"),
        ),
    ]);
    let analyzer = analyzer("nl");
    let query = "1,01 minuut en 1,4 seconde geleden";
    let row = (query.to_owned(), Range, Some(local("2026-07-13T23:58:58")), Some(local("2026-07-13T23:58:59")));
    assert_eq!(rows(&analyzer, query), (vec![row], String::new()), "nl {query:?}");
}

/// A comparison of a refused length is refused as a whole, like the
/// length alone: no filter reads any part of it, and the free text keeps
/// the comparison with the length, though `less`, `than`, `menos`, `de`,
/// `minder` and `dan` are stopwords. A strict upper head on a fraction of
/// a second reads a window, which has no end inside a second; a month
/// and a half moves no day; and `a partir de ahora` after a joined length
/// moves it no more than after a whole one. Without the comparison the
/// caller would read a plain length where the user asked for a bound.
#[test]
fn a_refused_comparison_stays_one_free_text_phrase() {
    let mut failures = Vec::new();
    for (language, query, free) in [
        ("en", "less than 1.5 seconds ago", "less than 1.5 seconds ago"),
        ("en", "Less Than 1.5 Seconds Ago", "Less Than 1.5 Seconds Ago"),
        ("en", "reports less than 1.5 seconds ago", "reports less than 1.5 seconds ago"),
        ("en", "less than a quarter second ago", "less than quarter second ago"),
        ("en", "more than 1.5 months ago", "more than 1.5 months ago"),
        ("es", "hace menos de 1,5 segundos", "hace menos de 1,5 segundos"),
        ("es", "hace más de 1,5 meses", "hace más de 1,5 meses"),
        ("es", "más de 1,01 minutos y 1,5 segundos a partir de ahora", "más de 1,01 minutos 1,5 segundos partir ahora"),
        ("nl", "minder dan 1,5 seconde geleden", "minder dan 1,5 seconde geleden"),
    ] {
        let got = rows(&analyzer(language), query);
        if got != (Vec::new(), free.to_owned()) {
            failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want no filter, free {free:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A comparison the grammar reads keeps its filter: a whole length, a
/// fraction that comes to whole seconds, an open bound on the second a
/// fraction of a second lands in, and a length that moves nothing.
#[test]
fn a_comparison_of_a_length_that_reads_keeps_its_filter() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let mut failures = Vec::new();
    for (language, query, op) in [
        ("en", "more than 2 seconds ago", Lt),
        ("en", "more than 1.5 minutes ago", Lt),
        ("en", "more than 1.01 minutes and 1.4 seconds ago", Lt),
        ("en", "in more than 1.5 minutes", Gt),
        ("en", "in more than 1.01 minutes and 1.4 seconds", Gt),
        ("en", "more than 1.5 minutes from now", Gt),
        ("en", "more than 1.01 minutes and 1.4 seconds from now", Gt),
        ("en", "more than 1.01 minutes and 1.4 seconds later", Gt),
        ("en", "more than 1.5 seconds", Gt),
        ("en", "more than 1.5 seconds ago", Lt),
        ("en", "no more than 1.5 seconds ago", Gte),
        ("en", "More Than 1.5 Seconds Ago", Lt),
        ("en", "more than 1.01 minutes and 1.5 seconds ago", Lt),
        ("en", "more than 1.01 minutes and 1.5 seconds from now", Gt),
        ("en", "in more than 1.01 minutes and 1.5 seconds", Gt),
        ("en", "more than 1.01 minutes and 1.5 seconds later", Gt),
        ("en", "more than 1.5 seconds from now", Gt),
        ("en", "more than 1.5 seconds later", Gt),
        ("en", "more than half a second ago", Lt),
        ("en", "more than a quarter second ago", Lt),
        ("en", "at least a quarter second ago", Lte),
        ("en", "more than \u{00BD} second ago", Lt),
        ("en", "in more than 1.5 seconds", Gt),
        ("es", "hace más de 2 segundos", Lt),
        ("es", "en más de 1,01 minutos y 1,4 segundos", Gt),
        ("es", "hace más de 1,5 segundos", Lt),
        ("es", "hace no más de 1,5 segundos", Gte),
        ("es", "en más de 1,01 minutos y 1,5 segundos", Gt),
        ("es", "más de 1,01 minutos y 1,5 segundos después", Gt),
        ("nl", "meer dan 2 seconden geleden", Lt),
        ("nl", "over meer dan 1,01 minuut en 1,4 seconde", Gt),
        ("nl", "meer dan 1,01 minuut en 1,4 seconde vanaf nu", Gt),
        ("nl", "meer dan 1,5 seconde geleden", Lt),
        ("nl", "meer dan een kwart seconde geleden", Lt),
        ("nl", "over meer dan 1,01 minuut en 1,5 seconde", Gt),
        ("nl", "meer dan 1,01 minuut en 1,5 seconde later", Gt),
        ("nl", "meer dan 1,01 minuut en 1,5 seconde vanaf nu", Gt),
    ] {
        let (filters, free) = rows(&analyzer(language), query);
        let read: Vec<_> = filters.iter().map(|(surface, op, ..)| (surface.as_str(), *op)).collect();
        if read != [(query, op)] || !free.is_empty() {
            let want = format!("want one {op:?} filter");
            failures.push(format!("{language} {query:?}:\n   got {filters:?}, free {free:?}\n  {want}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// An open bound on a fraction of a second bounds the second the moved
/// instant lands in, as the same bound on a whole length does: `more than
/// 1.5 seconds ago` is before 23:59:58, as `more than 2 seconds ago` is.
#[test]
fn an_open_bound_bounds_the_second_a_fraction_lands_in() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let mut failures = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, op, start, end) in [
            ("more than 1.5 seconds ago", Lt, None, Some("2026-07-13T23:59:58")),
            ("no more than 1.5 seconds ago", Gte, Some("2026-07-13T23:59:58"), None),
            ("at least a quarter second ago", Lte, None, Some("2026-07-13T23:59:59")),
            ("in more than 1.5 seconds", Gt, Some("2026-07-14T00:00:01"), None),
        ] {
            let row = (query.to_owned(), op, start.map(local), end.map(local));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A mixed length whose clock total is not a whole second moves as one
/// length to the second it lands in: neither its calendar prefix (`in 1
/// day`) nor its whole clock prefix (`1 minute`) is left as a partial
/// filter.
#[test]
fn a_mixed_length_with_subsecond_part_moves_as_one_length() {
    use QueryComparisonOp::Range;
    let mut failures = Vec::new();
    for (language, query, start, end) in [
        ("en", "in 1 day and 1.5 seconds", "2026-07-15T00:00:01", "2026-07-15T00:00:02"),
        ("en", "in 2 days and 1.5 seconds", "2026-07-16T00:00:01", "2026-07-16T00:00:02"),
        ("en", "in 1 week and 1.5 seconds", "2026-07-21T00:00:01", "2026-07-21T00:00:02"),
        ("en", "in 1 day and 0.5 seconds", "2026-07-15T00:00", "2026-07-15T00:00:01"),
        ("en", "1 minute and 1.5 seconds ago", "2026-07-13T23:58:58", "2026-07-13T23:58:59"),
        ("en", "1 day and 1.5 seconds ago", "2026-07-12T23:59:58", "2026-07-12T23:59:59"),
        ("es", "en 1 día y 1,5 segundos", "2026-07-15T00:00:01", "2026-07-15T00:00:02"),
        ("es", "hace 1 día y 1,5 segundos", "2026-07-12T23:59:58", "2026-07-12T23:59:59"),
        ("nl", "over 1 dag en 1,5 seconde", "2026-07-15T00:00:01", "2026-07-15T00:00:02"),
        ("nl", "1 dag en 1,5 seconde geleden", "2026-07-12T23:59:58", "2026-07-12T23:59:59"),
    ] {
        let row = (query.to_owned(), Range, Some(local(start)), Some(local(end)));
        let got = rows(&analyzer(language), query);
        if got != (vec![row.clone()], String::new()) {
            failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Whole-second fractional moves with comparator heads and bare duration
/// comparisons preceded by another language's future cue keep their
/// filters intact.
#[test]
fn whole_second_comparisons_and_foreign_prefixes_keep_their_filters() {
    let mut failures = Vec::new();
    for (language, query) in [
        ("en", "at least 1.5 minutes ago"),
        ("en", "at most 1.5 minutes ago"),
        ("en", "at least 1.5 minutes from now"),
        ("en", "at least 1.5 minutes later"),
        ("en", "at least 0.5 minutes ago"),
        ("en", "at least 2.5 minutes ago"),
        ("en", "at least 1.5 hours ago"),
        ("en", "at least 0.1 hours ago"),
        ("en", "over 1.5 minutes ago"),
        ("en", "under 1.5 minutes ago"),
        ("en", "in at least 1.5 minutes"),
        ("en", "in over 1.5 minutes"),
        ("en", "over more than 1.5 minutes"),
        ("en", "over more than 1.5 seconds"),
        ("nl", "en meer dan 1,5 minuut"),
        ("nl", "en meer dan 1,5 uur"),
        ("nl", "rapporten en meer dan 1,5 minuut"),
        ("nl", "en meer dan 1,5 seconde"),
    ] {
        let (filters, free) = rows(&analyzer(language), query);
        if filters.is_empty() {
            failures.push(format!("{language} {query:?}: filter dropped, free {free:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `después de` ties a length to what follows, as `after` does: before a
/// meeting it moves nothing, so the Spanish phrase reads as its English
/// twin, a duration, and beside `después de hoy` it reads as the same
/// phrase with whole seconds reads in Spanish. A bare `después` moves the
/// length from now, as it does a whole one.
#[test]
fn despues_de_reads_a_fraction_as_its_twin() {
    let mut failures = Vec::new();
    for (es, (language, twin), want) in [
        (
            "1 minuto y 1,5 segundos después de la reunión",
            ("en", "1 minute and 1.5 seconds after the meeting"),
            &["1 minuto y 1,5 segundos"][..],
        ),
        (
            "más de 1,01 minutos y 1,5 segundos después de la reunión",
            ("en", "more than 1.01 minutes and 1.5 seconds after the meeting"),
            &["más de 1,01 minutos y 1,5 segundos"][..],
        ),
        (
            "1 minuto y 1,5 segundos después de hoy",
            ("es", "1 minuto y 2 segundos después de hoy"),
            &["1 minuto y 1,5 segundos", "después de hoy"][..],
        ),
        (
            "2 días y 1,5 segundos después del lunes",
            ("es", "2 días y 2 segundos después del lunes"),
            &["2 días y 1,5 segundos", "después del lunes"][..],
        ),
    ] {
        let bounds = |rows: &[Row]| rows.iter().map(|(_, op, a, b)| (*op, *a, *b)).collect::<Vec<_>>();
        let (got, _) = rows(&analyzer("es"), es);
        let (read, _) = rows(&analyzer(language), twin);
        let surfaces = got.iter().map(|(s, ..)| s.as_str()).collect::<Vec<_>>();
        if surfaces != want || bounds(&got) != bounds(&read) {
            failures.push(format!("{es:?}: got {got:?}, want {want:?} read as {language} {twin:?}: {read:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
