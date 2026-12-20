//! Bounds are whole seconds, so a move by a length that comes to no
//! whole number of seconds (`1.5 seconds ago`, `in 2.5 seconds`) is
//! refused rather than truncated to the second before it: no time
//! filter reads the length. A fraction of a minute or an hour that comes
//! to whole seconds still reads exactly (`1.5 minutes ago` is 23:58:30).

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

#[test]
fn a_fraction_of_a_second_is_refused() {
    check_refused(
        &["en", "es"],
        &[
            ("1.5 seconds ago", "1.5 seconds"),
            ("0.5 seconds ago", "0.5 seconds"),
            ("in 2.5 seconds", "2.5 seconds"),
            ("2.5 seconds from now", "2.5 seconds"),
            ("1.5 seconds later", "1.5 seconds"),
            ("more than 1.5 seconds ago", "1.5 seconds"),
            ("less than 1.5 seconds ago", "1.5 seconds"),
            ("within 1.5 seconds", "1.5 seconds"),
            ("next 1.5 seconds", "1.5 seconds"),
            ("last 1.5 seconds", "1.5 seconds"),
            ("for 1.5 seconds from 5pm", "1.5 seconds"),
            ("in 1.001 minutes", "1.001 minutes"),
            ("in 0.001 hours", "0.001 hours"),
            ("0.001 hours ago", "0.001 hours"),
            ("hace 1,5 segundos", "1,5 segundos"),
            ("1.01 minutes and 1.5 seconds ago", "1.5 seconds"),
            ("hace 1,01 minutos y 1,5 segundos", "1,5 segundos"),
            ("en 2,5 segundos", "2,5 segundos"),
        ],
    );
    check_refused(&["nl"], &[("1,5 seconde geleden", "1,5 seconde"), ("over 2,5 seconden", "2,5 seconden")]);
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
            (2026, 7, 14, "1 month and 1.5 days", "2026-08-16T05:00"),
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
/// the comparison with the length, though `more`, `than`, `más`, `de`,
/// `meer` and `dan` are stopwords. Without the comparison the caller
/// would read a plain length where the user asked for a bound.
#[test]
fn a_refused_comparison_stays_one_free_text_phrase() {
    let mut failures = Vec::new();
    for (language, query, free) in [
        ("en", "more than 1.5 seconds ago", "more than 1.5 seconds ago"),
        ("en", "less than 1.5 seconds ago", "less than 1.5 seconds ago"),
        ("en", "no more than 1.5 seconds ago", "no more than 1.5 seconds ago"),
        ("en", "More Than 1.5 Seconds Ago", "More Than 1.5 Seconds Ago"),
        ("en", "reports more than 1.5 seconds ago", "reports more than 1.5 seconds ago"),
        ("en", "more than 1.01 minutes and 1.5 seconds ago", "more than 1.01 minutes 1.5 seconds ago"),
        ("en", "more than 1.01 minutes and 1.5 seconds from now", "more than 1.01 minutes 1.5 seconds now"),
        ("en", "in more than 1.01 minutes and 1.5 seconds", "more than 1.01 minutes 1.5 seconds"),
        ("en", "more than 1.01 minutes and 1.5 seconds later", "more than 1.01 minutes 1.5 seconds later"),
        ("en", "more than 1.5 seconds from now", "more than 1.5 seconds now"),
        ("en", "more than 1.5 seconds later", "more than 1.5 seconds later"),
        ("en", "more than half a second ago", "more than half second ago"),
        ("en", "more than a quarter second ago", "more than quarter second ago"),
        ("en", "less than a quarter second ago", "less than quarter second ago"),
        ("en", "at least a quarter second ago", "at least quarter second ago"),
        ("en", "more than \u{00BD} second ago", "more than second ago"),
        ("en", "in more than 1.5 seconds", "more than 1.5 seconds"),
        ("en", "more than 1.5 months ago", "more than 1.5 months ago"),
        ("es", "hace más de 1,5 segundos", "hace más de 1,5 segundos"),
        ("es", "hace menos de 1,5 segundos", "hace menos de 1,5 segundos"),
        ("es", "hace no más de 1,5 segundos", "hace no más de 1,5 segundos"),
        ("es", "hace más de 1,5 meses", "hace más de 1,5 meses"),
        ("es", "en más de 1,01 minutos y 1,5 segundos", "más de 1,01 minutos 1,5 segundos"),
        ("es", "más de 1,01 minutos y 1,5 segundos después", "más de 1,01 minutos 1,5 segundos después"),
        ("es", "más de 1,01 minutos y 1,5 segundos a partir de ahora", "más de 1,01 minutos 1,5 segundos partir ahora"),
        ("nl", "meer dan 1,5 seconde geleden", "meer dan 1,5 seconde geleden"),
        ("nl", "minder dan 1,5 seconde geleden", "minder dan 1,5 seconde geleden"),
        ("nl", "meer dan een kwart seconde geleden", "meer dan kwart seconde geleden"),
        ("nl", "over meer dan 1,01 minuut en 1,5 seconde", "meer dan 1,01 minuut 1,5 seconde"),
        ("nl", "meer dan 1,01 minuut en 1,5 seconde later", "meer dan 1,01 minuut 1,5 seconde later"),
        ("nl", "meer dan 1,01 minuut en 1,5 seconde vanaf nu", "meer dan 1,01 minuut 1,5 seconde vanaf"),
    ] {
        let got = rows(&analyzer(language), query);
        if got != (Vec::new(), free.to_owned()) {
            failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want no filter, free {free:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A comparison the grammar reads keeps its filter: a whole length, a
/// fraction that comes to whole seconds, and a length that moves nothing.
#[test]
fn a_comparison_of_a_length_that_reads_keeps_its_filter() {
    use QueryComparisonOp::{Gt, Lt};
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
        ("es", "hace más de 2 segundos", Lt),
        ("es", "en más de 1,01 minutos y 1,4 segundos", Gt),
        ("nl", "meer dan 2 seconden geleden", Lt),
        ("nl", "over meer dan 1,01 minuut en 1,4 seconde", Gt),
        ("nl", "meer dan 1,01 minuut en 1,4 seconde vanaf nu", Gt),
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

/// A mixed length whose clock total is not a whole second is refused as
/// one phrase: neither its calendar prefix (`in 1 day`) nor its whole
/// clock prefix (`1 minute`) survives as a partial filter.
#[test]
fn a_mixed_length_with_subsecond_part_leaves_no_partial_filter() {
    let mut failures = Vec::new();
    for (language, query) in [
        ("en", "in 1 day and 1.5 seconds"),
        ("en", "in 2 days and 1.5 seconds"),
        ("en", "in 1 week and 1.5 seconds"),
        ("en", "in 1 day and 0.5 seconds"),
        ("en", "1 minute and 1.5 seconds ago"),
        ("en", "1 day and 1.5 seconds ago"),
        ("es", "en 1 día y 1,5 segundos"),
        ("es", "hace 1 día y 1,5 segundos"),
        ("nl", "over 1 dag en 1,5 seconde"),
        ("nl", "1 dag en 1,5 seconde geleden"),
    ] {
        let (filters, free) = rows(&analyzer(language), query);
        if !filters.is_empty() {
            failures.push(format!("{language} {query:?}: got partial filters {filters:?}, free {free:?}"));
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

/// `después de` ties a length to what follows, as `after` does, so it is
/// no move cue for a refused length: the Spanish phrase reads as its
/// English twin, a duration before a meeting and a duration beside
/// `después de hoy`. A bare `después` still refuses the move whole.
#[test]
fn despues_de_is_no_move_cue_for_a_refused_length() {
    let mut failures = Vec::new();
    for (es, en, want) in [
        (
            "1 minuto y 1,5 segundos después de la reunión",
            "1 minute and 1.5 seconds after the meeting",
            &["1 minuto y 1,5 segundos"][..],
        ),
        (
            "más de 1,01 minutos y 1,5 segundos después de la reunión",
            "more than 1.01 minutes and 1.5 seconds after the meeting",
            &["más de 1,01 minutos y 1,5 segundos"][..],
        ),
        (
            "1 minuto y 1,5 segundos después de hoy",
            "1 minute and 1.5 seconds after today",
            &["1 minuto y 1,5 segundos", "después de hoy"][..],
        ),
        (
            "2 días y 1,5 segundos después del lunes",
            "2 days and 1.5 seconds after monday",
            &["2 días y 1,5 segundos", "después del lunes"][..],
        ),
    ] {
        let bounds = |rows: &[Row]| rows.iter().map(|(_, op, a, b)| (*op, *a, *b)).collect::<Vec<_>>();
        let (got, _) = rows(&analyzer("es"), es);
        let (twin, _) = rows(&analyzer("en"), en);
        let surfaces = got.iter().map(|(s, ..)| s.as_str()).collect::<Vec<_>>();
        if surfaces != want || bounds(&got) != bounds(&twin) {
            failures.push(format!("{es:?}: got {got:?}, want {want:?} read as {en:?}: {twin:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
