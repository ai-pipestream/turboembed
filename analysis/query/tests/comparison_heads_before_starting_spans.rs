//! A comparison head before `<length> starting|beginning <point>` binds
//! the span the way it binds before `<length> after <point>`: a lower
//! head (`more than`, `at least`) is on or after the end of the span, an
//! upper head (`less than`, `at most`) is the span itself. Without the
//! head rules the head stayed in free text and the range ignored it, so
//! `more than 3 days starting tomorrow` read the exact span. The head
//! reads the same in both default profiles.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

type Row = (String, String, QueryComparisonOp, Option<i64>, Option<i64>, String);

/// A query, its value span, its comparison, and its bounds as local times.
type Want<'a> = (&'a str, &'a str, QueryComparisonOp, Option<&'a str>, Option<&'a str>);

/// The one temporal filter of `query` and the free text left over.
fn row(language: &str, query: &str) -> Row {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{language} {query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{language} {query}: {filter:?}") };
    (
        filter.surface.clone(),
        query[filter.value_span.range()].to_owned(),
        filter.comparison,
        t.start_epoch_seconds,
        t.end_epoch_seconds,
        plan.free_text,
    )
}

/// Each query reads its bound with no free text, in both profiles.
fn check(rows: &[Want<'_>]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        for &(query, value, op, start, end) in rows {
            let want = (query.to_owned(), value.to_owned(), op, start.map(local), end.map(local), String::new());
            let got = row(language, query);
            if got != want {
                failures.push(format!("{language} {query}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn comparison_heads_bind_a_span_starting_on_a_day() {
    use QueryComparisonOp::{Gte, Range};
    let span = (Some("2026-07-15T00:00"), Some("2026-07-18T00:00"));
    check(&[
        ("less than 3 days starting tomorrow", "less than 3 days starting tomorrow", Range, span.0, span.1),
        ("more than 3 days starting tomorrow", "more than 3 days starting tomorrow", Gte, span.1, None),
        ("at least 3 days starting tomorrow", "at least 3 days starting tomorrow", Gte, span.1, None),
        ("at most 3 days starting tomorrow", "at most 3 days starting tomorrow", Range, span.0, span.1),
        ("less than 3 days beginning tomorrow", "less than 3 days beginning tomorrow", Range, span.0, span.1),
        ("more than 3 days beginning tomorrow", "more than 3 days beginning tomorrow", Gte, span.1, None),
        ("at least 3 days beginning tomorrow", "at least 3 days beginning tomorrow", Gte, span.1, None),
        ("at most 3 days beginning tomorrow", "at most 3 days beginning tomorrow", Range, span.0, span.1),
        ("more than 3 days starting from tomorrow", "more than 3 days starting from tomorrow", Gte, span.1, None),
        ("less than 3 days starting on tomorrow", "less than 3 days starting on tomorrow", Range, span.0, span.1),
    ]);
}

#[test]
fn comparison_heads_bind_other_lengths_points_and_clocks() {
    use QueryComparisonOp::{Gte, Range};
    check(&[
        // A length from a week, a month, or a named day ends where the
        // bare span ends, and a lower head starts there.
        (
            "at least 2 weeks starting next month",
            "at least 2 weeks starting next month",
            Gte,
            Some("2026-08-15T00:00"),
            None,
        ),
        (
            "more than 2 weeks starting next month",
            "more than 2 weeks starting next month",
            Gte,
            Some("2026-08-15T00:00"),
            None,
        ),
        (
            "at least 2 weeks starting May 20th",
            "at least 2 weeks starting May 20th",
            Gte,
            Some("2026-06-03T00:00"),
            None,
        ),
        (
            "under 2 weeks starting May 20th",
            "under 2 weeks starting May 20th",
            Range,
            Some("2026-05-20T00:00"),
            Some("2026-06-03T00:00"),
        ),
        (
            "less than 1 week and 2 days starting tomorrow",
            "less than 1 week and 2 days starting tomorrow",
            Range,
            Some("2026-07-15T00:00"),
            Some("2026-07-24T00:00"),
        ),
        (
            "more than 1 week and 2 days starting tomorrow",
            "more than 1 week and 2 days starting tomorrow",
            Gte,
            Some("2026-07-24T00:00"),
            None,
        ),
        (
            "less than 2 months starting tomorrow",
            "less than 2 months starting tomorrow",
            Range,
            Some("2026-07-15T00:00"),
            Some("2026-09-15T00:00"),
        ),
        (
            "more than 2 months starting tomorrow",
            "more than 2 months starting tomorrow",
            Gte,
            Some("2026-09-15T00:00"),
            None,
        ),
        // A clock length from a day, and from a dated clock, ends the
        // clock after the start; the lower head starts there.
        (
            "more than 2 hours starting tomorrow",
            "more than 2 hours starting tomorrow",
            Gte,
            Some("2026-07-15T02:00"),
            None,
        ),
        (
            "more than 2 hours starting tomorrow at 3pm",
            "more than 2 hours starting tomorrow at 3pm",
            Gte,
            Some("2026-07-15T17:00"),
            None,
        ),
        (
            "less than 2 hours starting tomorrow at 3pm",
            "less than 2 hours starting tomorrow at 3pm",
            Range,
            Some("2026-07-15T15:00"),
            Some("2026-07-15T17:00"),
        ),
    ]);
}

/// The lower cue-table heads and the upper ones, each before the span.
const LOWER_HEADS: &[&str] = &[
    "over",
    "above",
    "exceeding",
    "minimum",
    "at least",
    "no less",
    "greater than",
    "higher than",
    "no under",
    "not under",
    "no below",
    "not below",
    "minimum of",
    "no less than",
    "not less than",
    "no fewer than",
    "not fewer than",
    "no lower than",
    "not lower than",
    "a minimum of",
];

const UPPER_HEADS: &[&str] = &[
    "under",
    "below",
    "max",
    "maximum",
    "at most",
    "up to",
    "no more",
    "fewer than",
    "lower than",
    "no over",
    "not over",
    "no above",
    "not above",
    "no exceeding",
    "not exceeding",
    "max of",
    "maximum of",
    "no more than",
    "not more than",
    "no greater than",
    "no higher than",
    "not greater than",
    "not higher than",
    "a max of",
    "a maximum of",
];

#[test]
fn every_cue_table_head_binds_the_span() {
    use QueryComparisonOp::{Gte, Range};
    let span = (Some("2026-07-15T00:00"), Some("2026-07-18T00:00"));
    let mut rows = Vec::new();
    for head in LOWER_HEADS {
        let query = format!("{head} 3 days starting tomorrow");
        rows.push((query, Gte, span.1, None));
    }
    for head in UPPER_HEADS {
        let query = format!("{head} 3 days starting tomorrow");
        rows.push((query, Range, span.0, span.1));
    }
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        for (query, op, start, end) in &rows {
            let want = (query.clone(), query.clone(), *op, start.map(local), end.map(local), String::new());
            let got = row(language, query);
            if got != want {
                failures.push(format!("{language} {query}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A whole count of working days ends its span by counting the start
/// day, which no shift of the start states, so a lower head leaves the
/// bare span alone. An upper head is that span, as ever.
#[test]
fn a_lower_head_leaves_a_working_day_span_alone() {
    use QueryComparisonOp::Range;
    let span = "3 business days starting tomorrow";
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        for head in ["more than", "at least", "no less than", "not fewer than"] {
            let query = format!("{head} {span}");
            let want = (
                span.to_owned(),
                span.to_owned(),
                Range,
                Some(local("2026-07-15T00:00")),
                Some(local("2026-07-18T00:00")),
                head.to_owned(),
            );
            let got = row(language, &query);
            if got != want {
                failures.push(format!("{language} {query}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    check(&[(
        "less than 3 business days starting tomorrow",
        "less than 3 business days starting tomorrow",
        Range,
        Some("2026-07-15T00:00"),
        Some("2026-07-18T00:00"),
    )]);
}

/// A clock with no day (`5pm`, `noon`, `17:00`, `midnight`) opens a
/// span on no day, so the end of that span is no point a bound can
/// state. A lower head leaves the bare span alone, as before a whole
/// count of working days, and stays in free text. An upper head is that
/// span, as ever, and a clock on a day or `now` still takes the bound.
#[test]
fn a_lower_head_leaves_a_clock_only_span_alone() {
    use QueryComparisonOp::{Gte, Range};
    const HOUR: i64 = 3600;
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        for (head, span, start, end) in [
            ("more than", "30 minutes starting 5pm", 17 * HOUR, 17 * HOUR + 1800),
            ("at least", "30 minutes starting 5pm", 17 * HOUR, 17 * HOUR + 1800),
            ("over", "2 hours starting 5pm", 17 * HOUR, 19 * HOUR),
            ("no less than", "2 hours starting 5pm", 17 * HOUR, 19 * HOUR),
            ("not less than", "2 hours starting 5pm", 17 * HOUR, 19 * HOUR),
            ("no fewer than", "2 hours starting 5pm", 17 * HOUR, 19 * HOUR),
            ("a minimum of", "2 hours starting 5pm", 17 * HOUR, 19 * HOUR),
            ("more than", "2 hours starting noon", 12 * HOUR, 14 * HOUR),
            ("more than", "2 hours beginning 5pm", 17 * HOUR, 19 * HOUR),
            ("more than", "2 hours starting 17:00", 17 * HOUR, 19 * HOUR),
            ("more than", "2 hours starting from 5pm", 17 * HOUR, 19 * HOUR),
        ] {
            let query = format!("{head} {span}");
            let want = (span.to_owned(), span.to_owned(), Range, Some(start), Some(end), head.to_owned());
            let got = row(language, &query);
            if got != want {
                failures.push(format!("{language} {query}:\n   got {got:?}\n  want {want:?}"));
            }
        }
        for (query, start, end) in [
            ("less than 30 minutes starting 5pm", 17 * HOUR, 17 * HOUR + 1800),
            ("at most 2 hours starting noon", 12 * HOUR, 14 * HOUR),
        ] {
            let want = (query.to_owned(), query.to_owned(), Range, Some(start), Some(end), String::new());
            let got = row(language, query);
            if got != want {
                failures.push(format!("{language} {query}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    check(&[
        (
            "more than 2 hours starting tomorrow at 5pm",
            "more than 2 hours starting tomorrow at 5pm",
            Gte,
            Some("2026-07-15T19:00"),
            None,
        ),
        (
            "more than 2 hours starting 5pm tomorrow",
            "more than 2 hours starting 5pm tomorrow",
            Gte,
            Some("2026-07-15T19:00"),
            None,
        ),
    ]);
    // `now` names no day either, but it is the reference instant, which
    // the length moves.
    for language in ["en", "es"] {
        let (surface, _, op, start, end, free) = row(language, "more than 2 hours starting now");
        assert_eq!(
            (surface.as_str(), op, start, end, free.as_str()),
            ("more than 2 hours starting now", Gte, Some(local("2026-07-14T02:00")), None, ""),
            "{language}"
        );
    }
}

/// A start that is itself moved or modified (`in 2 weeks`, `3 days ago`,
/// `2 days after tomorrow`, `early July`) already holds a shift or a
/// part of its period, which the length must not overwrite. A lower
/// head declines it, so the length and the start read apart as they do
/// with no head.
#[test]
fn a_lower_head_leaves_a_moved_or_modified_start_alone() {
    use QueryComparisonOp::{Gt, Gte};
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for (start, day) in [
            ("starting in 2 weeks", "2026-07-28T00:00"),
            ("starting 3 days ago", "2026-07-11T00:00"),
            ("starting 2 days after tomorrow", "2026-07-17T00:00"),
            ("starting early July", "2026-07-01T00:00"),
        ] {
            let query = format!("more than 3 days {start}");
            let plan = analyzer.analyze(&query).unwrap();
            let got: Vec<_> = plan
                .filters
                .iter()
                .map(|f| {
                    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{language} {query}: {f:?}") };
                    (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
                })
                .collect();
            let want =
                vec![("more than 3 days".to_owned(), Gt, None, None), (start.to_owned(), Gte, Some(local(day)), None)];
            if got != want || !plan.free_text.is_empty() {
                failures
                    .push(format!("{language} {query}:\n   got {got:?}, free {:?}\n  want {want:?}", plan.free_text));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A cue head cut off by a line break or a comma does not bind the span.
#[test]
fn a_separated_cue_head_leaves_the_span_alone() {
    for language in ["en", "es"] {
        for query in [
            "at most\n3 days starting tomorrow",
            "at most, 3 days starting tomorrow",
            "at least\n3 days starting tomorrow",
            "at\nleast 3 days starting tomorrow",
            "at least, 3 days starting tomorrow",
            "a minimum\nof 3 days starting tomorrow",
        ] {
            let (surface, _, op, start, end, _) = row(language, query);
            assert_eq!(
                (surface.as_str(), op, start, end),
                (
                    "3 days starting tomorrow",
                    QueryComparisonOp::Range,
                    Some(local("2026-07-15T00:00")),
                    Some(local("2026-07-18T00:00"))
                ),
                "{language} {query:?}"
            );
        }
    }
}
