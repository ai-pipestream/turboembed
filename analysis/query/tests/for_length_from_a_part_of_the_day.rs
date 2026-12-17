//! `N <length> starting <part of a day>` runs from the start of that
//! part, at the hour the grammar gives the part when it stands alone:
//! `tomorrow morning` begins at 08:00 and `tonight` at 20:00. Both
//! default profiles read it as one range over the whole query.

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

/// Each query is one range filter over the whole query with the bounds
/// given, in both profiles.
fn check(want: &[(&str, &str, &str)]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for &(query, start, end) in want {
            let row = (query.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_clock_length_from_a_part_of_a_day_runs_from_the_start_of_the_part() {
    check(&[
        ("2 hours starting tomorrow morning", "2026-07-15T08:00", "2026-07-15T10:00"),
        ("2 Hours Starting Tomorrow Morning", "2026-07-15T08:00", "2026-07-15T10:00"),
        ("2 hours beginning tomorrow morning", "2026-07-15T08:00", "2026-07-15T10:00"),
        ("for 2 hours from tomorrow morning", "2026-07-15T08:00", "2026-07-15T10:00"),
        ("30 minutes starting tomorrow morning", "2026-07-15T08:00", "2026-07-15T08:30"),
        ("2 hours starting this morning", "2026-07-14T08:00", "2026-07-14T10:00"),
        ("2 hours starting tomorrow afternoon", "2026-07-15T12:00", "2026-07-15T14:00"),
        ("2 hours starting this evening", "2026-07-14T16:00", "2026-07-14T18:00"),
        ("2 hours starting tomorrow evening", "2026-07-15T16:00", "2026-07-15T18:00"),
        ("2 hours starting tonight", "2026-07-14T20:00", "2026-07-14T22:00"),
        ("2 hours starting tomorrow night", "2026-07-15T20:00", "2026-07-15T22:00"),
        ("6 hours starting tomorrow night", "2026-07-15T20:00", "2026-07-16T02:00"),
        ("2 hours starting monday morning", "2026-07-20T08:00", "2026-07-20T10:00"),
        ("2 hours starting july 20 in the morning", "2026-07-20T08:00", "2026-07-20T10:00"),
    ]);
}

/// A length in days runs from the start of the part too.
#[test]
fn a_day_length_from_a_part_of_a_day_runs_from_the_start_of_the_part() {
    check(&[
        ("3 days starting tomorrow morning", "2026-07-15T08:00", "2026-07-18T08:00"),
        ("2 weeks starting tonight", "2026-07-14T20:00", "2026-07-28T20:00"),
    ]);
}

/// A `for` before `starting` is not part of the rule, as with `for 2
/// hours starting tomorrow`: the English profile drops it as a filler
/// word and the Spanish profile keeps it as free text.
#[test]
fn a_leading_for_reads_as_it_does_before_a_day() {
    let mut failures = Vec::new();
    for (query, start, end) in [
        ("for 2 hours starting tomorrow morning", "2026-07-15T08:00", "2026-07-15T10:00"),
        ("for 2 hours starting tonight", "2026-07-14T20:00", "2026-07-14T22:00"),
    ] {
        let row = (query[4..].to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)));
        for (language, free) in [("en", ""), ("es", "for")] {
            let want = (vec![row.clone()], free.to_owned());
            let got = rows(&analyzer(language), query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// No two filters of these share a word, whatever the separator.
#[test]
fn no_two_filters_share_a_word() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "for 2 hours starting tomorrow morning",
            "for 2 hours\nstarting tomorrow morning",
            "for 2 hours, starting tomorrow morning",
            "2 hours starting tomorrow at dawn",
            "2 hours starting next week morning",
            "2 hours starting the morning of july 20",
            "less than 3 hours after tomorrow morning",
            "2 horas a partir de mañana por la mañana",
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

/// A part with no date has no day to count from. A length that ends
/// within 24 hours is a span of the clock, which may pass midnight.
#[test]
fn a_clock_length_within_a_day_from_a_part_with_no_date_is_a_span_of_the_clock() {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, start, end) in [
            ("2 hours starting in the morning", 8 * 3600, 10 * 3600),
            ("2 hours starting morning", 8 * 3600, 10 * 3600),
            ("30 minutes starting in the morning", 8 * 3600, 8 * 3600 + 1800),
            ("1 hour and 30 minutes starting in the morning", 8 * 3600, 9 * 3600 + 1800),
            ("10 hours starting in the evening", 16 * 3600, 2 * 3600),
            ("23 hours starting in the morning", 8 * 3600, 7 * 3600),
            ("half a day starting in the morning", 8 * 3600, 20 * 3600),
        ] {
            let want = (vec![(query.to_owned(), QueryComparisonOp::Range, Some(start), Some(end))], String::new());
            let got = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A length in days, weeks or months, or a clock length of 24 hours or
/// more, is no span from a part with no date: `2 days starting in the
/// morning` would end at the hour it starts. The length stays a
/// duration, whole even when it has two parts, and the part bounds the
/// time of day.
#[test]
fn a_part_with_no_date_takes_no_length_of_a_day_or_more() {
    use QueryComparisonOp::{Eq, Gte};
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, length, bound, hour) in [
            ("2 days starting in the morning", "2 days", "starting in the morning", 8),
            ("3 days starting morning", "3 days", "starting morning", 8),
            ("2 weeks starting in the morning", "2 weeks", "starting in the morning", 8),
            ("2 days starting in the evening", "2 days", "starting in the evening", 16),
            ("1 month starting in the morning", "1 month", "starting in the morning", 8),
            ("24 hours starting in the morning", "24 hours", "starting in the morning", 8),
            ("30 hours starting in the morning", "30 hours", "starting in the morning", 8),
            ("48 hours starting in the morning", "48 hours", "starting in the morning", 8),
            ("1 day and 2 hours starting in the morning", "1 day and 2 hours", "starting in the morning", 8),
            ("1 day 2 hours starting in the morning", "1 day 2 hours", "starting in the morning", 8),
            (
                "25 hours and 30 minutes starting in the morning",
                "25 hours and 30 minutes",
                "starting in the morning",
                8,
            ),
        ] {
            let want = (
                vec![(length.to_owned(), Eq, None, None), (bound.to_owned(), Gte, Some(hour * 3600), None)],
                String::new(),
            );
            let got = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// An upper head or a sign before the length stays on the length, as it
/// does before a clock length starting from a day: no span from the start
/// of the part is built, and the part is a lower bound of its own.
#[test]
fn a_compared_length_from_a_part_keeps_its_comparison() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let morning = Some(local("2026-07-15T08:00"));
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, length, op, bound, start) in [
            (
                "less than 2 hours starting tomorrow morning",
                "less than 2 hours",
                Lt,
                "starting tomorrow morning",
                morning,
            ),
            ("up to 2 hours starting tomorrow morning", "up to 2 hours", Lte, "starting tomorrow morning", morning),
            ("< 2 hours starting tomorrow morning", "< 2 hours", Lt, "starting tomorrow morning", morning),
            (
                "less than 3 days starting tomorrow morning",
                "less than 3 days",
                Lt,
                "starting tomorrow morning",
                morning,
            ),
            (
                "at most 2 hours and 30 minutes starting tomorrow morning",
                "at most 2 hours and 30 minutes",
                Lte,
                "starting tomorrow morning",
                morning,
            ),
            (
                "under 2 hours starting tonight",
                "under 2 hours",
                Lt,
                "starting tonight",
                Some(local("2026-07-14T20:00")),
            ),
            (
                "less than half an hour starting tomorrow morning",
                "less than half an hour",
                Lt,
                "starting tomorrow morning",
                morning,
            ),
            (
                "at most half an hour and 30 minutes starting tomorrow morning",
                "at most half an hour and 30 minutes",
                Lte,
                "starting tomorrow morning",
                morning,
            ),
            (
                "less than one half hour starting tomorrow morning",
                "less than one half hour",
                Lt,
                "starting tomorrow morning",
                morning,
            ),
            (
                "less than 2 and a half hours starting tomorrow morning",
                "less than 2 and a half hours",
                Lt,
                "starting tomorrow morning",
                morning,
            ),
        ] {
            let want = (vec![(length.to_owned(), op, None, None), (bound.to_owned(), Gte, start, None)], String::new());
            let got = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A lower head before a length from a part of a day is on or after the
/// start of the part moved by the length, as on main: one filter over the
/// whole query, with `tomorrow morning` whole.
#[test]
fn a_lower_head_before_a_length_from_a_part_is_on_or_after_its_end() {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, start) in [
            ("more than 2 hours starting tomorrow morning", "2026-07-15T10:00"),
            ("no less than 2 hours starting tomorrow morning", "2026-07-15T10:00"),
            ("at least 2 hours starting tomorrow morning", "2026-07-15T10:00"),
            ("more than half an hour starting tomorrow morning", "2026-07-15T08:30"),
            ("more than 3 days starting tomorrow morning", "2026-07-18T08:00"),
            ("at least 2 hours starting tonight", "2026-07-14T22:00"),
        ] {
            let row = (query.to_owned(), QueryComparisonOp::Gte, Some(local(start)), None);
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Main's heads before `<length> starting <day>` do not bind the day
/// alone when a part of the day goes on from it in the same paragraph:
/// an upper head keeps its comparison on the length and `tomorrow
/// morning` stays whole. After a paragraph break the part is apart, and
/// the head binds the day.
#[test]
fn a_head_never_cuts_a_part_of_the_day_from_its_day() {
    use QueryComparisonOp::{Gte, Lt, Lte, Range};
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, want) in [
            (
                "at most 3 days starting tomorrow in the evening",
                vec![
                    ("at most 3 days", Lte, None, None),
                    ("starting tomorrow in the evening", Gte, Some(local("2026-07-15T16:00")), None),
                ],
            ),
            (
                "less than 3 days starting tomorrow evening",
                vec![
                    ("less than 3 days", Lt, None, None),
                    ("starting tomorrow evening", Gte, Some(local("2026-07-15T16:00")), None),
                ],
            ),
            (
                "less than 3 days starting tomorrow\n\nmorning",
                vec![
                    (
                        "less than 3 days starting tomorrow",
                        Range,
                        Some(local("2026-07-15T00:00")),
                        Some(local("2026-07-18T00:00")),
                    ),
                    ("morning", Range, Some(8 * 3600), Some(12 * 3600)),
                ],
            ),
        ] {
            let want =
                (want.into_iter().map(|(s, op, a, b)| (s.to_owned(), op, a, b)).collect::<Vec<_>>(), String::new());
            let got = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A meal joins no day, a holiday or a longer period takes no part of
/// the day, and no length starts from a part graded by `early` or `late`,
/// so a head before a length from that point binds the point as on main
/// and the meal or the part stays apart: `tomorrow lunch` is a day and a
/// meal, `christmas morning` a holiday and a part of a day.
#[test]
fn a_head_binds_its_day_when_the_part_after_it_does_not_join_the_day() {
    use QueryComparisonOp::{Gte, Range};
    let at = |s| Some(local(s));
    let morning = ("morning", Range, Some(8 * 3600), Some(12 * 3600));
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, want, free) in [
            (
                "at least 2 hours starting tomorrow lunch",
                vec![("at least 2 hours starting tomorrow", Gte, at("2026-07-15T02:00"), None)],
                "lunch",
            ),
            (
                "more than 2 days starting tomorrow lunch",
                vec![("more than 2 days starting tomorrow", Gte, at("2026-07-17T00:00"), None)],
                "lunch",
            ),
            (
                "more than 2 hours starting tomorrow breakfast",
                vec![("more than 2 hours starting tomorrow", Gte, at("2026-07-15T02:00"), None)],
                "breakfast",
            ),
            (
                "at least 2 hours starting tomorrow lunchtime",
                vec![
                    ("at least 2 hours starting tomorrow", Gte, at("2026-07-15T02:00"), None),
                    ("lunchtime", Range, Some(11 * 3600), Some(13 * 3600)),
                ],
                "",
            ),
            (
                "no less than 2 hours starting christmas morning",
                vec![("no less than 2 hours starting christmas", Gte, at("2026-12-25T02:00"), None), morning],
                "",
            ),
            (
                "less than 3 days starting christmas morning",
                vec![
                    ("less than 3 days starting christmas", Range, at("2026-12-25T00:00"), at("2026-12-28T00:00")),
                    morning,
                ],
                "",
            ),
            (
                "more than 2 hours starting next easter morning",
                vec![("more than 2 hours starting next easter", Gte, at("2027-03-28T02:00"), None), morning],
                "",
            ),
            (
                "more than 2 days starting next week morning",
                vec![("more than 2 days starting next week", Gte, at("2026-07-22T00:00"), None), morning],
                "",
            ),
            (
                "at least 2 hours starting tomorrow early morning",
                vec![
                    ("at least 2 hours starting tomorrow", Gte, at("2026-07-15T02:00"), None),
                    ("early morning", Range, Some(8 * 3600), Some(10 * 3600)),
                ],
                "",
            ),
            (
                "less than 3 days starting july 20 early morning",
                vec![
                    ("less than 3 days starting july 20", Range, at("2026-07-20T00:00"), at("2026-07-23T00:00")),
                    ("early morning", Range, Some(8 * 3600), Some(10 * 3600)),
                ],
                "",
            ),
            (
                "at least 2 hours starting next month evening",
                vec![
                    ("at least 2 hours starting next month", Gte, at("2026-08-01T02:00"), None),
                    ("evening", Range, Some(16 * 3600), Some(20 * 3600)),
                ],
                "",
            ),
        ] {
            let want =
                (want.into_iter().map(|(s, op, a, b)| (s.to_owned(), op, a, b)).collect::<Vec<_>>(), free.to_owned());
            let got = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A date takes a plural part of the day only after `in the`, and no part
/// after `at the`, so `tomorrow mornings` and `monday at the morning` are
/// a day and a part apart. A head before a length from that day binds the
/// day as on main: it is never left in the free text, and its bound is the
/// day's. `in the mornings` still joins its day, and the head compares the
/// length.
#[test]
fn a_head_binds_its_day_when_a_part_after_it_takes_no_date() {
    use QueryComparisonOp::{Eq, Gte, Lt, Range};
    let at = |s| Some(local(s));
    let part = |s: &'static str| (s, Eq, None, None);
    let morning = ("morning", Range, Some(8 * 3600), Some(12 * 3600));
    let monday = ("less than 3 days starting monday", Range, at("2026-07-20T00:00"), at("2026-07-23T00:00"));
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, want) in [
            (
                "less than 3 days starting tomorrow mornings",
                vec![
                    ("less than 3 days starting tomorrow", Range, at("2026-07-15T00:00"), at("2026-07-18T00:00")),
                    part("mornings"),
                ],
            ),
            (
                "more than 2 hours starting tomorrow nights",
                vec![("more than 2 hours starting tomorrow", Gte, at("2026-07-15T02:00"), None), part("nights")],
            ),
            (
                "at least 2 hours starting tomorrow in evenings",
                vec![("at least 2 hours starting tomorrow", Gte, at("2026-07-15T02:00"), None), part("in evenings")],
            ),
            ("less than 3 days starting monday at nights", vec![monday, part("nights")]),
            (
                "no more than 3 days starting next monday afternoons",
                vec![
                    ("no more than 3 days starting next monday", Range, at("2026-07-20T00:00"), at("2026-07-23T00:00")),
                    part("afternoons"),
                ],
            ),
            (
                "no more than 3 days starting july 20 mornings",
                vec![
                    ("no more than 3 days starting july 20", Range, at("2026-07-20T00:00"), at("2026-07-23T00:00")),
                    part("mornings"),
                ],
            ),
            ("less than 3 days starting monday at the morning", vec![monday, morning]),
            (
                "at least 2 hours starting tomorrow at the morning",
                vec![("at least 2 hours starting tomorrow", Gte, at("2026-07-15T02:00"), None), morning],
            ),
            (
                "less than 3 days starting tomorrow in the mornings",
                vec![
                    ("less than 3 days", Lt, None, None),
                    ("starting tomorrow in the mornings", Gte, at("2026-07-15T08:00"), None),
                ],
            ),
            (
                "less than 3 days starting tomorrow in the nights",
                vec![
                    ("less than 3 days", Lt, None, None),
                    ("starting tomorrow in the nights", Gte, at("2026-07-15T20:00"), None),
                ],
            ),
        ] {
            let want = want.into_iter().map(|(s, op, a, b)| (s.to_owned(), op, a, b)).collect::<Vec<_>>();
            let (got, free) = rows(&analyzer, query);
            let stranded =
                free.split_whitespace().any(|w| matches!(w, "no" | "less" | "more" | "than" | "least" | "most"));
            if got != want || stranded {
                failures.push(format!("{language} {query:?}:\n   got {got:?} free {free:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A head declines a length of a day or more from a day that a part of
/// the day goes on from, and the bare length does not take that day in
/// its place either, so the head is never left behind: `less than 12 days
/// starting tomorrow morning` reads as `less than 7 days starting tomorrow
/// morning` does. A lower head still binds the whole phrase.
#[test]
fn a_long_length_from_a_part_does_not_leave_its_head_behind() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let morning = Some(local("2026-07-15T08:00"));
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, want) in [
            ("less than 12 days starting tomorrow morning", vec![("less than 12 days", Lt, None)]),
            ("less than 2 weeks starting tomorrow morning", vec![("less than 2 weeks", Lt, None)]),
            ("less than 100 days starting tomorrow morning", vec![("less than 100 days", Lt, None)]),
            ("less than 7 days starting tomorrow morning", vec![("less than 7 days", Lt, None)]),
            ("at most 12 days starting tomorrow morning", vec![("at most 12 days", Lte, None)]),
            ("up to 12 days starting tomorrow morning", vec![("up to 12 days", Lte, None)]),
            ("under 12 days starting tomorrow morning", vec![("under 12 days", Lt, None)]),
            ("no more than 12 days starting tomorrow morning", vec![("no more than 12 days", Lte, None)]),
            ("< 12 days starting tomorrow morning", vec![("< 12 days", Lt, None)]),
            ("more than 12 days starting tomorrow morning", vec![]),
        ] {
            let mut want: Vec<Row> = want.into_iter().map(|(s, op, a)| (s.to_owned(), op, a, None)).collect();
            let bound = if want.is_empty() {
                (query.to_owned(), Gte, Some(local("2026-07-27T08:00")), None)
            } else {
                ("starting tomorrow morning".to_owned(), Gte, morning, None)
            };
            want.push(bound);
            let want = (want, String::new());
            let got = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
        let night = rows(&analyzer, "less than 3 days starting tomorrow night");
        let want = vec![
            ("less than 3 days".to_owned(), Lt, None, None),
            ("starting tomorrow night".to_owned(), Gte, Some(local("2026-07-15T20:00")), None),
        ];
        if night != (want.clone(), String::new()) {
            failures.push(format!("{language} night:\n   got {night:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
