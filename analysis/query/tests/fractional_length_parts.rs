//! A fraction of a day or a week moves a day only when the whole length
//! has a fixed number of hours. A sum of weeks, days and fractions of
//! them moves exactly (`1 week and 1.5 days ago` is 204 hours back from
//! today's 00:00), while a fraction beside a month, a year or another
//! part with no fixed length moves nothing, as `1.5 months` does on main
//! (`half_before_unit_lengths`). A fraction that would read only part of
//! its phrase reads nothing either: the comparison head before it (`less
//! than`, `menos de`, `minder dan`), or the length joined to it by `and`,
//! `y` or `en`, would be left in free text. So these queries keep every
//! word in free text and carry no date filter, in every profile.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const PROFILES: [&str; 5] = ["en", "es", "nl", "it", "pt"];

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

/// Each query is one filter over the whole query, with the comparison
/// and bounds given, in each of `profiles`.
fn check(profiles: &[&str], want: &[(&str, QueryComparisonOp, &str, &str)]) {
    let mut failures = Vec::new();
    for &language in profiles {
        let analyzer = analyzer(language);
        for &(query, op, start, end) in want {
            let row = (query.to_owned(), op, Some(local(start)), Some(local(end)));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// No filter of each query is bounded on a calendar day: the query reads
/// no date at all, or only the clock time `medio día` (noon) names.
fn no_date(queries: &[&str]) {
    let first_day_ends = local("1970-01-02T00:00");
    let mut failures = Vec::new();
    for language in PROFILES {
        let analyzer = analyzer(language);
        for &query in queries {
            let got = rows(&analyzer, query);
            let dated = got
                .0
                .iter()
                .any(|(_, _, start, end)| [start, end].into_iter().flatten().any(|&bound| bound >= first_day_ends));
            if dated {
                failures.push(format!("{language} {query:?}: got {got:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Each query has no filter at all, in every profile.
fn no_filter(queries: &[&str]) {
    let mut failures = Vec::new();
    for language in PROFILES {
        let analyzer = analyzer(language);
        for &query in queries {
            let got = rows(&analyzer, query);
            if !got.0.is_empty() {
                failures.push(format!("{language} {query:?}: got {got:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_sum_of_weeks_and_days_moves_by_its_exact_hours() {
    use QueryComparisonOp::Range;
    check(
        &PROFILES,
        &[
            ("1 week and 1.5 days ago", Range, "2026-07-05T12:00", "2026-07-05T13:00"),
            ("a week and half a day ago", Range, "2026-07-06T12:00", "2026-07-06T13:00"),
            ("1 week and 1.5 days after today", Range, "2026-07-22T12:00", "2026-07-22T13:00"),
            ("next 1 week and 1.5 days", Range, "2026-07-15T00:00", "2026-07-23T12:00"),
            ("una semana y 1,5 días después de hoy", Range, "2026-07-22T12:00", "2026-07-22T13:00"),
        ],
    );
    check(&["nl"], &[("een week en 1,5 dag geleden", Range, "2026-07-05T12:00", "2026-07-05T13:00")]);
}

#[test]
fn a_fraction_beside_a_month_moves_nothing() {
    no_filter(&[
        "1 month and 1.5 days from now",
        "next 1 month and 1.5 days",
        "at least 1 month and 1.5 days after today",
        "no less than 1 month and 1.5 days after today",
        "less than 2 months and half a day before today",
    ]);
}

#[test]
fn a_fraction_that_would_leave_its_head_in_free_text_reads_nothing() {
    no_filter(&[
        "less than 1.5 days before today",
        "menos de 1,5 días antes de hoy",
        "menos de hace 1,5 días",
        "minder dan 1,5 dag voor vandaag",
    ]);
}

/// Dutch now consumes these heads with the whole move (see
/// `dutch_negated_heads`). Other profiles must still not read a date.
#[test]
fn dutch_limits_without_a_dutch_grammar_do_not_strand_a_date() {
    for query in [
        "minstens 1,5 dag na vandaag",
        "hoogstens 1,5 dag voor vandaag",
        "maximaal 1,5 dag na vandaag",
        "minimaal 1,5 dag na vandaag",
        "ten minste 1,5 dag na vandaag",
        "ten hoogste 1,5 dag na vandaag",
        "hooguit 1,5 dag na vandaag",
    ] {
        for language in ["en", "es", "it", "pt"] {
            let got = rows(&analyzer(language), query);
            assert!(got.0.is_empty(), "{language} {query}: {got:?}");
        }
    }
}

#[test]
fn a_fraction_joined_to_another_length_reads_nothing() {
    no_filter(&["a day and a half week ago", "2 days and 1.5 days after today"]);
    // `2 hours` reads as a length or a quantity, as on main.
    no_date(&["2 hours and 1.5 days ago"]);
    // `medio día` alone is noon, so the second one may still read as a
    // clock time, but no part of the sum moves a day.
    no_date(&[
        "dentro de medio día y medio día",
        "próximos medio día y medio día",
        "al menos hace medio día y medio día",
        "hace medio día y medio día",
    ]);
}

/// cursor's rows on #4005: a fraction of a month bounds nothing, and the
/// Dutch profile no longer reads `1.25` as the clock time 01:25.
#[test]
fn a_fraction_of_a_month_after_a_day_bounds_nothing() {
    no_filter(&[
        "under 1.25 months after christmas",
        "fewer than 1.25 months before monday",
        "under 1.25 months from july 20",
        "under a month and a half after 2026-07-01",
        "fewer than a month and a half before 2026-07-01",
    ]);
}

/// A fraction keeps its reading when what follows it is not a length
/// (`y` before a verb, `en` before a place, `and` before a new phrase),
/// and when the word before it only looks like the end of a head (the
/// name `Dan` is not the Dutch `minder dan`).
#[test]
fn a_fraction_before_other_words_still_moves() {
    use QueryComparisonOp::Range;
    let (start, end) = (Some(local("2026-07-12T12:00")), Some(local("2026-07-12T13:00")));
    let mut failures = Vec::new();
    for language in PROFILES {
        let analyzer = analyzer(language);
        for (query, surface) in [
            ("hace 1,5 días y llegó tarde", "hace 1,5 días"),
            ("hace 1,5 días en Madrid", "hace 1,5 días"),
            ("1.5 days ago and 3 hours later", "1.5 days ago"),
            ("I saw Dan 1.5 days ago", "1.5 days ago"),
        ] {
            let got = rows(&analyzer, query);
            if !got.0.contains(&(surface.to_owned(), Range, start, end)) {
                failures.push(format!("{language} {query:?}: got {got:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

type Bounds = (Option<i64>, Option<i64>);

/// Each query where `surface` does not read as a range with `bounds`,
/// in any of `profiles`.
fn missing(profiles: &[&str], want: &[(&str, &str, Bounds)]) -> Vec<String> {
    let mut failures = Vec::new();
    for &language in profiles {
        let analyzer = analyzer(language);
        for &(query, surface, (start, end)) in want {
            let got = rows(&analyzer, query);
            if !got.0.contains(&(surface.to_owned(), QueryComparisonOp::Range, start, end)) {
                failures.push(format!("{language} {query:?}: got {got:?}"));
            }
        }
    }
    failures
}

/// grok's rows on #4005: after another time phrase (`tomorrow and`,
/// `mañana y`, `morgen en`) a joining word lists two phrases, and the
/// fraction after it moves as it does alone. After a length, a count or
/// no time at all it may start a sum, which reads nothing.
#[test]
fn a_fraction_listed_after_another_time_phrase_still_moves() {
    let after_today = (Some(local("2026-07-15T12:00")), Some(local("2026-07-15T13:00")));
    let ago = (Some(local("2026-07-12T12:00")), Some(local("2026-07-12T13:00")));
    let mut failures = missing(
        &PROFILES,
        &[
            ("tomorrow and 1.5 days after today", "1.5 days after today", after_today),
            ("tomorrow AND 1.5 days after today", "1.5 days after today", after_today),
            ("Monday and 1.5 days ago", "1.5 days ago", ago),
            ("2 days ago and 1.5 days ago", "1.5 days ago", ago),
            ("mañana y 1,5 días después de hoy", "1,5 días después de hoy", after_today),
        ],
    );
    failures.extend(missing(&["nl"], &[("morgen en 1,5 dag na vandaag", "1,5 dag na vandaag", after_today)]));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    no_filter(&["2 and 1.5 days ago", "two and 1.5 days ago", "and 1.5 days ago"]);
    // The window reads, and the length it ends in starts a sum.
    for language in PROFILES {
        let analyzer = analyzer(language);
        for (query, window) in
            [("next 2 days and 1.5 weeks ago", "next 2 days"), ("in 2 days and 1.5 days ago", "in 2 days")]
        {
            let got = rows(&analyzer, query);
            assert!(got.0.len() == 1 && got.0[0].0 == window, "{language} {query:?}: got {got:?}");
        }
    }
}

/// muse's rows on #4007: a fraction of a day names an hour, not a day,
/// so it bounds no day range. The range declines and each phrase reads
/// on its own, as with `36 hours after today` in its place; before, the
/// range took the whole query and read nothing. A move by whole days
/// still bounds the range.
#[test]
fn a_fraction_of_a_day_bounds_no_day_range() {
    let after_today = (Some(local("2026-07-15T12:00")), Some(local("2026-07-15T13:00")));
    let monday = (Some(local("2026-07-20T00:00")), Some(local("2026-07-21T00:00")));
    let friday = (Some(local("2026-07-17T00:00")), Some(local("2026-07-18T00:00")));
    let mut failures = missing(
        &PROFILES,
        &[
            ("between Monday and 1.5 days after today", "Monday", monday),
            ("between Monday and 1.5 days after today", "1.5 days after today", after_today),
            ("from Monday to 1.5 days after today", "1.5 days after today", after_today),
            ("Monday - 1.5 days after today", "Monday", monday),
            ("Monday - 1.5 days after today", "1.5 days after today", after_today),
            ("between 1.5 days after today and Friday", "1.5 days after today", after_today),
            ("between 1.5 days after today and Friday", "Friday", friday),
        ],
    );
    failures.extend(missing(
        &["es"],
        &[
            ("entre el lunes y 1,5 días después de hoy", "lunes", monday),
            ("entre el lunes y 1,5 días después de hoy", "1,5 días después de hoy", after_today),
            ("del lunes a 1,5 días después de hoy", "1,5 días después de hoy", after_today),
        ],
    ));
    failures.extend(missing(
        &["nl"],
        &[
            ("tussen maandag en 1,5 dag na vandaag", "maandag", monday),
            ("tussen maandag en 1,5 dag na vandaag", "1,5 dag na vandaag", after_today),
            ("van maandag tot 1,5 dag na vandaag", "maandag", monday),
        ],
    ));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    use QueryComparisonOp::Range;
    check(&PROFILES, &[("between Monday and 2 days after today", Range, "2026-07-13T00:00", "2026-07-17T00:00")]);
    check(&["es"], &[("entre el lunes y 2 días después de hoy", Range, "2026-07-13T00:00", "2026-07-17T00:00")]);
    check(&["nl"], &[("tussen maandag en 2 dagen na vandaag", Range, "2026-07-13T00:00", "2026-07-17T00:00")]);
}

/// muse's rows on #4005: a strict upper head (`under`, `below`, `fewer
/// than`) on a fraction of a day or a week reads the window `less than`
/// reads from now, and nothing from a named day, which has no fraction to
/// stop at. It never reads an open bound with all the time before it.
#[test]
fn a_strict_upper_head_on_a_day_fraction_reads_a_window_or_nothing() {
    use QueryComparisonOp::Range;
    check(
        &["en"],
        &[
            ("in under 1.5 days", Range, "2026-07-14T00:00", "2026-07-15T12:00"),
            ("under 1.5 days from now", Range, "2026-07-14T00:00", "2026-07-15T12:00"),
            ("under 1.5 days ago", Range, "2026-07-12T12:00", "2026-07-14T00:00"),
            ("in under 2.5 weeks", Range, "2026-07-14T00:00", "2026-07-31T12:00"),
            ("in under half a day", Range, "2026-07-14T00:00", "2026-07-14T12:00"),
            ("under 2 days after today", Range, "2026-07-15T00:00", "2026-07-16T00:00"),
        ],
    );
    let en = analyzer("en");
    for query in [
        "under 1.5 days after today",
        "below 1.5 days after today",
        "fewer than 1.5 days after today",
        "lower than 1.5 days after today",
        "under 1.5 days before today",
        "under 2.5 weeks after today",
    ] {
        let got = rows(&en, query);
        assert!(got.0.is_empty(), "{query:?}: got {got:?}");
    }
}
