//! `less than 2 days ago` (#4491) is the strict window between the
//! instant two days back and now, the same shape the fractional form
//! already has: (2026-07-12T00:00, 2026-07-14T00:00] at reference
//! 2026-07-14. The whole-day form once expanded both bounds by a day,
//! missing ages between one and two days and running to the end of
//! the reference day, and it was not a superset of the fractional
//! `less than 1.5 days ago` window.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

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

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, bool, bool);

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None, false, false);
            };
            (
                filter.surface.clone(),
                filter.comparison,
                t.start_epoch_seconds,
                t.end_epoch_seconds,
                t.start_inclusive,
                t.end_inclusive,
            )
        })
        .collect();
    (rows, plan.free_text)
}

fn one(analyzer: &OnePassQueryAnalyzer, query: &str) -> Row {
    let (got, free) = rows(analyzer, query);
    assert_eq!(got.len(), 1, "{query}: {got:?} free {free:?}");
    assert!(free.is_empty(), "{query}: free {free:?}");
    got.into_iter().next().unwrap()
}

fn holds(row: &Row, t: i64) -> bool {
    let (_, _, start, end, start_inclusive, end_inclusive) = *row;
    let above = start.is_none_or(|s| if start_inclusive { t >= s } else { t > s });
    let below = end.is_none_or(|e| if end_inclusive { t <= e } else { t < e });
    above && below
}

#[test]
fn the_whole_day_ago_window_matches_the_fractional_shape() {
    use QueryComparisonOp::Range;
    let cases: &[(&str, &str, &str, &str)] = &[
        ("en", "less than 2 days ago", "2026-07-12T00:00:00", "2026-07-14T00:00:00"),
        ("en", "less than 1 day ago", "2026-07-13T00:00:00", "2026-07-14T00:00:00"),
        ("en", "less than 3 days ago", "2026-07-11T00:00:00", "2026-07-14T00:00:00"),
        ("en", "less than 1 week ago", "2026-07-07T00:00:00", "2026-07-14T00:00:00"),
        ("en", "less than 2 weeks ago", "2026-06-30T00:00:00", "2026-07-14T00:00:00"),
        ("en", "fewer than 2 days ago", "2026-07-12T00:00:00", "2026-07-14T00:00:00"),
        ("en", "under 2 days ago", "2026-07-12T00:00:00", "2026-07-14T00:00:00"),
        ("es", "hace menos de 2 días", "2026-07-12T00:00:00", "2026-07-14T00:00:00"),
        ("es", "hace menos de 3 días", "2026-07-11T00:00:00", "2026-07-14T00:00:00"),
        ("nl", "minder dan 2 dagen geleden", "2026-07-12T00:00:00", "2026-07-14T00:00:00"),
        ("nl", "minder dan 3 dagen geleden", "2026-07-11T00:00:00", "2026-07-14T00:00:00"),
        // The fractional twins keep the shape they already had.
        ("en", "less than 1.5 days ago", "2026-07-12T12:00:00", "2026-07-14T00:00:00"),
        ("en", "less than 2.5 days ago", "2026-07-11T12:00:00", "2026-07-14T00:00:00"),
        ("en", "less than 0.5 days ago", "2026-07-13T12:00:00", "2026-07-14T00:00:00"),
        // Clock lengths keep theirs too.
        ("en", "less than 3 hours ago", "2026-07-13T21:00:00", "2026-07-14T00:00:00"),
        ("en", "less than 30 minutes ago", "2026-07-13T23:30:00", "2026-07-14T00:00:00"),
    ];
    let mut failures = Vec::new();
    for &(language, query, start, end) in cases {
        let want = (query.to_owned(), Range, Some(at(start)), Some(at(end)), false, true);
        let got = one(&analyzer(language), query);
        if got != want {
            failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Ages the old window missed or wrongly held, at the boundary and on
/// both sides of it.
#[test]
fn ages_one_to_two_days_are_in_and_tomorrow_is_out() {
    let analyzer = analyzer("en");
    let window = one(&analyzer, "less than 2 days ago");
    for (instant, inside) in [
        ("2026-07-14T00:00:00", true),  // now itself
        ("2026-07-13T12:00:00", true),  // half a day old
        ("2026-07-13T00:00:00", true),  // one day old
        ("2026-07-12T12:00:00", true),  // a day and a half old
        ("2026-07-12T00:00:01", true),  // just under two days old
        ("2026-07-12T00:00:00", false), // exactly two days old: the strict bound
        ("2026-07-11T23:59:59", false), // just over two days old
        ("2026-07-11T12:00:00", false), // two and a half days old
        ("2026-07-15T00:00:00", false), // tomorrow
        ("2026-07-16T12:00:00", false), // later still
    ] {
        assert_eq!(holds(&window, at(instant)), inside, "{instant} in {window:?}");
    }
}

/// A longer length always holds a window that contains the shorter
/// one's, whole and fractional forms in one sequence.
#[test]
fn longer_lengths_hold_supersets_of_shorter_ones() {
    let analyzer = analyzer("en");
    let queries = [
        "less than 0.5 days ago",
        "less than 1 day ago",
        "less than 1.5 days ago",
        "less than 2 days ago",
        "less than 2.5 days ago",
        "less than 3 days ago",
        "less than 1 week ago",
        "less than 2 weeks ago",
    ];
    let windows: Vec<Row> = queries.iter().map(|q| one(&analyzer, q)).collect();
    // Every hour from three weeks back to a day past the reference.
    let first = at("2026-06-23T00:00:00");
    let last = at("2026-07-15T00:00:00");
    let mut t = first;
    while t <= last {
        let held: Vec<bool> = windows.iter().map(|w| holds(w, t)).collect();
        assert!(
            held.windows(2).all(|pair| !pair[0] || pair[1]),
            "instant {} held non-monotonically: {held:?} for {queries:?}",
            DateTime::from_local_seconds(t).unwrap()
        );
        t += 3_600;
    }
    // The exact pair from the issue: the 2-day window holds every
    // instant the 1.5-day window holds.
    let wide = one(&analyzer, "less than 2 days ago");
    let narrow = one(&analyzer, "less than 1.5 days ago");
    let mut t = first;
    while t <= last {
        assert!(!holds(&narrow, t) || holds(&wide, t), "1.5d holds {t} but 2d does not");
        t += 900;
    }
}

/// The strict head and its negation split the past at the moved
/// instant, which is the inclusive head's alone.
#[test]
fn less_than_and_no_less_than_split_the_past_at_the_moved_instant() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (head, negation) in
            [("less than 2 days ago", "no less than 2 days ago"), ("less than 3 days ago", "not less than 3 days ago")]
        {
            let (h, n) = (one(&analyzer, head), one(&analyzer, negation));
            let mut t = at("2026-07-01T00:00:00");
            let now = at("2026-07-14T00:00:00");
            while t <= now {
                assert_ne!(
                    holds(&h, t),
                    holds(&n, t),
                    "{language} {head} / {negation}: {} in both or neither",
                    DateTime::from_local_seconds(t).unwrap()
                );
                t += 900;
            }
        }
    }
    let analyzer = analyzer("en");
    let moved = at("2026-07-12T00:00:00");
    assert!(!holds(&one(&analyzer, "less than 2 days ago"), moved));
    assert!(holds(&one(&analyzer, "no less than 2 days ago"), moved));
}

/// The one-sided sibling keeps its bound at the same moved instant.
#[test]
fn more_than_days_ago_keeps_its_bound() {
    use QueryComparisonOp::Lt;
    let analyzer = analyzer("en");
    assert_eq!(
        one(&analyzer, "more than 2 days ago"),
        ("more than 2 days ago".to_owned(), Lt, None, Some(at("2026-07-12T00:00:00")), true, false)
    );
}

/// Boundaries that must not move: a zero length reads nothing, the
/// future strict window keeps its bounds, and the bare moved day
/// stays a whole day.
#[test]
fn neighbouring_forms_keep_their_readings() {
    use QueryComparisonOp::Range;
    let analyzer = analyzer("en");
    let (got, _) = rows(&analyzer, "less than 0 days ago");
    assert!(got.is_empty(), "less than 0 days ago: {got:?}");
    assert_eq!(
        one(&analyzer, "in less than 2 days"),
        (
            "in less than 2 days".to_owned(),
            Range,
            Some(at("2026-07-14T00:00:00")),
            Some(at("2026-07-16T00:00:00")),
            true,
            false
        )
    );
    assert_eq!(
        one(&analyzer, "2 days ago"),
        ("2 days ago".to_owned(), Range, Some(at("2026-07-12T00:00:00")), Some(at("2026-07-13T00:00:00")), true, false)
    );
    assert_eq!(
        one(&analyzer, "last 2 days"),
        (
            "last 2 days".to_owned(),
            Range,
            Some(at("2026-07-12T00:00:00")),
            Some(at("2026-07-14T00:00:00")),
            true,
            false
        )
    );
}
