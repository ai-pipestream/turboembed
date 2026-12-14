//! A comparator head and its negation split the time on their side of the
//! point between them: every sampled day or instant is in exactly one of
//! the two filters, and the day or instant the move lands on is in the
//! inclusive head (`no less than`, `no more than`), never in the strict
//! one (`less than`, `more than`). A strict upper head with no named point
//! (`less than 3 days ago`, `in less than 3 days`) is the window between
//! the moved day and now; before or after a named point it is the window
//! between the two that leaves the point out (docs/grammar.md, "Comparator
//! heads on a moved point").

use turbo_analysis_layers::{DAY_SECONDS, DateTime};
use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const LANGS: [&str; 2] = ["en", "es"];
const HOUR: i64 = 3_600;

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language(lang)
        .build()
        .unwrap()
}

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap_or_else(|| panic!("{s}")).local_seconds()
}

/// The one temporal filter that covers the whole query, as its bounds.
type Bounds = (QueryComparisonOp, Option<i64>, Option<i64>, bool, bool);

fn bounds(analyzer: &OnePassQueryAnalyzer, lang: &str, query: &str) -> Bounds {
    let plan = analyzer.analyze(query).unwrap();
    let [f] = plan.filters.as_slice() else { panic!("{lang} {query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{lang} {query}: {f:?}") };
    assert_eq!(f.surface, query, "{lang}: {f:?}");
    (f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.start_inclusive, t.end_inclusive)
}

fn holds(b: &Bounds, t: i64) -> bool {
    let (_, start, end, start_inclusive, end_inclusive) = *b;
    let above = start.is_none_or(|s| if start_inclusive { t >= s } else { t > s });
    let below = end.is_none_or(|e| if end_inclusive { t <= e } else { t < e });
    above && below
}

/// Noon of every day from `first` to `last`, both included.
fn days(first: &str, last: &str) -> Vec<i64> {
    let (a, b) = (at(first), at(last));
    (0..=(b - a) / DAY_SECONDS).map(|k| a + k * DAY_SECONDS + 12 * HOUR).collect()
}

/// Every quarter hour from `first` to `last`, both included.
fn quarters(first: &str, last: &str) -> Vec<i64> {
    let (a, b) = (at(first), at(last));
    (0..=(b - a) / 900).map(|k| a + k * 900).collect()
}

/// (strict head, its negation, the instant the move lands on, the side of
/// the point to sample).
fn pairs() -> Vec<(&'static str, &'static str, i64, Vec<i64>)> {
    let past = || days("2026-05-01T00:00:00", "2026-07-14T00:00:00");
    let future = || days("2026-07-14T00:00:00", "2026-09-30T00:00:00");
    let after_christmas = || days("2026-12-26T00:00:00", "2027-02-28T00:00:00");
    let before_christmas = || days("2026-11-01T00:00:00", "2026-12-24T00:00:00");
    let noon = |s: &str| at(s) + 12 * HOUR;
    vec![
        ("less than 3 days ago", "no less than 3 days ago", noon("2026-07-11T00:00:00"), past()),
        ("less than 3 days ago", "not less than 3 days ago", noon("2026-07-11T00:00:00"), past()),
        ("less than 2 weeks ago", "no less than 2 weeks ago", noon("2026-06-30T00:00:00"), past()),
        ("more than 3 days ago", "no more than 3 days ago", noon("2026-07-11T00:00:00"), past()),
        ("more than 3 days ago", "not more than 3 days ago", noon("2026-07-11T00:00:00"), past()),
        ("less than 3 days from now", "no less than 3 days from now", noon("2026-07-17T00:00:00"), future()),
        ("less than 3 days later", "no less than 3 days later", noon("2026-07-17T00:00:00"), future()),
        ("more than 3 days from now", "no more than 3 days from now", noon("2026-07-17T00:00:00"), future()),
        ("more than 3 days later", "not more than 3 days later", noon("2026-07-17T00:00:00"), future()),
        (
            "more than 3 days after christmas",
            "no more than 3 days after christmas",
            noon("2026-12-28T00:00:00"),
            after_christmas(),
        ),
        (
            "more than 3 days before christmas",
            "no more than 3 days before christmas",
            noon("2026-12-22T00:00:00"),
            before_christmas(),
        ),
        (
            "less than 3 hours ago",
            "no less than 3 hours ago",
            at("2026-07-13T21:00:00"),
            quarters("2026-07-12T00:00:00", "2026-07-14T00:00:00"),
        ),
        (
            "more than 3 hours ago",
            "no more than 3 hours ago",
            at("2026-07-13T21:00:00"),
            quarters("2026-07-12T00:00:00", "2026-07-14T00:00:00"),
        ),
        (
            "less than 3 hours from now",
            "no less than 3 hours from now",
            at("2026-07-14T03:00:00"),
            quarters("2026-07-14T00:00:00", "2026-07-15T00:00:00"),
        ),
    ]
}

/// Each pair, in each profile named, splits its side of the point, and
/// the moved day or instant is the inclusive head's.
fn check_pairs(langs: &[&str], pairs: Vec<(&'static str, &'static str, i64, Vec<i64>)>) {
    let mut failures = Vec::new();
    for &lang in langs {
        let analyzer = analyzer(lang);
        for (head, negation, moved, side) in pairs.iter().cloned() {
            let (h, n) = (bounds(&analyzer, lang, head), bounds(&analyzer, lang, negation));
            for &t in &side {
                if holds(&h, t) == holds(&n, t) {
                    let when = DateTime::from_local_seconds(t).unwrap();
                    failures.push(format!("{lang} `{head}` / `{negation}`: {when} in both or neither ({h:?} / {n:?})"));
                }
            }
            if holds(&h, moved) || !holds(&n, moved) {
                let when = DateTime::from_local_seconds(moved).unwrap();
                failures.push(format!("{lang} `{head}` / `{negation}`: the moved {when} is not the inclusive head's"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn each_head_and_its_negation_split_their_side_of_the_point() {
    check_pairs(&LANGS, pairs());
}

#[test]
fn less_than_and_no_less_than_split_the_days_beside_a_named_point() {
    let after = || days("2026-12-26T00:00:00", "2027-02-28T00:00:00");
    let before = || days("2026-11-01T00:00:00", "2026-12-24T00:00:00");
    let (dec28, dec22) = (at("2026-12-28T00:00:00") + 12 * HOUR, at("2026-12-22T00:00:00") + 12 * HOUR);
    check_pairs(
        &LANGS,
        vec![
            ("less than 3 days after christmas", "no less than 3 days after christmas", dec28, after()),
            ("less than 3 days after christmas", "not less than 3 days after christmas", dec28, after()),
            ("less than 3 days before christmas", "no less than 3 days before christmas", dec22, before()),
            ("less than 3 days before christmas", "not less than 3 days before christmas", dec22, before()),
            ("menos de 3 días después de navidad", "no menos de 3 días después de navidad", dec28, after()),
            ("menos de 3 días antes de navidad", "no menos de 3 días antes de navidad", dec22, before()),
        ],
    );
    check_pairs(
        &["nl"],
        vec![
            ("minder dan 3 dagen na 25 december", "niet minder dan 3 dagen na 25 december", dec28, after()),
            ("minder dan 3 dagen voor 25 december", "niet minder dan 3 dagen voor 25 december", dec22, before()),
        ],
    );
}

#[test]
fn a_strict_upper_head_is_the_window_between_the_moved_day_and_the_point() {
    use QueryComparisonOp::Range;
    let rows = [
        ("less than 3 days ago", "2026-07-12T00:00:00", "2026-07-15T00:00:00"),
        ("less than 2 weeks ago", "2026-07-01T00:00:00", "2026-07-15T00:00:00"),
        ("less than 3 days from now", "2026-07-14T00:00:00", "2026-07-17T00:00:00"),
        ("in less than 3 days", "2026-07-14T00:00:00", "2026-07-17T00:00:00"),
        ("less than 3 days after christmas", "2026-12-26T00:00:00", "2026-12-28T00:00:00"),
        ("less than 3 days after today", "2026-07-15T00:00:00", "2026-07-17T00:00:00"),
        ("less than 3 days after tomorrow", "2026-07-16T00:00:00", "2026-07-18T00:00:00"),
        ("less than 3 days before christmas", "2026-12-23T00:00:00", "2026-12-25T00:00:00"),
        ("less than 2 weeks before august 1", "2026-07-19T00:00:00", "2026-08-01T00:00:00"),
        ("menos de 3 días antes de navidad", "2026-12-23T00:00:00", "2026-12-25T00:00:00"),
        ("menos de 3 días después de navidad", "2026-12-26T00:00:00", "2026-12-28T00:00:00"),
        ("less than 3 days after may 20", "2027-05-21T00:00:00", "2027-05-23T00:00:00"),
        ("less than 3 days after march 31", "2027-04-01T00:00:00", "2027-04-03T00:00:00"),
        ("hace menos de 3 días", "2026-07-12T00:00:00", "2026-07-15T00:00:00"),
        ("en menos de 3 días", "2026-07-14T00:00:00", "2026-07-17T00:00:00"),
    ];
    let mut failures = Vec::new();
    for lang in LANGS {
        let analyzer = analyzer(lang);
        for (query, start, end) in rows {
            let got = bounds(&analyzer, lang, query);
            let want = (Range, Some(at(start)), Some(at(end)), true, false);
            if got != want {
                failures.push(format!("{lang} `{query}`: {got:?}, want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The window and `more than` move from the same occurrence of a day with
/// no year, so they meet at the moved day, which neither takes in.
#[test]
fn a_window_and_more_than_move_from_the_same_occurrence() {
    for lang in LANGS {
        let analyzer = analyzer(lang);
        for point in ["may 20", "march 31", "july 1", "christmas"] {
            let (_, _, window_end, ..) = bounds(&analyzer, lang, &format!("less than 3 days after {point}"));
            let (_, more_start, ..) = bounds(&analyzer, lang, &format!("more than 3 days after {point}"));
            assert_eq!(window_end.map(|e| e + DAY_SECONDS), more_start, "{lang} {point}");
        }
    }
}

/// A length with a clock part makes no day window: the comparison stays
/// on the duration and the point keeps its own bound, with no two filters
/// on one word.
#[test]
fn a_clock_length_leaves_the_point_its_own_bound() {
    use QueryComparisonOp::{Gte, Lt};
    let query = "less than 3 days and 2 hours after christmas";
    for lang in LANGS {
        let plan = analyzer(lang).analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{lang}: {f:?}") };
                (f.surface.as_str(), f.comparison, t.start_epoch_seconds)
            })
            .collect();
        let want =
            [("less than 3 days and 2 hours", Lt, None), ("after christmas", Gte, Some(at("2026-12-26T00:00:00")))];
        assert_eq!(got, want, "{lang}");
    }
}

#[test]
fn a_strict_clock_window_runs_up_to_now_or_from_now() {
    use QueryComparisonOp::Range;
    let now = at("2026-07-14T00:00:00");
    let rows = [
        ("less than 3 hours ago", (Range, Some(now - 3 * HOUR), Some(now), false, true)),
        ("hace menos de 3 horas", (Range, Some(now - 3 * HOUR), Some(now), false, true)),
        ("in less than 3 hours", (Range, Some(now), Some(now + 3 * HOUR), true, false)),
    ];
    for lang in LANGS {
        let analyzer = analyzer(lang);
        for (query, want) in rows {
            assert_eq!(bounds(&analyzer, lang, query), want, "{lang} `{query}`");
        }
    }
}
