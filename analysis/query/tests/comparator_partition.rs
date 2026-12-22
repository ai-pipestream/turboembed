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
        ("more than 3 days from today", "no more than 3 days from today", noon("2026-07-17T00:00:00"), future()),
        (
            "more than 1 week and 0 hours from today",
            "no more than 1 week and 0 hours from today",
            noon("2026-07-21T00:00:00"),
            future(),
        ),
        (
            "más de 3 días a partir de ahora",
            "no más de 3 días a partir de ahora",
            noon("2026-07-17T00:00:00"),
            future(),
        ),
        ("más de 3 días a partir de hoy", "no más de 3 días a partir de hoy", noon("2026-07-17T00:00:00"), future()),
        (
            "menos de 3 días a partir de hoy",
            "no menos de 3 días a partir de hoy",
            noon("2026-07-17T00:00:00"),
            days("2026-07-15T00:00:00", "2026-09-30T00:00:00"),
        ),
        ("more than 0 days ago", "no more than 0 days ago", noon("2026-07-14T00:00:00"), past()),
        ("in more than 0 days", "in no more than 0 days", noon("2026-07-14T00:00:00"), future()),
        ("hace más de 0 días", "hace no más de 0 días", noon("2026-07-14T00:00:00"), past()),
        (
            "less than 1 week and 0 hours ago",
            "no less than 1 week and 0 hours ago",
            at("2026-07-07T00:00:00"),
            quarters("2026-05-01T00:00:00", "2026-07-07T00:00:00"),
        ),
        (
            "more than 1 week and 0 hours ago",
            "no more than 1 week and 0 hours ago",
            noon("2026-07-07T00:00:00"),
            past(),
        ),
        (
            "menos de 1 semana y 0 horas antes de navidad",
            "no menos de 1 semana y 0 horas antes de navidad",
            at("2026-12-18T00:00:00"),
            quarters("2026-11-01T00:00:00", "2026-12-18T00:00:00"),
        ),
        (
            "less than 3 days ago",
            "no less than 3 days ago",
            at("2026-07-11T00:00:00"),
            quarters("2026-05-01T00:00:00", "2026-07-11T00:00:00"),
        ),
        (
            "less than 3 days ago",
            "not less than 3 days ago",
            at("2026-07-11T00:00:00"),
            quarters("2026-05-01T00:00:00", "2026-07-11T00:00:00"),
        ),
        (
            "less than 2 weeks ago",
            "no less than 2 weeks ago",
            at("2026-06-30T00:00:00"),
            quarters("2026-05-01T00:00:00", "2026-06-30T00:00:00"),
        ),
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
            "less than 3 days before christmas",
            "no less than 3 days before christmas",
            at("2026-12-22T00:00:00"),
            quarters("2026-11-01T00:00:00", "2026-12-22T00:00:00"),
        ),
        (
            "less than 3 days after christmas",
            "no less than 3 days after christmas",
            noon("2026-12-28T00:00:00"),
            after_christmas(),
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
        // A strict upper head after the move word splits its side of the
        // point with its negation, as the same head before the moved
        // point does.
        ("in under 3 days", "in no under 3 days", noon("2026-07-17T00:00:00"), future()),
        ("in fewer than 3 days", "in no fewer than 3 days", noon("2026-07-17T00:00:00"), future()),
        ("in less than 3 days", "in no less than 3 days", noon("2026-07-17T00:00:00"), future()),
        (
            "hace under 3 días",
            "hace no under 3 días",
            at("2026-07-11T00:00:00"),
            quarters("2026-05-01T00:00:00", "2026-07-11T00:00:00"),
        ),
        (
            "hace fewer than 3 días",
            "hace no fewer than 3 días",
            at("2026-07-11T00:00:00"),
            quarters("2026-05-01T00:00:00", "2026-07-11T00:00:00"),
        ),
        (
            "hace menos de 3 días",
            "hace no menos de 3 días",
            at("2026-07-11T00:00:00"),
            quarters("2026-05-01T00:00:00", "2026-07-11T00:00:00"),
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
    let dec28 = at("2026-12-28T00:00:00") + 12 * HOUR;
    check_pairs(
        &LANGS,
        vec![
            ("less than 3 days after christmas", "no less than 3 days after christmas", dec28, after()),
            ("less than 3 days after christmas", "not less than 3 days after christmas", dec28, after()),
            (
                "less than 3 days before christmas",
                "no less than 3 days before christmas",
                at("2026-12-22T00:00:00"),
                quarters("2026-11-01T00:00:00", "2026-12-22T00:00:00"),
            ),
            (
                "less than 3 days before christmas",
                "not less than 3 days before christmas",
                at("2026-12-22T00:00:00"),
                quarters("2026-11-01T00:00:00", "2026-12-22T00:00:00"),
            ),
            ("menos de 3 días después de navidad", "no menos de 3 días después de navidad", dec28, after()),
            (
                "menos de 3 días antes de navidad",
                "no menos de 3 días antes de navidad",
                at("2026-12-22T00:00:00"),
                quarters("2026-11-01T00:00:00", "2026-12-22T00:00:00"),
            ),
        ],
    );
    check_pairs(
        &["nl"],
        vec![
            ("minder dan 3 dagen na 25 december", "niet minder dan 3 dagen na 25 december", dec28, after()),
            (
                "minder dan 3 dagen voor 25 december",
                "niet minder dan 3 dagen voor 25 december",
                at("2026-12-22T00:00:00"),
                quarters("2026-11-01T00:00:00", "2026-12-22T00:00:00"),
            ),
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
        ("less than 1 week and 0 hours ago", "2026-07-08T00:00:00", "2026-07-15T00:00:00"),
        ("less than 1 week and 0 hours from today", "2026-07-15T00:00:00", "2026-07-21T00:00:00"),
        ("menos de 1 semana y 0 horas antes de navidad", "2026-12-19T00:00:00", "2026-12-25T00:00:00"),
        ("in less than 3 days", "2026-07-14T00:00:00", "2026-07-17T00:00:00"),
        // A strict upper head after the move word reads the same window.
        ("in under 3 days", "2026-07-14T00:00:00", "2026-07-17T00:00:00"),
        ("in fewer than 3 days", "2026-07-14T00:00:00", "2026-07-17T00:00:00"),
        ("in under 3 hours", "2026-07-14T00:00:00", "2026-07-14T03:00:00"),
        ("hace under 3 días", "2026-07-12T00:00:00", "2026-07-15T00:00:00"),
        ("hace fewer than 3 días", "2026-07-12T00:00:00", "2026-07-15T00:00:00"),
        ("en under 3 días", "2026-07-14T00:00:00", "2026-07-17T00:00:00"),
        ("less than 3 days after christmas", "2026-12-26T00:00:00", "2026-12-28T00:00:00"),
        ("less than 3 days before christmas", "2026-12-23T00:00:00", "2026-12-25T00:00:00"),
        ("less than 3 days after today", "2026-07-15T00:00:00", "2026-07-17T00:00:00"),
        ("menos de 3 días a partir de hoy", "2026-07-15T00:00:00", "2026-07-17T00:00:00"),
        ("menos de 3 días a partir de ahora", "2026-07-14T00:00:00", "2026-07-17T00:00:00"),
        ("menos de 3 días a partir de navidad", "2026-12-26T00:00:00", "2026-12-28T00:00:00"),
        ("less than 3 days from today", "2026-07-15T00:00:00", "2026-07-17T00:00:00"),
        ("less than 3 days after tomorrow", "2026-07-16T00:00:00", "2026-07-18T00:00:00"),
        ("less than 3 days after may 20", "2027-05-21T00:00:00", "2027-05-23T00:00:00"),
        ("less than 3 days after march 31", "2027-04-01T00:00:00", "2027-04-03T00:00:00"),
        ("hace menos de 3 días", "2026-07-12T00:00:00", "2026-07-15T00:00:00"),
        ("en menos de 3 días", "2026-07-14T00:00:00", "2026-07-17T00:00:00"),
        ("menos de 3 días antes de navidad", "2026-12-23T00:00:00", "2026-12-25T00:00:00"),
        ("menos de 3 días después de navidad", "2026-12-26T00:00:00", "2026-12-28T00:00:00"),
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
    for (query, tail, tail_op, tail_start) in [
        ("less than 3 days and 2 hours after christmas", "after christmas", Gte, Some("2026-12-26T00:00:00")),
        ("less than 3 days and 2 hours before christmas", "before christmas", Lt, None),
        ("menos de 3 días y 2 horas antes de navidad", "antes de navidad", Lt, None),
    ] {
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
            let head_end = query.find(tail).unwrap();
            let head = query[..head_end].trim_end();
            let want = [(head, Lt, None), (tail, tail_op, tail_start.map(at))];
            assert_eq!(got, want, "{lang} {query}");
        }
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

/// `under`, `below`, `fewer than` and `lower than` are strict upper heads
/// as `less than` is: each reads the window `less than` reads, and with
/// `not` before it splits the days or instants on its side of the point
/// with that negation, which takes the moved one.
#[test]
fn every_strict_upper_head_reads_the_window_and_splits_with_its_negation() {
    use QueryComparisonOp::Range;
    let noon = |s: &str| at(s) + 12 * HOUR;
    let now = at("2026-07-14T00:00:00");
    let day = |s: &str| Some(at(&format!("{s}T00:00:00")));
    let window = |s: &str, e: &str| (Range, day(s), day(e), true, false);
    let future = days("2026-07-14T00:00:00", "2026-09-30T00:00:00");
    let after_today = days("2026-07-15T00:00:00", "2026-09-30T00:00:00");
    // A lower head into the past closes at the moved instant, so the
    // split with its negation is sampled in quarters up to that instant.
    let quarters_ago = quarters("2026-05-01T00:00:00", "2026-07-11T00:00:00");
    let quarters_week_ago = quarters("2026-05-01T00:00:00", "2026-06-30T00:00:00");
    let tails = [
        ("3 days ago", window("2026-07-12", "2026-07-15"), at("2026-07-11T00:00:00"), &quarters_ago),
        ("2 weeks ago", window("2026-07-01", "2026-07-15"), at("2026-06-30T00:00:00"), &quarters_week_ago),
        ("3 days from now", window("2026-07-14", "2026-07-17"), noon("2026-07-17T00:00:00"), &future),
        ("3 days later", window("2026-07-14", "2026-07-17"), noon("2026-07-17T00:00:00"), &future),
        ("3 days from today", window("2026-07-15", "2026-07-17"), noon("2026-07-17T00:00:00"), &after_today),
        ("3 days after today", window("2026-07-15", "2026-07-17"), noon("2026-07-17T00:00:00"), &after_today),
        (
            "3 days after christmas",
            window("2026-12-26", "2026-12-28"),
            noon("2026-12-28T00:00:00"),
            &days("2026-12-26T00:00:00", "2027-02-28T00:00:00"),
        ),
        (
            "3 days before christmas",
            window("2026-12-23", "2026-12-25"),
            at("2026-12-22T00:00:00"),
            &quarters("2026-11-01T00:00:00", "2026-12-22T00:00:00"),
        ),
        (
            "3 hours ago",
            (Range, Some(now - 3 * HOUR), Some(now), false, true),
            now - 3 * HOUR,
            &quarters("2026-07-12T00:00:00", "2026-07-14T00:00:00"),
        ),
        (
            "3 hours from now",
            (Range, Some(now), Some(now + 3 * HOUR), true, false),
            now + 3 * HOUR,
            &quarters("2026-07-14T00:00:00", "2026-07-15T00:00:00"),
        ),
    ];
    let mut failures = Vec::new();
    for lang in LANGS {
        let analyzer = analyzer(lang);
        for (tail, want, moved, side) in &tails {
            // `less than` and `menos de` are heads the grammar reads
            // whole, as the one-word and count heads are.
            for head in ["under", "below", "fewer than", "lower than", "less than"] {
                let (query, negation) = (format!("{head} {tail}"), format!("not {head} {tail}"));
                let (h, n) = (bounds(&analyzer, lang, &query), bounds(&analyzer, lang, &negation));
                if h != *want {
                    failures.push(format!("{lang} `{query}`: {h:?}, want {want:?}"));
                }
                if side.iter().any(|&t| holds(&h, t) == holds(&n, t)) || holds(&h, *moved) || !holds(&n, *moved) {
                    failures.push(format!("{lang} `{query}` / `{negation}`: no exact split ({h:?} / {n:?})"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn empty_strict_windows_keep_their_words_and_mask_inner_dates() {
    for lang in LANGS {
        let analyzer = analyzer(lang);
        for query in [
            "less than 0 days ago",
            "less than 0 hours ago",
            "in less than 0 days",
            "under 0 days ago",
            "hace menos de 0 días",
            "hace menos de 0 horas",
            "menos de 0 días antes de navidad",
            "less than 0 days from today",
            "under 0 days from today",
            "less than 0 days after today",
            "less than 0 days before tomorrow",
            "less than 1 day from today",
            "less than 1 day before tomorrow",
            "menos de 1 día a partir de hoy",
            "menos de 1 día antes de mañana",
            "less than 1 day before christmas",
        ] {
            let plan = analyzer.analyze(query).unwrap();
            assert!(plan.filters.is_empty(), "{lang} {query}: {:?}", plan.filters);
            assert!(
                plan.free_text.contains(if query.contains('0') { '0' } else { '1' }),
                "{lang} {query}: {:?}",
                plan.free_text
            );
        }
        let today = at("2026-07-14T12:00:00");
        let start_of_today = at("2026-07-14T00:00:00");
        assert!(holds(&bounds(&analyzer, lang, "no less than 0 days ago"), start_of_today));
        assert!(holds(&bounds(&analyzer, lang, "hace no menos de 0 días"), start_of_today));
        assert!(holds(&bounds(&analyzer, lang, "less than 1 day ago"), today));
        let tomorrow = today + DAY_SECONDS;
        assert!(holds(&bounds(&analyzer, lang, "no less than 1 day from today"), tomorrow));
        assert!(holds(&bounds(&analyzer, lang, "less than 2 days from today"), tomorrow));
    }
}
