//! Dutch `niet` before a comparator head negates it as English `no` and
//! `not` do (docs/grammar.md, "Comparator heads on a moved point"): the
//! filter takes `niet` into its surface, and each head and its negation
//! split the time on their side of the point, the moved day or instant
//! going to the inclusive `niet meer dan` / `niet minder dan`, never to
//! `meer dan` / `minder dan`. Reference date 2026-07-14, `nl` profile.

use turbo_analysis_layers::{DAY_SECONDS, DateTime};
use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const HOUR: i64 = 3_600;

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("nl")
        .build()
        .unwrap()
}

fn english() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("en")
        .build()
        .unwrap()
}

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap_or_else(|| panic!("{s}")).local_seconds()
}

type Bounds = (QueryComparisonOp, Option<i64>, Option<i64>, bool, bool);

/// The one temporal filter of `query`, which must cover the whole query.
fn bounds(analyzer: &OnePassQueryAnalyzer, query: &str) -> Result<Bounds, String> {
    let plan = analyzer.analyze(query).unwrap();
    let [f] = plan.filters.as_slice() else { return Err(format!("`{query}`: {:?}", plan.filters)) };
    let StructuredFilterPayload::Temporal(t) = &f.payload else { return Err(format!("`{query}`: {f:?}")) };
    if f.surface != query {
        return Err(format!("`{query}`: surface `{}`", f.surface));
    }
    Ok((f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.start_inclusive, t.end_inclusive))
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

#[test]
fn each_dutch_head_and_its_niet_negation_split_their_side_of_the_point() {
    let past = || days("2026-05-01T00:00:00", "2026-07-14T00:00:00");
    let future = || days("2026-07-14T00:00:00", "2026-09-30T00:00:00");
    let after_christmas = || days("2026-12-26T00:00:00", "2027-02-28T00:00:00");
    let before_christmas = || days("2026-11-01T00:00:00", "2026-12-24T00:00:00");
    let noon = |s: &str| at(s) + 12 * HOUR;
    let pairs = [
        ("meer dan 3 dagen geleden", "niet meer dan 3 dagen geleden", noon("2026-07-11T00:00:00"), past()),
        ("minder dan 3 dagen geleden", "niet minder dan 3 dagen geleden", noon("2026-07-11T00:00:00"), past()),
        ("meer dan 2 weken geleden", "niet meer dan 2 weken geleden", noon("2026-06-30T00:00:00"), past()),
        ("meer dan 3 dagen vanaf nu", "niet meer dan 3 dagen vanaf nu", noon("2026-07-17T00:00:00"), future()),
        ("minder dan 3 dagen vanaf nu", "niet minder dan 3 dagen vanaf nu", noon("2026-07-17T00:00:00"), future()),
        (
            "meer dan 3 dagen na kerstmis",
            "niet meer dan 3 dagen na kerstmis",
            noon("2026-12-28T00:00:00"),
            after_christmas(),
        ),
        (
            "minder dan 3 dagen na kerstmis",
            "niet minder dan 3 dagen na kerstmis",
            noon("2026-12-28T00:00:00"),
            after_christmas(),
        ),
        (
            "meer dan 3 dagen voor kerstmis",
            "niet meer dan 3 dagen voor kerstmis",
            noon("2026-12-22T00:00:00"),
            before_christmas(),
        ),
        (
            "minder dan 3 dagen voor kerstmis",
            "niet minder dan 3 dagen voor kerstmis",
            noon("2026-12-22T00:00:00"),
            before_christmas(),
        ),
        (
            "minder dan 3 uur geleden",
            "niet minder dan 3 uur geleden",
            at("2026-07-13T21:00:00"),
            quarters("2026-07-12T00:00:00", "2026-07-14T00:00:00"),
        ),
        (
            "meer dan 3 uur geleden",
            "niet meer dan 3 uur geleden",
            at("2026-07-13T21:00:00"),
            quarters("2026-07-12T00:00:00", "2026-07-14T00:00:00"),
        ),
    ];
    let analyzer = analyzer();
    let mut failures = Vec::new();
    for (head, negation, moved, side) in pairs {
        let (h, n) = match (bounds(&analyzer, head), bounds(&analyzer, negation)) {
            (Ok(h), Ok(n)) => (h, n),
            (h, n) => {
                failures.extend([h.err(), n.err()].into_iter().flatten());
                continue;
            }
        };
        let shared = side.iter().filter(|&&t| holds(&h, t) == holds(&n, t)).count();
        if shared > 0 {
            failures.push(format!("`{head}` / `{negation}`: {shared} samples in both or neither ({h:?} / {n:?})"));
        }
        if holds(&h, moved) || !holds(&n, moved) {
            let when = DateTime::from_local_seconds(moved).unwrap();
            failures.push(format!("`{head}` / `{negation}`: the moved {when} is not the inclusive head's"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The negated Dutch filters with concrete bounds, each the same filter
/// its English twin gives in the `en` profile.
#[test]
fn niet_reads_as_no_and_not() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let lower = |s: &str, op| (op, Some(at(s)), None, true, false);
    let upper = |s: &str, op| (op, None, Some(at(s)), true, op == Lte);
    let rows = [
        ("niet meer dan 3 dagen geleden", "not more than 3 days ago", lower("2026-07-11T00:00:00", Gte)),
        ("niet minder dan 3 dagen geleden", "no less than 3 days ago", upper("2026-07-12T00:00:00", Lt)),
        ("niet minder dan 3 uur geleden", "no less than 3 hours ago", upper("2026-07-13T21:00:00", Lte)),
        ("niet meer dan 3 dagen vanaf nu", "no more than 3 days from now", upper("2026-07-18T00:00:00", Lt)),
        ("niet minder dan 3 dagen vanaf nu", "no less than 3 days from now", lower("2026-07-17T00:00:00", Gte)),
        ("niet meer dan 3 dagen na kerstmis", "no more than 3 days after christmas", upper("2026-12-29T00:00:00", Lt)),
        (
            "niet meer dan 3 dagen voor kerstmis",
            "no more than 3 days before christmas",
            lower("2026-12-22T00:00:00", Gte),
        ),
        ("Niet Meer Dan 3 Dagen Geleden", "Not More Than 3 Days Ago", lower("2026-07-11T00:00:00", Gte)),
        ("NIET MINDER DAN 3 DAGEN VANAF NU", "NO LESS THAN 3 DAYS FROM NOW", lower("2026-07-17T00:00:00", Gte)),
    ];
    let (dutch, english) = (analyzer(), english());
    let mut failures = Vec::new();
    for (query, twin, want) in rows {
        let (got, twin_got) = (bounds(&dutch, query), bounds(&english, twin));
        if got != Ok(want) || twin_got != Ok(want) {
            failures.push(format!("`{query}`: {got:?}, `{twin}`: {twin_got:?}, want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn inclusive_distance_words_keep_their_direction_and_span() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let dutch = analyzer();
    let mut failures = Vec::new();
    for (head, minimum) in [
        ("ten minste", true),
        ("minstens", true),
        ("minimaal", true),
        ("ten hoogste", false),
        ("hoogstens", false),
        ("hooguit", false),
        ("MAXIMAAL", false),
    ] {
        let op = if minimum { Gte } else { Lte };
        let bare = format!("{head} 3 uur");
        let plan = dutch.analyze(&bare).unwrap();
        if !matches!(plan.filters.as_slice(), [f] if f.comparison == op && f.surface == bare
            && matches!(&f.payload, StructuredFilterPayload::Temporal(t) if t.duration_ms == Some(10_800_000)))
            || !plan.free_text.is_empty()
        {
            failures.push(format!("{bare}: {:?}", plan.filters));
        }
        for (tail, instant, past) in [
            ("3 uur na vandaag", "2026-07-14T03:00", false),
            ("3 uur vanaf vandaag", "2026-07-14T03:00", false),
            ("3 uur geleden", "2026-07-13T21:00", true),
            ("0 uur geleden", "2026-07-14T00:00", true),
            ("0 uur vanaf nu", "2026-07-14T00:00", false),
            ("1,5 dag na vandaag", "2026-07-15T12:00", false),
            ("1,5 dag voor vandaag", "2026-07-12T12:00", true),
        ] {
            let query = format!("{head} {tail}");
            // As for `at most 3 hours from today`, retain the lower
            // bound on the day as well as the upper limit on the length.
            if !minimum && tail.starts_with("3 uur ") && !past {
                let plan = dutch.analyze(&query).unwrap();
                let [length, day] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
                assert_eq!((&length.surface, length.comparison), (&bare, Lte));
                assert_eq!((day.surface.as_str(), day.comparison), (tail.strip_prefix("3 uur ").unwrap(), Gte));
                let StructuredFilterPayload::Temporal(t) = &day.payload else { panic!("{query}") };
                let date = if tail.ends_with("na vandaag") { "2026-07-15T00:00" } else { "2026-07-14T00:00" };
                assert_eq!(t.start_epoch_seconds, Some(at(date)));
                assert!(plan.free_text.is_empty(), "{query}");
                continue;
            }
            let want = if minimum != past {
                (Gte, Some(at(instant)), None, true, false)
            } else {
                (Lte, None, Some(at(instant)), true, true)
            };
            let got = bounds(&dutch, &query);
            if got != Ok(want) {
                failures.push(format!("{query}: {got:?}, want {want:?}"));
            }
        }
        let query = format!("{head} 3 dagen geleden");
        let want = if minimum {
            (Lt, None, Some(at("2026-07-12T00:00")), true, false)
        } else {
            (Gte, Some(at("2026-07-11T00:00")), None, true, false)
        };
        if bounds(&dutch, &query) != Ok(want) {
            failures.push(query);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_limit_in_another_paragraph_cannot_change_the_move() {
    let dutch = analyzer();
    for head in ["ten minste", "hooguit"] {
        for tail in ["3 uur na vandaag", "3 dagen geleden", "3 uur"] {
            let query = format!("{head}\n\n{tail}");
            let plan = dutch.analyze(&query).unwrap();
            let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
            assert_eq!(f.surface, tail);
            assert_eq!(f.comparison, dutch.analyze(tail).unwrap().filters[0].comparison);
        }
    }
}

#[test]
fn niet_does_not_negate_english_or_spanish_bounds() {
    use QueryComparisonOp::{Gte, Lt};
    let profile = |lang| {
        OnePassQueryAnalyzer::builder()
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .with_default_language(lang)
            .build()
            .unwrap()
    };
    let (en, es, nl) = (profile("en"), profile("es"), profile("nl"));
    let cases = [
        (&en, "en", "niet before 3pm", Lt, "before 3pm", "niet"),
        (&en, "en", "niet after tomorrow", Gte, "after tomorrow", "niet"),
        (&en, "en", "niet more than 3 days ago", Lt, "more than 3 days ago", "niet"),
        (&es, "es", "niet antes de mañana", Lt, "antes de mañana", "niet"),
        (&es, "es", "niet antes de las 3pm", Lt, "antes de las 3pm", "niet"),
        // In the `nl` profile `niet` is a stopword, so it drops from free text;
        // the English bound still keeps its unnegated op and surface.
        (&nl, "nl", "niet before 3pm", Lt, "before 3pm", ""),
    ];
    for (analyzer, lang, query, want_op, want_surface, want_free) in cases {
        let plan = analyzer.analyze(query).unwrap();
        assert_eq!(plan.free_text, want_free, "{lang} `{query}`");
        let [f] = plan.filters.as_slice() else { panic!("{lang} `{query}`: {:?}", plan.filters) };
        assert_eq!((f.comparison, f.surface.as_str()), (want_op, want_surface), "{lang} `{query}`");
    }
}
