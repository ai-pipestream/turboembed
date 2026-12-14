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

/// The negated filters with concrete bounds.
#[test]
fn niet_reads_as_no_and_not() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let rows = [
        ("niet meer dan 3 dagen geleden", (Gte, Some(at("2026-07-11T00:00:00")), None, true, false)),
        ("niet minder dan 3 dagen geleden", (Lt, None, Some(at("2026-07-12T00:00:00")), false, false)),
        ("niet minder dan 3 uur geleden", (Lte, None, Some(at("2026-07-13T21:00:00")), false, true)),
        ("niet meer dan 3 dagen vanaf nu", (Lt, None, Some(at("2026-07-18T00:00:00")), false, false)),
        ("niet minder dan 3 dagen vanaf nu", (Gte, Some(at("2026-07-17T00:00:00")), None, true, false)),
        ("niet meer dan 3 dagen na kerstmis", (Lt, None, Some(at("2026-12-29T00:00:00")), false, false)),
        ("niet meer dan 3 dagen voor kerstmis", (Gte, Some(at("2026-12-22T00:00:00")), None, true, false)),
        ("Niet Meer Dan 3 Dagen Geleden", (Gte, Some(at("2026-07-11T00:00:00")), None, true, false)),
        ("NIET MINDER DAN 3 DAGEN VANAF NU", (Gte, Some(at("2026-07-17T00:00:00")), None, true, false)),
    ];
    let analyzer = analyzer();
    let failures: Vec<String> = rows
        .into_iter()
        .filter_map(|(query, want)| match bounds(&analyzer, query) {
            Ok(got) if got == want => None,
            got => Some(format!("`{query}`: {got:?}, want {want:?}")),
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
