//! The whole-day side of the cue-head parity in
//! `cue_fractional_clock_shifts.rs`, systematically: from a day
//! already moved every cue head twins `2 days` against `48 hours`
//! at the moved instant in both relations, and from a named day or
//! today every head is pinned against the clock spelling it twins
//! or splits from by the documented day grain.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Option<i64>);

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms)
        })
        .collect();
    (rows, plan.free_text)
}

const HEADS: &[&str] = &[
    "over",
    "above",
    "exceeding",
    "under",
    "below",
    "max",
    "maximum",
    "minimum",
    "at least",
    "at most",
    "up to",
    "no less",
    "no more",
    "fewer than",
    "greater than",
    "higher than",
    "lower than",
    "no over",
    "not over",
    "no above",
    "not above",
    "no exceeding",
    "not exceeding",
    "no under",
    "not under",
    "no below",
    "not below",
    "max of",
    "maximum of",
    "minimum of",
    "no more than",
    "not more than",
    "no less than",
    "not less than",
    "no fewer than",
    "not fewer than",
    "no greater than",
    "no higher than",
    "no lower than",
    "not greater than",
    "not higher than",
    "not lower than",
    "a max of",
    "a maximum of",
    "a minimum of",
];

const STRICT_UPPER: &[&str] = &["under", "below", "fewer than", "lower than"];
const STRICT_LOWER: &[&str] = &["over", "above", "exceeding", "greater than", "higher than"];
const INCLUSIVE_LOWER: &[&str] = &[
    "minimum",
    "at least",
    "no less",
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
const INCLUSIVE_UPPER: &[&str] = &[
    "max",
    "maximum",
    "at most",
    "up to",
    "no more",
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

/// Every cue head twins a whole-day span against its hours from a
/// day already moved, in both relations: the landed anchor binds the
/// moved instant under all 45 heads, as the fractional table binds
/// it from a named day. The compared shape is the same one the
/// fractional table uses, duration included.
#[test]
fn every_cue_head_twins_whole_days_from_a_landed_day() {
    let analyzer = analyzer();
    let mut failures = Vec::new();
    for relation in ["after 2 days ago", "before 2 days ago"] {
        for head in HEADS {
            let days = format!("{head} 2 days {relation}");
            let hours = format!("{head} 48 hours {relation}");
            let (d, d_free) = rows(&analyzer, &days);
            let (h, h_free) = rows(&analyzer, &hours);
            let shape = |r: &Vec<Row>| r.iter().map(|x| (x.1, x.2, x.3, x.4)).collect::<Vec<_>>();
            if shape(&d) != shape(&h)
                || d.len() != 1
                || d[0].0 != days
                || h[0].0 != hours
                || !d_free.is_empty()
                || !h_free.is_empty()
            {
                failures.push(format!("{head} {relation}: days {d:?} free {d_free:?}, hours {h:?} free {h_free:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// From a named day the whole-day parity is the documented split,
/// pinned here for every head in both relations rather than sampled.
/// The inclusive lower heads close at the moved instant in both
/// spellings. Before the day every other head twins too, except the
/// strict upper heads, whose day spelling keeps the moved day
/// window whole. After the day the inclusive upper heads run
/// through the moved day whole and the strict lower heads start
/// the day after it, where their hours bound the instant itself.
/// Christmas moves two days to 2026-12-27 or 2026-12-23 at 00:00.
#[test]
fn every_cue_head_whole_day_reading_from_a_named_day() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    type Shape = Vec<(QueryComparisonOp, Option<i64>, Option<i64>, Option<i64>)>;
    let analyzer = analyzer();
    let shape = |q: &str, want_surface: &str| -> Shape {
        let (r, free) = rows(&analyzer, q);
        assert!(r.len() == 1 && r[0].0 == want_surface && free.is_empty(), "{q}: {r:?} free {free:?}");
        r.iter().map(|x| (x.1, x.2, x.3, x.4)).collect()
    };
    let (d23, d24, d25, d26, d27, d28) = (
        local("2026-12-23T00:00"),
        local("2026-12-24T00:00"),
        local("2026-12-25T00:00"),
        local("2026-12-26T00:00"),
        local("2026-12-27T00:00"),
        local("2026-12-28T00:00"),
    );
    let mut failures = Vec::new();
    for head in HEADS {
        let classes = [
            STRICT_UPPER.contains(head),
            STRICT_LOWER.contains(head),
            INCLUSIVE_LOWER.contains(head),
            INCLUSIVE_UPPER.contains(head),
        ];
        assert_eq!(classes.iter().filter(|c| **c).count(), 1, "{head} classified");
        let (ad, ah) = (format!("{head} 2 days after christmas"), format!("{head} 48 hours after christmas"));
        let (bd, bh) = (format!("{head} 2 days before christmas"), format!("{head} 48 hours before christmas"));
        let (ads, ahs, bds, bhs) = (shape(&ad, &ad), shape(&ah, &ah), shape(&bd, &bd), shape(&bh, &bh));
        let mut want = |ok: bool, what: &str| {
            if !ok {
                failures.push(format!("{head} {what}"))
            }
        };
        if STRICT_UPPER.contains(head) {
            want(
                ads == vec![(Range, Some(d26), Some(d27), Some(86_400_000))]
                    && ahs == vec![(Lt, None, Some(d27), None)],
                "after strict upper split",
            );
            want(
                bds == vec![(Range, Some(d24), Some(d25), Some(86_400_000))]
                    && bhs == vec![(Gt, Some(d23), None, None)],
                "before strict upper split",
            );
        } else {
            want(bds == bhs, "before twin");
            if INCLUSIVE_UPPER.contains(head) {
                want(
                    ads == vec![(Lt, None, Some(d28), None)] && ahs == vec![(Lte, None, Some(d27), None)],
                    "after inclusive upper split",
                );
            } else if STRICT_LOWER.contains(head) {
                want(
                    ads == vec![(Gte, Some(d28), None, None)] && ahs == vec![(Gt, Some(d27), None, None)],
                    "after strict lower split",
                );
            } else {
                want(ads == ahs, "after twin");
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// From today every head is pinned the same way, in both relations.
/// The whole-day spelling keeps the named-day grain exactly: strict
/// upper heads keep the day window, after today inclusive upper
/// heads run through the moved day and strict lower heads start the
/// day after it, and the rest bound the moved instant. The hours
/// spelling splits in two established ways: `WHOLE_HOURS` heads keep
/// the single bound at the moved instant they have from a named
/// day, and every other head keeps the length as a duration beside
/// the bare day bound, as `under` and `at most` already pinned in
/// `cue_fractional_clock_shifts.rs`. Today is 2026-07-14, so two
/// days move to 2026-07-16 or 2026-07-12 at 00:00.
#[test]
fn every_cue_head_whole_day_reading_from_today() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    const WHOLE_HOURS: &[&str] = &[
        "over",
        "above",
        "exceeding",
        "minimum",
        "at least",
        "no less",
        "no under",
        "not under",
        "no below",
        "not below",
        "minimum of",
        "no more than",
        "not more than",
        "no less than",
        "not less than",
        "a minimum of",
    ];
    // WHOLE_HOURS plus its complement partition HEADS.
    assert_eq!(WHOLE_HOURS.len(), 16);
    for (i, head) in WHOLE_HOURS.iter().enumerate() {
        assert!(HEADS.contains(head) && !WHOLE_HOURS[..i].contains(head), "{head} whole-hours partition");
    }
    let analyzer = analyzer();
    let (t12, t13, t14, t15, t16, t17) = (
        local("2026-07-12T00:00"),
        local("2026-07-13T00:00"),
        local("2026-07-14T00:00"),
        local("2026-07-15T00:00"),
        local("2026-07-16T00:00"),
        local("2026-07-17T00:00"),
    );
    let mut failures = Vec::new();
    let mut check = |query: &str, want: Vec<Row>| {
        let got = rows(&analyzer, query);
        if got != (want, String::new()) {
            failures.push(format!("{query:?}: got {got:?}"));
        }
    };
    for head in HEADS {
        let classes = [
            STRICT_UPPER.contains(head),
            STRICT_LOWER.contains(head),
            INCLUSIVE_LOWER.contains(head),
            INCLUSIVE_UPPER.contains(head),
        ];
        assert_eq!(classes.iter().filter(|c| **c).count(), 1, "{head} classified");
        let (su, sl, il) = (STRICT_UPPER.contains(head), STRICT_LOWER.contains(head), INCLUSIVE_LOWER.contains(head));
        for after in [true, false] {
            let relation = if after { "after today" } else { "before today" };
            let days = format!("{head} 2 days {relation}");
            let hours = format!("{head} 48 hours {relation}");
            let day_row = if su {
                let (s, e) = if after { (t15, t16) } else { (t13, t14) };
                (Range, Some(s), Some(e), Some(86_400_000))
            } else if after {
                match (sl, il) {
                    (true, _) => (Gte, Some(t17), None, None),
                    (_, true) => (Gte, Some(t16), None, None),
                    _ => (Lt, None, Some(t17), None),
                }
            } else {
                match (sl, il) {
                    (true, _) => (Lt, None, Some(t12), None),
                    (_, true) => (Lte, None, Some(t12), None),
                    _ => (Gte, Some(t12), None, None),
                }
            };
            check(&days, vec![(days.clone(), day_row.0, day_row.1, day_row.2, day_row.3)]);
            if WHOLE_HOURS.contains(head) {
                let at = if after { t16 } else { t12 };
                let hour_row = match (after, sl, il, su) {
                    (true, true, _, _) => (Gt, Some(at), None, None),
                    (true, _, true, _) => (Gte, Some(at), None, None),
                    (true, _, _, true) => (Lt, None, Some(at), None),
                    (true, ..) => (Lte, None, Some(at), None),
                    (false, true, _, _) => (Lt, None, Some(at), None),
                    (false, _, true, _) => (Lte, None, Some(at), None),
                    (false, _, _, true) => (Gt, Some(at), None, None),
                    (false, ..) => (Gte, Some(at), None, None),
                };
                check(&hours, vec![(hours.clone(), hour_row.0, hour_row.1, hour_row.2, hour_row.3)]);
            } else {
                let natural = match (su, sl, il) {
                    (true, ..) => Lt,
                    (_, true, _) => Gt,
                    (_, _, true) => Gte,
                    _ => Lte,
                };
                let bare = if after {
                    ("after today".to_owned(), Gte, Some(t15), None, None)
                } else {
                    ("before today".to_owned(), Lt, None, Some(t14), None)
                };
                check(&hours, vec![(format!("{head} 48 hours"), natural, None, None, Some(172_800_000)), bare]);
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
