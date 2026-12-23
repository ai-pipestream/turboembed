//! The whole-day side of the cue-head parity in
//! `cue_fractional_clock_shifts.rs`. From a named day, and into the
//! future, a whole number of days or weeks keeps the day grain under
//! every cue head: the day the move lands on belongs to the inclusive
//! heads whole and never to the strict ones (docs/grammar.md,
//! "Comparator heads on a moved point"). The same span written in
//! hours bounds the moved instant, and every head is pinned against
//! that spelling from a named day. A move into the past from now
//! (`3 days ago`) is bounded at the instant it lands on instead,
//! 00:00 of the moved day (rule B1a, issue #3964), so under every
//! head it is the filter the same span in hours is.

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

/// (strict, lower) of a head. Every head is in exactly one class.
fn class(head: &str) -> (bool, bool) {
    let classes = [
        STRICT_UPPER.contains(&head),
        STRICT_LOWER.contains(&head),
        INCLUSIVE_LOWER.contains(&head),
        INCLUSIVE_UPPER.contains(&head),
    ];
    assert_eq!(classes.iter().filter(|c| **c).count(), 1, "{head} classified");
    (classes[0] || classes[1], classes[1] || classes[2])
}

const DAY: i64 = 86_400;

/// The day a whole-day move lands on belongs to every inclusive head
/// and to no strict one, from a named day whichever way the move goes
/// and from now into the future: noon of that day is inside `at least
/// 3 days before christmas`, `at most 3 days after christmas`, `no
/// less than 3 days from now` and their kin, and outside `over`,
/// `under` and theirs. The day beyond it is the lower heads' and the
/// day nearer the point the upper heads', so a head and its negation
/// leave no day of the moved side to neither.
#[test]
fn the_moved_day_belongs_to_the_inclusive_heads_under_every_cue_head() {
    let analyzer = analyzer();
    // (words after the head, the day the move lands on, days from it away from the point)
    let moves = [
        ("3 days before christmas", "2026-12-22T00:00", -1),
        ("2 days before friday", "2026-07-15T00:00", -1),
        ("1 week before christmas", "2026-12-18T00:00", -1),
        ("3 days from now", "2026-07-17T00:00", 1),
        ("3 days after christmas", "2026-12-28T00:00", 1),
        ("2 days after tomorrow", "2026-07-17T00:00", 1),
    ];
    let mut failures = Vec::new();
    for head in HEADS {
        let (strict, lower) = class(head);
        for (tail, landed, away) in moves {
            let query = format!("{head} {tail}");
            let (r, free) = rows(&analyzer, &query);
            let [(surface, _, start, end, _)] = r.as_slice() else {
                failures.push(format!("{query}: {r:?} free {free:?}"));
                continue;
            };
            let noon = local(landed) + DAY / 2;
            // Day filters are closed at the start and open at the end.
            let holds = |t: i64| start.is_none_or(|s| t >= s) && end.is_none_or(|e| t < e);
            let got = (holds(noon), holds(noon + away * DAY), holds(noon - away * DAY));
            let want = (!strict, lower, !lower);
            if surface != &query || !free.is_empty() || got != want {
                failures.push(format!(
                    "{query}: (moved day, beyond it, nearer) {got:?}, want {want:?}: {r:?} free {free:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A whole-day move into the past from now is bounded at the instant
/// it lands on, 00:00 of the moved day, under every cue head (rule
/// B1a, issue #3964, which replaced the day bound for this move). The
/// heads that ask for at least the length end at that instant and
/// the heads that ask for at most it start there, the inclusive ones
/// holding the instant itself; a strict upper head is the window from
/// there up to and at now. So a time later on the moved day is under
/// 3 days ago and no longer at least 3 days ago, and under every head
/// the same span written in hours is the same filter.
#[test]
fn a_move_into_the_past_from_now_is_bounded_at_its_instant_under_every_cue_head() {
    use QueryComparisonOp::{Gte, Lt, Lte, Range};
    let analyzer = analyzer();
    let now = local("2026-07-14T00:00");
    // (whole days, the same span in hours, the instant the move lands on, the length in ms)
    let moves = [
        ("3 days ago", "72 hours ago", "2026-07-11T00:00", 259_200_000),
        ("2 weeks ago", "336 hours ago", "2026-06-30T00:00", 1_209_600_000),
    ];
    let mut failures = Vec::new();
    for head in HEADS {
        let (strict, lower) = class(head);
        for (days, hours, landed, length) in moves {
            let at = local(landed);
            // (comparison, start and whether it is held, end and whether it is held, length)
            let want = match (strict, lower) {
                (true, false) => (Range, Some((at, false)), Some((now, true)), Some(length)),
                (false, false) => (Gte, Some((at, true)), None, None),
                (true, true) => (Lt, None, Some((at, false)), None),
                (false, true) => (Lte, None, Some((at, true)), None),
            };
            for tail in [days, hours] {
                let query = format!("{head} {tail}");
                let plan = analyzer.analyze(&query).unwrap();
                let got: Vec<_> = plan
                    .filters
                    .iter()
                    .filter_map(|filter| {
                        let StructuredFilterPayload::Temporal(t) = &filter.payload else { return None };
                        let start = t.start_epoch_seconds.map(|s| (s, t.start_inclusive));
                        let end = t.end_epoch_seconds.map(|e| (e, t.end_inclusive));
                        Some((filter.surface.clone(), (filter.comparison, start, end, t.duration_ms)))
                    })
                    .collect();
                if got != [(query.clone(), want)] || plan.filters.len() != 1 || !plan.free_text.is_empty() {
                    failures.push(format!("{query}: got {got:?} free {:?}, want {want:?}", plan.free_text));
                }
            }
            // The rule in ages: the instant itself, and noon of the moved day.
            let (_, start, end, _) = want;
            let holds = |t: i64| {
                start.is_none_or(|(s, held)| t > s || (held && t == s))
                    && end.is_none_or(|(e, held)| t < e || (held && t == e))
            };
            if (holds(at), holds(at + DAY / 2), holds(at - 1)) != (!strict, !lower, lower) {
                failures.push(format!("{head} {days}: the wanted bound does not split the past at {landed}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// From a named day every head is pinned against the same span in
/// hours, in both relations. The hours bound the moved instant, 00:00
/// on 2026-12-27 or 2026-12-23. Whole days keep the day: a strict
/// upper head is the window of days between the point and the moved
/// day, an inclusive head runs through the moved day whole (`at most 2
/// days after christmas` ends with 2026-12-27, `at least 2 days before
/// christmas` with 2026-12-23) and a strict lower head starts past it.
/// Where the two grains name the same bound the spellings twin.
#[test]
fn every_cue_head_whole_day_reading_from_a_named_day() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    type Shape = Vec<(QueryComparisonOp, Option<i64>, Option<i64>, Option<i64>)>;
    let analyzer = analyzer();
    let shape = |q: &str| -> Shape {
        let (r, free) = rows(&analyzer, q);
        assert!(r.len() == 1 && r[0].0 == q && free.is_empty(), "{q}: {r:?} free {free:?}");
        r.iter().map(|x| (x.1, x.2, x.3, x.4)).collect()
    };
    let at = |day: u8| Some(local(&format!("2026-12-{day}T00:00")));
    let mut failures = Vec::new();
    for head in HEADS {
        let (strict, lower) = class(head);
        let after_days = shape(&format!("{head} 2 days after christmas"));
        let after_hours = shape(&format!("{head} 48 hours after christmas"));
        let before_days = shape(&format!("{head} 2 days before christmas"));
        let before_hours = shape(&format!("{head} 48 hours before christmas"));
        let want = match (strict, lower) {
            (true, false) => [
                vec![(Range, at(26), at(27), Some(86_400_000))],
                vec![(Lt, None, at(27), None)],
                vec![(Range, at(24), at(25), Some(86_400_000))],
                vec![(Gt, at(23), None, None)],
            ],
            (false, false) => [
                vec![(Lt, None, at(28), None)],
                vec![(Lte, None, at(27), None)],
                vec![(Gte, at(23), None, None)],
                vec![(Gte, at(23), None, None)],
            ],
            (true, true) => [
                vec![(Gte, at(28), None, None)],
                vec![(Gt, at(27), None, None)],
                vec![(Lt, None, at(23), None)],
                vec![(Lt, None, at(23), None)],
            ],
            (false, true) => [
                vec![(Gte, at(27), None, None)],
                vec![(Gte, at(27), None, None)],
                vec![(Lt, None, at(24), None)],
                vec![(Lte, None, at(23), None)],
            ],
        };
        let got = [after_days, after_hours, before_days, before_hours];
        if got != want {
            failures.push(format!("{head}:\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// From today every head is pinned the same way, in both relations.
/// The whole-day spelling keeps the named-day grain exactly: strict
/// upper heads keep the day window, inclusive heads run through the
/// moved day whole (`at least 2 days before today` ends with
/// 2026-07-12) and strict lower heads start past it. The hours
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
                    (_, true) => (Lt, None, Some(t13), None),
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
