//! A cue head treats a fractional day shift and the same span written
//! in clock units the same: `under 1.5 days after christmas` and
//! `under 36 hours after christmas` are one bound on the moved
//! instant each, as `at most`, `at least` and `over` already read
//! their fractional forms whole and `less than` and `more than` read
//! both forms whole. An inclusive lower head into the past closes at
//! the moved instant for a whole-day span too (`at least 2 days
//! before friday` and `at least 48 hours before friday` close
//! together), and from a day already moved a whole-day move binds the
//! instant under every cue head, as its clock spelling does (`under
//! 2 days after 2 days ago` and `under 48 hours after 2 days ago`).
//! No form splits into a duration plus a bare day bound, and none is
//! refused while its twin reads. From a named day or today the
//! whole-day forms keep their documented day grain instead, pinned
//! head by head in `cue_whole_day_shifts.rs` against the clock
//! spellings they split from.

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

fn check(languages: &[&str], want: &[(&str, Vec<Row>, &str)]) {
    let mut failures = Vec::new();
    for (query, want_rows, free) in want {
        for language in languages {
            let got = rows(&analyzer(language), query);
            let want = (want_rows.clone(), free.to_string());
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// One whole-query bound at `at`, opening there when `op` looks
/// forward and closing there when it looks back.
fn bound<'a>(query: &'a str, op: QueryComparisonOp, at: &str, forward: bool) -> (&'a str, Vec<Row>, &'a str) {
    let row = if forward {
        (query.to_owned(), op, Some(local(at)), None, None)
    } else {
        (query.to_owned(), op, None, Some(local(at)), None)
    };
    (query, vec![row], "")
}

/// The issue rows: each cue head gives its one bound for the
/// fractional and the explicit-clock spelling alike.
#[test]
fn cue_heads_read_fractional_and_clock_shifts_the_same() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let end = "2026-12-26T12:00";
    check(
        &["en", "es"],
        &[
            bound("under 1.5 days after christmas", Lt, end, false),
            bound("under 36 hours after christmas", Lt, end, false),
            bound("below 1.5 days after christmas", Lt, end, false),
            bound("below 36 hours after christmas", Lt, end, false),
            bound("fewer than 1.5 days after christmas", Lt, end, false),
            bound("fewer than 36 hours after christmas", Lt, end, false),
            bound("at most 1.5 days after christmas", Lte, end, false),
            bound("at most 36 hours after christmas", Lte, end, false),
            bound("up to 1.5 days after christmas", Lte, end, false),
            bound("up to 36 hours after christmas", Lte, end, false),
            bound("at least 1.5 days after christmas", Gte, end, true),
            bound("at least 36 hours after christmas", Gte, end, true),
            bound("over 1.5 days after christmas", Gt, end, true),
            bound("over 36 hours after christmas", Gt, end, true),
        ],
    );
}

/// The same agreement before the day and from tomorrow, and for a
/// fractional week against its hours.
#[test]
fn the_agreement_holds_before_a_day_and_from_tomorrow() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    check(
        &["en", "es"],
        &[
            bound("under 1.5 days before christmas", Gt, "2026-12-23T12:00", true),
            bound("under 36 hours before christmas", Gt, "2026-12-23T12:00", true),
            bound("at most 1.5 days before christmas", Gte, "2026-12-23T12:00", true),
            bound("at most 36 hours before christmas", Gte, "2026-12-23T12:00", true),
            bound("under 1.5 days after tomorrow", Lt, "2026-07-16T12:00", false),
            bound("under 36 hours after tomorrow", Lt, "2026-07-16T12:00", false),
            bound("at most 1.5 days after tomorrow", Lte, "2026-07-16T12:00", false),
            bound("at most 36 hours after tomorrow", Lte, "2026-07-16T12:00", false),
            bound("under 1.5 weeks after christmas", Lt, "2027-01-04T12:00", false),
            bound("under 252 hours after christmas", Lt, "2027-01-04T12:00", false),
        ],
    );
}

/// From today the established anchors stand: a written clock length
/// counts from now and an upper head keeps the length and the day
/// bound apart there, and a strict upper head on a fraction of a day
/// from today still reads nothing.
#[test]
fn from_today_keeps_its_established_anchor() {
    use QueryComparisonOp::{Gte, Lt, Lte, Range};
    let day = |q: &'static str, start: &'static str, end: &'static str| {
        (q, vec![(q.to_owned(), Range, Some(local(start)), Some(local(end)), Some(86_400_000))], "")
    };
    check(
        &["en"],
        &[
            (
                "under 36 hours after today",
                vec![
                    ("under 36 hours".to_owned(), Lt, None, None, Some(129_600_000)),
                    ("after today".to_owned(), Gte, Some(local("2026-07-15T00:00")), None, None),
                ],
                "",
            ),
            ("under 1.5 days after today", Vec::new(), "1.5 days today"),
            bound("at most 1.5 days after today", Lte, "2026-07-15T12:00", false),
            // The whole-day split is intentional at today too: the day
            // spelling keeps its day grain whole, the written clock
            // length counts from now and stays a duration beside the
            // day bound. These pairs pin that split, not a parity.
            day("under 2 days after today", "2026-07-15T00:00", "2026-07-16T00:00"),
            (
                "under 48 hours after today",
                vec![
                    ("under 48 hours".to_owned(), Lt, None, None, Some(172_800_000)),
                    ("after today".to_owned(), Gte, Some(local("2026-07-15T00:00")), None, None),
                ],
                "",
            ),
            day("under 2 days before today", "2026-07-13T00:00", "2026-07-14T00:00"),
            (
                "under 48 hours before today",
                vec![
                    ("under 48 hours".to_owned(), Lt, None, None, Some(172_800_000)),
                    ("before today".to_owned(), Lt, None, Some(local("2026-07-14T00:00")), None),
                ],
                "",
            ),
            bound("at most 2 days after today", Lt, "2026-07-17T00:00", false),
            (
                "at most 48 hours after today",
                vec![
                    ("at most 48 hours".to_owned(), Lte, None, None, Some(172_800_000)),
                    ("after today".to_owned(), Gte, Some(local("2026-07-15T00:00")), None, None),
                ],
                "",
            ),
        ],
    );
}

/// The sibling heads keep the readings both forms already agree on,
/// whole calendar lengths keep theirs, an upper head before a clock
/// point still splits, and the from-now strict window is unchanged.
#[test]
fn neighbouring_readings_are_unchanged() {
    use QueryComparisonOp::{Gt, Gte, Lte, Range};
    let window = |q: &'static str, start: &'static str, end: &'static str| {
        (q, vec![(q.to_owned(), Range, Some(local(start)), Some(local(end)), Some(129_600_000))], "")
    };
    check(
        &["en", "es"],
        &[
            window("less than 1.5 days after christmas", "2026-12-25T00:00", "2026-12-26T12:00"),
            window("less than 36 hours after christmas", "2026-12-25T00:00", "2026-12-26T12:00"),
            bound("more than 1.5 days after christmas", Gt, "2026-12-26T12:00", true),
            bound("more than 36 hours after christmas", Gt, "2026-12-26T12:00", true),
            // Whole days keep the day window and the day bound.
            (
                "under 2 days after christmas",
                vec![(
                    "under 2 days after christmas".to_owned(),
                    Range,
                    Some(local("2026-12-26T00:00")),
                    Some(local("2026-12-27T00:00")),
                    Some(86_400_000),
                )],
                "",
            ),
            (
                "at most 3 hours after 5pm",
                vec![
                    ("at most 3 hours".to_owned(), Lte, None, None, Some(10_800_000)),
                    ("after 5pm".to_owned(), Gt, Some(61_200), None, None),
                ],
                "",
            ),
            (
                "in under 1.5 days",
                vec![(
                    "in under 1.5 days".to_owned(),
                    Range,
                    Some(local("2026-07-14T00:00")),
                    Some(local("2026-07-15T12:00")),
                    Some(129_600_000),
                )],
                "",
            ),
            bound("no less than 1.5 days after christmas", Gte, "2026-12-26T12:00", true),
            bound("no less than 36 hours after christmas", Gte, "2026-12-26T12:00", true),
        ],
    );
}

/// The Spanish cue heads agree between the spellings as the English
/// ones do.
#[test]
fn spanish_cue_heads_agree_too() {
    use QueryComparisonOp::{Gte, Lte};
    check(
        &["es"],
        &[
            bound("como máximo 1,5 días después de navidad", Lte, "2026-12-26T12:00", false),
            bound("como máximo 36 horas después de navidad", Lte, "2026-12-26T12:00", false),
            bound("como mínimo 1,5 días después de navidad", Gte, "2026-12-26T12:00", true),
            bound("como mínimo 36 horas después de navidad", Gte, "2026-12-26T12:00", true),
        ],
    );
}

/// The document grammar bounds the moved instant for both spellings.
#[test]
fn the_grammar_bounds_both_spellings() {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let annotator = turbo_grammar::TimeAnnotator::english_for_queries().with_reference(reference);
    let mentions = |q: &str| {
        let times = annotator.find(q, turbo_analysis::ViewId::SOURCE, Some(reference));
        times
            .spans
            .iter()
            .map(|(ix, _)| {
                let m = times.get(ix);
                (q[m.span.start as usize..m.span.end as usize].to_owned(), m.timex.to_owned(), m.start, m.end)
            })
            .collect::<Vec<_>>()
    };
    for q in ["under 1.5 days after christmas", "under 36 hours after christmas"] {
        assert_eq!(
            mentions(q),
            [(q.to_owned(), "2026-12-26T12:00:00".to_owned(), None, Some(local("2026-12-26T12:00")))],
            "{q:?}"
        );
    }
    for q in ["at most 1.5 days after christmas", "at most 36 hours after christmas"] {
        assert_eq!(
            mentions(q),
            [(q.to_owned(), "2026-12-26T12:00:00".to_owned(), None, Some(local("2026-12-26T12:00")))],
            "{q:?}"
        );
    }
}

/// Every English cue head in `english_heads!` gives the same single
/// bound for the fractional and the explicit-clock spelling, after
/// and before the anchor, negated heads included. The compared shape
/// covers the comparison, both bounds and the duration, so a split
/// reading that adds or drops a duration cannot pass.
#[test]
fn every_cue_head_twins_fractional_and_clock_spellings() {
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
    let analyzer = analyzer("en");
    let mut failures = Vec::new();
    for relation in ["after christmas", "before christmas"] {
        for head in HEADS {
            let days = format!("{head} 1.5 days {relation}");
            let hours = format!("{head} 36 hours {relation}");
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

/// Lower heads before a day twin whole days against their hours at the
/// moved instant, the from-now twin in clock units, and word-form
/// fractions.
#[test]
fn lower_before_from_now_and_word_fractions_twin() {
    use QueryComparisonOp::{Gte, Lt, Lte, Range};
    check(
        &["en"],
        &[
            // A lower head into the past closes at the moved instant for
            // a whole-day span too, as the day-partition twins already
            // agreed for the strict head (`over`) and now agree for the
            // inclusive one: `at least 2 days before friday` is the
            // moved day at 00:00 or earlier, exactly its 48-hour twin.
            bound("at least 2 days before friday", Lte, "2026-07-15T00:00", false),
            bound("at least 48 hours before friday", Lte, "2026-07-15T00:00", false),
            bound("at least 1.5 days before friday", Lte, "2026-07-15T12:00", false),
            bound("at least 36 hours before friday", Lte, "2026-07-15T12:00", false),
            bound("over 2 days before friday", Lt, "2026-07-15T00:00", false),
            bound("over 48 hours before friday", Lt, "2026-07-15T00:00", false),
            // The negated lower heads twin whole days against their
            // hours in both directions.
            bound("no fewer than 2 days after christmas", Gte, "2026-12-27T00:00", true),
            bound("no fewer than 48 hours after christmas", Gte, "2026-12-27T00:00", true),
            bound("no fewer than 2 days before christmas", Lte, "2026-12-23T00:00", false),
            bound("no fewer than 48 hours before christmas", Lte, "2026-12-23T00:00", false),
            bound("no less than 2 days after christmas", Gte, "2026-12-27T00:00", true),
            bound("no less than 48 hours after christmas", Gte, "2026-12-27T00:00", true),
            // From a day already moved, the landed anchor, a whole-day
            // move binds the instant under every cue head, as its clock
            // spelling does (`2 days after 2 days ago` is 2026-07-14).
            bound("under 2 days after 2 days ago", Lt, "2026-07-14T00:00", false),
            bound("under 48 hours after 2 days ago", Lt, "2026-07-14T00:00", false),
            bound("at most 2 days after 2 days ago", Lte, "2026-07-14T00:00", false),
            bound("at most 48 hours after 2 days ago", Lte, "2026-07-14T00:00", false),
            bound("no more than 2 days after 2 days ago", Lte, "2026-07-14T00:00", false),
            bound("no more than 48 hours after 2 days ago", Lte, "2026-07-14T00:00", false),
            bound("no fewer than 2 days after 2 days ago", Gte, "2026-07-14T00:00", true),
            bound("no fewer than 48 hours after 2 days ago", Gte, "2026-07-14T00:00", true),
            bound("at least 2 days before 2 days ago", Lte, "2026-07-10T00:00", false),
            bound("at least 48 hours before 2 days ago", Lte, "2026-07-10T00:00", false),
            // A named day keeps the day window a whole-day move has
            // always read under a strict upper head, while its hours
            // bound the instant beside it.
            (
                "under 2 days after christmas",
                vec![(
                    "under 2 days after christmas".to_owned(),
                    Range,
                    Some(local("2026-12-26T00:00")),
                    Some(local("2026-12-27T00:00")),
                    Some(86_400_000),
                )],
                "",
            ),
            bound("under 48 hours after christmas", Lt, "2026-12-27T00:00", false),
            bound("under 1.5 days after 2 days ago", Lt, "2026-07-13T12:00", false),
            bound("under 36 hours after 2 days ago", Lt, "2026-07-13T12:00", false),
            bound("under half a day after christmas", Lt, "2026-12-25T12:00", false),
            bound("under 12 hours after christmas", Lt, "2026-12-25T12:00", false),
            bound("under one and a half days after christmas", Lt, "2026-12-26T12:00", false),
            bound("under a quarter day after christmas", Lt, "2026-12-25T06:00", false),
            bound("under 6 hours after christmas", Lt, "2026-12-25T06:00", false),
            bound("over 1.5 days before friday", Lt, "2026-07-15T12:00", false),
            (
                "in under 36 hours",
                vec![(
                    "in under 36 hours".to_owned(),
                    Range,
                    Some(local("2026-07-14T00:00")),
                    Some(local("2026-07-15T12:00")),
                    Some(129_600_000),
                )],
                "",
            ),
        ],
    );
}

/// The document grammar never inverts a negated head.
#[test]
fn the_grammar_never_inverts_a_negated_head() {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let annotator = turbo_grammar::TimeAnnotator::english_for_queries().with_reference(reference);
    let mentions = |q: &str| {
        let times = annotator.find(q, turbo_analysis::ViewId::SOURCE, Some(reference));
        times
            .spans
            .iter()
            .map(|(ix, _)| {
                let m = times.get(ix);
                (q[m.span.start as usize..m.span.end as usize].to_owned(), m.start, m.end)
            })
            .collect::<Vec<_>>()
    };
    for (q, start, end) in [
        ("no more than 1.5 days after christmas", None, Some("2026-12-26T12:00")),
        ("no more than 36 hours after christmas", None, Some("2026-12-26T12:00")),
        ("not more than 36 hours after christmas", None, Some("2026-12-26T12:00")),
        ("no fewer than 36 hours after christmas", Some("2026-12-26T12:00"), None),
        ("no fewer than 2 days after christmas", Some("2026-12-27T00:00"), None),
    ] {
        assert_eq!(mentions(q), [(q.to_owned(), start.map(local), end.map(local))], "{q:?}");
    }
}

/// The document grammar reads a whole-day span and its clock-unit
/// spelling as the same bound through the annotator API too: an
/// inclusive lower head into the past closes at the moved instant
/// (`at least 2 days before friday`, `at least 48 hours before
/// friday`), and a whole-day move from a day already moved binds the
/// instant under a strict upper head (`under 2 days after 2 days ago`,
/// `under 48 hours after 2 days ago`).
#[test]
fn the_grammar_twins_whole_day_and_clock_spellings() {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let annotator = turbo_grammar::TimeAnnotator::english_for_queries().with_reference(reference);
    let end = |q: &str| {
        let times = annotator.find(q, turbo_analysis::ViewId::SOURCE, Some(reference));
        let mut spans = times.spans.iter();
        let (Some((ix, _)), None) = (spans.next(), spans.next()) else { panic!("{q}: {:?}", times.spans) };
        let m = times.get(ix);
        (q[m.span.start as usize..m.span.end as usize].to_owned(), m.start, m.end)
    };
    for (days, hours, at) in [
        ("at least 2 days before friday", "at least 48 hours before friday", "2026-07-15T00:00"),
        ("under 2 days after 2 days ago", "under 48 hours after 2 days ago", "2026-07-14T00:00"),
        ("no less than 2 days before christmas", "no less than 48 hours before christmas", "2026-12-23T00:00"),
    ] {
        let want = (None, Some(local(at)));
        assert_eq!((end(days).1, end(days).2), want, "{days:?}");
        assert_eq!((end(hours).1, end(hours).2), want, "{hours:?}");
    }
}
