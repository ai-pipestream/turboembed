//! A cue head treats a fractional day shift and the same span written
//! in clock units the same: `under 1.5 days after christmas` and
//! `under 36 hours after christmas` are one bound on the moved
//! instant each, as `at most`, `at least` and `over` already read
//! their fractional forms whole and `less than` and `more than` read
//! both forms whole. No form splits into a duration plus a bare day
//! bound, and none is refused while its twin reads.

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
    use QueryComparisonOp::{Gte, Lt, Lte};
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
/// and before the anchor, negated heads included.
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
            let shape = |r: &Vec<Row>| r.iter().map(|x| (x.1, x.2, x.3)).collect::<Vec<_>>();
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

/// Lower heads before a day twin whole days against their hours, the
/// from-now twin in clock units, and word-form fractions.
#[test]
fn lower_before_from_now_and_word_fractions_twin() {
    use QueryComparisonOp::{Lt, Lte, Range};
    check(
        &["en"],
        &[
            // A whole-day length bounds the moved day whole, as the
            // day partition pins state, where its hours bound the
            // instant: different granularities, outside the
            // fractional parity above. The fractional twin below it
            // (1.5 days / 36 hours before friday) does agree.
            bound("at least 2 days before friday", Lt, "2026-07-16T00:00", false),
            bound("at least 48 hours before friday", Lte, "2026-07-15T00:00", false),
            bound("at least 1.5 days before friday", Lte, "2026-07-15T12:00", false),
            bound("at least 36 hours before friday", Lte, "2026-07-15T12:00", false),
            bound("over 2 days before friday", Lt, "2026-07-15T00:00", false),
            bound("over 48 hours before friday", Lt, "2026-07-15T00:00", false),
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
    for q in [
        "no more than 1.5 days after christmas",
        "no more than 36 hours after christmas",
        "not more than 36 hours after christmas",
        "no fewer than 36 hours after christmas",
    ] {
        let want_end = if q.contains("fewer") {
            (Some(local("2026-12-26T12:00")), None)
        } else {
            (None, Some(local("2026-12-26T12:00")))
        };
        assert_eq!(mentions(q), [(q.to_owned(), want_end.0, want_end.1)], "{q:?}");
    }
}
