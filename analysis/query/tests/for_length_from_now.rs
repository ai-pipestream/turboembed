//! `N <length> starting now` runs from the reference instant for that
//! length: `now` is an instant, so the length starts there. Both default
//! profiles read it as one range over the whole query. A length in
//! working days has no reading from an instant and is refused, so the
//! words read on their own.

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

/// Each query is one range filter with the surface and bounds given and
/// the free text given per profile.
fn check(want: &[(&str, &str, &str, &str, &str, &str)]) {
    let mut failures = Vec::new();
    for &(query, surface, start, end, en_free, es_free) in want {
        let row = (surface.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)));
        for (language, free) in [("en", en_free), ("es", es_free)] {
            let want = (vec![row.clone()], free.to_owned());
            let got = rows(&analyzer(language), query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_clock_length_starting_now_runs_from_the_reference_instant() {
    let whole = |q: &'static str, end: &'static str| (q, q, "2026-07-14T00:00", end, "", "");
    check(&[
        whole("2 hours starting now", "2026-07-14T02:00"),
        whole("2 Hours Starting Now", "2026-07-14T02:00"),
        whole("2 hours beginning now", "2026-07-14T02:00"),
        whole("2 hours starting from now", "2026-07-14T02:00"),
        whole("30 minutes starting now", "2026-07-14T00:30"),
        whole("for 2 hours from now", "2026-07-14T02:00"),
    ]);
}

#[test]
fn a_day_length_starting_now_runs_from_the_reference_instant() {
    check(&[
        ("3 days starting now", "3 days starting now", "2026-07-14T00:00", "2026-07-17T00:00", "", ""),
        ("2 weeks starting now", "2 weeks starting now", "2026-07-14T00:00", "2026-07-28T00:00", "", ""),
    ]);
}

/// A `for` before `starting` is not part of the rule, as with `for 2
/// hours starting tomorrow`: the English profile drops it as a filler
/// word and the Spanish profile keeps it as free text.
#[test]
fn a_leading_for_reads_as_it_does_before_a_day() {
    check(&[
        ("for 2 hours starting now", "2 hours starting now", "2026-07-14T00:00", "2026-07-14T02:00", "", "for"),
        ("for 30 minutes starting now", "30 minutes starting now", "2026-07-14T00:00", "2026-07-14T00:30", "", "for"),
    ]);
}

/// No two filters of these share a word, whatever the separator.
#[test]
fn no_two_filters_share_a_word() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "for 2 hours starting now",
            "for 2 hours\nstarting now",
            "for 2 hours, starting now",
            "3 business days starting now",
            "2 hours starting right now",
            "durante 2 horas a partir de ahora",
        ] {
            let plan = analyzer.analyze(query).unwrap();
            for (i, a) in plan.filters.iter().enumerate() {
                for b in &plan.filters[i + 1..] {
                    let (a, b) = (a.span.range(), b.span.range());
                    assert!(a.end <= b.start || b.end <= a.start, "{language} {query:?}: {:?}", plan.filters);
                }
            }
        }
    }
}

/// A comparison head binds a length starting `now` as it binds any span:
/// an upper head is the span itself and a lower head is on or after its
/// end, as `at least 2 hours from now` is. A sign is no such head, so it
/// stays on the length and leaves `starting now` as a separate lower
/// bound.
#[test]
fn a_comparison_head_before_a_length_starting_now_binds_the_span() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let now = local("2026-07-14T00:00");
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, op, start, end) in [
            ("less than 2 hours starting now", Range, now, Some("2026-07-14T02:00")),
            ("more than 2 hours starting now", Gte, local("2026-07-14T02:00"), None),
            ("at least 2 hours from now", Gte, local("2026-07-14T02:00"), None),
            ("at most 2 hours and 30 minutes starting now", Range, now, Some("2026-07-14T02:30")),
            ("less than 3 days starting now", Range, now, Some("2026-07-17T00:00")),
        ] {
            let want = vec![(query.to_owned(), op, Some(start), end.map(local))];
            assert_eq!(rows(&analyzer, query), (want, String::new()), "{language} {query:?}");
        }
        let want = vec![("< 2 hours".to_owned(), Lt, None, None), ("starting now".to_owned(), Gte, Some(now), None)];
        assert_eq!(rows(&analyzer, "< 2 hours starting now"), (want, String::new()), "{language}");
    }
}

/// A working-day length has no reading from the instant `now`, so the
/// query splits: the length on its own plus `starting now` as a lower
/// bound.
#[test]
fn a_working_day_length_starting_now_splits_from_starting_now() {
    use QueryComparisonOp::{Eq, Gte};
    let now = local("2026-07-14T00:00");
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        let want =
            vec![("3 business days".to_owned(), Eq, None, None), ("starting now".to_owned(), Gte, Some(now), None)];
        assert_eq!(rows(&analyzer, "3 business days starting now"), (want, String::new()), "{language}");
    }
}

/// A sub-second length has no span from `now`.
#[test]
fn a_sub_second_length_starting_now_builds_no_range() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in ["0.5 seconds starting now", "1.5 seconds starting now"] {
            let (got, _) = rows(&analyzer, query);
            assert!(got.iter().all(|(_, op, _, _)| *op != QueryComparisonOp::Range), "{language} {query:?}: {got:?}",);
        }
    }
}

/// A leading `for` before a sub-second length from `now` opens a window,
/// and bounds are whole seconds (#3971): the window has no end inside a
/// second, so it reads no filter and the length stays free text, and no
/// point is moved in its place. The bare length moves now to the second
/// it lands in.
#[test]
fn a_leading_for_before_a_sub_second_length_from_now_reads_no_window() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        let (got, free) = rows(&analyzer, "for 0.5 seconds from now");
        assert_eq!(got, vec![], "{language}");
        assert!(free.contains("0.5 seconds"), "{language}: free {free:?}");
        let second = (Some(local("2026-07-14T00:00:00")), Some(local("2026-07-14T00:00:01")));
        let want = vec![("0.5 seconds from now".to_owned(), QueryComparisonOp::Range, second.0, second.1)];
        assert_eq!(rows(&analyzer, "0.5 seconds from now").0, want, "{language}");
    }
}
