//! A comparison head before a two-part length in one unit scopes over
//! the whole sum: `less than 2 days and 3 days starting tomorrow
//! morning` is one Lt over the 5-day length plus the `starting`
//! bound, as `less than 5 days starting tomorrow morning` already
//! reads, with no stray Eq fragment for the second part. Two parts in
//! one unit with no head stay the two lengths they say.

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

/// Surface, comparison, bounds and duration of each temporal filter.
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

const DAY_MS: i64 = 86_400_000;

fn length(surface: &str, op: QueryComparisonOp, days: i64) -> Row {
    (surface.to_owned(), op, None, None, Some(days * DAY_MS))
}

fn bound(surface: &str, start: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Gte, Some(local(start)), None, None)
}

fn span(surface: &str, op: QueryComparisonOp, start: &str, end: Option<&str>, days: Option<i64>) -> Row {
    (surface.to_owned(), op, Some(local(start)), end.map(local), days.map(|d| d * DAY_MS))
}

/// The issue row: one Lt over the summed 5-day length plus the bound,
/// exactly the shape of the single-length twin, in both profiles.
#[test]
fn the_issue_row_is_one_lt_over_the_sum_plus_the_bound() {
    use QueryComparisonOp::Lt;
    check(
        &["en", "es"],
        &[
            (
                "less than 2 days and 3 days starting tomorrow morning",
                vec![
                    length("less than 2 days and 3 days", Lt, 5),
                    bound("starting tomorrow morning", "2026-07-15T08:00"),
                ],
                "",
            ),
            (
                "less than 5 days starting tomorrow morning",
                vec![length("less than 5 days", Lt, 5), bound("starting tomorrow morning", "2026-07-15T08:00")],
                "",
            ),
            ("less than 2 days and 3 days", vec![length("less than 2 days and 3 days", Lt, 5)], ""),
            ("less than 1 day and 3 days", vec![length("less than 1 day and 3 days", Lt, 4)], ""),
            // From a day, the headed length is the compared moved-day
            // range the single 5-day twin already reads.
            (
                "less than 2 days and 3 days from tomorrow",
                vec![span(
                    "less than 2 days and 3 days from tomorrow",
                    QueryComparisonOp::Range,
                    "2026-07-16T00:00",
                    Some("2026-07-20T00:00"),
                    Some(4),
                )],
                "",
            ),
            (
                "less than 5 days from tomorrow",
                vec![span(
                    "less than 5 days from tomorrow",
                    QueryComparisonOp::Range,
                    "2026-07-16T00:00",
                    Some("2026-07-20T00:00"),
                    Some(4),
                )],
                "",
            ),
            (
                "less than 2 months and 3 months after today",
                vec![(
                    "less than 2 months and 3 months after today".to_owned(),
                    QueryComparisonOp::Range,
                    Some(local("2026-07-15T00:00")),
                    Some(local("2026-12-14T00:00")),
                    Some(13_132_800_000),
                )],
                "",
            ),
        ],
    );
}

/// Every comparison head scopes over the sum, word heads and the sign
/// alike, each as it scopes over the single 5-day length.
#[test]
fn every_head_scopes_over_the_summed_length() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let sum = |head: &'static str, op: QueryComparisonOp| {
        (
            match head {
                "more than" => "more than 2 days and 3 days starting tomorrow morning",
                "at most" => "at most 2 days and 3 days starting tomorrow morning",
                "at least" => "at least 2 days and 3 days starting tomorrow morning",
                "under" => "under 2 days and 3 days starting tomorrow morning",
                "over" => "over 2 days and 3 days starting tomorrow morning",
                "<" => "< 2 days and 3 days starting tomorrow morning",
                _ => unreachable!(),
            },
            op,
            head,
        )
    };
    let mut want: Vec<(&str, Vec<Row>, &str)> = Vec::new();
    for (query, op, head) in [sum("at most", Lte), sum("under", Lt), sum("<", Lt)] {
        let surface: &'static str = match head {
            "at most" => "at most 2 days and 3 days",
            "under" => "under 2 days and 3 days",
            _ => "< 2 days and 3 days",
        };
        want.push((query, vec![length(surface, op, 5), bound("starting tomorrow morning", "2026-07-15T08:00")], ""));
    }
    // The lower heads bind the starting span itself, as they do for the
    // single length: on or after the end of the 5 days from the morning.
    for (query, ..) in [sum("more than", Gt), sum("at least", Gte), sum("over", Gt)] {
        let row = (query.to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-20T08:00")), None, None);
        want.push((query, vec![row], ""));
    }
    let want: Vec<(&str, Vec<Row>, &str)> = want.iter().map(|(q, r, f)| (*q, r.clone(), *f)).collect();
    check(&["en", "es"], &want);
}

/// Where the headed single length reads as one span, the headed sum
/// reads as the same span: from a whole day and from `now`.
#[test]
fn a_headed_sum_reads_as_the_headed_single_length_span() {
    use QueryComparisonOp::Range;
    check(
        &["en", "es"],
        &[
            (
                "less than 2 days and 3 days starting tomorrow",
                vec![span(
                    "less than 2 days and 3 days starting tomorrow",
                    Range,
                    "2026-07-15T00:00",
                    Some("2026-07-20T00:00"),
                    Some(5),
                )],
                "",
            ),
            (
                "less than 5 days starting tomorrow",
                vec![span(
                    "less than 5 days starting tomorrow",
                    Range,
                    "2026-07-15T00:00",
                    Some("2026-07-20T00:00"),
                    Some(5),
                )],
                "",
            ),
            (
                "less than 2 days and 3 days starting now",
                vec![span(
                    "less than 2 days and 3 days starting now",
                    Range,
                    "2026-07-14T00:00",
                    Some("2026-07-19T00:00"),
                    Some(5),
                )],
                "",
            ),
            (
                "less than 2 days and 3 days starting july 20",
                vec![span(
                    "less than 2 days and 3 days starting july 20",
                    Range,
                    "2026-07-20T00:00",
                    Some("2026-07-25T00:00"),
                    Some(5),
                )],
                "",
            ),
        ],
    );
}

/// Mixed-unit sums already read whole under a head and keep doing so,
/// and a three-part sum whose last two parts share a unit sums whole.
#[test]
fn mixed_and_three_part_sums_read_whole() {
    use QueryComparisonOp::Lt;
    check(
        &["en", "es"],
        &[
            (
                "less than 2 days and 3 hours starting tomorrow morning",
                vec![
                    ("less than 2 days and 3 hours".to_owned(), Lt, None, None, Some(2 * DAY_MS + 3 * 3_600_000)),
                    bound("starting tomorrow morning", "2026-07-15T08:00"),
                ],
                "",
            ),
            (
                "less than 1 week and 2 days and 3 days starting tomorrow morning",
                vec![
                    length("less than 1 week and 2 days and 3 days", Lt, 12),
                    bound("starting tomorrow morning", "2026-07-15T08:00"),
                ],
                "",
            ),
        ],
    );
}

/// With no head, two parts in one unit stay two lengths: the sum rule
/// must not turn a bare list into one length.
#[test]
fn a_bare_same_unit_pair_stays_two_lengths() {
    use QueryComparisonOp::Eq;
    check(
        &["en"],
        &[(
            "2 days and 3 days starting tomorrow morning",
            vec![
                ("2 days".to_owned(), Eq, None, None, Some(2 * DAY_MS)),
                ("3 days".to_owned(), Eq, None, None, Some(3 * DAY_MS)),
                bound("starting tomorrow morning", "2026-07-15T08:00"),
            ],
            "",
        )],
    );
}

/// The Spanish and Dutch heads scope over the sum as the English ones
/// do, each in the shape of its single-length twin.
#[test]
fn spanish_and_dutch_heads_scope_over_the_sum() {
    use QueryComparisonOp::{Lt, Range};
    check(
        &["es"],
        &[
            ("menos de 2 días y 3 días", vec![length("menos de 2 días y 3 días", Lt, 5)], ""),
            (
                "menos de 2 días y 3 días a partir de mañana por la mañana",
                vec![
                    span(
                        "menos de 2 días y 3 días a partir de mañana",
                        Range,
                        "2026-07-16T00:00",
                        Some("2026-07-20T00:00"),
                        Some(4),
                    ),
                    ("por la mañana".to_owned(), Range, Some(28_800), Some(43_200), Some(14_400_000)),
                ],
                "",
            ),
            (
                "menos de 5 días a partir de mañana por la mañana",
                vec![
                    span(
                        "menos de 5 días a partir de mañana",
                        Range,
                        "2026-07-16T00:00",
                        Some("2026-07-20T00:00"),
                        Some(4),
                    ),
                    ("por la mañana".to_owned(), Range, Some(28_800), Some(43_200), Some(14_400_000)),
                ],
                "",
            ),
        ],
    );
    check(
        &["nl"],
        &[
            ("minder dan 2 dagen en 3 dagen", vec![length("minder dan 2 dagen en 3 dagen", Lt, 5)], ""),
            (
                "minder dan 2 dagen en 3 dagen vanaf morgen",
                vec![span(
                    "minder dan 2 dagen en 3 dagen vanaf morgen",
                    Range,
                    "2026-07-16T00:00",
                    Some("2026-07-20T00:00"),
                    Some(4),
                )],
                "",
            ),
            (
                "minder dan 5 dagen vanaf morgen",
                vec![span(
                    "minder dan 5 dagen vanaf morgen",
                    Range,
                    "2026-07-16T00:00",
                    Some("2026-07-20T00:00"),
                    Some(4),
                )],
                "",
            ),
        ],
    );
}

/// The Dutch inclusive heads (`minstens`, `hoogstens`, `ten minste`,
/// `ten hoogste`, `maximaal`, `minimaal`) stand outside the closed set
/// that licenses the sum, so the parts stay two lengths. The head
/// compares the first, as it does on main since issue #4350 gave these
/// heads a comparison, and the second stands alone.
#[test]
fn dutch_inclusive_heads_stay_two_lengths() {
    use QueryComparisonOp::{Eq, Gte, Lte};
    let heads = [
        ("minstens", Gte),
        ("hoogstens", Lte),
        ("ten minste", Gte),
        ("ten hoogste", Lte),
        ("maximaal", Lte),
        ("minimaal", Gte),
    ];
    for (head, op) in heads {
        let query = format!("{head} 2 dagen en 3 dagen");
        assert_eq!(
            rows(&analyzer("nl"), &query),
            (vec![length(&format!("{head} 2 dagen"), op, 2), length("3 dagen", Eq, 3)], String::new()),
            "{query:?}",
        );
    }
    // Round 3: the same Dutch heads before English lengths license no
    // sum in the English profile either; the plan keeps the head on
    // the first length alone, as on main.
    for (head, op) in heads {
        let query = format!("{head} 2 days and 3 days");
        assert_eq!(
            rows(&analyzer("en"), &query),
            (vec![length(&format!("{head} 2 days"), op, 2), length("3 days", Eq, 3)], String::new()),
            "{query:?}",
        );
    }
    let query = "hooguit 2 days and 3 days";
    assert_eq!(
        rows(&analyzer("en"), query),
        (vec![length("hooguit 2 days", Lte, 2), length("3 days", Eq, 3)], String::new()),
        "{query:?}",
    );
}

/// A `within` head is a range head, not a comparison: it keeps binding
/// only the first part, as `compared_length` has always kept it apart
/// and as `dentro de` and `binnen` already read (issue #4689 tracks the
/// within sum on its own).
#[test]
fn within_heads_stay_split_in_every_language() {
    use QueryComparisonOp::{Eq, Range};
    check(
        &["en"],
        &[
            (
                "within 2 days and 3 days",
                vec![
                    span("within 2 days", Range, "2026-07-14T00:00", Some("2026-07-16T00:00"), Some(2)),
                    length("3 days", Eq, 3),
                ],
                "",
            ),
            (
                "within next 2 days and 3 days",
                vec![
                    span("within next 2 days", Range, "2026-07-14T00:00", Some("2026-07-16T00:00"), Some(2)),
                    length("3 days", Eq, 3),
                ],
                "",
            ),
            (
                "within the next 2 days and 3 days",
                vec![
                    span("within the next 2 days", Range, "2026-07-14T00:00", Some("2026-07-16T00:00"), Some(2)),
                    length("3 days", Eq, 3),
                ],
                "",
            ),
        ],
    );
    check(
        &["es"],
        &[(
            "dentro de 2 días y 3 días",
            vec![
                span("dentro de 2 días", Range, "2026-07-14T00:00", Some("2026-07-16T00:00"), Some(2)),
                length("3 días", Eq, 3),
            ],
            "",
        )],
    );
    check(
        &["nl"],
        &[(
            "binnen 2 dagen en 3 dagen",
            vec![
                span("binnen 2 dagen", Range, "2026-07-14T00:00", Some("2026-07-16T00:00"), Some(2)),
                length("3 dagen", Eq, 3),
            ],
            "",
        )],
    );
}

/// Days and nights count in the same unit but are different unit words,
/// so they never sum together. Nights and nights still do.
#[test]
fn days_and_nights_never_sum() {
    use QueryComparisonOp::{Eq, Lt};
    check(
        &["en"],
        &[
            ("less than 2 days and 3 nights", vec![length("less than 2 days", Lt, 2), length("3 nights", Eq, 3)], ""),
            ("less than 2 nights and 3 nights", vec![length("less than 2 nights and 3 nights", Lt, 5)], ""),
            ("less than 1 night and 3 nights", vec![length("less than 1 night and 3 nights", Lt, 4)], ""),
        ],
    );
    check(
        &["es"],
        &[("menos de 2 días y 3 noches", vec![length("menos de 2 días", Lt, 2), length("3 noches", Eq, 3)], "")],
    );
    check(
        &["nl"],
        &[(
            "minder dan 2 dagen en 3 nachten",
            vec![length("minder dan 2 dagen", Lt, 2), length("3 nachten", Eq, 3)],
            "",
        )],
    );
}

/// A head in another paragraph does not join the length, so it cannot
/// license the sum: the parts stay two equalities and the head stays
/// free text.
#[test]
fn a_head_in_another_paragraph_does_not_sum() {
    use QueryComparisonOp::Eq;
    check(
        &["en"],
        &[
            ("less than\n\n2 days and 3 days", vec![length("2 days", Eq, 2), length("3 days", Eq, 3)], "less than"),
            ("less\n\nthan 2 days and 3 days", vec![length("2 days", Eq, 2), length("3 days", Eq, 3)], "less than"),
        ],
    );
    // The Spanish profile leaves the English join in free text too.
    check(
        &["es"],
        &[
            ("less than\n\n2 days and 3 days", vec![length("2 days", Eq, 2), length("3 days", Eq, 3)], "less than and"),
            ("less\n\nthan 2 days and 3 days", vec![length("2 days", Eq, 2), length("3 days", Eq, 3)], "less than and"),
        ],
    );
}

/// The document grammar sums the same-unit parts under the head and
/// keeps them apart without one.
#[test]
fn the_grammar_sums_under_a_head_only() {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let annotator = turbo_grammar::TimeAnnotator::english_for_queries().with_reference(reference);
    let mentions = |q: &str| {
        let times = annotator.find(q, turbo_analysis::ViewId::SOURCE, Some(reference));
        times
            .spans
            .iter()
            .map(|(ix, _)| {
                let m = times.get(ix);
                (q[m.span.start as usize..m.span.end as usize].to_owned(), m.timex.to_owned(), m.duration_ms)
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        mentions("less than 2 days and 3 days"),
        [("less than 2 days and 3 days".to_owned(), "P5D".to_owned(), Some(5 * DAY_MS))],
    );
    assert_eq!(
        mentions("2 days and 3 days"),
        [
            ("2 days".to_owned(), "P2D".to_owned(), Some(2 * DAY_MS)),
            ("3 days".to_owned(), "P3D".to_owned(), Some(3 * DAY_MS)),
        ],
    );
}

/// A head of another language, an unmapped head of the grammar's own
/// language, and a head in another paragraph give the grammar no
/// comparison to state on a sum, so each stays two lengths. Dutch
/// `langer dan` and `korter dan` sum like `meer dan` and `minder dan`
/// through the same builders; a paragraph break, a different unit
/// word, or a grammar of another language keeps the parts apart.
/// `rather than` and the Dutch heads in an English grammar license
/// nothing either (see `summed_length_heads.rs` for the query rows).
/// (Intentional pin change: the Dutch rows once stayed split.)
#[test]
fn scoped_heads_sum_and_unscoped_heads_stay_apart() {
    use QueryComparisonOp::{Gt, Lt};
    use turbo_grammar::TimeAnnotator;
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let two = |annotator: TimeAnnotator, q: &str, first: &str, second: &str| {
        let annotator = annotator.with_reference(reference);
        let times = annotator.find(q, turbo_analysis::ViewId::SOURCE, Some(reference));
        let found: Vec<_> = times
            .spans
            .iter()
            .map(|(ix, _)| {
                let m = times.get(ix);
                (q[m.span.start as usize..m.span.end as usize].to_owned(), m.timex.to_owned())
            })
            .collect();
        assert_eq!(found, [(first.to_owned(), "P2D".to_owned()), (second.to_owned(), "P3D".to_owned())], "{q:?}");
    };
    two(TimeAnnotator::english_for_queries(), "minder dan 2 days and 3 days", "2 days", "3 days");
    two(TimeAnnotator::english_for_queries(), "menos de 2 days and 3 days", "2 days", "3 days");
    two(TimeAnnotator::english_for_queries(), "less than\n\n2 days and 3 days", "2 days", "3 days");
    two(TimeAnnotator::english_for_queries(), "rather than 2 days and 3 days", "2 days", "3 days");
    two(TimeAnnotator::english_for_queries(), "langer dan 2 days and 3 days", "2 days", "3 days");
    two(TimeAnnotator::spanish_for_queries(), "como mucho 2 días y 3 días", "2 días", "3 días");
    two(TimeAnnotator::dutch_for_queries(), "minstens 2 dagen en 3 dagen", "minstens 2 dagen", "3 dagen");
    two(TimeAnnotator::dutch_for_queries(), "langer dan\n\n2 dagen en 3 dagen", "2 dagen", "3 dagen");
    two(TimeAnnotator::dutch_for_queries(), "langer dan 2 dagen en 3 nachten", "langer dan 2 dagen", "3 nachten");
    // Round 3: a Dutch inclusive head is a head of another language in
    // the English grammars, document and query alike, so it sums
    // nothing there.
    for head in ["minstens", "hoogstens", "maximaal", "minimaal", "hooguit", "ten minste", "ten hoogste"] {
        let query = format!("{head} 2 days and 3 days");
        two(TimeAnnotator::english_for_queries(), &query, "2 days", "3 days");
        two(TimeAnnotator::english(), &query, "2 days", "3 days");
    }
    check(
        &["nl"],
        &[
            ("langer dan 2 dagen en 3 dagen", vec![length("langer dan 2 dagen en 3 dagen", Gt, 5)], ""),
            ("korter dan 2 dagen en 3 dagen", vec![length("korter dan 2 dagen en 3 dagen", Lt, 5)], ""),
        ],
    );
}
