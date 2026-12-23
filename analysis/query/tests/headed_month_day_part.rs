//! An upper head before a length starting on a month day with a part
//! of the day reads as it does before `tomorrow morning`: the head
//! compares the length and `starting <day> <part>` bounds the query.
//! It must not bind a span from the month alone (`starting july` as
//! July 1) and strand the day number and the part.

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

const THREE_DAYS: Option<i64> = Some(3 * 86_400_000);

fn headed(surface: &str, op: QueryComparisonOp, bound_surface: &str, bound_start: &str) -> Vec<Row> {
    vec![
        (surface.to_owned(), op, None, None, THREE_DAYS),
        (bound_surface.to_owned(), QueryComparisonOp::Gte, Some(local(bound_start)), None, None),
    ]
}

/// The issue row and its tomorrow twin, in both default profiles.
#[test]
fn the_issue_row_reads_as_the_tomorrow_form_does() {
    use QueryComparisonOp::Lt;
    check(
        &["en", "es", "nl"],
        &[
            (
                "less than 3 days starting july 20 morning",
                headed("less than 3 days", Lt, "starting july 20 morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting tomorrow morning",
                headed("less than 3 days", Lt, "starting tomorrow morning", "2026-07-15T08:00"),
                "",
            ),
            (
                "less than 3 days starting 20 july morning",
                headed("less than 3 days", Lt, "starting 20 july morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting july 20th morning",
                headed("less than 3 days", Lt, "starting july 20th morning", "2026-07-20T08:00"),
                "",
            ),
        ],
    );
}

/// Every upper head and every part of the day reads the same way, and
/// the lower heads keep binding the whole span's end.
#[test]
fn every_head_and_part_reads_as_the_tomorrow_form_does() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let whole = |q: &'static str| (q, vec![(q.to_owned(), Gte, Some(local("2026-07-23T08:00")), None, None)], "");
    check(
        &["en", "es", "nl"],
        &[
            (
                "at most 3 days starting july 20 morning",
                headed("at most 3 days", Lte, "starting july 20 morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "under 3 days starting july 20 morning",
                headed("under 3 days", Lt, "starting july 20 morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting july 20 afternoon",
                headed("less than 3 days", Lt, "starting july 20 afternoon", "2026-07-20T12:00"),
                "",
            ),
            (
                "less than 3 days starting july 20 evening",
                headed("less than 3 days", Lt, "starting july 20 evening", "2026-07-20T16:00"),
                "",
            ),
            whole("more than 3 days starting july 20 morning"),
            whole("at least 3 days starting july 20 morning"),
            whole("over 3 days starting july 20 morning"),
        ],
    );
}

/// The neighbouring forms keep their readings: a bare length runs from
/// the part's start, a headed length from the bare day is its span,
/// a clock length compares with the bound apart, and a holiday takes
/// no part.
#[test]
fn neighbouring_forms_keep_their_readings() {
    use QueryComparisonOp::{Lt, Range};
    check(
        &["en", "es", "nl"],
        &[
            (
                "3 days starting july 20 morning",
                vec![(
                    "3 days starting july 20 morning".to_owned(),
                    Range,
                    Some(local("2026-07-20T08:00")),
                    Some(local("2026-07-23T08:00")),
                    THREE_DAYS,
                )],
                "",
            ),
            (
                "less than 3 days starting july 20",
                vec![(
                    "less than 3 days starting july 20".to_owned(),
                    Range,
                    Some(local("2026-07-20T00:00")),
                    Some(local("2026-07-23T00:00")),
                    THREE_DAYS,
                )],
                "",
            ),
            (
                "less than 2 hours starting july 20 morning",
                vec![
                    ("less than 2 hours".to_owned(), Lt, None, None, Some(7_200_000)),
                    (
                        "starting july 20 morning".to_owned(),
                        QueryComparisonOp::Gte,
                        Some(local("2026-07-20T08:00")),
                        None,
                        None,
                    ),
                ],
                "",
            ),
            (
                "less than 3 days starting july 20 in the morning",
                headed("less than 3 days", Lt, "starting july 20 in the morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting friday morning",
                headed("less than 3 days", Lt, "starting friday morning", "2026-07-17T08:00"),
                "",
            ),
            (
                "less than 3 days starting christmas morning",
                vec![
                    (
                        "less than 3 days starting christmas".to_owned(),
                        Range,
                        Some(local("2026-12-25T00:00")),
                        Some(local("2026-12-28T00:00")),
                        THREE_DAYS,
                    ),
                    ("morning".to_owned(), Range, Some(28_800), Some(43_200), Some(14_400_000)),
                ],
                "",
            ),
        ],
    );
}

/// A longer point the chart holds only across a paragraph break or a
/// skipped address (through a comma, a period, `the` or `of` after the
/// month) is no reading `keep` would stand, so it must not veto the
/// bounded month span main binds. The same forms with the day joined
/// still decline the month alone.
#[test]
fn a_longer_point_across_a_break_does_not_veto_the_month_span() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let july_span = |surface: &'static str| {
        vec![(surface.to_owned(), Range, Some(local("2026-07-01T00:00")), Some(local("2026-07-04T00:00")), THREE_DAYS)]
    };
    let year = (
        "2026".to_owned(),
        Range,
        Some(local("2026-01-01T00:00")),
        Some(local("2027-01-01T00:00")),
        Some(31_536_000_000),
    );
    let morning = ("morning".to_owned(), Range, Some(28_800), Some(43_200), Some(14_400_000));
    check(
        &["en", "es", "nl"],
        &[
            ("less than 3 days starting july\n\n20", july_span("less than 3 days starting july"), "20"),
            ("less than 3 days starting july,\n\n20", july_span("less than 3 days starting july"), "20"),
            ("less than 3 days starting jul.\n\n20", july_span("less than 3 days starting jul"), "20"),
            ("less than 3 days starting july,\u{2029}20", july_span("less than 3 days starting july"), "20"),
            (
                "more than 3 days starting july,\n\n20",
                vec![("more than 3 days starting july".to_owned(), Gte, Some(local("2026-07-04T00:00")), None, None)],
                "20",
            ),
            ("at most 3 days starting july,\n\n20", july_span("at most 3 days starting july"), "20"),
            (
                "no less than 3 days starting july,\n\n20",
                vec![(
                    "no less than 3 days starting july".to_owned(),
                    Gte,
                    Some(local("2026-07-04T00:00")),
                    None,
                    None,
                )],
                "20",
            ),
            (
                "< 3 days starting july,\n\n20",
                vec![("< 3 days starting july".to_owned(), Lt, None, Some(local("2026-07-01T00:00")), None)],
                "20",
            ),
            // Joined, the longer point still cuts the month alone.
            (
                "less than 3 days starting july, 20 morning",
                headed("less than 3 days", Lt, "starting july, 20 morning", "2026-07-20T08:00"),
                "",
            ),
        ],
    );
    let mut with_year = july_span("less than 3 days starting july");
    with_year.push(year.clone());
    let mut with_morning = july_span("less than 3 days starting july");
    with_morning.push(morning);
    check(
        &["en", "es", "nl"],
        &[
            ("less than 3 days starting july,\n\n2026", with_year.clone(), ""),
            ("less than 3 days starting july, \u{2029} 20 morning", with_morning, "20"),
        ],
    );
    check(&["en", "nl"], &[("less than 3 days starting july of\n\n2026", with_year.clone(), "")]);
    // The Spanish profile leaves the English link in free text.
    check(&["es"], &[("less than 3 days starting july of\n\n2026", with_year, "of")]);
    check(&["en"], &[("less than 3 days starting july the\n\n20", july_span("less than 3 days starting july"), "20")]);
    // The Spanish and Dutch profiles leave the English article in
    // free text.
    check(
        &["es", "nl"],
        &[("less than 3 days starting july the\n\n20", july_span("less than 3 days starting july"), "the 20")],
    );
}

/// The year-bearing and of-form rows of #4761 read as the month-day row
/// does: the head compares the length and the whole headed span bounds
/// the query, with no span from the loose day alone.
#[test]
fn the_year_and_of_form_rows_read_as_the_month_day_form_does() {
    use QueryComparisonOp::Lt;
    check(
        &["en", "es", "nl"],
        &[
            (
                "less than 3 days starting july 20 2026 morning",
                headed("less than 3 days", Lt, "starting july 20 2026 morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting july 20th of 2026 morning",
                headed("less than 3 days", Lt, "starting july 20th of 2026 morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting 20 july 2026 morning",
                headed("less than 3 days", Lt, "starting 20 july 2026 morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting the 20th of july morning",
                headed("less than 3 days", Lt, "starting the 20th of july morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting the 20 of july morning",
                headed("less than 3 days", Lt, "starting the 20 of july morning", "2026-07-20T08:00"),
                "",
            ),
            // The month-day rows fixed in #4694 still read this way.
            (
                "less than 3 days starting july 20 morning",
                headed("less than 3 days", Lt, "starting july 20 morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting tomorrow morning",
                headed("less than 3 days", Lt, "starting tomorrow morning", "2026-07-15T08:00"),
                "",
            ),
        ],
    );
}

/// Every upper head and every part of the day on the longer points reads
/// the same way, and the lower heads keep binding the whole span's end.
#[test]
fn every_head_and_part_on_the_longer_points_reads_as_the_tomorrow_form_does() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let whole = |q: &'static str| (q, vec![(q.to_owned(), Gte, Some(local("2026-07-23T08:00")), None, None)], "");
    check(
        &["en", "es", "nl"],
        &[
            (
                "at most 3 days starting july 20 2026 morning",
                headed("at most 3 days", Lte, "starting july 20 2026 morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "under 3 days starting the 20th of july morning",
                headed("under 3 days", Lt, "starting the 20th of july morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting july 20 2026 afternoon",
                headed("less than 3 days", Lt, "starting july 20 2026 afternoon", "2026-07-20T12:00"),
                "",
            ),
            (
                "less than 3 days starting the 20th of july evening",
                headed("less than 3 days", Lt, "starting the 20th of july evening", "2026-07-20T16:00"),
                "",
            ),
            whole("more than 3 days starting july 20 2026 morning"),
            whole("at least 3 days starting the 20th of july morning"),
            whole("over 3 days starting july 20 2026 morning"),
        ],
    );
}

/// The neighbouring forms keep their readings: a bare length binds the
/// whole span from the part, a headed length with no part is its span,
/// a clock length compares with the bound apart, and a graded part does
/// not join the day.
#[test]
fn neighbouring_forms_on_the_longer_points_keep_their_readings() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let range = |q: &'static str, start: &str, end: &str| {
        vec![(q.to_owned(), Range, Some(local(start)), Some(local(end)), THREE_DAYS)]
    };
    check(
        &["en", "es", "nl"],
        &[
            (
                "3 days starting july 20 2026 morning",
                range("3 days starting july 20 2026 morning", "2026-07-20T08:00", "2026-07-23T08:00"),
                "",
            ),
            (
                "3 days starting the 20th of july morning",
                range("3 days starting the 20th of july morning", "2026-07-20T08:00", "2026-07-23T08:00"),
                "",
            ),
            (
                "less than 3 days starting july 20 2026",
                range("less than 3 days starting july 20 2026", "2026-07-20T00:00", "2026-07-23T00:00"),
                "",
            ),
            (
                "less than 3 days starting the 20th of july",
                range("less than 3 days starting the 20th of july", "2026-07-20T00:00", "2026-07-23T00:00"),
                "",
            ),
            (
                "less than 2 hours starting july 20 2026 morning",
                vec![
                    ("less than 2 hours".to_owned(), Lt, None, None, Some(7_200_000)),
                    ("starting july 20 2026 morning".to_owned(), Gte, Some(local("2026-07-20T08:00")), None, None),
                ],
                "",
            ),
            (
                "less than 3 days starting july 20 2026 early morning",
                vec![
                    (
                        "less than 3 days starting july 20 2026".to_owned(),
                        Range,
                        Some(local("2026-07-20T00:00")),
                        Some(local("2026-07-23T00:00")),
                        THREE_DAYS,
                    ),
                    ("early morning".to_owned(), Range, Some(8 * 3600), Some(10 * 3600), Some(7_200_000)),
                ],
                "",
            ),
        ],
    );
}

/// A longer point the chart holds only across a paragraph break or a
/// skipped address is no reading `keep` would stand, so it must not veto
/// the bounded day span main binds. The same forms joined still cut the
/// loose day.
#[test]
fn a_refined_day_across_a_break_does_not_veto_the_day_span() {
    use QueryComparisonOp::{Lt, Range};
    let day_span = |surface: &'static str| {
        vec![(surface.to_owned(), Range, Some(local("2026-07-20T00:00")), Some(local("2026-07-23T00:00")), THREE_DAYS)]
    };
    let row = |surface: &str, start: &str, end: &str, ms: i64| {
        (surface.to_owned(), Range, Some(local(start)), Some(local(end)), Some(ms))
    };
    let year = || row("2026", "2026-01-01T00:00", "2027-01-01T00:00", 31_536_000_000);
    let july = || row("july", "2026-07-01T00:00", "2026-08-01T00:00", 2_678_400_000);
    let morning = || ("morning".to_owned(), Range, Some(28_800), Some(43_200), Some(14_400_000));
    let mut split_year = day_span("less than 3 days starting july 20");
    split_year.extend([year(), morning()]);
    let mut split_of = day_span("less than 3 days starting the 20th");
    split_of.extend([july(), morning()]);
    check(
        &["en", "es", "nl"],
        &[
            ("less than 3 days starting july 20,\n\n2026 morning", split_year.clone(), ""),
            ("less than 3 days starting july 20, \u{2029} 2026 morning", split_year, ""),
            // Joined, the longer point still cuts the loose day.
            (
                "less than 3 days starting july 20, 2026 morning",
                headed("less than 3 days", Lt, "starting july 20, 2026 morning", "2026-07-20T08:00"),
                "",
            ),
        ],
    );
    // A skipped address and the Spanish profile's free link stay in the
    // free text; the bounded day span stands, as on main.
    let mut split_address = day_span("less than 3 days starting july 20");
    split_address.extend([year(), morning()]);
    check(
        &["en", "es"],
        &[(
            "less than 3 days starting july 20, https://x.example/a 2026 morning",
            split_address.clone(),
            "https x.example",
        )],
    );
    check(
        &["nl"],
        &[("less than 3 days starting july 20, https://x.example/a 2026 morning", split_address, "https x.example a")],
    );
    let mut split_of_es = day_span("less than 3 days starting the 20th");
    split_of_es.extend([july(), morning()]);
    check(&["en", "nl"], &[("less than 3 days starting the 20th of\n\njuly morning", split_of, "")]);
    check(&["es"], &[("less than 3 days starting the 20th of\n\njuly morning", split_of_es, "of")]);
}

/// The document grammar declines the day-alone span the same way:
/// the headed length and the starting bound, with no July 1 range.
#[test]
fn the_grammar_declines_the_month_alone_span() {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let annotator = turbo_grammar::TimeAnnotator::english_for_queries().with_reference(reference);
    let mentions = |q: &str| {
        let times = annotator.find(q, turbo_analysis::ViewId::SOURCE, Some(reference));
        times
            .spans
            .iter()
            .map(|(ix, _)| {
                let m = times.get(ix);
                (q[m.span.start as usize..m.span.end as usize].to_owned(), m.timex.to_owned())
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        mentions("less than 3 days starting july 20 morning"),
        [
            ("less than 3 days".to_owned(), "P3D".to_owned()),
            ("starting july 20 morning".to_owned(), "XXXX-07-20TMO".to_owned())
        ],
    );
    // The year-bearing and of-form rows of #4761 decline the loose day
    // the same way, in the query and the document grammar.
    assert_eq!(
        mentions("less than 3 days starting july 20 2026 morning"),
        [
            ("less than 3 days".to_owned(), "P3D".to_owned()),
            ("starting july 20 2026 morning".to_owned(), "2026-07-20TMO".to_owned())
        ],
    );
    assert_eq!(
        mentions("less than 3 days starting the 20th of july morning"),
        [
            ("less than 3 days".to_owned(), "P3D".to_owned()),
            ("starting the 20th of july morning".to_owned(), "XXXX-07-20TMO".to_owned())
        ],
    );
    let document = turbo_grammar::TimeAnnotator::english().with_reference(reference);
    let document_mentions = |q: &str| {
        let times = document.find(q, turbo_analysis::ViewId::SOURCE, Some(reference));
        times
            .spans
            .iter()
            .map(|(ix, _)| {
                let m = times.get(ix);
                (q[m.span.start as usize..m.span.end as usize].to_owned(), m.timex.to_owned())
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        document_mentions("less than 3 days starting july 20 2026 morning"),
        [
            ("less than 3 days".to_owned(), "P3D".to_owned()),
            ("starting july 20 2026 morning".to_owned(), "2026-07-20TMO".to_owned())
        ],
    );
    assert_eq!(
        document_mentions("less than 3 days starting the 20th of july morning"),
        [
            ("less than 3 days".to_owned(), "P3D".to_owned()),
            ("starting the 20th of july morning".to_owned(), "XXXX-07-20TMO".to_owned())
        ],
    );
    assert_eq!(
        mentions("less than 3 days starting tomorrow morning"),
        [
            ("less than 3 days".to_owned(), "P3D".to_owned()),
            ("starting tomorrow morning".to_owned(), "2026-07-15TMO".to_owned())
        ],
    );
    // Across a paragraph break or a skipped address the longer point
    // is dead, so the bounded month span stands, as on main.
    assert_eq!(
        mentions("less than 3 days starting july,\n\n20"),
        [("less than 3 days starting july".to_owned(), "(2026-07-01,2026-07-04,P3D)".to_owned())],
    );
    // Across a paragraph break the refined day is dead too, so the
    // bounded day span stands, as on main.
    assert_eq!(
        mentions("less than 3 days starting july 20,\n\n2026 morning"),
        [
            ("less than 3 days starting july 20".to_owned(), "(2026-07-20,2026-07-23,P3D)".to_owned()),
            ("2026".to_owned(), "2026".to_owned()),
            ("morning".to_owned(), "TMO".to_owned()),
        ],
    );
    assert_eq!(
        mentions("less than 3 days starting the 20th of\n\njuly morning"),
        [
            ("less than 3 days starting the 20th".to_owned(), "(2026-07-20,2026-07-23,P3D)".to_owned()),
            ("july".to_owned(), "XXXX-07".to_owned()),
            ("morning".to_owned(), "TMO".to_owned()),
        ],
    );
    assert_eq!(
        mentions("less than 3 days starting july, https://x.example/a 20 morning"),
        [
            ("less than 3 days starting july".to_owned(), "(2026-07-01,2026-07-04,P3D)".to_owned()),
            ("morning".to_owned(), "TMO".to_owned()),
        ],
    );
    assert_eq!(mentions("july,\n\n20"), [("july".to_owned(), "XXXX-07".to_owned())]);
    // Joined, the longer point still cuts the month alone.
    assert_eq!(
        mentions("less than 3 days starting july, 20 morning"),
        [
            ("less than 3 days".to_owned(), "P3D".to_owned()),
            ("starting july, 20 morning".to_owned(), "XXXX-07-20TMO".to_owned())
        ],
    );
}
