//! A separator and a hyphen in one comparator gap read as a space and
//! a hyphen: the hyphen is loose, so a negation before it does not join
//! the head. `no<U+2060>-less than 3 hours after today` is the plain day
//! range with the free text of `no -less than 3 hours after today`, where
//! the loose `no` no filter read stays as a word, and the plain
//! `less<U+2060>-than` degrades with every word free. A hyphen that
//! touches its words on both sides, with no separator beside it, still
//! joins, and its negation stays consumed.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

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

/// Each query reads as the plain day range in both profiles, with the
/// given free text per profile: the loose hyphen keeps the negation out
/// of the head, exactly as its space control does.
fn check_range(want: &[(&str, &str, &str)]) {
    use QueryComparisonOp::Range;
    let start = Some(local("2026-07-14T00:00"));
    let end = Some(local("2026-07-14T03:00"));
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for &(query, en_free, es_free) in want {
            let free = if language == "en" { en_free } else { es_free };
            let surface = if query.contains("menos") {
                "menos de 3 horas después de hoy"
            } else {
                "less than 3 hours after today"
            };
            let row = (surface.to_owned(), Range, start, end);
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], free.to_owned()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_separator_then_hyphen_gap_does_not_join_a_temporal_negation() {
    let j = "\u{2060}";
    let b = "\u{200b}";
    let f = "\u{feff}";
    let queries = [
        format!("no{j}-less than 3 hours after today"),
        format!("not{j}-less than 3 hours after today"),
        format!("no{f}-less than 3 hours after today"),
        format!("no{j}-menos de 3 horas después de hoy"),
        "no -less than 3 hours after today".to_owned(),
        "not -less than 3 hours after today".to_owned(),
        "no -menos de 3 horas después de hoy".to_owned(),
        // The zero width space already splits the token, and a hyphen
        // before the separator never touched the negation: both stay.
        format!("no{b}-less than 3 hours after today"),
        format!("no-{j}less than 3 hours after today"),
    ];
    let want: Vec<(&str, &str, &str)> = queries
        .iter()
        .map(|query| {
            let (en_free, es_free) = if query.contains("not -less") {
                ("not", "not")
            } else if query.starts_with("not") {
                ("", "not\u{2060}")
            } else if query.starts_with("no -") || query.starts_with("no\u{200b}") || query.starts_with("no-\u{2060}") {
                // A plain `no` word that no filter read stays in the free
                // text, as the space control already did (`#4238`).
                ("no", "no")
            } else {
                ("", "")
            };
            (query.as_str(), en_free, es_free)
        })
        .collect();
    check_range(&want);
}

#[test]
fn a_separator_then_hyphen_gap_does_not_join_a_duration_cue() {
    use QueryComparisonOp::{Gt, Gte};
    let j = "\u{2060}";
    for query in
        [format!("no{j}-over 3 days from the end of the day"), "no -over 3 days from the end of the day".to_owned()]
    {
        for language in ["en", "es"] {
            let plan = analyzer(language).analyze(&query).unwrap();
            let got: Vec<(String, QueryComparisonOp)> = plan
                .filters
                .iter()
                .filter_map(|f| match &f.payload {
                    StructuredFilterPayload::Temporal(_) => Some((f.surface.clone(), f.comparison)),
                    _ => None,
                })
                .collect();
            assert_eq!(
                got,
                [("over 3 days".to_owned(), Gt), ("from the end of the day".to_owned(), Gte)],
                "{language} {query:?}"
            );
            // The loose `no` of the space control stays free (`#4238`); the
            // separator-carrying token keeps its old reading.
            assert_eq!(plan.free_text, if query.starts_with("no -") { "no" } else { "" }, "{language} {query:?}");
        }
    }
}

#[test]
fn touching_joins_without_a_separator_keep_their_negation() {
    use QueryComparisonOp::Gte;
    let j = "\u{2060}";
    let since = Some(local("2026-07-14T03:00"));
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "no-less than 3 hours after today".to_owned(),
            "not-less than 3 hours after today".to_owned(),
            format!("no{j}less than 3 hours after today"),
        ] {
            let row = (query.clone(), Gte, since, None);
            let got = rows(&analyzer, &query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_plain_separator_then_hyphen_gap_degrades_with_its_words_free() {
    use QueryComparisonOp::{Eq, Gte};
    let j = "\u{2060}";
    let day_end = Some(local("2026-07-15T00:00"));
    let filters = vec![("3 hours".to_owned(), Eq, None, None), ("after today".to_owned(), Gte, day_end, None)];
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, free) in [
            (format!("less{j}-than 3 hours after today"), format!("less{j} than")),
            (
                "less -than 3 hours after today".to_owned(),
                if language == "en" { "less" } else { "less than" }.to_owned(),
            ),
        ] {
            let got = rows(&analyzer, &query);
            if got != (filters.clone(), free.clone()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{filters:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

type ProfileRow = (String, Option<i64>, Option<i64>);

/// Each temporal filter of `query` through the profile API as its
/// surface and bounds, with the free text left over.
fn profile_rows(query: &str) -> (Vec<ProfileRow>, String) {
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    let analysis = profile.analyze(query).unwrap();
    let rows = analysis
        .temporal_filters()
        .map(|(filter, t)| (filter.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
        .collect();
    (rows, analysis.free_text)
}

#[test]
fn the_profile_api_reads_the_gap_like_the_query_profiles() {
    let j = "\u{2060}";
    let f = "\u{feff}";
    let start = Some(local("2026-07-14T00:00"));
    let end = Some(local("2026-07-14T03:00"));
    let since = Some(local("2026-07-14T03:00"));
    let day_end = Some(local("2026-07-15T00:00"));
    let plain = "less than 3 hours after today".to_owned();
    let spanish = "menos de 3 horas después de hoy".to_owned();
    // The profile keeps the separator-carrying negation in its free
    // text, where the bare `no` of the space control is a stopword: the
    // rejection loses no word on any surface.
    for (query, filters, free) in [
        (format!("no{j}-less than 3 hours after today"), vec![(plain.clone(), start, end)], format!("no{j}")),
        (format!("not{j}-less than 3 hours after today"), vec![(plain.clone(), start, end)], format!("not{j}")),
        (format!("no{f}-less than 3 hours after today"), vec![(plain.clone(), start, end)], format!("no{f}")),
        (format!("no{j}-menos de 3 horas después de hoy"), vec![(spanish.clone(), start, end)], format!("no{j}")),
        ("no -less than 3 hours after today".to_owned(), vec![(plain.clone(), start, end)], "no".to_owned()),
        (
            "no-less than 3 hours after today".to_owned(),
            vec![("no-less than 3 hours after today".to_owned(), since, None)],
            String::new(),
        ),
        (
            format!("no{j}less than 3 hours after today"),
            vec![(format!("no{j}less than 3 hours after today"), since, None)],
            String::new(),
        ),
    ] {
        assert_eq!(profile_rows(&query), (filters, free), "{query:?}");
    }
    // The plain gap degrades on the profile too, with its words free.
    assert_eq!(
        profile_rows(&format!("less{j}-than 3 hours after today")),
        (vec![("3 hours".to_owned(), None, None), ("after today".to_owned(), day_end, None)], format!("less{j}")),
        "plain profile"
    );
}
