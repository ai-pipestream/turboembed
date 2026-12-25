//! A calendar point before `or earlier`, `or before`, `and earlier` or
//! `and before` is bounded from above and takes the named period in
//! (#3328). The suffix ends its clause, as `or later` does, and a clock
//! keeps the inclusive bound of its own rules.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Each temporal filter of `query`, read on Tuesday 2026-07-14: surface,
/// comparison, start and end.
fn filters(language: &str, query: &str) -> Vec<(String, QueryComparisonOp, Option<i64>, Option<i64>)> {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .map(|filter| {
            assert_eq!(&plan.query[filter.span.range()], filter.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect()
}

/// Each mention the document grammar reads: surface and relation.
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, Relation)> {
    let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    times.spans.iter().map(|(i, s)| (text[s.range()].to_owned(), times.get(i).modifier.relation)).collect()
}

#[test]
fn a_calendar_point_before_the_suffix_is_an_upper_bound() {
    for (query, end) in [
        ("tomorrow or earlier", "2026-07-16T00:00"),
        ("2016 or earlier", "2017-01-01T00:00"),
        ("2016 or before", "2017-01-01T00:00"),
        ("friday and earlier", "2026-07-18T00:00"),
        ("july and before", "2026-08-01T00:00"),
        ("last week or earlier", "2026-07-13T00:00"),
    ] {
        assert_eq!(
            filters("en", query),
            [(query.to_owned(), QueryComparisonOp::Lt, None, Some(local(end)))],
            "{query}"
        );
        assert_eq!(mentions(&TimeAnnotator::english(), query), [(query.to_owned(), Relation::Until)], "{query}");
    }
}

#[test]
fn spanish_and_dutch_read_the_same_suffix() {
    for (language, annotator, query, end) in [
        ("es", TimeAnnotator::spanish(), "2016 o anterior", "2017-01-01T00:00"),
        ("es", TimeAnnotator::spanish(), "mañana o antes", "2026-07-16T00:00"),
        ("nl", TimeAnnotator::dutch(), "2016 of eerder", "2017-01-01T00:00"),
        ("nl", TimeAnnotator::dutch(), "morgen of eerder", "2026-07-16T00:00"),
    ] {
        assert_eq!(
            filters(language, query),
            [(query.to_owned(), QueryComparisonOp::Lt, None, Some(local(end)))],
            "{query}"
        );
        assert_eq!(mentions(&annotator, query), [(query.to_owned(), Relation::Until)], "{query}");
    }
}

#[test]
fn a_clock_keeps_its_inclusive_bound() {
    for query in ["3pm or earlier", "3pm or before"] {
        assert_eq!(filters("en", query), [(query.to_owned(), QueryComparisonOp::Lte, None, Some(54000))], "{query}");
    }
}

#[test]
fn the_suffix_ends_its_clause_and_yields_to_a_bound_in_front() {
    let year = (Some(local("2016-01-01T00:00")), Some(local("2017-01-01T00:00")));
    // A word after the suffix: the year alone, as `2016 or later appointments` is.
    assert_eq!(
        filters("en", "2016 or earlier appointments"),
        [("2016".to_owned(), QueryComparisonOp::Range, year.0, year.1)]
    );
    // `earlier than 2018` and `antes de 2018` are bounds of their own.
    assert_eq!(
        filters("en", "2016 or earlier than 2018"),
        [
            ("2016".to_owned(), QueryComparisonOp::Range, year.0, year.1),
            ("earlier than 2018".to_owned(), QueryComparisonOp::Lt, None, Some(local("2018-01-01T00:00"))),
        ]
    );
    assert_eq!(
        filters("es", "2016 o antes de 2018"),
        [
            ("2016".to_owned(), QueryComparisonOp::Range, year.0, year.1),
            ("antes de 2018".to_owned(), QueryComparisonOp::Lt, None, Some(local("2018-01-01T00:00"))),
        ]
    );
    // `before 2016` stays strict; the suffix does not widen it.
    assert_eq!(
        filters("en", "before 2016 or earlier"),
        [("before 2016".to_owned(), QueryComparisonOp::Lt, None, Some(local("2016-01-01T00:00")))]
    );
    // Punctuation ends the clause.
    assert_eq!(
        filters("en", "docs from 2016 or earlier, please"),
        [("2016 or earlier".to_owned(), QueryComparisonOp::Lt, None, Some(local("2017-01-01T00:00")))]
    );
}

#[test]
fn a_portion_or_a_range_in_front_is_bounded_whole() {
    // The bound ends where the middle or the end of a period, or the
    // range, ends, and nothing is left as a search word.
    for (language, query, end) in [
        ("en", "mid 2027 or earlier", "2027-09-01T00:00"),
        ("en", "mid-2027 or earlier", "2027-09-01T00:00"),
        ("en", "the end of july or earlier", "2026-08-01T00:00"),
        ("en", "later in july or earlier", "2026-08-01T00:00"),
        ("en", "july 1 to july 5 or earlier", "2026-07-06T00:00"),
        ("en", "july 1 to july 5 and before", "2026-07-06T00:00"),
        ("en", "monday to friday or earlier", "2026-07-18T00:00"),
        ("en", "2010 to 2016 or earlier", "2017-01-01T00:00"),
        ("en", "july 1-5, 2016 or earlier", "2016-07-06T00:00"),
        ("nl", "einde juli of eerder", "2026-08-01T00:00"),
        ("nl", "van 1 juli tot 5 juli of eerder", "2026-07-06T00:00"),
        ("nl", "1 tot 5 juli of eerder", "2026-07-06T00:00"),
        ("nl", "1-5 juli of eerder", "2026-07-06T00:00"),
        ("nl", "1 t/m 5 juli of eerder", "2026-07-06T00:00"),
        ("nl", "2010 t/m 2016 of eerder", "2017-01-01T00:00"),
        ("es", "finales de julio o antes", "2026-08-01T00:00"),
        ("es", "del 1 al 5 de julio o anterior", "2026-07-06T00:00"),
        ("es", "1 al 5 de julio o anterior", "2026-07-06T00:00"),
        ("es", "1-5 de julio o anterior", "2026-07-06T00:00"),
    ] {
        let rows = filters(language, query);
        assert_eq!(rows.len(), 1, "{query}: {rows:?}");
        assert_eq!((rows[0].0.as_str(), rows[0].1, rows[0].2), (query, QueryComparisonOp::Lt, None), "{query}");
        if !end.is_empty() {
            assert_eq!(rows[0].3, Some(local(end)), "{query}");
        }
    }
    // The start of a period is the instant it begins at, and the bound
    // takes that instant in, as `<= early july` does.
    for (language, query, end) in [
        ("en", "early july or earlier", "2026-07-01T00:00"),
        ("en", "early july or before", "2026-07-01T00:00"),
        ("nl", "begin juli of eerder", "2026-07-01T00:00"),
        ("es", "principios de julio o anterior", "2026-07-01T00:00"),
        ("es", "inicio de 2016 o anterior", "2016-01-01T00:00"),
    ] {
        let want = [(query.to_owned(), QueryComparisonOp::Lte, None, Some(local(end)))];
        assert_eq!(filters(language, query), want, "{query}");
    }
    // The start of the range is where it was said to start, so the
    // mirror still bounds from there.
    assert_eq!(
        filters("en", "july 1 to july 5 or later"),
        [("july 1 to july 5 or later".to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-01T00:00")), None)]
    );
    // A verb before `back to` starts no range.
    assert_eq!(
        filters("en", "letters dating back to 1950 or earlier"),
        [("1950 or earlier".to_owned(), QueryComparisonOp::Lt, None, Some(local("1951-01-01T00:00")))]
    );
    // A full date keeps its bound.
    for (query, end) in [("5 july 2016 or earlier", "2016-07-06T00:00"), ("july 2016 or earlier", "2016-08-01T00:00")] {
        assert_eq!(
            filters("en", query),
            [(query.to_owned(), QueryComparisonOp::Lt, None, Some(local(end)))],
            "{query}"
        );
    }
    // `of` and `van` before the point are no portion without their noun.
    for (language, query, surface) in [
        ("en", "reports of 2016 or earlier", "2016 or earlier"),
        ("en", "contracts that end in 2016 or earlier", "2016 or earlier"),
        ("en", "projects that start in 2016 or earlier", "2016 or earlier"),
        ("en", "films made in 2016 or earlier", "2016 or earlier"),
        ("nl", "rapporten van 2016 of eerder", "2016 of eerder"),
        ("es", "informes de 2016 o anterior", "2016 o anterior"),
    ] {
        let end = Some(local("2017-01-01T00:00"));
        assert_eq!(filters(language, query), [(surface.to_owned(), QueryComparisonOp::Lt, None, end)], "{query}");
    }
}

#[test]
fn a_bound_in_front_keeps_its_own_reading_of_a_longer_point() {
    for (language, query, surface, end) in [
        ("en", "by last friday or earlier", "by last friday", "2026-07-11T00:00"),
        ("en", "by next june or earlier", "by next june", "2027-06-01T00:00"),
        ("en", "by monday morning or earlier", "by monday morning", "2026-07-20T08:00"),
        ("en", "by spring 2016 or earlier", "by spring 2016", "2016-03-01T00:00"),
        ("en", "< 2018 or earlier", "< 2018", "2018-01-01T00:00"),
        ("es", "antes de 2018 o anterior", "antes de 2018", "2018-01-01T00:00"),
        ("nl", "voor juni 2018 of eerder", "voor juni 2018", "2018-06-01T00:00"),
        ("nl", "tot juni 2018 of eerder", "tot juni 2018", "2018-07-01T00:00"),
    ] {
        assert_eq!(
            filters(language, query),
            [(surface.to_owned(), QueryComparisonOp::Lt, None, Some(local(end)))],
            "{query}"
        );
    }
}

#[test]
fn a_verb_before_in_is_no_portion() {
    let end = Some(local("2026-08-01T00:00"));
    assert_eq!(
        filters("en", "leases that end in july or earlier"),
        [("july or earlier".to_owned(), QueryComparisonOp::Lt, None, end)]
    );
}
