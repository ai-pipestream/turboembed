//! Spanish clock ranges opened with `a partir de` / `a partir del` read as
//! one time range with no `partir` left in free text, matching `desde`.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn rows(a: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = a.analyze(query).unwrap();
    let filters = plan
        .filters
        .iter()
        .map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
            }
            _ => (format!("{} (non-temporal)", f.surface), f.comparison, None, None),
        })
        .collect();
    (filters, plan.free_text)
}

#[test]
fn spanish_a_partir_de_clock_ranges_match_desde_with_no_leftover_partir() {
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for (query, start_s, end_s) in [
            ("a partir de las 9 hasta las 15", 9 * 3600, 15 * 3600),
            ("a partir de las 9 a las 15", 9 * 3600, 15 * 3600),
            ("a partir de el mediodía hasta las 15", 12 * 3600, 15 * 3600),
            ("a partir del mediodía hasta las 15", 12 * 3600, 15 * 3600),
            ("a partir de las 9 horas hasta las 15 horas", 9 * 3600, 15 * 3600),
            ("desde las 9 hasta las 15", 9 * 3600, 15 * 3600),
        ] {
            let (got, free) = rows(&a, query);
            let want = vec![(query.to_owned(), QueryComparisonOp::Range, Some(start_s), Some(end_s))];
            assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
        }
    }
}

#[test]
fn spanish_a_partir_de_single_clock_stays_open_lower_bound() {
    let a = analyzer("es");
    let (got, free) = rows(&a, "a partir de las 9");
    let want = vec![("a partir de las 9".to_owned(), QueryComparisonOp::Gte, Some(9 * 3600), None)];
    assert_eq!((got, free), (want, String::new()));
}

/// Two bare hours make a range only beside their day, as they do after
/// `desde`; without a day they stay two bounds.
#[test]
fn spanish_a_partir_de_bare_hours_range_beside_their_day() {
    // Monday 2026-07-20, the first Monday after the reference date.
    let monday = 1_784_505_600;
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for query in ["lunes a partir de las 2 hasta las 5", "lunes desde las 2 hasta las 5"] {
            let (got, free) = rows(&a, query);
            let want =
                vec![(query.to_owned(), QueryComparisonOp::Range, Some(monday + 2 * 3600), Some(monday + 5 * 3600))];
            assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
        }
        for (query, start) in
            [("a partir de las 2 hasta las 5", "a partir de las 2"), ("desde las 2 hasta las 5", "desde las 2")]
        {
            let (got, free) = rows(&a, query);
            let want = vec![
                (start.to_owned(), QueryComparisonOp::Gte, Some(2 * 3600), None),
                ("hasta las 5".to_owned(), QueryComparisonOp::Lt, None, Some(5 * 3600)),
            ];
            assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
        }
    }
}
