//! What stands next to a bound said loosely (#3810): a season is bounded
//! as it is after the exact word, and a number that goes on to its unit
//! is no day of the month.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Surface, comparison, start and end of a temporal filter.
type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each temporal filter of `query`, read on Tuesday 2026-07-14, with the
/// free text.
fn plan(language: &str, query: &str) -> (Vec<Row>, String) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            assert_eq!(&plan.query[filter.span.range()], filter.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// `until around spring 2016` ends where `until spring 2016` does, and
/// `by around` and `since around` follow `by` and `since`.
#[test]
fn a_season_is_bounded_as_after_the_exact_word() {
    use QueryComparisonOp::{Gte, Lt};
    let (march, june) = (local("2016-03-01T00:00"), local("2016-06-01T00:00"));
    for (loose, exact, op, start, end) in [
        ("until around spring 2016", "until spring 2016", Lt, None, Some(june)),
        ("till around spring 2016", "till spring 2016", Lt, None, Some(june)),
        ("by around spring 2016", "by spring 2016", Lt, None, Some(march)),
        ("before around spring 2016", "before spring 2016", Lt, None, Some(march)),
        ("since around spring 2016", "since spring 2016", Gte, Some(march), None),
        ("from around spring 2016", "from spring 2016", Gte, Some(march), None),
        ("after around spring 2016", "after spring 2016", Gte, Some(june), None),
        ("until around summer 2016", "until summer 2016", Lt, None, Some(local("2016-09-01T00:00"))),
        ("by around summer 2016", "by summer 2016", Lt, None, Some(june)),
        ("by around fall 2016", "by fall 2016", Lt, None, Some(local("2016-09-01T00:00"))),
        ("until around last winter", "until last winter", Lt, None, Some(local("2026-03-01T00:00"))),
    ] {
        assert_eq!(plan("en", loose), (vec![(loose.to_owned(), op, start, end)], String::new()), "{loose}");
        let (rows, _) = plan("en", exact);
        assert_eq!((rows[0].1, rows[0].2, rows[0].3), (op, start, end), "{exact}");
    }
    // A part of a season has no dates, loose or not.
    assert_eq!(plan("en", "until around early summer 2016").0, []);
}

/// `de 4` before a unit is a count, as in `rond de 4 uur`: the bound
/// word takes no fourth of the month out of it.
#[test]
fn a_count_before_its_unit_is_no_day_of_the_month() {
    use QueryComparisonOp::Eq;
    for bound in ["sinds", "tot", "uiterlijk", "vanaf", "voor", "na"] {
        for about in ["rond", "omstreeks"] {
            for (number, unit) in [("4", "uur"), ("16", "uur"), ("4", "uren"), ("4", "dagen"), ("3", "weken")] {
                let query = format!("{bound} {about} de {number} {unit}");
                let (rows, free) = plan("nl", &query);
                assert_eq!(rows, [(format!("{number} {unit}"), Eq, None, None)], "{query}");
                assert!(free.contains(about), "{query}: {free}");
            }
        }
    }
    assert_eq!(plan("en", "until around the 4 days").0, [("4 days".to_owned(), Eq, None, None)]);
    // With its month the day is a day, and the bound holds.
    let (rows, _) = plan("nl", "tot rond de 4 juli");
    assert_eq!(rows, [("tot rond de 4 juli".to_owned(), QueryComparisonOp::Lt, None, Some(local("2027-07-05T00:00")))]);
}

/// `voor omstreeks de 16:00` keeps its clock whole.
#[test]
fn a_dutch_clock_after_omstreeks_de_is_not_cut() {
    for query in ["voor omstreeks de 16:00", "na omstreeks de 16:00", "voor rond de 16:00", "na rond de 16:00"] {
        let (rows, _) = plan("nl", query);
        assert_eq!(rows, [("16:00".to_owned(), QueryComparisonOp::Range, Some(16 * 3_600), Some(16 * 3_600 + 60))]);
    }
}
