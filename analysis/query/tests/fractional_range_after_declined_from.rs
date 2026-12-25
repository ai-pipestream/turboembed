//! `from` whose own range declined does not lose the range end. A
//! relation word a few words back (`after Monday and from Friday to
//! 2.5 days after friday`) declines the range that starts at `from`.
//! The bare range right after `from` declines there too, so the
//! query step does not read `from` and that range as one open start
//! with no end. Each bound keeps the reading of the standalone
//! mention, and a whole-day twin still forms its range.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn rows(query: &str) -> Vec<Row> {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter_map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { return None };
            Some((filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
        })
        .collect()
}

#[test]
fn from_after_a_relation_phrase_keeps_the_fractional_end() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let friday = ("from Friday".to_string(), Gte, Some(at("2026-07-17T00:00:00")), None);
    let moved =
        ("2.5 days after friday".to_string(), Range, Some(at("2026-07-19T12:00:00")), Some(at("2026-07-19T13:00:00")));
    assert_eq!(
        rows("after Monday and from Friday to 2.5 days after friday"),
        vec![("after Monday".into(), Gte, Some(at("2026-07-21T00:00:00")), None), friday.clone(), moved.clone()],
    );
    assert_eq!(
        rows("by Monday and from Friday to 2.5 days after friday"),
        vec![("by Monday".into(), Lt, None, Some(at("2026-07-21T00:00:00"))), friday.clone(), moved.clone()],
    );
    assert_eq!(
        rows("before noon or from yesterday to half a day ago"),
        vec![
            // An undated clock: seconds into the day.
            ("before noon".into(), Lt, None, Some(12 * 3_600)),
            ("from yesterday".into(), Gte, Some(at("2026-07-13T00:00:00")), None),
            ("half a day ago".into(), Range, Some(at("2026-07-13T12:00:00")), Some(at("2026-07-13T13:00:00"))),
        ],
    );
}

#[test]
fn from_with_no_relation_phrase_before_still_forms_the_range() {
    use QueryComparisonOp::{Gte, Range};
    let range = (
        "from Friday to 2.5 days after friday".to_string(),
        Range,
        Some(at("2026-07-17T00:00:00")),
        Some(at("2026-07-19T13:00:00")),
    );
    assert_eq!(rows("from Friday to 2.5 days after friday"), vec![range.clone()]);
    assert_eq!(
        rows("after Monday, from Friday to 2.5 days after friday"),
        vec![("after Monday".into(), Gte, Some(at("2026-07-21T00:00:00")), None), range],
    );
    assert_eq!(
        rows("after Monday and from Friday to 2 days after friday"),
        vec![
            ("after Monday".into(), Gte, Some(at("2026-07-21T00:00:00")), None),
            (
                "from Friday to 2 days after friday".into(),
                Range,
                Some(at("2026-07-17T00:00:00")),
                Some(at("2026-07-20T00:00:00")),
            ),
        ],
    );
}

#[test]
fn from_before_a_day_start_keeps_the_fractional_end() {
    use QueryComparisonOp::{Gte, Range};
    let after = ("after Monday".to_string(), Gte, Some(at("2026-07-21T00:00:00")), None);
    let moved =
        ("2.5 days after friday".to_string(), Range, Some(at("2026-07-19T12:00:00")), Some(at("2026-07-19T13:00:00")));
    for start in ["from the start of Friday", "from the beginning of Friday"] {
        assert_eq!(
            rows(&format!("after Monday and {start} to 2.5 days after friday")),
            vec![after.clone(), (start.to_string(), Gte, Some(at("2026-07-17T00:00:00")), None), moved.clone()],
        );
    }
    // With no relation phrase before, the range forms.
    assert_eq!(
        rows("from the start of Friday to 2.5 days after friday"),
        vec![(
            "from the start of Friday to 2.5 days after friday".into(),
            Range,
            Some(at("2026-07-17T00:00:00")),
            Some(at("2026-07-19T13:00:00")),
        )],
    );
}
