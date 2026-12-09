use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::{DateTime, Relation, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn reference() -> DateTime {
    DateTime::parse("2026-07-14T00:00").unwrap()
}

type Row = (String, TimeKind, TimeGrain, String, Relation, Option<i64>, Option<i64>);

fn rows(a: &TimeAnnotator, text: &str) -> Vec<Row> {
    let found = a.find(text, ViewId::SOURCE, Some(reference()));
    assert_eq!(found.check(), Ok(()), "{text}");
    found
        .spans
        .iter()
        .map(|(i, s)| {
            let r = found.get(i);
            (text[s.range()].to_owned(), r.kind, r.grain, r.timex.to_owned(), r.modifier.relation, r.start, r.end)
        })
        .collect()
}

fn row(
    text: &str,
    kind: TimeKind,
    grain: TimeGrain,
    timex: &str,
    relation: Relation,
    start: Option<&str>,
    end: Option<&str>,
) -> Row {
    (text.to_owned(), kind, grain, timex.to_owned(), relation, start.map(local), end.map(local))
}

#[test]
fn an_iso_week_date_is_that_week_not_its_year() {
    for a in [TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch()] {
        assert_eq!(
            rows(&a, "2026-W29"),
            [row(
                "2026-W29",
                TimeKind::DateRange,
                TimeGrain::Week,
                "2026-W29",
                Relation::None,
                Some("2026-07-13T00:00"),
                Some("2026-07-20T00:00"),
            )]
        );
        assert_eq!(
            rows(&a, "2026-W01"),
            [row(
                "2026-W01",
                TimeKind::DateRange,
                TimeGrain::Week,
                "2026-W01",
                Relation::None,
                Some("2025-12-29T00:00"),
                Some("2026-01-05T00:00"),
            )]
        );
    }
}

#[test]
fn a_sign_before_an_iso_week_date_binds_at_the_weeks_edges() {
    let a = TimeAnnotator::english();
    for (text, relation, start, end) in [
        ("> 2026-W29", Relation::After, Some("2026-07-20T00:00"), None),
        (">= 2026-W29", Relation::Since, Some("2026-07-13T00:00"), None),
        ("< 2026-W29", Relation::Before, None, Some("2026-07-13T00:00")),
        ("<= 2026-W29", Relation::Until, None, Some("2026-07-20T00:00")),
    ] {
        assert_eq!(
            rows(&a, text),
            [row(text, TimeKind::DateRange, TimeGrain::Week, "2026-W29", relation, start, end)],
            "{text}"
        );
    }
}

#[test]
fn an_iso_week_date_with_a_weekday_is_that_day() {
    let a = TimeAnnotator::english();
    assert_eq!(
        rows(&a, "2026-W29-2"),
        [row(
            "2026-W29-2",
            TimeKind::Date,
            TimeGrain::Day,
            "2026-W29-2",
            Relation::None,
            Some("2026-07-14T00:00"),
            None
        )]
    );
    assert_eq!(
        rows(&a, "2026-W29-7"),
        [row(
            "2026-W29-7",
            TimeKind::Date,
            TimeGrain::Day,
            "2026-W29-7",
            Relation::None,
            Some("2026-07-19T00:00"),
            None
        )]
    );
    assert_eq!(
        rows(&a, "> 2026-W29-2"),
        [row(
            "> 2026-W29-2",
            TimeKind::DateRange,
            TimeGrain::Day,
            "2026-W29-2",
            Relation::After,
            Some("2026-07-14T00:00"),
            None,
        )]
    );
}

#[test]
fn a_week_no_year_has_reserves_the_whole_form() {
    for a in [TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch()] {
        for text in [
            "2026-W54",
            "2026-W00",
            "2019-W53",
            "2026-W29-8",
            "2026-W29-0",
            "> 2026-W54",
            // A glued weekday tail of any length belongs to the weekday
            // form, so an invalid one leaves no week behind.
            "2026-W29-02",
            "2026-W29-22",
            "> 2026-W29-02",
        ] {
            assert_eq!(rows(&a, text), [], "{text}");
        }
    }
}

#[test]
fn plain_years_and_other_iso_dates_are_unchanged() {
    let a = TimeAnnotator::english();
    let year = |text: &str, relation: Relation, start: Option<&str>, end: Option<&str>| {
        row(text, TimeKind::DateRange, TimeGrain::Year, "2026", relation, start, end)
    };
    assert_eq!(rows(&a, "2026"), [year("2026", Relation::None, Some("2026-01-01T00:00"), Some("2027-01-01T00:00"))]);
    assert_eq!(rows(&a, "in 2026"), [year("2026", Relation::None, Some("2026-01-01T00:00"), Some("2027-01-01T00:00"))]);
    assert_eq!(rows(&a, "> 2026"), [year("> 2026", Relation::After, Some("2027-01-01T00:00"), None)]);
    assert_eq!(rows(&a, "< 2026"), [year("< 2026", Relation::Before, None, Some("2026-01-01T00:00"))]);
    assert_eq!(
        rows(&a, "2026-07-14"),
        [row(
            "2026-07-14",
            TimeKind::Date,
            TimeGrain::Day,
            "2026-07-14",
            Relation::None,
            Some("2026-07-14T00:00"),
            None
        )]
    );
}

/// An ISO week date names its own year, so it needs no reference date:
/// without one, the week and the weekday still resolve.
#[test]
fn an_iso_week_date_needs_no_reference_date() {
    for a in [TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch()] {
        for (text, start, end) in
            [("2026-W29", "2026-07-13T00:00", Some("2026-07-20T00:00")), ("2026-W29-2", "2026-07-14T00:00", None)]
        {
            let found = a.find(text, ViewId::SOURCE, None);
            let got: Vec<_> = found
                .spans
                .iter()
                .map(|(i, span)| {
                    let r = found.get(i);
                    (&text[span.range()], r.timex, r.start, r.end)
                })
                .collect();
            assert_eq!(got, [(text, text, Some(local(start)), end.map(local))], "{text}");
        }
    }
}

#[test]
fn dutch_document_keeps_the_week_unsigned() {
    let dutch = TimeAnnotator::dutch();
    assert_eq!(rows(&dutch, "> 2026-W29"), rows(&dutch, "2026-W29"));
}
