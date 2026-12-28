//! The article rules (a relation word or sign takes `the` before its
//! point) leave `the year to date` to the readings it had before them:
//! `since the year to date`, `starting the year to date` and `any time
//! from the year to date` are the year to date, `by the year to date` is
//! the year to date alone, and `before`, `until` and `prior to` bound
//! `the year` (#3736). Reference: 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, Relation};
use turbo_grammar::TimeAnnotator;

fn at(text: &str) -> Option<i64> {
    Some(DateTime::parse(text).unwrap().local_seconds())
}

#[test]
fn the_article_rules_leave_the_year_to_date_alone() {
    use Relation::{Before, None as Plain};
    let english = TimeAnnotator::english();
    let now = DateTime::parse("2026-07-14T00:00");
    let (year, today) = (at("2026-01-01T00:00"), at("2026-07-14T00:00"));
    let to_date = ("to date", Before, None, today);
    for (text, want) in [
        ("since the year to date", vec![("since the year to date", Plain, year, today)]),
        ("starting the year to date", vec![("starting the year to date", Plain, year, today)]),
        ("any time from the year to date", vec![("any time from the year to date", Plain, year, today)]),
        ("by the year to date", vec![("year to date", Plain, year, today)]),
        ("before the year to date", vec![("before the year", Before, None, year), to_date]),
        ("until the year to date", vec![("until the year", Before, None, year), to_date]),
        ("till the year to date", vec![("till the year", Before, None, year), to_date]),
        ("til the year to date", vec![("til the year", Before, None, year), to_date]),
        ("prior to the year to date", vec![("prior to the year", Before, None, year), to_date]),
    ] {
        let rows = english.find(text, ViewId::SOURCE, now);
        let got: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, span)| (&text[span.range()], rows.get(i).modifier.relation, rows.get(i).start, rows.get(i).end))
            .collect();
        assert_eq!(got, want, "{text:?}");
    }
}
