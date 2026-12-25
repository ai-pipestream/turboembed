//! A Spanish clock before `del` and a digit from 1 to 12 is an hour of
//! that day of the month, not a day of that month in digits (#3753). The
//! digit date still stands without the clock article and where a year
//! follows.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

fn rows(text: &str) -> Vec<(String, TimeKind, String)> {
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, DateTime::parse("2024-01-01T12:00"));
    let mut rows = Vec::new();
    for (i, s) in times.spans.iter() {
        rows.push((text[s.range()].to_owned(), times.get(i).kind, times.get(i).timex.to_string()));
    }
    rows
}

fn row(surface: &str, kind: TimeKind, timex: &str) -> (String, TimeKind, String) {
    (surface.to_owned(), kind, timex.to_owned())
}

#[test]
fn del_and_a_small_digit_after_a_clock_names_the_day() {
    assert_eq!(rows("a las 6 del 1"), [row("6 del 1", TimeKind::DateTime, "XXXX-XX-01T06")]);
    assert_eq!(rows("a las 6 del 12"), [row("6 del 12", TimeKind::DateTime, "XXXX-XX-12T06")]);
    assert_eq!(rows("a la 1 del 2"), [row("1 del 2", TimeKind::DateTime, "XXXX-XX-02T01")]);
    assert_eq!(rows("a las 6:30 del 1"), [row("6:30 del 1", TimeKind::DateTime, "XXXX-XX-01T06:30")]);
    // The day the issue asked to keep.
    assert_eq!(rows("a las 6 del 15"), [row("6 del 15", TimeKind::DateTime, "XXXX-XX-15T06")]);
}

#[test]
fn a_bare_de_after_a_clock_counts_the_next_word() {
    assert_eq!(rows("a las 6 de 2 dosis"), [row("6", TimeKind::Time, "T06")]);
    assert_eq!(rows("a las 6 de 2"), [row("6", TimeKind::Time, "T06")]);
}

#[test]
fn the_digit_date_stands_without_the_clock_article_or_before_a_year() {
    assert_eq!(rows("17 del 11"), [row("17 del 11", TimeKind::Date, "XXXX-11-17")]);
    assert_eq!(rows("el 6 del 1"), [row("6 del 1", TimeKind::Date, "XXXX-01-06")]);
    assert_eq!(rows("el 9 de 8 de 1971"), [row("9 de 8 de 1971", TimeKind::Date, "1971-08-09")]);
    assert_eq!(rows("las 9 de 8 de 1971"), [row("9 de 8 de 1971", TimeKind::Date, "1971-08-09")]);
}
