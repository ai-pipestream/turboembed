//! `st patrick's day`, `st. patrick's day` and `saint patrick's day` are
//! one holiday mention: the `st` or `saint` is inside it, not left out as
//! free text. Reference date Tuesday 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

#[test]
fn saint_patricks_day_is_one_mention() {
    let annotator = TimeAnnotator::english();
    let reference = DateTime::parse("2026-07-14T12:00");
    let mut misses = Vec::new();
    for (text, surface, timex) in [
        ("st patrick's day", "st patrick's day", "XXXX-03-17"),
        ("St Patrick's Day", "St Patrick's Day", "XXXX-03-17"),
        ("St. Patrick's Day", "St. Patrick's Day", "XXXX-03-17"),
        ("saint patrick's day", "saint patrick's day", "XXXX-03-17"),
        ("Saint Patrick's Day parade", "Saint Patrick's Day", "XXXX-03-17"),
        ("plans for st patrick's day.", "st patrick's day", "XXXX-03-17"),
        ("st patrick's day 2027", "st patrick's day 2027", "2027-03-17"),
        ("St. Patrick's Day weekend", "St. Patrick's Day weekend", "2027-W11-WE"),
        ("the weekend of st patrick's day", "the weekend of st patrick's day", "2027-W11-WE"),
        ("last st patrick's day", "last st patrick's day", "2026-03-17"),
        ("next saint patrick's day", "next saint patrick's day", "2027-03-17"),
        ("st\npatrick's day", "st\npatrick's day", "XXXX-03-17"),
        // Neighbours keep their reading.
        ("st patrick", "st patrick", "XXXX-03-17"),
        ("patrick's day", "patrick's day", "XXXX-03-17"),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, reference);
        let got: Vec<(&str, String)> =
            times.spans.iter().map(|(i, span)| (&text[span.range()], times.get(i).timex.to_string())).collect();
        if got != [(surface, timex.to_owned())] {
            misses.push(format!("{text:?}: got {got:?}, want [({surface:?}, {timex:?})]"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
