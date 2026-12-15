//! A holiday possessive written with a right single quotation mark
//! (U+2019) is the same holiday as with a straight apostrophe:
//! `valentine’s day` is `valentine's day`. Reference date Tuesday
//! 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

#[test]
fn curly_apostrophe_holiday_possessives_are_read() {
    let annotator = TimeAnnotator::english();
    let reference = DateTime::parse("2026-07-14T12:00");
    let mut misses = Vec::new();
    for (text, surface, timex) in [
        ("valentine\u{2019}s day", "valentine\u{2019}s day", "XXXX-02-14"),
        ("Valentine\u{2019}s Day", "Valentine\u{2019}s Day", "XXXX-02-14"),
        ("mother\u{2019}s day", "mother\u{2019}s day", "XXXX-05-10"),
        ("father\u{2019}s day", "father\u{2019}s day", "XXXX-06-21"),
        ("patrick\u{2019}s day", "patrick\u{2019}s day", "XXXX-03-17"),
        ("st patrick\u{2019}s day", "st patrick\u{2019}s day", "XXXX-03-17"),
        ("St. Patrick\u{2019}s Day", "St. Patrick\u{2019}s Day", "XXXX-03-17"),
        ("saint patrick\u{2019}s day", "saint patrick\u{2019}s day", "XXXX-03-17"),
        ("new year\u{2019}s day", "new year\u{2019}s day", "XXXX-01-01"),
        ("new year\u{2019}s eve", "new year\u{2019}s eve", "XXXX-12-31"),
        ("gifts for mother\u{2019}s day.", "mother\u{2019}s day", "XXXX-05-10"),
        ("valentine\u{2019}s day 2027", "valentine\u{2019}s day 2027", "2027-02-14"),
        ("next valentine\u{2019}s day", "next valentine\u{2019}s day", "2027-02-14"),
        ("mother\u{2019}s day weekend", "mother\u{2019}s day weekend", "2027-W18-WE"),
        // The straight apostrophe keeps its reading.
        ("valentine's day", "valentine's day", "XXXX-02-14"),
        ("mother's day", "mother's day", "XXXX-05-10"),
        ("new year's eve", "new year's eve", "XXXX-12-31"),
        ("father's day", "father's day", "XXXX-06-21"),
        ("mother's day weekend", "mother's day weekend", "2027-W18-WE"),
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
