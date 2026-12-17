//! In a document, a bare `day before <date>` or `day after <date>` is the
//! single day next to the date only when no word before `day` takes it:
//! a holiday name that `day` ends (`labor day before july 4`), a picking
//! word one word back (`a rainy day before christmas`) or a picking word
//! joined to `day` by a dash or an invisible separator (`any-day`, also
//! with an en or em dash).
//! Reference date Tuesday 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

/// The surfaces of the mentions found in `text`.
fn surfaces(text: &str) -> Vec<String> {
    let times = TimeAnnotator::english().find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    times.spans.iter().map(|(_, span)| text[span.range()].to_owned()).collect()
}

fn check(rows: &[(&str, &[&str])]) {
    let mut misses = Vec::new();
    for &(text, want) in rows {
        let got = surfaces(text);
        if got != want {
            misses.push(format!("{text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn a_holiday_name_keeps_its_day_in_a_document() {
    check(&[
        ("labor day before july 4", &["labor day", "before july 4"]),
        ("memorial day after christmas", &["memorial day", "after christmas"]),
        ("veterans day before july 4", &["veterans day", "before july 4"]),
        ("independence day before july 4", &["independence day", "before july 4"]),
        ("earth day after christmas", &["earth day", "after christmas"]),
        ("christmas day before new year", &["christmas day", "before new year"]),
        ("christmas day after july 4", &["christmas day", "after july 4"]),
        ("thanksgiving day after christmas", &["thanksgiving", "after christmas"]),
        ("easter day before july 4", &["easter", "before july 4"]),
        ("mother's day before july 4", &["mother's day", "before july 4"]),
        ("father\u{2019}s day after july 4", &["father\u{2019}s day", "after july 4"]),
        ("st patrick's day before july 4", &["st patrick's day", "before july 4"]),
        ("new year's day after christmas", &["new year's day", "after christmas"]),
        ("new years day before july 4", &["new years day", "before july 4"]),
        // Without a holiday name the bare day stands.
        ("day after labor day", &["day after labor day"]),
        ("flights day before christmas", &["day before christmas"]),
    ]);
}

#[test]
fn a_picking_word_one_word_back_keeps_the_day_picked_in_a_document() {
    check(&[
        ("a rainy day before christmas", &["before christmas"]),
        ("any rainy day after christmas", &["after christmas"]),
        ("the last rainy day before christmas", &["before christmas"]),
        ("the second rainy day before christmas", &["before christmas"]),
        ("3 rainy day before christmas", &["before christmas"]),
        ("2nd rainy day after christmas", &["after christmas"]),
        ("the rainy day before christmas", &["day before christmas"]),
        ("my rainy day before christmas", &["day before christmas"]),
    ]);
}

/// A dash or an invisible joiner between the picking word and the word
/// before `day` joins them as it joins a picking word to `day`, so the day
/// stays picked. A clause break is no joiner.
#[test]
fn a_joiner_before_the_word_one_back_keeps_the_day_picked_in_a_document() {
    let mut rows = Vec::new();
    for sep in ["-", " - ", "\u{2013}", " \u{2013} ", "\u{2014}", "\u{ad}", "\u{200b}", "\u{200c}", "\u{200d}"] {
        for word in ["any", "a", "2nd", "3", "second"] {
            rows.push((format!("{word}{sep}rainy day before christmas"), vec!["before christmas".to_owned()]));
            rows.push((format!("{word}{sep}rainy day after christmas"), vec!["after christmas".to_owned()]));
        }
    }
    rows.push(("the-rainy day before christmas".to_owned(), vec!["day before christmas".to_owned()]));
    rows.push(("any, rainy day before christmas".to_owned(), vec!["day before christmas".to_owned()]));
    let rows: Vec<(&str, Vec<&str>)> =
        rows.iter().map(|(text, want)| (text.as_str(), want.iter().map(String::as_str).collect())).collect();
    let rows: Vec<(&str, &[&str])> = rows.iter().map(|(text, want)| (*text, want.as_slice())).collect();
    check(&rows);
}

#[test]
fn a_dash_or_an_invisible_joiner_glues_a_picking_word_in_a_document() {
    let mut rows = Vec::new();
    for sep in ['\u{2010}', '\u{2011}', '\u{2013}', '\u{2014}', '\u{ad}', '\u{200c}', '\u{200d}'] {
        rows.push((format!("any{sep}day before christmas"), vec!["before christmas".to_owned()]));
        rows.push((format!("second{sep}day after christmas"), vec!["after christmas".to_owned()]));
        rows.push((format!("school{sep}day before monday"), vec!["before monday".to_owned()]));
    }
    // A clause break is no joiner, and an en dash after a day of the month
    // is still a range's.
    for (text, want) in [
        ("any, day before christmas", "day before christmas"),
        ("any. Day before christmas", "Day before christmas"),
        ("december 10 \u{2013} day before christmas", "december 10 \u{2013} day before christmas"),
    ] {
        rows.push((text.to_owned(), vec![want.to_owned()]));
    }
    let rows: Vec<(&str, Vec<&str>)> =
        rows.iter().map(|(text, want)| (text.as_str(), want.iter().map(String::as_str).collect())).collect();
    let rows: Vec<(&str, &[&str])> = rows.iter().map(|(text, want)| (*text, want.as_slice())).collect();
    check(&rows);
}
