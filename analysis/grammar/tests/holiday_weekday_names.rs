//! A weekday inside a holiday's name is no weekday of its own: the
//! `friday` of `black friday` and `good friday`, the `viernes` of
//! `viernes negro` and `viernes santo`, and the `vrijdag` of `goede
//! vrijdag` never read as this week's weekday, with a space or a dash
//! in the name. The dash is the ASCII hyphen, a Unicode hyphen
//! (U+2010), an en dash (U+2013) or an em dash (U+2014). Reference date
//! Tuesday 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, String)> {
    let reference = DateTime::parse("2026-07-14T12:00");
    let times = annotator.find(text, ViewId::SOURCE, reference);
    times.spans.iter().map(|(i, span)| (text[span.range()].to_owned(), times.get(i).timex.to_string())).collect()
}

fn check(annotator: &TimeAnnotator, rows: &[(&str, &[(&str, &str)])]) {
    let mut misses = Vec::new();
    for &(text, want) in rows {
        let want: Vec<(String, String)> =
            want.iter().map(|(surface, timex)| ((*surface).to_owned(), (*timex).to_owned())).collect();
        let got = mentions(annotator, text);
        if got != want {
            misses.push(format!("{text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn a_weekday_inside_a_holiday_name_is_no_weekday() {
    let english = TimeAnnotator::english();
    let mut rows: Vec<(String, Vec<(&str, &str)>)> = vec![
        ("black friday at 9am".to_owned(), vec![("black friday", "XXXX-11-28"), ("9am", "T09")]),
        ("good friday the 13th".to_owned(), vec![("good friday", "XXXX-04-03")]),
    ];
    for dash in ["-", "\u{2010}", "\u{2013}", "\u{2014}"] {
        for name in ["black", "good"] {
            rows.push((format!("{name}{dash}friday"), vec![]));
        }
    }
    let rows: Vec<(&str, &[(&str, &str)])> = rows.iter().map(|(text, want)| (text.as_str(), want.as_slice())).collect();
    check(&english, &rows);
}

#[test]
fn english_holiday_neighbours_keep_their_reading() {
    let english = TimeAnnotator::english();
    check(
        &english,
        &[
            ("black friday", &[("black friday", "XXXX-11-28")]),
            ("good friday", &[("good friday", "XXXX-04-03")]),
            ("Black Friday", &[("Black Friday", "XXXX-11-28")]),
            ("next black friday", &[("next black friday", "2026-11-27")]),
            ("see you black friday", &[("black friday", "XXXX-11-28")]),
            ("friday", &[("friday", "XXXX-WXX-5")]),
            ("good morning friday", &[("morning friday", "XXXX-WXX-5TMO")]),
            ("monday\u{2013}friday", &[("monday\u{2013}friday", "(2026-07-13,2026-07-17,P4D)")]),
            ("the week of labor day", &[("labor day", "XXXX-09-01")]),
        ],
    );
}

#[test]
fn a_weekday_inside_a_spanish_holiday_name_is_no_weekday() {
    let spanish = TimeAnnotator::spanish();
    let mut rows: Vec<(String, Vec<(&str, &str)>)> = vec![
        ("el pr\u{f3}ximo viernes negro".to_owned(), vec![("viernes negro", "XXXX-11-28")]),
        ("pr\u{f3}ximo viernes santo".to_owned(), vec![("viernes santo", "XXXX-04-03")]),
    ];
    for dash in ["-", "\u{2010}", "\u{2013}", "\u{2014}"] {
        for name in ["negro", "santo"] {
            rows.push((format!("viernes{dash}{name}"), vec![]));
        }
    }
    let rows: Vec<(&str, &[(&str, &str)])> = rows.iter().map(|(text, want)| (text.as_str(), want.as_slice())).collect();
    check(&spanish, &rows);
}

#[test]
fn spanish_holiday_neighbours_keep_their_reading() {
    let spanish = TimeAnnotator::spanish();
    check(
        &spanish,
        &[
            ("viernes negro", &[("viernes negro", "XXXX-11-28")]),
            ("viernes santo", &[("viernes santo", "XXXX-04-03")]),
            ("viernes", &[("viernes", "XXXX-WXX-5")]),
            ("viernes 13", &[("viernes 13", "XXXX-WXX-5")]),
            ("viernes negro a las 9", &[("viernes negro", "XXXX-11-28"), ("9", "T09")]),
            ("la semana del d\u{ed}a del trabajo", &[("d\u{ed}a del trabajo", "XXXX-05-01")]),
        ],
    );
}

#[test]
fn a_weekday_inside_a_dutch_holiday_name_is_no_weekday() {
    let dutch = TimeAnnotator::dutch();
    let mut rows: Vec<(String, Vec<(&str, &str)>)> = Vec::new();
    for dash in ["-", "\u{2010}", "\u{2013}", "\u{2014}"] {
        rows.push((format!("goede{dash}vrijdag"), vec![]));
        rows.push((format!("black{dash}friday"), vec![]));
    }
    let rows: Vec<(&str, &[(&str, &str)])> = rows.iter().map(|(text, want)| (text.as_str(), want.as_slice())).collect();
    check(&dutch, &rows);
}

#[test]
fn dutch_holiday_neighbours_keep_their_reading() {
    let dutch = TimeAnnotator::dutch();
    check(
        &dutch,
        &[
            ("goede vrijdag", &[("goede vrijdag", "XXXX-04-03")]),
            ("black friday", &[("black friday", "XXXX-11-28")]),
            ("vrijdag", &[("vrijdag", "XXXX-WXX-5")]),
            ("de week van dag van de arbeid", &[("dag van de arbeid", "XXXX-05-01")]),
        ],
    );
}
