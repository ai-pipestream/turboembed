//! An unrecognized negated comparative before a moved day end stays
//! two readings: `no fewer 3 days after the end of the day` reads the
//! duration and the day end apart, and its head words stay free.
//! Recognized comparisons refuse the move as before, ordinary `no` /
//! `not` prose is unchanged, and the plain moved end still moves.

use turbo_analysis_layers::DateTime;
use turbo_grammar::time::resolve;
use turbo_grammar::{ENGLISH_TIMES, Output, Parser};

fn found(text: &str) -> Vec<String> {
    let now = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let mut p = Parser::new(&ENGLISH_TIMES);
    p.parse(text);
    let mut ms = Vec::new();
    p.select(text, Output::Time, &mut ms);
    ms.iter()
        .map(|m| {
            let v = p.times().get(&m.value).unwrap();
            let r = resolve(&v, now).unwrap();
            let a = r.alternatives[r.preferred];
            format!("{}|{}|{}|{}", &text[m.start as usize..m.end as usize], r.kind.name(), a.timex, r.modifier)
        })
        .collect()
}

#[test]
fn an_unrecognized_negated_comparative_stays_two_readings() {
    let two = ["3 days|duration|P3D|", "after the end of the day|datetimerange|2026-07-14|after-end"];
    for text in [
        "no fewer 3 days after the end of the day",
        "no lower 3 days after the end of the day",
        "no greater 3 days after the end of the day",
        "not higher 3 days after the end of the day",
        "no larger 3 days after the end of the day",
        "no\u{2060}fewer 3 days after the end of the day",
        "no\u{2060}lower 3 days after the end of the day",
        "no\u{feff}lower 3 days after the end of the day",
        "no\u{200b}lower 3 days after the end of the day",
        "no-lower 3 days after the end of the day",
        "no\u{feff}fewer 3 days after the end of the day",
        "no\u{200b}fewer 3 days after the end of the day",
        "no-fewer 3 days after the end of the day",
        "no\u{2060}greater 3 days after the end of the day",
        "not\u{2060}higher 3 days after the end of the day",
    ] {
        assert_eq!(found(text), two, "{text}");
    }
}

#[test]
fn recognized_comparisons_and_the_plain_moved_end_are_unchanged() {
    // The #3859 moved-end rule still moves a plain duration, and
    // recognized comparisons still refuse beside their own reading.
    assert_eq!(
        found("3 days after the end of the day"),
        ["3 days after the end of the day|datetime|2026-07-17T23:59:59|"]
    );
    assert_eq!(
        found("no less than 3 days after the end of the day"),
        ["no less than 3 days|duration|P3D|since", "after the end of the day|datetimerange|2026-07-14|after-end"]
    );
    assert_eq!(
        found("not more than 3 days after the end of the day"),
        ["not more than 3 days|duration|P3D|until", "after the end of the day|datetimerange|2026-07-14|after-end"]
    );
    // Ordinary `no` / `not` prose keeps its prior reading.
    assert_eq!(
        found("no meetings 3 days after the end of the day"),
        ["3 days after the end of the day|datetime|2026-07-17T23:59:59|"]
    );
    assert_eq!(
        found("no 3 days after the end of the day"),
        ["3 days after the end of the day|datetime|2026-07-17T23:59:59|"]
    );
    // The moved end from `from` and the clipped-portion refusal stand.
    assert_eq!(
        found("3 days from the end of the day"),
        ["3 days from the end of the day|datetime|2026-07-17T23:59:59|"]
    );
    assert_eq!(
        found("3 days after late tomorrow"),
        ["3 days|duration|P3D|", "after late tomorrow|datetimerange|2026-07-15|after-end"]
    );
}
