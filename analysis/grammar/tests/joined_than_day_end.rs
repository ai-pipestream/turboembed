//! A than-head the comparison tables do not know, spaced or joined by an
//! invisible separator, stays two readings before a moved day end: the
//! duration and the day end read apart (`sooner than 3 days after the
//! end of the day`), because the moved-end guard declines any head
//! words ending in `than`. The plain moved end still moves, recognized
//! comparisons keep their own readings, and ordinary prose is
//! unchanged. The query layer admission relies on this guard.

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
fn an_unrecognized_than_head_stays_two_readings() {
    let two = ["3 days|duration|P3D|", "after the end of the day|datetimerange|2026-07-14|after-end"];
    for text in [
        "sooner than 3 days after the end of the day",
        "rather than 3 days after the end of the day",
        "other than 3 days after the end of the day",
        "no sooner than 3 days after the end of the day",
        "sooner\u{2060}than 3 days after the end of the day",
        "sooner\u{feff}than 3 days after the end of the day",
        "sooner\u{200b}than 3 days after the end of the day",
        "rather\u{2060}than 3 days after the end of the day",
        "other\u{feff}than 3 days after the end of the day",
        "no sooner\u{2060}than 3 days after the end of the day",
    ] {
        assert_eq!(found(text), two, "{text}");
    }
}

#[test]
fn the_moved_end_and_recognized_comparisons_are_unchanged() {
    // The plain moved end still moves into one reading.
    assert_eq!(
        found("3 days after the end of the day"),
        ["3 days after the end of the day|datetime|2026-07-17T23:59:59|"]
    );
    // A recognized than-head keeps its comparison beside the day end.
    assert_eq!(
        found("more than 3 days after the end of the day"),
        ["more than 3 days|duration|P3D|more", "after the end of the day|datetimerange|2026-07-14|after-end"]
    );
    // A duration-rule head the cue table does not know declines the
    // move; the query layer reads its comparison on the duration.
    assert_eq!(
        found("longer than 3 days after the end of the day"),
        ["3 days|duration|P3D|", "after the end of the day|datetimerange|2026-07-14|after-end"]
    );
    // Ordinary prose before the duration does not read as a head.
    assert_eq!(
        found("no meetings 3 days after the end of the day"),
        ["3 days after the end of the day|datetime|2026-07-17T23:59:59|"]
    );
}
