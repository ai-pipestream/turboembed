//! `a second after 5pm` and `a second before 5pm` are one-second moves,
//! the way `one second after 5pm` and `a minute after 5pm` are (#4059).
//! A standalone `a second` stays an ordinal: `a second opinion` and
//! `a second time` name no duration, and the counted forms do not change.
use turbo_analysis_layers::DateTime;
use turbo_grammar::time::resolve;
use turbo_grammar::{ENGLISH_TIMES, Output, Parser};

/// Each mention as `text|kind|timex|modifier`, with its preferred reading.
fn found(text: &str) -> Vec<String> {
    let now = DateTime::parse("2026-07-14T12:00:00").unwrap();
    let mut parser = Parser::new(&ENGLISH_TIMES);
    parser.parse(text);
    let mut mentions = Vec::new();
    parser.select(text, Output::Time, &mut mentions);
    mentions
        .iter()
        .map(|m| {
            let value = parser.times().get(&m.value).unwrap();
            let resolved = resolve(&value, now).unwrap();
            let alternative = &resolved.alternatives[resolved.preferred];
            format!(
                "{}|{}|{}|{}",
                &text[m.start as usize..m.end as usize],
                resolved.kind.name(),
                alternative.timex,
                resolved.modifier
            )
        })
        .collect()
}

#[test]
fn a_second_before_a_point_is_a_one_second_move() {
    for (text, timex) in
        [("a second after 5pm", "T17:00:01"), ("a second before 5pm", "T16:59:59"), ("a-second after 5pm", "T17:00:01")]
    {
        assert_eq!(found(text), vec![format!("{text}|time|{timex}|")]);
    }
}

#[test]
fn a_second_move_keeps_the_counted_forms() {
    for (text, timex) in [
        ("one second after 5pm", "T17:00:01"),
        ("a minute after 5pm", "T17:01:00"),
        ("one second before 5pm", "T16:59:59"),
    ] {
        assert_eq!(found(text), vec![format!("{text}|time|{timex}|")]);
    }
    assert_eq!(found("2 seconds after 5pm"), vec!["2 seconds after 5pm|time|T17:00:02|"]);
}

#[test]
fn a_second_stays_ordinal_elsewhere() {
    for text in ["wait a second", "a second opinion", "a second time", "a second attempt", "a second"] {
        assert_eq!(found(text), Vec::<String>::new(), "{text}");
    }
}
