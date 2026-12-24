//! A relation word or sign bound whose point is a comma-joined `time,
//! date` before a genuine day range keeps the range whole: the bound
//! keeps only its time of day (`after 3pm, july 1 to july 5` is `after
//! 3pm` plus `july 1 to july 5`, not `after 3pm, july 1` plus `july 5`
//! alone) (#4736). A comma-joined date-time with no range after it keeps
//! its date, and a bare sign before the range is untouched. So is a
//! bound whose time a word or nothing ties to the day (`after 3pm on
//! july 1`), and one before a range that is not selected whole.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

type Row = (String, String, Option<i64>, Option<i64>);

/// Each row's surface, modifier and bounds, read on 2026-07-14.
fn rows(annotator: &TimeAnnotator, text: &str) -> Vec<Row> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let rows = annotator.find(text, ViewId::SOURCE, Some(reference));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let r = rows.get(ix);
            (text[span.range()].to_string(), r.modifier.to_string(), r.start, r.end)
        })
        .collect()
}

/// The bound alone and the whole range, as each reads on its own.
fn bound_then_range(annotator: &TimeAnnotator, bound: &str, range: &str) -> Vec<Row> {
    let mut expected = rows(annotator, bound);
    expected.extend(rows(annotator, range));
    expected
}

#[test]
fn a_relation_bound_keeps_the_whole_range() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        for (text, bound) in [
            ("after 3pm, july 1 to july 5", "after 3pm"),
            ("since 3pm, july 1 to july 5", "since 3pm"),
            ("before 3pm, july 1 to july 5", "before 3pm"),
        ] {
            assert_eq!(rows(&annotator, text), bound_then_range(&annotator, bound, "july 1 to july 5"), "{text}");
        }
    }
}

#[test]
fn a_bare_sign_before_the_range_keeps_it() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        let text = "> 3pm, july 1 to july 5";
        assert_eq!(rows(&annotator, text), bound_then_range(&annotator, "> 3pm", "july 1 to july 5"), "{text}");
    }
}

#[test]
fn a_comma_joined_date_time_without_a_range_keeps_its_date() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        let alone = rows(&annotator, "after 3pm, july 1");
        assert_eq!(alone.len(), 1);
        assert_eq!(alone[0].0, "after 3pm, july 1");
        assert_eq!(alone[0].1, "after");
        let since = rows(&annotator, "since 3pm, july 1");
        assert_eq!(since.len(), 1);
        assert_eq!(since[0].0, "since 3pm, july 1");
        assert_eq!(since[0].1, "since");
    }
}

#[test]
fn an_unbound_time_before_the_range_is_untouched() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        let text = "3pm, july 1 to july 5";
        assert_eq!(rows(&annotator, text), bound_then_range(&annotator, "3pm", "july 1 to july 5"), "{text}");
    }
}

fn english() -> [TimeAnnotator; 2] {
    [TimeAnnotator::english(), TimeAnnotator::english_for_queries()]
}

fn spanish() -> [TimeAnnotator; 2] {
    [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()]
}

fn dutch() -> [TimeAnnotator; 2] {
    [TimeAnnotator::dutch(), TimeAnnotator::dutch_for_queries()]
}

/// The bound's own `time, date` reading can be as long as the range
/// (`3pm, july 1` and `july 1 to 5`) or longer. The bound still keeps
/// its cue, and the range stays whole.
#[test]
fn a_bound_keeps_its_cue_beside_a_short_range() {
    let rows_of = [
        (
            english(),
            vec![
                ("after 3pm, july 1 to 5", "after 3pm", "july 1 to 5"),
                ("after 15:00:30, july 1 to july 5", "after 15:00:30", "july 1 to july 5"),
            ],
        ),
        (
            spanish(),
            vec![
                (
                    "desde las 3 de la tarde, 1 de julio al 5 de julio",
                    "desde las 3 de la tarde",
                    "1 de julio al 5 de julio",
                ),
                (
                    "hasta las 3 de la tarde, 1 de julio al 5 de julio",
                    "hasta las 3 de la tarde",
                    "1 de julio al 5 de julio",
                ),
            ],
        ),
        (dutch(), vec![("na 3 uur 's middags, 1 juli tot 5 juli", "na 3 uur 's middags", "1 juli tot 5 juli")]),
    ];
    for (annotators, cases) in rows_of {
        for annotator in &annotators {
            for &(text, bound, range) in &cases {
                let found = rows(annotator, text);
                assert_eq!(found[0].1, rows(annotator, bound)[0].1, "{text}");
                assert_eq!(found, bound_then_range(annotator, bound, range), "{text}");
            }
        }
    }
}

/// A longer reading takes the range's last day here, so the range is
/// not selected whole and the bound keeps its day and its cue.
#[test]
fn a_range_that_loses_its_last_day_leaves_the_bound_its_day() {
    for annotator in english() {
        for (text, bound, rest) in [
            ("after 3pm, monday to friday, 9am to 5pm", "after 3pm, monday", "friday, 9am to 5pm"),
            ("after 3pm, july 1 to 3 hours later", "after 3pm, july 1", "3 hours later"),
        ] {
            let found = rows(&annotator, text);
            assert_eq!(found[0].1, "after", "{text}");
            assert_eq!(found, bound_then_range(&annotator, bound, rest), "{text}");
        }
    }
}

/// A word between the time and the day, or nothing, ties the time to
/// that day. The bound reads as it does with no range after it.
#[test]
fn a_time_tied_to_its_day_keeps_the_day() {
    let rows_of = [
        (
            english(),
            vec![
                ("after 3pm on july 1 to july 5", "after 3pm on july 1"),
                ("after 3pm tomorrow to friday", "after 3pm tomorrow"),
                ("since 9am yesterday to today", "since 9am yesterday"),
            ],
        ),
        (
            spanish(),
            vec![(
                "desde las 3 de la tarde del 1 de julio hasta el 5 de julio",
                "desde las 3 de la tarde del 1 de julio",
            )],
        ),
        (dutch(), vec![("na 15:00 op 1 juli tot 5 juli", "na 15:00 op 1 juli")]),
    ];
    for (annotators, cases) in rows_of {
        for annotator in &annotators {
            for &(text, bound) in &cases {
                assert_eq!(rows(annotator, text)[0], rows(annotator, bound)[0], "{text}");
            }
        }
    }
}

/// Where the range already stood whole beside the bound, the word that
/// joins them is part of neither.
#[test]
fn a_joining_word_stays_out_of_the_bound() {
    for annotator in english() {
        let text = "after 3pm on monday through friday next week";
        let mut expected = bound_then_range(&annotator, "after 3pm", "monday through friday");
        expected.extend(rows(&annotator, "next week"));
        assert_eq!(rows(&annotator, text), expected, "{text}");
    }
    for annotator in dutch() {
        let text = "voor 15:00 op 1 juli tot en met 5 juli";
        assert_eq!(
            rows(&annotator, text),
            bound_then_range(&annotator, "voor 15:00", "1 juli tot en met 5 juli"),
            "{text}"
        );
    }
}

/// A bound after the range, on its last day or on none, takes nothing
/// from it.
#[test]
fn a_bound_after_the_range_is_untouched() {
    for annotator in english() {
        for (text, range, bound) in [
            ("july 1 to july 5 after 3pm", "july 1 to july 5", "after 3pm"),
            ("july 1 to july 5, after 3pm, july 5", "july 1 to july 5", "after 3pm, july 5"),
        ] {
            assert_eq!(rows(&annotator, text), bound_then_range(&annotator, range, bound), "{text}");
        }
    }
}

/// Days with times of their own are no range of whole days, so the
/// bound keeps its day.
#[test]
fn timed_days_after_the_bound_leave_it_its_day() {
    for annotator in english() {
        let text = "after 3pm, monday 9am to friday 5pm";
        assert_eq!(rows(&annotator, text)[0], rows(&annotator, "after 3pm, monday")[0], "{text}");
    }
}

/// The before-sign bound gives the range its first day back like a
/// relation word. The `=` sign and the article form are not bounds on
/// this grammar: the time and the whole range stand exactly as each
/// reads alone.
#[test]
fn sign_and_article_forms_read_as_they_do_alone() {
    for annotator in english() {
        let text = "< 3pm, july 1 to july 5";
        assert_eq!(rows(&annotator, text), bound_then_range(&annotator, "< 3pm", "july 1 to july 5"), "{text}");
        for text in ["= 3pm, july 1 to july 5", "after the 3pm, july 1 to july 5"] {
            let (bound, range) = text.split_once(", ").unwrap();
            assert_eq!(rows(&annotator, text), bound_then_range(&annotator, bound, range), "{text}");
        }
    }
}

/// The bound keeps only its time inside a larger sentence, and several
/// bounds and ranges pair up in one line, each beside its own range.
#[test]
fn a_bound_inside_a_sentence_and_several_bounds_keep_their_ranges() {
    for annotator in english() {
        let text = "meet after 3pm, july 1 to july 5 please";
        assert_eq!(rows(&annotator, text), bound_then_range(&annotator, "after 3pm", "july 1 to july 5"), "{text}");
        let text = "after 3pm, july 1 to july 5 and before 5pm, july 10 to july 12";
        let mut expected = bound_then_range(&annotator, "after 3pm", "july 1 to july 5");
        expected.extend(bound_then_range(&annotator, "before 5pm", "july 10 to july 12"));
        assert_eq!(rows(&annotator, text), expected, "{text}");
    }
}

/// A weekday range and a year after the range stay whole, and the bound
/// still gives its day back. A valid comma date-time on a weekday with
/// no range after it keeps its date.
#[test]
fn weekday_ranges_a_year_and_a_date_time_control_hold() {
    for annotator in english() {
        let text = "since 3pm, monday to friday";
        assert_eq!(rows(&annotator, text), bound_then_range(&annotator, "since 3pm", "monday to friday"), "{text}");
        let text = "after 3pm, july 1 to july 5, 2026";
        assert_eq!(
            rows(&annotator, text),
            bound_then_range(&annotator, "after 3pm", "july 1 to july 5, 2026"),
            "{text}"
        );
        let alone = rows(&annotator, "after 3pm, monday");
        assert_eq!(alone.len(), 1);
        assert_eq!(alone[0].0, "after 3pm, monday");
    }
}
