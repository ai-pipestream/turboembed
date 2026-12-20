//! A fraction of a second before a time of day with no date is a move
//! the grammar refuses, so it stays free text, only where the grammar
//! moves the clock by a whole length written in its place. Where a whole
//! length reads apart from the clock, the fraction reads apart too, as
//! its own length beside the clock's bound: written in another language
//! than the relation (`1,5 segundos after 5pm`), after a length it does
//! not join (`0.5 sec, 0.5 secs after 5pm`), or after a paragraph break
//! that ends the move (`1 minute and` then `0.5 secs after 5pm`).

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Eq, Gt, Lt, Range};

type Filter = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>);

/// A time of day as the seconds after midnight its bounds carry.
fn tod(s: &str) -> Option<i64> {
    at(&format!("1970-01-01T{s}"))
}

fn at(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn len(text: &'static str) -> Filter {
    (text, Eq, None, None)
}

fn after(text: &'static str) -> Filter {
    (text, Gt, tod("17:00:00"), None)
}

fn before(text: &'static str) -> Filter {
    (text, Lt, None, tod("17:00:00"))
}

/// A second clock after the relation's: the hour from 7pm.
fn seven() -> Filter {
    ("7pm", Range, tod("19:00:00"), tod("20:00:00"))
}

/// Each query gives the filters and free text wanted in every profile
/// named; every failure is reported at once.
fn check(languages: &[&str], wants: &[(&str, Vec<Filter>, &str)]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(*language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for (query, filters, free) in wants {
            let plan = analyzer.analyze(query).unwrap();
            let got: Vec<_> = plan
                .filters
                .iter()
                .map(|f| match &f.payload {
                    StructuredFilterPayload::Temporal(t) => {
                        (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
                    }
                    _ => (format!("{} (not temporal)", f.surface), f.comparison, None, None),
                })
                .collect();
            let want: Vec<_> = filters.iter().map(|&(s, op, a, b)| (s.to_owned(), op, a, b)).collect();
            if got != want || plan.free_text != *free {
                failures.push(format!(
                    "{language} {query:?}:\n   got {got:?} free {:?}\n  want {want:?} free {free:?}",
                    plan.free_text
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_fraction_reads_apart_where_a_whole_length_moves_no_clock() {
    check(
        &["en", "es", "nl"],
        &[
            // The whole length reads apart, in every profile.
            ("1 minute 2 segundos after 5pm", vec![len("1 minute"), len("2 segundos"), after("after 5pm")], ""),
            ("1 minute 1,5 segundos after 5pm", vec![len("1 minute"), len("1,5 segundos"), after("after 5pm")], ""),
            ("1,5 segundos after 5pm", vec![len("1,5 segundos"), after("after 5pm")], ""),
            ("2 hours 1,5 seg before 5pm", vec![len("2 hours"), len("1,5 seg"), before("before 5pm")], ""),
            ("1 minute, 1,5 seg after 5pm", vec![len("1 minute"), len("1,5 seg"), after("after 5pm")], ""),
            ("0.5 sec, 0.5 secs after 5pm", vec![len("0.5 sec"), len("0.5 secs"), after("after 5pm")], ""),
            // A comma or a dash between the length and the relation.
            ("2 secs, after 5pm", vec![len("2 secs"), after("after 5pm")], ""),
            ("1.5 secs, after 5pm", vec![len("1.5 secs"), after("after 5pm")], ""),
            ("1.5 secs-after 5pm", vec![len("1.5 secs"), after("after 5pm")], ""),
            ("1.5 secs - after 5pm", vec![len("1.5 secs"), after("after 5pm")], ""),
            ("1,5 seg-antes de las 17:00", vec![len("1,5 seg"), before("antes de las 17:00")], ""),
            ("1,5 seg, antes de las 17:00", vec![len("1,5 seg"), before("antes de las 17:00")], ""),
            // A clock going on after the relation's clock.
            ("1.5 secs before 5pm\u{2013}7pm", vec![len("1.5 secs"), before("before 5pm"), seven()], ""),
            ("1.5 secs after 5pm 7pm", vec![len("1.5 secs"), after("after 5pm"), seven()], ""),
            ("1.5 secs before 5pm\u{2013}7", vec![len("1.5 secs"), before("before 5pm")], "7"),
        ],
    );
    let apart = |first: &'static str, second: &'static str| vec![len(first), len(second), after("after 5pm")];
    check(
        &["en"],
        &[
            ("1 minute and\n\n0.5 secs after 5pm", apart("1 minute", "0.5 secs"), ""),
            ("between 0.5 sec and\n\n1.5 secs after 5pm", apart("0.5 sec", "1.5 secs"), ""),
            (
                "1 minuto y\n\n0,5 seg antes de las 17:00",
                vec![len("1 minuto"), len("0,5 seg"), before("antes de las 17:00")],
                "y",
            ),
        ],
    );
    check(
        &["es"],
        &[
            ("1 minute and\n\n0.5 secs after 5pm", apart("1 minute", "0.5 secs"), "and"),
            (
                "1 minuto y\n\n0,5 seg antes de las 17:00",
                vec![len("1 minuto"), len("0,5 seg"), before("antes de las 17:00")],
                "",
            ),
            (
                "1,5 seg antes de 17:00 a 19:00",
                vec![len("1,5 seg"), before("antes de 17:00"), ("19:00", Range, tod("19:00:00"), tod("19:01:00"))],
                "",
            ),
        ],
    );
    check(
        &["nl"],
        &[
            ("1 minute 1,5 seconde after 5pm", apart("1 minute", "1,5 seconde"), ""),
            ("between 0.5 sec and\n\n1.5 secs after 5pm", apart("0.5 sec", "1.5 secs"), "between and"),
            // `binnen` takes a whole length as a window of its own.
            (
                "binnen 2 sec na 17:00",
                vec![("binnen 2 sec", Range, at("2026-07-14T00:00:00"), at("2026-07-14T00:00:02")), after("na 17:00")],
                "",
            ),
            ("binnen 1,5 sec na 17:00", vec![len("1,5 sec"), after("na 17:00")], "binnen"),
            ("1,5 sec-na 17:00", vec![len("1,5 sec"), after("na 17:00")], ""),
            ("1,5 seconde, na 17:00", vec![len("1,5 seconde"), after("na 17:00")], ""),
        ],
    );
}

#[test]
fn a_fraction_stays_free_text_where_a_whole_length_moves_the_clock() {
    let moved = ("2 secs after 5pm", Range, tod("17:00:02"), tod("17:00:03"));
    check(&["en"], &[("1 minute; 2 secs after 5pm", vec![len("1 minute"), moved], "")]);
    check(
        &["en"],
        &[
            ("1 minute; 0.5 secs after 5pm", vec![len("1 minute")], "0.5 secs 5pm"),
            // A line break keeps the move of a whole length.
            ("2 secs\nafter 5pm", vec![("2 secs\nafter 5pm", Range, tod("17:00:02"), tod("17:00:03"))], ""),
            ("1.5 secs\nafter 5pm", vec![], "1.5 secs 5pm"),
        ],
    );
    check(
        &["es"],
        &[
            ("1 minute; 0.5 secs after 5pm", vec![len("1 minute")], "0.5 secs after 5pm"),
            ("0,5 seg, 0,5 seg antes de las 17:00", vec![len("0,5 seg")], "0,5 seg 17 00"),
            ("1 minute 1,5 seg antes de las 17:00", vec![len("1 minute")], "1,5 seg 17 00"),
        ],
    );
    check(&["nl"], &[("1 minuut en\n\n0,5 seconde na 17:00", vec![len("1 minuut")], "0,5 seconde 17 00")]);
    // A plain clock, and a second clock left apart by the whole length's
    // move (`2 secs before 5pm and 7pm`).
    check(
        &["en"],
        &[
            ("1.5 secs before 5pm", vec![], "1.5 secs 5pm"),
            ("1.5 secs before 5pm and 7pm", vec![seven()], "1.5 secs 5pm"),
        ],
    );
    // One amount with a half joined in is no join of two parts: the
    // whole `2 seconds after 5pm` moves the clock.
    check(
        &["en"],
        &[
            ("one and a half seconds after 5pm", vec![], "one half seconds 5pm"),
            ("a second and a half after 5pm", vec![], "second half 5pm"),
        ],
    );
    check(&["es"], &[("un segundo y medio antes de las 17:00", vec![], "segundo medio 17 00")]);
    check(&["nl"], &[("een seconde en een half na 17:00", vec![], "seconde half 17 00")]);
}
