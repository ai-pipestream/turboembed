//! A comparator head before a length nothing moves is read with it, in
//! documents and in queries (#4811): `no more than 3 days` is at most
//! three days, never the `more than 3 days` inside it, and `at most 3
//! days` keeps its head. An inclusive bound is `Until` or `Since`, as
//! for `<= 3 days` and `>= 3 days`. Reference date 2026-07-14.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::{DateTime, Relation, TimeKind};
use turbo_grammar::TimeAnnotator;

type Row<'a> = (&'a str, Relation, &'a str);

/// The surface, relation and value of every mention, with `*` before the
/// value of a mention that is no length.
fn rows(annotator: &TimeAnnotator, text: &str) -> Vec<(String, Relation, String)> {
    let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    assert_eq!(times.check(), Ok(()), "{text}");
    times
        .spans
        .iter()
        .map(|(i, span)| {
            let m = times.get(i);
            let other = if m.kind == TimeKind::Duration { "" } else { "*" };
            (text[span.range()].to_owned(), m.modifier.relation, format!("{other}{}", m.timex))
        })
        .collect()
}

fn check(annotators: [TimeAnnotator; 2], want: &[(&str, &[Row<'_>])]) {
    let mut failures = Vec::new();
    for (annotator, layer) in annotators.iter().zip(["document", "query"]) {
        for (text, expected) in want {
            let got = rows(annotator, text);
            let same = got.len() == expected.len()
                && got.iter().zip(*expected).all(|(g, e)| (g.0.as_str(), g.1, g.2.as_str()) == *e);
            if !same {
                failures.push(format!("{layer} {text:?}: got {got:?}, want {expected:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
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

/// Every head alone before one length: the whole text is the mention.
fn whole(annotators: [TimeAnnotator; 2], length: &str, timex: &str, heads: &[(&str, Relation)]) {
    let texts: Vec<(String, Relation)> = heads.iter().map(|(head, r)| (format!("{head} {length}"), *r)).collect();
    let rows: Vec<[Row<'_>; 1]> = texts.iter().map(|(text, r)| [(text.as_str(), *r, timex)]).collect();
    let want: Vec<(&str, &[Row<'_>])> = texts.iter().zip(&rows).map(|((t, _), r)| (t.as_str(), &r[..])).collect();
    check(annotators, &want);
}

#[test]
fn an_english_head_is_read_with_its_length() {
    use Relation::{Less, More, Since, Until};
    whole(
        english(),
        "3 days",
        "P3D",
        &[
            ("no more than", Until),
            ("not more than", Until),
            ("no longer than", Until),
            ("not longer than", Until),
            ("no greater than", Until),
            ("not higher than", Until),
            ("not over", Until),
            ("not above", Until),
            ("not exceeding", Until),
            ("at most", Until),
            ("up to", Until),
            ("a maximum of", Until),
            ("max of", Until),
            ("no less than", Since),
            ("not less than", Since),
            ("no fewer than", Since),
            ("not shorter than", Since),
            ("not lower than", Since),
            ("not under", Since),
            ("at least", Since),
            ("a minimum of", Since),
            ("fewer than", Less),
            ("less than", Less),
            ("more than", More),
        ],
    );
}

#[test]
fn a_spanish_head_is_read_with_its_length() {
    use Relation::{Less, More, Since, Until};
    whole(
        spanish(),
        "3 días",
        "P3D",
        &[
            ("no más de", Until),
            ("no mas de", Until),
            ("no ma\u{301}s de", Until),
            ("como máximo", Until),
            ("un máximo de", Until),
            ("máximo de", Until),
            ("no menos de", Since),
            ("al menos", Since),
            ("por lo menos", Since),
            ("como mínimo", Since),
            ("más de", More),
            ("menos de", Less),
        ],
    );
}

#[test]
fn a_dutch_head_is_read_with_its_length() {
    use Relation::{Less, More, Since, Until};
    whole(
        dutch(),
        "3 dagen",
        "P3D",
        &[
            ("niet meer dan", Until),
            ("niet langer dan", Until),
            ("ten hoogste", Until),
            ("hoogstens", Until),
            ("hooguit", Until),
            ("maximaal", Until),
            ("niet minder dan", Since),
            ("niet korter dan", Since),
            ("ten minste", Since),
            ("minstens", Since),
            ("minimaal", Since),
            ("meer dan", More),
            ("langer dan", More),
            ("minder dan", Less),
            ("korter dan", Less),
        ],
    );
}

/// The head takes the whole length in, and what follows keeps its own
/// reading.
#[test]
fn the_rest_of_the_text_keeps_its_readings() {
    use Relation::{After, None as Plain, Since, Until};
    check(
        english(),
        &[
            ("NO MORE THAN 1 hour and 30 minutes", &[("NO MORE THAN 1 hour and 30 minutes", Until, "PT1H30M")]),
            ("at least a year and a half", &[("at least a year and a half", Since, "P1.5Y")]),
            (
                "no more than 3 hours after 5pm",
                &[("no more than 3 hours", Until, "PT3H"), ("after 5pm", After, "*T17")],
            ),
            (
                "no more than 3 days starting tomorrow morning",
                &[("no more than 3 days", Until, "P3D"), ("starting tomorrow morning", Since, "*2026-07-15TMO")],
            ),
            (
                "no more than 3 days starting july 20 2026 morning",
                &[("no more than 3 days", Until, "P3D"), ("starting july 20 2026 morning", Since, "*2026-07-20TMO")],
            ),
            (
                "stays of no less than 2 nights, at most 3 weeks, in 2025",
                &[("no less than 2 nights", Since, "P2D"), ("at most 3 weeks", Until, "P3W"), ("2025", Plain, "*2025")],
            ),
            ("keep it no longer than 30 days after receipt", &[("no longer than 30 days", Until, "P30D")]),
        ],
    );
    check(
        dutch(),
        &[
            ("niet meer dan 3 uur na 17:00", &[("niet meer dan 3 uur", Until, "PT3H"), ("na 17:00", After, "*T17:00")]),
            ("het duurt niet langer dan anderhalf uur", &[("niet langer dan anderhalf uur", Until, "PT1.5H")]),
        ],
    );
    check(
        spanish(),
        &[(
            "se entrega en 2025, no menos de 3 días hábiles",
            &[("2025", Plain, "*2025"), ("no menos de 3 días hábiles", Since, "P3BD")],
        )],
    );
}

/// The words of a negated head can be joined by a hyphen or an invisible
/// separator, as before a moved point.
#[test]
fn a_joined_negated_head_is_one_head() {
    for joint in ["-", "\u{200b}", "\u{2060}", "\u{feff}"] {
        for (annotators, words, length) in [
            (english(), ["no", "more", "than"], "3 days"),
            (english(), ["not", "less", "than"], "3 days"),
            (spanish(), ["no", "más", "de"], "3 días"),
            (dutch(), ["niet", "minder", "dan"], "3 dagen"),
        ] {
            let relation = if matches!(words[1], "more" | "más") { Relation::Until } else { Relation::Since };
            let [a, b, c] = words;
            for text in [
                format!("{a}{joint}{b} {c} {length}"),
                format!("{a} {b}{joint}{c} {length}"),
                format!("{a}{joint}{b}{joint}{c} {length}"),
            ] {
                for annotator in &annotators {
                    assert_eq!(rows(annotator, &text), [(text.clone(), relation, "P3D".to_owned())], "{text:?}");
                }
            }
        }
    }
}

/// A head that bounds a move, a head no rule reads, a negation whose head
/// has the other side, and words that are no head keep what they had.
#[test]
fn other_readings_stay_as_they_were() {
    use Relation::{None as Plain, Since};
    check(
        english(),
        &[
            ("no more than 3 days ago", &[("no more than 3 days ago", Since, "*2026-07-11")]),
            ("at most 3 days ago", &[("at most 3 days ago", Since, "*2026-07-11")]),
            // `longer than` bounds no move.
            ("no longer than 3 days ago", &[("3 days ago", Plain, "*2026-07-11")]),
            // A clock span keeps its length, as after `more than`.
            ("no less than 2 hours starting 5pm", &[("2 hours starting 5pm", Plain, "*(T17,T19:00:00,PT2H)")]),
            // A joined head bounds this move no better than it did.
            ("no\u{2060}more\u{2060}than 3 days after christmas", &[("3 days after christmas", Plain, "*2026-12-28")]),
            ("not at most 3 days", &[("3 days", Plain, "P3D")]),
            ("not a maximum of 3 days", &[("3 days", Plain, "P3D")]),
            ("spread over 3 days", &[("3 days", Plain, "P3D")]),
            ("the show is not over, 3 days left", &[("3 days", Plain, "P3D")]),
            ("no more 3 day trips", &[("3 day", Plain, "P3D")]),
            ("at most\n3 days", &[("3 days", Plain, "P3D")]),
            ("at most, 3 days", &[("3 days", Plain, "P3D")]),
            ("3 days", &[("3 days", Plain, "P3D")]),
        ],
    );
    check(
        dutch(),
        &[
            ("niet meer dan 3 dagen geleden", &[("niet meer dan 3 dagen geleden", Since, "*2026-07-11")]),
            // A part of a month moves no day, and no part reads alone.
            ("niet meer dan 1,5 maand na vandaag", &[]),
            ("niet hooguit 3 uur", &[("3 uur", Plain, "PT3H")]),
            ("niet-hooguit 3 uur", &[("3 uur", Plain, "PT3H")]),
            ("niet\u{2011}hooguit 3 uur", &[("3 uur", Plain, "PT3H")]),
        ],
    );
    check(
        spanish(),
        &[
            ("no al menos 3 días", &[("3 días", Plain, "P3D")]),
            ("hace no más de 3 días", &[("hace no más de 3 días", Since, "*2026-07-11")]),
        ],
    );
}

/// `minder dan 1,5 maand` is no reading of a phrase that is refused whole
/// and says the opposite.
#[test]
fn a_refused_move_leaves_no_inverted_length() {
    check(dutch(), &[("niet minder dan 1,5 maand na vandaag", &[])]);
}

/// A range after the length takes the day a part of a month could not
/// move from, so the head stays on its length there.
#[test]
fn a_range_after_an_inexact_length_leaves_the_head_on_it() {
    use Relation::{None as Plain, Since, Until};
    let range = "*(XXXX-07-01,XXXX-08-15,P45D)";
    check(
        dutch(),
        &[
            (
                "niet meer dan 1,5 maand vanaf 1 juli tot 15 augustus",
                &[("niet meer dan 1,5 maand", Until, "P1.5M"), ("vanaf 1 juli tot 15 augustus", Plain, range)],
            ),
            (
                "niet minder dan 1,5 maand vanaf 1 juli tot 15 augustus",
                &[("niet minder dan 1,5 maand", Since, "P1.5M"), ("vanaf 1 juli tot 15 augustus", Plain, range)],
            ),
            (
                "niet langer dan 1,5 maand vanaf 1 juli tot 15 augustus",
                &[("niet langer dan 1,5 maand", Until, "P1.5M"), ("vanaf 1 juli tot 15 augustus", Plain, range)],
            ),
        ],
    );
}

/// A bound after the length that goes past the day it could move from,
/// with its time of day or in one written word, takes that day too, and
/// so does a day in another paragraph.
#[test]
fn a_bound_past_the_moved_day_leaves_the_head_on_the_length() {
    use Relation::{After, Before, Since, Until};
    let ten = ("na vrijdag om 10 uur", After, "*XXXX-WXX-5T10");
    check(
        dutch(),
        &[
            ("niet meer dan 1,5 maand na vrijdag om 10 uur", &[("niet meer dan 1,5 maand", Until, "P1.5M"), ten]),
            (
                "niet minder dan anderhalve maand na vrijdag om 10 uur",
                &[("niet minder dan anderhalve maand", Since, "P1.5M"), ten],
            ),
            (
                "niet meer dan 3 uur na morgenochtend",
                &[("niet meer dan 3 uur", Until, "PT3H"), ("na morgenochtend", After, "*2026-07-15TMO")],
            ),
            (
                "1,5 tot niet meer dan 3 maanden\n\nVanaf vandaag",
                &[("niet meer dan 3 maanden", Until, "P3M"), ("Vanaf vandaag", Since, "*2026-07-14")],
            ),
        ],
    );
    let instant = ("before 2026-12-25T15:00", Before, "*2026-12-25T15:00");
    check(
        english(),
        &[
            ("no more than 3 days before 2026-12-25T15:00", &[("no more than 3 days", Until, "P3D"), instant]),
            ("not under 1.5 days before 2026-12-25T15:00", &[("not under 1.5 days", Since, "P1.5D"), instant]),
            (
                "at most 1.5 months\n\nafter today",
                &[("at most 1.5 months", Until, "P1.5M"), ("after today", After, "*2026-07-14")],
            ),
        ],
    );
}

/// A head stays on one line, so a length that goes on below it is read
/// whole and plain, never cut after its first part.
#[test]
fn a_head_does_not_cut_a_length_over_two_lines() {
    use Relation::None as Plain;
    check(
        english(),
        &[
            ("no more than 2 days\nand 3 hours", &[("2 days\nand 3 hours", Plain, "P2DT3H")]),
            ("at most 2 days\n1 hour", &[("2 days\n1 hour", Plain, "P2DT1H")]),
            ("no-less-than 1 month\nand a half", &[("1 month\nand a half", Plain, "P1.5M")]),
        ],
    );
    // The query step knows no Dutch `niet` head to put back, so that head
    // keeps the part of the length on its line.
    check(
        dutch(),
        &[
            ("hooguit 2 dagen\nen 3 uur", &[("2 dagen\nen 3 uur", Plain, "P2DT3H")]),
            (
                "niet meer dan 2 dagen\nen 3 uur",
                &[("niet meer dan 2 dagen", Relation::Until, "P2D"), ("3 uur", Plain, "PT3H")],
            ),
        ],
    );
    check(spanish(), &[("no más de 2 días\ny 3 horas", &[("2 días\ny 3 horas", Plain, "P2DT3H")])]);
}

/// A window of a day and a half before a length under its own head reads
/// beside it. With no head the two are one sum.
#[test]
fn a_headed_length_after_a_window_leaves_the_window() {
    use Relation::{None as Plain, Since, Until};
    let last = "*(2026-07-12T12:00:00,2026-07-14T00:00:00,P1.5D)";
    let within = "*(2026-07-14T00:00:00,2026-07-15T12:00:00,P1.5D)";
    check(
        english(),
        &[
            (
                "last 1.5 days and at least 3 hours",
                &[("last 1.5 days", Plain, last), ("at least 3 hours", Since, "PT3H")],
            ),
            (
                "within 1.5 days and no more than 3 hours",
                &[("within 1.5 days", Plain, within), ("no more than 3 hours", Until, "PT3H")],
            ),
            (
                "last 1.5 days and 3 hours",
                &[("last 1.5 days and 3 hours", Plain, "*(2026-07-12T09:00:00,2026-07-14T00:00:00,P1.5DT3H)")],
            ),
        ],
    );
    check(
        spanish(),
        &[(
            "últimos 1,5 días y como máximo 3 horas",
            &[("últimos 1,5 días", Plain, last), ("como máximo 3 horas", Until, "PT3H")],
        )],
    );
    check(
        dutch(),
        &[("laatste 1,5 dag en hooguit 3 uur", &[("laatste 1,5 dag", Plain, last), ("hooguit 3 uur", Until, "PT3H")])],
    );
}

/// Spanish: a point moved past the length, a day part after the bound and
/// a range that opens after the length leave it its head, and a window
/// that takes the length keeps it.
#[test]
fn a_spanish_length_keeps_its_head_beside_what_follows() {
    use Relation::{After, None as Plain, Since, Until};
    let morning = ("después del viernes por la mañana", After, "*XXXX-WXX-5TMO");
    let week = ("a partir del lunes hasta el viernes", Plain, "*(2026-07-13,2026-07-17,P4D)");
    check(
        spanish(),
        &[
            (
                "no más de 1,5 meses después del viernes por la mañana",
                &[("no más de 1,5 meses", Until, "P1.5M"), morning],
            ),
            ("no más de 3h después del viernes por la mañana", &[("no más de 3h", Until, "PT3H"), morning]),
            (
                "no más de 2 h 30 min después del viernes por la mañana",
                &[
                    ("no más de 2 h", Until, "PT2H"),
                    ("30 min después del viernes por la mañana", Plain, "*2026-07-17T08:30:00"),
                ],
            ),
            ("al menos 3 días a partir del lunes hasta el viernes", &[("al menos 3 días", Since, "P3D"), week]),
            (
                "un mínimo de 2 horas siguientes",
                &[("2 horas siguientes", Plain, "*(2026-07-14T00:00:00,2026-07-14T02:00:00,PT2H)")],
            ),
        ],
    );
}

/// A joined comparison must reach the moved day. Like the spaced form,
/// "más de" leaves the outer negation to the query, while "no menos de"
/// states the inclusive lower bound in the grammar itself (#4923).
#[test]
fn joined_spanish_heads_reach_the_day_moved_from_today() {
    use Relation::{After, Since};
    for first in [" ", "-", "\u{200b}", "\u{2060}", "\u{feff}", "–", "֊", "〰"] {
        for last in [" ", "-", "\u{200b}", "\u{2060}", "\u{feff}", "–", "֊", "〰"] {
            for (length, day) in [("3 días", "*2026-07-17"), ("una semana", "*2026-07-21")] {
                let more = format!("más{last}de {length} desde hoy");
                let less = format!("no{first}menos{last}de {length} desde hoy");
                check(
                    spanish(),
                    &[(&format!("no{first}{more}"), &[(&more, After, day)]), (&less, &[(&less, Since, day)])],
                );
            }
        }
    }
}

/// A real range takes the day. A fractional month cannot move it.
#[test]
fn a_joined_spanish_head_stays_on_the_length_when_nothing_moves() {
    use Relation::{None as Plain, Since, Until};
    check(
        spanish(),
        &[
            (
                "no-más-de 3 días desde hoy hasta el viernes",
                &[
                    ("no-más-de 3 días", Until, "P3D"),
                    ("desde hoy hasta el viernes", Plain, "*(2026-07-14,2026-07-17,P3D)"),
                ],
            ),
            (
                "no-menos-de 1,5 meses desde hoy",
                &[("no-menos-de 1,5 meses", Since, "P1.5M"), ("desde hoy", Since, "*2026-07-14")],
            ),
        ],
    );
}

/// A hyphen must touch each word. A separator beside it is not a letter.
#[test]
fn loose_hyphens_do_not_join_a_spanish_move() {
    for head in ["no más- de", "no más -de", "no más\u{2060}-de", "no menos- de", "no menos -de"] {
        let text = format!("{head} 3 días desde hoy");
        check(spanish(), &[(&text, &[("3 días desde hoy", Relation::None, "*2026-07-17")])]);
    }
}
