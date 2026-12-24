//! The chart a resolved calendar timestamp leaves behind: its clock
//! part, from the `T` on, is unseeded and rule-free, as the literal is
//! the reading selection keeps (#4878). The calendar date stays on the
//! chart, where readings that start before the literal still need it.
//! An unresolved literal (an invalid field, an embedded token, a window
//! cut short) keeps the chart parse, which supplies the partial readings.

use turbo_analysis::Span;

use super::parse;
use crate::engine::{Dim, Grammar, Parser};
use crate::{DUTCH_TIMES, ENGLISH_TIMES, SPANISH_TIMES};

/// Live chart nodes on lexemes overlapping the byte `range`.
fn live_nodes_inside(parser: &Parser, range: std::ops::Range<usize>) -> usize {
    let lex = parser.lexed();
    let lo = lex.lexemes.partition_point(|l| (l.end as usize) <= range.start);
    let hi = lex.lexemes.partition_point(|l| (l.start as usize) < range.end);
    parser
        .chart()
        .nodes
        .iter()
        .filter(|n| n.dim != Dim::DEAD && (n.start as usize) < hi && (n.end as usize) > lo)
        .count()
}

/// Live chart nodes that start on a lexeme overlapping the byte `range`.
fn live_nodes_starting_inside(parser: &Parser, range: std::ops::Range<usize>) -> usize {
    let lex = parser.lexed();
    let lo = lex.lexemes.partition_point(|l| (l.end as usize) <= range.start);
    let hi = lex.lexemes.partition_point(|l| (l.start as usize) < range.end);
    let inside = |n: &&crate::engine::Node| n.dim != Dim::DEAD && (lo..hi).contains(&(n.start as usize));
    parser.chart().nodes.iter().filter(inside).count()
}

/// Parses `text` and returns the count of live nodes that start inside
/// `stamp`, and the literal's span.
fn count(grammar: &'static dyn Grammar, text: &str, stamp: &str) -> (usize, Span) {
    let mut parser = Parser::new(grammar);
    let literals = parse(&mut parser, text, None);
    assert_eq!(literals.len(), 1, "{text}");
    assert!(literals[0].value.is_some(), "{text}");
    let at = text.find(stamp).unwrap();
    (live_nodes_starting_inside(&parser, at..at + stamp.len()), literals[0].span)
}

#[test]
fn a_resolved_timestamp_leaves_no_chart_nodes_in_its_clock() {
    for text_stamp in [
        ("logs antes de 2026-07-14T15:00 en prod", "T15:00"),
        ("3 días antes de 2026-07-14T15:00", "T15:00"),
        ("after 2026-07-14T15:00:30.125+02:00 end", "T15:00:30.125+02:00"),
        ("2026-07-14T09:30,5Z and so on", "T09:30,5Z"),
    ] {
        for grammar in [&ENGLISH_TIMES as &dyn Grammar, &SPANISH_TIMES, &DUTCH_TIMES] {
            assert_eq!(count(grammar, text_stamp.0, text_stamp.1).0, 0, "{}", text_stamp.0);
        }
    }
}

#[test]
fn the_mention_span_keeps_its_prefixes() {
    let grammar = &SPANISH_TIMES;
    let (_, span) = count(grammar, "logs antes de 2026-07-14T15:00 en prod", "2026-07-14T15:00");
    assert_eq!(span, Span::new(5, 30), "relation prefix stays on the span");
    let (_, span) = count(grammar, "3 días antes de 2026-07-14T15:00", "2026-07-14T15:00");
    assert_eq!(span, Span::new(0, 33), "counted prefix stays on the span");
}

#[test]
fn an_unresolved_timestamp_keeps_its_chart_readings() {
    let mut parser = Parser::new(&SPANISH_TIMES);
    let text = "despues de el 2026-02-30T15:00 en prod";
    let literals = parse(&mut parser, text, None);
    assert_eq!(literals.len(), 1, "{text}");
    assert!(literals[0].value.is_none(), "{text}");
    let at = text.find("2026-02-30").unwrap();
    assert!(live_nodes_inside(&parser, at..at + 16) > 0, "{text}");
    // A window cut short of the minutes parses the calendar prefix on the
    // chart too.
    let mut parser = Parser::new(&SPANISH_TIMES);
    let text = "antes de 2026-07-14T15";
    let literals = parse(&mut parser, text, None);
    assert_eq!(literals.len(), 1, "{text}");
    assert!(literals[0].value.is_none(), "{text}");
    let at = text.find("2026-07-14").unwrap();
    assert!(live_nodes_inside(&parser, at..at + 13) > 0, "{text}");
}
