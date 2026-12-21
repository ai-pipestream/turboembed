//! Compare every candidate, including readings that lose selection.
use super::*;
use crate::engine::rule::{exact, node, opt_glued_word, opt_separator, opt_word, word};
use crate::lang::{en::time::ENGLISH_QUERY_TIMES, es::time::SPANISH_QUERY_TIMES, nl::time::DUTCH_QUERY_TIMES};

#[test]
fn optional_items_and_unchecked_forms_never_rule_out_a_match() {
    let dim = Dim(70);
    let mask = continuation(&[opt_glued_word("-"), opt_word("and"), node(dim)]);
    for first in [word_bit("-"), word_bit("and"), category_bit(dim)] {
        assert_ne!(mask & first, 0);
    }
    assert_eq!(continuation(&[opt_word("the")]), 0);
    assert_eq!(continuation(&[exact("M"), node(dim)]), 0);
    assert_eq!(continuation(&[opt_separator(), node(dim)]), 0);
    assert_eq!(continuation(&[word("hasta")]), word_bit("hasta"));
}

#[test]
fn word_index_returns_the_original_rules_in_order() {
    for grammar in grammars() {
        let p = Parser::new(grammar);
        for word in p.by_word.iter().map(|(word, _)| word.as_str()).chain(["", "?", "月", "unlisted"]) {
            let expected = p.by_word.iter().filter(|(k, _)| k == word);
            assert!(p.by_word[p.word_rules(word)].iter().eq(expected), "{} {word}", grammar.name());
        }
    }
}

fn grammars() -> [&'static dyn Grammar; 9] {
    [
        &ENGLISH_QUERY_TIMES,
        &SPANISH_QUERY_TIMES,
        &DUTCH_QUERY_TIMES,
        &crate::ENGLISH_TIMES,
        &crate::SPANISH_TIMES,
        &crate::DUTCH_TIMES,
        &crate::ENGLISH_UNITS,
        &crate::JAPANESE_UNITS,
        &crate::CHINESE_UNITS,
    ]
}

#[test]
fn lookahead_keeps_the_entire_chart_when_reusing_a_parser() {
    for grammar in grammars() {
        let mut filtered = Parser::new(grammar);
        let mut all = Parser::new(grammar);
        all.continuations.fill(0);
        for text in [
            "from July the 15th to the 20th of July 2027",
            "July 31 to 2 pm",
            "july 31 to 2",
            "",
            "del treinta y uno al dos de julio del 2026",
            "lunes > las 3 en punto y < las 5",
            "tussen de 31 en de 2 december",
            "van 8 tot 12 december 2024",
            "31 t / m 2 december",
            "no\u{200b}less than 3 kg",
            "2 M",
            "九百二十三円",
            "三公斤",
            "1",
        ] {
            filtered.parse(text);
            all.parse(text);
            let name = grammar.name();
            assert_eq!(filtered.chart.nodes, all.chart.nodes, "{name} {text}");
            assert_eq!(filtered.chart.kids, all.chart.kids, "{name} {text}");
            for n in &all.chart.nodes {
                assert_eq!(filtered.times.get(&n.value), all.times.get(&n.value), "{name} {text}");
            }
        }
    }
}
