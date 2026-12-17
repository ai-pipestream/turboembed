//! Adversarial custom grammars at the public parser boundary.
use std::sync::{
    OnceLock,
    atomic::{AtomicUsize, Ordering},
};
use turbo_grammar::engine::numeral::NumeralStyle;
use turbo_grammar::engine::{Ctx, Dim, Entry, Item, Lexicon, Rule, node, opt_word};
use turbo_grammar::{Grammar, Output, Parser, Value};

const A: Dim = Dim(0);
const B: Dim = Dim(1);
static CALLS: AtomicUsize = AtomicUsize::new(0);

fn guarded_copy(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    // Bound the failing implementation without letting a cyclic grammar exhaust memory.
    assert!(CALLS.fetch_add(1, Ordering::Relaxed) < 100, "same-span derivation did not terminate");
    Some(v[0])
}

struct Custom {
    rules: &'static [Rule],
    numeral: Dim,
    seed: Dim,
    lexicon: OnceLock<Lexicon>,
}

impl Grammar for Custom {
    fn name(&self) -> &'static str {
        "boundary"
    }
    fn lexicon(&self) -> &Lexicon {
        self.lexicon.get_or_init(|| Lexicon::new(&[Entry { word: "a", dim: self.seed, value: 1, flags: 0 }]))
    }
    fn rules(&self) -> &'static [Rule] {
        self.rules
    }
    fn dims(&self) -> u16 {
        2
    }
    fn numeral(&self) -> Dim {
        self.numeral
    }
    fn style(&self) -> NumeralStyle {
        NumeralStyle { mixed_separators: false, space_groups: false, indian_groups: false, decimal_comma: false }
    }
    fn output(&self, _: Dim) -> Option<Output> {
        Some(Output::Number)
    }
}

const fn custom(rules: &'static [Rule], numeral: Dim, seed: Dim) -> Custom {
    Custom { rules, numeral, seed, lexicon: OnceLock::new() }
}

#[test]
fn positive_unary_and_optional_cycles_terminate() {
    static UNARY: Custom =
        custom(&[Rule { name: "loop", dim: A, items: &[node(A)], weight: 1, build: guarded_copy }], A, A);
    static OPTIONAL: Custom = custom(
        &[Rule { name: "optional loop", dim: A, items: &[node(A), opt_word("x")], weight: 1, build: guarded_copy }],
        A,
        A,
    );
    static INDIRECT: Custom = custom(
        &[
            Rule { name: "a to b", dim: B, items: &[node(A)], weight: 1, build: guarded_copy },
            Rule { name: "b to a", dim: A, items: &[node(B)], weight: 1, build: guarded_copy },
        ],
        A,
        A,
    );
    static CHANGING: Custom = custom(
        &[Rule {
            name: "changing loop",
            dim: A,
            items: &[node(A)],
            weight: 1,
            build: |v, ctx| {
                let Value::Term { value, flags } = guarded_copy(v, ctx)? else { return None };
                Some(Value::Term { value: value + 1, flags })
            },
        }],
        A,
        A,
    );
    // An absent separator leaves the span as it is, as an absent optional
    // word does.
    static SEPARATOR: Custom = custom(
        &[Rule { name: "separator loop", dim: A, items: &[node(A), Item::Separator], weight: 1, build: guarded_copy }],
        A,
        A,
    );
    for grammar in [&UNARY, &OPTIONAL, &INDIRECT, &CHANGING, &SEPARATOR] {
        CALLS.store(0, Ordering::Relaxed);
        let mut parser = Parser::new(grammar);
        parser.parse("a");
        assert!(parser.chart().nodes.len() <= 3);
        let first = parser.chart().nodes.clone();
        parser.parse("a");
        assert_eq!(parser.chart().nodes, first);
    }
}

/// A present separator consumes its lexeme, so a rule that reads one
/// after its own node is no same-span cycle: each separator of a run
/// extends the span.
#[test]
fn a_separator_loop_still_reads_each_separator() {
    static SEPARATOR: Custom = custom(
        &[Rule { name: "separator loop", dim: A, items: &[node(A), Item::Separator], weight: 1, build: guarded_copy }],
        A,
        A,
    );
    for (text, end) in [("a\u{2060}", 2), ("a\u{2060}\u{2060}", 3), ("a\u{200b}\u{feff}\u{2060}", 4)] {
        CALLS.store(0, Ordering::Relaxed);
        let mut parser = Parser::new(&SEPARATOR);
        parser.parse(text);
        let longest = parser.chart().nodes.iter().filter(|n| n.start == 0).map(|n| n.end).max();
        assert_eq!(longest, Some(end), "{text:?}");
    }
}

#[test]
fn selection_rejects_offsets_inside_a_different_texts_character() {
    static SIMPLE: Custom = custom(&[], A, A);
    let mut parser = Parser::new(&SIMPLE);
    parser.parse("a");
    let mut mentions = Vec::new();
    parser.select("é", Output::Number, &mut mentions);
    assert!(mentions.is_empty(), "selection returned a split UTF-8 character");
    parser.select("", Output::Number, &mut mentions);
    assert!(mentions.is_empty(), "selection returned an out-of-bounds span");
}

#[test]
#[should_panic(expected = "opens with no item, an optional word or a separator")]
fn constructor_rejects_a_rule_opening_with_a_separator() {
    static BAD: Custom = custom(
        &[Rule { name: "separator first", dim: A, items: &[Item::Separator, node(A)], weight: 0, build: guarded_copy }],
        A,
        A,
    );
    Parser::new(&BAD);
}

#[test]
#[should_panic(expected = "unknown category")]
fn constructor_checks_noninitial_rule_categories() {
    static BAD: Custom = custom(
        &[Rule {
            name: "bad second category",
            dim: A,
            items: &[node(A), node(Dim(2))],
            weight: 0,
            build: guarded_copy,
        }],
        A,
        A,
    );
    Parser::new(&BAD);
}

#[test]
#[should_panic(expected = "unknown category")]
fn constructor_checks_numeral_category() {
    static BAD: Custom = custom(&[], Dim(2), A);
    Parser::new(&BAD);
}

#[test]
#[should_panic(expected = "unknown category")]
fn constructor_checks_lexicon_categories() {
    static BAD: Custom = custom(&[], A, Dim(2));
    Parser::new(&BAD);
}

#[test]
fn selection_checks_equal_length_candidate_boundaries() {
    static SIMPLE: Custom = custom(&[], A, A);
    let mut parser = Parser::new(&SIMPLE);
    parser.parse("a ");
    let mut mentions = Vec::new();
    parser.select("é", Output::Number, &mut mentions);
    assert!(mentions.is_empty());
    parser.select("a ", Output::Number, &mut mentions);
    assert_eq!(mentions.len(), 1);
    parser.parse("");
    mentions.clear();
    parser.select("", Output::Number, &mut mentions);
    assert!(mentions.is_empty());
}
