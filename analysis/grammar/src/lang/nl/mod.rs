//! Dutch: numbers written in digits (`1.234,56`) or words, compounds
//! included (`tweeëntwintig`, `driehonderdvijftig`, `vijfentwintighonderd`),
//! fractions (`drie vijfde`, `driekwart`, `tweeënhalf`, `anderhalf`),
//! spoken decimals (`vijf komma vijf`), ordinals (`eerste`,
//! `honderdvijfentwintigste`, `1ste`, `11e`), relative ordinals
//! (`voorlaatste`, `twee na laatste`) and percentages (`twintig procent`).
//!
//! The lexer folds accents, so the lexicon and the rules hold folded words
//! (`een` for `één`, `en` for `ën`), and cuts compound number words into
//! glued pieces (`split`). docs/grammar.md lists what the rules read.

mod lexicon;
mod rules;
mod split;
pub(crate) mod time;
pub(crate) mod unit;
pub use unit::{DUTCH_UNITS, DutchUnits};

pub use time::{DUTCH_TIMES, DutchTimes};

use std::sync::OnceLock;

use turbo_analysis_layers::NumberNotation;

use crate::engine::{Ctx, Dim, Grammar, Lexicon, Node, NumeralStyle, Output, Rule, WordForms};
use crate::value::{Value, flag};

// Word classes, one per lexicon category.
pub(crate) const UNIT: Dim = Dim(0);
pub(crate) const TEEN: Dim = Dim(1);
pub(crate) const TENS: Dim = Dim(2);
pub(crate) const HUNDRED: Dim = Dim(3);
pub(crate) const SCALE: Dim = Dim(4);
/// `dozijn` and `gros`, with the size of the group.
pub(crate) const DOZEN: Dim = Dim(5);
/// `anderhalf`: one and a half.
pub(crate) const ONE_HALF: Dim = Dim(6);
pub(crate) const ORD_WORD: Dim = Dim(7);
pub(crate) const ORD_TENS: Dim = Dim(8);
pub(crate) const ORD_SCALE: Dim = Dim(9);
/// `half`, `halve`, `kwart`: a denominator only.
pub(crate) const FRAC_WORD: Dim = Dim(10);
pub(crate) const PCT_WORD: Dim = Dim(11);
pub(crate) const NEG_WORD: Dim = Dim(12);
pub(crate) const REL_WORD: Dim = Dim(13);
pub(crate) const VULGAR: Dim = Dim(14);
pub(crate) const ORD_SUFFIX: Dim = Dim(15);
// What the rules build.
pub(crate) const NUMERAL: Dim = Dim(16);
/// An integer that can still take part in a larger one.
pub(crate) const INT: Dim = Dim(17);
/// A finished number: the numbers output.
pub(crate) const NUM: Dim = Dim(18);
/// The denominator of a spelled fraction.
pub(crate) const DEN: Dim = Dim(19);
/// Digits said after `komma`.
pub(crate) const DIGSEQ: Dim = Dim(20);
/// A run of `+` and `-` before an exponent.
pub(crate) const SIGN: Dim = Dim(21);
pub(crate) const ORD: Dim = Dim(22);
pub(crate) const REL: Dim = Dim(23);
pub(crate) const PCT: Dim = Dim(24);
const _: () = {
    use crate::lang::en;
    assert!(NUM.0 == en::NUM.0 && ORD.0 == en::ORD.0 && REL.0 == en::REL.0 && PCT.0 == en::PCT.0);
};
pub(crate) const DIMS: u16 = 25;

/// An ordinal word that names no denominator: `eerste`.
pub(crate) const SIMPLE: u8 = flag::GRAMMAR;
/// An ordinal glued to a word before it, as in `honderdachtste`: no
/// denominator of a fraction, which stands apart (`drie vijfde`).
pub(crate) const GLUED: u8 = flag::GRAMMAR << 1;
/// A fraction said as a ratio: `een op de drie`.
pub(crate) const RATIO: u8 = flag::GRAMMAR << 2;
/// Relative-ordinal words: what they count from.
pub(crate) const TO_END: u8 = 1;
pub(crate) const TO_CURRENT: u8 = 2;

/// Words after which a lone `een` or `één` is a pronoun, not a number:
/// `de een`, `die ene`.
const DETERMINERS: &[&str] = &["de", "die", "deze", "dat", "het", "elke", "ieder", "iedere", "welke", "geen"];

/// The Dutch grammar.
pub struct Dutch {
    lexicon: OnceLock<Lexicon>,
}

/// The one instance; its lexicon is sorted on first use.
pub static DUTCH: Dutch = Dutch { lexicon: OnceLock::new() };

impl WordForms for Dutch {
    fn folds(&self) -> bool {
        true
    }

    fn split(&self, word: &str, cuts: &mut Vec<u32>) {
        split::split(self.lexicon(), word, cuts);
    }
}

impl Grammar for Dutch {
    fn name(&self) -> &'static str {
        "nl"
    }

    fn lexicon(&self) -> &Lexicon {
        self.lexicon.get_or_init(|| Lexicon::new(lexicon::ENTRIES))
    }

    fn rules(&self) -> &'static [Rule] {
        rules::RULES
    }

    fn dims(&self) -> u16 {
        DIMS
    }

    fn numeral(&self) -> Dim {
        NUMERAL
    }

    fn style(&self) -> NumeralStyle {
        NumeralStyle { mixed_separators: true, space_groups: true, indian_groups: false, decimal_comma: true }
    }

    fn words(&self) -> &dyn WordForms {
        self
    }

    fn notation(&self) -> NumberNotation {
        NumberNotation::LatinEu
    }

    fn output(&self, dim: Dim) -> Option<Output> {
        crate::lang::en::number_output(dim)
    }

    fn keep(&self, output: Output, node: &Node, ctx: &Ctx<'_>) -> bool {
        keep(self.rules(), output, node, ctx)
    }

    /// A count before a scale ordinal stands as a number: `drie
    /// biljoenste` also reads as three trillionths.
    fn shadows(&self, ordinal: &Node) -> bool {
        self.rules().get(usize::from(ordinal.rule)).is_none_or(|r| r.name != "ord_scale")
    }
}

/// Whether the lone word of a match is `een` written without accents: the
/// article, where `één` is the number.
pub(crate) fn plain_een(ctx: &Ctx<'_>) -> bool {
    ctx.end - ctx.start == 1 && ctx.word(ctx.start) == "een" && ctx.raw(ctx.start).eq_ignore_ascii_case("een")
}

/// Whether a candidate stands in its context.
pub(crate) fn keep(rules: &[Rule], output: Output, node: &Node, ctx: &Ctx<'_>) -> bool {
    let before = ctx.before().map(|p| ctx.word(p));
    match output {
        // `een` is the article; `één` is a number unless a determiner
        // makes it a pronoun (`de één`).
        Output::Number => {
            let lone_one = ctx.end - ctx.start == 1 && ctx.word(ctx.start) == "een";
            !(plain_een(ctx) || lone_one && before.is_some_and(|b| DETERMINERS.contains(&b)))
        }
        Output::Ordinal => match node.value {
            // `vijfden` is a denominator, never a position.
            Value::Ordinal(o) if o.has(flag::PLURAL) => false,
            // `een miljoenste` is a fraction.
            Value::Ordinal(_) => {
                let name = rules.get(usize::from(node.rule)).map_or("", |r| r.name);
                let one_scale = name == "ord_scale" && ctx.end - ctx.start == 2 && ctx.word(ctx.start) == "een";
                !(one_scale || name == "ord_scale_bare" && before == Some("een"))
            }
            _ => true,
        },
        Output::Percent | Output::Quantity | Output::Time => true,
    }
}

/// Whether the lexeme at `i` is a count: digits or a number word.
pub(crate) fn counts(ctx: &Ctx<'_>, i: usize) -> bool {
    ctx.lexeme(i).kind == crate::engine::Kind::Numeral
        || DUTCH.lexicon().lookup(ctx.word(i)).iter().any(|e| matches!(e.dim, UNIT | TEEN | TENS | HUNDRED | SCALE))
}

/// Whether the negation word at lexeme `at` opens a negation. `min`
/// right after digits is minutes, never a sign: `10 min 5 euro` and
/// `massage 30 min €45` are a length and an amount, and a dash glued
/// between the digits and `min` says the same (`30-min €45`). After a
/// number word it still negates (`twintig min 5 euro en een half`).
/// In `plus of min` it is a tolerance, and beside a maximum in the
/// same clause it is the minimum of that range (`min €20 max €50`,
/// `max €50, min €20`), never a negative amount.
pub(crate) fn negation_opens(ctx: &Ctx<'_>, at: usize) -> bool {
    if ctx.word(at) != "min" {
        return true;
    }
    // The words right before `min` are its context only in the same
    // paragraph: digits or a tolerance in the paragraph before it
    // make no minutes and no tolerance of a `min` that opens a new
    // one, as `maximum_beside` already stops at the break.
    let joined = ctx.joins_previous(at);
    // The count of prefix money is no count of minutes, so a
    // temperature after a price keeps its sign: `max €200 min 18
    // graden` is -18 degrees, as in `max 200 euro min 18 graden`.
    // The amount's kind is read only when digits stand where the
    // minutes reading looks for them, as it decides nothing else.
    let numeral = |i: usize| ctx.lexeme(i).kind == crate::engine::Kind::Numeral;
    let digits_before = joined
        && (at.checked_sub(1).is_some_and(numeral)
            || at >= 2 && ctx.is_punct(at - 1, '-') && ctx.lexeme(at - 1).glued && numeral(at - 2));
    let degrees = digits_before && amount_kind(ctx, at) == Some(SignedKind::Degrees);
    let priced = |i: usize| degrees && i >= 1 && unit::money_token(ctx, i - 1);
    let digits = |i: usize| numeral(i) && !priced(i);
    let after_digits = joined
        && (at.checked_sub(1).is_some_and(digits)
            || at >= 2 && ctx.is_punct(at - 1, '-') && ctx.lexeme(at - 1).glued && digits(at - 2));
    let tolerance = joined
        && (at >= 1 && ctx.word(at - 1) == "plus"
            || at >= 2
                && ctx.joins_previous(at - 1)
                && (matches!(ctx.word(at - 1), "of" | "en") || ctx.is_punct(at - 1, '/'))
                && ctx.word(at - 2) == "plus");
    // A bound word right before `min` bounds the signed amount
    // itself: `max min 18 graden` is at most -18 and `minimaal min
    // 5 graden` at least -5, whatever maximum stands elsewhere.
    let bounded = joined
        && at >= 1
        && matches!(
            ctx.word(at - 1),
            "max" | "maximaal" | "maximum" | "hoogstens" | "hooguit" | "minimaal" | "minstens" | "minste"
        );
    !(after_digits || tolerance || !bounded && maximum_beside(ctx, at))
}

/// Whether a maximum word stands in the same clause as lexeme `at`,
/// within a few lexemes on either side: the scan stops at a sentence
/// end or a paragraph break, not at a comma or a slash. A signed
/// scale (a temperature, an amount of money) keeps its sign beside
/// a maximum of another kind, so `min 18 graden max 3 maanden`
/// stays -18 degrees: only a maximum of the same kind makes `min`
/// the minimum of its range. For any other amount a maximum beside
/// it still does, so `min 100 m2 max 300000 euro` stays a minimum.
/// Beside money, `tot 1500 euro` and `minder dan 100 euro` are a
/// maximum too: `huur tot 1500 euro min €800` subtracts nothing, and
/// so it is between any two currencies (`tot 1500 gulden min €800`).
fn maximum_beside(ctx: &Ctx<'_>, at: usize) -> bool {
    const MAXIMA: &[&str] = &["max", "maximaal", "maximum", "hoogstens", "hooguit"];
    let sentence_end = |i: usize| ctx.punct(i).is_some_and(|c| matches!(c, '.' | ';' | '?' | '!'));
    let forward = (at + 1..(at + 13).min(ctx.lexed.len())).take_while(|&i| ctx.joins_previous(i) && !sentence_end(i));
    let backward = (at.saturating_sub(12)..at).rev().take_while(|&i| ctx.joins_previous(i + 1) && !sentence_end(i));
    // The amount's own kind is read at most once, and only once a
    // word that could cap it stands in the window: with no such
    // word it decides nothing.
    let kind = std::cell::OnceCell::new();
    let kind_of = || *kind.get_or_init(|| amount_kind(ctx, at));
    let caps = |i: usize| {
        let w = ctx.word(i);
        MAXIMA.contains(&w)
            || (matches!(w, "tot" | "onder" | "beneden" | "minder" | "goedkoper")
                || w == "meer" && i > 0 && ctx.joins_previous(i) && ctx.word(i - 1) == "niet")
                && kind_of() == Some(SignedKind::Money)
    };
    forward.chain(backward).any(|i| {
        caps(i) && {
            let kind = kind_of();
            kind.is_none() || amount_kind(ctx, i) == kind
        }
    })
}

/// The amounts a sign fits, which keep it beside a maximum of another
/// kind.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SignedKind {
    /// A temperature, in every scale and spelling (`gr`, `°`).
    Degrees,
    /// Money, in every currency.
    Money,
}

/// The kind of the amount a bound word at lexeme `bound` opens, by
/// its unit or currency in the unit lexicon: counts are skipped, in
/// digits or words, and so is the country of a currency (`5 canadese
/// dollar`). An amount of anything else has none, and neither has one
/// that a clause end or another bound word cuts before its unit.
fn amount_kind(ctx: &Ctx<'_>, bound: usize) -> Option<SignedKind> {
    for i in bound + 1..(bound + 9).min(ctx.lexed.len()) {
        match ctx.word(i) {
            "en" | "een" | "half" | "halve" | "komma" | "de" | "dan" => continue,
            "min" | "max" | "maximaal" | "maximum" | "minimaal" | "minstens" | "hoogstens" | "hooguit" => {
                return None;
            }
            _ => {}
        }
        let kind = unit::signed_kind(ctx, i);
        if kind.is_some() {
            return kind;
        }
        if ctx.lexeme(i).kind == crate::engine::Kind::Punct || !counts(ctx, i) && !unit::country(ctx, i) {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests;
