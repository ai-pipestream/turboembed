//! Spanish: numbers written in digits (`1.234,56`) or words (`dos mil
//! trescientos cuarenta y siete`, `veintiuna`, `mil millones`), fractions
//! (`tres quintos`, `cinco con un cuarto`, `doscientosavos`), spoken
//! decimals (`siete con cincuenta`), ordinals (`vigésimo primero`,
//! `tresmillonésimo`, `1.º`, `2da`), relative ordinals (`penúltimo`) and
//! percentages (`cien por cien`).
//!
//! The lexer folds accents, so the lexicon and the rules hold folded words
//! (`dieciseis`, `ultimo`), and cuts compound number words into glued
//! pieces (`split`). docs/grammar.md lists what the rules read.

mod lexicon;
mod rules;
mod split;
pub(crate) mod time;
pub use time::day_period::describes_day_period;
pub(crate) mod unit;

pub use time::phrase_end::{CUE_ADVERBS, NEGATIONS, affirms, before_cue_adverbs, compares, negated_word};
pub use time::{SPANISH_TIMES, SpanishTimes};
pub use unit::is_amount_unit_word;

/// Whether `word`, right after `semana santa`, goes on to name a place
/// called for a saint: `santa fe`, `santa cruz`, `santa monica`. Only the
/// names below count, so an adjective or a verb there (`una semana santa
/// tranquila`, `cada semana santa viajamos`) leaves Holy Week alone.
pub fn names_saint_place(word: &str) -> bool {
    const SAINTS: &[&str] = &[
        "ana",
        "barbara",
        "brigida",
        "catalina",
        "cecilia",
        "clara",
        "coloma",
        "cristina",
        "cruz",
        "elena",
        "eugenia",
        "eulalia",
        "fe",
        "ines",
        "isabel",
        "lucia",
        "margarita",
        "maria",
        "marta",
        "monica",
        "olalla",
        "paula",
        "pola",
        "rita",
        "rosa",
        "susana",
        "tecla",
        "teresa",
    ];
    let fold = |c: char| match c.to_lowercase().next().unwrap_or(c) {
        'á' => 'a',
        'é' => 'e',
        'í' => 'i',
        'ó' => 'o',
        'ú' | 'ü' => 'u',
        c => c,
    };
    SAINTS.iter().any(|name| word.chars().map(fold).eq(name.chars()))
}

use std::sync::OnceLock;

use turbo_analysis_layers::NumberNotation;

use crate::engine::{Ctx, Dim, Grammar, Kind, Lexicon, Node, NumeralStyle, Output, Rule, WordForms};
use crate::value::{Value, flag};

// Word classes, one per lexicon category.
pub(crate) const UNIT: Dim = Dim(0);
/// `diez` to `veintinueve`, each one word.
pub(crate) const TEEN: Dim = Dim(1);
pub(crate) const TENS: Dim = Dim(2);
/// `cien`, `ciento`, `doscientos` to `novecientos`.
pub(crate) const HUNDREDS: Dim = Dim(3);
/// `mil`, `millón`, `billón`, with their power of ten.
pub(crate) const SCALE: Dim = Dim(4);
pub(crate) const DOZEN: Dim = Dim(5);
pub(crate) const ORD_WORD: Dim = Dim(6);
pub(crate) const ORD_TENS: Dim = Dim(7);
pub(crate) const ORD_HUND: Dim = Dim(8);
pub(crate) const ORD_SCALE: Dim = Dim(9);
/// A word that names a denominator only: `medio`, `tercio`, `treintavo`.
pub(crate) const FRAC_WORD: Dim = Dim(10);
/// The `-avo` ending cut from a compound.
pub(crate) const AVO: Dim = Dim(11);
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
/// Decimal digits said after `coma` or `con`: `cero tres`, `cincuenta`.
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

/// An ordinal word that names no denominator: `primero`, `segundo`,
/// `tercero` (a third is a `tercio`).
pub(crate) const SIMPLE: u8 = flag::GRAMMAR;
/// A number that takes no smaller part after it: `cien`.
pub(crate) const CLOSED: u8 = flag::GRAMMAR << 1;
/// A fraction said with `un` or `una` as its numerator, which can follow
/// `y` in a mixed number: `cinco y un cuarto`.
pub(crate) const ONE_PART: u8 = flag::GRAMMAR << 2;
/// Relative-ordinal words: what they count from.
pub(crate) const TO_END: u8 = 1;
pub(crate) const TO_CURRENT: u8 = 2;

/// The Spanish grammar.
pub struct Spanish {
    lexicon: OnceLock<Lexicon>,
}

/// The one instance; its lexicon is sorted on first use.
pub static SPANISH: Spanish = Spanish { lexicon: OnceLock::new() };

impl WordForms for Spanish {
    fn folds(&self) -> bool {
        true
    }

    fn split(&self, word: &str, cuts: &mut Vec<u32>) {
        split::split(self.lexicon(), word, cuts);
    }
}

impl Grammar for Spanish {
    fn name(&self) -> &'static str {
        "es"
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

    /// A count before a scale ordinal stands as a number: `dos
    /// millonésimo` holds the number 2.
    fn shadows(&self, ordinal: &Node) -> bool {
        self.rules().get(usize::from(ordinal.rule)).is_none_or(|r| r.name != "ord_scale")
    }
}

/// Whether a candidate stands in its context.
pub(crate) fn keep(rules: &[Rule], output: Output, node: &Node, ctx: &Ctx<'_>) -> bool {
    let before = ctx.before().map(|p| ctx.word(p));
    let one_word = ctx.end - ctx.start == 1;
    match output {
        Output::Number => {
            let word = ctx.word(ctx.start);
            // `por ciento` and `por cien` name a percentage, not a hundred.
            let hundred_of_pct = before == Some("por") && matches!(word, "cien" | "ciento");
            // `un` or `una` before a count is an article: `subieron un 12,5
            // por ciento`. Alone it counts one: `tirate un paso`.
            let article = matches!(word, "un" | "una") && ctx.after().is_some_and(|a| counts(ctx, a));
            !(one_word && (hundred_of_pct || article))
        }
        // `un quinto` and `tres quintos` are fractions; `un primer paso`
        // holds an ordinal.
        Output::Ordinal => match node.value {
            Value::Ordinal(o) if o.has(flag::SPELLED) && !o.has(SIMPLE) => {
                if o.has(flag::PLURAL) && ctx.before().is_some_and(|p| counts(ctx, p)) {
                    return false;
                }
                let after_article = matches!(before, Some("un" | "una"));
                let single = one_word || rules.get(usize::from(node.rule)).is_some_and(|r| r.name == "ord_scale_bare");
                !(after_article && single && ctx.lexeme(ctx.start).kind == Kind::Word)
            }
            _ => true,
        },
        Output::Percent | Output::Quantity | Output::Time => true,
    }
}

/// Whether the lexeme at `i` is a count: digits or a number word.
pub(crate) fn counts(ctx: &Ctx<'_>, i: usize) -> bool {
    ctx.lexeme(i).kind == Kind::Numeral || is_cardinal_word(ctx.word(i))
}

/// Whether one folded word can be part of a spelled cardinal, including
/// the hundreds and scales. The integer rules decide how they combine.
pub fn is_cardinal_word(folded: &str) -> bool {
    SPANISH.lexicon().lookup(folded).iter().any(|e| matches!(e.dim, UNIT | TEEN | TENS | HUNDREDS | SCALE))
}

/// Whether `menos` at lexeme `at` opens a negation: not after another
/// number (`siete menos cuarto`), nor in `al menos`, `lo menos`, `por lo
/// menos`, `cuanto menos`, `cuando menos` (at least), `no menos` (no
/// less than), `ni menos` or `más o menos`, `más menos`, `más y menos`
/// and `más/menos` (about).
pub(crate) fn menos_negates(ctx: &Ctx<'_>, at: usize) -> bool {
    // The word before `menos` is its context only in the same
    // paragraph: an `al` or a `más` in the paragraph before it
    // makes no minimum and no `about` of a `menos` that opens a
    // new one.
    let Some(p) = at.checked_sub(1).filter(|_| ctx.joins_previous(at)) else { return true };
    let more = |i: usize| matches!(ctx.word(i), "más" | "mas" | "ma\u{0301}s");
    let about = more(p)
        || p > 0 && ctx.joins_previous(p) && (matches!(ctx.word(p), "o" | "y") || ctx.is_punct(p, '/')) && more(p - 1);
    !(counts(ctx, p) || matches!(ctx.word(p), "al" | "lo" | "no" | "ni" | "cuanto" | "cuando") || about)
}

/// Whether `raw` is a Spanish ordinal word, including a compound such as
/// `vigesimoprimero` that the lexer splits into ordinal pieces.
pub fn is_ordinal_word(raw: &str) -> bool {
    let folded: String = raw.chars().flat_map(char::to_lowercase).map(crate::engine::fold).collect();
    let lex = SPANISH.lexicon();
    let is_ord = |w: &str| lex.lookup(w).iter().any(|e| matches!(e.dim, ORD_WORD | ORD_TENS | ORD_HUND | ORD_SCALE));
    if is_ord(&folded) {
        return true;
    }
    let mut cuts = Vec::new();
    split::split(lex, &folded, &mut cuts);
    cuts.first().is_some_and(|&at| is_ord(&folded[..at as usize]))
        || cuts.last().is_some_and(|&at| is_ord(&folded[at as usize..]))
}

/// Whether `raw` is a Spanish cardinal number word in the number lexicon,
/// or a split compound starting with one (`doscientosavos`), which the
/// grammar refuses on its first piece.
pub fn is_number_word(raw: &str) -> bool {
    let folded: String = raw.chars().flat_map(char::to_lowercase).map(crate::engine::fold).collect();
    if is_cardinal_word(&folded) {
        return true;
    }
    let mut cuts = Vec::new();
    split::split(SPANISH.lexicon(), &folded, &mut cuts);
    cuts.first().is_some_and(|&at| is_cardinal_word(&folded[..at as usize]))
}

#[cfg(test)]
mod tests;
