//! Italian quantity grammar and the number forms needed by its rules.
mod numbers;
mod split;
pub(crate) mod unit;
use crate::engine::{Ctx, Dim, Grammar, Lexicon, Node, NumeralStyle, Output, Rule, WordForms};
use std::sync::OnceLock;
const NUMERAL: Dim = Dim(0);
const WORD: Dim = Dim(1);
const SCALE: Dim = Dim(4);
const NUM: Dim = Dim(6);
const PCT: Dim = Dim(24);
const DIMS: u16 = 25;
struct Italian {
    lexicon: OnceLock<Lexicon>,
}
static ITALIAN: Italian = Italian { lexicon: OnceLock::new() };
impl WordForms for Italian {
    fn split(&self, word: &str, cuts: &mut Vec<u32>) {
        split::split(word, cuts)
    }
    fn folds(&self) -> bool {
        true
    }
}
impl Grammar for Italian {
    fn name(&self) -> &'static str {
        "it"
    }
    fn lexicon(&self) -> &Lexicon {
        self.lexicon.get_or_init(|| Lexicon::new(numbers::ENTRIES))
    }
    fn rules(&self) -> &'static [Rule] {
        numbers::RULES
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
    fn notation(&self) -> turbo_analysis_layers::NumberNotation {
        turbo_analysis_layers::NumberNotation::LatinEu
    }
    fn output(&self, d: Dim) -> Option<Output> {
        match d {
            NUM => Some(Output::Number),
            PCT => Some(Output::Percent),
            _ => None,
        }
    }
    fn keep(&self, _: Output, _: &Node, _: &Ctx<'_>) -> bool {
        true
    }
}
fn counts(ctx: &Ctx<'_>, i: usize) -> bool {
    ctx.lexeme(i).kind == crate::engine::Kind::Numeral
        || ITALIAN.lexicon().lookup(ctx.word(i)).iter().any(|e| matches!(e.dim, WORD | SCALE))
}
