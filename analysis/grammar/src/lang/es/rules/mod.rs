//! The Spanish rules and the functions that build their values. Builders
//! that read only values are shared with English
//! (`crate::lang::en::rules`).
//!
//! Children arrive in item order with word items left out.

use turbo_analysis_layers::OrdinalBase;

use crate::dec::Dec;
use crate::engine::{Ctx, Grammar, Item, Kind, Rule, glued, glued_if, glued_word, node, node_if, opt_word, word};
use crate::lang::en::rules as en;
use crate::lang::en::rules::{
    digit_proper_fraction, int, integer, is_num, is_ten, non_negative, non_negative_integer, not_integer, num, ord,
    positive, positive_fraction, positive_integer, pow10, proper_fraction, spelled_only, spelled_positive_fraction,
    term,
};
use crate::value::flag::{DIGITS, PLURAL, SPELLED};
use crate::value::{Num, NumKind, Ordinal, Relative, Value};

use crate::lang::es::lexicon::{ANY_DIGIT, CIEN, ELEVEN, NOUN, TWELVE};
use crate::lang::es::{
    AVO, CLOSED, DEN, DIGSEQ, DOZEN, FRAC_WORD, HUNDREDS, INT, NEG_WORD, NUM, NUMERAL, ONE_PART, ORD, ORD_HUND,
    ORD_SCALE, ORD_SUFFIX, ORD_TENS, ORD_WORD, PCT, REL, REL_WORD, SCALE, SIGN, SIMPLE, SPANISH, TEEN, TENS, TO_END,
    UNIT, VULGAR, menos_negates,
};

mod builders;
use builders::*;

mod table;

pub use table::RULES;

/// In a length, allow the separated spelling `veinte y cinco` alongside
/// `veinticinco`. Only `veinte` among the TEEN words takes a unit. Build the
/// same INT as `treinta y cinco` so hundreds and scales compose normally.
pub(super) const DURATION_TWENTIES: Rule = table::r(
    "int_duration_twenty_unit",
    INT,
    0,
    &[node_if(TEEN, |v| term(v).0 == 20), word("y"), node_if(UNIT, unit_1_to_9)],
    |v, c| {
        // `y` can instead join an hour to its minutes or two range bounds.
        if super::time::after_article(c) || c.before().is_some_and(|i| c.word(i) == "entre") {
            return None;
        }
        let next = c.word(c.after()?);
        let entries = super::SPANISH_TIMES.lexicon().lookup(next);
        (next == "h" || entries.iter().any(|e| matches!(e.dim, super::time::UNIT | SCALE)))
            .then(|| b_tens_unit(v, c))?
    },
);
