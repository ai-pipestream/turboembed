pub use turbo_analysis_layers::unit::*;

use crate::lang::unit_pack::{SYMBOLS, Word};

/// Whether `unit` is a physical measure or a currency: the kind a bare
/// number before its word amounts a quantity (`2016 km`), never a time
/// or an age (`2016 uur`, `2016 jaar`).
pub(crate) fn is_measure(unit: Unit) -> bool {
    matches!(
        unit,
        Unit::Length(_)
            | Unit::Area(_)
            | Unit::Volume(_)
            | Unit::Weight(_)
            | Unit::Speed(_)
            | Unit::Information(_)
            | Unit::Rate(Rate::Information(..))
            | Unit::Angle(_)
            | Unit::Frequency(_)
            | Unit::Power(_)
            | Unit::Energy(_)
            | Unit::Temperature(_)
            | Unit::Currency(_)
    )
}

/// Whether `word`, in the lexer's lookup form, names such a unit in
/// `words` or the shared symbols. A single letter stays out: a lone
/// letter after a number is as often an abbreviation, and the query's
/// quantity layer reads it the same way (`> 2016 m` keeps its bound).
pub(crate) fn is_measure_word(words: &'static [Word], word: &str) -> bool {
    word.len() >= 2 && words.iter().chain(SYMBOLS).any(|w| w.word == word && is_measure(w.unit))
}
