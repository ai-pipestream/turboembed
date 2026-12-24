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

/// Whether the quantity layer keeps a quantity in `unit`: a currency
/// with no conventional currency (`2016 pesos`, `2016 francs`) is
/// dropped on the way to the money layer, so the guard reads its word
/// as no unit either and the signed year keeps its bound, as the query
/// keeps it.
pub(crate) fn quantity_claims(unit: Unit) -> bool {
    unit.currency().is_none_or(|c| c.currency().is_some())
}

/// Whether `word`, in the lexer's lookup form, with the surface `raw`,
/// names such a unit in `words` or the shared symbols, under the same
/// conditions the unit grammar claims the number before it. A single
/// letter stays out: a lone letter after a number is as often an
/// abbreviation, and the query's quantity layer reads it the same way
/// (`> 2016 m` keeps its bound). So does a spelling the grammar reads
/// only with its degree sign (`ok` in `> 2016 ok`, not in `> 2016 ºk`)
/// and a currency the money layer drops for want of a conventional
/// currency.
pub(crate) fn is_measure_word(words: &'static [Word], word: &str, raw: &str) -> bool {
    word.len() >= 2
        && words
            .iter()
            .chain(SYMBOLS)
            .any(|w| w.word == word && is_measure(w.unit) && quantity_claims(w.unit) && w.accepts_spelling(raw))
}
