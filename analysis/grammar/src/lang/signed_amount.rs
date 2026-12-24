//! The dash before an amount in the English, Spanish and Dutch unit
//! grammars. Only a dash that touches the amount is a minus (`-5
//! dollars`, `-$5`, `-five kilos`). A dash set off by a space separates,
//! lists or joins a range (`laptop - 500 dollars`, `- 2 pounds of
//! flour`), and the amount after it is positive. Digits take the spaced
//! dash too in a temperature (`- 20 degrees Fahrenheit`) and right after a
//! comparison (`below - 5%`), where the dash has nothing to separate.

use std::sync::OnceLock;

use super::en::rules::{b_neg_sign, minus_opens};
use crate::engine::{Ctx, Dim, Kind, Rule};
use crate::time::comparison::{horizontal_gaps, quote_prefix};
use crate::unit::Unit;
use crate::value::{Quantity, Value};

/// The rules of a unit grammar, made once in `cell`: the number grammar's
/// and then the unit rules. The number grammar reads a sign with a space
/// after it (`- 5.5`); before a unit that dash is no sign, so the sign
/// rules ask for a glued one here, or for a comparison before the dash.
/// A number that stands alone keeps the
/// spaced sign (`x = - 3` is -3, as the number grammar reads it): the
/// same rules make it in `plain`, a dim that goes to the numbers output
/// and that no unit rule takes.
pub(crate) fn unit_rules(
    cell: &'static OnceLock<Vec<Rule>>,
    numbers: &[Rule],
    units: &[Rule],
    plain: Dim,
) -> &'static [Rule] {
    cell.get_or_init(|| {
        let mut rules = [numbers, units].concat();
        let mut spaced = Vec::new();
        for rule in rules.iter_mut().filter(|r| SIGN_RULES.contains(&r.name)) {
            spaced.push(Rule { dim: plain, build: spaced_sign, ..*rule });
            rule.build = glued_sign;
        }
        rules.extend(spaced);
        rules
    })
}

/// The rules of the three number grammars that read `-` and U+2212 before
/// digits.
const SIGN_RULES: [&str; 2] = ["num_neg_sign", "num_neg_minus_sign"];

fn glued_sign(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    if ctx.lexeme(ctx.start + 1).glued || after_comparison(ctx) { b_neg_sign(v, ctx) } else { None }
}

/// Whether the match comes right after a comparison sign, or the last word
/// of a comparison or before a range, on its line: `< - 5%`, `more than -
/// 5%`, `menos de - 5%`, `between - 5% and 5%`. The `>` of a quoted line
/// compares nothing.
fn after_comparison(ctx: &Ctx<'_>) -> bool {
    let Some(p) = ctx.before() else { return false };
    let compares = match ctx.word(p) {
        "than" | "under" | "below" | "above" | "over" | "least" | "most" | "exceeding" | "between" | "from" => true,
        "entre" | "desde" | "dan" | "onder" | "boven" | "tussen" | "vanaf" => true,
        "de" | "que" => p > 0 && matches!(ctx.word(p - 1), "menos" | "mas" | "menor" | "mayor"),
        _ => match ctx.punct(p) {
            Some('>') => !quote_prefix(&ctx.text[..ctx.lexeme(p).start as usize]),
            sign => matches!(sign, Some('<' | '=' | '\u{2264}' | '\u{2265}')),
        },
    };
    compares && horizontal_gaps(ctx, p)
}

fn spaced_sign(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    if ctx.lexeme(ctx.start + 1).glued { None } else { b_neg_sign(v, ctx) }
}

/// An amount a dash can negate. An age is never negative.
pub(crate) fn unsigned(v: &Value) -> bool {
    v.quantity().is_some_and(|q| !q.value().is_negative() && !matches!(q.unit(), Unit::Age(_)))
}

/// `-$5`, `-five dollars`, `-2 million euros`, `-5 dollars and 20 cents`:
/// the whole amount after a glued dash, negated. Digits before a unit take
/// their sign in the number too, to the same value. After a spaced dash
/// only a temperature in digits is negative (`- 20 °C`).
pub(crate) fn b_negated(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    let q = v[0].quantity()?;
    let amount = ctx.lexeme(ctx.start + 1);
    let signed = amount.glued || (amount.kind == Kind::Numeral && matches!(q.unit(), Unit::Temperature(_)));
    (signed && minus_opens(ctx)).then(|| Value::Quantity(Quantity::new(q.value().negated(), q.unit())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Grammar;
    use crate::{DUTCH_UNITS, ENGLISH_UNITS, SPANISH_UNITS};

    #[test]
    fn every_unit_grammar_asks_for_a_glued_sign() {
        for grammar in [&ENGLISH_UNITS as &dyn Grammar, &SPANISH_UNITS, &DUTCH_UNITS] {
            for name in SIGN_RULES {
                let rule = grammar.rules().iter().find(|r| r.name == name && r.dim == crate::lang::en::NUM);
                let rule = rule.unwrap_or_else(|| panic!("{} has no rule {name}", grammar.name()));
                assert!(std::ptr::fn_addr_eq(rule.build, glued_sign as crate::engine::Build), "{name}");
            }
        }
    }
}
