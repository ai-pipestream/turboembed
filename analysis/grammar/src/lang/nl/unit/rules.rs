use super::*;
use crate::dec::Dec;
use crate::engine::{Build, Item, glued, glued_word, node, node_if, opt_word, word};
use crate::lang::nl::{DOZEN, NEG_WORD, NUM, SCALE};
use crate::unit::{Angle, Area, CurrencyUnit, Generic, Volume};
use crate::value::Quantity;
use lexicon::Words;

const fn r(name: &'static str, dim: Dim, items: &'static [Item], build: Build) -> Rule {
    Rule { name, dim, items, weight: 0, build }
}
fn currency(v: &Value) -> bool {
    matches!(v.unit(), Some(Unit::Currency(_)))
}
fn degree(v: &Value) -> bool {
    v.unit() == Some(Unit::Temperature(Temperature::Degree))
}
fn length(v: &Value) -> bool {
    matches!(v.unit(), Some(Unit::Length(_)))
}
fn two(v: &Value) -> bool {
    v.num().is_some_and(|n| n.value == Dec::from_i64(2))
}
fn three(v: &Value) -> bool {
    v.num().is_some_and(|n| n.value == Dec::from_i64(3))
}
fn minor(v: &Value) -> bool {
    matches!(v.unit(), Some(Unit::Currency(CurrencyUnit::Minor(_) | CurrencyUnit::Generic(Generic::Cent))))
}
fn whole_money(v: &Value) -> bool {
    matches!(v, Value::Quantity(q) if matches!(q.unit(), Unit::Currency(c) if c.has_hundredths()) && (q.value().is_integer() || cny_tenths(*q)) && !q.value().is_negative())
}
/// [`whole_money`] under either sign: `min €5` and `min 5 euro` take
/// their minor unit too (`min €5 en 50 cent`).
fn signed_whole_money(v: &Value) -> bool {
    matches!(v, Value::Quantity(q) if matches!(q.unit(), Unit::Currency(c) if c.has_hundredths()) && (q.value().is_integer() || cny_tenths(*q)))
}
fn amount(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    // The count of prefix money is spent there: `€5 en een half liter`
    // is no 5.5 liters.
    if crate::lang::half_count_is_prefix_money(ctx) {
        return None;
    }
    with_unit(v[0].num()?.value, v[1].unit()?, ctx)
}
fn with_unit(mut value: Dec, unit: Unit, ctx: &Ctx<'_>) -> Option<Value> {
    if matches!(unit, Unit::Age(_)) && value.is_negative() {
        return None;
    }
    let factor = match ctx.word(ctx.end - 1) {
        "ons" => 100,
        "pond" | "ponden" => 500,
        "kwartje" | "kwartjes" => 25,
        "dubbeltje" | "dubbeltjes" => 10,
        "stuiver" | "stuivers" => 5,
        _ => 1,
    };
    value = value.checked_mul(Dec::from_i64(factor))?;
    if ctx.word(ctx.end - 1) == "penni" {
        value = value.shift(-2)?;
    }
    quantity(value, unit)
}
fn non_negative(v: &Value) -> bool {
    v.num().is_some_and(|n| !n.value.is_negative())
}
fn prefix_amount(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    prefix_amount_at(&v[0], &v[1], ctx, ctx.start, false)
}
/// `min € 5`, `negatief €5`: a negation word before prefix money
/// negates it, as it does before the number in `min 5 euro`. `min`
/// right after digits is minutes, so `30 min €45` keeps its price.
fn neg_prefix_amount(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    crate::lang::nl::negation_opens(ctx, ctx.start).then(|| prefix_amount_at(&v[1], &v[2], ctx, ctx.start + 1, true))?
}
fn prefix_amount_at(unit_v: &Value, num_v: &Value, ctx: &Ctx<'_>, at: usize, negated: bool) -> Option<Value> {
    // A half the number took in before a unit of its own is that
    // unit's: `min €5 en een half uur` splits as its word twin does.
    if crate::lang::half_ends_before_own_unit(ctx, "en") {
        return None;
    }
    // A unit right after its own count closes that amount: `10 euro
    // min 5 euro` is no `euro min 5`, as in Spanish subtraction.
    if !negated
        && at + 1 < ctx.end
        && matches!(ctx.word(at + 1), "min" | "negatief")
        && ctx.before().is_some_and(|p| crate::lang::nl::counts(ctx, p))
    {
        return None;
    }
    let w = ctx.word(at);
    let unit = unit_v.unit()?;
    let named = lexicon::WORDS.iter().any(|x| x.word == w && x.unit == unit && x.flags & PREFIX != 0);
    let coded = DUTCH_UNITS.lexicon().lookup(w).iter().any(|e| e.dim == CODE);
    let symbol = matches!(w, "$" | "€" | "£" | "元");
    if !(named || coded || symbol) {
        return None;
    }
    let value = num_v.num()?.value;
    quantity(if negated { value.negated() } else { value }, unit)
}
fn square(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let Unit::Length(l) = v[0].unit()? else { return None };
    Some(Value::Unit(Unit::Area(Area::Square(l))))
}
fn cubic(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let Unit::Length(l) = v[0].unit()? else { return None };
    Some(Value::Unit(Unit::Volume(Volume::Cubic(l))))
}
fn cny_tenths(q: Quantity) -> bool {
    Some(q.unit()) == code_unit("cny") && q.value().shift(1).is_some_and(|n| n.is_integer())
}
fn hundredths(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    // A dozen count ends in its dozen word and counts items, never
    // hundredths: `5 euro en een half dozijn` is 5 euro. A counted
    // minor unit ends in that unit instead and still folds.
    if v.get(2).is_none() && DUTCH.lexicon().lookup(ctx.word(ctx.end - 1)).iter().any(|e| e.dim == DOZEN) {
        return None;
    }
    let Value::Quantity(q) = v[0] else { return None };
    let n = v[1].num()?.value;
    let mut exponent = 2;
    if (ctx.start + 1..ctx.end).any(|i| {
        ctx.lexeme(i).kind == Kind::Numeral
            && ctx.lexeme(i).glued
            && money_token(ctx, i - 1)
            && (ctx.start..i - 1).any(|p| crate::lang::nl::counts(ctx, p))
    }) {
        return None;
    }
    if !n.is_integer() || n.is_negative() {
        return None;
    }
    if let Some(u) = v.get(2) {
        let Unit::Currency(c) = q.unit() else { return None };
        match u.unit()? {
            Unit::Currency(CurrencyUnit::Generic(Generic::Cent)) if c.has_hundredths() => {}
            Unit::Currency(CurrencyUnit::Minor(m))
                if m.major().0.currency() == c.currency() && c.currency().is_some() =>
            {
                exponent = m.major().1 as i32;
            }
            _ => return None,
        }
    } else if ctx.after().is_some_and(|i| {
        DUTCH_UNITS.lexicon().lookup(ctx.word(i)).iter().any(|e| matches!(e.dim, RAW | CODE | TIME | SCALE))
            || DUTCH.lexicon().lookup(ctx.word(i)).iter().any(|e| e.dim == DOZEN)
            || matches!(ctx.word(i), "keer" | "personen" | "half" | "halve")
    }) {
        return None;
    }
    // Hundredths after money a negation word opens do not read the
    // amount back unsigned: `min €5 één cent` is no 5,01 with the `min`
    // left over.
    // A `min` that is minutes (`30 min €5 één cent`) negates nothing.
    if ctx
        .before()
        .is_some_and(|p| matches!(ctx.word(p), "min" | "negatief") && crate::lang::nl::negation_opens(ctx, p))
    {
        return None;
    }
    // The money that word opens takes a named minor unit under its
    // sign instead: `min €5 en 50 cent` is -5,50. No other negative
    // amount takes one.
    let negated = matches!(ctx.word(ctx.start), "min" | "negatief");
    if q.value().is_negative() && !negated {
        return None;
    }
    if n >= Dec::from_i64(1).shift(exponent)? || !q.value().is_integer() && (exponent != 2 || n >= Dec::from_i64(10)) {
        return None;
    }
    let minor = n.shift(-exponent)?;
    quantity(q.value().checked_add(if negated { minor.negated() } else { minor })?, q.unit())
}
fn amount_scale(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let exponent = v[2].term()?.0;
    quantity(v[0].num()?.value.shift(exponent as i32)?, v[1].unit()?)
}
pub(super) const RULES: &[Rule] = &[
    r("nl_unit_word", UNIT, &[node(RAW)], raw::<Words>),
    r("nl_unit_code", UNIT, &[node(CODE)], coded),
    r("nl_unit_code_dollar", UNIT, &[node(CODE), glued_word("$")], coded),
    r("nl_unit_country", UNIT, &[node(COUNTRY), node_if(UNIT, currency)], |v, _| {
        let (_, generic, code) = lexicon::COUNTRIES.get(v[0].term()?.0 as usize)?;
        (v[1].unit()? == Unit::Currency(CurrencyUnit::Generic(*generic))).then(|| Value::Unit(code_unit(code).unwrap()))
    }),
    r("nl_unit_square", UNIT, &[word("vierkante"), node_if(UNIT, length)], square),
    r("nl_unit_square_num", UNIT, &[node_if(UNIT, length), crate::engine::glued_if(NUMERAL, two)], square),
    r("nl_unit_square_symbol", UNIT, &[node_if(UNIT, length), glued_word("²")], square),
    r(
        "nl_unit_square_caret",
        UNIT,
        &[node_if(UNIT, length), glued_word("^"), crate::engine::glued_if(NUMERAL, two)],
        square,
    ),
    r("nl_unit_cubic", UNIT, &[word("kubieke"), node_if(UNIT, length)], cubic),
    r("nl_unit_cubic_num", UNIT, &[node_if(UNIT, length), crate::engine::glued_if(NUMERAL, three)], cubic),
    r("nl_unit_cubic_symbol", UNIT, &[node_if(UNIT, length), glued_word("³")], cubic),
    r("nl_unit_metric", UNIT, &[word("metrische"), node(UNIT)], |v, _| {
        matches!(v[0].unit()?, Unit::Weight(crate::unit::Weight::MetricTon)).then_some(v[0])
    }),
    r("nl_unit_angle", UNIT, &[node_if(UNIT, degree)], |_, _| Some(Value::Unit(Unit::Angle(Angle::Degree)))),
    r("nl_unit_scale", UNIT, &[node_if(UNIT, degree), node(UNIT)], scale),
    r("nl_unit_scale_letter", UNIT, &[node_if(UNIT, degree), node(SCALE_WORD)], letter_scale),
    r("nl_unit_scale_abbr", UNIT, &[node_if(UNIT, degree), word("."), node(SCALE_WORD)], letter_scale),
    r("nl_unit_age_old", UNIT, &[node(UNIT), word("oud")], |v, _| matches!(v[0].unit()?, Unit::Age(_)).then_some(v[0])),
    r("nl_unit_age_life", UNIT, &[node(UNIT), word("leeftijd")], |v, _| {
        matches!(v[0].unit()?, Unit::Age(_)).then_some(v[0])
    }),
    r("nl_unit_rate", UNIT, &[node(UNIT), word("per"), node(TIME)], speed::<Words>),
    r("nl_unit_rate_slash", UNIT, &[node(UNIT), word("/"), node(TIME)], speed::<Words>),
    r("nl_unit_amount", QTY, &[node(NUM), node(UNIT)], amount),
    r("nl_unit_half", QTY, &[word("een"), word("halve"), node(UNIT)], |v, ctx| {
        with_unit(Dec::new(5, 1)?, v[0].unit()?, ctx)
    }),
    r("nl_unit_hyphen", QTY, &[node(NUM), glued_word("-"), glued(UNIT)], amount),
    r("nl_unit_money_before", QTY, &[node_if(UNIT, currency), node(NUM)], prefix_amount),
    r(
        "nl_unit_money_neg_before",
        QTY,
        &[node(NEG_WORD), node_if(UNIT, currency), node_if(NUM, non_negative)],
        neg_prefix_amount,
    ),
    r("nl_unit_money_scale", QTY, &[node(NUM), node_if(UNIT, currency), node(SCALE)], amount_scale),
    r(
        "nl_unit_money_compound",
        QTY,
        &[node_if(QTY, signed_whole_money), opt_word("en"), node(NUM), node_if(UNIT, minor)],
        hundredths,
    ),
    r("nl_unit_money_bare", QTY, &[node_if(QTY, whole_money), opt_word("en"), node(NUM)], hundredths),
    r(
        "nl_unit_money_half",
        QTY,
        &[node_if(QTY, unit_pack::whole_money), word("en"), opt_word("een"), word("half")],
        |v, ctx| unit_pack::money_and_half(v, ctx, "en", DUTCH_UNITS.lexicon(), DUTCH_UNITS.style()),
    ),
    r("nl_unit_money_rate", QTY, &[node(QTY), word("per"), node(TIME)], money_rate::<Words>),
    r("nl_unit_money_rate_slash", QTY, &[node(QTY), word("/"), node(TIME)], money_rate::<Words>),
];
