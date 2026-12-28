use super::*;
use crate::dec::Dec;
use crate::engine::{Build, Item, glued, glued_word, node, node_if, opt_word, word};
use crate::lang::nl::{DOZEN, NEG_WORD, NUM, SCALE};
use crate::lang::signed_amount::{b_negated, unsigned};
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
    // A bare `min` before a whole amount of word money is its
    // minimum, as before prefix money: `huur min 500 euro per
    // maand` signs nothing. Only a half or a named minor unit of
    // the amount itself, or a subtraction after a first amount,
    // carries its sign. A decimal amount keeps the sign its halved
    // twin has (`min 3,5 euro per uur` reads as `min 3 euro en een
    // half per uur`).
    let value = v[0].num()?.value;
    if value.is_negative()
        && value.is_integer()
        && matches!(v[1].unit()?, Unit::Currency(_))
        && !min_signs_word_money(ctx)
    {
        return None;
    }
    with_unit(value, v[1].unit()?, ctx)
}

/// Whether the word at lexeme `i` names a minor unit of money, by
/// the lexicon entry of its word: every word of `lexicon::WORDS`
/// stands there as a RAW entry indexing it, as in `money_token`.
fn minor_word(ctx: &Ctx<'_>, i: usize) -> bool {
    DUTCH_UNITS.lexicon().lookup(ctx.word(i)).iter().any(|e| {
        e.dim == RAW
            && matches!(
                crate::lang::unit_pack::word::<lexicon::Words>(e.value).expect("a unit word entry").unit,
                Unit::Currency(CurrencyUnit::Minor(_) | CurrencyUnit::Generic(Generic::Cent))
            )
    })
}

/// Whether a named minor unit follows lexeme `at`: `50 cent`, with
/// an `en` before the count allowed (`en 50 cent`, `één cent`).
fn named_minor_after(ctx: &Ctx<'_>, at: usize) -> bool {
    let len = ctx.lexed.len();
    let count = at + usize::from(at < len && ctx.word(at) == "en");
    count + 1 < len && crate::lang::nl::counts(ctx, count) && minor_word(ctx, count + 1)
}

/// Whether a half of the money itself follows the unit ending at
/// lexeme `at` (`5 euro en een half`), and not a half of what
/// follows (`en een half uur`).
fn money_half_after(ctx: &Ctx<'_>, at: usize) -> bool {
    let len = ctx.lexed.len();
    if at >= len || ctx.word(at) != "en" {
        return false;
    }
    let mut half = at + 1;
    if half < len && ctx.word(half) == "een" {
        half += 1;
    }
    half < len
        && matches!(ctx.word(half), "half" | "halve")
        && !crate::lang::half_ends_before_own_unit(&Ctx { end: half + 1, ..*ctx }, "en")
}

/// Whether `min` at the start of a match of word money is its sign:
/// in a subtraction after a first amount (`10 euro min 5 euro`),
/// before a count that holds a half (`min vijf en een half euro`),
/// or before an amount its own half or named minor unit follows.
fn min_signs_word_money(ctx: &Ctx<'_>) -> bool {
    if ctx.word(ctx.start) != "min" {
        return true;
    }
    if (ctx.start + 1..ctx.end).any(|i| matches!(ctx.word(i), "half" | "halve")) {
        return true;
    }
    if named_minor_after(ctx, ctx.end) || money_half_after(ctx, ctx.end) {
        return true;
    }
    amount_before_min(ctx)
}

/// Whether a first amount of money stands right before the `min` at
/// the start of this match, so the match is a subtraction after it:
/// a count before its currency (`10 euro min ...`) or a currency
/// sign or code before its count (`€ tien min ...`). Neither gap
/// may cross a paragraph break or a skipped address, as in
/// `maximum_beside`: a `min` that opens a new paragraph is its
/// minimum, never a subtraction from the paragraph before it.
fn amount_before_min(ctx: &Ctx<'_>) -> bool {
    // A currency before or after its count: a currency word after its
    // count (`10 euro`) needs no prefix flag, unlike in `money_token`.
    let currency_at = |i: usize| signed_kind(ctx, i) == Some(crate::lang::nl::SignedKind::Money);
    ctx.joins_previous(ctx.start)
        && ctx.before().is_some_and(|p| {
            p >= 1
                && ctx.joins_previous(p)
                && (currency_at(p) && crate::lang::nl::counts(ctx, p - 1)
                    || crate::lang::nl::counts(ctx, p) && currency_at(p - 1))
        })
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
/// `negatief €5`, `min € 5 en een half`: a negation word before
/// prefix money negates it, as it does before the number in `min 5
/// euro en een half`. `min` right after digits is minutes, so `30
/// min €45` keeps its price, and before a bare amount it is the
/// minimum, whatever follows the price: `huur min €500 per maand`
/// signs nothing, and only a half or a named minor unit of the
/// amount itself, or a first amount whose subtraction it is,
/// carries its sign there.
fn neg_prefix_amount(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    if ctx.word(ctx.start) == "min" && !min_signs_money(ctx) {
        return None;
    }
    crate::lang::nl::negation_opens(ctx, ctx.start).then(|| prefix_amount_at(&v[1], &v[2], ctx, ctx.start + 1, true))?
}

/// Whether `min` before prefix money is a sign there: before a
/// count that ends in a half (`min € 5 en een half`), a named minor
/// unit after the amount (`min €5 en 50 cent`, `min €5 één cent`),
/// or in a subtraction after a first amount (`10 euro min €5`), as
/// before word money.
fn min_signs_money(ctx: &Ctx<'_>) -> bool {
    matches!(ctx.word(ctx.end - 1), "half" | "halve") || named_minor_after(ctx, ctx.end) || amount_before_min(ctx)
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
    let symbol = matches!(w, "$" | "€" | "£" | "元");
    // The named check reads the word's own lexicon entries, where
    // every word of `lexicon::WORDS` stands as a RAW entry indexing
    // it with its flags, and runs only for no sign and no code.
    let opens = symbol
        || DUTCH_UNITS.lexicon().lookup(w).iter().any(|e| {
            e.dim == CODE
                || e.dim == RAW
                    && e.flags & PREFIX != 0
                    && crate::lang::unit_pack::word::<lexicon::Words>(e.value).expect("a unit word entry").unit == unit
        });
    if !opens {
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
    } else if q.value().is_integer() && !bare_count_ends(ctx) {
        // A bare count behind whole money is hundredths only where it
        // ends its clause, as the English `b_major_hundredths` reads
        // it: at the end of the text, before punctuation other than a
        // currency sign, or before a short list of words. Whatever
        // word switched the grammar on, `900 euro 2 slaapkamers`
        // keeps its `2`. The Chinese tenths money is no whole money:
        // `een kuai en vijf mao vijf` keeps its trailing fen count
        // whatever word follows.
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

/// Whether a bare count after the money ends its clause: at the end of
/// the text, before punctuation other than a currency sign, or before a
/// short list of words (`5 euro 50 per stuk` reads its rate word, like
/// the English `more`, `less` and `each`). Any other word after the
/// count, such as the noun of `900 euro 2 slaapkamers`, leaves the
/// count a count.
fn bare_count_ends(ctx: &Ctx<'_>) -> bool {
    match ctx.after() {
        None => true,
        Some(a) => match ctx.lexeme(a).kind {
            Kind::Punct => !ctx.punct(a).is_some_and(crate::lang::en::unit::is_currency_sign),
            Kind::Word => {
                matches!(ctx.word(a), "elk" | "elke" | "en" | "extra" | "maar" | "meer" | "minder" | "of" | "per")
            }
            _ => false,
        },
    }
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
    r("nl_unit_neg_sign", QTY, &[word("-"), node_if(QTY, unsigned)], b_negated),
    r("nl_unit_neg_minus_sign", QTY, &[word("\u{2212}"), node_if(QTY, unsigned)], b_negated),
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
