use super::*;
use crate::dec::Dec;
use crate::engine::{Build, Item, glued, glued_word, node, node_if, opt_glued_word, opt_word, word};
use crate::lang::es::{NUM, SCALE, counts, menos_negates};
use crate::lang::signed_amount::{b_negated, unsigned};
use crate::unit::{Area, Minor, Volume};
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
    matches!(v.unit(), Some(Unit::Currency(CurrencyUnit::Minor(_))))
}
fn whole_money(v: &Value) -> bool {
    matches!(v, Value::Quantity(q) if matches!(q.unit(), Unit::Currency(c) if c.has_hundredths()) && q.value().is_integer() && !q.value().is_negative())
}
/// [`whole_money`] under either sign: `menos €5` and `menos 5 euros`
/// take their minor unit too (`menos €5 y 50 céntimos`).
fn signed_whole_money(v: &Value) -> bool {
    matches!(v, Value::Quantity(q) if matches!(q.unit(), Unit::Currency(c) if c.has_hundredths()) && q.value().is_integer())
}
fn non_negative(v: &Value) -> bool {
    v.num().is_some_and(|n| !n.value.is_negative())
}
fn prefix_amount(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    prefix_amount_at(v, ctx, ctx.start, false)
}
/// `menos €5`: `menos` before prefix money negates it, as it does
/// before the number in `menos 5 euros`, where [`menos_negates`] lets
/// it: `al menos €5` and `más o menos €5` are no negation.
fn neg_prefix_amount(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    menos_negates(ctx, ctx.start).then(|| prefix_amount_at(v, ctx, ctx.start + 1, true))?
}
fn prefix_amount_at(v: &[Value], ctx: &Ctx<'_>, at: usize, negated: bool) -> Option<Value> {
    // A half the number took in before a unit of its own is that
    // unit's: `menos €5 y medio litro` splits as its word twin does.
    if crate::lang::half_ends_before_own_unit(ctx, "y") {
        return None;
    }
    // A unit right after its own count closes that amount: `10 euros
    // menos 5 euros` is no `euros menos 5`.
    if !negated && at + 1 < ctx.end && ctx.word(at + 1) == "menos" && ctx.before().is_some_and(|p| counts(ctx, p)) {
        return None;
    }
    let w = ctx.word(at);
    let unit = v[0].unit()?;
    let symbol = matches!(w, "$" | "€" | "£" | "¥");
    let composite =
        matches!(unit, Unit::Currency(CurrencyUnit::Code(_))) && at + 1 < ctx.end && ctx.word(at + 1) == "$";
    // The coded and named checks read the word's own lexicon
    // entries, where every word of `lexicon::WORDS` stands as a
    // RAW entry indexing it with its flags, and run only for no
    // sign and no composite code.
    let opens = symbol
        || composite
        || SPANISH_UNITS.lexicon().lookup(w).iter().any(|e| {
            e.dim == CODE
                || e.dim == RAW
                    && e.flags & PREFIX != 0
                    && crate::lang::unit_pack::word::<lexicon::Words>(e.value).expect("a unit word entry").unit == unit
                    && at + 1 < ctx.end
                    && !matches!(ctx.word(at + 1), "un" | "una")
        });
    if !opens {
        return None;
    }
    let value = v[1].num()?.value;
    quantity(if negated { value.negated() } else { value }, unit)
}
/// A count and its unit, where the count is no prefix money's: in
/// `€5 y medio litro` the 5 is spent on the money, so there is no
/// 5.5 liters.
fn plain_amount(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    if crate::lang::half_count_is_prefix_money(ctx) {
        return None;
    }
    amount(v, ctx)
}
fn square(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let Unit::Length(l) = v[0].unit()? else { return None };
    Some(Value::Unit(Unit::Area(Area::Square(l))))
}
fn cubic(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let Unit::Length(l) = v[0].unit()? else { return None };
    Some(Value::Unit(Unit::Volume(Volume::Cubic(l))))
}
fn hundredths(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    // Hundredths after money an opening `menos` negates do not read
    // the amount back unsigned: in `menos €5 con 50` the signed
    // `menos €5` stands, as the Dutch hundredths refuse after `min`.
    // A `menos` that opens no negation (`al menos`) still compounds.
    if ctx.before().is_some_and(|p| ctx.word(p) == "menos" && menos_negates(ctx, p)) {
        return None;
    }
    let Value::Quantity(q) = v[0] else { return None };
    let n = v[1].num()?.value;
    // The money `menos` opens takes a named minor unit under its sign:
    // `menos €5 y 50 céntimos` is -5,50. No other negative amount
    // takes one.
    let negated = ctx.word(ctx.start) == "menos";
    if q.value().is_negative() && !negated {
        return None;
    }
    if (ctx.start + 1..ctx.end).any(|i| {
        ctx.lexeme(i).kind == Kind::Numeral
            && ctx.lexeme(i).glued
            && money_token(ctx, i - 1)
            && (ctx.start..i - 1).any(|p| counts(ctx, p))
    }) {
        return None;
    }
    if !n.is_integer() || n.is_negative() || n >= Dec::from_i64(100) {
        return None;
    }
    if let Some(u) = v.get(2) {
        let Unit::Currency(CurrencyUnit::Minor(m)) = u.unit()? else { return None };
        let Unit::Currency(c) = q.unit() else { return None };
        let fits = match m {
            Minor::Cent => {
                matches!(c, CurrencyUnit::Generic(Generic::Dollar))
                    || c == CurrencyUnit::Code(crate::unit::currency::code("eur")?)
                    || c == CurrencyUnit::Code(crate::unit::currency::code("usd")?)
            }
            Minor::Centavo => {
                matches!(c, CurrencyUnit::Generic(Generic::Dollar | Generic::Peso))
                    || ["usd", "cad", "aud", "nzd", "hkd", "mxn"]
                        .iter()
                        .any(|s| code_unit(s) == Some(Unit::Currency(c)))
            }
            _ => m.major().0.currency() == c.currency() && c.currency().is_some(),
        };
        if !fits {
            return None;
        }
    } else if !bare_count_ends(ctx) {
        // A bare count is hundredths only where it ends its clause, as
        // the English `b_major_hundredths` reads it: at the end of the
        // text, before punctuation other than a currency sign, or
        // before a short list of words. Whatever word switched the
        // grammar on, `100 euros con 3 habitaciones` keeps its `3`.
        return None;
    }
    // A count that starts with a half is no count of hundredths: `5
    // euros y media docena` is 5 euros and half a dozen, not 5.06.
    if ((ctx.start + 1)..ctx.end).any(|i| matches!(ctx.word(i), "medio" | "media")) {
        return None;
    }
    let minor = n.shift(-2)?;
    quantity(q.value().checked_add(if negated { minor.negated() } else { minor })?, q.unit())
}
fn amount_scale(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let exponent = v[2].term()?.0;
    quantity(v[0].num()?.value.shift(exponent as i32)?, v[1].unit()?)
}

/// Whether a bare count after the money ends its clause: at the end of
/// the text, before punctuation other than a currency sign, or before a
/// short list of words (`5 euros 50 la noche` reads its rate article,
/// like the English `more`, `less` and `each`). Any other word after
/// the count, such as the noun of `100 euros con 3 habitaciones`,
/// leaves the count a count.
fn bare_count_ends(ctx: &Ctx<'_>) -> bool {
    match ctx.after() {
        None => true,
        Some(a) => match ctx.lexeme(a).kind {
            Kind::Punct => !ctx.punct(a).is_some_and(crate::lang::en::unit::is_currency_sign),
            Kind::Word => matches!(
                ctx.word(a),
                "cada" | "el" | "extra" | "la" | "las" | "los" | "más" | "menos" | "o" | "pero" | "y"
            ),
            _ => false,
        },
    }
}
/// `5 euros y medio`, `cinco dolares y medio`: 5.5 euros or dollars. A
/// half before a noun it heads in the same paragraph is the noun's: `5
/// euros y medio ambiente` is 5 euros and the environment.
fn half(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    let heads_noun = ctx.after().is_some_and(|a| {
        ctx.lexeme(a).kind == Kind::Word && ctx.joins_previous(a) && super::half_heads_noun(ctx.word(a))
    });
    if heads_noun {
        return None;
    }
    unit_pack::money_and_half(v, ctx, "y", SPANISH_UNITS.lexicon(), SPANISH_UNITS.style())
}
fn fixed_currency(code: &str) -> Option<Value> {
    Some(Value::Unit(code_unit(code)?))
}
pub(super) const RULES: &[Rule] = &[
    r("es_unit_billions", NUM, &[node(NUM), word("mil"), word("millones")], |v, _| {
        let mut n = *v[0].num()?;
        n.value = n.value.shift(9)?;
        n.kind = crate::value::NumKind::of(n.value);
        n.flags |= crate::value::flag::SPELLED;
        n.grain = 9;
        Some(Value::Num(n))
    }),
    r("es_unit_half", QTY, &[word("media"), node(UNIT)], |v, _| quantity(Dec::new(5, 1)?, v[0].unit()?)),
    r("es_unit_half_masc", QTY, &[word("medio"), node(UNIT)], |v, _| quantity(Dec::new(5, 1)?, v[0].unit()?)),
    r("es_unit_word", UNIT, &[node(RAW)], raw::<Words>),
    r("es_unit_code", UNIT, &[node(CODE)], coded),
    r("es_unit_code_dollar", UNIT, &[node(CODE), glued_word("$")], coded),
    r("es_unit_canadian_sign", UNIT, &[word("c"), glued_word("$")], |_, _| fixed_currency("cad")),
    r("es_unit_us_sign", UNIT, &[word("us"), glued_word("$")], |_, _| fixed_currency("usd")),
    r("es_unit_usd_sign", UNIT, &[word("u"), glued_word("$"), glued_word("d")], |_, _| fixed_currency("usd")),
    r("es_unit_country", UNIT, &[node_if(UNIT, currency), node(COUNTRY)], country::<Words>),
    r("es_unit_hongkong", UNIT, &[node_if(UNIT, currency), word("de"), word("hong"), word("kong")], |v, _| {
        (v[0].unit()? == Unit::Currency(CurrencyUnit::Generic(Generic::Dollar)))
            .then_some(Value::Unit(code_unit("hkd")?))
    }),
    r("es_unit_dutch_guilder", UNIT, &[node_if(UNIT, currency), word("neerlandeses")], |v, _| {
        (v[0].unit()? == code_unit("nlg")?).then_some(v[0])
    }),
    r("es_unit_square", UNIT, &[node_if(UNIT, length), word("cuadrado")], square),
    r("es_unit_squares", UNIT, &[node_if(UNIT, length), word("cuadrados")], square),
    r("es_unit_square_num", UNIT, &[node_if(UNIT, length), crate::engine::glued_if(NUMERAL, two)], square),
    r("es_unit_square_symbol", UNIT, &[node_if(UNIT, length), glued_word("²")], square),
    r("es_unit_cubic", UNIT, &[node_if(UNIT, length), word("cubico")], cubic),
    r("es_unit_cubics", UNIT, &[node_if(UNIT, length), word("cubicos")], cubic),
    r("es_unit_cubic_num", UNIT, &[node_if(UNIT, length), crate::engine::glued_if(NUMERAL, three)], cubic),
    r("es_unit_cubic_symbol", UNIT, &[node_if(UNIT, length), glued_word("³")], cubic),
    r("es_unit_metric", UNIT, &[node(UNIT), word("metrica")], |v, _| {
        matches!(v[0].unit()?, Unit::Weight(Weight::MetricTon | Weight::ShortTon))
            .then_some(Value::Unit(Unit::Weight(Weight::MetricTon)))
    }),
    r("es_unit_metrics", UNIT, &[node(UNIT), word("metricas")], |v, _| {
        matches!(v[0].unit()?, Unit::Weight(Weight::MetricTon | Weight::ShortTon))
            .then_some(Value::Unit(Unit::Weight(Weight::MetricTon)))
    }),
    r("es_unit_metric_abbr", UNIT, &[word("t"), opt_glued_word("."), word("metrica")], tonne),
    r("es_unit_metrics_abbr", UNIT, &[word("t"), opt_glued_word("."), word("metricas")], tonne),
    r("es_unit_angle", UNIT, &[node_if(UNIT, degree)], |_, _| Some(Value::Unit(Unit::Angle(Angle::Degree)))),
    r("es_unit_scale", UNIT, &[node_if(UNIT, degree), node(UNIT)], scale),
    r("es_unit_scale_letter", UNIT, &[node_if(UNIT, degree), node(SCALE_WORD)], letter_scale),
    r("es_unit_rate", UNIT, &[node(UNIT), word("por"), node(TIME)], speed::<Words>),
    r("es_unit_rate_slash", UNIT, &[node(UNIT), word("/"), node(TIME)], speed::<Words>),
    r("es_unit_amount", QTY, &[node(NUM), opt_word("de"), node(UNIT)], plain_amount),
    r("es_unit_neg_sign", QTY, &[word("-"), node_if(QTY, unsigned)], b_negated),
    r("es_unit_neg_minus_sign", QTY, &[word("\u{2212}"), node_if(QTY, unsigned)], b_negated),
    r("es_unit_hyphen", QTY, &[node(NUM), glued_word("-"), glued(UNIT)], plain_amount),
    r("es_unit_money_before", QTY, &[node_if(UNIT, currency), node(NUM)], prefix_amount),
    r(
        "es_unit_money_neg_before",
        QTY,
        &[word("menos"), node_if(UNIT, currency), node_if(NUM, non_negative)],
        neg_prefix_amount,
    ),
    r("es_unit_money_scale", QTY, &[node(NUM), node_if(UNIT, currency), node(SCALE)], amount_scale),
    r(
        "es_unit_money_compound",
        QTY,
        &[node_if(QTY, signed_whole_money), opt_word("y"), node(NUM), node_if(UNIT, minor)],
        hundredths,
    ),
    r(
        "es_unit_money_con",
        QTY,
        &[node_if(QTY, signed_whole_money), word("con"), node(NUM), node_if(UNIT, minor)],
        hundredths,
    ),
    r("es_unit_money_bare", QTY, &[node_if(QTY, whole_money), opt_word("y"), node(NUM)], hundredths),
    r("es_unit_money_bare_con", QTY, &[node_if(QTY, whole_money), word("con"), node(NUM)], hundredths),
    r("es_unit_money_half", QTY, &[node_if(QTY, unit_pack::whole_money), word("y"), word("medio")], half),
    r("es_unit_money_half_fem", QTY, &[node_if(QTY, unit_pack::whole_money), word("y"), word("media")], half),
    r("es_unit_money_rate", QTY, &[node(QTY), word("por"), node(TIME)], money_rate::<Words>),
    r("es_unit_money_rate_slash", QTY, &[node(QTY), word("/"), node(TIME)], money_rate::<Words>),
    r("es_unit_compound", QTY, &[node(QTY), opt_word("y"), node(QTY)], compound),
];
