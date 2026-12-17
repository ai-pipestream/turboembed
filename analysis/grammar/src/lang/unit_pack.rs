//! What the Spanish, Italian, Dutch and Portuguese unit grammars share:
//! the dims of their unit rules, the word type of their lexicons, and the
//! rule bodies that read nothing of a language but its word and time
//! tables ([`UnitWords`]).

use turbo_unicode::category::{GeneralCategory, general_category};

use crate::dec::Dec;
use crate::engine::{Ctx, Dim, Entry, Kind, Lexicon};
use crate::unit::{
    CurrencyUnit, Generic, Information, Length, Per, Rate, Speed, Temperature, Unit, Volume, Weight,
    currency::{CODES, code},
};
use crate::value::{Quantity, Value};

/// The number of dims of each number grammar these unit grammars extend;
/// each language module checks its own against it.
pub(crate) const NUMBER_DIMS: u16 = 25;
pub(crate) const RAW: Dim = Dim(NUMBER_DIMS);
pub(crate) const UNIT: Dim = Dim(NUMBER_DIMS + 1);
pub(crate) const QTY: Dim = Dim(NUMBER_DIMS + 2);
pub(crate) const CODE: Dim = Dim(NUMBER_DIMS + 3);
pub(crate) const SCALE_WORD: Dim = Dim(NUMBER_DIMS + 4);
pub(crate) const TIME: Dim = Dim(NUMBER_DIMS + 5);
pub(crate) const COUNTRY: Dim = Dim(NUMBER_DIMS + 6);
/// The dims of a unit grammar: its number grammar's and the seven above.
pub(crate) const UNIT_DIMS: u16 = NUMBER_DIMS + 7;
/// A unit word that stands alone as a quantity.
pub(crate) const BARE: u8 = 1;
/// A unit word that may come before its amount.
pub(crate) const PREFIX: u8 = 2;
/// A unit only in lowercase (`m`, not the `M` of a million).
pub(crate) const LOWER: u8 = 4;

/// A unit word of a language's lexicon.
pub(crate) struct Word {
    pub word: &'static str,
    pub unit: Unit,
    pub flags: u8,
}

impl Word {
    fn accepts_spelling(&self, raw: &str) -> bool {
        !needs_degree_sign(self.word) || raw.starts_with('º')
    }
}

/// A temperature spelling that is a unit only with its degree sign:
/// `ºF` is one, the word `of` is not.
pub(crate) fn needs_degree_sign(word: &str) -> bool {
    matches!(word, "o" | "oc" | "of" | "ok")
}

pub(crate) const fn w(word: &'static str, unit: Unit, flags: u8) -> Word {
    Word { word, unit, flags }
}
pub(crate) const fn l(word: &'static str, unit: Length) -> Word {
    w(word, Unit::Length(unit), 0)
}
pub(crate) const fn v(word: &'static str, unit: Volume) -> Word {
    w(word, Unit::Volume(unit), 0)
}
pub(crate) const fn g(word: &'static str, unit: Weight) -> Word {
    w(word, Unit::Weight(unit), 0)
}
pub(crate) const fn t(word: &'static str, unit: Temperature, flags: u8) -> Word {
    w(word, Unit::Temperature(unit), flags)
}

/// A language's unit tables.
pub(crate) trait UnitWords {
    /// The unit words; a [`RAW`] entry's value is its index here.
    const WORDS: &'static [Word];
    /// The words for a unit of time after `per`; a [`TIME`] entry's value
    /// is its index here.
    const TIMES: &'static [(&'static str, Per)];
    /// The country words after a generic currency, with that currency and
    /// the code they make of it.
    const COUNTRIES: &'static [(&'static str, Generic, &'static str)];
    /// The letters that make a currency of the dollar sign after them, as
    /// the rules of the language read them: `c$`, `us$`. `u$d` is not
    /// listed: [`kelvin_amount`] knows it in every language.
    const DOLLAR_LETTERS: &'static [&'static str] = &[];
    /// Whether that dollar sign may stand apart from its letters: `c $`.
    const SPACED_DOLLAR: bool = false;
    /// The word the language allows between an amount and its unit: `de`
    /// in `5 K de euros`, `di` in `5 K di euro`.
    const OF: &'static str = "";
}

/// The lexicon entries of `L`'s unit tables, the currency codes and the
/// scale letters `c` and `f`.
pub(crate) fn entries<L: UnitWords>() -> Vec<Entry> {
    let e = |word, dim, value, flags| Entry { word, dim, value, flags };
    let mut out: Vec<_> = L::WORDS.iter().enumerate().map(|(i, w)| e(w.word, RAW, i as i64, w.flags)).collect();
    out.extend(CODES.iter().enumerate().map(|(i, (c, _))| e(c, CODE, i as i64, PREFIX)));
    out.extend(L::TIMES.iter().enumerate().map(|(i, (w, _))| e(w, TIME, i as i64, 0)));
    out.extend(L::COUNTRIES.iter().enumerate().map(|(i, (w, _, _))| e(w, COUNTRY, i as i64, 0)));
    out.extend([("c", 0), ("f", 1)].map(|(w, i)| e(w, SCALE_WORD, i, 0)));
    out
}

/// The currency of the ISO code `s`.
pub(crate) fn code_unit(s: &str) -> Option<Unit> {
    Some(Unit::Currency(CurrencyUnit::Code(code(s)?)))
}

pub(crate) fn quantity(value: Dec, unit: Unit) -> Option<Value> {
    Some(Value::Quantity(Quantity::new(value, unit)))
}

/// The metric tonne of `t. métrica` and `T métrica`: a `t` before the word
/// for metric is the tonne in any case, unlike a bare capital `T`.
pub(crate) fn tonne(_: &[Value], _: &Ctx<'_>) -> Option<Value> {
    Some(Value::Unit(Unit::Weight(Weight::MetricTon)))
}

/// A unit word, read as bytes when written with a capital `B` (`MB`),
/// `o`, `oc`, `of` and `ok` only after `º`, and a [`LOWER`] word only when
/// written without a capital.
pub(crate) fn raw<L: UnitWords>(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    let (i, flags) = v[0].term()?;
    let entry = L::WORDS.get(i as usize)?;
    if !spelled(entry, flags, ctx.raw(ctx.start)) {
        return None;
    }
    let mut unit = entry.unit;
    if ctx.raw(ctx.start).ends_with('B') {
        unit = match unit {
            Unit::Information(Information::Megabit) => Unit::Information(Information::Megabyte),
            Unit::Information(Information::Gigabit) => Unit::Information(Information::Gigabyte),
            Unit::Information(Information::Kilobit) => Unit::Information(Information::Kilobyte),
            u => u,
        };
    }
    Some(Value::Unit(unit))
}

/// Whether `written` may be the unit word `entry` with the lexicon flags
/// `flags`: a [`LOWER`] word has no capital.
fn spelled(entry: &Word, flags: u8, written: &str) -> bool {
    !(flags & LOWER != 0 && written.chars().any(char::is_uppercase)) && entry.accepts_spelling(written)
}

fn is_temperature_scale(unit: Unit) -> bool {
    matches!(unit, Unit::Temperature(Temperature::Celsius | Temperature::Fahrenheit | Temperature::Kelvin))
}

/// Whether a kelvin quantity may stand: one that ends in a bare `k` right
/// after its amount (`300 K`) needs a temperature word within five words
/// before it or three after it: one of `context`, a degree sign, or a
/// scale of `L` such as `fahrenheit`, `º C`, or `grados K`.
/// Without one the `k` is the thousands of the number grammar (`5K`), as
/// in English. A `k` after a degree (`5 °K`, `5 grados K`) is kelvin
/// anywhere.
pub(crate) fn kelvin_fits<L: UnitWords>(lexicon: &Lexicon, ctx: &Ctx<'_>, context: &[&str]) -> bool {
    let last = ctx.end - 1;
    if ctx.word(last) != "k" {
        return true;
    }
    let names = |i: usize, unit: fn(&Word) -> bool| {
        lexicon.lookup(ctx.word(i)).iter().any(|e| {
            e.dim == RAW && L::WORDS.get(e.value as usize).is_some_and(|w| unit(w) && w.accepts_spelling(ctx.raw(i)))
        })
    };
    let degree = |w: &Word| w.unit == Unit::Temperature(Temperature::Degree);
    if last > ctx.start && names(last - 1, degree) {
        return true;
    }
    let paired_scale = |i: usize| {
        let next = i + 1;
        next < ctx.lexed.len()
            && names(i, degree)
            && (lexicon.lookup(ctx.word(next)).iter().any(|e| e.dim == SCALE_WORD)
                || names(next, |w| is_temperature_scale(w.unit)))
    };
    let first = ctx.start.saturating_sub(5);
    let end = (ctx.end + 3).min(ctx.lexed.len());
    // A degree with its scale letter counts as one cue, even at a window edge.
    first.checked_sub(1).is_some_and(paired_scale)
        || (first..end).any(|i| {
            ctx.word(i) == "°"
                || context.contains(&ctx.word(i))
                || names(i, |w| w.word != "k" && is_temperature_scale(w.unit))
                || paired_scale(i)
        })
}

/// Whether a number that ends in a bare `k` is the amount of a kelvin
/// quantity by [`kelvin_fits`] (`la temperatura es de 300 K`). The number
/// output then reads the amount alone, not thousands. A `k` before
/// another unit stays the thousands of that unit's amount, as the
/// quantity output reads it: right after it or after the `de` or `di` of
/// the language (`5 k€`, `5 K de euros`, `200 K in`), or glued to it by a
/// hyphen (`5 K-euros`).
/// That holds for a temperature unit too (`5 K kelvin`, `5 K °C`), under
/// the spelling rule of [`raw`], and for the letters and dollar sign the
/// language reads as a currency (`5 K c$`, `5 K u$d`).
pub(crate) fn kelvin_amount<L: UnitWords>(lexicon: &Lexicon, ctx: &Ctx<'_>, context: &[&str]) -> bool {
    let len = ctx.lexed.len();
    let word = |i: usize, w: &str| i < len && ctx.word(i) == w;
    let glued = |i: usize| i < len && ctx.lexeme(i).glued;
    let listed = |i: usize| {
        lexicon.lookup(ctx.word(i)).iter().any(|e| match e.dim {
            RAW => L::WORDS.get(e.value as usize).is_some_and(|w| spelled(w, e.flags, ctx.raw(i))),
            CODE => CODES.get(e.value as usize).is_some_and(|(c, _)| code_fits(c, ctx.raw(i))),
            _ => false,
        })
    };
    let signed = |i: usize| {
        word(i + 1, "$")
            && ((L::DOLLAR_LETTERS.contains(&ctx.word(i)) && (L::SPACED_DOLLAR || glued(i + 1)))
                || (word(i, "u") && glued(i + 1) && word(i + 2, "d") && glued(i + 2)))
    };
    let unit = |i: usize| i < len && (listed(i) || signed(i));
    let unit_follows = ctx.after().is_some_and(|i| match ctx.word(i) {
        of if of == L::OF => unit(i + 1),
        "-" => glued(i) && glued(i + 1) && unit(i + 1),
        _ => unit(i),
    });
    ctx.end - ctx.start > 1 && ctx.word(ctx.end - 1) == "k" && !unit_follows && kelvin_fits::<L>(lexicon, ctx, context)
}

/// A currency code. Codes that are also common words are codes only in
/// capitals.
pub(crate) fn coded(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    let code = CODES.get(v[0].term()?.0 as usize)?.0;
    if !code_fits(code, ctx.raw(ctx.start)) {
        return None;
    }
    Some(Value::Unit(code_unit(code)?))
}

/// Whether `written` may be the currency code `code`: one that is also a
/// common word only in capitals.
fn code_fits(code: &str, written: &str) -> bool {
    !matches!(code, "all" | "cop" | "dem" | "esp" | "las" | "mad" | "pen" | "son" | "try")
        || !written.chars().any(turbo_unicode::props::lowercase)
}

/// A length per second, minute or hour, or an amount of information per
/// any unit of time.
pub(crate) fn speed<L: UnitWords>(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let per = L::TIMES.get(v[1].term()?.0 as usize)?.1;
    let u = match v[0].unit()? {
        Unit::Length(l) if matches!(per, Per::Second | Per::Minute | Per::Hour) => Unit::Speed(Speed::Per(l, per)),
        Unit::Information(i) => Unit::Rate(Rate::Information(i, per)),
        _ => return None,
    };
    Some(Value::Unit(u))
}

/// Feet and inches, or pounds and ounces, as one amount of the first.
pub(crate) fn compound(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let (Value::Quantity(a), Value::Quantity(b)) = (v[0], v[1]) else { return None };
    let divisor = match (a.unit(), b.unit()) {
        (Unit::Length(Length::Foot), Unit::Length(Length::Inch)) => 12,
        (Unit::Weight(Weight::Pound), Unit::Weight(Weight::Ounce)) => 16,
        _ => return None,
    };
    if a.value().is_negative() || b.value().is_negative() || b.value() >= Dec::from_i64(divisor) {
        return None;
    }
    quantity(a.value().checked_add(b.value().checked_div(Dec::from_i64(divisor))?)?, a.unit())
}

/// A number and the unit after it; an age is never negative.
pub(crate) fn amount(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let (value, unit) = (v[0].num()?.value, v[1].unit()?);
    if matches!(unit, Unit::Age(_)) && value.is_negative() {
        return None;
    }
    quantity(value, unit)
}

/// A generic currency and a country word of `L` that names it: the
/// country's own currency (`dólar` `canadiense`).
pub(crate) fn country<L: UnitWords>(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let (_, generic, code) = L::COUNTRIES.get(v[1].term()?.0 as usize)?;
    (v[0].unit()? == Unit::Currency(CurrencyUnit::Generic(*generic)))
        .then(|| Value::Unit(code_unit(code).expect("currency code")))
}

/// A degree and the temperature scale after it.
pub(crate) fn scale(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let u = v[1].unit()?;
    is_temperature_scale(u).then_some(Value::Unit(u))
}

/// A degree and the scale letter after it: `c` Celsius, `f` Fahrenheit.
pub(crate) fn letter_scale(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let scale = if v[1].term()?.0 == 0 { Temperature::Celsius } else { Temperature::Fahrenheit };
    Some(Value::Unit(Unit::Temperature(scale)))
}

/// An amount of money per a unit of time of `L`.
pub(crate) fn money_rate<L: UnitWords>(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let Value::Quantity(q) = v[0] else { return None };
    let Unit::Currency(c) = q.unit() else { return None };
    quantity(q.value(), Unit::Rate(Rate::Currency(c, L::TIMES.get(v[1].term()?.0 as usize)?.1)))
}

/// The number dims, shared by the English, Spanish and Dutch number
/// grammars, of the words that write a whole count below a hundred:
/// `three`, `twenty`, `veinticinco`, `drie`.
const COUNT_WORDS: [Dim; 3] = [Dim(0), Dim(1), Dim(2)];
/// Number words that can continue into a trailing `< 100` count: units,
/// teens, tens, hundreds and scales (`Dim(0)..=Dim(4)`).
const NUMBER_WORDS: [Dim; 5] = [Dim(0), Dim(1), Dim(2), Dim(3), Dim(4)];
/// The negation-word dim (`minus`, `negative`, `menos`, `min`, `negatief`)
/// shared by the English, Spanish and Dutch number grammars.
const NEG_WORD: Dim = Dim(12);
/// The scale and dozen dims of those grammars: a half before such a word
/// starts a count of its own (`medio millón`, `a half dozen`).
const COUNT_OPENERS: [Dim; 2] = [Dim(4), Dim(5)];
/// The dim of a hundred (`hundred`, `cien`, `doscientos`, `honderd`) in
/// the same grammars.
const HUNDRED: Dim = Dim(3);
/// The dim of a scale (`thousand`, `mil`, `miljoen`), whose value is its
/// power of ten, in the same grammars.
const SCALE: Dim = Dim(4);

/// The power of ten of `word`, in lowercase, when the number grammar
/// under `units` reads it as a hundred or a scale: 2 for `hundred`,
/// `cien`, `doscientos` and `honderd`, 3 for `thousand`, `mil` and
/// `duizend`, 6 for `million`. A half after such a word may be half of
/// it (`ciento y medio` is 150), so money with that half has no reading.
pub fn scale_power(units: &Lexicon, word: &str) -> Option<i64> {
    units.lookup(word).iter().find_map(|e| match e.dim {
        HUNDRED => Some(2),
        SCALE => Some(e.value),
        _ => None,
    })
}

/// The whole count a numeral writes in digits, plain (`1200`) or grouped
/// by one mark: in threes (`1,200`, `1.200`, `1 200` with any grouping
/// space, `1,000,000`) or, with commas, the Indian way (`12,34,567`).
/// `None` for any other numeral (`1.5`, `1,20`, `1,200.5`). The caller
/// compares the count with what the grammar read, so a mark the profile
/// reads another way (`1.200` as 1.2) does not pass.
fn digit_count(raw: &str) -> Option<Dec> {
    let mark = raw.chars().find(|c| !c.is_ascii_digit());
    let groups: Vec<&str> = mark.map_or_else(|| vec![raw], |m| raw.split(m).collect());
    let (last, lead) = groups.split_last()?;
    let (first, middle) = lead.split_first().unwrap_or((last, &[]));
    let threes = first.len() <= 3 && middle.iter().all(|g| g.len() == 3);
    let indian = mark == Some(',') && first.len() <= 2 && middle.iter().all(|g| g.len() == 2);
    let grouped = lead.is_empty() || last.len() == 3 && (threes || indian);
    if !grouped || groups.iter().any(|g| g.is_empty() || !g.bytes().all(|b| b.is_ascii_digit())) {
        return None;
    }
    groups
        .iter()
        .flat_map(|g| g.bytes())
        .try_fold(Dec::ZERO, |n, b| n.checked_mul(Dec::from_i64(10))?.checked_add(Dec::from_i64(i64::from(b - b'0'))))
}

/// A whole amount of money in any currency, which half of its unit can
/// follow: `5 dollars and a half`, `5 euros y medio`.
pub(crate) fn whole_money(v: &Value) -> bool {
    v.quantity().is_some_and(|q| matches!(q.unit(), Unit::Currency(_)) && q.value().is_integer())
}

/// The percents after an amount in English, Spanish and Dutch.
const PERCENT: &[&[&str]] = &[
    &["%"],
    &["percent"],
    &["percents"],
    &["percentage"],
    &["percentages"],
    &["per", "cent"],
    &["procent"],
    &["procenten"],
    &["por", "ciento"],
    &["por", "cien"],
];

/// Whether a percent starts at lexeme `a`: `%`, `percent`, `per cent`,
/// `procent`, `por ciento`. `por cien` before a unit of `units` counts
/// that unit (`por cien gramos`, a price per hundred grams) and is no
/// percent.
fn percent_at(ctx: &Ctx<'_>, a: usize, units: &Lexicon) -> bool {
    let counted = |end: usize| {
        end < ctx.lexed.len()
            && ctx.lexeme(end).kind == Kind::Word
            && units.lookup(ctx.word(end)).iter().any(|e| e.dim.0 >= NUMBER_DIMS)
    };
    PERCENT.iter().any(|words| {
        let end = a + words.len();
        end <= ctx.lexed.len()
            && words.iter().enumerate().all(|(k, w)| ctx.word(a + k) == *w)
            && !(words.last() == Some(&"cien") && counted(end))
    })
}

/// `5 dollars and a half`, `5 euros y medio`, `3 euro en een half`: a
/// whole count of a unit of money, the word `link` and half of that unit,
/// read as its decimal (5.5 dollars) so a rate can follow. The count is
/// right before the unit, a numeral of digits after an optional sign or
/// negation word (`-3`, `minus 3`), plain or grouped (`1,200` where it is
/// twelve hundred), or words below a hundred (`three`, `twenty-five`,
/// `treinta y cinco`), so a fraction (`3.5 dollars and a half`), a scale
/// (`5 million dollars and a half`) or a hundred has no such reading. Nor
/// does a count that goes on before the match (`one hundred and five
/// dollars and a half`, `three hundred and 5 dollars and a half`): the
/// match would read only its last part. A count of its own before a
/// joining word does not go on (`5 and 3 dollars and a half`). The half
/// can stand on the next line, as it can where a query joins it to the
/// money, but not past a paragraph break. A half before another unit of
/// `units` or a percent word is that word's (`3 dollars and a half
/// liter`, `5 euro en een half procent`), a half before a scale or dozen
/// word starts a count of its own (`5 euros y medio millón`), and a half
/// with a dash and a word or number after it, in one paragraph, is joined
/// to that word (`a half-hour`, `a half - hour`, `medio-litro`). A
/// negative amount takes the half away from zero.
pub(crate) fn money_and_half(v: &[Value], ctx: &Ctx<'_>, link: &str, units: &Lexicon) -> Option<Value> {
    let major = v[0].quantity()?;
    let at = if ctx.word(ctx.end - 2) == link { ctx.end - 2 } else { ctx.end - 3 };
    let count = at.checked_sub(2).filter(|&c| c >= ctx.start)?;
    let written = |i: usize| units.lookup(ctx.word(i)).iter().any(|e| COUNT_WORDS.contains(&e.dim));
    let num_word = |i: usize| {
        ctx.lexeme(i).kind == Kind::Word && units.lookup(ctx.word(i)).iter().any(|e| NUMBER_WORDS.contains(&e.dim))
    };
    let scale = |i: usize| ctx.lexeme(i).kind == Kind::Word && scale_power(units, ctx.word(i)).is_some();
    let digits = ctx.lexeme(count).kind == Kind::Numeral
        && digit_count(ctx.raw(count)).is_some_and(|n| n == major.value().abs());
    let words = written(count);
    let lead = (ctx.start..count).all(|i| {
        ctx.lexeme(i).kind == Kind::Punct
            || i == ctx.start && units.lookup(ctx.word(i)).iter().any(|e| e.dim == NEG_WORD)
            || words && (written(i) || ctx.word(i) == link)
    });
    // A count that goes on before the match: a number right before it
    // (`ciento cinco`, `1 200` read apart), or one that a joining word or
    // a hyphen continues, which is a hundred or a scale before digits
    // (`three hundred and 5`) and any number word before words (`one
    // hundred and five`, `treinta y cinco` cut in two). A numeral before
    // a joining word is an amount of its own: `5 and 3 dollars`.
    let mid_number = ctx.before().is_some_and(|p| {
        if ctx.word(p) == link || ctx.is_punct(p, '-') {
            p > 0 && (scale(p - 1) || words && num_word(p - 1))
        } else {
            num_word(p) || ctx.lexeme(p).kind == Kind::Numeral
        }
    });
    let paragraph_break = (count..ctx.end - 1).any(|i| {
        crate::engine::paragraph_break_in(&ctx.text[ctx.lexeme(i).end as usize..ctx.lexeme(i + 1).start as usize])
    });
    let after = ctx.after().filter(|&a| ctx.lexeme(a).kind == Kind::Word).map(|a| (ctx.word(a), ctx.raw(a)));
    let unit_after = after.is_some_and(|(w, raw)| {
        (!needs_degree_sign(w) || raw.starts_with('º'))
            && code_fits(w, raw)
            && units.lookup(w).iter().any(|e| e.dim.0 >= NUMBER_DIMS)
    });
    // A percent is no unit of these grammars, but half a percent is an
    // amount of its own.
    let percent_after = ctx.after().is_some_and(|a| percent_at(ctx, a, units));
    let count_after = after.is_some_and(|(w, _)| units.lookup(w).iter().any(|e| COUNT_OPENERS.contains(&e.dim)));
    let dash_after = ctx.after().is_some_and(|a| {
        ctx.punct(a).is_some_and(|c| general_category(c) == GeneralCategory::Pd)
            && ctx.joins_previous(a)
            && ctx.joins_previous(a + 1)
            && ctx.lexeme(a + 1).kind != Kind::Punct
    });
    if !(digits || words)
        || !lead
        || mid_number
        || paragraph_break
        || unit_after
        || percent_after
        || count_after
        || dash_after
    {
        return None;
    }
    // Dec normalizes negative zero. The sign or negation word still applies to the half.
    let negative = major.value().is_negative()
        || (major.value().is_zero()
            && (ctx.start..count).any(|i| {
                matches!(ctx.raw(i), "-" | "\u{2212}")
                    || (i == ctx.start && units.lookup(ctx.word(i)).iter().any(|e| e.dim == NEG_WORD))
            }));
    let half = Dec::from_i64(if negative { -5 } else { 5 }).shift(-1)?;
    quantity(major.value().checked_add(half)?, major.unit())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Two;
    impl UnitWords for Two {
        const WORDS: &'static [Word] = &[l("km", Length::Kilometer), g("lb", Weight::Pound)];
        const TIMES: &'static [(&'static str, Per)] = &[("h", Per::Hour)];
        const COUNTRIES: &'static [(&'static str, Generic, &'static str)] = &[("x", Generic::Dollar, "usd")];
    }

    #[test]
    fn entries_index_each_table_by_its_own_dim() {
        let all = entries::<Two>();
        let of = |dim: Dim| all.iter().filter(|e| e.dim == dim).map(|e| (e.word, e.value)).collect::<Vec<_>>();
        assert_eq!(of(RAW), [("km", 0), ("lb", 1)]);
        assert_eq!(of(TIME), [("h", 0)]);
        assert_eq!(of(COUNTRY), [("x", 0)]);
        assert_eq!(of(SCALE_WORD), [("c", 0), ("f", 1)]);
        assert_eq!(of(CODE).len(), CODES.len());
        assert!(all.iter().filter(|e| e.dim == CODE).all(|e| e.flags == PREFIX));
        assert_eq!(all.len(), 2 + 1 + 1 + 2 + CODES.len());
    }

    #[test]
    fn a_grouped_numeral_counts_its_digits_only_when_grouped_in_threes() {
        let n = |v: i64| Some(Dec::from_i64(v));
        assert_eq!(digit_count("1200"), n(1200));
        assert_eq!(digit_count("1,200"), n(1200));
        assert_eq!(digit_count("1.200"), n(1200));
        assert_eq!(digit_count("1,000,000"), n(1_000_000));
        // Any one grouping mark, a grouping space too, and Indian groups.
        for raw in ["1 200", "1\u{a0}200", "1\u{202f}200", "1\u{2009}200"] {
            assert_eq!(digit_count(raw), n(1200), "{raw:?}");
        }
        assert_eq!(digit_count("12,34,567"), n(1_234_567));
        assert_eq!(digit_count("1,23,456"), n(123_456));
        for raw in ["12.34.567", "1 20", "1 200,5", "123,45,678", "1\u{a0}200 000"] {
            assert_eq!(digit_count(raw), None, "{raw:?}");
        }
        for raw in ["1,20", "1.5", "1,200.5", "1.200,5", "1234,567", ",200", "1,,200", "1,200,"] {
            assert_eq!(digit_count(raw), None, "{raw}");
        }
    }

    #[test]
    fn money_and_half_reads_no_end_of_a_longer_count() {
        use crate::{DUTCH_UNITS, ENGLISH_UNITS, Grammar, Output, Parser, SPANISH_UNITS};
        let read = |units: &'static dyn Grammar, text: &str| {
            let mut parser = Parser::new(units);
            parser.parse(text);
            let mut got = Vec::new();
            parser.select(text, Output::Quantity, &mut got);
            got.iter()
                .filter_map(|m| {
                    Some((text[m.start as usize..m.end as usize].to_owned(), m.value.quantity()?.value().to_f64()))
                })
                .collect::<Vec<_>>()
        };
        let one = |s: &str, v: f64| vec![(s.to_owned(), v)];
        // A hundred or a scale before a joining word goes on into the count.
        let text = "three hundred and 5 dollars and a half";
        assert_eq!(read(&ENGLISH_UNITS, text), one("three hundred and 5 dollars", 305.0));
        assert_eq!(read(&SPANISH_UNITS, "ciento cinco euros y medio"), one("ciento cinco euros", 105.0));
        let text = "three hundred and 5 dollars and a half per hour";
        assert_eq!(read(&ENGLISH_UNITS, text), one("three hundred and 5 dollars", 305.0));
        assert_eq!(read(&SPANISH_UNITS, "mil y 5 euros y medio"), one("mil y 5 euros", 1005.0));
        assert_eq!(read(&DUTCH_UNITS, "honderd en 5 euro en een half"), one("honderd en 5 euro", 105.0));
        // A numeral before a joining word or a hyphen is an amount of its own.
        assert_eq!(read(&ENGLISH_UNITS, "5 and 3 dollars and a half"), one("3 dollars and a half", 3.5));
        assert_eq!(read(&ENGLISH_UNITS, "2 - 3 dollars and a half"), one("3 dollars and a half", 3.5));
        assert_eq!(read(&SPANISH_UNITS, "5 y 3 euros y medio"), one("3 euros y medio", 3.5));
        assert_eq!(read(&DUTCH_UNITS, "5 en 3 euro en een half"), one("3 euro en een half", 3.5));
        // A grouped numeral is one count.
        assert_eq!(read(&ENGLISH_UNITS, "1 200 dollars and a half"), one("1 200 dollars and a half", 1200.5));
        assert_eq!(read(&SPANISH_UNITS, "1.200 euros y medio"), one("1.200 euros y medio", 1200.5));
    }

    #[test]
    fn a_hundred_or_a_scale_has_its_power_of_ten() {
        use crate::{DUTCH_UNITS, ENGLISH_UNITS, Grammar, SPANISH_UNITS};
        let (en, es, nl) = (ENGLISH_UNITS.lexicon(), SPANISH_UNITS.lexicon(), DUTCH_UNITS.lexicon());
        assert_eq!(scale_power(en, "hundred"), Some(2));
        assert_eq!(scale_power(en, "thousand"), Some(3));
        assert_eq!(scale_power(en, "million"), Some(6));
        assert_eq!(scale_power(es, "cien"), Some(2));
        assert_eq!(scale_power(es, "doscientos"), Some(2));
        assert_eq!(scale_power(es, "mil"), Some(3));
        assert_eq!(scale_power(nl, "honderd"), Some(2));
        assert_eq!(scale_power(nl, "duizend"), Some(3));
        for (units, word) in [(en, "five"), (en, "twenty"), (es, "cinco"), (nl, "drie"), (en, "dollars")] {
            assert_eq!(scale_power(units, word), None, "{word}");
        }
    }

    #[test]
    fn the_unit_dims_follow_the_number_dims_without_a_gap() {
        let dims = [RAW, UNIT, QTY, CODE, SCALE_WORD, TIME, COUNTRY].map(|d| d.0);
        assert_eq!(dims, std::array::from_fn(|i| NUMBER_DIMS + i as u16));
        assert_eq!(UNIT_DIMS, NUMBER_DIMS + dims.len() as u16);
        assert_eq!(code_unit("usd"), Some(Unit::Currency(CurrencyUnit::Code(code("usd").unwrap()))));
        assert_eq!(code_unit("zzz"), None);
    }
}
