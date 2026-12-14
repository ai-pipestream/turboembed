//! What the Spanish, Italian, Dutch and Portuguese unit grammars share:
//! the dims of their unit rules, the word type of their lexicons, and the
//! rule bodies that read nothing of a language but its word and time
//! tables ([`UnitWords`]).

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

/// A unit word of a language's lexicon.
pub(crate) struct Word {
    pub word: &'static str,
    pub unit: Unit,
    pub flags: u8,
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

/// A unit word, read as bytes when written with a capital `B` (`MB`), and
/// `o`, `oc`, `of` and `ok` only after `º`.
pub(crate) fn raw<L: UnitWords>(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    let (i, _) = v[0].term()?;
    let entry = L::WORDS.get(i as usize)?;
    if matches!(entry.word, "o" | "oc" | "of" | "ok") && !ctx.raw(ctx.start).starts_with('º') {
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

/// A currency code. Codes that are also common words are codes only in
/// capitals.
pub(crate) fn coded(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    let code = CODES.get(v[0].term()?.0 as usize)?.0;
    if matches!(code, "all" | "cop" | "dem" | "esp" | "las" | "mad" | "pen" | "son" | "try")
        && ctx.raw(ctx.start).chars().any(turbo_unicode::props::lowercase)
    {
        return None;
    }
    Some(Value::Unit(code_unit(code)?))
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
    matches!(u, Unit::Temperature(Temperature::Celsius | Temperature::Fahrenheit | Temperature::Kelvin))
        .then_some(Value::Unit(u))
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
/// in threes by one mark (`1,200`, `1.200`, `1,000,000`); `None` for any
/// other numeral (`1.5`, `1,20`, `1,200.5`).
fn digit_count(raw: &str) -> Option<Dec> {
    let mark = raw.bytes().find(|b| !b.is_ascii_digit());
    let mut groups = raw.split(|c: char| Some(c as u32) == mark.map(u32::from));
    let first = groups.next()?;
    let grouped = mark.is_none() || (1..=3).contains(&first.len()) && groups.all(|g| g.len() == 3);
    if first.is_empty() || !grouped {
        return None;
    }
    raw.bytes().filter(|b| Some(*b) != mark).try_fold(Dec::ZERO, |n, b| {
        if !b.is_ascii_digit() {
            return None;
        }
        n.checked_mul(Dec::from_i64(10))?.checked_add(Dec::from_i64(i64::from(b - b'0')))
    })
}

/// A whole amount of money in any currency, which half of its unit can
/// follow: `5 dollars and a half`, `5 euros y medio`.
pub(crate) fn whole_money(v: &Value) -> bool {
    v.quantity().is_some_and(|q| matches!(q.unit(), Unit::Currency(_)) && q.value().is_integer())
}

/// `5 dollars and a half`, `5 euros y medio`, `3 euro en een half`: a
/// whole count of a unit of money, the word `link` and half of that unit,
/// read as its decimal (5.5 dollars) so a rate can follow. The count is
/// right before the unit, a numeral of digits after an optional sign
/// (`-3`), plain or grouped in threes (`1,200` where it is twelve
/// hundred), or words below a hundred (`three`, `twenty-five`, `treinta
/// y cinco`), so a fraction (`3.5 dollars and a half`), a scale (`5
/// million dollars and a half`) or a hundred has no such reading. Nor
/// does a count that goes on before the match (`one hundred and five
/// dollars and a half`, `1 200 euros y medio`): the match would read
/// only its last part. The half stays on the money's line, and a half
/// before another unit of `units` is that unit's: `3 dollars and a half
/// liter`. A negative amount takes the half away from zero.
pub(crate) fn money_and_half(v: &[Value], ctx: &Ctx<'_>, link: &str, units: &Lexicon) -> Option<Value> {
    let major = v[0].quantity()?;
    let at = if ctx.word(ctx.end - 2) == link { ctx.end - 2 } else { ctx.end - 3 };
    let count = at.checked_sub(2).filter(|&c| c >= ctx.start)?;
    let written = |i: usize| units.lookup(ctx.word(i)).iter().any(|e| COUNT_WORDS.contains(&e.dim));
    let number =
        |i: usize| ctx.lexeme(i).kind == Kind::Numeral || written(i) || scale_power(units, ctx.word(i)).is_some();
    let digits = ctx.lexeme(count).kind == Kind::Numeral
        && digit_count(ctx.raw(count)).is_some_and(|n| n == major.value().abs());
    let words = written(count);
    let lead =
        (ctx.start..count).all(|i| ctx.lexeme(i).kind == Kind::Punct || words && (written(i) || ctx.word(i) == link));
    let joined = |i: usize| ctx.word(i) == link || ctx.is_punct(i, '-');
    let before = ctx.before().and_then(|b| if joined(b) { b.checked_sub(1) } else { Some(b) });
    let line_break = (count..ctx.end - 1).any(|i| {
        let gap = &ctx.text[ctx.lexeme(i).end as usize..ctx.lexeme(i + 1).start as usize];
        gap.chars().any(|c| turbo_unicode::whitespace::is_line_break(c as u32))
    });
    let unit_after = ctx.after().is_some_and(|a| {
        ctx.lexeme(a).kind == Kind::Word && units.lookup(ctx.word(a)).iter().any(|e| e.dim.0 >= NUMBER_DIMS)
    });
    if !(digits || words) || !lead || before.is_some_and(number) || line_break || unit_after {
        return None;
    }
    let half = Dec::from_i64(if major.value().is_negative() { -5 } else { 5 }).shift(-1)?;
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
        for raw in ["1,20", "1.5", "1,200.5", "1.200,5", "1234,567", ",200", "1,,200", "1,200,"] {
            assert_eq!(digit_count(raw), None, "{raw}");
        }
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
