//! What the Spanish, Italian, Dutch and Portuguese unit grammars share:
//! the dims of their unit rules, the word type of their lexicons, and the
//! rule bodies that read nothing of a language but its word and time
//! tables ([`UnitWords`]).

use turbo_unicode::category::{GeneralCategory, general_category};

use crate::dec::Dec;
use crate::engine::{Ctx, Dim, Entry, Kind, Lexicon, Output, Rule, node, word as literal};
use crate::unit::{
    CurrencyUnit, DurationUnit, Energy, Frequency, Generic, Information, Length, Per, Power, Rate, Speed, Temperature,
    Unit, Volume, Weight,
    currency::{CODES, code},
};
use crate::value::{Quantity, Value};

/// The Italian and Portuguese number grammars use the same dimensions
/// for numbers and percentages.
pub(super) const BASIC_NUMBER: Dim = Dim(6);
pub(super) const PERCENT_SIGN: Rule = Rule {
    name: "pct_sign",
    dim: super::en::PCT,
    items: &[node(BASIC_NUMBER), literal("%")],
    weight: 0,
    build: super::en::rules::b_percent_after,
};

pub(super) fn basic_number_output(dim: Dim) -> Option<Output> {
    match dim {
        BASIC_NUMBER => Some(Output::Number),
        super::en::PCT => Some(Output::Percent),
        _ => None,
    }
}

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
/// A symbol of the shared unit table, a unit only as written there
/// ([`Unit::from_symbol`]): `kHz` and `MW`, never `khz` or `mW`.
pub(crate) const SYMBOL: u8 = 8;
/// A unit only with a lowercase letter (`Tm`, not the trademark sign `TM`).
pub(crate) const NOT_CAPS: u8 = 16;
/// A unit whose prefix letter is lowercase and whose litre letter may be
/// either (`dl` or `dL`, not `DL` or `Dl`).
pub(crate) const LOWER_PREFIX: u8 = 32;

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

/// The symbols of `turbo-numeric`'s default unit set that no language's
/// own words name, read the same in every one of these grammars. A
/// [`RAW`] entry past the end of a language's words indexes this table.
pub(crate) const SYMBOLS: &[Word] = &[
    w("yd", Unit::Length(Length::Yard), SYMBOL),
    w("mph", Unit::Speed(Speed::Per(Length::Mile, Per::Hour)), SYMBOL),
    w("kph", Unit::Speed(Speed::Per(Length::Kilometer, Per::Hour)), SYMBOL),
    w("tb", Unit::Information(Information::Terabit), 0),
    w("pb", Unit::Information(Information::Petabit), 0),
    w("ns", Unit::Duration(DurationUnit::Nanosecond), SYMBOL),
    w("ms", Unit::Duration(DurationUnit::Millisecond), SYMBOL),
    w("hz", Unit::Frequency(Frequency::Hertz), SYMBOL),
    w("khz", Unit::Frequency(Frequency::Kilohertz), SYMBOL),
    w("mhz", Unit::Frequency(Frequency::Megahertz), SYMBOL),
    w("ghz", Unit::Frequency(Frequency::Gigahertz), SYMBOL),
    w("kw", Unit::Power(Power::Kilowatt), SYMBOL),
    w("mw", Unit::Power(Power::Megawatt), SYMBOL),
    w("gw", Unit::Power(Power::Gigawatt), SYMBOL),
    w("kwh", Unit::Energy(Energy::KilowattHour), SYMBOL),
];

/// The unit word a [`RAW`] entry of `L` indexes: one of `L`'s words, or
/// past them one of the [`SYMBOLS`].
pub(crate) fn word<L: UnitWords>(i: i64) -> Option<&'static Word> {
    let i = usize::try_from(i).ok()?;
    L::WORDS.get(i).or_else(|| SYMBOLS.get(i - L::WORDS.len()))
}

/// The lexicon entries of `L`'s unit tables and the shared [`SYMBOLS`],
/// the currency codes and the scale letters `c` and `f`.
pub(crate) fn entries<L: UnitWords>() -> Vec<Entry> {
    let e = |word, dim, value, flags| Entry { word, dim, value, flags };
    let mut out: Vec<_> =
        L::WORDS.iter().chain(SYMBOLS).enumerate().map(|(i, w)| e(w.word, RAW, i as i64, w.flags)).collect();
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
/// `o`, `oc`, `of` and `ok` only after `º`, a [`LOWER`] word only when
/// written without a capital, a [`SYMBOL`] only as the shared unit table
/// writes it, a [`NOT_CAPS`] word only with a lowercase letter, and a
/// [`LOWER_PREFIX`] word only when its first letter is lowercase.
pub(crate) fn raw<L: UnitWords>(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    let (i, flags) = v[0].term()?;
    let entry = word::<L>(i)?;
    if !spelled(entry, flags, ctx.raw(ctx.start)) {
        return None;
    }
    let mut unit = entry.unit;
    if ctx.raw(ctx.start).ends_with('B') {
        unit = match unit {
            Unit::Information(Information::Megabit) => Unit::Information(Information::Megabyte),
            Unit::Information(Information::Gigabit) => Unit::Information(Information::Gigabyte),
            Unit::Information(Information::Kilobit) => Unit::Information(Information::Kilobyte),
            Unit::Information(Information::Terabit) => Unit::Information(Information::Terabyte),
            Unit::Information(Information::Petabit) => Unit::Information(Information::Petabyte),
            u => u,
        };
    }
    Some(Value::Unit(unit))
}

/// Whether `written` may be the unit word `entry` with the lexicon flags
/// `flags`: a [`LOWER`] word has no capital, a [`NOT_CAPS`] word has a
/// lowercase letter, a [`LOWER_PREFIX`] word has a lowercase first letter,
/// and a [`SYMBOL`] is written as the shared unit table writes it. [`raw`]
/// reads a unit by this rule and [`kelvin_amount`] looks for the unit after
/// a bare `k` by it, so the two agree.
fn spelled(entry: &Word, flags: u8, written: &str) -> bool {
    !(flags & LOWER != 0 && written.chars().any(char::is_uppercase))
        && (flags & NOT_CAPS == 0 || written.chars().any(char::is_lowercase))
        && !(flags & LOWER_PREFIX != 0 && written.chars().next().is_some_and(char::is_uppercase))
        && (flags & SYMBOL == 0 || Unit::from_symbol(written) == Some(entry.unit))
        && entry.accepts_spelling(written)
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
        lexicon
            .lookup(ctx.word(i))
            .iter()
            .any(|e| e.dim == RAW && word::<L>(e.value).is_some_and(|w| unit(w) && w.accepts_spelling(ctx.raw(i))))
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
            RAW => self::word::<L>(e.value).is_some_and(|w| spelled(w, e.flags, ctx.raw(i))),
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
/// percent, nor is it before a currency, percent or per mille sign in
/// one paragraph (`por cien €`, `por cien%`).
fn percent_at(ctx: &Ctx<'_>, a: usize, units: &Lexicon) -> bool {
    let sign = |c: char| general_category(c) == GeneralCategory::Sc || matches!(c, '%' | '\u{2030}');
    let counted = |end: usize| {
        end < ctx.lexed.len()
            && (ctx.lexeme(end).kind == Kind::Word
                && units.lookup(ctx.word(end)).iter().any(|e| e.dim.0 >= NUMBER_DIMS)
                || ctx.joins_previous(end) && ctx.punct(end).is_some_and(sign))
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
/// right before the unit, a numeral of digits, plain or grouped (`1,200`
/// in English, `1.200` in Spanish and Dutch), after an optional sign or
/// negation word (`-3`, `minus 3`) or words below a hundred (`three`,
/// `twenty-five`, `treinta y cinco`), so a fraction (`3.5 dollars and a
/// half`, `3.0`), a scale (`5 million dollars and a half`) or a hundred
/// has no such reading. The half can stand on the next line, as it can where a
/// query joins it to the money, but not past a paragraph break or a web
/// address the lexer skips (`5 dollars https://example.com and a half`),
/// which a query does not join across either. A half
/// before another unit of `units`, a percent word, or a currency or per
/// mille sign in one paragraph is that word's or sign's (`3 dollars and a
/// half liter`, `5 euro en een half procent`, `50 € y medio $`; a sign
/// with a digit glued after it starts the next amount), a half
/// before a scale or dozen word starts a count of its own (`5 euros y
/// medio millón`), and a half with a dash and a word or number after it,
/// in one paragraph, is joined to that word (`a half-hour`, `a half -
/// hour`, `medio-litro`). A negative amount takes the half away from zero.
pub(crate) fn money_and_half(v: &[Value], ctx: &Ctx<'_>, link: &str, units: &Lexicon) -> Option<Value> {
    let major = v[0].quantity()?;
    let at = if ctx.word(ctx.end - 2) == link { ctx.end - 2 } else { ctx.end - 3 };
    let count = at.checked_sub(2).filter(|&c| c >= ctx.start)?;
    let written = |i: usize| units.lookup(ctx.word(i)).iter().any(|e| COUNT_WORDS.contains(&e.dim));
    let num_word = |i: usize| {
        ctx.lexeme(i).kind == Kind::Word && units.lookup(ctx.word(i)).iter().any(|e| NUMBER_WORDS.contains(&e.dim))
    };
    let digits = ctx.lexeme(count).kind == Kind::Numeral && whole_digits(ctx.raw(count), ctx.lexed.numeral(count));
    let words = written(count);
    let lead = (ctx.start..count).all(|i| {
        ctx.lexeme(i).kind == Kind::Punct
            || i == ctx.start && units.lookup(ctx.word(i)).iter().any(|e| e.dim == NEG_WORD)
            || words && (written(i) || ctx.word(i) == link)
    });
    // Reject a written sub-span that starts inside a larger written number
    // (for example `five` inside `one hundred and five` or `ciento cinco`).
    let mid_number = words
        && ctx
            .before()
            .is_some_and(|p| num_word(p) || (ctx.word(p) == link || ctx.is_punct(p, '-')) && p > 0 && num_word(p - 1));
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
    let sign_after = ctx.after().is_some_and(|a| {
        ctx.punct(a).is_some_and(|c| general_category(c) == GeneralCategory::Sc || c == '\u{2030}')
            && ctx.joins_previous(a)
            && !(a + 1 < ctx.lexed.len() && ctx.lexeme(a + 1).glued && ctx.lexeme(a + 1).kind == Kind::Numeral)
    });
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
        || ctx.has_skipped_address()
        || unit_after
        || percent_after
        || sign_after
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

/// Whether a numeral written `raw` has the value `value` with every digit
/// in its whole part, as `5`, `1,200` and `1 200` have: `3.0`, `1.200`
/// read as 1.2 in English and `1,200.50` have a fraction.
fn whole_digits(raw: &str, value: Option<Dec>) -> bool {
    let digits: Vec<u8> = raw.bytes().filter(u8::is_ascii_digit).collect();
    value == Some(Dec::from_digits(&digits, b""))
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
        let symbols = SYMBOLS.iter().enumerate().map(|(i, w)| (w.word, i as i64 + 2));
        assert_eq!(of(RAW), [("km", 0), ("lb", 1)].into_iter().chain(symbols).collect::<Vec<_>>());
        assert_eq!(word::<Two>(1).map(|w| w.word), Some("lb"));
        assert_eq!(word::<Two>(2).map(|w| w.word), Some("yd"));
        assert!(word::<Two>(2 + SYMBOLS.len() as i64).is_none());
        assert!(word::<Two>(-1).is_none());
        assert_eq!(of(TIME), [("h", 0)]);
        assert_eq!(of(COUNTRY), [("x", 0)]);
        assert_eq!(of(SCALE_WORD), [("c", 0), ("f", 1)]);
        assert_eq!(of(CODE).len(), CODES.len());
        assert!(all.iter().filter(|e| e.dim == CODE).all(|e| e.flags == PREFIX));
        assert_eq!(all.len(), 2 + SYMBOLS.len() + 1 + 1 + 2 + CODES.len());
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
