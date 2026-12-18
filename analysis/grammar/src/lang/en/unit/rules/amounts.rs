use super::*;

use turbo_unicode::category::{GeneralCategory, general_category};

use crate::engine::Grammar;
use crate::lang::en::unit::ENGLISH_UNITS;
use crate::lang::en::{DOZEN, ENGLISH, NEG_WORD};

// Quantities.

pub(super) fn b_amount_unit(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    quantity(num(&v[0]).value, unit(&v[1]))
}

pub(super) fn b_unit_amount(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    quantity(num(&v[1]).value, unit(&v[0]))
}

/// `$3.5m`, `€2bn`.
pub(super) fn b_unit_amount_multiplier(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    quantity(num(&v[1]).value.checked_mul(pow10(term(&v[2]).0)?)?, unit(&v[0]))
}

/// `75 USD million`.
pub(super) fn b_amount_unit_scale(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    quantity(num(&v[0]).value.checked_mul(pow10(term(&v[2]).0)?)?, unit(&v[1]))
}

pub(super) fn million_code(v: &Value) -> Option<Unit> {
    Some(Unit::Currency(CurrencyUnit::Code(code(CODES[term(v).0 as usize].0)?)))
}

/// `30 MUSD`.
pub(super) fn b_amount_million_code(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    quantity(num(&v[0]).value.checked_mul(pow10(6)?)?, million_code(&v[1])?)
}

/// `MAUD 60`.
pub(super) fn b_million_code_amount(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    quantity(num(&v[1]).value.checked_mul(pow10(6)?)?, million_code(&v[0])?)
}

/// `13 dollars and 45 cents`, `10 $ 30 cent`, `3 pounds 20 pence`.
pub(super) fn b_major_minor(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let (major, n) = (qty(&v[0]), num(&v[1]));
    let Unit::Currency(CurrencyUnit::Minor(m)) = unit(&v[2]) else { return None };
    let Unit::Currency(c) = major.unit() else { return None };
    let (of, e) = m.major();
    let fits = of == c
        || (m == Minor::Cent && c.has_hundredths())
        || (of.currency() == c.currency() && of.currency().is_some());
    if !fits || !n.value.is_integer() || n.value.is_negative() || n.value >= pow10(i64::from(e))? {
        return None;
    }
    quantity(major.value().checked_add(n.value.shift(-i32::from(e))?)?, major.unit())
}

/// `5 dollars and a half`, `3 USD and half`, `-3 dollars and a half`: a
/// whole count of a unit of money and half of that unit, 5.5 dollars as
/// `5.5 dollars` is, so a rate can follow (`5 dollars and a half per
/// hour`). The count is a numeral of digits right before the unit, plain
/// or grouped (`1,200 dollars and a half`, `1 200`), so a fraction (`3.5
/// dollars and a half`, `1.200` read as 1.2) or a scale (`5 million
/// dollars and a half`) has no such reading. The half can stand on the next line, as
/// it can where a query joins it to the money, but not past a paragraph
/// break or a web address the lexer skips (`5 dollars https://example.com
/// and a half`), which a query does not join across either. A half before another unit, a percent word or `%` (`3 dollars
/// and a half liter`, `5 dollars and a half percent`), a currency or per
/// mille sign (`5 dollars and a half €`, `50 € and a half £`), a temporal
/// reference (`5 dollars and a half an hour ago`, `5 dollars and a half
/// past six`, see [`clock_after_half`]) or a dash with a word or
/// number after it (`a half-hour`, `a half - hour`, `half-price`) stays
/// with what follows. A sign with a digit glued after it starts the next
/// amount, so `5 dollars and a half $3` keeps 5.5.
pub(super) fn b_major_half(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    let major = qty(&v[0]);
    let and = if ctx.word(ctx.end - 2) == "and" { ctx.end - 2 } else { ctx.end - 3 };
    let count = and.checked_sub(2).filter(|&c| c >= ctx.start)?;
    let digits = ctx.lexeme(count).kind == Kind::Numeral && whole_digits(ctx.raw(count), ctx.lexed.numeral(count));
    let punct_sign = (ctx.start..count).all(|i| ctx.lexeme(i).kind == Kind::Punct);
    // A written sign word right before the count signs the money too:
    // `minus 5 dollars and a half` is -5.5, as its twin is.
    let neg_word = ctx.start + 1 == count
        && ctx.lexeme(ctx.start).kind == Kind::Word
        && ENGLISH.lexicon().lookup(ctx.word(ctx.start)).iter().any(|e| e.dim == NEG_WORD);
    let signed = punct_sign || neg_word;
    let paragraph_break = (count..ctx.end - 1).any(|i| {
        crate::engine::paragraph_break_in(&ctx.text[ctx.lexeme(i).end as usize..ctx.lexeme(i + 1).start as usize])
    });
    // A percent word is no unit of this grammar, but `a half percent` is
    // an amount of its own.
    let unit_after = ctx.after().is_some_and(|a| {
        ctx.word(a) == "%"
            || ctx.lexeme(a).kind == Kind::Word
                && (matches!(ctx.word(a), "percent" | "percents" | "percentage" | "percentages")
                    || ENGLISH_UNITS.lexicon().lookup(ctx.word(a)).iter().any(|e| e.dim.0 >= ENGLISH.dims()))
    });
    // A currency or per mille sign after the half, in one paragraph, is
    // the half's unit as a unit word is, unless a digit is glued to it.
    let sign_after = ctx.after().is_some_and(|a| {
        ctx.punct(a).is_some_and(|c| is_currency_sign(c) || c == '\u{2030}')
            && ctx.joins_previous(a)
            && !(a + 1 < ctx.lexed.len() && ctx.lexeme(a + 1).glued && ctx.lexeme(a + 1).kind == Kind::Numeral)
    });
    let temporal_after = ctx.end + 2 < ctx.lexed.len()
        && ctx.lexeme(ctx.end).kind == Kind::Word
        && matches!(ctx.word(ctx.end), "a" | "an")
        && ctx.lexeme(ctx.end + 1).kind == Kind::Word
        && ENGLISH_UNITS.lexicon().lookup(ctx.word(ctx.end + 1)).iter().any(|e| e.dim == TIMEW)
        && ctx.lexeme(ctx.end + 2).kind == Kind::Word
        && is_temporal_reference_word(ctx.word(ctx.end + 2));
    // The half can start a count of its own: `and half a dozen eggs`,
    // `and a half million`. An article alone does not say so: `and a half
    // an hour` is a rate.
    let word = |i: usize| (i < ctx.lexed.len() && ctx.lexeme(i).kind == Kind::Word).then(|| ctx.word(i));
    let counts =
        |i: usize| word(i).is_some_and(|w| ENGLISH.lexicon().lookup(w).iter().any(|e| matches!(e.dim, SCALE | DOZEN)));
    let count_after = counts(ctx.end) || matches!(word(ctx.end), Some("a" | "an")) && counts(ctx.end + 1);
    // A dash after the half joins it to the word after the dash, in one
    // paragraph: `a half-hour`, `a half-liter`, `half-price`, `a half -
    // hour`.
    let dash_after = ctx.after().is_some_and(|a| {
        ctx.punct(a).is_some_and(|c| general_category(c) == GeneralCategory::Pd)
            && ctx.joins_previous(a)
            && ctx.joins_previous(a + 1)
            && ctx.lexeme(a + 1).kind != Kind::Punct
    });
    if !digits
        || !signed
        || paragraph_break
        || ctx.has_skipped_address()
        || unit_after
        || sign_after
        || temporal_after
        || count_after
        || dash_after
        || clock_after_half(ctx)
    {
        return None;
    }
    // Dec normalizes -0 to zero. The written sign still applies to the half.
    let negative = major.value().is_negative()
        || neg_word
        || (major.value().is_zero() && (ctx.start..count).any(|i| matches!(ctx.raw(i), "-" | "\u{2212}")));
    let half = Dec::from_i64(if negative { -5 } else { 5 }).shift(-1)?;
    quantity(major.value().checked_add(half)?, major.unit())
}

/// Whether `past` and an hour follow the half in one paragraph, so the
/// half is the clock's: `5 dollars and a half past six` is 5 dollars and
/// half past six. The hour is what the clock rules read after `half
/// past`: a numeral of one or two digits up to 24 (`past 6`, `past 00`,
/// `past 6:30`), `one` to `twelve` (also before `dozen` or `hundred`),
/// `noon`, `midnight`, `mid night` or `a dozen`. `past due`, `past 25`,
/// `past thirteen`, `past midday` and `past 6.45` read no clock, and the
/// half stays the money's.
fn clock_after_half(ctx: &Ctx<'_>) -> bool {
    let (past, hour) = (ctx.end, ctx.end + 1);
    let word = |i: usize| (i < ctx.lexed.len() && ctx.lexeme(i).kind == Kind::Word).then(|| ctx.word(i));
    let hour_reads = match word(hour) {
        Some("a") => word(hour + 1) == Some("dozen"),
        Some("mid") => word(hour + 1) == Some("night"),
        Some(w) => HOUR_WORDS.contains(&w),
        None => {
            hour < ctx.lexed.len() && ctx.lexeme(hour).kind == Kind::Numeral && {
                let raw = ctx.raw(hour);
                raw.len() <= 2 && raw.parse::<u8>().is_ok_and(|n| n <= 24)
            }
        }
    };
    word(past) == Some("past") && ctx.joins_previous(past) && ctx.joins_previous(hour) && hour_reads
}

/// The hour words the clock rules read after `half past`.
const HOUR_WORDS: &[&str] = &[
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "noon",
    "midnight",
];

/// Whether a numeral written `raw` has the value `value` with every digit
/// in its whole part, as `5`, `1,200` and `1 200` have: `3.0`, `1.200`
/// read as 1.2 and `1,200.50` have a fraction.
fn whole_digits(raw: &str, value: Option<Dec>) -> bool {
    let digits: Vec<u8> = raw.bytes().filter(u8::is_ascii_digit).collect();
    value == Some(Dec::from_digits(&digits, b""))
}

/// `15 dollars 50`, `c $ 100 and fifty`: a bare count of hundredths ends
/// the sentence or a clause, or comes before `more`, `less`, `extra` or
/// `each`, so `15 dollars 3 times` is no 15.03.
pub(super) fn b_major_hundredths(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    let (major, n) = (qty(&v[0]), num(&v[1]));
    let sign = |i: usize| ctx.punct(i).is_some_and(is_currency_sign);
    // `5 $10` is 5 and $10, not 5.10.
    if (ctx.start + 2..ctx.end).any(|i| ctx.lexeme(i).kind == Kind::Numeral && ctx.lexeme(i).glued && sign(i - 1)) {
        return None;
    }
    let ends = match ctx.after() {
        None => true,
        Some(a) => match ctx.lexeme(a).kind {
            Kind::Punct => !sign(a),
            Kind::Word => matches!(ctx.word(a), "and" | "or" | "but" | "more" | "less" | "extra" | "each"),
            Kind::Numeral => false,
        },
    };
    if !ends {
        return None;
    }
    quantity(major.value().checked_add(n.value.shift(-2)?)?, major.unit())
}

pub(super) fn is_currency_sign(c: char) -> bool {
    general_category(c) == GeneralCategory::Sc
}

/// `$5 per hour`, `20 euros a day`: a money amount as a rate.
pub(super) fn b_money_rate(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let q = qty(&v[0]);
    let Unit::Currency(c) = q.unit() else { return None };
    quantity(q.value(), Unit::Rate(Rate::Currency(c, per(term(&v[1]).0))))
}

/// `$20 an hour`, but not the `a year earlier` of a date.
pub(super) fn b_money_rate_a(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    if not_temporal_reference(ctx) { b_money_rate(v, ctx) } else { None }
}

/// `6 foot 2`, `10 stone 4`, `5 pounds 8`: a bare minor count (below
/// 12, 14 or 16) added to a foot, stone or pound quantity, ending
/// its clause as the bare hundredths of money do, so `6 foot 2
/// times` leaves both numbers alone.
pub(super) fn b_major_minor_bare(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    let (major, n) = (qty(&v[0]), num(&v[1]));
    let div = match major.unit() {
        Unit::Length(Length::Foot) => 12,
        Unit::Weight(Weight::Stone) => 14,
        Unit::Weight(Weight::Pound) => 16,
        _ => return None,
    };
    if !n.value.is_integer() || n.value >= Dec::from_i64(div) {
        return None;
    }
    // The full compound ends in a number, so selection no longer sees
    // `pounds` as its last word. Apply the existing word-sense guard at
    // the major unit's boundary; explicit `lb` remains unambiguous weight.
    if major.unit() == Unit::Weight(Weight::Pound)
        && let Some(at) = (ctx.start..ctx.end)
            .rev()
            .find(|&i| ctx.lexeme(i).kind == Kind::Word && matches!(ctx.word(i), "pound" | "pounds"))
        && !ENGLISH_UNITS.stands(major.value(), major.unit(), &Ctx { end: at + 1, ..*ctx })
    {
        return None;
    }
    let ends = match ctx.after() {
        None => true,
        Some(a) => match ctx.lexeme(a).kind {
            Kind::Punct => true,
            Kind::Word => matches!(
                ctx.word(a),
                "and"
                    | "or"
                    | "but"
                    | "more"
                    | "less"
                    | "extra"
                    | "each"
                    | "tall"
                    | "long"
                    | "high"
                    | "wide"
                    | "deep"
                    | "thick"
                    | "heavy"
            ),
            Kind::Numeral => false,
        },
    };
    if !ends {
        return None;
    }
    quantity(major.value().checked_add(n.value.checked_div(Dec::from_i64(div))?)?, major.unit())
}

/// `5 ft 2 in`, `5 feet and 2 inches`.
pub(super) fn b_feet_inches(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let (f, n) = (qty(&v[0]), num(&v[1]));
    if n.value >= Dec::from_i64(12) {
        return None;
    }
    quantity(f.value().checked_add(n.value.checked_div(Dec::from_i64(12))?)?, f.unit())
}

/// `6'2"`, `6′2″`: feet and inches with marks.
pub(super) fn b_feet_inch_marks(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let (f, n) = (num(&v[0]), num(&v[1]));
    quantity(f.value.checked_add(n.value.checked_div(Dec::from_i64(12))?)?, Unit::Length(Length::Foot))
}

pub(super) fn b_feet_mark(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    quantity(num(&v[0]).value, Unit::Length(Length::Foot))
}

/// `2 m dollars`, `4.5 bn euros`.
pub(super) fn b_amount_multiplier_unit(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    quantity(num(&v[0]).value.checked_mul(pow10(term(&v[1]).0)?)?, unit(&v[2]))
}

pub(super) fn b_age(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let age = match Time::of(term(&v[1]).0) {
        Time::Day => Age::Day,
        Time::Week => Age::Week,
        Time::Month => Age::Month,
        _ => Age::Year,
    };
    quantity(num(&v[0]).value, Unit::Age(age))
}

pub(super) fn b_age_years(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    quantity(num(&v[0]).value, Unit::Age(Age::Year))
}

/// `age 87`, `aged 87`, in lowercase or at the start of a sentence.
pub(super) fn b_age_stated(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    let opens = ctx.before().is_none_or(|p| ctx.lexeme(p).kind == Kind::Punct);
    if has_upper(raw(ctx, ctx.start)) && !opens {
        return None;
    }
    quantity(num(&v[0]).value, Unit::Age(Age::Unstated))
}
