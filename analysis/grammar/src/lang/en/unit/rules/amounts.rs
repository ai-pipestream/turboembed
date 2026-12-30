use super::*;

use turbo_unicode::category::{GeneralCategory, general_category};

use crate::engine::Grammar;
use crate::lang::en::unit::ENGLISH_UNITS;
use crate::lang::en::{DOZEN, ENGLISH};
use crate::lang::unit_pack::money_and_half;

// Quantities.

pub(super) fn b_amount_unit(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    // The count of prefix money is spent there: `$5 and a half liter`
    // is no 5.5 liters.
    if crate::lang::half_count_is_prefix_money(ctx) {
        return None;
    }
    quantity(num(&v[0]).value, unit(&v[1]))
}

pub(super) fn b_unit_amount(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    // A half the number took in before a unit of its own is that
    // unit's: `$5 and a half dollars` is $5 and a half dollars.
    if half_of_what_follows(ctx) {
        return None;
    }
    // In "20 USD 3½ kg" and "20$ 1/2 g", the code or trailing
    // sign closes the price. A sign glued to the next number in
    // "12/25$40 day pass" opens the price instead.
    if ctx.before().is_some_and(|i| ctx.lexeme(i).kind == Kind::Numeral)
        && (code(ctx.word(ctx.start)).is_some()
            || ctx.lexeme(ctx.start).glued
                && !ctx.lexeme(ctx.start + 1).glued
                && ctx.punct(ctx.start).is_some_and(is_currency_sign))
        && ctx.joins_previous(ctx.start)
        && ctx.after().is_some_and(|i| {
            ctx.joins_previous(i)
                && (ctx.is_punct(i, '%')
                    || ENGLISH.lexicon().lookup(ctx.word(i)).iter().any(|e| e.dim == crate::lang::en::PCT_WORD)
                    || ENGLISH_UNITS
                        .lexicon()
                        .lookup(ctx.word(i))
                        .iter()
                        .any(|e| matches!(e.dim, UWORD | TIMEW | TSCALE | DEG)))
        })
    {
        return None;
    }
    // A unit right after its own count closes that amount: `10 USD
    // minus 5 USD` is no `USD minus 5`, as in Spanish subtraction.
    let counts = |p: usize| {
        ctx.lexeme(p).kind == Kind::Numeral || ENGLISH.lexicon().lookup(ctx.word(p)).iter().any(|e| e.dim.0 <= DOZEN.0)
    };
    if ctx.start + 1 < ctx.end
        && matches!(ctx.word(ctx.start + 1), "minus" | "negative")
        && ctx.before().is_some_and(counts)
    {
        return None;
    }
    quantity(num(&v[1]).value, unit(&v[0]))
}

/// Whether the half that ends prefix money stands before an article
/// and a time word that is no temporal reference: `$5 and a half an
/// hour` is the rate 5.5 dollars an hour, as its word twin reads in
/// [`b_major_half`], and no 5 dollars beside half an hour. `$5 and a
/// half an hour ago` keeps the half with the reference.
fn half_before_rate(ctx: &Ctx<'_>) -> bool {
    let word = |i: usize| (i < ctx.lexed.len() && ctx.lexeme(i).kind == Kind::Word).then(|| ctx.word(i));
    ctx.word(ctx.end - 1) == "half"
        && matches!(word(ctx.end), Some("a" | "an"))
        && word(ctx.end + 1).is_some_and(|w| ENGLISH_UNITS.lexicon().lookup(w).iter().any(|e| e.dim == TIMEW))
        && !word(ctx.end + 2).is_some_and(is_temporal_reference_word)
}

/// Whether the half that ends the number of prefix money belongs to
/// what follows it: to a unit of its own (`$5 and a half dollars`,
/// but not the rate of [`half_before_rate`]) or to a clock (`$5 and a
/// half past six`, see [`clock_after_half`]).
fn half_of_what_follows(ctx: &Ctx<'_>) -> bool {
    !half_before_rate(ctx) && crate::lang::half_ends_before_own_unit(ctx, "and")
        || ctx.word(ctx.end - 1) == "half" && clock_after_half(ctx)
}

/// `minus $5`, `negative USD 5`: a negation word before prefix money
/// negates it, as it does before the number in `minus 5 dollars`.
/// The halved number refuses a half that belongs to what follows, as
/// in [`b_unit_amount`], so `minus $5 and a half dollars` and `minus
/// $5 and a half past six` split as their word twins do.
pub(super) fn b_neg_unit_amount(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    if half_of_what_follows(ctx) || !crate::lang::en::rules::neg_word_opens(ctx, ctx.start) {
        return None;
    }
    quantity(num(&v[2]).value.negated(), unit(&v[1]))
}

/// `minus $3.5m`: the negated glued multiplier form.
pub(super) fn b_neg_unit_amount_multiplier(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    if !crate::lang::en::rules::neg_word_opens(ctx, ctx.start) {
        return None;
    }
    let value = num(&v[2]).value;
    if value.is_negative() {
        return None;
    }
    quantity(value.checked_mul(pow10(term(&v[3]).0)?)?.negated(), unit(&v[1]))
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

/// `13 dollars and 45 cents`, `10 $ 30 cent`, `3 pounds 20 pence`. A
/// compound after money a negation word opens does not read the
/// amount back unsigned: `minus $5 one cent` is no 5.01 with the
/// `minus` left over. The money that word opens takes the minor unit
/// under its sign instead, so `minus $5 and 50 cents` and `minus 5
/// dollars and 50 cents` are -5.50. No other negative amount takes
/// one.
pub(super) fn b_major_minor(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    if ctx
        .before()
        .is_some_and(|p| matches!(ctx.word(p), "minus" | "negative") && crate::lang::en::rules::neg_word_opens(ctx, p))
    {
        return None;
    }
    let (major, n) = (qty(&v[0]), num(&v[1]));
    let negated =
        matches!(ctx.word(ctx.start), "minus" | "negative") && crate::lang::en::rules::neg_word_opens(ctx, ctx.start);
    if major.value().is_negative() && !negated {
        return None;
    }
    let Unit::Currency(CurrencyUnit::Minor(m)) = unit(&v[2]) else { return None };
    let Unit::Currency(c) = major.unit() else { return None };
    let (of, e) = m.major();
    let fits = of == c
        || (m == Minor::Cent && c.has_hundredths())
        || (of.currency() == c.currency() && of.currency().is_some());
    if !fits || !n.value.is_integer() || n.value.is_negative() || n.value >= pow10(i64::from(e))? {
        return None;
    }
    let minor = n.value.shift(-i32::from(e))?;
    quantity(major.value().checked_add(if negated { minor.negated() } else { minor })?, major.unit())
}

/// `5 dollars and a half`, `3 USD and half`, `three dollars and a half`:
/// money and half of its unit as one amount, so a rate can follow (`5
/// dollars and a half per hour`); [`money_and_half`] says which. A half
/// before a temporal reference (`5 dollars and a half an hour ago`), a
/// clock (`5 dollars and a half past six`, see [`clock_after_half`]) or a
/// count of its own after an article (`5 dollars and half a dozen eggs`)
/// stays with what follows.
pub(super) fn b_major_half(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    let temporal_after = ctx.end + 2 < ctx.lexed.len()
        && ctx.lexeme(ctx.end).kind == Kind::Word
        && matches!(ctx.word(ctx.end), "a" | "an")
        && ctx.lexeme(ctx.end + 1).kind == Kind::Word
        && ENGLISH_UNITS.lexicon().lookup(ctx.word(ctx.end + 1)).iter().any(|e| e.dim == TIMEW)
        && ctx.lexeme(ctx.end + 2).kind == Kind::Word
        && is_temporal_reference_word(ctx.word(ctx.end + 2));
    // The half can start a count of its own after an article: `and half a
    // dozen eggs`. An article alone does not say so: `and a half an hour`
    // is a rate. [`money_and_half`] sees a count word right after the half.
    let word = |i: usize| (i < ctx.lexed.len() && ctx.lexeme(i).kind == Kind::Word).then(|| ctx.word(i));
    let counts = |w: &str| ENGLISH.lexicon().lookup(w).iter().any(|e| matches!(e.dim, SCALE | DOZEN));
    let count_after = matches!(word(ctx.end), Some("a" | "an")) && word(ctx.end + 1).is_some_and(counts);
    if temporal_after || count_after || clock_after_half(ctx) {
        return None;
    }
    money_and_half(v, ctx, "and", ENGLISH_UNITS.lexicon(), ENGLISH_UNITS.style())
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

/// `15 dollars 50`, `c $ 100 and fifty`: a bare count of hundredths ends
/// the sentence or a clause, or comes before `more`, `less`, `extra` or
/// `each`, so `15 dollars 3 times` is no 15.03.
pub(super) fn b_major_hundredths(v: &[Value], ctx: &Ctx<'_>, joined: bool) -> Option<Value> {
    // Hundredths after money a negation word opens do not read the
    // amount back unsigned, as in [`b_major_minor`]: `minus $5 and
    // 50` keeps the signed `minus $5`.
    // Zero has no numeric sign. A match can therefore include the
    // negation itself, as in "minus $A0 2". Only named cents may join it.
    let negated = |p| matches!(ctx.word(p), "minus" | "negative") && crate::lang::en::rules::neg_word_opens(ctx, p);
    if ctx.before().is_some_and(negated) || negated(ctx.start) || matches!(ctx.punct(ctx.start), Some('-' | '−')) {
        return None;
    }
    // In "$A40k two" and "CDN$ 1 23" the last count is separate.
    // An explicit "and" joins hundredths. Named cents have their own rule.
    let regional = |i| turbo_numeric::money::dollar_prefix(&ctx.text[ctx.lexeme(i).start as usize..]).is_some();
    if !joined && regional(ctx.start) {
        return None;
    }
    // Do not restart at the dollar sign inside "CDN$40".
    if ctx.is_punct(ctx.start, '$') && ctx.lexeme(ctx.start).glued && ctx.before().is_some_and(regional) {
        return None;
    }
    // A dozen count ends in its dozen word and counts items, never
    // hundredths: `5 dollars and a half dozen` is 5 dollars.
    if ENGLISH.lexicon().lookup(ctx.word(ctx.end - 1)).iter().any(|e| e.dim == DOZEN) {
        return None;
    }
    let (major, n) = (qty(&v[0]), num(&v[1]));
    let sign = |i: usize| ctx.punct(i).is_some_and(is_currency_sign);
    // "$A40k and 2" ends the price at the multiplier. Only look at
    // the end of the major amount: "two hundred dollars and 23" can
    // still name cents, and the count of hundredths can be several words.
    if joined
        && let Some(and) = (ctx.start + 1..ctx.end).rfind(|&i| ctx.word(i) == "and")
        && ENGLISH_UNITS.lexicon().lookup(ctx.word(and - 1)).iter().any(|e| matches!(e.dim, MULT | SCALE))
    {
        return None;
    }
    // `5 $10` is 5 and $10, not 5.10. In `A$1 and 23` the sign
    // belongs to the opening regional mark, not to a second amount.
    if (ctx.start + 2..ctx.end).any(|i| {
        ctx.lexeme(i).kind == Kind::Numeral
            && ctx.lexeme(i).glued
            && sign(i - 1)
            && !(i == ctx.start + 2 && regional(ctx.start))
    }) {
        return None;
    }
    // In "$5 3-5pm", "$5 7.4.2026" and "$5 3½ kg" the next
    // number continues past the apparent end of the clause.
    if let Some(a) = ctx.after() {
        let continues = ctx.punct(a).is_some_and(|c| matches!(c, '.' | '/' | ':' | '~') || turbo_unicode::props::dash(c))
                && ctx.joins_previous(a + 1)
                // The period in "15 dollars 50. 3 seats left" ends a sentence.
                && (!ctx.is_punct(a, '.') || ctx.lexeme(a + 1).glued)
                // The lexer treats non-ASCII decimal digits as punctuation.
                && (ctx.lexeme(a + 1).kind == Kind::Numeral
                    || ctx.punct(a + 1).is_some_and(|c| general_category(c) == GeneralCategory::Nd));
        let fraction = ENGLISH.lexicon().lookup(ctx.raw(a)).iter().any(|e| e.dim == crate::lang::en::VULGAR);
        let half = ctx.word(a) == "and" && ctx.joins_previous(a + 1) && {
            let next = a + 1 + usize::from(ctx.word(a + 1) == "a");
            ctx.joins_previous(next) && matches!(ctx.word(next), "half" | "quarter")
        };
        if continues || fraction || half {
            return None;
        }
    }
    let ends = match ctx.after() {
        None => true,
        Some(a) => match ctx.lexeme(a).kind {
            Kind::Punct => !sign(a) && !ctx.is_punct(a, '%'),
            Kind::Word => matches!(ctx.word(a), "and" | "or" | "but" | "more" | "less" | "extra" | "each"),
            Kind::Numeral => false,
        },
    };
    if !ends {
        return None;
    }
    quantity(major.value().checked_add(n.value.shift(-2)?)?, major.unit())
}

pub(crate) fn is_currency_sign(c: char) -> bool {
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

/// `5 ft 2 in`, `5 feet and 2 inches`. The inches of a negative length
/// lengthen it: `minus 5 feet 6 inches` is -5.5 feet.
pub(super) fn b_feet_inches(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let (f, n) = (qty(&v[0]), num(&v[1]));
    if n.value >= Dec::from_i64(12) {
        return None;
    }
    let inches = n.value.checked_div(Dec::from_i64(12))?;
    let inches = if f.value().is_negative() { inches.negated() } else { inches };
    quantity(f.value().checked_add(inches)?, f.unit())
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
