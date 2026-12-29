use super::*;

// Integers.

pub(super) fn b_word_int(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    int(Dec::from_i64(term(&v[0]).0), 0, SPELLED)
}

pub(super) fn b_tens_unit(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    int(Dec::from_i64(term(&v[0]).0 + term(&v[1]).0), 0, SPELLED)
}

pub(in crate::lang) fn b_numeral_int(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    Some(v[0])
}

pub(super) fn b_hundred(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let m = num(&v[0]);
    int(m.value.checked_mul(pow10(2))?, 2, m.flags | SPELLED)
}

pub(super) fn b_a_scale(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let s = term(&v[1]).0;
    int(pow10(s), s as i8, SPELLED)
}

pub(in crate::lang) fn b_scale(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let (m, s) = (num(&v[0]), term(&v[1]).0);
    // A plain digit integer takes any scale (`322 thousand`); otherwise
    // the multiplicand is below the scale, so `two hundred thousand`
    // reads and `two million thousand` does not.
    if !(m.grain == 0 && digits_only(&m)) && m.value >= pow10(s) {
        return None;
    }
    int(m.value.checked_mul(pow10(s))?, s as i8, m.flags | SPELLED)
}

pub(super) fn b_sum(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    sum_unless(v, ctx, before_multiplier)
}

/// A number and a smaller one after it (`twenty` `three`), unless the
/// pair comes before a word `before` says multiplies its first part.
pub(in crate::lang) fn sum_unless(v: &[Value], ctx: &Ctx<'_>, before: fn(&Ctx<'_>, i8) -> bool) -> Option<Value> {
    let (l, r) = (num(&v[0]), num(&v[1]));
    if r.grain >= l.grain || r.value >= pow10(i64::from(l.grain)) || before(ctx, l.grain) {
        return None;
    }
    int(l.value.checked_add(r.value)?, r.grain, l.flags | r.flags)
}

pub(in crate::lang) fn b_dozen(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let m = num(&v[0]);
    int(m.value.checked_mul(Dec::from_i64(12))?, 0, m.flags | SPELLED)
}

pub(super) fn b_a_dozen(_: &[Value], _: &Ctx<'_>) -> Option<Value> {
    int(Dec::from_i64(12), 0, SPELLED)
}

/// A number from its parts' sole child, unchanged.
pub(in crate::lang) fn b_same(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    Some(v[0])
}

pub(in crate::lang) fn b_numeral_scale(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let (m, s) = (num(&v[0]), term(&v[1]).0);
    let value = m.value.checked_mul(pow10(s))?;
    number(value, NumKind::of(value), DIGITS | SPELLED)
}

pub(in crate::lang) fn suffix(v: &[Value], e: i64) -> Option<Value> {
    let value = num(&v[0]).value.checked_mul(pow10(e))?;
    number(value, NumKind::of(value), DIGITS)
}

/// A capital `G` after digits is a billion, except the mobile network
/// generation of `5G`.
pub(in crate::lang) fn billions(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    if network_generation(&v[0], ctx) {
        return None;
    }
    suffix(v, 9)
}

/// A capital `T` after digits is a trillion, except the tonne of `5 T.
/// metrica`, where `plural` is the language's plural of the word for metric.
pub(in crate::lang) fn trillions(v: &[Value], ctx: &Ctx<'_>, plural: &str) -> Option<Value> {
    if before_metric(ctx, plural) {
        return None;
    }
    suffix(v, 12)
}

/// Whether the negation word at lexeme `at` (`minus`, `negative`,
/// `min`) opens a negation. A tolerance before it does not, in any
/// of its spellings: `plus or minus $5`, `plus and minus $5`,
/// `plus minus $5`, `plus/minus $5` and `plus of min €5` hold no
/// negative amount. A negator before it does not either: `non
/// negative $5` and `not minus $5` are the amount itself, and a
/// dash says the same (`non-negative $5`).
pub(in crate::lang) fn neg_word_opens(ctx: &Ctx<'_>, at: usize) -> bool {
    neg_opens(ctx, at, true)
}

/// As [`neg_word_opens`] for the negation word of a plain number,
/// which is the sign of a quantity or of word money. There `not`
/// drops no sign: `not minus 5 degrees` and `not minus 5 dollars`
/// keep the signed reading, and only `non` drops it.
fn neg_number_opens(ctx: &Ctx<'_>, at: usize) -> bool {
    neg_opens(ctx, at, false)
}

fn neg_opens(ctx: &Ctx<'_>, at: usize, not_blocks: bool) -> bool {
    // The word before the negation word is its context only in the
    // same paragraph: a `plus`, `not` or `non` in the paragraph
    // before it makes no tolerance and drops no sign of a negation
    // that opens a new one.
    let Some(mut p) = at.checked_sub(1).filter(|_| ctx.joins_previous(at)) else { return true };
    if ctx.is_punct(p, '-') && ctx.lexeme(p).glued && p > 0 {
        p -= 1;
    }
    if ctx.word(p) == "non" || not_blocks && ctx.word(p) == "not" {
        return false;
    }
    if ctx.word(p) == "plus" {
        return false;
    }
    !(p > 0
        && ctx.joins_previous(p)
        && ctx.word(p - 1) == "plus"
        && (matches!(ctx.word(p), "or" | "of" | "and") || ctx.is_punct(p, '/')))
}

pub(in crate::lang) fn b_neg_word(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    if !neg_number_opens(ctx, ctx.start) {
        return None;
    }
    let n = num(&v[1]);
    Some(Value::Num(Num { value: n.value.negated(), flags: n.flags | SPELLED, ..n }))
}

pub(in crate::lang) fn b_neg_sign(v: &[Value], ctx: &Ctx<'_>) -> Option<Value> {
    if !minus_opens(ctx) {
        return None;
    }
    let n = num(&v[0]);
    Some(Value::Num(Num { value: n.value.negated(), ..n }))
}

/// A spelled number times a scale word above its grain: `due milioni`.
pub(in crate::lang) fn b_word_scale(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let mut n = *v[0].num()?;
    let exponent = v[1].term()?.0;
    if n.grain >= exponent as i8 || n.value.is_negative() {
        return None;
    }
    n.value = n.value.shift(exponent as i32)?;
    n.kind = crate::value::NumKind::of(n.value);
    n.grain = exponent as i8;
    n.flags = (n.flags & !crate::value::flag::GRAMMAR) | SPELLED;
    Some(Value::Num(n))
}
