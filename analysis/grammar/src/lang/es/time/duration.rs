//! Durations: `30 minutos`, `123,45 segundos`, `una hora y media`, `unos
//! días`, `todo el día`, `un mes entero`, `tres fines de semana`, `3 días
//! hábiles`, `más de 4 días`.

use crate::engine::{Ctx, Grammar, Item, Kind, Rule, node, opt_word, word};
use crate::lang::en::time::duration as en;
use crate::lang::en::time::lexicon as en_lexicon;
use crate::lang::en::time::{r, term_value};
use crate::time::duration::MILLI;
use crate::value::Value;

use super::super::{NUM, VULGAR};
use super::{AMOUNT, DUR, PLURAL, SHIFT_LENGTH, UNIT};

fn b_business_day(_: &[Value], _: &Ctx<'_>) -> Option<Value> {
    term_value(en_lexicon::unit(en_lexicon::BUSINESS_DAY, 1), 0)
}

/// A bare `hábil` is a business day only right after a written number
/// (`dentro de 1 hábil`); after a word it is the adjective (`un hábil
/// carpintero`).
fn b_bare_business_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    c.before().is_some_and(|p| c.lexeme(p).kind == Kind::Numeral).then(|| b_business_day(v, c))?
}

fn b_business_days(_: &[Value], _: &Ctx<'_>) -> Option<Value> {
    term_value(en_lexicon::unit(en_lexicon::BUSINESS_DAY, 1), PLURAL)
}

/// `un día y medio`, but not the `y media` of `medio día y media semana`.
fn b_dur_and_half(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::and_half_of_own_unit(v, c, super::SPANISH_TIMES.lexicon(), UNIT)
}

/// A sum under a Spanish comparison head, stated in Spanish unit words.
fn b_dur_sum(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::dur_sum_of_own_words(v, c, en::HeadWords::Spanish, super::SPANISH_TIMES.lexicon(), UNIT)
}

const fn rr(name: &'static str, dim: crate::engine::Dim, items: &'static [Item], build: crate::engine::Build) -> Rule {
    r(name, dim, 0, items, build)
}

/// `24h01` and `24 h 30` are an hour with minutes, not 24 hours. A minute
/// unit still sums: `24 horas 30 minutos`, `24 horas y 30 minutos`.
fn minutes_after_hour_24(c: &Ctx<'_>) -> bool {
    if c.raw(c.start) != "24" {
        return false;
    }
    let Some(a) = c.after() else { return false };
    if c.lexeme(a).kind != Kind::Numeral {
        return false;
    }
    let next = a + 1;
    next >= c.lexed.len() || !matches!(c.word(next), "minuto" | "minutos" | "min" | "m")
}

fn b_dur(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!minutes_after_hour_24(c)).then(|| en::b_dur(v, c))?
}

fn b_dur_h(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if minutes_after_hour_24(c) || !crate::time::comparison::horizontal_gaps(c, c.end - 2) {
        return None;
    }
    en::b_dur_letter(v, c)
}

pub(super) static RULES: &[Rule] = &[
    super::super::rules::DURATION_TWENTIES,
    rr("unit_dia_habil", UNIT, &[word("dia"), word("habil")], b_business_day),
    rr("unit_habil", UNIT, &[word("habil")], b_bare_business_day),
    rr("unit_dias_habiles", UNIT, &[word("dias"), word("habiles")], b_business_days),
    rr("unit_dia_laborable", UNIT, &[word("dia"), word("laborable")], b_business_day),
    rr("unit_dias_laborables", UNIT, &[word("dias"), word("laborables")], b_business_days),
    rr("unit_dia_laboral", UNIT, &[word("dia"), word("laboral")], b_business_day),
    rr("unit_dias_laborales", UNIT, &[word("dias"), word("laborales")], b_business_days),
    rr("amount_num", AMOUNT, &[node(NUM)], en::b_amount_num),
    rr("amount_vulgar", AMOUNT, &[node(VULGAR)], en::b_amount_num),
    rr("amount_unos", AMOUNT, &[word("unos")], en::b_amount_three),
    rr("amount_unas", AMOUNT, &[word("unas")], en::b_amount_three),
    rr("amount_algunos", AMOUNT, &[word("algunos")], en::b_amount_three),
    rr("amount_algunas", AMOUNT, &[word("algunas")], en::b_amount_three),
    rr("amount_varios", AMOUNT, &[word("varios")], en::b_amount_three),
    rr("amount_varias", AMOUNT, &[word("varias")], en::b_amount_three),
    rr("amount_par", AMOUNT, &[word("un"), word("par"), word("de")], en::b_amount_two),
    rr("amount_media", AMOUNT, &[word("media")], |_, _| term_value(i64::from(MILLI / 2), en::ARTICLE_AMOUNT)),
    rr("amount_medio", AMOUNT, &[word("medio")], |_, _| term_value(i64::from(MILLI / 2), en::ARTICLE_AMOUNT)),
    rr("dur", DUR, &[node(AMOUNT), node(UNIT)], b_dur),
    // In "las 3 primeras semanas" the ordinal belongs to the length.
    rr("dur_primeras", DUR, &[node(AMOUNT), word("primeras"), node(UNIT)], |v, c| {
        (c.before().is_some_and(|i| c.word(i) == "las")
            && crate::lang::en::time::term(&v[1]).1 & PLURAL != 0
            && crate::time::comparison::horizontal_gaps(c, c.start - 1))
        .then(|| b_dur(v, c))?
    }),
    rr("dur_letter_h", DUR, &[node(AMOUNT), word("h")], b_dur_h),
    rr("dur_todo_el", DUR, &[word("todo"), word("el"), node(UNIT)], en::b_dur_one),
    rr("dur_toda_la", DUR, &[word("toda"), word("la"), node(UNIT)], en::b_dur_one),
    rr("dur_otro", DUR, &[word("otro"), node(UNIT)], en::b_dur_one),
    rr("dur_otra", DUR, &[word("otra"), node(UNIT)], en::b_dur_one),
    rr("dur_entero", DUR, &[node(DUR), word("entero")], |v, _| Some(v[0])),
    rr("dur_entera", DUR, &[node(DUR), word("entera")], |v, _| Some(v[0])),
    rr("shift_length", SHIFT_LENGTH, &[node(DUR)], en::b_shift_length),
    rr("shift_more", SHIFT_LENGTH, &[word("mas"), word("de"), node(SHIFT_LENGTH)], en::b_more),
    rr("shift_less", SHIFT_LENGTH, &[word("menos"), word("de"), node(SHIFT_LENGTH)], en::b_less),
    rr("shift_zero", SHIFT_LENGTH, &[node(NUM), node(UNIT)], en::b_zero_shift),
    rr("shift_sum", SHIFT_LENGTH, &[node(SHIFT_LENGTH), opt_word(","), opt_word("y"), node(SHIFT_LENGTH)], b_dur_sum),
    rr("dur_sum", DUR, &[node(DUR), opt_word(","), opt_word("y"), node(DUR)], b_dur_sum),
    rr("dur_and_half", DUR, &[node(DUR), word("y"), word("media")], b_dur_and_half),
    rr("dur_and_half_m", DUR, &[node(DUR), word("y"), word("medio")], b_dur_and_half),
    rr("dur_and_quarter", DUR, &[node(DUR), word("y"), word("cuarto")], en::b_dur_and_quarter),
    rr("dur_more", DUR, &[word("mas"), word("de"), node(DUR)], en::b_more),
    rr("dur_less", DUR, &[word("menos"), word("de"), node(DUR)], en::b_less),
];
