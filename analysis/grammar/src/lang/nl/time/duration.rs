//! Durations: `3 minuten`, `3,5 jaar`, `een uur`, `anderhalf uur`, `een
//! paar minuten`, `enige weken`, `de hele dag`, `1 uur en 30 minuten`,
//! `een jaar en een kwart`, `meer dan 4 dagen`.

use crate::engine::{Ctx, Grammar, Item, Rule, node, opt_word, word};
use crate::lang::en::time::duration as en;
use crate::lang::en::time::r;
use crate::value::Value;

use super::super::NUM;
use super::{AMOUNT, CLOCK, DATE, DPOINT, DT, DUR, HOL, SHIFT_LENGTH, UNIT};

/// `een dag en een half`, but not the `en een half` of `een halve dag en
/// een half jaar`.
fn b_dur_and_half(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::and_half_of_own_unit(v, c, super::DUTCH_TIMES.lexicon(), UNIT)
}

/// `> 3 dagen` is a length longer than three days, but in `> 3 dagen
/// geleden`, `< 3 dagen later` and `< 3 dagen vanaf nu` the sign compares
/// with the point the length moves to, as English `> 3 days ago` and `< 3
/// days later` do: the length declines so the sign takes the point.
/// `vanaf` moves the length only from a point (`vanaf nu`, `vanaf 1
/// juli`); before any other word (`> 5 uur vanaf Brussel`) or a period
/// (`vanaf juli`) the sign keeps its length.
fn b_signed_length(v: &[Value], c: &Ctx<'_>, relation: turbo_analysis_layers::Relation) -> Option<Value> {
    // A month, a week or a year after `vanaf` opens a period and moves
    // nothing (`> 5 uur vanaf juli`): only a day is a point.
    let a_day = |v: &Value| crate::lang::en::time::plain(c, v).is_some_and(|p| p.date.is_day());
    // A point that opens a range (`vanaf 1 juli tot 1 september`, `vanaf
    // maandag t/m vrijdag`) is the start of that range and moves nothing.
    let opens_a_range = |at: usize| {
        super::opens_range_end(c, at + 1)
            || [DATE, DT, CLOCK, HOL, DPOINT]
                .iter()
                .any(|&dim| c.nodes_at(at, dim).any(|n| super::opens_range_end(c, n.end as usize)))
    };
    let from_a_point = |at: usize| {
        at < c.lexed.len()
            && (c.word(at) == "nu"
                || [DT, CLOCK, HOL].iter().any(|&dim| c.nodes_at(at, dim).next().is_some())
                || [DATE, DPOINT].iter().any(|&dim| c.nodes_at(at, dim).any(|n| a_day(&n.value))))
            && !opens_a_range(at)
    };
    let moves = |next: usize| match c.word(next) {
        "geleden" | "later" => true,
        "vanaf" => from_a_point(next + 1),
        _ => false,
    };
    if c.after().is_some_and(moves) {
        return None;
    }
    en::b_signed_duration(v, c, relation)
}

/// A sum under a Dutch comparison head, stated in Dutch unit words.
fn b_dur_sum(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::dur_sum_of_own_words(v, c, en::HeadWords::Dutch, super::DUTCH_TIMES.lexicon(), UNIT)
}

const fn rr(name: &'static str, dim: crate::engine::Dim, items: &'static [Item], build: crate::engine::Build) -> Rule {
    r(name, dim, 0, items, build)
}

pub(super) static RULES: &[Rule] = &[
    rr("amount_num", AMOUNT, &[node(NUM)], en::b_amount_num),
    rr("amount_paar", AMOUNT, &[word("paar")], en::b_amount_two),
    rr("amount_paar_een", AMOUNT, &[word("een"), word("paar")], en::b_amount_two),
    rr("amount_wat", AMOUNT, &[word("wat")], en::b_amount_three),
    rr("amount_enige", AMOUNT, &[word("enige")], en::b_amount_three),
    rr("amount_enkele", AMOUNT, &[word("enkele")], en::b_amount_three),
    rr("amount_meerdere", AMOUNT, &[word("meerdere")], en::b_amount_three),
    rr("amount_een_aantal", AMOUNT, &[word("een"), word("aantal")], en::b_amount_three),
    rr("amount_half", AMOUNT, &[word("een"), word("half")], en::b_amount_half),
    rr("amount_halve", AMOUNT, &[word("een"), word("halve")], en::b_amount_half),
    rr("dur", DUR, &[node(AMOUNT), opt_word("-"), node(UNIT)], en::b_dur),
    // A zero offset can bound a move without becoming a bare duration.
    rr("shift_zero", SHIFT_LENGTH, &[node(NUM), node(UNIT)], en::b_zero_shift),
    rr("dur_whole", DUR, &[word("hele"), node(UNIT)], en::b_dur_one),
    rr("dur_whole_het", DUR, &[word("het"), word("hele"), node(UNIT)], en::b_dur_one),
    rr("dur_whole_de", DUR, &[word("de"), word("hele"), node(UNIT)], en::b_dur_one),
    rr("dur_whole_all_the", DUR, &[word("heel"), word("de"), node(UNIT)], en::b_dur_one),
    rr("dur_another", DUR, &[word("andere"), node(UNIT)], en::b_dur_one),
    rr("dur_sum", DUR, &[node(DUR), opt_word(","), opt_word("en"), node(DUR)], b_dur_sum),
    rr("dur_and_half", DUR, &[node(DUR), word("en"), opt_word("een"), word("half")], b_dur_and_half),
    rr("dur_and_quarter", DUR, &[node(DUR), word("en"), word("een"), word("kwart")], en::b_dur_and_quarter),
    rr("dur_more", DUR, &[word("meer"), word("dan"), node(DUR)], en::b_more),
    rr("dur_longer", DUR, &[word("langer"), word("dan"), node(DUR)], en::b_more),
    rr("dur_less", DUR, &[word("minder"), word("dan"), node(DUR)], en::b_less),
    rr("dur_shorter", DUR, &[word("korter"), word("dan"), node(DUR)], en::b_less),
    rr("dur_gt", DUR, &[word(">"), node(DUR)], |v, c| b_signed_length(v, c, turbo_analysis_layers::Relation::More)),
    rr("dur_lt", DUR, &[word("<"), node(DUR)], |v, c| b_signed_length(v, c, turbo_analysis_layers::Relation::Less)),
    rr("dur_ge", DUR, &[word(">"), word("="), node(DUR)], |v, c| {
        en::b_signed_duration(v, c, turbo_analysis_layers::Relation::Since)
    }),
    rr("dur_le", DUR, &[word("<"), word("="), node(DUR)], |v, c| {
        en::b_signed_duration(v, c, turbo_analysis_layers::Relation::Until)
    }),
    // The one-character signs read as their ASCII twins (`≥ 5 uur`, `≤ 2 uur`,
    // `⩾ 5 uur`, `⩽ 2 uur`).
    rr("dur_ge_sym", DUR, &[word("\u{2265}"), node(DUR)], |v, c| {
        en::b_signed_duration(v, c, turbo_analysis_layers::Relation::Since)
    }),
    rr("dur_le_sym", DUR, &[word("\u{2264}"), node(DUR)], |v, c| {
        en::b_signed_duration(v, c, turbo_analysis_layers::Relation::Until)
    }),
    rr("dur_ge_slant", DUR, &[word("\u{2a7e}"), node(DUR)], |v, c| {
        en::b_signed_duration(v, c, turbo_analysis_layers::Relation::Since)
    }),
    rr("dur_le_slant", DUR, &[word("\u{2a7d}"), node(DUR)], |v, c| {
        en::b_signed_duration(v, c, turbo_analysis_layers::Relation::Until)
    }),
];
