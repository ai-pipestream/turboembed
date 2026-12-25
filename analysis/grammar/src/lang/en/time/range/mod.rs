//! Ranges and modified readings: `from 2014 to 2018`, `between 3 and 12
//! of Sept`, `5 to 6pm`, `Monday 8-9am`, `next 3 days`, `within 9
//! months`, `2 weeks starting May 20th`, `before 2018`, `since the end
//! of 1989`, `around 1pm`, `later this week`.

use turbo_analysis_layers::{Modifier, Portion, Relation, TimeGrain};

use crate::engine::{Ctx, Item, Kind, Rule, node, opt_word, word};
use crate::time::TimeValue;
use crate::time::duration::{Duration, MILLI};
use crate::time::spec::{Clock, DateSpec, Edge, Meridiem, MonthRef, Point, Range, Season, Shown, TimeOfDay, YearRef};
use crate::value::Value;

use crate::lang::en::time::date::{month_of, unit_grain};
use crate::lang::en::time::duration::{duration_of, length, unit_of};
use crate::lang::en::time::lexicon::rel;
use crate::lang::en::time::{
    AMOUNT, BARE, CLOCK, CLOCK_WORKING_DUR, DATE, DPOINT, DT, DTP, DUR, HOL, LRANGE, MDAY, MODED, MONTH, MONTHD, PARTD,
    PERIOD, RANGE, RELW, TO, TPOINT, TRANGE, UNIT, YEAR, any_point, clock_of, date_of, emit, plain, r, term, tval,
    year_ref,
};

mod article;
pub(in crate::lang) use article::{article_bound, article_declines, b_any_time_from, noun_bound};

mod bounds;
mod fractional;
mod move_anchor;
pub(super) use bounds::past_cue_hyphen;
pub(in crate::lang) use bounds::{
    NL_MONTHS, b_days_of, b_edge_point, b_empty, b_for_the_year_to_date, b_moded_to_date, b_month_days,
    b_period_word_to_date, b_point, b_range, b_range_moded, b_the_decade, b_the_season, b_tpoint, bare_to_date_start,
    bare_unit_goes_on, counted_ago, counted_move, date_bound, days_of, filled_day_bound, open_day, unclocked,
};

mod clocks;
use clocks::b_clock_working_dur;
pub(in crate::lang) use clocks::{
    b_date_trange, b_for_from_clock, b_from_clock_for, b_lrange, b_trange, b_trange_date, clock_length, clock_range,
    clocks, day_and_part, stands,
};

mod for_length;
pub(in crate::lang) use for_length::{b_for, has_no_exact_length, moves_only_a_tail};
use for_length::{b_for_clock, compares_the_length};

mod modifiers;
pub(in crate::lang) use modifiers::{
    align_of, b_after, b_approx, b_before, b_by_day, b_date_moded, b_earlier, b_earlier_in_the, b_end, b_end_of_day,
    b_end_of_day_date, b_end_of_unit, b_eoy, b_late, b_later, b_later_in_the, b_mid, b_n_next, b_next_dur, b_next_n,
    b_next_unit, b_since, b_since_after, b_start, b_until, b_until_period, b_within, b_within_clock_working_days,
    b_within_unit_dur, direction, next, signed_bound, this_period,
};
use modifiers::{b_later_than, b_no_later_than, moved_point};

mod moved_day;
pub(in crate::lang) use moved_day::{
    TO_WORDS, after_within, b_less_after, b_less_before, b_more_after, b_more_before, b_niet_ago, b_no_less_after,
    b_no_less_before, b_no_less_before_day, b_no_more_after, b_no_more_before_day, fraction_opens_a_for_window,
    has_span, moved_after, moved_before,
};

mod counted;
mod counted_bound;
mod declined;
mod loose;
mod negated;
pub(in crate::lang) use declined::declined_tail;
pub(super) use loose::query_rule as loose_query_rule;
pub(in crate::lang) use loose::{
    b_after_around, b_before_around, b_since_around, b_until_around, b_until_around_query, opens_range,
};
pub(in crate::lang) use negated::{b_negated_after, b_negated_before, b_negated_since};
use rules::rr;
mod rules;
pub(super) use rules::rules;

mod suffix;
pub(in crate::lang::en::time) use suffix::suffix_stands;

mod starting;
mod upper_suffix;
pub(super) use starting::{HEAD_LOWER, HEAD_UPPER};
use starting::{b_less_starting, b_more_starting};
pub(in crate::lang::en::time) use upper_suffix::upper_suffix_stands;
pub(in crate::lang) use upper_suffix::{Heads, cuts_longer_point, until_first};

mod through;
pub(in crate::lang) use through::{
    FROM as MOVED_FROM, Joiners, NUMBERED, b_query_only, b_through_period, through_period,
};

/// Whether the last child of `v` is a bare absolute year that the next
/// lexeme continues into a quantity (`> 2016 km`): the number amounts a
/// distance or another measure of the language's unit grammar, as the
/// query's quantity layer reads it, so the sign compares nothing and
/// the plain year stays. A counted move or a shifted point is no bare
/// year, and a genuine year sign (`> 2016`) has no unit after it.
pub(in crate::lang) fn year_amounts_a_quantity(v: &[Value], c: &Ctx<'_>, is_unit_word: fn(&str) -> bool) -> bool {
    let Some(TimeValue::Point { point, .. }) = v.last().and_then(|value| tval(c, value)) else { return false };
    let bare_year = matches!(point.date, DateSpec::Cal { year: YearRef::Abs(_), month: 0, day: 0, .. });
    bare_year
        && point.shift.is_zero()
        && point.time == TimeOfDay::None
        && c.after().is_some_and(|next| c.joins_previous(next) && is_unit_word(c.word(next)))
}

/// A `>` or `<` bound of a bare year that a measure or currency word
/// follows declines (`> 2016 km`), as the query's quantity layer reads
/// the phrase; `>=` and `<=` keep their bound, as the query keeps them,
/// and [`signed_bound`] holds the sign's own guards.
pub(in crate::lang) fn signed_gt_lt(
    v: &[Value],
    c: &Ctx<'_>,
    is_unit_word: fn(&str) -> bool,
    bound: crate::engine::Build,
) -> Option<Value> {
    (!year_amounts_a_quantity(v, c, is_unit_word)).then(|| signed_bound(v, c, bound))?
}
