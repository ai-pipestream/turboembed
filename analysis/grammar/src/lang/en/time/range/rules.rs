use super::super::SHIFT_LENGTH;
use super::*;
use crate::engine::opt_glued_word;
use crate::engine::rule::opt_separator;

pub(super) const fn rr(
    name: &'static str,
    dim: crate::engine::Dim,
    items: &'static [Item],
    build: crate::engine::Build,
) -> Rule {
    r(name, dim, 0, items, build)
}

/// All English range rules in chart order, with counted-move rules in place.
pub(in crate::lang::en::time) fn rules() -> &'static [Rule] {
    static ALL: std::sync::OnceLock<Vec<Rule>> = std::sync::OnceLock::new();
    crate::lang::concat_rules(
        &ALL,
        &[
            BEFORE_COUNTED,
            counted::RULES,
            AFTER_COUNTED,
            counted_bound::RULES,
            super::upper_suffix::RULES,
            super::declined::RULES,
            super::loose::RULES,
        ],
    )
}

static BEFORE_COUNTED: &[Rule] = &[
    rr("to", TO, &[word("to")], b_empty),
    rr("to_dash", TO, &[word("-")], b_empty),
    rr("to_en_dash", TO, &[word("\u{2013}")], b_empty),
    rr("to_tilde", TO, &[word("~")], b_empty),
    rr("to_till", TO, &[word("till")], b_empty),
    rr("to_til", TO, &[word("til")], b_empty),
    rr("to_until", TO, &[word("until")], b_empty),
    rr("to_through", TO, &[word("through")], b_empty),
    rr("to_thru", TO, &[word("thru")], b_empty),
    // Bounds.
    rr("dpoint_date", DPOINT, &[node(DATE)], b_point),
    rr("dpoint_month", DPOINT, &[node(MONTHD)], b_point),
    rr("dpoint_period", DPOINT, &[node(PERIOD)], b_point),
    rr("dpoint_the_decade", DPOINT, &[word("the"), node(PERIOD)], b_the_decade),
    rr("dpoint_the_season", DPOINT, &[word("the"), node(PERIOD)], b_the_season),
    rr("dpoint_hol", DPOINT, &[node(HOL)], b_point),
    rr("dpoint_dt", DPOINT, &[node(DT)], b_point),
    rr("dpoint_dtp", DPOINT, &[node(DTP)], b_point),
    rr("dpoint_clock", DPOINT, &[node(CLOCK)], b_point),
    rr("dpoint_partd", DPOINT, &[node(PARTD)], b_point),
    rr("dpoint_edge", DPOINT, &[node(MODED)], b_edge_point),
    rr("tpoint_clock", TPOINT, &[node(CLOCK)], b_tpoint),
    rr("tpoint_bare", TPOINT, &[node(BARE)], b_tpoint),
    // Date ranges.
    rr("range", RANGE, &[node(DPOINT), node(TO), node(DPOINT)], b_range),
    rr("range_from", RANGE, &[word("from"), node(DPOINT), node(TO), node(DPOINT)], b_range),
    rr("range_from_to_date", RANGE, &[word("from"), node(DPOINT), node(DATE)], |v, c| {
        (date_of(c, v.last()?) == Some(DateSpec::CurrentDate)).then(|| b_range(v, c))?
    }),
    // A bare `to date` closes the range its start opens: `May to date`,
    // `2025 to date`, `last month to date`.
    rr("range_to_date", RANGE, &[node(DPOINT), node(DATE)], |v, c| {
        (date_of(c, v.last()?) == Some(DateSpec::CurrentDate) && bare_to_date_start(c, &v[0])).then(|| b_range(v, c))?
    }),
    rr("range_month_to_date", RANGE, &[word("month"), node(DATE)], |v, c| {
        (date_of(c, v.last()?) == Some(DateSpec::CurrentDate)).then(|| b_period_word_to_date(c, TimeGrain::Month))?
    }),
    rr("range_week_to_date", RANGE, &[word("week"), node(DATE)], |v, c| {
        (date_of(c, v.last()?) == Some(DateSpec::CurrentDate)).then(|| b_period_word_to_date(c, TimeGrain::Week))?
    }),
    rr("range_quarter_to_date", RANGE, &[word("quarter"), node(DATE)], |v, c| {
        (date_of(c, v.last()?) == Some(DateSpec::CurrentDate)).then(|| b_period_word_to_date(c, TimeGrain::Quarter))?
    }),
    rr("range_moded_to_date", RANGE, &[node(MODED), node(DATE)], b_moded_to_date),
    rr("range_between", RANGE, &[word("between"), node(DPOINT), word("and"), node(DPOINT)], b_range),
    rr("range_between_to", RANGE, &[word("between"), node(DPOINT), node(TO), node(DPOINT)], b_range),
    // Either day may take its article: `from the 1st to the 3rd of july`.
    rr(
        "range_days_of",
        RANGE,
        &[node(MDAY), node(TO), opt_word("the"), node(MDAY), word("of"), node(DPOINT)],
        b_days_of,
    ),
    rr(
        "range_days_in",
        RANGE,
        &[node(MDAY), node(TO), opt_word("the"), node(MDAY), word("in"), node(DPOINT)],
        b_days_of,
    ),
    rr(
        "range_the_days_of",
        RANGE,
        &[word("the"), node(MDAY), node(TO), opt_word("the"), node(MDAY), word("of"), node(DPOINT)],
        b_days_of,
    ),
    rr(
        "range_the_days_in",
        RANGE,
        &[word("the"), node(MDAY), node(TO), opt_word("the"), node(MDAY), word("in"), node(DPOINT)],
        b_days_of,
    ),
    rr(
        "range_from_days_of",
        RANGE,
        &[
            word("from"),
            opt_word("the"),
            node(MDAY),
            node(TO),
            opt_word("the"),
            node(MDAY),
            opt_word("of"),
            node(DPOINT),
        ],
        b_days_of,
    ),
    rr(
        "range_from_days_in",
        RANGE,
        &[word("from"), opt_word("the"), node(MDAY), node(TO), opt_word("the"), node(MDAY), word("in"), node(DPOINT)],
        b_days_of,
    ),
    rr(
        "range_between_days_of",
        RANGE,
        &[
            word("between"),
            opt_word("the"),
            node(MDAY),
            word("and"),
            opt_word("the"),
            node(MDAY),
            opt_word("of"),
            node(DPOINT),
        ],
        b_days_of,
    ),
    rr("range_between_days_in", RANGE, bounds::RANGE_BETWEEN_DAYS_IN, b_days_of),
    rr("range_month_days", RANGE, bounds::RANGE_MONTH_DAYS, b_month_days),
    rr("range_month_days_year", RANGE, bounds::RANGE_MONTH_DAYS_YEAR, b_month_days),
    rr(
        "range_from_month_days",
        RANGE,
        &[word("from"), node(MONTH), opt_word("the"), node(MDAY), node(TO), opt_word("the"), node(MDAY)],
        b_month_days,
    ),
    rr("range_from_month_days_year", RANGE, bounds::RANGE_FROM_MONTH_DAYS_YEAR, b_month_days),
    rr(
        "range_date_day_in_month",
        RANGE,
        &[node(DPOINT), node(TO), node(MDAY), word("in"), node(DPOINT)],
        bounds::day_in_month,
    ),
];

static AFTER_COUNTED: &[Rule] = &[
    // Clock ranges.
    rr("trange", TRANGE, &[node(TPOINT), node(TO), node(TPOINT)], b_trange),
    rr("trange_from", TRANGE, &[word("from"), node(TPOINT), node(TO), node(TPOINT)], b_trange),
    rr("trange_between", TRANGE, &[word("between"), node(TPOINT), word("and"), node(TPOINT)], b_trange),
    rr("trange_between_to", TRANGE, &[word("between"), node(TPOINT), node(TO), node(TPOINT)], b_trange),
    rr("lrange", LRANGE, &[node(TPOINT), node(TO), node(TPOINT)], b_lrange),
    rr("lrange_from", LRANGE, &[word("from"), node(TPOINT), node(TO), node(TPOINT)], b_lrange),
    rr("lrange_between", LRANGE, &[word("between"), node(TPOINT), word("and"), node(TPOINT)], b_lrange),
    rr("lrange_between_to", LRANGE, &[word("between"), node(TPOINT), node(TO), node(TPOINT)], b_lrange),
    r("range_date_trange", RANGE, 2, &[node(DATE), opt_word(","), opt_word("at"), node(TRANGE)], b_date_trange),
    r("range_date_lrange", RANGE, 2, &[node(DATE), opt_word("at"), node(LRANGE)], b_date_trange),
    rr("range_dtp_trange", RANGE, &[node(DTP), node(TRANGE)], b_date_trange),
    rr("range_dtp_lrange", RANGE, &[node(DTP), node(LRANGE)], b_date_trange),
    rr("range_trange_date", RANGE, &[node(TRANGE), opt_word("on"), opt_word("of"), node(DATE)], b_trange_date),
    rr("range_lrange_date", RANGE, &[node(LRANGE), opt_word("on"), opt_word("of"), node(DATE)], b_trange_date),
    rr("range_trange_dtp", RANGE, &[node(TRANGE), node(DTP)], b_trange_date),
    rr("range_lrange_dtp", RANGE, &[node(LRANGE), node(DTP)], b_trange_date),
    // Stretches from the reference.
    rr("range_next_n", RANGE, &[node(RELW), node(AMOUNT), node(UNIT)], b_next_n),
    rr("range_the_next_n", RANGE, &[word("the"), node(RELW), node(AMOUNT), node(UNIT)], b_next_n),
    rr("range_n_next", RANGE, &[node(AMOUNT), node(RELW), node(UNIT)], b_n_next),
    rr("range_next_dur", RANGE, &[node(RELW), node(DUR)], b_next_dur),
    rr("range_next_unit", RANGE, &[node(RELW), node(UNIT)], b_next_unit),
    rr("range_within", RANGE, &[word("within"), node(DUR)], b_within),
    rr("range_within_next", RANGE, &[word("within"), opt_word("the"), word("next"), node(DUR)], b_within),
    rr(
        "range_within_clock_working_days",
        RANGE,
        &[word("within"), node(DUR), opt_word(","), word("and"), node(DUR)],
        b_within_clock_working_days,
    ),
    rr(
        "range_within_clock_working_days_comma",
        RANGE,
        &[word("within"), node(DUR), word(","), node(DUR)],
        b_within_clock_working_days,
    ),
    rr(
        "range_within_next_clock_working_days",
        RANGE,
        &[word("within"), opt_word("the"), word("next"), node(DUR), opt_word(","), word("and"), node(DUR)],
        b_within_clock_working_days,
    ),
    rr(
        "range_within_next_clock_working_days_comma",
        RANGE,
        &[word("within"), opt_word("the"), word("next"), node(DUR), word(","), node(DUR)],
        b_within_clock_working_days,
    ),
    rr(
        "range_within_next_unit_dur",
        RANGE,
        &[word("within"), opt_word("the"), word("next"), node(UNIT), opt_word(","), word("and"), node(DUR)],
        b_within_unit_dur,
    ),
    rr(
        "range_within_next_unit_dur_comma",
        RANGE,
        &[word("within"), opt_word("the"), word("next"), node(UNIT), word(","), node(DUR)],
        b_within_unit_dur,
    ),
    rr(
        "range_for_starting",
        RANGE,
        &[node(DUR), word("starting"), opt_word("from"), opt_word("on"), node(DPOINT)],
        b_for,
    ),
    rr("range_for_beginning", RANGE, &[node(DUR), word("beginning"), opt_word("on"), node(DPOINT)], b_for),
    rr(
        "range_for_starting_the_year_to_date",
        RANGE,
        &[node(DUR), word("starting"), opt_word("from"), opt_word("on"), word("the"), node(PERIOD)],
        b_for_the_year_to_date,
    ),
    rr("range_for_from", RANGE, &[word("for"), node(DUR), opt_word(","), word("from"), node(DPOINT)], b_for),
    // A comparison head before the span binds it the way it binds
    // before `<length> after <point>`: `less than` is the span itself,
    // `more than` is on or after the end of the span.
    rr(
        "range_less_starting",
        RANGE,
        &[word("less"), word("than"), node(DUR), word("starting"), opt_word("from"), opt_word("on"), node(DPOINT)],
        b_less_starting,
    ),
    rr(
        "range_less_beginning",
        RANGE,
        &[word("less"), word("than"), node(DUR), word("beginning"), opt_word("on"), node(DPOINT)],
        b_less_starting,
    ),
    rr(
        "moded_more_starting",
        MODED,
        &[word("more"), word("than"), node(DUR), word("starting"), opt_word("from"), opt_word("on"), node(DPOINT)],
        b_more_starting,
    ),
    rr(
        "moded_more_beginning",
        MODED,
        &[word("more"), word("than"), node(DUR), word("beginning"), opt_word("on"), node(DPOINT)],
        b_more_starting,
    ),
    rr("trange_from_for", RANGE, &[word("from"), node(TPOINT), word("for"), node(DUR)], b_from_clock_for),
    rr("trange_for_from", RANGE, &[word("for"), node(DUR), word("from"), node(TPOINT)], b_for_from_clock),
    rr(
        "clock_working_dur_pair",
        CLOCK_WORKING_DUR,
        &[node(DUR), opt_word(","), opt_word("and"), node(DUR)],
        b_clock_working_dur,
    ),
    rr(
        "clock_working_dur_triple",
        CLOCK_WORKING_DUR,
        &[node(DUR), opt_word(","), opt_word("and"), node(DUR), opt_word(","), opt_word("and"), node(DUR)],
        b_clock_working_dur,
    ),
    rr(
        "trange_from_for_clock_working",
        RANGE,
        &[word("from"), node(TPOINT), word("for"), node(CLOCK_WORKING_DUR)],
        b_from_clock_for,
    ),
    rr(
        "trange_for_clock_working_from",
        RANGE,
        &[word("for"), node(CLOCK_WORKING_DUR), word("from"), node(TPOINT)],
        b_for_from_clock,
    ),
    rr(
        "range_for_clock_working_from",
        RANGE,
        &[word("for"), node(CLOCK_WORKING_DUR), opt_word(","), word("from"), node(DPOINT)],
        b_for_clock,
    ),
    rr(
        "range_clock_working_starting",
        RANGE,
        &[node(CLOCK_WORKING_DUR), word("starting"), opt_word("from"), opt_word("on"), node(DPOINT)],
        b_for_clock,
    ),
    rr(
        "range_clock_working_beginning",
        RANGE,
        &[node(CLOCK_WORKING_DUR), word("beginning"), opt_word("on"), node(DPOINT)],
        b_for_clock,
    ),
    rr("range_date_for", RANGE, &[node(DATE), node(RANGE)], b_date_trange),
    rr(
        "range_less_before",
        RANGE,
        &[word("less"), word("than"), node(SHIFT_LENGTH), word("before"), node(DPOINT)],
        b_less_before,
    ),
    rr(
        "range_less_after",
        RANGE,
        &[
            word("less"),
            opt_separator(),
            opt_glued_word("-"),
            word("than"),
            node(SHIFT_LENGTH),
            word("after"),
            node(DPOINT),
        ],
        b_less_after,
    ),
    // `from` moves the same way into the future: `less than 3 days from
    // today` is the window `less than 3 days after today` is. A move
    // from now stays with the duration, as before this rule.
    rr(
        "range_less_from",
        RANGE,
        &[word("less"), word("than"), node(SHIFT_LENGTH), word("from"), node(DPOINT)],
        b_less_after,
    ),
    rr(
        "moded_no_less_after",
        MODED,
        &[
            word("no"),
            opt_separator(),
            Item::GluedDash,
            word("less"),
            opt_separator(),
            opt_glued_word("-"),
            word("than"),
            node(SHIFT_LENGTH),
            word("after"),
            node(DPOINT),
        ],
        b_no_less_after,
    ),
    rr(
        "moded_not_less_after",
        MODED,
        &[
            word("not"),
            opt_separator(),
            Item::GluedDash,
            word("less"),
            opt_separator(),
            opt_glued_word("-"),
            word("than"),
            node(SHIFT_LENGTH),
            word("after"),
            node(DPOINT),
        ],
        b_no_less_after,
    ),
    rr(
        "moded_no_less_before",
        MODED,
        &[
            word("no"),
            opt_separator(),
            Item::GluedDash,
            word("less"),
            opt_separator(),
            opt_glued_word("-"),
            word("than"),
            node(SHIFT_LENGTH),
            word("before"),
            node(DPOINT),
        ],
        b_no_less_before,
    ),
    rr(
        "moded_not_less_before",
        MODED,
        &[
            word("not"),
            opt_separator(),
            Item::GluedDash,
            word("less"),
            opt_separator(),
            opt_glued_word("-"),
            word("than"),
            node(SHIFT_LENGTH),
            word("before"),
            node(DPOINT),
        ],
        b_no_less_before,
    ),
    // Bounded and modified points. A relation word takes `the` before the
    // point too (`before the next week`, `since the 2016 release`,
    // `starting from the 3pm`), as the signs below do and as a query reads
    // it.
    rr("moded_before", MODED, &[word("before"), opt_word("the"), node(DPOINT)], |v, c| article_bound(v, c, b_before)),
    rr("moded_not_before", MODED, negated::NOT_BEFORE, negated::b_negated_before),
    rr("moded_prior_to", MODED, &[word("prior"), word("to"), opt_word("the"), node(DPOINT)], |v, c| {
        article_bound(v, c, b_before)
    }),
    rr(
        "moded_earlier_than",
        MODED,
        &[word("earlier"), opt_glued_word("-"), word("than"), opt_word("the"), node(DPOINT)],
        |v, c| article_bound(v, c, super::modifiers::b_earlier_than),
    ),
    rr("moded_no_earlier_than", MODED, negated::NO_EARLIER_THAN, negated::b_negated_before),
    rr("moded_not_earlier_than", MODED, negated::NOT_EARLIER_THAN, negated::b_negated_before),
    rr("moded_by", MODED, &[word("by"), opt_word("the"), node(DPOINT)], |v, c| article_bound(v, c, b_before)),
    // `no later than`, and with a hyphen in either gap: `no-later-than`.
    rr("moded_no_later_than", MODED, negated::NO_LATER_THAN, |v, c| article_bound(v, c, b_no_later_than)),
    rr("moded_until", MODED, &[word("until"), opt_word("the"), node(DPOINT)], |v, c| article_bound(v, c, b_before)),
    rr("moded_till", MODED, &[word("till"), opt_word("the"), node(DPOINT)], |v, c| article_bound(v, c, b_before)),
    // "til the year" ties "year to date" at twelve bytes. Give it the
    // same precedence that "till the year" gets from its extra letter.
    r("moded_til", MODED, 1, &[word("til"), opt_word("the"), node(DPOINT)], |v, c| article_bound(v, c, b_before)),
    // A query reads these as `until` before a period named from the
    // reference; the document grammar has no bound for them.
    rr("moded_through", MODED, &[word("through"), node(DPOINT)], b_query_only),
    rr("moded_thru", MODED, &[word("thru"), node(DPOINT)], b_query_only),
    rr("moded_up_to", MODED, &[word("up"), word("to"), node(DPOINT)], b_query_only),
    rr("moded_after", MODED, &[word("after"), opt_word("the"), node(DPOINT)], |v, c| article_bound(v, c, b_after)),
    rr("moded_not_after", MODED, negated::NOT_AFTER, negated::b_negated_after),
    rr(
        "moded_later_than",
        MODED,
        &[word("later"), opt_glued_word("-"), word("than"), opt_word("the"), node(DPOINT)],
        |v, c| article_bound(v, c, b_later_than),
    ),
    rr("moded_not_later_than", MODED, negated::NOT_LATER_THAN, negated::b_negated_after),
    rr(
        "moded_greater_than",
        MODED,
        &[word("greater"), word("than"), node(DPOINT)],
        crate::lang::en::time::compared::b_greater_than,
    ),
    rr("moded_since", MODED, &[word("since"), opt_word("the"), node(DPOINT)], |v, c| article_bound(v, c, b_since)),
    rr(
        "moded_starting",
        MODED,
        &[word("starting"), opt_word("from"), opt_word("on"), opt_word("the"), node(DPOINT)],
        |v, c| article_bound(v, c, b_since),
    ),
    rr("moded_beginning", MODED, &[word("beginning"), opt_word("on"), opt_word("the"), node(DPOINT)], |v, c| {
        article_bound(v, c, b_since)
    }),
    rr("moded_as_early_as", MODED, &[word("as"), word("early"), word("as"), opt_word("the"), node(DPOINT)], |v, c| {
        article_bound(v, c, b_since)
    }),
    rr(
        "moded_any_time_from",
        MODED,
        &[word("any"), word("time"), word("from"), opt_word("the"), node(DPOINT)],
        b_any_time_from,
    ),
    rr("moded_as_late_as", MODED, &[word("as"), word("late"), word("as"), opt_word("the"), node(DPOINT)], |v, c| {
        article_bound(v, c, b_until)
    }),
    // A sign may take `the` before its point (`> the 3pm`, `>= the next
    // week`); `is_time_comparison` holds the article to the sign's line.
    rr("moded_ge", MODED, &[word(">"), word("="), opt_word("the"), node(DPOINT)], |v, c| signed_bound(v, c, b_since)),
    rr("moded_ge_sym", MODED, &[word("\u{2265}"), opt_word("the"), node(DPOINT)], |v, c| signed_bound(v, c, b_since)),
    rr("moded_ge_slant", MODED, &[word("\u{2a7e}"), opt_word("the"), node(DPOINT)], |v, c| signed_bound(v, c, b_since)),
    rr("moded_le", MODED, &[word("<"), word("="), opt_word("the"), node(DPOINT)], |v, c| signed_bound(v, c, b_until)),
    rr("moded_le_sym", MODED, &[word("\u{2264}"), opt_word("the"), node(DPOINT)], |v, c| signed_bound(v, c, b_until)),
    rr("moded_le_slant", MODED, &[word("\u{2a7d}"), opt_word("the"), node(DPOINT)], |v, c| signed_bound(v, c, b_until)),
    rr("moded_gt", MODED, &[word(">"), opt_word("the"), node(DPOINT)], |v, c| {
        signed_gt_lt(v, c, crate::lang::en::unit::measure_unit_word, b_after)
    }),
    rr("moded_lt", MODED, &[word("<"), opt_word("the"), node(DPOINT)], |v, c| {
        signed_gt_lt(v, c, crate::lang::en::unit::measure_unit_word, b_before)
    }),
    rr("moded_or_later", MODED, &[node(DPOINT), word("or"), word("later")], b_since_after),
    rr("moded_clock_or_earlier", MODED, &[node(CLOCK), word("or"), word("earlier")], super::suffix::b_or_earlier),
    rr(
        "moded_at_bare_or_earlier",
        MODED,
        &[word("at"), node(BARE), word("or"), word("earlier")],
        super::suffix::b_or_earlier,
    ),
    rr(
        "moded_at_bare_or_later",
        MODED,
        &[word("at"), node(BARE), word("or"), word("later")],
        super::suffix::b_or_later,
    ),
    rr("moded_dt_or_earlier", MODED, &[node(DT), word("or"), word("earlier")], super::suffix::b_or_earlier),
    rr("moded_and_later", MODED, &[node(DPOINT), word("and"), word("later")], b_since_after),
    rr("moded_and_after", MODED, &[node(DPOINT), word("and"), word("after")], b_since_after),
    rr("moded_or_after", MODED, &[node(DPOINT), word("or"), word("after")], b_since_after),
    rr("moded_and_greater", MODED, &[node(DPOINT), word("and"), word("greater")], b_since_after),
    rr("moded_around", MODED, &[word("around"), node(DPOINT)], b_approx),
    rr("moded_circa", MODED, &[word("circa"), node(DPOINT)], b_approx),
    rr("moded_before_around", MODED, &[word("before"), word("around"), node(DPOINT)], b_before_around),
    rr("moded_after_around", MODED, &[word("after"), word("around"), node(DPOINT)], b_after_around),
    rr("moded_date", MODED, &[node(DATE), node(MODED)], b_date_moded),
    rr(
        "moded_more_before",
        MODED,
        &[word("more"), word("than"), node(SHIFT_LENGTH), word("before"), node(DPOINT)],
        b_more_before,
    ),
    rr(
        "moded_more_after",
        MODED,
        &[word("more"), word("than"), node(SHIFT_LENGTH), word("after"), node(DPOINT)],
        b_more_after,
    ),
    rr(
        "moded_more_from",
        MODED,
        &[word("more"), word("than"), node(SHIFT_LENGTH), word("from"), node(DPOINT)],
        b_more_after,
    ),
    // Portions.
    rr("moded_early", MODED, &[word("early"), opt_word("-"), node(DPOINT)], b_start),
    rr("moded_the_early", MODED, &[word("the"), word("early"), node(DPOINT)], b_start),
    rr("moded_beginning_of_the", MODED, &[word("the"), word("beginning"), word("of"), node(DPOINT)], b_start),
    rr("moded_beginning_of", MODED, &[word("beginning"), word("of"), node(DPOINT)], b_start),
    rr("moded_start_of_the", MODED, &[word("the"), word("start"), word("of"), node(DPOINT)], b_start),
    rr("moded_start_of", MODED, &[word("start"), word("of"), node(DPOINT)], b_start),
    rr("moded_early_in_the_day", MODED, &[word("early"), word("in"), word("the"), word("day"), node(DPOINT)], b_start),
    rr("moded_mid", MODED, &[word("mid"), opt_word("-"), node(DPOINT)], b_mid),
    rr("moded_the_mid", MODED, &[word("the"), word("mid"), node(DPOINT)], b_mid),
    rr("moded_middle_of_the", MODED, &[word("the"), word("middle"), word("of"), node(DPOINT)], b_mid),
    rr("moded_middle_of", MODED, &[word("middle"), word("of"), node(DPOINT)], b_mid),
    rr("moded_late", MODED, &[word("late"), opt_word("-"), node(DPOINT)], b_late),
    rr("moded_the_late", MODED, &[word("the"), word("late"), node(DPOINT)], b_late),
    rr("moded_end_of_the", MODED, &[word("the"), word("end"), word("of"), node(DPOINT)], b_end),
    rr("moded_end_of", MODED, &[word("end"), word("of"), node(DPOINT)], b_end),
    rr("moded_later_in", MODED, &[word("later"), word("in"), node(DPOINT)], b_end),
    rr("moded_earlier", MODED, &[word("earlier"), node(DPOINT)], b_earlier),
    rr("moded_later", MODED, &[word("later"), node(DPOINT)], b_later),
    rr("moded_earlier_in_the", MODED, &[word("earlier"), word("in"), word("the"), node(UNIT)], b_earlier_in_the),
    rr("moded_later_in_the", MODED, &[word("later"), word("in"), word("the"), node(UNIT)], b_later_in_the),
    rr(
        "moded_end_of_day_the",
        MODED,
        &[word("the"), word("end"), word("of"), opt_word("the"), word("day")],
        b_end_of_day,
    ),
    rr("moded_end_of_day", MODED, &[word("end"), word("of"), opt_word("the"), word("day")], b_end_of_day),
    rr("moded_eod", MODED, &[word("eod")], b_end_of_day),
    rr("moded_the_eod", MODED, &[word("the"), word("eod")], b_end_of_day),
    rr(
        "moded_end_of_day_date_the",
        MODED,
        &[word("the"), word("end"), word("of"), opt_word("the"), word("day"), opt_word("on"), node(DPOINT)],
        b_end_of_day_date,
    ),
    rr(
        "moded_end_of_day_date",
        MODED,
        &[word("end"), word("of"), opt_word("the"), word("day"), opt_word("on"), node(DPOINT)],
        b_end_of_day_date,
    ),
    rr("moded_the_eod_date", MODED, &[word("the"), word("eod"), opt_word("on"), node(DPOINT)], b_end_of_day_date),
    rr("moded_eod_date", MODED, &[word("eod"), opt_word("on"), node(DPOINT)], b_end_of_day_date),
    rr("moded_till_date", MODED, &[word("till"), word("date")], before_today),
    rr("moded_til_date", MODED, &[word("til"), word("date")], before_today),
    rr("moded_to_date", MODED, &[word("to"), word("date")], |v, c| {
        if !super::super::context::adverbial_to_date(c) {
            return None;
        }
        before_today(v, c)
    }),
    rr("moded_end_of_unit", MODED, &[word("end"), word("of"), node(UNIT)], b_end_of_unit),
    rr(
        "moded_year_greater_than",
        MODED,
        &[word("year"), word("greater"), word("than"), node(DPOINT)],
        crate::lang::en::time::compared::b_greater_than,
    ),
    rr("moded_eoy", MODED, &[word("eoy")], b_eoy),
];

fn before_today(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit(
        c,
        TimeValue::Point {
            point: Point::date(DateSpec::CurrentDate),
            modifier: Modifier::relation(Relation::Before),
            clip: false,
        },
    )
}
