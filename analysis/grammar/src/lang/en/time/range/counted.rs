//! Counted moves in English: `3 to 5 days from today`, `from 3 to 5 days
//! from today`, `between 3 and 5 days after tomorrow`, `3 to 5 days before
//! today`, and `3 to 5 days ago`.

use super::{AMOUNT, DPOINT, RANGE, Rule, TO, UNIT, counted_ago, counted_move, node, rr, word};

pub(super) static RULES: &[Rule] = &[
    // A counted move: `3 to 5 days from today`.
    rr(
        "range_counts_after",
        RANGE,
        &[node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("after"), node(DPOINT)],
        |v, c| counted_move(c, &v[0], &v[2], &v[3], v.last()?, false),
    ),
    rr(
        "range_counts_from",
        RANGE,
        &[node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("from"), node(DPOINT)],
        |v, c| counted_move(c, &v[0], &v[2], &v[3], v.last()?, false),
    ),
    rr(
        "range_between_counts_after",
        RANGE,
        &[word("between"), node(AMOUNT), word("and"), node(AMOUNT), node(UNIT), word("after"), node(DPOINT)],
        |v, c| counted_move(c, &v[0], &v[1], &v[2], v.last()?, false),
    ),
    rr(
        "range_between_counts_from",
        RANGE,
        &[word("between"), node(AMOUNT), word("and"), node(AMOUNT), node(UNIT), word("from"), node(DPOINT)],
        |v, c| counted_move(c, &v[0], &v[1], &v[2], v.last()?, false),
    ),
    // A counted move back: `3 to 5 days before today`, `3 to 5 days ago`.
    rr(
        "range_counts_before",
        RANGE,
        &[node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("before"), node(DPOINT)],
        |v, c| counted_move(c, &v[0], &v[2], &v[3], v.last()?, true),
    ),
    rr(
        "range_between_counts_before",
        RANGE,
        &[word("between"), node(AMOUNT), word("and"), node(AMOUNT), node(UNIT), word("before"), node(DPOINT)],
        |v, c| counted_move(c, &v[0], &v[1], &v[2], v.last()?, true),
    ),
    rr("range_counts_ago", RANGE, &[node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("ago")], |v, c| {
        counted_ago(c, &v[0], &v[2], &v[3])
    }),
    rr(
        "range_between_counts_ago",
        RANGE,
        &[word("between"), node(AMOUNT), word("and"), node(AMOUNT), node(UNIT), word("ago")],
        |v, c| counted_ago(c, &v[0], &v[1], &v[2]),
    ),
    // A counted move opened by `from` is the same window, as `from monday
    // to friday` is `monday to friday`: `from 3 to 5 days from today`.
    rr(
        "range_from_counts_after",
        RANGE,
        &[word("from"), node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("after"), node(DPOINT)],
        |v, c| counted_move(c, &v[0], &v[2], &v[3], v.last()?, false),
    ),
    rr(
        "range_from_counts_from",
        RANGE,
        &[word("from"), node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("from"), node(DPOINT)],
        |v, c| counted_move(c, &v[0], &v[2], &v[3], v.last()?, false),
    ),
    rr(
        "range_from_counts_before",
        RANGE,
        &[word("from"), node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("before"), node(DPOINT)],
        |v, c| counted_move(c, &v[0], &v[2], &v[3], v.last()?, true),
    ),
    rr(
        "range_from_counts_ago",
        RANGE,
        &[word("from"), node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("ago")],
        |v, c| counted_ago(c, &v[0], &v[2], &v[3]),
    ),
];
