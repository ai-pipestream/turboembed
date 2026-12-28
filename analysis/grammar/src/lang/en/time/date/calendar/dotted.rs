//! A day and month with a dot between them beside the ends of a range.

use super::*;

fn range_connector(word: &str) -> bool {
    matches!(word, "to" | "-" | "–" | "~" | "through" | "thru" | "till" | "til" | "until" | "and")
}

/// Whether the decimal that ends at `c.end` counts a unit: `1.5 days`, or
/// the lower end of a counted range, `1.5 to 3 days`, `1.5 - 3 days`,
/// `between 1.5 and 3 days`.
pub(super) fn counts_unit(c: &Ctx<'_>) -> bool {
    let end = c.end;
    // The chart to the right is complete. Read a whole UNIT, including
    // `business days` and `working days`, rather than guessing from its
    // first word. A calendar date in another paragraph is independent.
    let unit_at = |i| {
        c.nodes_at(i, UNIT).any(|unit| {
            let span = Ctx { end: unit.end as usize, ..*c };
            !span.has_paragraph_break() && !span.has_skipped_address()
        })
    };
    if unit_at(end) {
        return true;
    }
    if end >= c.lexed.len() || !range_connector(c.word(end)) {
        return false;
    }
    let before = c.before().filter(|_| c.joins_previous(c.start)).map(|i| c.word(i));
    let dash = matches!(c.word(end), "-" | "–") && !c.lexeme(end).glued;
    // Preserve the original one-word rule, including "a day" and
    // descending counts. A spelled number can have a lexicon entry
    // without a standalone NUM node.
    if end + 2 < c.lexed.len()
        && (c.lexeme(end + 1).kind == Kind::Numeral
            || !crate::lang::en::ENGLISH.lexicon().lookup(c.word(end + 1)).is_empty())
        && unit_at(end + 2)
        && c.nodes_at(end + 2, UNIT).any(|u| u.end as usize == end + 3)
    {
        return true;
    }
    // Preserve an already complete dotted range only after ruling
    // out shared units, as in "rose from 1.5 to 2.5 - 3 hours".
    if dash && ends_dotted_range(c) {
        return false;
    }
    // Beyond simple shared units ("after 1.5 and 3 hours"), require
    // "between" for "and". Otherwise a following duration can erase
    // a date in "since 5.12 and several days of logs".
    if c.word(end) == "and" && before != Some("between") {
        return false;
    }
    // A moved point can also end an explicit calendar range, as in
    // "from 5.12 until seven business days ago". Its magnitude says
    // nothing about the month. Use the range syntax and the anchor.
    // Match the same optional prepositions as the start-bound rules.
    let mut cue = c.start;
    for prep in ["on", "from"] {
        if c.joins_previous(cue) && c.word(cue - 1) == prep {
            cue -= 1;
        }
    }
    if c.joins_previous(cue) && matches!(c.word(cue - 1), "since" | "starting" | "beginning") {
        return false;
    }
    let opener = matches!(before, Some("from" | "between"));
    let calendar_link = matches!(c.word(end), "until" | "through" | "thru" | "till" | "til");
    let explicit = opener || matches!(before, Some("on" | "by" | "until" | "till" | "til")) || calendar_link;
    let date_comment = dash && before == Some("on");
    // dot_md has already verified that both fields are ASCII digits.
    let Some((whole, part)) = c.raw(c.start).split_once('.') else { return false };
    let lower = crate::dec::Dec::from_digits(whole.as_bytes(), part.as_bytes());
    let fraction = matches!(part, "5" | "25");
    let amount_start = end + 1;
    c.nodes_at(amount_start, AMOUNT).chain(c.nodes_at(amount_start, crate::lang::en::NUM)).any(|amount| {
        let i = amount.end as usize;
        let unit_start = if i < c.lexed.len() && c.is_punct(i, '-') && c.lexeme(i).glued { i + 1 } else { i };
        let vague = amount.dim == AMOUNT && term(&amount.value).1 & crate::lang::en::time::duration::VAGUE != 0;
        // Compare actual values even for halves and quarters. AMOUNT
        // stores thousandths, including the estimate for "a few".
        let upper = if amount.dim == AMOUNT {
            crate::dec::Dec::new(i128::from(term(&amount.value).0), 3)
        } else {
            amount.value.num().map(|n| n.value)
        };
        if !upper.is_some_and(|n| n.is_zero() || n > lower) || (!fraction && (explicit || vague)) {
            return false;
        }
        c.nodes_at(unit_start, UNIT).any(|unit| {
            let tail = unit.end as usize;
            let span = Ctx { end: tail, ..*c };
            if span.has_paragraph_break() || span.has_skipped_address() {
                return false;
            }
            if date_comment && vague {
                return false;
            }
            let mut moves = c.nodes_at(amount_start, DT).filter(|dt| dt.end as usize > tail);
            let Some(point) = moves.next() else {
                // A spaced dash can introduce an independent comment.
                // Prefer a date unless the first number looks like a
                // half or quarter and the second is a definite count.
                if !dash {
                    // An unresolved "until" bound can leave an independent
                    // start date. "Plan on 1.5 to 3 business days" instead
                    // shares the unit between both counts.
                    return !calendar_link;
                }
                // A query window may end immediately after the unit,
                // before the rest of a deadline comment is visible.
                if matches!(before, Some("before" | "than" | "until" | "till" | "til" | "through" | "thru")) {
                    return false;
                }
                let continued = c.joins_previous(tail) && c.lexeme(tail).is_alnum();
                let elapsed = before == Some("after") && continued && c.word(tail) == "of";
                return fraction && !vague && !date_comment && (!continued || elapsed);
            };
            // Only a relative day or the present instant supplies a
            // count anchor here. Named dates, holidays and modified
            // periods all keep the calendar reading.
            let relative = crate::lang::en::time::plain(c, &point.value).is_some_and(|p| {
                matches!(p.date, DateSpec::Rel { grain: TimeGrain::Day, .. } | DateSpec::CurrentDate)
                    || matches!(p.time, crate::time::spec::TimeOfDay::Now)
            });
            relative
                && match c.word(tail) {
                    "from" | "after" | "before" | "later" => true,
                    "ago" => !date_comment && !opener,
                    _ => false,
                }
        })
    })
}

/// A second dotted date already closes a range before a spaced dash.
/// The earlier date has not been added to the chart yet.
pub(in crate::lang) fn ends_dotted_range(c: &Ctx<'_>) -> bool {
    let i = c.start;
    if i < 2 || !range_connector(c.word(i - 1)) || (c.word(i - 1) == "and" && (i < 3 || c.word(i - 3) != "between")) {
        return false;
    }
    let range = Ctx { start: i - 2, end: i + 1, ..*c };
    dot_md(c.raw(i - 2)).is_some()
        && dot_md(c.raw(i)).is_some()
        && !range.has_paragraph_break()
        && !range.has_skipped_address()
}
