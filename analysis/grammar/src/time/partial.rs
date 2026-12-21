//! A move or a window by a fraction of a day or a week that would read
//! only part of its phrase. The grammar reads a sum of lengths as one
//! only when its larger part comes first, so in `a day and a half week
//! ago` and `hace medio día y medio día` the parts read apart, and the
//! fraction alone would move the day by part of what the text says: `a
//! half week ago` is 3.5 days back where the text says 4. In `less than
//! 1.5 days before today` no rule reads the comparison with the move,
//! which would leave it out. Such a reading is dropped, as the whole
//! phrase has none: its words stay free text and no part reads alone.

use crate::engine::{Ctx, Parser};
use crate::time::TimeValue;
use crate::time::duration::{Duration, MILLI, Unit};
use crate::time::spec::Range;
use crate::value::Value;

/// Whether `value`, the reading of chart node `node` over `text`, moves
/// or spans by a fraction of a day or a week and reads only part of its
/// phrase: a joining word (`and`, `y`, `en`) before the length that
/// opens the node, unless it lists the node after another time phrase
/// (`tomorrow and 1.5 days after today`), a comparison head before the
/// node, or a joining word and another length after the length that
/// closes it.
pub(crate) fn reads_part(parser: &Parser, text: &str, node: u32, value: &TimeValue) -> bool {
    let (lexed, chart) = (parser.lexed(), parser.chart());
    let Some(n) = chart.nodes.get(node as usize) else { return false };
    let (start, end) = (n.start as usize, n.end as usize);
    let (mut opens, mut closes, found) = fraction_at_edges(parser, node, start, end);
    // A window of an amount and a unit (`próximos medio día`) has no
    // length node, so either edge may be its length.
    if !found && holds_fraction(value) {
        (opens, closes) = (true, true);
    } else if !found {
        return false;
    }
    let joins = |i: usize| i < lexed.len() && matches!(lexed.word(i), "and" | "y" | "en");
    let length_at = |i: usize| {
        chart.starting_at(i).any(|(_, n)| matches!(parser.times().get(&n.value), Some(TimeValue::Duration { .. })))
    };
    // Whether a time phrase that is no length ends just before lexeme
    // `i`. After a length, a count or no time at all the join may start a
    // sum (`a day and a half week ago`, `next 2 days and 1.5 weeks ago`,
    // `two and 1.5 days ago`, `and a half weeks ago`).
    let lists = |i: usize| {
        let ending: Vec<_> = chart.nodes.iter().filter(|n| n.end as usize == i).collect();
        let (mut phrase, mut length) = (false, false);
        for n in &ending {
            match parser.times().get(&n.value) {
                Some(TimeValue::Duration { .. }) => length = true,
                // A count (`2`, `two`) may read as a time too, and as a
                // number over the same words.
                Some(_) => phrase |= !ending.iter().any(|m| m.start == n.start && matches!(m.value, Value::Num(_))),
                None => {}
            }
        }
        phrase && !length
    };
    let c = Ctx { text, lexed, start, end, times: parser.times(), chart };
    opens && start.checked_sub(1).is_some_and(|i| joins(i) && !lists(i))
        || headed(&c)
        || closes && joins(end) && length_at(end + 1)
}

/// Whether a comparison head stands just before the node: one the
/// comparison rules know ([`compared_duration`]), or a Dutch or Spanish
/// one no rule reads with a move (`minder dan`, `ten minste`,
/// `hoogstens`, `como mucho`).
///
/// [`compared_duration`]: crate::lang::en::time::compose::compared_duration
pub(crate) fn headed(c: &Ctx<'_>) -> bool {
    if crate::lang::en::time::compose::compared_duration(c) {
        return true;
    }
    let mut words = Vec::new();
    let mut i = c.start;
    while i > 0 && words.len() < 2 && c.lexeme(i - 1).is_alnum() {
        i -= 1;
        words.insert(0, c.word(i));
    }
    matches!(
        words.as_slice(),
        [.., "minder" | "meer", "dan"]
            | [.., "minstens" | "hoogstens" | "maximaal" | "minimaal"]
            | [.., "ten", "minste" | "hoogste"]
            | [.., "como", "mucho"]
    )
}

fn is_fraction(length: &Duration) -> bool {
    length.parts().iter().any(|&(u, k)| matches!(u, Unit::Day | Unit::Week) && k % MILLI != 0)
}

/// Whether a reading moves or spans by a fraction of a day or a week.
fn holds_fraction(value: &TimeValue) -> bool {
    match value {
        TimeValue::Point { point, .. } => is_fraction(&point.shift),
        TimeValue::Range { range: Range::For { start: p, length } | Range::Toward { point: p, length }, .. } => {
            is_fraction(length) || is_fraction(&p.shift)
        }
        TimeValue::Range { range: Range::Next { length, .. } | Range::Within { length }, .. } => is_fraction(length),
        TimeValue::Range { range: Range::Between { start, end, .. }, .. } => {
            is_fraction(&start.shift) || is_fraction(&end.shift)
        }
        TimeValue::Duration { .. } | TimeValue::Set(_) => false,
    }
}

/// Whether a length holding a fraction of a day or a week opens and
/// whether one closes the span `start..end` of node `id`, and whether
/// its tree holds such a length at all. A bare length moves nothing, so
/// it is never one of these readings.
fn fraction_at_edges(parser: &Parser, id: u32, start: usize, end: usize) -> (bool, bool, bool) {
    let chart = parser.chart();
    if matches!(parser.times().get(&chart.nodes[id as usize].value), Some(TimeValue::Duration { .. })) {
        return (false, false, false);
    }
    let (mut opens, mut closes, mut found) = (false, false, false);
    let mut stack = vec![id];
    while let Some(i) = stack.pop() {
        let n = &chart.nodes[i as usize];
        if let Some(TimeValue::Duration { length, .. }) = parser.times().get(&n.value) {
            if is_fraction(&length) {
                found = true;
                opens |= n.start as usize == start;
                closes |= n.end as usize == end;
            }
            continue;
        }
        stack.extend_from_slice(chart.children(i));
    }
    (opens, closes, found)
}
