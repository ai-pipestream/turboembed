//! Whether the grammar would move a clock by a whole length written in
//! place of a fraction of a second. The grammar moves a clock by a
//! fraction to the second it lands in wherever it moves one by a whole
//! length, so a fraction left apart from the clock there is a move no
//! mention read, and only that is refused: a fraction reads apart from
//! the clock wherever a whole length reads apart too, written in another
//! language than the relation (`1,5 segundos after 5pm`), after a length
//! it does not join (`0.5 sec, 0.5 secs after 5pm`), after a paragraph
//! break that ends the moved phrase, or split from the relation by a
//! comma or a dash (`1.5 secs, after 5pm`, `1,5 seg-antes de las 17:00`).

use std::sync::LazyLock;

use turbo_analysis::{Document, Key, Span, ViewId};
use turbo_analysis_layers::Times;
use turbo_grammar::TimeAnnotator;

use crate::extract::{ES_TIMES, NL_TIMES};

static ENGLISH: LazyLock<TimeAnnotator> = LazyLock::new(TimeAnnotator::english_for_queries);
static SPANISH: LazyLock<TimeAnnotator> = LazyLock::new(TimeAnnotator::spanish_for_queries);
static DUTCH: LazyLock<TimeAnnotator> = LazyLock::new(TimeAnnotator::dutch_for_queries);

/// Words kept before the length and after the clock as the context the
/// grammar reads: enough for a length or a range opening before it, or a
/// range of clocks going on after it (`5pm\u{2013}7pm`), and a bound on
/// the text each probe parses, so a query with many such phrases parses
/// each in its own short window.
const CONTEXT_WORDS: usize = 8;

/// Whether a time grammar the query ran reads one moved time from `2`
/// written in place of the amount of the length from `first`. The probe
/// keeps the length's second `unit` word with the gap before it, the
/// source after the length's last word (a half after the unit, as in `un
/// segundo y medio`, is amount) to the end of the clock phrase at `end`,
/// and a few words before the length and after the clock as context. The
/// time must reach the relation at `anchor`.
pub(super) fn whole_moves(doc: &Document, toks: &[Span], first: u32, unit: Span, anchor: u32, end: u32) -> bool {
    let src = doc.source();
    let opening = toks.partition_point(|t| t.start < first);
    let from = opening.checked_sub(CONTEXT_WORDS).map_or(0, |k| toks[k].start as usize);
    let amount = toks.partition_point(|t| t.start < unit.start);
    let gap = toks[..amount].last().filter(|t| t.start >= first).map_or(unit.start, |t| t.end) as usize;
    let space = if gap == unit.start as usize { " " } else { "" };
    let last = toks[amount..].iter().take_while(|t| t.end <= anchor).last().map_or(unit.end, |t| t.end) as usize;
    let after = toks.partition_point(|t| t.start < end);
    let to = toks.get(after + CONTEXT_WORDS - 1).map_or(src.len(), |t| t.end as usize);
    let head = format!("{}2{space}{}", &src[from..first as usize], &src[gap..unit.end as usize]);
    let two = first as usize - from;
    let relation = head.len() + (anchor as usize - last);
    let probe = format!("{head}{}", &src[last..to]);
    let grammars: [(Key<Times>, &TimeAnnotator); 3] =
        [(Key::DEFAULT, &ENGLISH), (Key::named(ES_TIMES), &SPANISH), (Key::named(NL_TIMES), &DUTCH)];
    grammars.iter().filter(|(key, _)| doc.get_key(key).is_some()).any(|(_, grammar)| {
        let times = grammar.find(&probe, ViewId::SOURCE, None);
        times.spans.iter().any(|(_, s)| s.start as usize <= two && s.end as usize > relation)
    })
}
