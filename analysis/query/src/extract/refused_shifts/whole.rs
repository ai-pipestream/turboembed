//! Whether the grammar would move a clock by a whole length written in
//! place of a fraction of a second. It refuses only the move a fraction
//! would make, so a fraction reads apart from the clock wherever a whole
//! length reads apart too: written in another language than the relation
//! (`1,5 segundos after 5pm`), after a length it does not join (`0.5
//! sec, 0.5 secs after 5pm`), or after a paragraph break that ends the
//! moved phrase.

use std::sync::LazyLock;

use turbo_analysis::{Document, Key, Span, ViewId};
use turbo_analysis_layers::Times;
use turbo_grammar::TimeAnnotator;

use crate::extract::{ES_TIMES, NL_TIMES};

static ENGLISH: LazyLock<TimeAnnotator> = LazyLock::new(TimeAnnotator::english_for_queries);
static SPANISH: LazyLock<TimeAnnotator> = LazyLock::new(TimeAnnotator::spanish_for_queries);
static DUTCH: LazyLock<TimeAnnotator> = LazyLock::new(TimeAnnotator::dutch_for_queries);

/// Whether a time grammar the query ran reads one moved time from `2`
/// written in place of the length from `first` (keeping its second
/// `unit` word) into the relation at `anchor`, with the source before
/// the length as its context. `end` closes the clock phrase.
pub(super) fn whole_moves(doc: &Document, first: u32, unit: Span, anchor: u32, end: u32) -> bool {
    let src = doc.source();
    let (first, anchor, end) = (first as usize, anchor as usize, end as usize);
    let probe = format!("{}2 {} {}", &src[..first], &src[unit.range()], &src[anchor..end]);
    let relation = probe.len() - (end - anchor);
    let grammars: [(Key<Times>, &TimeAnnotator); 3] =
        [(Key::DEFAULT, &ENGLISH), (Key::named(ES_TIMES), &SPANISH), (Key::named(NL_TIMES), &DUTCH)];
    grammars.iter().filter(|(key, _)| doc.get_key(key).is_some()).any(|(_, grammar)| {
        let times = grammar.find(&probe, ViewId::SOURCE, None);
        times.spans.iter().any(|(_, s)| s.start as usize <= first && s.end as usize > relation)
    })
}
