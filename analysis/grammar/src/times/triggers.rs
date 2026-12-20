//! A cheap necessary condition for opening an extra calendar chart.
//! Only chart selection can supply a refusal or decide which days belong together.

use super::TimeAnnotator;
use crate::engine::Item;
use crate::lang::en::time::lexicon::{MONTH_U, unit};
use turbo_analysis_layers::Tokens;

/// Calendar words and range literals indexed by initial letter. Query
/// windows already covering the input need no vocabulary check.
#[derive(Default)]
pub struct DayRangeTriggers {
    months: [Vec<&'static str>; 32],
    joins: [Vec<&'static str>; 32],
    punctuation: Vec<&'static str>,
}

impl TimeAnnotator {
    /// Compile a filter from this grammar's lexicon and productions once
    /// when setting up a query pipeline.
    pub fn day_range_triggers(&self) -> DayRangeTriggers {
        let mut cues = DayRangeTriggers::default();
        let Some(dims) = self.grammar.calendar_categories() else { return cues };
        for entry in self.grammar.lexicon().entries() {
            if entry.dim == dims.month || entry.dim == dims.unit && entry.value == unit(MONTH_U, 1) {
                cues.months[bucket(entry.word)].push(entry.word);
            }
        }
        for rule in self.grammar.rules() {
            // A connector production (including multi-word t/m), or
            // a range joining two bounds directly with a literal, as
            // in between ... and ... . Just one required word suffices.
            if rule.dim != dims.join {
                // Direct ranges like "between X and Y" repeat a bound
                // category. Exclude wrappers like RANGE "in" YEAR.
                if rule.dim != dims.range || !rule.items.windows(3).any(|w| {
                    matches!(w, [Item::Node { dim: a, .. }, Item::Word { optional: false, .. }, Item::Node { dim: b, .. }] if a == b)
                }) {
                    continue;
                }
            }
            if let Some(text) = rule.items.iter().find_map(|i| match i {
                Item::Word { text, optional: false, .. } => Some(*text),
                _ => None,
            }) {
                if text.starts_with(|c: char| c.is_ascii_alphabetic()) {
                    cues.joins[bucket(text)].push(text);
                } else {
                    cues.punctuation.push(text);
                }
            }
        }
        cues
    }
}

fn bucket(word: &str) -> usize {
    // The low five bits agree for upper and lower case ASCII.
    usize::from(word.as_bytes().first().copied().unwrap_or_default() & 31)
}

impl DayRangeTriggers {
    /// Inspect existing tokens for month and join vocabulary in any order.
    /// Punctuation may lie between tokens. For non-ASCII forms leave
    /// folding and compound splitting to the owning grammar.
    pub fn may_match(&self, text: &str, tokens: &Tokens) -> bool {
        if tokens.spans.len() < 2 {
            return false;
        }
        let mut month = false;
        let mut join = !text.is_ascii();
        for (_, span) in tokens.spans.iter() {
            let Some(token) = text.get(span.range()) else { return true };
            for word in token.split(|c: char| !c.is_alphabetic()).filter(|w| !w.is_empty()) {
                let i = bucket(word);
                month = month || self.months[i].iter().any(|m| word.eq_ignore_ascii_case(m));
                join = join || self.joins[i].iter().any(|j| word.eq_ignore_ascii_case(j));
                if month && join {
                    return true;
                }
            }
        }
        month && self.punctuation.iter().any(|s| text.contains(s))
    }
}
