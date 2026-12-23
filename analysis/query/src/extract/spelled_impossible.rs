//! Spelled-out impossible days (`April thirty first 2026`): the month
//! and its day stay free text, with no year of their own, while a
//! number that starts a unit keeps its reading.

use turbo_analysis::{Document, Span};
use turbo_analysis_layers::{TimeGrain, Tokens};

use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, QueryFilter};

/// Refuse temporal filters over an impossible spelled month-day phrase
/// and the bare year right after it. A quantity over the day's words
/// owns the number, exactly like the digit forms.
pub(super) fn drop_spelled_impossible_days(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let Some(tokens) = doc.get::<Tokens>() else { return };
    let view = tokens.spans.view();
    let text = doc.text(view);
    let (starts, ends) = tokens.spans.columns();
    let word = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let mut rejected = Vec::new();
    for i in 0..starts.len() {
        if i + 1 >= starts.len() {
            continue;
        }
        let unit = starts.get(i + 2).map(|&_| word(i + 2));
        let Some((day, consumed)) = turbo_grammar::lang::spelled_day_number(word(i + 1), unit) else { continue };
        if !with_lowercase(word(i), |m| {
            with_lowercase(&day.to_string(), |d| turbo_grammar::lang::impossible_month_day(m, d))
        }) {
            continue;
        }
        let day_last = i + 1 + usize::from(consumed);
        let phrase = doc.to_source(view, Span::new(starts[i], ends[day_last]));
        // A number claimed by a quantity or amount is no day (`kg`).
        if filters
            .iter()
            .any(|f| !matches!(f.kind, FilterKind::Temporal(_)) && f.span.overlaps(phrase) && !f.span.contains(phrase))
        {
            continue;
        }
        rejected.push(phrase);
        // The one bare year right after the phrase belongs to it.
        if let Some(year) = filters.iter().find(|f| {
            matches!(&f.kind, FilterKind::Temporal(t) if t.grain == TimeGrain::Year)
                && f.surface.len() == 4
                && (phrase.end..=phrase.end + 1).contains(&f.span.start)
        }) {
            rejected.push(year.span);
        }
    }
    if !rejected.is_empty() {
        filters.retain(|f| !rejected.iter().any(|r| r.overlaps(f.span)));
    }
}
