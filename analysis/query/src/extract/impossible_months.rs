//! Refuses the month and year filters an impossible named day leaves
//! behind (`April 31 2026`), once every other layer has claimed its words.

use turbo_analysis::{Document, Span};
use turbo_analysis_layers::{TimeGrain, TimeKind, Tokens};

use crate::model::{FilterKind, QueryFilter};

/// A shorter reading can survive in any of the time layers, including a
/// numeric `April 2026` inside `31 April 2026`. Look only beside selected
/// months, after dates, clocks and amounts have claimed their numbers.
pub(super) fn drop_impossible_months(doc: &Document, filters: &mut Vec<QueryFilter>) {
    use super::written_amounts::{is_space, is_whole, joins_words};
    use crate::lang_model::with_lowercase;

    let Some(tokens) = doc.get::<Tokens>() else { return };
    if filters.is_empty() {
        return;
    }
    let view = tokens.spans.view();
    let text = doc.text(view);
    let (starts, ends) = tokens.spans.columns();
    let word = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let gap = |i: usize| &text[ends[i - 1] as usize..starts[i] as usize];
    // `April thirty first` spells its day in two words.
    let spelled = |day: usize| {
        day + 1 < starts.len()
            && is_space(gap(day + 1))
            && turbo_grammar::lang::is_thirty_first(word(day), word(day + 1))
    };
    let mut rejected = Vec::new();
    for (i, f) in filters.iter().enumerate() {
        if !matches!(&f.kind, FilterKind::Temporal(t) if t.kind == TimeKind::DateRange && t.grain == TimeGrain::Month) {
            continue;
        }
        let span = doc.from_source(view, f.span);
        let first = starts.partition_point(|&s| s < span.start);
        let after = ends.partition_point(|&e| e <= span.end);
        if first >= after {
            continue;
        }
        let impossible = |month: usize, day: usize| {
            let day_word = if spelled(day) { "31" } else { word(day) };
            if day_word.len() > 5 || !day_word.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                return false;
            }
            let number = doc.to_source(view, Span::new(starts[day], ends[day]));
            let neighbor = if day < first { i.checked_sub(1) } else { Some(i + 1) };
            if neighbor.and_then(|j| filters.get(j)).is_some_and(|other| other.span.overlaps(number)) {
                return false;
            }
            with_lowercase(word(month), |m| {
                with_lowercase(day_word, |d| turbo_grammar::lang::impossible_month_day(m, d))
            })
        };
        // A modifier can be part of the month span (`around April`), and
        // `June the 31st`, `June, 31st` put the day behind `the` or a comma
        // or dot; walk to the digits. A spaced ordinal suffix (`April 31
        // st`) leaves the digits as the day word; the year sits behind it.
        let last = after - 1;
        let walkable = |t: usize| {
            let w = word(t);
            (w.eq_ignore_ascii_case("the") || w == "," || w == ".")
                && (is_space(gap(t)) || matches!(gap(t).chars().next(), Some(',' | '.')) && joins_words(&gap(t)[1..]))
        };
        let mut day_token = after;
        while day_token < starts.len() && walkable(day_token) {
            day_token += 1;
        }
        let spaced_suffix = spelled(day_token)
            || day_token + 1 < starts.len()
                && is_space(gap(day_token + 1))
                && turbo_grammar::lang::is_ordinal_suffix(word(day_token + 1));
        let year_token = day_token + 1 + usize::from(spaced_suffix);
        // After a comma an ordinal is still the month's day (`June,
        // 31st`), but a bare number before a word counts it (`in June,
        // 31 people`).
        let after_comma = || {
            gap(day_token).strip_prefix(',').is_some_and(joins_words)
                && (spaced_suffix
                    || !is_whole(word(day_token))
                    || year_token >= starts.len()
                    || !is_space(gap(year_token))
                    || word(year_token).len() == 4 && is_whole(word(year_token)))
        };
        if day_token < starts.len()
            && (is_space(gap(day_token))
                || after_comma()
                || word(last).len() <= 4 && gap(day_token).strip_prefix('.').is_some_and(joins_words))
            && impossible(last, day_token)
        {
            rejected.push(i);
            // Only the adjacent bare year belongs to this date. A new
            // clause, a complete ISO date or another month stays intact.
            // Spanish writes the year after `de` (`abril 31 de 2026`).
            let mut year_at = year_token;
            if year_at < starts.len()
                && word(year_at).eq_ignore_ascii_case("de")
                && year_at + 1 < starts.len()
                && is_space(gap(year_at + 1))
            {
                year_at += 1;
            }
            if let Some(year) = filters.get(i + 1)
                && matches!(&year.kind, FilterKind::Temporal(t) if t.grain == TimeGrain::Year)
                && year.surface.len() == 4
                && is_whole(&year.surface)
                && starts.get(year_at) == Some(&doc.from_source(view, year.span).start)
                && joins_words(gap(year_at).strip_prefix(',').unwrap_or(gap(year_at)))
            {
                rejected.push(i + 1);
            }
        } else if first > 0 && is_space(gap(first)) {
            let mut day = first - 1;
            if day > 0
                && (word(day).eq_ignore_ascii_case("of") || word(day).eq_ignore_ascii_case("de"))
                && is_space(gap(day))
            {
                day -= 1;
            }
            if day > 0 && is_space(gap(day)) && (turbo_grammar::lang::is_ordinal_suffix(word(day)) || spelled(day - 1))
            {
                day -= 1;
            }
            if impossible(first, day) {
                rejected.push(i);
            }
        }
    }
    if !rejected.is_empty() {
        // Filter indices are already in order. Other layers (such as a
        // glossary hit) can share a calendar reading's source span.
        let mut rejected = rejected.into_iter().peekable();
        let mut index = 0;
        filters.retain(|_| {
            let keep = rejected.next_if_eq(&index).is_none();
            index += 1;
            keep
        });
    }
}
