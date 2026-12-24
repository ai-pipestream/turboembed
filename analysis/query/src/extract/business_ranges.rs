//! Discard clock quantities and durations contained in a mixed business-day
//! and clock range selected by the English grammar but rejected by the resolver.

use std::{
    collections::HashSet,
    sync::{LazyLock, Mutex},
};

use turbo_analysis::{Document, Span};
use turbo_analysis_layers::{TimeKind, Tokens};
use turbo_grammar::time::{TimeValue, Unit, spec::Range};
use turbo_grammar::{ENGLISH_TIMES, Grammar, Output, Parser, engine::Item};

use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, QueryFilter};

// Keep at most one idle English verifier across requests. Busy callers parse
// independently. Long clauses are still fully parsed, but their allocated
// charts are not retained. Only clauses that need verification touch the slot.
static IDLE_PARSER: Mutex<Option<Parser>> = Mutex::new(None);
const MAX_RETAINED_CLAUSE_BYTES: usize = 128;

fn take_parser() -> Parser {
    IDLE_PARSER.try_lock().ok().and_then(|mut slot| slot.take()).unwrap_or_else(|| Parser::new(&ENGLISH_TIMES))
}

// The direction words the English grammar turns into a `Range::Next`
// stretch (its RELW entries with a direction); each can head the mixed
// range the resolver rejects.
fn direction(word: &str) -> bool {
    ["next", "following", "coming", "upcoming", "last", "previous", "prior", "past"]
        .iter()
        .any(|w| word.eq_ignore_ascii_case(w))
}

// A word that can head a mixed range the resolver rejects: a direction
// word, or `within` heading a `Range::Within` stretch.
fn range_head(word: &str) -> bool {
    // The grammar splits "next2" at the digit even when the query
    // tokenizer keeps the direction and amount together.
    let head = word.split(|c: char| c.is_ascii_digit()).next().unwrap_or_default();
    direction(head) || head.eq_ignore_ascii_case("within")
}

fn is_duration_filter(filter: &QueryFilter) -> bool {
    match &filter.kind {
        FilterKind::Temporal(time) => time.kind == TimeKind::Duration,
        FilterKind::Quantity(quantity) => with_lowercase(&quantity.unit, |unit| {
            matches!(
                unit,
                "h" | "hr"
                    | "hrs"
                    | "hour"
                    | "hours"
                    | "min"
                    | "mins"
                    | "minute"
                    | "minutes"
                    | "s"
                    | "sec"
                    | "secs"
                    | "second"
                    | "seconds"
            )
        }),
        _ => false,
    }
}

fn business_day_cue(token: &str) -> bool {
    // The word tokenizer can keep an amount attached to the unit cue.
    // The grammar verifies the split and the full range before any removal.
    let word = token.rsplit(|c: char| c.is_ascii_digit()).next().unwrap_or_default();
    word.eq_ignore_ascii_case("business")
        || word.eq_ignore_ascii_case("working")
        || word.eq_ignore_ascii_case("weekday")
        || word.eq_ignore_ascii_case("weekdays")
}

// The query trigger inventory intentionally omits words such as "few". Bound
// the verification parse with the grammar's own terminals and literal words.
fn grammar_token(token: &str) -> bool {
    static LITERALS: LazyLock<HashSet<&str>> = LazyLock::new(|| {
        ENGLISH_TIMES
            .rules()
            .iter()
            .flat_map(|r| r.items)
            .filter_map(|item| match item {
                Item::Word { text, .. } => Some(*text),
                Item::Node { .. } | Item::Separator | Item::GluedDash => None,
            })
            .collect()
    });
    token.bytes().any(|b| b.is_ascii_digit())
        || with_lowercase(token, |w| !ENGLISH_TIMES.lexicon().lookup(w).is_empty() || LITERALS.contains(w))
}

pub(super) fn remove_rejected_suffixes(doc: &Document, filters: &mut Vec<QueryFilter>) {
    if !filters.iter().any(is_duration_filter) {
        return;
    }
    let Some(tokens) = doc.get::<Tokens>() else { return };
    let view = tokens.spans.view();
    let text = doc.text(view);
    let (starts, ends) = tokens.spans.columns();
    let word = |i: usize| &text[starts[i] as usize..ends[i] as usize];

    let mut parser = None;
    let mut longest_clause = 0;
    let mut mentions = Vec::new();
    let mut rejected = Vec::new();
    let mut i = 0;
    while i < starts.len() {
        if !business_day_cue(word(i))
            || turbo_grammar::engine::lexer::in_address(text, starts[i] as usize, ends[i] as usize)
        {
            i += 1;
            continue;
        }
        let mut lo = i;
        while lo > 0
            && !turbo_grammar::engine::lexer::in_address(text, starts[lo - 1] as usize, ends[lo - 1] as usize)
            && grammar_token(word(lo - 1))
        {
            lo -= 1;
        }
        i += 1;
        while i < starts.len()
            && !turbo_grammar::engine::lexer::in_address(text, starts[i] as usize, ends[i] as usize)
            && grammar_token(word(i))
        {
            i += 1;
        }
        if !(lo..i).any(|k| range_head(word(k))) {
            continue;
        }
        // Keep grammar prefixes such as "within the" and one preceding token
        // outside the clause for contextual checks such as "will last".
        let before = lo.saturating_sub(1);
        let offset = if before < lo
            && turbo_grammar::engine::lexer::in_address(text, starts[before] as usize, ends[before] as usize)
        {
            starts[lo]
        } else {
            starts[before]
        };
        let clause = &text[offset as usize..ends[i - 1] as usize];
        longest_clause = longest_clause.max(clause.len());
        let parser = parser.get_or_insert_with(take_parser);
        parser.parse(clause);
        mentions.clear();
        parser.select(clause, Output::Time, &mut mentions);
        for m in &mentions {
            if let Some(TimeValue::Range { range: Range::Next { length, .. } | Range::Within { length }, .. }) =
                parser.times().get(&m.value)
                && length.parts().iter().any(|(unit, _)| matches!(unit, Unit::BusinessDay | Unit::Weekday))
                && length.parts().iter().any(|(unit, _)| unit.is_clock())
            {
                let span = doc.to_source(view, Span::new(offset + m.start, offset + m.end));
                let source = &doc.source()[span.range()];
                let head = source.split_whitespace().next().unwrap_or_default();
                if range_head(head)
                    && !source.contains('\u{2029}')
                    && !source.lines().any(|line| line.trim().is_empty())
                {
                    rejected.push(span);
                }
            }
        }
    }

    if longest_clause <= MAX_RETAINED_CLAUSE_BYTES
        && let Some(mut parser) = parser
    {
        parser.parse("");
        if let Ok(mut slot) = IDLE_PARSER.try_lock()
            && slot.is_none()
        {
            *slot = Some(parser);
        }
    }

    // Run after competing filters were resolved. Otherwise a measure such as
    // "1 hour" could immediately reappear as a quantity at the same offsets.
    filters.retain(|f| {
        let i = rejected.partition_point(|r| r.end <= f.span.start);
        !(is_duration_filter(f) && rejected.get(i).is_some_and(|r| r.contains(f.span)))
    });
}
