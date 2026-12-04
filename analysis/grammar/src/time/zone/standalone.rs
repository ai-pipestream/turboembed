//! Merge explicit zone names into the gaps between selected time expressions.
use std::collections::HashSet;
use std::sync::LazyLock;

use super::{NAMES, Region, Zone, at, offset_for, resolution::suffix};
use crate::engine::{Kind, Lexed};
use turbo_analysis::{Ix, Span};
use turbo_analysis_layers::{DateTime, Modifier, TimeGrain, TimeKind, TimeMention, Times};

// Run the complete zone reader only at a word that can begin a name.
static START_WORDS: LazyLock<HashSet<&str>> = LazyLock::new(|| {
    NAMES
        .iter()
        .filter_map(|(name, _)| name.split_whitespace().next())
        .chain(["utc", "gmt", "cst", "ist", "pt"])
        .collect()
});

pub(crate) fn add_standalone(
    text: &str,
    lex: &Lexed,
    times: Times,
    region: Region,
    reference: Option<DateTime>,
) -> Times {
    let (starts, ends) = times.spans.columns();
    let mut before = 0;
    let mut copied = 0;
    let mut out = Times::new(times.spans.view());
    let mut covered = 0;
    let mut offset = String::new();
    for (i, token) in lex.lexemes.iter().enumerate() {
        if token.kind != Kind::Word || token.start < covered {
            continue;
        }
        let start = token.start as usize;
        if text[..start].chars().next_back().is_some_and(|c| c.is_alphanumeric() || c == '_') {
            continue;
        }
        let first = lex.word(i);
        if !START_WORDS.contains(first) {
            continue;
        }
        let Some(z) = at(text, start, region) else { continue };
        if text[z.end..].chars().next().is_some_and(|c| c.is_alphanumeric() || c == '_') {
            continue;
        }
        while before < ends.len() && ends[before] <= token.start {
            before += 1;
        }
        // Keep the existing treatment of non-clock suffixes and numeric units.
        if before > copied && text[ends[before - 1] as usize..start].trim().is_empty()
            || i > 0 && lex.lexemes[i - 1].kind == Kind::Numeral
        {
            continue;
        }
        // A numeric UTC/GMT offset can itself look like a clock (05:30).
        // The signed offset owns its digits, but never displaces a clock
        // whose expression extends outside the zone.
        let mut after = before;
        while starts.get(after).is_some_and(|&s| (s as usize) < z.end) {
            after += 1;
        }
        if before < after
            && !(matches!(first, "utc" | "gmt") && starts[before] > token.end && ends[after - 1] as usize <= z.end)
        {
            continue;
        }
        for j in copied..before {
            out.push(times.get(Ix::new(j as u32)));
        }
        copied = after;
        before = after;
        offset.clear();
        if let Some(minutes) = offset_for(z.zone, reference) {
            suffix(&mut offset, minutes).expect("writing into a String");
        }
        out.push(TimeMention {
            span: Span::new(token.start, z.end as u32),
            kind: TimeKind::TimeZone,
            grain: TimeGrain::Minute,
            modifier: Modifier::NONE,
            start: None,
            end: None,
            duration_ms: None,
            ambiguous: z.zone == Zone::Unresolved,
            timex: &offset,
        });
        covered = z.end as u32;
    }
    if out.spans.is_empty() {
        return times;
    }
    for i in copied..times.spans.len() {
        out.push(times.get(Ix::new(i as u32)));
    }
    out
}
