//! Merge explicit zone names into the gaps between selected time expressions.
use std::collections::HashMap;
use std::sync::LazyLock;

use super::{NAMES, Region, Zone, at, numeric, offset_for, resolution::suffix};
use crate::engine::{Kind, Lexed};
use turbo_analysis::{Ix, Span};
use turbo_analysis_layers::{DateTime, Modifier, TimeGrain, TimeKind, TimeMention, Times};
use turbo_unicode::whitespace::{is_line_break, is_whitespace};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StartWord {
    AbbreviationOnly,
    NameOrOffset,
}

static START_WORDS: LazyLock<HashMap<&str, StartWord>> = LazyLock::new(|| start_words(NAMES));

fn start_words(names: &[(&'static str, Zone)]) -> HashMap<&'static str, StartWord> {
    use StartWord::{AbbreviationOnly, NameOrOffset};
    let mut starts = HashMap::from([
        ("cst", AbbreviationOnly),
        ("ist", AbbreviationOnly),
        ("pt", AbbreviationOnly),
        ("utc", NameOrOffset),
        ("gmt", NameOrOffset),
    ]);
    for &(name, _) in names {
        if let Some((first, _)) = name.split_once(' ') {
            // A longer name can stand alone even if its first word is also an abbreviation.
            starts.insert(first, NameOrOffset);
        } else {
            starts.entry(name).or_insert(AbbreviationOnly);
        }
    }
    starts
}

// Reserve signed offset bytes before the chart can use them as clock
// digits. The zone prefix remains eligible as a suffix of a real clock.
pub(crate) fn signed_offsets(text: &str, lex: &Lexed) -> Vec<Span> {
    lex.lexemes
        .iter()
        .filter_map(|token| {
            let start = token.start as usize;
            let prefix_end = token.end as usize;
            let prefix = &text[start..prefix_end];
            if !(prefix.eq_ignore_ascii_case("utc") || prefix.eq_ignore_ascii_case("gmt"))
                || joins_word(text[..start].chars().next_back())
            {
                return None;
            }
            let (_, len) = numeric(&text[prefix_end..])?;
            let end = prefix_end + len;
            (len != 0 && !joins_word(text[end..].chars().next())).then(|| Span::new(token.end, end as u32))
        })
        .collect()
}

fn joins_word(c: Option<char>) -> bool {
    c.is_some_and(|c| c.is_alphanumeric() || c == '_')
}

// Only an adjacent designation gives a standalone abbreviation its zone reading.
// Inspect the source gaps too: the lexer may have skipped a web address.
fn has_zone_designation(text: &str, lex: &Lexed, i: usize) -> bool {
    let adjacent = |left: usize| {
        let gap = &text[lex.lexemes[left].end as usize..lex.lexemes[left + 1].start as usize];
        let wrap = gap.trim_matches(|c: char| is_whitespace(c as u32) && !is_line_break(c as u32));
        // A label may wrap once across a line, but cannot cross a blank line or paragraph break.
        matches!(wrap, "" | "\n" | "\r" | "\r\n" | "\u{b}" | "\u{85}" | "\u{2028}")
    };
    let single = |j| matches!(lex.word(j), "timezone" | "tijdzone");
    let pair = |j| matches!((lex.word(j), lex.word(j + 1)), ("time", "zone") | ("zona", "horaria")) && adjacent(j);
    if i + 1 < lex.len() && adjacent(i) && (single(i + 1) || i + 2 < lex.len() && pair(i + 1)) {
        return true;
    }
    let Some(mut label) = i.checked_sub(1).filter(|&j| adjacent(j)) else { return false };
    if lex.word(label) == ":" {
        let Some(prev) = label.checked_sub(1).filter(|&j| adjacent(j)) else { return false };
        label = prev;
    }
    single(label) || label > 0 && pair(label - 1)
}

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
        if joins_word(text[..start].chars().next_back()) {
            continue;
        }
        let first = lex.word(i);
        let Some(&start_word) = START_WORDS.get(first) else { continue };
        if start_word == StartWord::AbbreviationOnly && !has_zone_designation(text, lex, i) {
            continue;
        }
        let Some(z) = at(text, start, region) else { continue };
        // A name stays on one line: `London\nTime: 5pm` holds two fields.
        if joins_word(text[z.end..].chars().next()) || text[start..z.end].chars().any(|c| is_line_break(c as u32)) {
            continue;
        }
        // A prefix of a longer name may still resolve to a bare abbreviation.
        if start_word == StartWord::NameOrOffset
            && z.end == token.end as usize
            && !matches!(first, "utc" | "gmt")
            && !has_zone_designation(text, lex, i)
        {
            continue;
        }
        while before < ends.len() && ends[before] <= token.start {
            before += 1;
        }
        // A non-clock suffix or numeric unit does not form a separate zone.
        if before > copied && text[ends[before - 1] as usize..start].trim().is_empty()
            || i > 0 && lex.lexemes[i - 1].kind == Kind::Numeral && lex.lexemes[i - 1].start >= covered
        {
            continue;
        }
        // The name replaces a mention it contains, such as the season in
        // `Central European Summer Time`. A partial overlap keeps the mention.
        let mut after = before;
        while after < ends.len() && starts[after] >= token.start && ends[after] as usize <= z.end {
            after += 1;
        }
        if starts.get(after).is_some_and(|&s| (s as usize) < z.end) {
            continue;
        }
        for j in copied..before {
            out.push(times.get(Ix::new(j as u32)));
        }
        copied = after;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn designation_precheck_covers_only_abbreviation_only_starts() {
        let mut words: Vec<_> = START_WORDS
            .iter()
            .filter_map(|(&word, &kind)| (kind == StartWord::AbbreviationOnly).then_some(word))
            .collect();
        words.sort_unstable();
        assert_eq!(
            words,
            ["cdt", "cest", "cet", "cst", "edt", "eest", "eet", "est", "ist", "mdt", "mst", "pdt", "pst", "pt"]
        );
        for word in ["utc", "gmt", "pacific", "zona", "tijd"] {
            assert_eq!(START_WORDS.get(word), Some(&StartWord::NameOrOffset));
        }
    }

    #[test]
    fn longer_name_prefixes_bypass_the_precheck_in_either_inventory_order() {
        let names = ["est", "est longer", "pst longer", "pst", "pt longer"].map(|name| (name, Zone::Fixed(0)));
        let starts = start_words(&names);
        for word in ["est", "pst", "pt"] {
            assert_eq!(starts.get(word), Some(&StartWord::NameOrOffset));
        }
    }
}
