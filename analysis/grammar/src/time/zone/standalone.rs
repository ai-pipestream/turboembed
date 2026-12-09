//! Merge explicit zone names into the gaps between selected time expressions.
use std::collections::HashMap;
use std::sync::LazyLock;

use super::{NAMES, Region, Zone, at, numeric, offset_for, resolution::suffix};
use crate::engine::{Kind, Lexed};
use turbo_analysis::{Ix, Span};
use turbo_analysis_layers::{DateTime, Modifier, TimeGrain, TimeKind, TimeMention, Times};
use turbo_unicode::whitespace::{is_line_break, is_whitespace};

// How a word can start a zone other than UTC or GMT: alone, as an
// abbreviation that needs a designation, or as the first word of longer names.
#[derive(Debug, Default, PartialEq, Eq)]
struct StartWord {
    abbreviation: bool,
    // The words after this one, for each longer name it starts.
    longer: Vec<Vec<&'static str>>,
}

static START_WORDS: LazyLock<HashMap<&str, StartWord>> = LazyLock::new(|| start_words(NAMES));

/// Quick check on an already lexed word before scanning the source for a zone.
pub(crate) fn starts_zone(word: &str) -> bool {
    matches!(word, "utc" | "gmt") || START_WORDS.contains_key(word)
}

fn start_words(names: &[(&'static str, Zone)]) -> HashMap<&'static str, StartWord> {
    let mut starts: HashMap<_, StartWord> = HashMap::new();
    for word in ["cst", "ist", "pt"] {
        starts.entry(word).or_default().abbreviation = true;
    }
    for &(name, _) in names {
        match name.split_once(' ') {
            Some((first, rest)) => starts.entry(first).or_default().longer.push(rest.split(' ').collect()),
            None => starts.entry(name).or_default().abbreviation = true,
        }
    }
    starts
}

// Whether the text after token `i` may spell the rest of a longer name: each
// word after whitespace, in any case. `at` makes the exact test; this one
// spares prose such as `Central Park` or `la hora de comer` that parse. It reads
// the source, since a grammar's own word forms may fold accents.
fn longer_name_may_follow(text: &str, lex: &Lexed, i: usize, longer: &[Vec<&str>]) -> bool {
    let after = &text[lex.lexemes[i].end as usize..];
    longer.iter().any(|rest| {
        rest.iter()
            .try_fold(after, |tail, word| after_word(tail.trim_start_matches(|c: char| is_whitespace(c as u32)), word))
            .is_some()
    })
}

// The rest of `tail` after a prefix whose lowercase form is `word`.
fn after_word<'a>(tail: &'a str, word: &str) -> Option<&'a str> {
    let mut want = word.chars();
    let mut chars = tail.char_indices();
    while !want.as_str().is_empty() {
        let (_, c) = chars.next()?;
        if !c.to_lowercase().all(|l| want.next() == Some(l)) {
            return None;
        }
    }
    Some(&tail[chars.offset()..])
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
            let len = reserved_offset_len(&text[prefix_end..])?;
            Some(Span::new(token.end, (prefix_end + len) as u32))
        })
        .collect()
}

fn reserved_offset_len(tail: &str) -> Option<usize> {
    if let Some((_, len)) = numeric(tail) {
        return (len != 0 && !joins_word(tail[len..].chars().next())).then_some(len);
    }

    // A refused offset still owns its numeric fields. Ranking must be free
    // to select the next word or clock, even if a longer node spans both.
    let mut end = 0;
    loop {
        let rest = &tail[end..];
        let field = match rest.as_bytes().first() {
            Some(b'+' | b'-' | b':') => rest.trim_start_matches(['+', '-', ':']),
            Some(b'.') if end != 0 => &rest[1..],
            _ => break,
        };
        let digits = field.bytes().take_while(u8::is_ascii_digit).count();
        if digits == 0 {
            break;
        }
        end += rest.len() - field.len() + digits;
    }
    (end != 0).then_some(end)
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
        let universal = matches!(first, "utc" | "gmt");
        if !universal {
            let Some(start_word) = START_WORDS.get(first) else { continue };
            // Prose uses first words alone (`Central Park`, `la hora de comer`). With no
            // longer name after it, `at` can read only an abbreviation, which needs a designation.
            if !longer_name_may_follow(text, lex, i, &start_word.longer)
                && !(start_word.abbreviation && has_zone_designation(text, lex, i))
            {
                continue;
            }
        }
        let Some(z) = at(text, start, region) else { continue };
        // A name stays on one line: `London\nTime: 5pm` holds two fields.
        if joins_word(text[z.end..].chars().next()) || text[start..z.end].chars().any(|c| is_line_break(c as u32)) {
            continue;
        }
        // A bare abbreviation needs its designation, also when it starts a longer name.
        let abbreviation = !universal && z.end == token.end as usize;
        if abbreviation && !has_zone_designation(text, lex, i) {
            continue;
        }
        while before < ends.len() && ends[before] <= token.start {
            before += 1;
        }
        // UTC/GMT and already-designated abbreviations can start an independent line.
        // A line break alone does not disambiguate a longer clock qualifier such as
        // "hora de Madrid". A preceding field label already separates it from the clock.
        let independent = universal || abbreviation;
        let follows_mention = before > copied
            && text[ends[before - 1] as usize..start]
                .chars()
                .all(|c| is_whitespace(c as u32) && !(independent && is_line_break(c as u32)));
        let follows_number = i > 0
            && lex.lexemes[i - 1].kind == Kind::Numeral
            && lex.lexemes[i - 1].start >= covered
            && !(independent && text[lex.lexemes[i - 1].end as usize..start].chars().any(|c| is_line_break(c as u32)));
        if follows_mention || follows_number {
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
    use crate::engine::NumeralStyle;

    #[test]
    fn designation_precheck_covers_only_abbreviation_only_starts() {
        let mut words: Vec<_> = START_WORDS
            .iter()
            .filter_map(|(&word, start)| (start.abbreviation && start.longer.is_empty()).then_some(word))
            .collect();
        words.sort_unstable();
        assert_eq!(
            words,
            ["cdt", "cest", "cet", "cst", "edt", "eest", "eet", "est", "ist", "mdt", "mst", "pdt", "pst", "pt"]
        );
        for word in ["pacific", "zona", "tijd"] {
            assert!(!START_WORDS[word].abbreviation && !START_WORDS[word].longer.is_empty(), "{word}");
        }
        assert!(!START_WORDS.contains_key("utc") && !START_WORDS.contains_key("gmt"));
    }

    #[test]
    fn a_first_word_needs_the_rest_of_a_longer_name_after_whitespace() {
        let style =
            NumeralStyle { mixed_separators: false, space_groups: false, indian_groups: false, decimal_comma: false };
        for (text, follows) in [
            ("Pacific Standard Time", true),
            ("pacific\u{a0}TIME", true),
            ("Pacific\ntime", true),
            ("hora de Madrid", true),
            ("ZONA HORARIA DEL PACÍFICO", true),
            ("Central European Summer Time", true),
            ("Central Park", false),
            ("Pacific, time", false),
            ("Pacific", false),
            ("hora de comer", false),
            ("hora de", false),
            ("zona horaria del Paci\u{301}fico", false),
            ("tijd in de klas", false),
            ("Madrid airport", false),
            ("UTC", false),
        ] {
            let mut lex = Lexed::default();
            lex.lex(text, &style);
            let longer = START_WORDS.get(lex.word(0)).map_or(&[][..], |start| &start.longer);
            assert_eq!(longer_name_may_follow(text, &lex, 0, longer), follows, "{text}");
        }
        assert_eq!(after_word("TIME zone", "time"), Some(" zone"));
        assert_eq!(after_word("tim", "time"), None);
    }

    #[test]
    fn an_abbreviation_can_also_start_a_longer_name_in_either_inventory_order() {
        let names = ["est", "est longer", "pst longer", "pst", "pt longer"].map(|name| (name, Zone::Fixed(0)));
        let starts = start_words(&names);
        for word in ["est", "pst", "pt"] {
            assert_eq!(starts[word], StartWord { abbreviation: true, longer: vec![vec!["longer"]] }, "{word}");
        }
    }
}
