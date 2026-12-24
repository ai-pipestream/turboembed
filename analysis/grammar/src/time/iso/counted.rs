//! A counted length before the relation word moves an extended
//! timestamp to one instant, as the chart's counted-move rules move a
//! day the grammar reads (`3 days before 2026-07-14` is the day
//! 2026-07-11): `3 days before 2026-07-14T15:00` is 2026-07-11T15:00
//! and `2 hours after 2026-07-14T15:00` is 2026-07-14T17:00, as one
//! mention on the document path and one filter on the query path
//! (#4759). A length under a comparison head, a negation cue or a
//! window head keeps its own reading and the relation its bound, as
//! do calendar units and fractional counts.

use turbo_analysis_layers::Relation;

use super::identifier;
use crate::engine::Grammar;
use crate::engine::lexer::fold;

/// English unit words of a counted move, with the seconds one unit
/// counts. Day, week and clock units have exact spans.
pub(crate) static ENGLISH_UNITS: &[(&str, i64)] = &[
    ("second", 1),
    ("seconds", 1),
    ("minute", 60),
    ("minutes", 60),
    ("hour", 3_600),
    ("hours", 3_600),
    ("day", 86_400),
    ("days", 86_400),
    ("week", 604_800),
    ("weeks", 604_800),
];

/// Spanish unit words of a counted move, with the seconds one unit
/// counts, the accented and plain spellings of `días` alike.
pub(crate) static SPANISH_UNITS: &[(&str, i64)] = &[
    ("segundo", 1),
    ("segundos", 1),
    ("minuto", 60),
    ("minutos", 60),
    ("hora", 3_600),
    ("horas", 3_600),
    ("día", 86_400),
    ("días", 86_400),
    ("dias", 86_400),
    ("semana", 604_800),
    ("semanas", 604_800),
];

/// The identifier words before `start`, nearest first, each with its
/// byte offset, while the gap between two words is horizontal space
/// alone. The caller checks the gap from the nearest word to `start`.
pub(crate) fn words_before(text: &str, start: usize) -> Vec<(usize, &str)> {
    let before = &text[..start];
    let mut end = before.char_indices().rev().find(|&(_, c)| identifier(c)).map_or(0, |(i, c)| i + c.len_utf8());
    let head = &before[..end];
    let mut words = Vec::new();
    while end > 0 {
        let word_end =
            head[..end].char_indices().rev().find(|&(_, c)| identifier(c)).map_or(0, |(i, c)| i + c.len_utf8());
        if word_end == 0 {
            break;
        }
        let at =
            head[..word_end].char_indices().rev().find(|&(_, c)| !identifier(c)).map_or(0, |(i, c)| i + c.len_utf8());
        if !words.is_empty() && !head[word_end..end].chars().all(super::super::comparison::horizontal_space) {
            break;
        }
        words.push((at, &head[at..word_end]));
        end = at;
    }
    words
}

/// Whether the phrase at `phrase_start` opens with a word the chart
/// moves a day by: `before`, `after` or Spanish `antes`. `until`,
/// `till`, `by` and the `than` phrases bound an instant without
/// moving one, so a counted length before them keeps its bound.
fn move_word(text: &str, phrase_start: usize, relation: Relation) -> bool {
    if !matches!(relation, Relation::Before | Relation::After) {
        return false;
    }
    let Some(word) = text.get(phrase_start..) else { return false };
    let word: String = word.chars().take_while(|c| identifier(*c)).collect();
    matches!(word.to_lowercase().as_str(), "before" | "after" | "antes")
}

/// Whether the grammar is Spanish: its counted moves join a span with
/// `u` (`7 u 8 días`), which English and Dutch text does not read as a
/// joining word.
fn spanish(grammar: &dyn Grammar) -> bool {
    std::ptr::eq(grammar.iso_move_units(), SPANISH_UNITS)
}

/// Whether `word` is a spelled count of the grammar's number lexicon
/// (`two`, `siete`), in the lexer's lookup form.
fn spelled_count(grammar: &dyn Grammar, word: &str) -> bool {
    let folds = grammar.words().folds();
    let form: String = word.chars().flat_map(char::to_lowercase).map(|c| if folds { fold(c) } else { c }).collect();
    !form.is_empty()
        && form.chars().all(|c| c.is_alphabetic())
        && grammar.lexicon().lookup(&form).iter().any(|e| e.dim.0 < crate::lang::unit_pack::NUMBER_DIMS)
}

/// Whether `word` joins the two counts of a span: `to`, `or`, `through`,
/// `till`, Spanish `a`, `o`, `hasta` and, in Spanish text, `u`. The
/// accent-folded `ó` reads as `o`.
fn joins_counts(grammar: &dyn Grammar, word: &str) -> bool {
    let folds = grammar.words().folds();
    let form: String = word.chars().flat_map(char::to_lowercase).map(|c| if folds { fold(c) } else { c }).collect();
    matches!(form.as_str(), "to" | "or" | "and" | "through" | "thru" | "till" | "a" | "o" | "hasta" | "y")
        || (spanish(grammar) && form == "u")
}

/// Whether the count closes a span of counts spelled out with spaces:
/// `2 to 3 days`, `2 or 3 days`, `two or 3 days`, `2 through 3 days`,
/// Spanish `2 a 3 días`, `2 ó 3 días`, `7 u 8 días`, `siete u 8 días`,
/// or a spaced dash (`2 - 3 days`, `2 -3 days`, `2 -- 3 days`). The
/// count alone is not the length moved.
fn spelled_span(before: &str, words: &[(usize, &str)], grammar: &dyn Grammar) -> bool {
    let number = |w: &str| !w.is_empty() && w.bytes().all(|b| b.is_ascii_digit());
    if let [_, _, (_, join), (_, first), ..] = words
        && joins_counts(grammar, join)
        && (number(first) || spelled_count(grammar, first))
    {
        return true;
    }
    // A dash run before the count, spaced or glued to it (`2 - 3`,
    // `2 -3`, `2 -- 3`): the word before the dashes ends the span.
    let spaced = before.trim_end_matches(super::super::comparison::horizontal_space);
    let dashed = spaced.trim_end_matches(['-', '\u{2013}', '\u{2014}']);
    dashed.len() < spaced.len()
        && dashed.trim_end_matches(super::super::comparison::horizontal_space).ends_with(|c: char| c.is_ascii_digit())
}

/// Whether `word` is a unit word of the grammar's time lexicon, in the
/// lexer's lookup form: `month`, `yr`, `fortnight`, Spanish `dia`, `año`.
fn time_unit_word(grammar: &dyn Grammar, word: &str) -> bool {
    let Some(categories) = grammar.calendar_categories() else { return false };
    let folds = grammar.words().folds();
    let form: String = word.chars().flat_map(char::to_lowercase).map(|c| if folds { fold(c) } else { c }).collect();
    grammar.lexicon().lookup(&form).iter().any(|entry| entry.dim == categories.unit)
}

/// Whether the count closes a sum of lengths: `1 day and 12 hours`, `2
/// days 3 hours`, `2 days, 3 hours`, `1 month and 2 days`, Spanish `1 día
/// y 12 horas`, `1h 30 minutes`. The word before the count, or before
/// `and`, `y` or `e`, is a unit word of the grammar's time lexicon or a
/// one letter unit after its count. The last term alone is not the length
/// moved, so the sum keeps its own reading.
fn summed(before: &str, grammar: &dyn Grammar) -> bool {
    let space = super::super::comparison::horizontal_space;
    let last_word = |text: &str| -> usize {
        text.char_indices().rev().take_while(|&(_, c)| identifier(c)).last().map_or(text.len(), |(i, _)| i)
    };
    let mut rest = before.trim_end_matches(space);
    rest = rest.strip_suffix(',').unwrap_or(rest).trim_end_matches(space);
    let mut at = last_word(rest);
    if matches!(rest[at..].to_lowercase().as_str(), "and" | "y" | "e") {
        rest = rest[..at].trim_end_matches(space);
        rest = rest.strip_suffix(',').unwrap_or(rest).trim_end_matches(space);
        at = last_word(rest);
    }
    at < rest.len() && (time_unit_word(grammar, &rest[at..]) || letter_unit(rest, at))
}

/// Whether the word at `at` is a one letter unit after its count, which
/// the duration rules read with no lexicon entry: `1h 30 minutes`, `2d 3
/// hours`, Spanish `1 h y 30 minutos`.
fn letter_unit(rest: &str, at: usize) -> bool {
    let letter = rest[at..].trim_start_matches(|c: char| c.is_ascii_digit());
    let counted = letter.len() < rest.len() - at
        || rest[..at]
            .trim_end_matches(super::super::comparison::horizontal_space)
            .ends_with(|c: char| c.is_ascii_digit());
    counted && ["h", "d", "w", "y"].iter().any(|unit| letter.eq_ignore_ascii_case(unit))
}

/// A bare counted length immediately before the relation phrase at
/// `phrase_start`, and the signed seconds it moves the instant:
/// negative before, positive after. The count is an unsigned integer
/// and the unit one the language's table holds, so a comparison head,
/// a negation or window cue, a calendar unit or a fractional count
/// refuses and the timestamp keeps the relation's bound (#4759).
pub(super) fn counted_move(
    text: &str,
    phrase_start: usize,
    relation: Relation,
    grammar: &dyn Grammar,
) -> Option<(usize, i64)> {
    let units = grammar.iso_move_units();
    if !move_word(text, phrase_start, relation) {
        return None;
    }
    let words = words_before(text, phrase_start);
    let &(unit_at, unit) = words.first()?;
    if !text[unit_at + unit.len()..phrase_start].chars().all(super::super::comparison::horizontal_space) {
        return None;
    }
    let seconds = units.iter().find(|&&(word, _)| unit.eq_ignore_ascii_case(word))?.1;
    let &(count_at, count) = words.get(1)?;
    // The count is one integer token: a decimal mark glued before or
    // after it (`1.5 days`, `1,5 días`) makes a fraction, and a slash or
    // a dash between it and another digit makes a fraction or a span of
    // counts (`1/2 days`, `2-3 days`, `2\u{2013}3 days`); each keeps the
    // relation's bound like any calendar fraction. A dash with no digit
    // beyond it (`-3 days`, a list dash) leaves the count whole.
    let (before, after) = (&text[..count_at], &text[count_at + count.len()..]);
    let mark = |c: Option<char>| matches!(c, Some('.' | ','));
    let span = |c: Option<char>, beyond: Option<char>| {
        matches!(c, Some('/' | '-' | '\u{2013}' | '\u{2014}')) && beyond.is_some_and(|d| d.is_ascii_digit())
    };
    let (mut back, mut ahead) = (before.chars().rev(), after.chars());
    let (b1, a1) = (back.next(), ahead.next());
    if mark(b1)
        || mark(a1)
        || span(b1, back.next())
        || span(a1, ahead.next())
        || spelled_span(before, &words, grammar)
        || summed(before, grammar)
    {
        return None;
    }
    if !count.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: i64 = count.parse().ok()?;
    if let Some(&(_, head)) = words.get(2) {
        let head = head.to_lowercase();
        if matches!(head.as_str(), "no" | "not" | "niet" | "within" | "binnen") {
            return None;
        }
    }
    let heads: Vec<String> = words
        .iter()
        .skip(2)
        .take(3)
        .rev()
        .map(|&(_, w)| w.to_lowercase().chars().map(crate::engine::lexer::fold).collect::<String>())
        .collect();
    let heads: Vec<&str> = heads.iter().map(String::as_str).collect();
    // `comparison_cue` holds the shared heads; Spanish `más de` and
    // `menos de` move a point through their own rules, so the pair
    // refuses here the same way.
    if crate::time::comparison_cue(&heads).is_some()
        || (heads.len() >= 2 && matches!(heads[heads.len() - 2..], ["mas" | "menos", "de"]))
    {
        return None;
    }
    let shift = n.checked_mul(seconds)?;
    Some((count_at, if relation == Relation::Before { -shift } else { shift }))
}
