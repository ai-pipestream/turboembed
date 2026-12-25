//! Two parts of one unit under one comparison head: when `less than
//! 2 days and 3 days` is one length of 5 days, and when the words around
//! it leave two.

use turbo_analysis_layers::TimeGrain;

use super::{HeadWords, NUM, PLURAL, duration_of};
use crate::engine::{Ctx, Dim, Lexicon, Node, Rule};
use crate::time::TimeValue;
use crate::time::duration::{Duration, Unit};
use crate::time::spec::DateSpec;
use crate::value::Value;

/// Whether the two parts of a sum state one unit with one unit word
/// under a head that scopes over both.
pub(super) fn same_unit_under_head(v: &[Value], c: &Ctx<'_>, heads: HeadWords, words: &Lexicon, unit: Dim) -> bool {
    let part = |pos: usize| c.chart.starting_at(pos).any(|(_, n)| n.end as usize == c.end && n.value == v[1]);
    (c.start + 1..c.end).rev().find(|&pos| part(pos)).is_some_and(|second| {
        same_unit_word(c, second, words, unit)
            && duration_of(c, &v[1])
                .is_some_and(|last| !last_part_stands_apart(c, last) && !last_part_goes_on(c, second, last))
            && scoped_head(c, heads, second)
    })
}

/// Whether the last part of the sum, `last` at `second`, is the start of
/// a length in another unit: `más de 2 días y 3 días hábiles`.
fn last_part_goes_on(c: &Ctx<'_>, second: usize, last: Duration) -> bool {
    let unit = |d: Duration| d.parts().first().map(|p| p.0);
    c.chart
        .starting_at(second)
        .any(|(_, n)| n.end as usize > c.end && duration_of(c, &n.value).is_some_and(|d| unit(d) != unit(last)))
}

/// Whether the words after the sum take its last part on their own:
/// `or less` and `or more` bound that part (`over 5 minutes and 10
/// minutes or less`), `max`, `maximum`, `at most`, `or under`, Spanish
/// `como máximo` and `o menos de` with no length after `de` (`al menos
/// 3 días y 7 días como máximo`, `5 años o menos de experiencia`)
/// bound it the same way, `earlier`, `later`, Spanish `más tarde`,
/// Dutch `daarna` and Dutch `in de toekomst` move it from now (`more
/// than 2 weeks and 1 week later`), `old` and `, respectively` name it
/// on their own (`10 years old`), and `after` or `before` moves it
/// from an event (`over 2 hours and 3 hours after the surgery`). Such
/// parts stay two mentions. A day or a clock after `after` moves the
/// summed length as it moves one length.
fn last_part_stands_apart(c: &Ctx<'_>, last: Duration) -> bool {
    let word = |i: usize| if c.joins_previous(i) { c.word(i) } else { "" };
    let (first, next, third) = (word(c.end), word(c.end + 1), word(c.end + 2));
    let joined = matches!(third, "than" | "de" | "dan");
    // `o menos de experiencia` names the bounded thing after `de`, it
    // does not join the next length. Only a length right after `de`
    // (`o menos de 5 días`) keeps the sum under the head.
    let de_continues = third == "de" && c.chart.starting_at(c.end + 3).any(|(_, n)| duration_of(c, &n.value).is_some());
    let moves = |time| {
        let TimeValue::Point { point, .. } = time else { return false };
        point.date.grain().map_or(last.finest().is_some_and(Unit::is_clock), |grain| grain == TimeGrain::Day)
    };
    match (first, next) {
        ("or", "less" | "more" | "fewer" | "longer" | "shorter") => !joined,
        ("o", "menos" | "más" | "mas") => !joined || (third == "de" && !de_continues),
        ("of", "minder" | "meer" | "langer" | "korter") => !joined,
        ("or", "under") | ("at", "most") => true,
        ("max" | "maximum", _) | ("daarna", _) | ("old", _) | ("respectively", _) => true,
        (",", "respectively") => true,
        ("como", "maximo" | "máximo" | "ma\u{0301}ximo") => true,
        ("earlier" | "later" | "eerder", _) | ("más" | "mas", "tarde") => true,
        ("in", "de") => third == "toekomst",
        // Spanish moves a length only from a day, or from a clock for
        // hours. Any other time keeps its own bound: `después de julio`.
        ("después" | "despues" | "antes", "de" | "del") => !time_starts(c, c.end + 2, moves),
        ("a", "partir") => !time_starts(c, c.end + 3, moves),
        ("desde", _) => !time_starts(c, c.end + 1, moves),
        ("después" | "despues" | "antes" | "tras", _) => true,
        _ => super::super::range::MOVED_FROM.contains(&first) && !time_starts(c, c.end + 1, |_| true),
    }
}

/// Whether a day or a clock that `takes` accepts starts at lexeme `at`,
/// or after its article (`antes del lunes`, `na de kerst`). A length is
/// neither, and a bare number counts what follows it: `after 2 hours of
/// surgery`, `after 3 meetings` and `before the 3 meetings` name an
/// event. Only `las 5` is a clock and `2026` a year. A day of the month
/// with nothing to anchor it (`the first dose`, `de eerste dosis`,
/// `the 21st birthday`) names an event too: the date builders state it
/// as a calendar day with no month, no weekday and no clock, where an
/// anchored day carries a month (`the first of august`), a weekday
/// (`monday the 21st`) or another spec (`the 21st this month`).
fn time_starts(c: &Ctx<'_>, at: usize, takes: impl Fn(TimeValue) -> bool) -> bool {
    let article =
        |i: usize| i < c.lexed.len() && matches!(c.word(i), "the" | "el" | "la" | "los" | "las" | "de" | "het");
    let year = |w: &str| w.len() == 4 && w.bytes().all(|b| b.is_ascii_digit());
    let lone_day = |time: TimeValue| {
        let TimeValue::Point { point, .. } = time else { return false };
        point.time == Default::default() && matches!(point.date, DateSpec::Cal { month: 0, day: 1.., weekday: 0, .. })
    };
    let named = |i: usize| {
        let number = i + usize::from(article(i) && !matches!(c.word(i), "la" | "las"));
        let bare = |n: &Node| {
            n.end as usize == number + 1
                && !year(c.word(number))
                && c.chart.starting_at(number).any(|(_, m)| m.dim == NUM && m.end == n.end)
        };
        c.joins_previous(i)
            && c.chart.starting_at(i).any(|(_, n)| {
                let time = c.time_of(&n.value);
                let time = time.filter(|t| matches!(t, TimeValue::Point { .. } | TimeValue::Range { .. }));
                time.is_some_and(|t| !lone_day(t) && takes(t)) && !bare(n)
            })
    };
    named(at) || (article(at) && named(at + 1))
}

/// Whether a comparison head of `heads` stands right before the sum
/// and is read with it, so that no sum stands where nothing compares
/// it. A head outside the closed set of its language (Dutch
/// `minstens`, Spanish `como mucho`, a head of another language)
/// licenses nothing, and neither does a `within` range head. `second`
/// is where the last part starts.
///
/// A sign licenses the sum only where the sign rules read it as a
/// comparison: not the `>` of a quoted line or a markup tag, not an
/// arrow, a bare `=` or the `<` of a bracketed `<2 days and 3 days>`.
/// A word head stands on the line of the sum, spaced from it and
/// written in spaced words: `less than` on the line above, `less-than`
/// and `at-least` are read with no length, so they license none. Only
/// a negated head is read across a hyphen or a line break
/// (`no-more-than 5 days`), as [`negated_head_joins`] tells.
fn scoped_head(c: &Ctx<'_>, heads: HeadWords, second: usize) -> bool {
    let (from, to) = (c.lexeme(c.start).start as usize, c.lexeme(c.end - 1).end as usize);
    if crate::time::comparison_sign(c.text, from, to).is_some() {
        return true;
    }
    let (words, starts, found) = head_words_at(c);
    let (words, starts) = (&words[..found], &starts[..found]);
    let Some((taken, lengths_only)) = head_taken(words, heads) else { return false };
    let first = starts[starts.len() - taken];
    let joined = Ctx { start: first, end: c.start + 1, ..*c };
    let read = if matches!(words[words.len() - taken], "no" | "not") {
        negated_head_joins(c, &starts[starts.len() - taken..])
    } else {
        (first..c.start).all(|i| c.lexeme(i).is_alnum()) && crate::time::comparison::horizontal_gaps(&joined, first)
    };
    if !read {
        return false;
    }
    // `longer than` and `shorter than` compare a length and never a
    // moved day (`longer than 5 days ago` leaves the head unread).
    // Where the words after the sum move its last part (`longer than
    // 2 days and 3 days ago`), the parts stay apart: the head keeps
    // the first and the last moves, as without the sum.
    let moved = |n: &Node| n.end as usize > c.end && matches!(c.time_of(&n.value), Some(TimeValue::Point { .. }));
    !(lengths_only && c.chart.starting_at(second).any(|(_, n)| moved(n)))
}

/// Whether the words of a negated head, at the lexemes `starts`, join
/// each other and the sum as the query layer reads them: across spaces,
/// invisible separators and one glued hyphen between two words, and,
/// past the negation, across a line break. `no - less 2 days` and `no`
/// on the line above state no negated head, so they license no sum.
fn negated_head_joins(c: &Ctx<'_>, starts: &[usize]) -> bool {
    let head = Ctx { start: starts[0], end: c.start + 1, ..*c };
    let blank = |g: char| g.is_whitespace() || matches!(g, '\u{200b}' | '\u{2060}' | '\u{feff}');
    !head.has_paragraph_break()
        && starts.iter().enumerate().all(|(k, &at)| {
            let next = starts.get(k + 1).copied();
            let gap = &c.text[c.lexeme(at).end as usize..c.lexeme(next.unwrap_or(c.start)).start as usize];
            let mut dash = gap.chars();
            let dash = dash.next().filter(|_| dash.next().is_none());
            let hyphen = dash == Some('-')
                || next.is_some_and(|next| crate::time::negated_less(c.word(at), c.word(next)))
                    && dash.is_some_and(crate::engine::lexer::comparison_dash);
            (next.is_some() && hyphen)
                || gap.chars().all(|g| blank(g) && (k > 0 || !turbo_unicode::whitespace::is_line_break(g as u32)))
        })
}

/// Whether candidate `node` moves a day or opens a window by a
/// same-unit sum that only `longer than` or `shorter than` licensed.
/// Those heads compare a length alone, so the reading would leave the
/// head unread (`longer than 2 days and 3 days before christmas`).
/// Without it the head compares the summed length and the words after
/// it read on their own, as they do after one length.
pub(in crate::lang::en::time) fn moves_unread_sum(rules: &[Rule], node: &Node, c: &Ctx<'_>) -> bool {
    let than =
        c.before().is_some_and(|p| c.word(p) == "than" && p > 0 && matches!(c.word(p - 1), "longer" | "shorter"));
    if !than || c.time_of(&node.value).is_none_or(|t| matches!(t, TimeValue::Duration { .. })) {
        return false;
    }
    let nodes = &c.chart.nodes;
    let part = |id: Option<&u32>| id.and_then(|&id| duration_of(c, &nodes[id as usize].value));
    let mut stack: Vec<u32> =
        c.chart.starting_at(c.start).filter(|(_, n)| std::ptr::eq(*n, node)).map(|(id, _)| id).collect();
    while let Some(id) = stack.pop() {
        let (n, kids) = (&nodes[id as usize], c.chart.children(id));
        let sums = matches!(rules.get(usize::from(n.rule)).map(|r| r.name), Some("dur_sum" | "shift_sum"));
        if sums
            && n.start as usize == c.start
            && let (Some(a), Some(b)) = (part(kids.first()), part(kids.last()))
            && a.finest() == b.parts().first().map(|p| p.0)
        {
            return true;
        }
        stack.extend_from_slice(kids);
    }
    false
}

/// How many of the words before the sum a scoping head of `heads`
/// takes, when one ends there, and whether that head compares lengths
/// only.
fn head_taken(words: &[&str], heads: HeadWords) -> Option<(usize, bool)> {
    const SPANISH: &[&str] = &["al", "como", "de", "lo", "mas", "maximo", "menos", "minimo", "más", "por", "un"];
    match heads {
        HeadWords::English => {
            // `minstens 2 days and 3 days`: a head of another language.
            if crate::time::comparison::dutch_cue(words).is_some() {
                return None;
            }
            if let Some((taken, _)) = crate::time::comparison_cue(words) {
                let cue = &words[words.len() - taken..];
                // `min` is also the minute of the amount before it
                // (`10 min 2 hours and 3 hours`), so it licenses
                // nothing; `minimum` does.
                if !cue.iter().any(|w| SPANISH.contains(w)) && cue != ["min"] {
                    return Some((taken, false));
                }
            }
            // `comparison_cue` does not read `longer than` and
            // `shorter than`, but the query layer states them as
            // comparison heads, so they license the sum as `more
            // than` and `less than` do. Any other word before
            // `than` (`rather than`, `other than`, `better than`)
            // states no comparison and licenses nothing.
            matches!(words, [.., "longer" | "shorter", "than"]).then_some((2, true))
        }
        HeadWords::Spanish => {
            if let Some((taken, _)) = crate::time::comparison_cue(words) {
                let cue = &words[words.len() - taken..];
                if cue.iter().any(|w| SPANISH.contains(w)) {
                    return Some((taken, false));
                }
            }
            matches!(words, [.., "más" | "mas" | "menos", "de"]).then_some((2, false))
        }
        HeadWords::Dutch => matches!(words, [.., "meer" | "minder" | "langer" | "korter", "dan"]).then_some((2, false)),
    }
}

/// Up to three words right before the match, oldest first, with the
/// lexeme each starts at, as `compose::head_words` walks them. The
/// count says how many of each array the walk found.
fn head_words_at<'a>(c: &Ctx<'a>) -> ([&'a str; 3], [usize; 3], usize) {
    let (mut words, mut starts, mut n) = ([""; 3], [0; 3], 0);
    let mut i = c.start;
    while i > 0 && n < 3 {
        i -= 1;
        if c.lexeme(i).is_alnum() {
            let w = c.word(i);
            if w.chars().next().is_some_and(char::is_alphabetic) {
                words[n] = w;
                starts[n] = i;
                n += 1;
                continue;
            }
            break;
        }
        if i > 0
            && i + 1 < c.lexed.len()
            && c.lexeme(i).glued
            && c.lexeme(i + 1).glued
            && c.punct(i).is_some_and(crate::engine::lexer::comparison_dash)
            && crate::time::negated_less(c.word(i - 1), c.word(i + 1))
        {
            continue;
        }
        if !matches!(c.punct(i), Some('-' | '\u{200b}' | '\u{2060}' | '\u{feff}')) {
            break;
        }
    }
    words[..n].reverse();
    starts[..n].reverse();
    (words, starts, n)
}

/// Whether the two parts of a sum state their shared unit with the same
/// unit word, singular or plural (`2 days and 3 days`, `1 day and 3
/// days`), so the second part is more of the same stated length. A
/// different word for the unit keeps its own reading: `3 months and a
/// quarter` is the and-a-quarter fraction, not 6 months.
fn same_unit_word(c: &Ctx<'_>, second: usize, words: &Lexicon, unit: Dim) -> bool {
    let mut first = second;
    let mut joined = false;
    while first > c.start && (matches!(c.word(first - 1), "and" | "y" | "en") || c.is_punct(first - 1, ',')) {
        first -= 1;
        joined |= !c.is_punct(first, ',');
    }
    // Only a joining word adds the parts up. A comma or a space alone
    // lists lengths: `trips over 7 days, 10 days`, `under 5 days,
    // 3 days ago`.
    if first == c.start || !joined {
        return false;
    }
    if c.word(first - 1) == c.word(c.end - 1) {
        return true;
    }
    // The singular and the plural state one word (PLURAL apart), but
    // another word of the unit (a night for a day) does not.
    let stated = |w: &str| words.lookup(w).iter().filter(|e| e.dim == unit).map(|e| (e.value, e.flags & !PLURAL));
    stated(c.word(first - 1)).any(|value| stated(c.word(c.end - 1)).any(|other| other == value))
}
