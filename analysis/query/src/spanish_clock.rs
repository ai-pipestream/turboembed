//! Spanish clocks in a query window: `a las 14 h`, `> las 3`, `<= las 15:00`.
//! The helpers find the sign before a clock article, decide whether a
//! colon clock after it opens a window of its own, and say how far past
//! the window the grammar must read to see where the clause ends.

use crate::lang_model::signed_window_start;

/// A spaced hour unit after a number, as in `2 h y media` or `20 h`.
pub(crate) fn spaced_hour(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    if i == 0 {
        return false;
    }
    let token = |j: usize| &text[starts[j] as usize..ends[j] as usize];
    if !token(i).eq_ignore_ascii_case("h") {
        return false;
    }
    let prev = token(i - 1);
    let gap = &text[ends[i - 1] as usize..starts[i] as usize];
    !prev.is_empty()
        && prev.bytes().all(|b| b.is_ascii_digit())
        && !gap.is_empty()
        && gap.chars().all(|c| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32))
}

/// An abbreviated hour in a clock range, as in `entre las 9 h y las 14 h`.
pub(crate) fn range_hour(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let token = |j: usize| &text[starts[j] as usize..ends[j] as usize];
    let Some(digits) = token(i).strip_suffix(['h', 'H']) else { return false };
    let Some(hour) = i.checked_sub(usize::from(digits.is_empty())) else { return false };
    let digits = if hour == i { digits } else { token(hour) };
    hour >= 2
        && (1..=2).contains(&digits.len())
        && digits.bytes().all(|b| b.is_ascii_digit())
        && (token(hour - 1).eq_ignore_ascii_case("la") || token(hour - 1).eq_ignore_ascii_case("las"))
        && ["de", "desde", "entre", "hasta", "y"].iter().any(|w| token(hour - 2).eq_ignore_ascii_case(w))
        && (hour - 2..i).all(|j| {
            let gap = &text[ends[j] as usize..starts[j + 1] as usize];
            !gap.is_empty()
                && gap.chars().all(|c| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32))
        })
}

pub(crate) fn clock_article_sign(text: &str, start: usize, end: usize) -> Option<usize> {
    let word = &text[start..end];
    if !word.eq_ignore_ascii_case("la") && !word.eq_ignore_ascii_case("las") {
        return None;
    }
    let sign = signed_window_start(text, start);
    (sign < start).then_some(sign)
}

pub(crate) fn preceding_clock_sign(text: &str, starts: &[u32], ends: &[u32], i: usize) -> Option<usize> {
    let prev = i.checked_sub(1)?;
    if !text[ends[prev] as usize..starts[i] as usize].trim().is_empty() {
        return None;
    }
    clock_article_sign(text, starts[prev] as usize, ends[prev] as usize)
}

/// Only a complete operator on the clock's line can open a standalone window.
/// A bare `>` after a line break and indentation is a continuation-line quote.
pub(crate) fn standalone_clock_sign(text: &str, sign: usize, clock: usize) -> bool {
    let before = &text[..sign];
    let line_break = |c: char| turbo_unicode::whitespace::is_line_break(c as u32);
    if before.chars().next_back().is_some_and(|c| {
        matches!(
            c,
            '!' | '%'
                | '&'
                | '*'
                | '+'
                | '-'
                | '/'
                | '<'
                | '='
                | '>'
                | '?'
                | '^'
                | '|'
                | '~'
                | '\u{2264}'
                | '\u{2265}'
                | '\u{2a7d}'
                | '\u{2a7e}'
        )
    }) || text[sign..clock].contains(line_break)
    {
        return false;
    }
    if text[sign..clock].starts_with('>') && !text[sign..clock].starts_with(">=") {
        let horizontal_or_quote = |c: char| c == '>' || (c.is_whitespace() && !line_break(c));
        return !before.trim_end_matches(horizontal_or_quote).ends_with(line_break);
    }
    true
}

pub(crate) fn starts_colon_clock(text: &str) -> bool {
    let hour_len = text.bytes().take(2).take_while(u8::is_ascii_digit).count();
    hour_len > 0 && matches!(text.as_bytes().get(hour_len..), Some([b':', b'0'..=b'9', ..]))
}

/// Include the first following word and intervening punctuation so the
/// grammar can tell a clause boundary from a noun following the hour.
pub(crate) fn spanish_signed_window_end(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> usize {
    if !(lo..hi).any(|i| clock_article_sign(text, starts[i] as usize, ends[i] as usize).is_some()) {
        return ends[hi - 1] as usize;
    }
    let is_word = |i: usize, word: &str| {
        starts.get(i).is_some_and(|&start| text[start as usize..ends[i] as usize].eq_ignore_ascii_case(word))
    };
    // A two-word qualifier (`en punto`, `p. m.`) can start at the window
    // boundary.
    let two_words = (is_word(hi, "en") && is_word(hi + 1, "punto"))
        || ((is_word(hi, "p") || is_word(hi, "a")) && is_word(hi + 1, "m"));
    let extra = if two_words { 2 } else { 1 };
    starts.get(hi + extra).map_or(text.len(), |&start| start as usize)
}

/// The query tokenizer keeps the digits in `14h` with the letter.
pub(crate) fn joined_hour(token: &str) -> bool {
    matches!(token.as_bytes(), [b'0'..=b'9', b'h' | b'H'] | [b'0'..=b'9', b'0'..=b'9', b'h' | b'H'])
}

/// An hour unit as the query tokenizer gives it: `h`, `hora`, `horas`, or
/// the unit joined to its digits (`2h`, `2horas`).
pub(crate) fn hour_unit(token: &str) -> bool {
    let unit = token.trim_start_matches(|c: char| c.is_ascii_digit());
    ["h", "hora", "horas"].iter().any(|u| unit.eq_ignore_ascii_case(u))
}

/// The `media` of a half past said with an hour unit: `2 h y media`,
/// `2h y media`, `2 horas y media`. A `media` after a spelled or bare
/// number opens nothing by itself: `dos y media personas` counts people.
pub(crate) fn hour_unit_half(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let token = |k: usize| text.get(starts[k] as usize..ends[k] as usize).unwrap_or("");
    i >= 2 && folded_word_eq(token(i), "media") && token(i - 1).eq_ignore_ascii_case("y") && hour_unit(token(i - 2))
}

/// Exclusive token index through the noun of `de` / `de la` after an
/// hour-unit `y media`. `de la cirugía` has to reach the grammar or the
/// cut-off `de la` is read as a day part and the hours become a clock.
/// `hi` is the window's exclusive end. The result is at least `hi`.
pub(crate) fn hour_half_noun_end(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> usize {
    let n = starts.len();
    let token = |k: usize| text.get(starts[k] as usize..ends[k] as usize).unwrap_or("");
    let article = |k: usize| {
        let t = token(k);
        t.eq_ignore_ascii_case("el")
            || t.eq_ignore_ascii_case("la")
            || t.eq_ignore_ascii_case("los")
            || t.eq_ignore_ascii_case("las")
    };
    let Some(media) = (lo..hi).rev().find(|&k| folded_word_eq(token(k), "media")) else {
        return hi;
    };
    if media < lo + 2 || !token(media - 1).eq_ignore_ascii_case("y") || !hour_unit(token(media - 2)) {
        return hi;
    }
    let mut k = media + 1;
    if k >= n || !(token(k).eq_ignore_ascii_case("de") || token(k).eq_ignore_ascii_case("del")) {
        return hi;
    }
    k += 1;
    if k < n && article(k) {
        k += 1;
    }
    if k < n {
        k += 1;
    }
    hi.max(k)
}

/// `word` after the grammar's accent fold. Combining marks drop, so
/// `medi\u{0301}a` is `media`. ASCII takes the case-insensitive path.
pub(crate) fn folded_word_eq(token: &str, word: &str) -> bool {
    if token.eq_ignore_ascii_case(word) {
        return true;
    }
    if token.is_ascii() {
        return false;
    }
    let mut folded = String::new();
    for c in token.chars() {
        if ('\u{300}'..='\u{36f}').contains(&c) {
            if c == '\u{303}' && folded.ends_with('n') {
                folded.pop();
                folded.push('ñ');
            }
            continue;
        }
        folded.extend(c.to_lowercase().map(turbo_grammar::engine::fold));
    }
    folded == word
}

/// Open a window for `a la(s) N h` or `a la(s) Nh`. Only the grammar
/// can tell whether the hour counts from an event.
pub(crate) fn hour_abbreviation(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let token = |j: usize| &text[starts[j] as usize..ends[j] as usize];
    let hour = if joined_hour(token(i)) {
        i
    } else if i > 0 && token(i).eq_ignore_ascii_case("h") && token(i - 1).bytes().all(|b| b.is_ascii_digit()) {
        i - 1
    } else {
        return false;
    };
    if hour < 2 {
        return false;
    }
    let article = token(hour - 1);
    (article.eq_ignore_ascii_case("la") || article.eq_ignore_ascii_case("las"))
        && token(hour - 2).eq_ignore_ascii_case("a")
        && (hour - 2..i).all(|j| {
            let gap = &text[ends[j] as usize..starts[j + 1] as usize];
            !gap.is_empty()
                && gap.chars().all(|c| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32))
        })
}
