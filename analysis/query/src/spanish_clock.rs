//! Spanish clocks in a query window: `a las 14 h`, `> las 3`, `<= las 15:00`,
//! `> las 15.00`, `> las15:00`, `> el 15:00`. The helpers find the sign
//! before a clock article, decide whether a clock after it opens a window
//! of its own, and say how far past the window the grammar must read to see
//! where the clause ends.

use crate::lang_model::signed_window_start;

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

fn is_clock_article(word: &str) -> bool {
    word.eq_ignore_ascii_case("la") || word.eq_ignore_ascii_case("las")
}

fn is_signed_article(word: &str) -> bool {
    is_clock_article(word) || word.eq_ignore_ascii_case("el") || word.eq_ignore_ascii_case("los")
}

pub(crate) fn clock_article_sign(text: &str, start: usize, end: usize) -> Option<usize> {
    if !is_clock_article(&text[start..end]) {
        return None;
    }
    let sign = signed_window_start(text, start);
    (sign < start).then_some(sign)
}

fn signed_article_prefix(text: &str) -> Option<(&str, &str)> {
    for prefix in ["las", "los", "la", "el"] {
        if text.len() > prefix.len()
            && text.is_char_boundary(prefix.len())
            && text[..prefix.len()].eq_ignore_ascii_case(prefix)
        {
            return Some(text.split_at(prefix.len()));
        }
    }
    None
}

fn signed_clock_article(text: &str, start: usize, end: usize) -> bool {
    let word = &text[start..end];
    let matched = is_signed_article(word)
        || signed_article_prefix(&text[start..]).is_some_and(|(art, rest)| clock_matches_article(art, rest));
    matched && signed_window_start(text, start) < start
}

fn clock_matches_article(article: &str, clock: &str) -> bool {
    (starts_colon_clock(clock) && is_signed_article(article))
        || (starts_dotted_clock(clock) && is_clock_article(article))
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

fn starts_colon_clock(text: &str) -> bool {
    let hour_len = text.bytes().take(2).take_while(u8::is_ascii_digit).count();
    hour_len > 0 && matches!(text.as_bytes().get(hour_len..), Some([b':', b'0'..=b'9', ..]))
}

fn starts_dotted_clock(text: &str) -> bool {
    let hour_len = text.bytes().take(2).take_while(u8::is_ascii_digit).count();
    hour_len > 0
        && matches!(
            text.as_bytes().get(hour_len..),
            Some([b'.', b'0'..=b'9', b'0'..=b'9', rest @ ..]) if !rest.first().is_some_and(u8::is_ascii_digit)
        )
}

/// Whether token `idx` opens a standalone signed Spanish clock window:
/// `> las 15:00`, `> las 15.00`, `> las15:00`, `> el 15:00`, `> los 15:00`.
pub(crate) fn is_standalone_signed_clock(text: &str, starts: &[u32], ends: &[u32], idx: usize) -> bool {
    let s = starts[idx] as usize;
    let tail = &text[s..];
    if let Some(prev) = idx.checked_sub(1)
        && text[ends[prev] as usize..s].trim().is_empty()
    {
        let art_start = starts[prev] as usize;
        let art = &text[art_start..ends[prev] as usize];
        let sign = signed_window_start(text, art_start);
        if sign < art_start && standalone_clock_sign(text, sign, s) && clock_matches_article(art, tail) {
            return true;
        }
    }
    if let Some((art, rest)) = signed_article_prefix(tail) {
        let sign = signed_window_start(text, s);
        if sign < s && standalone_clock_sign(text, sign, s) && clock_matches_article(art, rest) {
            return true;
        }
    }
    false
}

/// Include the first following word and intervening punctuation so the
/// grammar can tell a clause boundary from a noun following the hour.
pub(crate) fn spanish_signed_window_end(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> usize {
    if !(lo..hi).any(|i| signed_clock_article(text, starts[i] as usize, ends[i] as usize)) {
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
