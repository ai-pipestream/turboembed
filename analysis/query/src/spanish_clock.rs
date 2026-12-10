//! Spanish clocks in a query window: `a las 14 h`, `> las 3`, `<= las 15:00`.
//! The helpers find the sign before a clock article, decide whether a
//! colon clock after it opens a window of its own, and say how far past
//! the window the grammar must read to see where the clause ends.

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

/// The token after a bare `la` or `las` hour, so a query window can show
/// the grammar `2 personas` and `2, personas`. A colon clock (`2:00`) and
/// a dotted clock (`14.45`) are already explicit and stay put. When the
/// hour is the last token, a following `%` is still included. In a range
/// (`entre las 2 y las 3 personas`) the word after the last bound decides
/// every bound, so the window reads through to it.
pub(crate) fn bare_hour_follower_end(text: &str, starts: &[u32], ends: &[u32], tok_hi: usize) -> Option<usize> {
    let word = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let is = |i: usize, w: &str| word(i).eq_ignore_ascii_case(w);
    // A window can stop on the hour or inside `dos menos diez` or
    // `dos y treinta y cinco`. Include the word after the minutes.
    let first = (tok_hi.saturating_sub(5)..tok_hi)
        .rev()
        .find(|&h| h > 0 && (is(h - 1, "la") || is(h - 1, "las")) && is_bare_hour_token(word(h)))?;
    let mut hour = first;
    while hour + 3 < ends.len()
        && (is(hour + 1, "y") || is(hour + 1, "a") || is(hour + 1, "hasta"))
        && (is(hour + 2, "la") || is(hour + 2, "las"))
        && is_bare_hour_token(word(hour + 3))
    {
        hour += 3;
    }
    let link = hour + 1;
    if link < ends.len() && (is(link, "menos") || is(link, "y")) {
        let long = link + 3 < ends.len()
            && ["treinta", "cuarenta", "cincuenta"].iter().any(|t| is(link + 1, t))
            && is(link + 2, "y");
        let noun = link + if long { 4 } else { 2 };
        return (noun >= tok_hi).then(|| ends.get(noun).map_or(text.len(), |&e| e as usize));
    }
    if link < tok_hi {
        return None;
    }
    if let Some(end) = ends.get(link) {
        return Some(*end as usize);
    }
    let rest = &text[ends[hour] as usize..];
    let trimmed = rest.trim_start();
    if trimmed.starts_with('%') {
        return Some(text.len() - trimmed.len() + 1);
    }
    (hour > first).then_some(ends[hour] as usize)
}

/// A bare hour in digits (`2`, `14`) or words (`dos`, `doce`).
fn is_bare_hour_token(tok: &str) -> bool {
    if tok.bytes().all(|b| b.is_ascii_digit()) {
        return (1..=2).contains(&tok.len()) && tok.parse::<u16>().is_ok_and(|h| h <= 23);
    }
    ["una", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce"]
        .iter()
        .any(|hour| tok.eq_ignore_ascii_case(hour))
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
