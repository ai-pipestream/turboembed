//! Spanish clocks in a query window: `a las 14 h`, `> las 3`, `<= las 15:00`,
//! `> las 15.00`, `> las15:00`, `> el 15:00`. The helpers find the sign
//! before a clock article, decide whether a clock after it opens a window
//! of its own, and say how far past the window the grammar must read to see
//! where the clause ends. They also decide whether `alrededor de` or
//! `cerca de` opens an approximate time.

use crate::lang_model::{is_es_number_word, signed_window_start, with_lowercase};

/// Each adjoining pair of tokens must share a line with only space between them.
pub(crate) fn horizontal_gaps(text: &str, starts: &[u32], ends: &[u32], mut gaps: std::ops::Range<usize>) -> bool {
    gaps.all(|j| {
        let gap = &text[ends[j] as usize..starts[j + 1] as usize];
        !gap.is_empty() && gap.chars().all(|c| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32))
    })
}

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
    !prev.is_empty() && prev.bytes().all(|b| b.is_ascii_digit()) && horizontal_gaps(text, starts, ends, i - 1..i)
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
        && horizontal_gaps(text, starts, ends, hour - 2..i)
}

fn is_clock_article(word: &str) -> bool {
    matches!(folded_article(word), Some("la" | "las"))
}

/// `la`, `las`, `el`, or `los`, including the forms the Spanish time lexer
/// folds: a combining mark is dropped and a precomposed accent becomes the
/// plain letter (`la` + U+0301 + `s` and `lás` are both `las`).
pub(crate) fn is_signed_article(word: &str) -> bool {
    folded_article(word).is_some()
}

fn folded_article(word: &str) -> Option<&'static str> {
    take_article(word, false).map(|(name, _)| name)
}

/// The article glued to a clock (`las15:00`, `la` + U+0301 + `s15.00`) and
/// the clock text after it.
fn glued_article(text: &str) -> Option<(&'static str, &str)> {
    take_article(text, true).map(|(name, at)| (name, &text[at..]))
}

fn take_article(text: &str, stop_at_digit: bool) -> Option<(&'static str, usize)> {
    let mut buf = [0u8; 3];
    let mut n = 0usize;
    for (i, c) in text.char_indices() {
        if stop_at_digit && c.is_ascii_digit() {
            return article_name(&buf[..n]).map(|name| (name, i));
        }
        match fold_article_byte(c) {
            Fold::Drop => {}
            Fold::Letter(b) => {
                if n == 3 {
                    return None;
                }
                buf[n] = b;
                n += 1;
            }
            Fold::Stop => return None,
        }
    }
    if stop_at_digit { None } else { article_name(&buf[..n]).map(|name| (name, text.len())) }
}

fn article_name(folded: &[u8]) -> Option<&'static str> {
    match folded {
        b"las" => Some("las"),
        b"los" => Some("los"),
        b"la" => Some("la"),
        b"el" => Some("el"),
        _ => None,
    }
}

enum Fold {
    Drop,
    Letter(u8),
    Stop,
}

/// One letter of an article, folded as the Spanish time lexer folds a word.
/// Combining accents in U+0300..U+036F drop out.
fn fold_article_byte(c: char) -> Fold {
    if ('\u{300}'..='\u{36f}').contains(&c) {
        return Fold::Drop;
    }
    let lower = if c.is_ascii() {
        if !c.is_ascii_alphabetic() {
            return Fold::Stop;
        }
        c.to_ascii_lowercase()
    } else {
        let mut lowered = c.to_lowercase();
        let Some(first) = lowered.next() else { return Fold::Stop };
        if lowered.next().is_some() {
            return Fold::Stop;
        }
        turbo_grammar::engine::fold(first)
    };
    if lower.is_ascii_lowercase() { Fold::Letter(lower as u8) } else { Fold::Stop }
}

pub(crate) fn clock_article_sign(text: &str, start: usize, end: usize) -> Option<usize> {
    if !is_clock_article(&text[start..end]) {
        return None;
    }
    let sign = signed_window_start(text, start);
    (sign < start).then_some(sign)
}

fn signed_clock_article(text: &str, start: usize, end: usize) -> bool {
    let word = &text[start..end];
    let matched = is_signed_article(word)
        || glued_article(&text[start..]).is_some_and(|(art, rest)| clock_matches_article(art, rest));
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
    if let Some((art, rest)) = glued_article(tail) {
        let sign = signed_window_start(text, s);
        if sign < s && standalone_clock_sign(text, sign, s) && clock_matches_article(art, rest) {
            return true;
        }
    }
    false
}

/// Whether token `i` lies in a whitespace chunk the document lexer skips
/// as a web address. The query tokenizer cuts such a chunk into several
/// tokens; the grammar never sees them.
fn token_in_address(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    i < starts.len() && turbo_grammar::engine::lexer::in_address(text, starts[i] as usize, ends[i] as usize)
}

/// The token after a bare `la` or `las` hour, so a query window can show
/// the grammar `2 personas` and `2, personas`. A colon clock (`2:00`) and
/// a dotted clock (`14.45`) are already explicit and stay put. When the
/// hour is the last token, a following `%` is still included. In a range
/// (`entre las 2 y las 3 personas`) the word after the last bound decides
/// every bound, so the window reads through to it. Show the grammar a
/// whole address chunk so it can skip it and see any actual noun beyond.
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
        && !token_in_address(text, starts, ends, hour + 1)
        && !token_in_address(text, starts, ends, hour + 3)
    {
        hour += 3;
    }
    let link = hour + 1;
    let mut noun = if token_in_address(text, starts, ends, link) {
        link
    } else {
        spelled_minute_follower(text, starts, ends, hour).unwrap_or(link)
    };
    while token_in_address(text, starts, ends, noun) {
        noun += 1;
    }
    if let Some(end) = zone_end(text, starts, ends, noun)
        && end >= ends[tok_hi - 1] as usize
    {
        return Some(end);
    }
    // A spelled percent is two tokens. The grammar needs both.
    if noun + 1 >= tok_hi && noun + 1 < ends.len() && is(noun, "por") {
        if is(noun + 1, "ciento") || is(noun + 1, "cien") {
            return Some(ends[noun + 1] as usize);
        }
        if is(noun + 1, "favor") {
            return Some(starts.get(noun + 2).map_or(text.len(), |&start| start as usize));
        }
    }
    // A `por la <part>` beyond the follower is one composite or two
    // singles: show the grammar the whole part so a join refused across
    // a skipped address chunk leaves the bare clock standing (#4041).
    if noun + 2 < ends.len()
        && is(noun, "por")
        && is(noun + 1, "la")
        && crate::spanish_clock::is_day_part(word(noun + 2))
    {
        return Some(ends[noun + 2] as usize);
    }
    if noun < tok_hi {
        return None;
    }
    if noun > link {
        return Some(ends.get(noun).map_or(text.len(), |&e| e as usize));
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

/// The token index just past the spelled minutes after the bare hour
/// at `hour`: `y` or `menos` plus one word (`y cuarto`, `menos diez`),
/// or a tens word plus `y` plus a unit for the long forms (`y treinta
/// y cinco`). The unsigned and signed windows both end a spelled
/// minute phrase here, so a percent or counted noun after the minutes
/// sits at the index this returns on either path.
pub(crate) fn spelled_minute_follower(text: &str, starts: &[u32], ends: &[u32], hour: usize) -> Option<usize> {
    let is = |i: usize, w: &str| {
        starts.get(i).is_some_and(|&start| text[start as usize..ends[i] as usize].eq_ignore_ascii_case(w))
    };
    let link = hour + 1;
    if link >= ends.len() || !(is(link, "menos") || is(link, "y")) {
        return None;
    }
    let long = link + 3 < ends.len()
        && ["treinta", "cuarenta", "cincuenta"].iter().any(|t| is(link + 1, t))
        && is(link + 2, "y");
    Some(link + if long { 4 } else { 2 })
}

/// A bare hour in digits (`2`, `14`) or words (`dos`, `doce`).
pub(crate) fn is_bare_hour_token(tok: &str) -> bool {
    if tok.bytes().all(|b| b.is_ascii_digit()) {
        return (1..=2).contains(&tok.len()) && tok.parse::<u16>().is_ok_and(|h| h <= 24);
    }
    ["una", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce"]
        .iter()
        .any(|hour| tok.eq_ignore_ascii_case(hour))
}

/// The zone can end inside a query token, as in `Pacífico:reunión`.
/// Use the grammar's word boundary and preserve the source byte offset.
fn zone_end(text: &str, starts: &[u32], ends: &[u32], i: usize) -> Option<usize> {
    use turbo_grammar::time::zone::{self, Region};
    let start = *starts.get(i)? as usize;
    if !text[start..ends[i] as usize].eq_ignore_ascii_case("zona") || token_in_address(text, starts, ends, i) {
        return None;
    }
    let from = ends[i.checked_sub(1)?] as usize;
    let zone = zone::at(text, from, Region::Unspecified)?;
    (!text[from..zone.end].chars().any(|c| turbo_unicode::whitespace::is_line_break(c as u32))).then_some(zone.end)
}

/// Include the first following word and intervening punctuation so the
/// grammar can tell a clause boundary from a noun following the hour.
/// `None` without a sign in `window` (`≤`, `≥`, `⩽` and `⩾` sign as `<`
/// and `>` do) or a signed clock article in `lo..hi`.
pub(crate) fn signed_window_end(
    text: &str,
    window: &str,
    starts: &[u32],
    ends: &[u32],
    lo: usize,
    hi: usize,
) -> Option<usize> {
    if !window.contains(['<', '>', '\u{2264}', '\u{2265}', '\u{2a7d}', '\u{2a7e}']) {
        return None;
    }
    let article = (lo..hi).find(|&i| signed_clock_article(text, starts[i] as usize, ends[i] as usize))?;
    // The window can end inside a long spelled minute phrase, after
    // its tens word. Move the boundary to the end of the whole phrase
    // first, so the checks below see what follows the minutes and the
    // grammar reads the full minute when nothing follows it.
    let hour = article + 1;
    let hi = if hour < ends.len() && is_bare_hour_token(&text[starts[hour] as usize..ends[hour] as usize]) {
        spelled_minute_follower(text, starts, ends, hour).map_or(hi, |noun| hi.max(noun))
    } else {
        hi
    };
    let is_word = |i: usize, word: &str| {
        starts.get(i).is_some_and(|&start| text[start as usize..ends[i] as usize].eq_ignore_ascii_case(word))
    };
    // A `por favor` tail ends the clause only when nothing follows it, so
    // show the grammar the word after `favor` as well.
    for k in [hi.saturating_sub(1), hi] {
        if is_word(k, "por") && is_word(k + 1, "favor") {
            return Some(starts.get(k + 3).map_or(text.len(), |&start| start as usize));
        }
    }
    // A two-word qualifier (`en punto`, `p. m.`) or a spelled percent
    // (`por ciento`, `por cien`) can start at the window boundary.
    let two_words = (is_word(hi, "en") && is_word(hi + 1, "punto"))
        || ((is_word(hi, "p") || is_word(hi, "a")) && is_word(hi + 1, "m"))
        || (is_word(hi, "por") && (is_word(hi + 1, "ciento") || is_word(hi + 1, "cien")));
    if let Some(end) = zone_end(text, starts, ends, hi) {
        return Some(end);
    }
    let extra = if two_words { 2 } else { 1 };
    Some(starts.get(hi + extra).map_or(text.len(), |&start| start as usize))
}

/// The query tokenizer keeps the digits in `14h` with the letter.
pub(crate) fn joined_hour(token: &str) -> bool {
    matches!(token.as_bytes(), [b'0'..=b'9', b'h' | b'H'] | [b'0'..=b'9', b'0'..=b'9', b'h' | b'H'])
}

/// An hour unit as the query tokenizer gives it: `h`, an hour word or
/// abbreviation of the Spanish grammar (`hora`, `hr`, `hrs`, `hs`, `hras`),
/// or the unit joined to its digits (`2h`, `2horas`, `2hrs`, `2hs`).
pub(crate) fn hour_unit(token: &str) -> bool {
    let unit = token.trim_start_matches(|c: char| c.is_ascii_digit());
    ["h", "hora", "horas", "hr", "hrs", "hs", "hra", "hras"].iter().any(|u| unit.eq_ignore_ascii_case(u))
}

/// An hour unit glued to its count in one query token: `15hs`, `2horas`.
pub(crate) fn glued_hour_unit(token: &str) -> bool {
    token.starts_with(|c: char| c.is_ascii_digit()) && hour_unit(token)
}

/// An hour and its minutes in one query token, the way the query
/// tokenizer keeps `15h30` and `9h05`: one or two hour digits, `h`,
/// exactly two minute digits, the hour at most 23 and the minutes at
/// most 59, as the grammar's glued clock reads them. Opens the window
/// the way `dotted_hour` does for `15.30`.
pub(crate) fn glued_hm_hour(token: &str) -> bool {
    let Some((h, m)) = token.split_once(['h', 'H']) else { return false };
    if h.is_empty() || h.len() > 2 || m.len() != 2 || !h.bytes().chain(m.bytes()).all(|b| b.is_ascii_digit()) {
        return false;
    }
    let (h, m): (i64, i64) = match (h.parse(), m.parse()) {
        (Ok(h), Ok(m)) => (h, m),
        _ => return false,
    };
    h <= 23 && m <= 59
}

/// The `media` of a half past said with an hour unit: `2 h y media`,
/// `2h y media`, `2 horas y media`. A `media` after a spelled or bare
/// number opens nothing by itself: `dos y media personas` counts people.
pub(crate) fn hour_unit_half(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let token = |k: usize| text.get(starts[k] as usize..ends[k] as usize).unwrap_or("");
    i >= 2 && folded_word_eq(token(i), "media") && token(i - 1).eq_ignore_ascii_case("y") && hour_unit(token(i - 2))
}

/// The `media` of a half past said without an hour unit: `a las 9 y media`,
/// `nueve y media de la noche`. After `la` or `las` the hour is a clock
/// whatever word follows (`a las tres y media puedes llamar`). With no
/// article the number can count what follows: ordinary prose after it
/// opens nothing (`dos y media personas`), and a `de` has to lead on to a
/// date or a part of the day (`de la tarde`, not `de azúcar`). A `%`
/// after it makes a share of something. Whether an hour stands before
/// `y` is the grammar's to say.
pub(crate) fn clock_half(text: &str, starts: &[u32], ends: &[u32], i: usize, sole_english: bool) -> bool {
    use crate::lang_model::{is_es_time_trigger, is_time_ctx};
    let token = |k: usize| text.get(starts[k] as usize..ends[k] as usize).unwrap_or("");
    if i == 0 || !folded_word_eq(token(i), "media") || !token(i - 1).eq_ignore_ascii_case("y") {
        return false;
    }
    let after = text[ends[i] as usize..]
        .trim_start_matches(|c: char| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32));
    if after.starts_with('%') {
        return false;
    }
    let next = i + 1;
    // The clause ends here, at a line break or a mark: nothing is left
    // for the number to count.
    if next >= starts.len() || !after.starts_with(token(next)) {
        return true;
    }
    if i >= 3 && is_clock_article(token(i - 3)) {
        return true;
    }
    if token(next).eq_ignore_ascii_case("de") || token(next).eq_ignore_ascii_case("del") {
        let noun = next + 1 + usize::from(next + 1 < starts.len() && is_signed_article(token(next + 1)));
        return noun < starts.len()
            && (token(noun).bytes().any(|b| b.is_ascii_digit()) || is_es_time_trigger(token(noun), sole_english));
    }
    is_es_time_trigger(token(next), sole_english)
        || is_time_ctx(text, starts[next] as usize, ends[next] as usize, false)
        || crate::clock_window::is_clock_qualifier_ctx(text, starts, ends, next, true)
        || zone_end(text, starts, ends, next).is_some()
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
        && horizontal_gaps(text, starts, ends, hour - 2..i)
}

/// Whether `alrededor de` or `cerca de` at `i` opens an approximate time.
/// The grammar reads the cue onto a bare clock, so three shapes keep the
/// reading they have without it: a count (`cerca de las dos semanas`,
/// `cerca de las 15 horas`), a choice of hours (`alrededor de las 3 o 4 de
/// la tarde`) and the bound after a clock (`entre las 2 y alrededor de las
/// 4`). The last two would give a query two filters with no time in common.
pub(crate) fn approximate_cue(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let n = starts.len();
    let token = |j: usize| &text[starts[j] as usize..ends[j] as usize];
    let word = |j: usize, w: &str| j < n && token(j).eq_ignore_ascii_case(w);
    let any = |j: usize, words: &[&str]| words.iter().any(|w| word(j, w));
    let number = |j: usize| {
        j < n && (token(j).bytes().any(|b| b.is_ascii_digit()) || with_lowercase(token(j), is_es_number_word))
    };
    if !(any(i, &["alrededor", "cerca"]) && any(i + 1, &["de", "del"])) {
        return false;
    }
    let amount = if any(i + 2, &["el", "la", "las", "los", "unos", "unas"]) { i + 3 } else { i + 2 };
    let count = number(amount) && amount + 1 < n && COUNT_UNITS.iter().any(|u| folded_word_eq(token(amount + 1), u));
    let choice = any(i + 2, &["la", "las"])
        && number(i + 3)
        && word(i + 4, "o")
        && (number(i + 5) || any(i + 5, &["la", "las"]));
    // The clock before the connector ends in its hour, a meridiem or a
    // part of the day (`2 de la tarde`).
    let clock_end = |j: usize| {
        number(j)
            || any(j, &["am", "pm", "media", "cuarto", "punto"])
            || (word(j, "m") && j >= 1 && any(j - 1, &["a", "p"]))
            || (j >= 2 && word(j - 1, "la") && word(j - 2, "de") && is_day_part(token(j)))
    };
    let second_bound = i >= 2 && any(i - 1, &["y", "a", "o"]) && clock_end(i - 2);
    !count && !choice && !second_bound
}

pub(crate) fn is_day_part(token: &str) -> bool {
    ["mañana", "tarde", "noche", "madrugada"].iter().any(|part| folded_word_eq(token, part))
}

/// Units that count a number of periods, as the grammar reads them after
/// a number: `las 15 horas` and `las 15 h` are each a count of hours.
#[rustfmt::skip]
const COUNT_UNITS: &[&str] = &[
    "segundo", "segundos", "seg", "segs", "minuto", "minutos", "min", "mins", "hora", "horas", "h", "hr", "hrs",
    "hs", "hra", "hras", "dia", "dias", "noche", "noches", "finde", "findes", "semana", "semanas", "quincena",
    "quincenas", "mes", "meses", "trimestre", "trimestres", "semestre", "semestres", "año", "años", "anos",
    "decada", "decadas", "decenio", "decenios",
];
