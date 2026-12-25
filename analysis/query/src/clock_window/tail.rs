//! Extending a window's edges through the clock words they stopped in. A
//! window cut by its reach in the middle of a clock takes the clock's own
//! words when the tail or head they reach carries the qualifier that makes
//! it one clock, so the grammar sees the clock whole.

use super::{hour_before, is_clock_qualifier_ctx, token_at, token_has_digit, token_is, token_is_spelled_hour};
use crate::lang_model::with_lowercase;

/// Cross both the conjunction and the signed article in a pair of
/// Spanish clock bounds, as in `lunes > las 3 en punto y < las 5`.
pub(crate) fn joined_bound(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let conjunction = |i| token_is(text, starts, ends, i, "y") || token_is(text, starts, ends, i, "o");
    let signed_article = |i: usize| {
        i < starts.len()
            && crate::spanish_clock::clock_article_sign(text, starts[i] as usize, ends[i] as usize).is_some()
    };
    (conjunction(k) && signed_article(k + 1)) || (k > 0 && conjunction(k - 1) && signed_article(k))
}

/// Extends a window that stopped at its right reach through the tail of a
/// clock whose hour is inside it, but only when the tail carries a
/// meridiem or `en punto`: the grammar then sees the qualifier that sets
/// the hour instead of the bare hour before it. A tail without one
/// (`y media` alone past the reach) keeps the window as it was.
pub(crate) fn extend_clock_tail(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    lo: usize,
    hi: usize,
    spanish: bool,
) -> usize {
    if !(lo..hi).any(|j| token_has_digit(text, starts, ends, j) || token_is_spelled_hour(text, starts, ends, j)) {
        return hi;
    }
    // A named date can use the entire window through `a las`. Let the
    // grammar see the clock too, including colon-separated minutes.
    let mut hi = hi;
    if spanish
        && hi >= 2
        && hi < starts.len()
        && token_is(text, starts, ends, hi - 2, "a")
        && crate::spanish_clock::is_signed_article(token_at(text, starts, ends, hi - 1))
        && crate::spanish_clock::is_bare_hour_token(token_at(text, starts, ends, hi))
        && crate::spanish_clock::horizontal_gaps(text, starts, ends, hi - 2..hi)
        && !turbo_grammar::engine::lexer::in_address(text, starts[hi] as usize, ends[hi] as usize)
    {
        hi += 1;
        while hi < starts.len()
            && &text[ends[hi - 1] as usize..starts[hi] as usize] == ":"
            && token_at(text, starts, ends, hi).bytes().all(|b| b.is_ascii_digit())
        {
            hi += 1;
        }
    }
    let mut new_hi = hi;
    for _ in 0..6 {
        if new_hi >= starts.len()
            || turbo_grammar::engine::lexer::in_address(text, starts[new_hi] as usize, ends[new_hi] as usize)
        {
            break;
        }
        let tail = with_lowercase(token_at(text, starts, ends, new_hi), |l| {
            matches!(l, "cuarto" | "en" | "media" | "menos" | "y")
        }) || is_clock_qualifier_ctx(text, starts, ends, new_hi, spanish)
            || (token_is(text, starts, ends, new_hi, "a")
                && new_hi + 1 < starts.len()
                && token_is(text, starts, ends, new_hi + 1, "m")
                && hour_before(text, starts, ends, new_hi));
        if !tail {
            break;
        }
        new_hi += 1;
    }
    if (hi..new_hi).any(|j| is_clock_qualifier_ctx(text, starts, ends, j, spanish)) { new_hi } else { hi }
}

/// Extends a Spanish window that stopped at its left reach in the middle
/// of a clock (`en punto de la tarde` without its hour) back through the
/// clock's own words to its hour and article, and through a second clock
/// joined by `y` to `entre` (`entre las 3 en punto y las 5 ...`).
pub(crate) fn extend_clock_head(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let head_ok = token_has_digit(text, starts, ends, lo)
        || token_is(text, starts, ends, lo, "en")
        || token_is(text, starts, ends, lo, "punto");
    if lo == 0 || !head_ok {
        return lo;
    }
    let mut new_lo = lo;
    for _ in 0..8 {
        if new_lo == 0 {
            break;
        }
        let k = new_lo - 1;
        if turbo_grammar::engine::lexer::in_address(text, starts[k] as usize, ends[k] as usize) {
            break;
        }
        let chain = token_has_digit(text, starts, ends, k)
            || with_lowercase(token_at(text, starts, ends, k), |l| {
                matches!(l, "a" | "cuarto" | "en" | "la" | "las" | "media" | "menos" | "punto" | "y")
            })
            || is_clock_qualifier_ctx(text, starts, ends, k, true);
        if !chain {
            break;
        }
        new_lo -= 1;
    }
    if new_lo > 0
        && !turbo_grammar::engine::lexer::in_address(text, starts[new_lo - 1] as usize, ends[new_lo - 1] as usize)
        && token_is(text, starts, ends, new_lo - 1, "entre")
        && (token_has_digit(text, starts, ends, new_lo)
            || token_is(text, starts, ends, new_lo, "la")
            || token_is(text, starts, ends, new_lo, "las"))
    {
        new_lo -= 1;
    }
    let mut span = new_lo..(lo + 2).min(starts.len());
    let anchored = span.clone().any(|j| token_has_digit(text, starts, ends, j))
        && span.any(|j| token_is(text, starts, ends, j, "punto"));
    if new_lo < lo && anchored { new_lo } else { lo }
}

/// Whether the tokens at `o` and `o + 1` are a glued day and month in
/// figures (`15/06`, `15-06`): two short digit runs with the separator
/// between them, day first, the other way round only when the second
/// cannot be a month (`06/15`), as the grammar reads them. One day for
/// the window reach.
pub(crate) fn slash_day_at(text: &str, starts: &[u32], ends: &[u32], o: usize) -> bool {
    let number = |k: usize| {
        let w = &text[starts[k] as usize..ends[k] as usize];
        if w.len() <= 2 && w.bytes().all(|b| b.is_ascii_digit()) { w.parse::<u32>().ok() } else { None }
    };
    o + 1 < starts.len()
        && matches!(&text[ends[o] as usize..starts[o + 1] as usize], "/" | "-")
        && matches!(
            (number(o), number(o + 1)),
            (Some(d), Some(m))
                if (1..=31).contains(&d) && (1..=12).contains(&m)
                    || (1..=12).contains(&d) && (1..=31).contains(&m)
        )
}

/// Whether a day, a month and a year in figures start at token `o`
/// (`15/6/26`), which the tokenizer cuts at its separators: three short
/// digit runs, the year's two or four figures, day first with the same
/// fallback as a day and month. One day for the window reach.
pub(crate) fn dmy_day_at(text: &str, starts: &[u32], ends: &[u32], o: usize, hi: usize) -> bool {
    let number = |k: usize, most: usize| {
        let w = &text[starts[k] as usize..ends[k] as usize];
        if w.len() <= most && w.bytes().all(|b| b.is_ascii_digit()) { w.parse::<u32>().ok() } else { None }
    };
    let gap = |k: usize| &text[ends[k] as usize..starts[k + 1] as usize];
    o + 2 < hi.min(starts.len())
        && matches!(gap(o), "/" | "-")
        && matches!(gap(o + 1), "/" | "-")
        && matches!((number(o, 2), number(o + 1, 2)), (Some(d), Some(m))
            if (1..=31).contains(&d) && (1..=12).contains(&m)
                || (1..=12).contains(&d) && (1..=31).contains(&m))
        && matches!(ends[o + 2] - starts[o + 2], 2 | 4)
        && text[starts[o + 2] as usize..ends[o + 2] as usize].bytes().all(|b| b.is_ascii_digit())
}

/// Last token of the day a Spanish range opens with at `lo`: a plain day
/// stays on itself, while day 31 spelled out (`treinta y uno`), an ISO
/// date (`2026-06-15`) and a day with a short year (`15/6/26`) run to
/// their third token, and a day and month (`15/06`) runs to its second.
pub(crate) fn day_range_last(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let spelled_31 = lo + 2 < starts.len()
        && ["treinta", "y", "uno"].iter().enumerate().all(|(j, w)| token_is(text, starts, ends, lo + j, w));
    if spelled_31
        || super::anchor::iso_date_at(text, starts, ends, lo, starts.len())
        || dmy_day_at(text, starts, ends, lo, starts.len())
    {
        lo + 2
    } else if slash_day_at(text, starts, ends, lo) {
        lo + 1
    } else {
        lo
    }
}

/// Whether token `i` is a figure of a glued slash date (`15/06`): the
/// date opens a Spanish window of its own, so a range of two dates
/// (`del 15/06 al 20/07`) reads whole. A hyphen keeps its old triggers:
/// day pairs (`1-3`) and counts open nothing new. A fraction of a
/// length (`2 1/4 days`, `1/2 days`) is no date and opens nothing.
pub(crate) fn slash_day_trigger(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let slash_pair =
        |o: usize| slash_day_at(text, starts, ends, o) && &text[ends[o] as usize..starts[o + 1] as usize] == "/";
    let o = if slash_pair(i) {
        i
    } else if i > 0 && slash_pair(i - 1) {
        i - 1
    } else {
        return false;
    };
    if o > 0 {
        let before = &text[starts[o - 1] as usize..ends[o - 1] as usize];
        if !before.is_empty() && before.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
    }
    if o + 2 < starts.len() {
        let after = &text[starts[o + 2] as usize..ends[o + 2] as usize];
        if crate::lang_model::with_lowercase(after, |w| {
            crate::extract::is_unit(w) || matches!(w, "business" | "working")
        }) {
            return false;
        }
    }
    true
}

/// A price sign inside a window hides a date or clock from its cue
/// (`before $2.1.2026` leaves only `2026`). Start a window on the
/// numeric token just as at the beginning of a query. The comparison
/// reader can then apply the cue to the complete date or clock.
///
/// A dotted date is one query token. The grammar sees its year as a
/// separate numeral and can turn `2.1.2026 ½ hour ago` into a move of
/// 2026.5 hours. Cut before the fraction so each gets its own reading.
pub(super) fn date_boundary(text: &str, starts: &[u32], ends: &[u32], k: usize, hi: usize) -> bool {
    let token = |i| token_at(text, starts, ends, i);
    let start = starts[k] as usize;
    if token(k).as_bytes().first().is_some_and(u8::is_ascii_digit)
        && text[..start].ends_with(crate::extract::is_price_sign)
        && !crate::extract::is_currency_adjacent(text, start, ends[k] as usize)
    {
        return true;
    }
    let date = token(k - 1);
    let Some((day_month, year)) = date.rsplit_once('.') else { return false };
    let Some((day, month)) = day_month.split_once('.') else { return false };
    let digits = |w: &str| !w.is_empty() && w.bytes().all(|b| b.is_ascii_digit());
    if !matches!(year.len(), 2 | 4) || !digits(year) || ![day, month].iter().all(|w| w.len() <= 2 && digits(w)) {
        return false;
    }
    crate::extract::include_fraction(text, start, token(k)) < start
        || k + 2 < hi
            && digits(token(k))
            && &text[ends[k] as usize..starts[k + 1] as usize] == "/"
            && digits(token(k + 1))
            && with_lowercase(token(k + 2), crate::extract::is_unit)
}

/// Whether token `k` is a dotted day and month in one token (`15.06`).
fn dotted_day_at(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let w = &text[starts[k] as usize..ends[k] as usize];
    w.bytes().filter(|&b| b == b'.').count() == 1
        && w.split('.').all(|run| !run.is_empty() && run.len() <= 2 && run.bytes().all(|b| b.is_ascii_digit()))
}

/// The start of the word before a window that opens on a date in
/// figures, so the grammar sees what stands before the figures (`ratio`
/// in `ratio 16/9 al 31 de julio`, which is no range), or on a day the
/// month before it cannot hold (`April` in `April 31 May 2`). A negation
/// stays out: the filter flips the negated bound itself. Anything else
/// leaves the window as it was.
pub(crate) fn include_word_before_day_range(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let start = starts[lo] as usize;
    let figure = slash_day_at(text, starts, ends, lo) || dotted_day_at(text, starts, ends, lo);
    let after_de = lo + 1 < starts.len()
        && (token_is(text, starts, ends, lo, "de") || token_is(text, starts, ends, lo, "del"))
        && dotted_day_at(text, starts, ends, lo + 1);
    let other_month = || {
        with_lowercase(token_at(text, starts, ends, lo - 1), |month| {
            turbo_grammar::lang::impossible_month_day(month, token_at(text, starts, ends, lo))
        })
    };
    if lo == 0
        || !(figure || after_de || other_month())
        || turbo_grammar::engine::lexer::in_address(text, starts[lo - 1] as usize, ends[lo - 1] as usize)
    {
        return start;
    }
    let before = &text[starts[lo - 1] as usize..ends[lo - 1] as usize];
    if before.eq_ignore_ascii_case("no") || before.eq_ignore_ascii_case("not") {
        return start;
    }
    if before.bytes().any(|b| b.is_ascii_alphabetic()) { starts[lo - 1] as usize } else { start }
}

/// Words that head a length and build no move on an anchor day, or
/// bound it as a comparison: mirroring the grammar's standalone and
/// head words (`move_anchor.rs`), they are never the free word a window
/// may pull in before a length.
const LENGTH_HEAD_WORDS: &[&str] = &[
    "every", "each", "cada", "elke", "iedere", "within", "binnen", "max", "maximum", "min", "om", "next", "last",
    "past", "than", "dan", "more", "less", "fewer", "lower", "higher", "greater", "under", "below", "over", "above",
    "least", "most", "mas", "menos", "minimo", "maximo", "meer", "minder", "langer", "korter", "at", "to", "no", "not",
];

/// Amount words of the duration rules (`move_anchor.rs`): a length
/// under one is bare, so the word before a window that opens on a
/// length is never one of them.
const AMOUNT_WORDS: &[&str] = &[
    "a", "an", "few", "some", "several", "couple", "unos", "unas", "algunos", "algunas", "varios", "varias", "par",
    "paar", "wat", "enige", "enkele", "meerdere", "aantal",
];

/// Whether a window opens on a length whose amount is spelled out:
/// amount words up to a unit, as in `two and a half hours`, `an hour`,
/// `a couple of hours`, `unas horas` or `medio día`. The first word is
/// an amount or a fraction, and the words between it and the unit are
/// amounts or the links of one.
fn opens_on_spelled_length(text: &str, starts: &[u32], ends: &[u32], tok_lo: usize, tok_hi: usize) -> bool {
    let word = |k: usize, test: &dyn Fn(&str) -> bool| with_lowercase(token_at(text, starts, ends, k), test);
    let amount = |w: &str| {
        crate::extract::is_number_word(w)
            || AMOUNT_WORDS.contains(&w)
            || matches!(w, "half" | "halve" | "medio" | "media")
    };
    if !word(tok_lo, &amount) {
        return false;
    }
    let unit =
        (tok_lo + 1..tok_hi).find(|&k| !word(k, &|w| amount(w) || matches!(w, "and" | "of" | "y" | "de" | "en")));
    unit.is_some_and(|k| word(k, &crate::extract::is_unit))
}

/// The start of a comparison head that the window's reach cut off
/// before a spelled length, in a window that holds a move word: `up`
/// in `up to a couple of hours after today to Friday`, `a` in `a
/// maximum of a couple of hours before tomorrow`, `por` in `por lo
/// menos dos y media horas después de hoy`. The grammar keeps the range
/// after a move's anchor day under a head and bounds a move by one
/// (#4558), so it must see the whole head: with a part of it the move
/// reads bare and the head is left in the free text. The length starts
/// the window or follows the words of the head that the reach kept. The
/// head is taken as the tokens before the length, as the window of the
/// same length in figures takes them: what a line break or a hyphen
/// inside it means is the grammar's to read (`up\nto a couple of hours`
/// reads as `up\nto 2 hours` does). A head that starts inside the
/// window is not cut, so no window is ever shortened.
fn cut_head_start(text: &str, starts: &[u32], ends: &[u32], tok_lo: usize, tok_hi: usize) -> Option<usize> {
    let moves = |w: &str| matches!(w, "after" | "before" | "despues" | "después" | "antes" | "na" | "voor");
    if !(tok_lo + 1..tok_hi).any(|k| with_lowercase(token_at(text, starts, ends, k), moves)) {
        return None;
    }
    let amount = (tok_lo..tok_hi.min(tok_lo + 3)).find(|&k| opens_on_spelled_length(text, starts, ends, k, tok_hi))?;
    let before: Vec<String> =
        (amount.saturating_sub(3)..amount).map(|k| token_at(text, starts, ends, k).to_lowercase()).collect();
    let words: Vec<&str> = before.iter().map(String::as_str).collect();
    let head = amount - turbo_grammar::time::comparison_cue(&words)?.0;
    (head < tok_lo).then(|| starts[head] as usize)
}

/// The start of the word before a window that opens on a length holding
/// a range word, so the grammar sees the word the document grammar
/// gives way under (`open` in `open 24 hours from tomorrow to Sunday`,
/// #4867). The window must open on the length itself, a figure, a
/// glued figure and unit (`40h`) or a spelled amount (`two hours`, `a
/// few hours`), and hold a range opener (`from`, `a partir de`,
/// `desde`, `vanaf`): `after` opens no range, so a window holding only
/// it keeps the #4558 split. The word before must be plain. An amount
/// word (`unas`) or a head (`every`, `max`) stays out, so neither is
/// swallowed into the window.
pub(crate) fn include_word_before_length(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    tok_lo: usize,
    tok_hi: usize,
    byte_lo: usize,
) -> usize {
    let start = starts[tok_lo] as usize;
    if byte_lo != start || tok_lo == 0 || tok_hi <= tok_lo + 1 {
        return byte_lo;
    }
    if let Some(head) = cut_head_start(text, starts, ends, tok_lo, tok_hi) {
        return head;
    }
    let first = token_at(text, starts, ends, tok_lo);
    let digit_led = first.bytes().next().is_some_and(|b| b.is_ascii_digit());
    let glued = digit_led
        && first.bytes().last().is_some_and(|b| matches!(b, b'h' | b'H' | b'd' | b'D' | b'w' | b'W' | b'y' | b'Y'));
    let figure =
        digit_led && (glued || with_lowercase(token_at(text, starts, ends, tok_lo + 1), crate::extract::is_unit));
    if !figure && !opens_on_spelled_length(text, starts, ends, tok_lo, tok_hi) {
        return byte_lo;
    }
    let opens_range = (tok_lo + 1..tok_hi).any(|k| {
        with_lowercase(token_at(text, starts, ends, k), |w| matches!(w, "from" | "partir" | "desde" | "vanaf"))
    });
    let prev = tok_lo - 1;
    if !opens_range
        || turbo_grammar::engine::lexer::in_address(text, starts[prev] as usize, ends[prev] as usize)
        || !text[ends[prev] as usize..start].chars().all(char::is_whitespace)
    {
        return byte_lo;
    }
    let word = token_at(text, starts, ends, prev).trim_end_matches(['.', ',']);
    if !word.bytes().any(|b| b.is_ascii_alphabetic())
        || with_lowercase(word, |w| LENGTH_HEAD_WORDS.contains(&w) || AMOUNT_WORDS.contains(&w))
    {
        return byte_lo;
    }
    starts[prev] as usize
}

/// Finishes the head of a window that walked its four-token reach back
/// from its trigger `i`, and returns the reach it ended with, or `None`
/// when its time context stopped it first. Day 31 spelled out (`treinta y
/// uno de julio`) is one day in three words, and a slash (`15/06`), dash
/// (`15-06`) or dotted (`15.06`) date is one day in one to three tokens,
/// as is a day with a year (`15/6/26`, `2026-06-15`), so in a Spanish
/// window each one takes a single token of the reach, as `31` does,
/// wherever it falls, and the window never stops inside one. A Spanish
/// window stopped by its reach then goes back to a clock's hour or to a
/// day range's opener.
pub(crate) fn finish_head(
    spanish: bool,
    text: &str,
    starts: &[u32],
    ends: &[u32],
    lo: &mut usize,
    i: usize,
    in_context: &dyn Fn(usize) -> bool,
) -> Option<usize> {
    if !spanish || i - *lo < 4 {
        return Some(4);
    }
    let word = |k: usize, w: &str| token_is(text, starts, ends, k, w);
    let spelled_31 = |k: usize| word(k, "treinta") && word(k + 1, "y") && word(k + 2, "uno");
    // The first walk already found every token from `lo` up in context.
    let walked = *lo;
    let mut k = i;
    let mut days = 0;
    let mut multi = false;
    while days < 4 {
        // An ISO date wins over a day with a short year ending at the
        // same token, which wins over a day and month, so `2026/06/12`
        // and `15/6/26` step over all three figures, not just `06/12`
        // or `6/26`.
        let step = if k >= 3
            && (super::anchor::iso_date_at(text, starts, ends, k - 3, k)
                || dmy_day_at(text, starts, ends, k - 3, k)
                || spelled_31(k - 3))
        {
            3
        } else if k >= 2 && slash_day_at(text, starts, ends, k - 2) {
            2
        } else {
            1
        };
        if k < step || (k - step..k.min(walked)).any(|j| !in_context(j)) {
            break;
        }
        multi |= step > 1;
        k -= step;
        days += 1;
    }
    // Without a multi-token day the first walk already counted the days, and a
    // word it kept below them (the move in `en por lo menos 3 días`) stays.
    if !multi {
        if i - walked == 4 {
            *lo = super::extend_day_range_head(text, starts, ends, extend_clock_head(text, starts, ends, walked));
        }
        return Some(4);
    }
    *lo = k;
    if days < 4 {
        return None;
    }
    // A spelled 31 widens the head past the first walk, so the move word
    // before it (`en por lo menos treinta y uno días`) is kept here, as
    // the no-spelled case keeps the one the first walk found.
    let mut head = k;
    let token = |at: usize| token_at(text, starts, ends, at);
    if crate::move_head::move_word_before_head(token, head, i) {
        head -= 1;
    }
    let reach = i - head;
    *lo = super::extend_day_range_head(text, starts, ends, extend_clock_head(text, starts, ends, head));
    Some(reach)
}

/// The end of a Spanish clock bound with the hour unit said after it:
/// `más tarde de las 20 h`, `antes de las 19 horas`, `antes de las 19:30
/// horas`. The grammar's span
/// stops at the hour, and the unit is still the clock's own word, not a
/// search term. `end` is where the mention ends; the result is the end of
/// the unit, or `end` when no unit of that hour follows on the line.
pub(crate) fn bound_unit_end(text: &str, starts: &[u32], ends: &[u32], end: u32) -> u32 {
    let unit = starts.partition_point(|&s| s < end);
    if unit < 2 || unit >= starts.len() || ends[unit - 1] != end {
        return end;
    }
    // The clock's own tokens: `19`, `19:30` or `19:30:45` however the colon splits.
    let figure = |k: usize| token_at(text, starts, ends, k).bytes().all(|b| b.is_ascii_digit() || b == b':');
    let mut first = unit - 1;
    while first > 1 && unit - first < 5 && figure(first - 1) && ends[first - 1] + 1 >= starts[first] {
        first -= 1;
    }
    let hour = token_at(text, starts, ends, first);
    let article = first >= 1 && ["las", "la"].iter().any(|a| token_is(text, starts, ends, first - 1, a));
    let word = token_at(text, starts, ends, unit);
    let said = crate::spanish_clock::hour_unit(word) && !crate::spanish_clock::glued_hour_unit(word);
    // `19:30 horas y media` is no clock with its unit; the bound stays as it was.
    let half = unit + 2 < starts.len() && token_is(text, starts, ends, unit + 1, "y") && first + 1 < unit;
    let said = said && !(half && crate::spanish_clock::folded_word_eq(token_at(text, starts, ends, unit + 2), "media"));
    let same_line = text[end as usize..starts[unit] as usize].chars().all(|c| c == ' ' || c == '\t' || c == '\u{a0}');
    if article && said && same_line && !hour.is_empty() && figure(first) && figure(unit - 1) { ends[unit] } else { end }
}

/// [`bound_unit_end`] for a mention that bounds a clock; any other
/// mention ends where it did.
pub(crate) fn clock_bound_end(
    m: &turbo_analysis_layers::TimeMention<'_>,
    text: &str,
    starts: &[u32],
    ends: &[u32],
    end: u32,
) -> u32 {
    use turbo_analysis_layers::{Relation, TimeGrain};
    let clock = matches!(m.grain, TimeGrain::Hour | TimeGrain::Minute | TimeGrain::Second);
    if clock && m.modifier.relation != Relation::None { bound_unit_end(text, starts, ends, end) } else { end }
}
