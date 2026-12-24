//! The word beside a window that the grammar is shown as context only.

use crate::spanish_clock::{folded_word_eq, glued_hm_hour};

/// Show the grammar the word or sign after an English window that ends
/// in `the` and an amount (`after the 1500 meters`, `by the 1/2 inch`,
/// `before the 2000€ limit`, `before the 1500 % rise`): a unit there
/// makes the amount a quantity, as the document reads it, and the
/// relation word bounds no date. The window's tokens leave signs out, so
/// a sign is seen between the amount and the next token, glued or after
/// a space, or at the end of the text; a word must follow a space. What
/// follows is context only, as in the other peeks; a line break or a web
/// address keeps it out.
pub(super) fn after_article_amount(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> bool {
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let Some(article) = (lo..hi).rev().find(|&i| token(i).chars().any(char::is_alphabetic)) else { return false };
    if article + 1 >= hi
        || !token(article).eq_ignore_ascii_case("the")
        || !token(article + 1).starts_with(|c: char| c.is_ascii_digit())
    {
        return false;
    }
    let gap = &text[ends[hi - 1] as usize..starts.get(hi).map_or(text.len(), |&s| s as usize)];
    let sign = gap.trim_start().starts_with(['%', '\u{b0}', '\u{ba}', '$', '\u{20ac}', '\u{a3}', '\u{a5}']);
    let word = hi < starts.len()
        && !gap.is_empty()
        && gap.chars().all(char::is_whitespace)
        && token(hi).starts_with(char::is_alphabetic)
        && !turbo_grammar::engine::lexer::in_address(text, starts[hi] as usize, ends[hi] as usize);
    (sign || word) && !gap.chars().any(|c| turbo_unicode::whitespace::is_line_break(c as u32))
}

/// Show the grammar whether a duration after a dotted date is followed
/// by prose ("by 2.5 - three business days required"). The next word
/// is context only. Keep punctuation and new paragraphs outside.
pub(super) fn after_workdays(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> bool {
    if hi >= starts.len() || hi < lo + 3 {
        return false;
    }
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let day = token(hi - 1);
    let modifier = token(hi - 2);
    if !(day.eq_ignore_ascii_case("days") || day.eq_ignore_ascii_case("day"))
        || !(modifier.eq_ignore_ascii_case("business") || modifier.eq_ignore_ascii_case("working"))
    {
        return false;
    }
    let window = &text[starts[lo] as usize..ends[hi - 1] as usize];
    window.contains('.')
        && window.contains(['-', '–'])
        && crate::spanish_clock::horizontal_gaps(text, starts, ends, hi - 1..hi)
        && token(hi).starts_with(char::is_alphabetic)
        && !turbo_grammar::engine::lexer::in_address(text, starts[hi] as usize, ends[hi] as usize)
}

/// The token before the cue at token `lo` that decides whether a dotted
/// figure is a clock, as in the grammar (`python no desde 3.10`, `python
/// solo > 3.10`, `nunca antes de 9.30`).
fn before_adverbs(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> Option<usize> {
    turbo_grammar::lang::es::before_cue_adverbs(lo, |k, word| {
        folded_word_eq(&text[starts[k] as usize..ends[k] as usize], word)
    })
}

/// The start of a Spanish window for the grammar. A window that opens on
/// a cue and a dotted figure (`desde 3.10`, `después de 3.30`) takes in
/// the word before it, since after a word of prose the figure versions
/// or measures that word and is no clock (`python desde 3.10`, `kernel
/// hasta 6.12`), and what stands between the two, as `no` or `solo`. With
/// no such word a negation stays out, as before a date in figures
/// ([`crate::clock_window::include_word_before_day_range`], which
/// decides every other window), and so does a word before `read`, the end
/// of the last time read (`hoy no antes de 9.30`). A window that opens on `de` and an hour
/// with glued minutes takes in the `a eso` that makes it a clock (`a eso
/// de 15h30`), and one that opens on such an hour takes in the word
/// before it, or the two before an `a`, which can make it a clock (`tren
/// 15h30`, `reunión a 15h30`).
pub(super) fn spanish_start(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    lo: usize,
    hi: usize,
    read: Option<&u32>,
) -> usize {
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    if lo >= 2
        && hi >= lo + 2
        && token(lo).eq_ignore_ascii_case("de")
        && glued_hm_hour(token(lo + 1))
        && token(lo - 1).eq_ignore_ascii_case("eso")
        && token(lo - 2).eq_ignore_ascii_case("a")
    {
        return starts[lo - 2] as usize;
    }
    let shown = |k: usize| {
        token(k).chars().all(char::is_alphabetic)
            && read.is_none_or(|&end| end <= starts[k])
            && !turbo_grammar::engine::lexer::in_address(text, starts[k] as usize, ends[k] as usize)
    };
    // The noun before `a` says whether the figure is an hour or a length
    // (`reunión a 15h30`, `jornada a 8h30`).
    let to = |k: usize| token(k).eq_ignore_ascii_case("a");
    let opens_on_hour = glued_hm_hour(token(lo));
    if opens_on_hour || to(lo) && lo + 1 < hi && glued_hm_hour(token(lo + 1)) {
        // A `no` that opens the phrase is shown too (`no a 15h30`).
        let before = |k: usize| before_adverbs(text, starts, ends, k).or(k.checked_sub(1)).filter(|&k| shown(k));
        if let Some(word) = before(lo) {
            let noun = if opens_on_hour && to(word) { before(word) } else { None };
            return starts[noun.unwrap_or(word)] as usize;
        }
    }
    let cue = |k: usize| {
        [
            "desde",
            "hasta",
            "antes",
            "despues",
            "de",
            "del",
            "a",
            "partir",
            "alrededor",
            "cerca",
            "posterior",
            "anterior",
            "mas",
            "tarde",
            "no",
        ]
        .iter()
        .any(|w| folded_word_eq(token(k), w))
    };
    let cued_dotted = lo > 0
        && (lo + 1..hi.min(lo + 6))
            .find(|&i| !cue(i))
            .is_some_and(|i| crate::clock_window::dotted_hour(token(i)) && (lo..i).all(cue));
    match before_adverbs(text, starts, ends, lo) {
        Some(prose)
            if cued_dotted
                && read.is_none_or(|&end| end <= starts[prose])
                && token(prose).chars().all(char::is_alphabetic)
                && (prose..lo)
                    .all(|k| !turbo_grammar::engine::lexer::in_address(text, starts[k] as usize, ends[k] as usize)) =>
        {
            starts[prose] as usize
        }
        _ => crate::clock_window::include_word_before_day_range(text, starts, ends, lo),
    }
}

/// The start of a Spanish window that opens at `sign`, the sign before the
/// dotted figure at token `lo`. It takes in a word of prose on the same
/// line, since after one the figure is what that word measures (`precio >
/// 15.30`), as it is after a word cue ([`spanish_start`]).
pub(super) fn signed_figure_start(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    lo: usize,
    sign: usize,
    read: Option<&u32>,
) -> usize {
    let Some(prose) = before_adverbs(text, starts, ends, lo) else { return sign };
    let (start, end) = (starts[prose] as usize, ends[prose] as usize);
    let measured = crate::clock_window::dotted_hour(&text[starts[lo] as usize..ends[lo] as usize])
        && ends[lo - 1] as usize <= sign
        && text[start..end].chars().all(char::is_alphabetic)
        && text[ends[lo - 1] as usize..sign].chars().all(crate::one_pass_filters::same_line_gap_char)
        && crate::spanish_clock::horizontal_gaps(text, starts, ends, prose..lo - 1)
        && read.is_none_or(|&end| end as usize <= start)
        && !turbo_grammar::engine::lexer::in_address(text, start, end);
    if measured { start } else { sign }
}

/// Whether a Spanish window ends in an hour with glued minutes, or in
/// the `de` after one (`a las 2h30`, `más de 2h30 de`). The next two
/// words can make it a length, as they do after `14 h`: `de vuelo`, `de
/// la película`.
pub(super) fn ends_in_glued_clock(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> bool {
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    glued_hm_hour(token(hi - 1))
        || hi >= lo + 2
            && (token(hi - 1).eq_ignore_ascii_case("de") || token(hi - 1).eq_ignore_ascii_case("del"))
            && glued_hm_hour(token(hi - 2))
}

/// The parse end that shows the Spanish grammar the words or sign after
/// a window ending in a figure which only they decide: a dotted figure
/// after a cue or a sign (`desde 3.30 euros` and `> 15.30 %` are
/// amounts, `desde 3.30` is a clock) and a number after a move cue (`3
/// días después de 15 personas` counts people, `3 días después de 15`
/// counts from the 15th). Two words are shown, since the second decides
/// `por ciento` and `en punto`. A sign with no token (`%`, `€`) is seen
/// up to the next token or the end of the text. A web address stays out.
pub(super) fn after_spanish_figure(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> Option<usize> {
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let last = hi - 1;
    // The window takes in a particle after the figure and stops there
    // (`desde 3.30 en` before `adelante` or `euros`, `del quince a`
    // before `m`).
    let particle = ["en", "a", "de", "del", "por", "menos"].iter().any(|w| token(last).eq_ignore_ascii_case(w));
    let figure = if last > lo && particle { last - 1 } else { last };
    let dotted = crate::clock_window::dotted_hour(token(figure))
        && !(figure > 0
            && (token(figure - 1).eq_ignore_ascii_case("la") || token(figure - 1).eq_ignore_ascii_case("las")));
    // The cue, its particle, and nothing but a day number of at most
    // three words after them (`15`, `treinta y uno`).
    let day = |i: usize| {
        let word = token(i);
        word.len() <= 2 && word.bytes().all(|b| b.is_ascii_digit())
            || word.eq_ignore_ascii_case("y")
            || crate::lang_model::with_lowercase(word, crate::lang_model::is_es_day_number)
    };
    let moved = (lo..figure.saturating_sub(1)).rev().take(3).any(|cue| {
        ["despues", "antes", "posterior", "anterior", "partir"].iter().any(|w| folded_word_eq(token(cue), w))
            && ["de", "del", "a", "al"].iter().any(|w| token(cue + 1).eq_ignore_ascii_case(w))
            && (cue + 2..=figure).all(day)
    });
    if !(dotted || moved) {
        return None;
    }
    let address = |i: usize| turbo_grammar::engine::lexer::in_address(text, starts[i] as usize, ends[i] as usize);
    match starts.get(hi) {
        Some(_) if address(hi) => None,
        // A second word decides `por ciento` and `en punto`.
        Some(_) if hi + 1 < starts.len() => Some(ends[hi + 1] as usize),
        Some(_) => Some(ends[hi] as usize),
        None => ((ends[last] as usize) < text.len()).then_some(text.len()),
    }
}
