//! The word beside a window that the grammar is shown as context only.

use turbo_analysis::Span;
use turbo_analysis_layers::{Times, Tokens};

use crate::spanish_clock::{folded_word_eq, glued_hm_hour};

/// A query keeps "3pm and after appointments" as a lower bound, where
/// the document grammar reads "after appointments" as prose. Only ask
/// for the longer reading when the suffix left something in front of
/// its point. Keep that reading if it reaches back across the point,
/// as in "before 3pm and after growth" or "2010 to 2015 or after growth".
pub(super) fn leading_bound_before_after(
    text: &str,
    tokens: &Tokens,
    hi: usize,
    window: Span,
    times: &Times,
    parse: impl Fn(Span) -> Times,
) -> Option<Times> {
    let (starts, ends) = tokens.spans.columns();
    let word = |i| token_at(text, starts, ends, i);
    if hi < 3
        || hi >= starts.len()
        || window.end != ends[hi - 1]
        || !word(hi - 1).eq_ignore_ascii_case("after")
        || !(word(hi - 2).eq_ignore_ascii_case("and") || word(hi - 2).eq_ignore_ascii_case("or"))
    {
        return None;
    }
    let (lo, end) = times.spans.columns();
    let &point = lo.last()?;
    if point == 0 || *end.last()? + window.start != window.end {
        return None;
    }
    let longer = parse(Span::new(window.start, ends[hi]));
    // A final period in "3 p.m." belongs to the clock but lies outside its last token.
    let point_end = ends[hi - 3]..=starts[hi - 2];
    let owns_point =
        longer.spans.iter().any(|(_, span)| span.start < point && point_end.contains(&(span.end + window.start)));
    owns_point.then_some(longer)
}

/// Show the grammar the word or sign after an English window that ends
/// in `the` and an amount (`after the 1500 meters`, `by the 1/2 inch`,
/// `before the 2000€ limit`, `before the 1500 % rise`): a unit there
/// makes the amount a quantity, as the document reads it, and the
/// relation word bounds no date. The window's tokens leave signs out, so
/// a sign is seen between the amount and the next token, glued or after
/// a space, or at the end of the text; a word must follow a space. What
/// follows is context only, as in the other peeks; a line break or a web
/// address keeps it out.
pub(super) fn after_article_amount(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> Option<usize> {
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let article = (lo..hi).rev().find(|&i| token(i).chars().any(char::is_alphabetic))?;
    if article + 1 >= hi
        || !token(article).eq_ignore_ascii_case("the")
        || !token(article + 1).starts_with(|c: char| c.is_ascii_digit())
    {
        return None;
    }
    let gap = &text[ends[hi - 1] as usize..starts.get(hi).map_or(text.len(), |&s| s as usize)];
    let sign = gap.trim_start().starts_with(['%', '\u{b0}', '\u{ba}', '$', '\u{20ac}', '\u{a3}', '\u{a5}']);
    let word = hi < starts.len()
        && !gap.is_empty()
        && gap.chars().all(char::is_whitespace)
        && token(hi).starts_with(char::is_alphabetic)
        && !turbo_grammar::engine::lexer::in_address(text, starts[hi] as usize, ends[hi] as usize);
    if !(sign || word) || gap.chars().any(|c| turbo_unicode::whitespace::is_line_break(c as u32)) {
        return None;
    }
    // An ambiguous code needs the noun after it: `2000 TOP limit`.
    let extra = word
        && hi + 1 < starts.len()
        && turbo_grammar::lang::en::currency_with_noun(token(hi), token(hi + 1), &text[ends[hi + 1] as usize..])
        && crate::spanish_clock::horizontal_gaps(text, starts, ends, hi..hi + 1);
    Some(ends.get(hi + usize::from(extra)).map_or(text.len(), |&end| end as usize))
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

fn token_at<'a>(text: &'a str, starts: &[u32], ends: &[u32], i: usize) -> &'a str {
    &text[starts[i] as usize..ends[i] as usize]
}

/// The token before the cue at token `lo` that decides whether a dotted
/// figure is a clock, as in the grammar (`python no desde 3.10`, `python
/// solo > 3.10`, `nunca antes de 9.30`).
fn before_adverbs(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> Option<usize> {
    turbo_grammar::lang::es::before_cue_adverbs(lo, |k, word| {
        folded_word_eq(&text[starts[k] as usize..ends[k] as usize], word)
    })
}

/// The start of the word of prose at token `k`, or of the negation right
/// before it on its line, which bars the bound after them (`no sale antes de
/// 9.30 hoy`). A `nunca` that compares is shown with what it compares (`más
/// que nunca desde 9.30`), as alone it bars the bound.
fn prose_start(text: &str, starts: &[u32], ends: &[u32], k: usize) -> usize {
    let is = |i: usize, word: &str| folded_word_eq(token_at(text, starts, ends, i), word);
    if turbo_grammar::lang::es::compares(k, is) {
        return starts[k.saturating_sub(3)] as usize;
    }
    let negated = turbo_grammar::lang::es::negated_word(k, is)
        && crate::spanish_clock::horizontal_gaps(text, starts, ends, k - 1..k);
    starts[k - usize::from(negated)] as usize
}

/// Whether token `k` is a negation. The grammar must see the one that no
/// relation word or sign after it takes in, to refuse the bound (`nunca
/// antes de las 9:30`, `no siempre desde el lunes`).
fn negation(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let is = |i: usize, word: &str| folded_word_eq(token_at(text, starts, ends, i), word);
    turbo_grammar::lang::es::NEGATIONS.iter().any(|w| is(k, w)) && !turbo_grammar::lang::es::compares(k, is)
}

/// The negation that no relation word takes in before the bound that token
/// `lo` opens or lies in. A window can open past the relation word (`de
/// 9:30` in `nunca antes de 9:30`), so its words are walked back first, as
/// the grammar does.
fn barred_bound(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> Option<usize> {
    let is = |k: usize, words: &[&str]| words.iter().any(|w| folded_word_eq(token_at(text, starts, ends, k), w));
    let relation = |k: usize| {
        is(k, &["desde", "hasta", "antes", "despues", "partir", "posterior", "anterior"])
            || is(k, &["tarde"]) && k > 0 && is(k - 1, &["mas"])
    };
    let filler = ["de", "del", "a", "al", "el", "la", "los", "las", "mas", "que"];
    let cue = |k: usize| relation(k) || is(k, &filler);
    let open = (0..lo).rev().take_while(|&k| cue(k)).last().unwrap_or(lo);
    let bounds = (open..starts.len().min(lo + 3)).take_while(|&k| cue(k)).any(relation);
    let word = before_adverbs(text, starts, ends, open).filter(|_| bounds)?;
    (negation(text, starts, ends, word) && crate::spanish_clock::horizontal_gaps(text, starts, ends, word..open))
        .then_some(word)
}

/// The most tokens from a time back to the relation word of its bound
/// (`nunca desde el 5 de mayo de 2020 a las 9 de la mañana hasta las 11`).
const BOUND_REACH: usize = 16;

/// Whether the time at token `lo` lies in a Spanish bound that a negation
/// bars: only words and figures of a date or a clock stand between it and
/// the relation word (`2020` in `nunca antes de mayo de 2020`), or a sign
/// stands before it (`nunca > 9:30`). `no`, `ni` and `sin` before a sign
/// are Spanish in a Spanish query only (`spanish`).
pub(super) fn in_barred_bound(text: &str, starts: &[u32], ends: &[u32], lo: usize, spanish: bool) -> bool {
    let dated = |k: usize| {
        let word = token_at(text, starts, ends, k);
        word.starts_with(|c: char| c.is_ascii_digit())
            || ["y", "media", "h", "am", "pm", "punto"].iter().any(|w| folded_word_eq(word, w))
            || folded_word_eq(word, "en") && k + 1 < starts.len() && folded_word_eq(token_at(text, starts, ends, k + 1), "punto")
            // These open a phrase of their own (`nunca antes de las 9 en 2020`).
            || !["o", "para", "entre", "en", "que"].iter().any(|w| folded_word_eq(word, w))
                && crate::lang_model::is_time_ctx(
                    text,
                    starts[k] as usize,
                    ends[k] as usize,
                    crate::lang_model::is_es_time_trigger(word, false),
                )
            || crate::lang_model::with_lowercase(word, |w| {
                crate::lang_model::is_es_month(w, false) || crate::clock_window::is_es_weekday(w)
            })
    };
    let joined = |k: usize| {
        let gap = &text[ends[k] as usize..starts[k + 1] as usize];
        gap.chars().all(|c| matches!(c, ':' | '/' | '-' | '.') || crate::one_pass_filters::same_line_gap_char(c))
    };
    let denies = |k: usize| {
        !turbo_grammar::lang::es::affirms(k, |i, word| folded_word_eq(token_at(text, starts, ends, i), word))
    };
    let reach = lo.min(starts.len().saturating_sub(1));
    // The sign can stand before the article of the hour (`nunca > las 9:30`).
    let article = reach > 1 && ["la", "las"].iter().any(|w| folded_word_eq(token_at(text, starts, ends, reach - 1), w));
    let figure = reach - usize::from(article);
    let barred_sign = figure > 0 && {
        let sign = text[ends[figure - 1] as usize..starts[figure] as usize].trim();
        !sign.is_empty()
            && sign.chars().all(|c| matches!(c, '<' | '>' | '=' | '\u{2264}' | '\u{2265}' | '\u{2a7d}' | '\u{2a7e}'))
            && before_adverbs(text, starts, ends, figure).is_some_and(|k| {
                negation(text, starts, ends, k)
                    && denies(k)
                    && (spanish || token_at(text, starts, ends, k).chars().count() > 3)
                    && crate::spanish_clock::horizontal_gaps(text, starts, ends, k..figure - 1)
            })
    };
    barred_sign
        || (reach.saturating_sub(BOUND_REACH)..=reach)
            .rev()
            .take_while(|&k| k == reach || dated(k) && joined(k))
            .any(|k| barred_bound(text, starts, ends, k).is_some_and(denies))
}

/// The start of a Spanish window for the grammar. A window that opens on
/// a cue and a dotted figure (`desde 3.10`, `después de 3.30`) takes in
/// the word before it, since after a word of prose the figure versions
/// or measures that word and is no clock (`python desde 3.10`, `kernel
/// hasta 6.12`), and what stands between the two, as `no` or `solo`. With
/// no such word a negation stays out, as before a date in figures
/// ([`crate::clock_window::include_word_before_day_range`], which
/// decides every other window), and so does a word before `read`, the end
/// of the last time read (`hoy no antes de 9.30`). Any other negation
/// before a relation word is shown whatever the word bounds (`nunca antes
/// de 9:30`, `tampoco desde el lunes`). A window that opens on `de` and an
/// hour with glued minutes takes in the `a eso` that makes it a clock (`a
/// eso de 15h30`), and one that opens on such an hour takes in the word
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
    let shown = |k: usize| {
        token(k).chars().all(char::is_alphabetic)
            && read.is_none_or(|&end| end <= starts[k])
            && !turbo_grammar::engine::lexer::in_address(text, starts[k] as usize, ends[k] as usize)
    };
    if let Some(negation) = barred_bound(text, starts, ends, lo).filter(|&k| shown(k)) {
        return starts[negation] as usize;
    }
    if lo >= 2
        && hi >= lo + 2
        && token(lo).eq_ignore_ascii_case("de")
        && glued_hm_hour(token(lo + 1))
        && token(lo - 1).eq_ignore_ascii_case("eso")
        && token(lo - 2).eq_ignore_ascii_case("a")
    {
        return starts[lo - 2] as usize;
    }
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
    let cued_figure = lo > 0
        && (lo + 1..hi.min(lo + 6)).find(|&i| !cue(i)).is_some_and(|i| {
            (crate::clock_window::dotted_hour(token(i)) || glued_hm_hour(token(i))) && (lo..i).all(cue)
        });
    match before_adverbs(text, starts, ends, lo) {
        Some(prose)
            if cued_figure
                && read.is_none_or(|&end| end <= starts[prose])
                && token(prose).chars().all(char::is_alphabetic)
                && (prose..lo)
                    .all(|k| !turbo_grammar::engine::lexer::in_address(text, starts[k] as usize, ends[k] as usize)) =>
        {
            prose_start(text, starts, ends, prose)
        }
        _ => crate::clock_window::include_word_before_day_range(text, starts, ends, lo),
    }
}

/// The start of a Spanish window that opens at `sign`, the sign before the
/// figure at token `lo`. A negation that the sign does not take in is
/// shown whatever the figure (`nunca > 9:30`). Before a dotted figure the window
/// takes in a word of prose on the same line, since after one the figure is what that word measures (`precio >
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
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    // The query itself reads a `no` before a sign and an hour with glued
    // minutes. Any other negation is shown (`nunca > 15h30 hoy`).
    let measured = (negation(text, starts, ends, prose)
        || crate::clock_window::dotted_hour(token(lo))
        || glued_hm_hour(token(lo)) && !token(lo - 1).eq_ignore_ascii_case("no"))
        && ends[lo - 1] as usize <= sign
        && text[start..end].chars().all(char::is_alphabetic)
        && text[ends[lo - 1] as usize..sign].chars().all(crate::one_pass_filters::same_line_gap_char)
        && crate::spanish_clock::horizontal_gaps(text, starts, ends, prose..lo - 1)
        && read.is_none_or(|&end| end as usize <= start)
        && !turbo_grammar::engine::lexer::in_address(text, start, end);
    if measured { prose_start(text, starts, ends, prose) } else { sign }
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
    // before `m`, `del 15 in` before `situ`).
    let particle = ["en", "a", "de", "del", "por", "menos", "in"].iter().any(|w| token(last).eq_ignore_ascii_case(w));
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

/// Whether a Spanish window ends in `horas siguientes`. `Siguientes`
/// already opens a time window. Its event can start just outside the
/// window in `siguientes a la cirugía`.
pub(super) fn ends_in_following_hours(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> bool {
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let word = |i: usize, w: &str| token(i).eq_ignore_ascii_case(w);
    (lo..hi).rev().take(3).any(|i| {
        i > lo && (word(i, "siguiente") || word(i, "siguientes")) && (word(i - 1, "h") || hour_word(token(i - 1)))
    })
}

/// An hour word that a window can end in, long or short (`horas`, `hrs`).
pub(super) fn hour_word(word: &str) -> bool {
    ["hora", "horas", "hrs", "hs"].iter().any(|unit| word.eq_ignore_ascii_case(unit))
}

/// Whether a window ends in an hour and a half (`24 horas y media`), or
/// in one with its `de` or `del` behind it.
pub(super) fn ends_in_hour_half(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> bool {
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let word = |i: usize, w: &str| token(i).eq_ignore_ascii_case(w);
    let tail = if hi > lo + 1 && (word(hi - 1, "de") || word(hi - 1, "del")) { hi - 1 } else { hi };
    tail >= lo + 3
        && folded_word_eq(token(tail - 1), "media")
        && word(tail - 2, "y")
        && crate::spanish_clock::hour_unit(token(tail - 3))
}
