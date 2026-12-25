//! An opening time or opening hours after `vanaf`.

use super::*;

/// A bare hour after `vanaf` can end a clause or open an hour range.
/// A following noun makes the number a count (`vanaf 5 kinderen`).
fn opening_hours_context(c: &Ctx<'_>) -> bool {
    // The lexer can skip an address or a line break between words.
    for pair in c.lexed.lexemes[c.start..c.end].windows(2) {
        let gap = &c.text[pair[0].end as usize..pair[1].start as usize];
        if !gap.chars().all(|ch| ch.is_whitespace() && !turbo_unicode::whitespace::is_line_break(ch as u32)) {
            return false;
        }
    }
    c.after().is_none_or(|i| {
        matches!(c.punct(i), Some('.' | ',' | ';' | '!' | '?' | ')'))
            && (i + 1 == c.lexed.len() || !c.lexeme(i + 1).glued)
    })
}

/// Words that say a bare hour after `vanaf` is an opening time: `open
/// vanaf 10`, `geopend vanaf 9`. Without one, `kinderen vanaf 6.` and
/// `kost vanaf 10.` are an age and a price.
const OPENING_CUES: &[&str] = &["open", "geopend", "opent", "bereikbaar", "beschikbaar"];

/// Whether an opening word stands right before `vanaf` on the same line.
fn opening_cue(c: &Ctx<'_>) -> bool {
    c.before().is_some_and(|i| {
        OPENING_CUES.contains(&c.word(i))
            && c.text[c.lexeme(i).end as usize..c.lexeme(c.start).start as usize]
                .chars()
                .all(|ch| ch.is_whitespace() && !turbo_unicode::whitespace::is_line_break(ch as u32))
    })
}

pub(super) fn b_from_hour(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (opening_cue(c) && opening_hours_context(c)).then(|| en::b_since(v, c))?
}

/// `vanaf 10 tot 12`. With two bare hours the range needs an opening word
/// or no word before it in its clause: `kinderen vanaf 6 tot 12.` is ages.
pub(super) fn b_opening_hours(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !opening_hours_context(c) {
        return None;
    }
    let last = c.word(c.end - 1);
    let bare_end = last != "uur" && !last.contains([':', '.']);
    let clause_start = c.before().is_none_or(|i| c.punct(i).is_some());
    if bare_end && !clause_start && !opening_cue(c) {
        return None;
    }
    en::clock_range(c, DateSpec::None, clock_of(c, &v[0])?, clock_of(c, v.last()?)?)
}
