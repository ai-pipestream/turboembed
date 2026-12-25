//! When `last` in a query is a verb (`will last 2 weeks`), so the words
//! after it are a duration and not a past range.

use turbo_grammar::engine::lexer::is_word_char;
use turbo_grammar::lang::en::VERB_CUES;

use crate::lang_model::{COMMON_EN_TIME_PHRASES, with_lowercase};

/// The auxiliaries `not` may follow and still leave `last` a verb: `will
/// not last`, `does not last`.
const NOT_AUXILIARIES: &[&str] =
    &["will", "would", "should", "shall", "can", "could", "may", "might", "must", "do", "does", "did"];

/// Whether `tok` can precede `last` as a verb cue (`will last`, `shouldn't
/// last`). `before` is the token in front of `tok`, when there is one.
///
/// The cues are the English time grammar's, less the ones a query uses
/// another way. A bare `do`, `does` or `did` is the main verb or opens a
/// question about a past range (`what did we do last 2 weeks`, `did last 2
/// weeks beat forecast`), and a bare `not` negates one (`not last 2 days`),
/// so those keep the range. `not` is a cue only after an auxiliary.
///
/// The grammar sees the last word the time lexer cuts from the token: one
/// UAX #29 token such as `can't`, `x.t` or `re:it` ends in the word `t` or
/// `it`. U+02BC is a letter, so `shouldnʼt` stays one word and is no cue.
pub(crate) fn is_last_verb_cue(tok: &str, before: Option<&str>) -> bool {
    with_lowercase(last_lexer_word(tok), |lower| match lower {
        "do" | "does" | "did" => false,
        "not" => before.is_some_and(|b| with_lowercase(last_lexer_word(b), |aux| NOT_AUXILIARIES.contains(&aux))),
        _ => VERB_CUES.contains(&lower),
    })
}

/// The last word the time lexer cuts from one query token.
fn last_lexer_word(tok: &str) -> &str {
    tok.rsplit(|c| !is_word_char(c)).next().unwrap_or(tok)
}

/// Whether the token at `idx` is the English modal in `may last 2 days`
/// or `may last until Friday`, which no Spanish reading takes as the month
/// `may.`. `may last year` and `may last week` keep the month: there
/// `last` opens a past period.
pub(crate) fn is_modal_may(text: &str, starts: &[u32], ends: &[u32], idx: usize) -> bool {
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    // One line: a month on a line of its own is still a month.
    let line_end = |c: char| matches!(c, '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{85}' | '\u{2028}' | '\u{2029}');
    let gap =
        |i: usize| text[ends[i] as usize..starts[i + 1] as usize].chars().all(|c| c.is_whitespace() && !line_end(c));
    if !token(idx).eq_ignore_ascii_case("may")
        || idx + 1 >= starts.len()
        || !token(idx + 1).eq_ignore_ascii_case("last")
        || !gap(idx)
    {
        return false;
    }
    let past_period = idx + 2 < starts.len()
        && gap(idx + 1)
        && with_lowercase(token(idx + 2), |unit| {
            COMMON_EN_TIME_PHRASES.iter().any(|p| p.strip_prefix("last ") == Some(unit))
        });
    !past_period
}
