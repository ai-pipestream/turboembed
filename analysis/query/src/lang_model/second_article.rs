use super::{compose_es_accents, with_lowercase};

/// The window start that keeps an article and its adjective before the
/// word for the second (`a full second after 5pm`, `un solo segundo de
/// agosto`): the grammar refuses the day after an indefinite article
/// only when its window shows the article. Any other start stands.
/// The second is read by its ordinal value, as the grammar reads it,
/// so every spelling of 2 with an ordinal ending counts, in one token
/// or split at the dot: the English endings (`2nd`, `02nd`, `002nd`,
/// and the misspellings `2th`, `2st`, `2rd`), the Spanish ones (`2o`,
/// `2do`, `2º`, `02º`, `2.º`), never a longer ordinal (`22nd`,
/// `twenty-second`) and never a trailing word that is no ordinal
/// ending (`2pm`). The adjective folds as the document lexer folds
/// it, accents composed first, so a decomposed `único` sizes a second
/// as its composed spelling does.
pub(crate) fn second_article_start(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let token = |k: usize| &text[starts[k] as usize..ends[k] as usize];
    let is_one = |k: usize, words: &[&str]| with_lowercase(token(k), |w| words.contains(&w));
    let sizes = |k: usize| {
        let lower: String = token(k).chars().flat_map(char::to_lowercase).collect();
        let folded: String = compose_es_accents(&lower)
            .chars()
            .filter(|c| !('\u{300}'..='\u{36f}').contains(c))
            .map(turbo_grammar::engine::lexer::fold)
            .collect();
        turbo_grammar::lang::sizes_a_second(&folded)
    };
    let suffix_after = |k: usize| {
        let at = |j: usize| j < starts.len() && is_one(j, &["º", "o", "do"]);
        at(k + 1) || (k + 1 < starts.len() && token(k + 1) == "." && at(k + 2))
    };
    let second = |k: usize| {
        with_lowercase(token(k), |w| {
            if matches!(w, "second" | "segundo") {
                return true;
            }
            let digits = w.bytes().take_while(|b| b.is_ascii_digit()).count();
            if digits == 0 || w[..digits].parse::<u32>() != Ok(2) {
                return false;
            }
            // The grammar reads 2 with any of its ordinal endings, so the
            // window must show the article for `2th` and `2st` exactly as
            // for `2nd`; a trailing word that is no ordinal ending never
            // counts.
            let suffix = w[digits..].trim_start_matches('.');
            matches!(suffix, "st" | "nd" | "rd" | "th" | "o" | "º" | "do") || (suffix.is_empty() && suffix_after(k))
        })
    };
    if lo >= 2
        && second(lo)
        && sizes(lo - 1)
        && is_one(lo - 2, &["a", "an", "un", "una"])
        && !turbo_grammar::engine::lexer::in_address(text, starts[lo - 2] as usize, ends[lo - 1] as usize)
    {
        lo - 2
    } else {
        lo
    }
}
