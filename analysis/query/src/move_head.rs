//! The move word before a comparator head: `in at most 3 days`, `en por
//! lo menos 3 días`, `hace un máximo de 2 semanas`. The grammar reads the
//! move word, the head and the duration as one mention, so the query
//! keeps the three together.

use crate::lang_model::with_lowercase;

/// Whether `lower` is a word the grammar reads a comparator head after,
/// moving the point by the duration that follows the head.
pub(crate) fn is_move_word(lower: &str) -> bool {
    matches!(lower, "in" | "en" | "hace")
}

/// Whether the move word just before `lo` opens a comparator head that
/// starts at `lo` and ends before `end`: the window that starts at the
/// head then takes the move word, whatever the head's length.
pub(crate) fn move_word_before_head<'t>(token: impl Fn(usize) -> &'t str, lo: usize, end: usize) -> bool {
    lo > 0 && with_lowercase(token(lo - 1), is_move_word) && head_at(&token, lo, end, &[])
}

/// The most tokens the window reaches back from its trigger, and so the
/// most words a head inside it can have.
const REACH: usize = 4;

/// Whether `prefix`, the lowercased words from `lo`, and the words after
/// it complete one head of the cue table before `end`.
fn head_at<'t>(token: &impl Fn(usize) -> &'t str, lo: usize, end: usize, prefix: &[&str]) -> bool {
    let at = lo + prefix.len();
    if prefix.len() == REACH || at >= end {
        return false;
    }
    with_lowercase(token(at), |w| {
        let mut words = [""; REACH];
        words[..prefix.len()].copy_from_slice(prefix);
        words[prefix.len()] = w;
        let words = &words[..=prefix.len()];
        matches!(turbo_grammar::time::comparison_cue(words), Some((n, _)) if n == words.len())
            || head_at(token, lo, end, words)
    })
}

/// Match both accent encodings without changing source offsets.
pub(crate) fn is_mas(lower: &str) -> bool {
    matches!(lower, "mas" | "más" | "ma\u{0301}s")
}

/// UAX #29 can keep a dash (U+058A) inside `no-más`, or join
/// all three words of `no más de` with WORD JOINER or BOM. The grammar
/// reads the move from `más` and the query applies the leading `no`.
pub(crate) fn joined_no_mas(token: &str) -> Option<usize> {
    use crate::one_pass_filters::CUE_SEPARATORS;
    if !token.get(..2)?.eq_ignore_ascii_case("no") {
        return None;
    }
    let rest =
        token[2..].strip_prefix(|c| CUE_SEPARATORS.contains(&c) || turbo_grammar::engine::lexer::comparison_dash(c))?;
    let mut parts =
        rest.split(|c: char| CUE_SEPARATORS.contains(&c) || turbo_grammar::engine::lexer::comparison_dash(c));
    let head = parts.next().unwrap_or_default();
    let link_ok = match parts.next() {
        None => true,
        Some(link) => link.eq_ignore_ascii_case("de") && parts.next().is_none(),
    };
    (link_ok && with_lowercase(head, is_mas)).then_some(token.len() - rest.len())
}

/// Whether `words`, lowercased and oldest first, are a negated head
/// the grammar reads after a move word: a negated cue of the shared
/// table (`not over`, `no more than`), or the negated Spanish link `no
/// más de` (`no menos de`), which it reads as `no more than`.
pub(crate) fn negated_move_head(words: &[&str]) -> bool {
    matches!(words, ["no" | "not", ..])
        && (matches!(turbo_grammar::time::comparison_cue(words), Some((taken, _)) if taken == words.len())
            || matches!(words, ["no", rel, "de"] if *rel == "menos" || is_mas(rel)))
}

/// Where a time window starts once the move word before a negated head
/// joins it: `in not over 3 days`, `hace no más de 3 días`. The head's
/// negation opens the window or is the token just before it. The
/// grammar reads the move word, the head and the duration as one bound
/// on the moved point, and only across horizontal space, so the move
/// word and the negation enter the window together on that condition.
/// Any other start is kept.
pub(crate) fn move_word_start(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let token = |k: usize| &text[starts[k] as usize..ends[k] as usize];
    let negation = |k: usize| token(k).eq_ignore_ascii_case("no") || token(k).eq_ignore_ascii_case("not");
    let neg = if negation(lo) {
        lo
    } else if lo > 0 && negation(lo - 1) {
        lo - 1
    } else {
        return lo;
    };
    let Some(mover) = neg.checked_sub(1) else { return lo };
    let spaced = |k: usize| {
        text[ends[k] as usize..starts[k + 1] as usize]
            .chars()
            .all(|c| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32))
    };
    if !crate::lang_model::with_lowercase(token(mover), |w| matches!(w, "in" | "en" | "hace"))
        || !(mover..neg + 1).all(|k| k + 1 < starts.len() && spaced(k))
    {
        return lo;
    }
    let words: Vec<String> = (neg..(neg + 3).min(starts.len())).map(|k| token(k).to_lowercase()).collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    match (2..=words.len()).any(|k| negated_move_head(&words[..k])) {
        true => mover,
        false => lo,
    }
}

/// Read an invisible separator in a negated comparison like a space.
/// Each separator and the replacement space occupy three UTF-8 bytes,
/// so the grammar's spans still index the original source.
pub(crate) fn find_comparisons(
    text: &str,
    find: impl Fn(&str) -> turbo_analysis_layers::Times,
) -> turbo_analysis_layers::Times {
    use crate::one_pass_filters::CUE_SEPARATORS;
    if !text.contains(CUE_SEPARATORS) {
        return find(text);
    }
    let mut normalized = std::borrow::Cow::Borrowed(text);
    let mut heads = Vec::new();
    let mut end = 0;
    for field in text.split_inclusive(char::is_whitespace) {
        let at = end;
        end += field.len();
        let token = field.trim_end();
        if !token.contains(CUE_SEPARATORS) {
            continue;
        }
        let lower = token.to_lowercase();
        let words: Vec<_> = lower.split(CUE_SEPARATORS).filter(|s| !s.is_empty()).collect();
        if matches!(
            words.as_slice(),
            ["no" | "not", "less" | "menos"] | ["no" | "not", "less", "than"] | ["no", "menos", "de"]
        ) {
            heads.push(at..at + token.len());
            normalized.to_mut().replace_range(at..at + token.len(), &token.replace(CUE_SEPARATORS, "\u{2002}"));
        }
    }
    let parsed = find(&normalized);
    // If the grammar took only the duration, leave that cue to the
    // duration matcher. Other comparisons in the same window still stand.
    let mut retry = false;
    let (starts, ends) = parsed.spans.columns();
    for head in heads {
        let i = ends.partition_point(|&end| end as usize <= head.start);
        if starts.get(i).is_none_or(|&start| start as usize > head.start) {
            normalized.to_mut().replace_range(head.clone(), &text[head]);
            retry = true;
        }
    }
    if retry { find(&normalized) } else { parsed }
}
