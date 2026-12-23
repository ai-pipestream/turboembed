//! Context for ambiguous English time expressions.

use super::{CLOCK, Ctx, DATE, DT, ENGLISH_QUERY_TIMES, Grammar, HOL, Kind, MONTHD, PERIOD, Value};

// Verbs licensing a to-infinitive, rather than a retrospective adjunct.
const INFINITIVE: &[&str] = &[
    "allow",
    "be",
    "encourage",
    "force",
    "have",
    "invite",
    "ought",
    "permit",
    "require",
    "teach",
    "tell",
    "urge",
    "afford",
    "agree",
    "aim",
    "arrange",
    "ask",
    "attempt",
    "beg",
    "begin",
    "choose",
    "claim",
    "come",
    "continue",
    "dare",
    "decide",
    "deserve",
    "desire",
    "expect",
    "fail",
    "forget",
    "go",
    "happen",
    "help",
    "hesitate",
    "hope",
    "intend",
    "learn",
    "like",
    "long",
    "love",
    "manage",
    "mean",
    "need",
    "offer",
    "plan",
    "prefer",
    "prepare",
    "pretend",
    "promise",
    "refuse",
    "remember",
    "seek",
    "start",
    "strive",
    "try",
    "use",
    "volunteer",
    "want",
    "wish",
];

fn inflected(word: &str, base: &str) -> bool {
    if word == base || ["s", "es", "d", "ed", "ing"].into_iter().any(|s| word.strip_suffix(s) == Some(base)) {
        return true;
    }
    if let Some(stem) = base.strip_suffix('e')
        && word.strip_suffix("ing") == Some(stem)
    {
        return true;
    }
    if let Some(stem) = base.strip_suffix('y')
        && ["ies", "ied"].into_iter().any(|s| word.strip_suffix(s) == Some(stem))
    {
        return true;
    }
    // Doubled final consonants: planned, preferred, beginning.
    ["ed", "ing"]
        .into_iter()
        .filter_map(|s| word.strip_suffix(s))
        .any(|stem| stem.strip_prefix(base).is_some_and(|tail| tail.len() == 1 && base.ends_with(tail)))
}

/// Whether the word before `year to date` picks a year other than the
/// reference year: `last year to date` names last year, so the relative
/// year keeps its reading and the phrase is not the year to date. A kind
/// of year between the two counts too, whether the grammar names it
/// (`last fiscal year to date`) or not (`last tax year to date`).
pub(super) fn other_year_before(c: &Ctx<'_>) -> bool {
    let Some(p) = c.before().filter(|&p| c.joins_previous(p + 1)) else { return false };
    if picks_other_year(c.word(p)) {
        return true;
    }
    matches!(c.word(p), "fiscal" | "financial" | "tax" | "school" | "academic" | "calendar")
        && c.joins_previous(p)
        && picks_other_year(c.word(p - 1))
}

/// A word that moves the year off the reference one: `last`, `next` and
/// their kin, never `this` or `current`.
fn picks_other_year(word: &str) -> bool {
    matches!(word, "last" | "previous" | "prior" | "past" | "next" | "following" | "coming" | "upcoming")
}

/// Admit an adjunct at a clause boundary, or before a finite predicate
/// (`results to date exceed ...`). A following object or noun modifier
/// (`to date him`, `to date night`) is not this construction. The lexical
/// governor check also excludes intransitive infinitives at clause end.
/// Check while building both point and modified forms: filtering only
/// the selected node lets rejected points leak into larger expressions.
pub(super) fn adverbial_to_date(c: &Ctx<'_>) -> bool {
    if c.before().is_some_and(|p| {
        let w = c.word(p);
        INFINITIVE.iter().any(|base| inflected(w, base))
            || matches!(
                w,
                "up" | "is"
                    | "are"
                    | "was"
                    | "were"
                    | "been"
                    | "being"
                    | "has"
                    | "had"
                    | "free"
                    | "supposed"
                    | "allowed"
                    | "able"
                    | "afraid"
                    | "eager"
                    | "easy"
                    | "hard"
                    | "difficult"
                    | "impossible"
                    | "possible"
                    | "ready"
                    | "reluctant"
                    | "safe"
                    | "willing"
                    | "went"
                    | "gone"
                    | "came"
                    | "chose"
                    | "chosen"
                    | "sought"
            )
    }) {
        return false;
    }
    c.after().is_none_or(|a| {
        if c.lexeme(a).kind == Kind::Punct {
            return matches!(c.punct(a), Some('.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '"' | '\''));
        }
        c.before().is_some()
            && matches!(
                c.word(a),
                "is" | "are"
                    | "was"
                    | "were"
                    | "has"
                    | "have"
                    | "had"
                    | "will"
                    | "would"
                    | "can"
                    | "could"
                    | "exceed"
                    | "exceeds"
                    | "exceeded"
                    | "remain"
                    | "remains"
                    | "remained"
                    | "show"
                    | "shows"
                    | "showed"
                    | "suggest"
                    | "suggests"
                    | "suggested"
                    | "include"
                    | "includes"
                    | "included"
                    | "indicate"
                    | "indicates"
                    | "indicated"
                    | "support"
                    | "supports"
                    | "supported"
                    | "total"
                    | "totals"
                    | "totaled"
            )
    })
}

/// Names of the `at`-family present-phrase rules: every one of them
/// takes the same context guard in the query grammar, so `at present
/// in 2020` refuses its now exactly as `at this time in 2020` does.
pub(super) fn is_present_phrase(rule: &str) -> bool {
    matches!(
        rule,
        "dt_at_this_time" | "dt_at_the_moment" | "dt_at_the_present_time" | "dt_at_the_minute" | "dt_at_present"
    )
}

/// In a query, a present phrase with a time mention joining it names
/// that mention's time, not the reference instant ("at this time
/// tomorrow", "at this time in 2020", "photos at this time 2 years
/// ago"), and one with a noun after `of` is no present at all ("at
/// this time of year", "at the moment of impact"). A gerund or nothing
/// after the `of` keeps the present reading ("at the present time of
/// writing"). Refuse the point while building the chart so a duration
/// cannot consume it first. Reuse the date's own context checks
/// (e.g. "may be").
pub(super) fn unqualified_present(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if let Some(a) = c.after().filter(|&a| c.joins_previous(a)) {
        if c.word(a) == "of" {
            // A noun complement after the `of` ("of year", "of impact")
            // is no present at all; a gerund ("of writing") or nothing
            // keeps the present reading. An `-ing` word the time
            // lexicon lists as a time noun ("of spring", "of morning",
            // "of evening") is such a complement, not a gerund: only
            // an `-ing` form with a stem that no time entry claims
            // counts as one.
            let complement = a + 1 < c.lexed.len() && c.joins_previous(a + 1);
            let next = if a + 1 < c.lexed.len() { c.word(a + 1) } else { "" };
            let gerund =
                next.len() > 4 && next.ends_with("ing") && ENGLISH_QUERY_TIMES.lexicon().lookup(next).is_empty();
            if complement && !gerund {
                return None;
            }
        } else {
            let qualifies = |a: usize| {
                c.chart.starting_at(a).any(|(_, n)| {
                    matches!(n.dim, DATE | HOL | MONTHD | PERIOD | DT | CLOCK)
                        && super::keep(ENGLISH_QUERY_TIMES.rules(), n, &Ctx { start: a, end: n.end as usize, ..*c })
                })
            };
            let after_word = a + 1 < c.lexed.len() && c.joins_previous(a + 1) && qualifies(a + 1);
            if qualifies(a) || after_word {
                return None;
            }
        }
    }
    super::compose::b_now(v, c)
}
