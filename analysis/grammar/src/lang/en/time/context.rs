//! Context for ambiguous English time expressions.

use super::{
    CLOCK, Ctx, DATE, DT, DTP, ENGLISH_QUERY_TIMES, Grammar, HOL, Kind, MODED, MONTHD, Node, PARTD, PERIOD, RANGE,
    Rule, SET, TRANGE, Value,
};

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

// Words the adverb `at present` stands before. Any other word joined to
// it is the noun its `present` describes: `at present value`.
#[rustfmt::skip]
const AFTER_ADVERB: &[&str] = &[
    "a", "about", "across", "all", "also", "although", "among", "an", "and", "any", "anybody", "anyone", "anything",
    "are", "around", "as", "at", "because", "but", "by", "can", "could", "do", "does", "everybody", "everyone",
    "everything", "for", "from", "has", "have", "he", "how", "however", "i", "if", "in", "inside", "into", "is", "it",
    "its", "must", "my", "near", "no", "nobody", "none", "not", "nothing", "on", "only", "or", "our", "outside", "over",
    "per", "shall", "she", "should", "so", "some", "somebody", "someone", "something", "than", "that", "the", "their",
    "there", "these", "they", "this", "those", "though", "through", "to", "under", "we", "what", "when", "where", "which",
    "while", "who", "why", "will", "with", "within", "without", "would", "you", "your",
];

// Nouns `time` heads a compound with: `at this time zone`.
const TIME_COMPOUNDS: &[&str] = &[
    "frame",
    "frames",
    "interval",
    "intervals",
    "limit",
    "limits",
    "period",
    "periods",
    "point",
    "points",
    "range",
    "ranges",
    "scale",
    "scales",
    "slot",
    "slots",
    "span",
    "spans",
    "stamp",
    "stamps",
    "step",
    "steps",
    "window",
    "windows",
    "zone",
    "zones",
];

/// Whether lexeme `a`, joined to the phrase, makes its last word part
/// of a noun phrase: the adjective of "at present value" and "at
/// present-day prices" (the adverb stands only before a function
/// word), or the head of "at this time zone".
fn opens_a_noun_phrase(c: &Ctx<'_>, a: usize) -> bool {
    let last = c.word(c.end - 1);
    if c.lexeme(a).kind != Kind::Word {
        // A hyphenated compound of the last word (`time-slot`,
        // `moment-to-moment`, `present-day`) is one noun phrase.
        return c.is_punct(a, '-') && c.lexeme(a).glued && c.lexed.lexemes.get(a + 1).is_some_and(|l| l.glued);
    }
    match last {
        "present" => !AFTER_ADVERB.contains(&c.word(a)),
        "time" => TIME_COMPOUNDS.contains(&c.word(a)),
        _ => false,
    }
}

/// Whether a time mention that stands in its context starts at lexeme
/// `at` and, with `end`, closes there. A recurrence counts: "at this
/// time every day" names that hour of each day, not the reference
/// instant. A day with a part of the day, a part alone, and a ranged
/// or modified mention count as a whole day does.
fn time_at(c: &Ctx<'_>, at: usize, end: Option<usize>) -> bool {
    c.chart.starting_at(at).any(|(_, n)| {
        matches!(n.dim, DATE | HOL | MONTHD | PERIOD | DT | DTP | CLOCK | PARTD | SET | RANGE | TRANGE | MODED)
            && end.is_none_or(|end| n.end as usize == end)
            && super::keep(ENGLISH_QUERY_TIMES.rules(), n, &Ctx { start: at, end: n.end as usize, ..*c })
    })
}

/// Whether a time stands right behind lexeme `a`, with one article at
/// most between the two: "in the 1990s", "until friday".
fn time_behind(c: &Ctx<'_>, a: usize) -> bool {
    let joined = |at: usize| at < c.lexed.len() && c.joins_previous(at);
    joined(a + 1) && (time_at(c, a + 1, None) || c.word(a + 1) == "the" && joined(a + 2) && time_at(c, a + 2, None))
}

/// Whether a range starts at the present phrase that `c` covers: "at the
/// minute until friday", "between at this time and friday". The time
/// behind it ends the range and does not qualify the phrase.
fn starts_a_range(c: &Ctx<'_>) -> bool {
    let Some(next) = c.after().filter(|&a| c.joins_previous(a)) else { return false };
    if c.word(next) == "and" {
        return c.before().is_some_and(|b| c.word(b) == "between") && time_behind(c, next);
    }
    let a = next + usize::from(c.word(next) == "up");
    a < c.lexed.len() && super::opens_range_end(c, a) && time_behind(c, a)
}

/// Whether `node` stands as far as a present phrase in it goes. The
/// chart holds the earlier nodes only once it is whole, so the selection
/// asks this where [`unqualified_present`] asks about the words after.
///
/// A phrase of the `at` family right after a time names that time, as
/// it does in the other order: "tomorrow at this time", "last year at
/// this time". A range from there starts at that time too, not at the
/// reference instant: "last year at this time until friday". Before a
/// range word the phrase stands in its range, or beside the bound that
/// the word opens ([`opens_a_bound`]). Only "at the minute" always says
/// now there, and reads as `now` does.
pub(super) fn present_stands(rules: &[Rule], node: &Node, c: &Ctx<'_>) -> bool {
    let rule = |n: &Node| if n.dim == DT { super::rule_name(rules, n) } else { "" };
    let says_now = |name: &str| matches!(name, "dt_right_now" | "dt_at_the_minute");
    let after_a_time = || c.joins_previous(c.start) && (0..c.start).any(|start| time_at(c, start, Some(c.start)));
    let name = rule(node);
    if is_present_phrase(name) {
        return !after_a_time() && (says_now(name) || !starts_a_range(c) || opens_a_bound(rules, c));
    }
    if node.dim != RANGE {
        return true;
    }
    let first = c.start + usize::from(matches!(c.word(c.start), "from" | "between"));
    let mut phrases = c.chart.starting_at(first).map(|(_, n)| (rule(n), n.end as usize));
    phrases.find(|(name, _)| says_now(name) || is_present_phrase(name)).is_none_or(|(name, end)| {
        let names_that_time = first == c.start && !says_now(name) && after_a_time();
        !names_that_time && !cuts_its_end(rules, end + 1, c)
    })
}

/// Whether the range that `c` covers, its end written from lexeme `from`
/// on, takes only the front of that end: the hour of "right now until
/// 6pm tomorrow", the day of "right now until friday at 5pm". The rest
/// would be a filter of its own that contradicts the range. Without the
/// range the end keeps its whole bound ("until 6pm tomorrow"), as it
/// does after `now`.
fn cuts_its_end(rules: &[Rule], from: usize, c: &Ctx<'_>) -> bool {
    (from..c.end).any(|at| {
        c.chart.starting_at(at).any(|(_, n)| {
            let end = n.end as usize;
            matches!(n.dim, DT | DTP) && end > c.end && super::keep(rules, n, &Ctx { start: at, end, ..*c })
        })
    })
}

/// Whether the time behind the present phrase that `c` covers is a bound
/// of its own: "at the moment until 6pm tomorrow", "at this time up until
/// friday". Where no range takes the whole of it, the phrase stands beside
/// it, as `now` does. The end after `to` is no bound but a time that is
/// never the present ("at the moment to 6pm tomorrow"), and neither is one
/// with a modifier that the bound does not take in ("until around friday
/// at 5pm" reads "around friday at 5pm"). A part of the end is still the
/// end of a bound: "until late tomorrow", "up until the end of the month".
fn opens_a_bound(rules: &[Rule], c: &Ctx<'_>) -> bool {
    let Some(next) = c.after().filter(|&a| c.joins_previous(a)) else { return false };
    let a = next + usize::from(c.word(next) == "up");
    let kept =
        |at: usize, n: &Node| n.dim == MODED && super::keep(rules, n, &Ctx { start: at, end: n.end as usize, ..*c });
    let outside_the_bound = |(_, n): (_, &Node)| {
        kept(a + 1, n) && !c.chart.starting_at(a).any(|(_, bound)| bound.end >= n.end && kept(a, bound))
    };
    a < c.lexed.len()
        && matches!(c.word(a), "until" | "till" | "til")
        && time_behind(c, a)
        && !c.chart.starting_at(a + 1).any(outside_the_bound)
}

/// In a query, a present phrase with a time mention joining it names
/// that mention's time, not the reference instant ("at this time
/// tomorrow", "at this time in 2020", "photos at this time 2 years
/// ago"), unless a range starts at the phrase ([`starts_a_range`]). One
/// with a noun after `of` is no present at all ("at this time of year",
/// "at the moment of impact"). A gerund or no
/// complement after the `of` keeps the present reading ("at the present
/// time of writing"). A word the phrase's last word forms a noun phrase with
/// is no present either ("at present value", "at this time zone"), and
/// neither is the head of a `when` clause, which names that clause's
/// time ("at the moment when it broke").
/// Refuse the point while building the chart so a duration cannot
/// consume it first. Reuse the date's own context checks (e.g. "may
/// be").
pub(super) fn unqualified_present(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if let Some(a) = c.after().filter(|&a| c.joins_previous(a)) {
        if c.word(a) == "of" {
            // A noun complement after the `of` ("of year", "of impact")
            // is no present at all; a gerund ("of writing") or no
            // complement keeps the present reading. An `-ing` word the
            // time lexicon lists as a time noun ("of spring", "of
            // morning", "of evening") is such a complement, not a
            // gerund: only an `-ing` form with a stem that no time
            // entry claims counts as one.
            let complement = a + 1 < c.lexed.len() && c.joins_previous(a + 1);
            let next = if a + 1 < c.lexed.len() { c.word(a + 1) } else { "" };
            let pronoun = matches!(
                next,
                "something"
                    | "anything"
                    | "nothing"
                    | "everything"
                    | "someone"
                    | "anyone"
                    | "everyone"
                    | "somebody"
                    | "anybody"
                    | "everybody"
            );
            let gerund = !pronoun
                && next.len() > 4
                && next.ends_with("ing")
                && ENGLISH_QUERY_TIMES.lexicon().lookup(next).is_empty();
            if complement && !gerund {
                return None;
            }
        } else {
            // Every phrase here but the adverb `at present` ends in a noun.
            let heads_a_clause = c.word(c.end - 1) != "present" && c.word(a) == "when";
            // `and`, `or`, a comma and a semicolon open another time and
            // qualify nothing: "at the minute and friday".
            let lists = matches!(c.word(a), "and" | "or") || c.is_punct(a, ',') || c.is_punct(a, ';');
            let behind = !lists && time_behind(c, a);
            let qualified = opens_a_noun_phrase(c, a) || time_at(c, a, None) || behind || heads_a_clause;
            if qualified && !starts_a_range(c) {
                return None;
            }
        }
    }
    super::compose::b_now(v, c)
}
