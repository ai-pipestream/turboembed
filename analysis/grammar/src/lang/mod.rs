//! Language modules, each a [`crate::Grammar`].

pub mod cjk;
pub mod en;
pub mod es;
pub mod ja;
pub mod nl;
pub mod zh;

pub mod it;

pub mod pt;

mod unit_pack;

use std::sync::OnceLock;

use crate::engine::{Entry, Grammar, Lexicon, Rule};

/// Whether these lowercased words name a day in a time lexicon.
/// A relative word needs a day after it: `volgende maandag` names a
/// day, while `volgende maand` names a month.
pub fn names_day(first: &str, next: &str) -> bool {
    use en::time as english;
    use es::time as spanish;
    use nl::time as dutch;

    let languages = [
        (en::ENGLISH_TIMES.lexicon(), [english::DAYWORD, english::WEEKDAY, english::HOLIDAY], english::RELW),
        (es::SPANISH_TIMES.lexicon(), [spanish::DAYWORD, spanish::WEEKDAY, spanish::HOLIDAY], spanish::RELW),
        (nl::DUTCH_TIMES.lexicon(), [dutch::DAYWORD, dutch::WEEKDAY, dutch::HOLIDAY], dutch::RELW),
    ];
    languages.iter().any(|(words, days, relative)| {
        words.lookup(first).iter().any(|entry| {
            days.contains(&entry.dim)
                || entry.dim == *relative
                    && (matches!(next, "day" | "día" | "dia" | "dag")
                        || words.lookup(next).iter().any(|e| days.contains(&e.dim)))
        })
    })
}

/// The lexicon kept in `cell`: made, the first time only, of a number
/// grammar's `base` entries and the entries `more` gives.
pub(crate) fn concat_lexicon<'a>(
    cell: &'a OnceLock<Lexicon>,
    base: &[Entry],
    more: impl FnOnce() -> Vec<Entry>,
) -> &'a Lexicon {
    cell.get_or_init(|| {
        let mut entries = base.to_vec();
        entries.extend(more());
        Lexicon::new(&entries)
    })
}

/// The rules kept in `cell`: made, the first time only, of `parts` in
/// order.
pub(crate) fn concat_rules(cell: &'static OnceLock<Vec<Rule>>, parts: &[&[Rule]]) -> &'static [Rule] {
    cell.get_or_init(|| parts.concat())
}

/// `rules` with each named rule built by the builder paired with its name,
/// made once in `cell`: how a query grammar reads a document rule. A name
/// that no rule has is a bug in the grammar, so it panics.
pub(crate) fn rebuild_rules(
    cell: &'static OnceLock<Vec<Rule>>,
    rules: &[Rule],
    builds: &[(&str, crate::engine::Build)],
) -> &'static [Rule] {
    cell.get_or_init(|| {
        let missing = builds.iter().find(|(name, _)| !rules.iter().any(|r| r.name == *name));
        assert!(missing.is_none(), "no rule named {:?} to rebuild", missing.map(|(name, _)| name));
        let build_of = |r: &Rule| builds.iter().find(|(name, _)| *name == r.name).map(|&(_, build)| build);
        rules.iter().map(|r| build_of(r).map_or(*r, |build| Rule { build, ..*r })).collect()
    })
}

/// A half can begin a separate count after a duration. In `un año y
/// medio millón` the year and the half million are independent. Check
/// the original text since a time window can end just before the scale.
pub fn half_starts_count(word: &str, rest: &str) -> bool {
    use crate::engine::{Grammar, fold};
    let half = word.eq_ignore_ascii_case("half");
    if !half && !word.eq_ignore_ascii_case("medio") && !word.eq_ignore_ascii_case("media") {
        return false;
    }
    let next =
        rest.trim_start_matches(|c: char| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32));
    let next = next.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    let next: String = next.chars().flat_map(char::to_lowercase).map(fold).collect();
    if half {
        matches!(next.as_str(), "a" | "an")
            || en::ENGLISH.lexicon().lookup(&next).iter().any(|e| matches!(e.dim, en::SCALE | en::DOZEN))
            || nl::DUTCH.lexicon().lookup(&next).iter().any(|e| matches!(e.dim, nl::SCALE | nl::DOZEN))
    } else {
        // In `medio ambiente`, `medio` is a noun.
        (word.eq_ignore_ascii_case("medio") && next == "ambiente")
            || es::SPANISH.lexicon().lookup(&next).iter().any(|e| matches!(e.dim, es::SCALE | es::DOZEN))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Dim;

    #[test]
    fn concat_lexicon_holds_both_parts_and_is_made_once() {
        let e = |word| Entry { word, dim: Dim(0), value: 0, flags: 0 };
        let cell = OnceLock::new();
        let lex = concat_lexicon(&cell, &[e("one")], || vec![e("km")]);
        assert_eq!(lex.lookup("one").len(), 1);
        assert_eq!(lex.lookup("km").len(), 1);
        let again = concat_lexicon(&cell, &[], || unreachable!("made once"));
        assert!(std::ptr::eq(lex, again));
    }

    #[test]
    #[should_panic(expected = "no rule named")]
    fn rebuild_rules_refuses_a_name_no_rule_has() {
        static CELL: OnceLock<Vec<Rule>> = OnceLock::new();
        let rules = &crate::lang::cjk::RULES[..1];
        rebuild_rules(&CELL, rules, &[("no such rule", rules[0].build)]);
    }

    #[test]
    fn concat_rules_keeps_the_parts_in_order_and_is_made_once() {
        static CELL: OnceLock<Vec<Rule>> = OnceLock::new();
        let (a, b) = (&crate::lang::cjk::RULES[..1], &crate::lang::cjk::RULES[1..2]);
        let all = concat_rules(&CELL, &[b, a]);
        assert_eq!(all.iter().map(|r| r.name).collect::<Vec<_>>(), [b[0].name, a[0].name]);
        assert!(std::ptr::eq(all, concat_rules(&CELL, &[])));
    }
}
