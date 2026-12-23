//! Language modules, each a [`crate::Grammar`].

pub mod cjk;
pub mod en;
pub mod es;
pub mod ja;
pub mod nl;
pub mod zh;

pub mod it;

pub mod pt;

pub(crate) mod unit_pack;
mod whole_count;

pub use unit_pack::{negation_word, scale_power};

use std::sync::OnceLock;

use crate::engine::{Entry, Grammar, Lexicon, Rule};

/// Whether a lowercased season and optional link can qualify a year.
/// A query may see a bare year even when the season's language is inactive.
pub fn season_before_year(word: &str, link: Option<&str>) -> bool {
    [
        (&en::ENGLISH_TIMES as &dyn Grammar, en::time::SEASON, "of"),
        (&es::SPANISH_TIMES, es::time::SEASON, "de"),
        (&nl::DUTCH_TIMES, nl::time::SEASON, "van"),
    ]
    .into_iter()
    .any(|(grammar, dim, connector)| {
        link.is_none_or(|w| w.eq_ignore_ascii_case(connector))
            && grammar.lexicon().lookup(word).iter().any(|entry| entry.dim == dim)
    })
}

/// The day number in a word of digits with an optional ordinal suffix.
/// The grammar glues any of the four English suffixes to digits (`31st`,
/// `31th`), and Dutch spells `31e` and `31ste`; without a year only day
/// 30 and 31 can be impossible for a named month. Spelled-out days and
/// other words are no day number here.
fn ordinal_day_number(word: &str) -> Option<u8> {
    let digits = word.bytes().take_while(|b| b.is_ascii_digit()).count();
    let suffix = &word[digits..];
    let ordinal = suffix.is_empty()
        || suffix.eq_ignore_ascii_case("st")
        || suffix.eq_ignore_ascii_case("nd")
        || suffix.eq_ignore_ascii_case("rd")
        || suffix.eq_ignore_ascii_case("th")
        || suffix.eq_ignore_ascii_case("ste")
        || suffix.eq_ignore_ascii_case("e");
    if digits == 0 || digits > 2 || !ordinal {
        return None;
    }
    word[..digits].parse().ok()
}

/// The day number in spelled words: a tens word (`thirty`) plus an
/// optional unit (`first` or `one`), and whether the unit was used.
/// Other words are no spelled day.
pub fn spelled_day_number(tens: &str, unit: Option<&str>) -> Option<(u8, bool)> {
    let lexicon = en::ENGLISH_TIMES.lexicon();
    let (tens, tens_word) = (lexicon.lookup(tens).iter().find(|e| e.dim == en::TENS)?.value, tens);
    let unit = unit.filter(|&u| u != tens_word).and_then(|u| {
        lexicon
            .lookup(u)
            .iter()
            .find(|e| matches!(e.dim, en::ORD_WORD | en::INT) && (1..=9).contains(&e.value))
            .map(|e| e.value)
    });
    let day = u8::try_from(tens + unit.unwrap_or(0)).ok()?;
    (20..=31).contains(&day).then_some((day, unit.is_some()))
}

/// Whether a word is only an ordinal suffix, the spaced half of a digit
/// ordinal (`31 st`): digits and suffix arrived as separate tokens.
pub fn is_ordinal_suffix(word: &str) -> bool {
    ["st", "nd", "rd", "th"].iter().any(|suffix| word.eq_ignore_ascii_case(suffix))
}

/// Whether two words spell day 31 (`thirty first`), the only day of two
/// spaced words that a month can lack in every year.
pub fn is_thirty_first(tens: &str, unit: &str) -> bool {
    tens.eq_ignore_ascii_case("thirty") && unit.eq_ignore_ascii_case("first")
}

/// A day number the named month cannot hold in any year. Use the time
/// lexicons' lowercase month spellings, including their abbreviations.
/// February 29 without a year can still resolve to the next leap day.
pub fn impossible_month_day(month: &str, day: &str) -> bool {
    let Some(day) = ordinal_day_number(day) else { return false };
    if !(30..=31).contains(&day) {
        // Day 29 can still leap; larger days keep their historical
        // reading (`through july 45 reports` counts reports, not days).
        return false;
    }
    [
        (&en::ENGLISH_TIMES as &dyn Grammar, en::time::MONTH),
        (&es::SPANISH_TIMES, es::time::MONTH),
        (&nl::DUTCH_TIMES, nl::time::MONTH),
    ]
    .iter()
    .any(|(grammar, dim)| {
        grammar
            .lexicon()
            .lookup(month)
            .iter()
            .any(|entry| entry.dim == *dim && turbo_analysis_layers::Date::new(2000, entry.value as u8, day).is_none())
    })
}

/// Whether the match is a word joined by one sign to a day the month
/// before it cannot hold: the dash of `April 31-May 2` ends that day and
/// is no part of a code (`555-May 2`).
pub(crate) fn follows_impossible_day(c: &crate::engine::Ctx<'_>) -> bool {
    c.start >= 3
        && c.lexeme(c.start).kind == crate::engine::Kind::Word
        && c.joins_previous(c.start - 2)
        && impossible_month_day(c.word(c.start - 3), c.word(c.start - 2))
}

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

/// The base unit, multiplier and numeral style used for a lowercased
/// duration word. The three time lexicons use the same unit encoding.
/// Look in the phrase's language first, since `min` belongs to all
/// three lexicons. Without a language cue, try English first.
/// A counted range must apply the multiplier before asking whether
/// the duration is exact: half a decade is five years.
pub fn counted_time_unit(
    word: &str,
    language: Option<&str>,
) -> Option<(crate::time::Unit, i32, crate::engine::NumeralStyle)> {
    let folded: String;
    let word = if word.is_ascii() {
        word
    } else {
        folded = word.chars().map(crate::engine::fold).collect();
        &folded
    };
    let en = (&en::ENGLISH_TIMES as &dyn Grammar, en::time::UNIT);
    let es = (&es::SPANISH_TIMES as &dyn Grammar, es::time::UNIT);
    let nl = (&nl::DUTCH_TIMES as &dyn Grammar, nl::time::UNIT);
    let languages = match language {
        Some("es") => [es, en, nl],
        Some("nl") => [nl, en, es],
        _ => [en, es, nl],
    };
    languages.into_iter().find_map(|(grammar, dim)| {
        let e = grammar.lexicon().lookup(word).iter().find(|e| e.dim == dim)?;
        let (unit, times) = en::time::duration::unit_of(&crate::Value::Term { value: e.value, flags: e.flags })?;
        Some((unit, times, grammar.style()))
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
/// One line break after the half reads as a space, as it does inside a
/// grammar mention; a paragraph break starts nothing.
pub fn half_starts_count(word: &str, rest: &str) -> bool {
    use crate::engine::{Grammar, fold};
    // The half folds as the lexer folds it, so a raw query token with
    // an accent, composed or decomposed (`média`, `me` + U+0301 +
    // `dio`), counts as the plain spelling at every caller.
    let word: String =
        word.chars().flat_map(char::to_lowercase).filter(|c| !('\u{300}'..='\u{36f}').contains(c)).map(fold).collect();
    let half = word == "half";
    if !half && word != "medio" && word != "media" {
        return false;
    }
    let run = rest.len() - rest.trim_start().len();
    let next = if crate::engine::paragraph_break_in(&rest[..run]) { "" } else { &rest[run..] };
    let next = next.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    let next: String = next.chars().flat_map(char::to_lowercase).map(fold).collect();
    if half {
        matches!(next.as_str(), "a" | "an")
            || en::ENGLISH.lexicon().lookup(&next).iter().any(|e| matches!(e.dim, en::SCALE | en::DOZEN))
            || nl::DUTCH.lexicon().lookup(&next).iter().any(|e| matches!(e.dim, nl::SCALE | nl::DOZEN))
    } else {
        // In `medio ambiente`, `medio` is a noun.
        (word == "medio" && next == "ambiente")
            || es::SPANISH.lexicon().lookup(&next).iter().any(|e| matches!(e.dim, es::SCALE | es::DOZEN))
    }
}

/// Whether a lowercase, folded word sizes a length of one second, as in
/// English `a full second` and `an entire second` or Spanish `un solo
/// segundo`. After an indefinite article the word for the second stays
/// the unit across such an adjective and names no day. The query's time
/// windows use the same words to keep the article in the window.
pub fn sizes_a_second(word: &str) -> bool {
    matches!(
        word,
        "breve"
            | "brief"
            | "entire"
            | "extra"
            | "free"
            | "full"
            | "good"
            | "idle"
            | "lone"
            | "long"
            | "mero"
            | "mere"
            | "quick"
            | "short"
            | "single"
            | "solid"
            | "solo"
            | "spare"
            | "split"
            | "unico"
            | "whole"
    )
}

/// An unambiguous currency or a unit after an English count.
pub(crate) fn english_count_unit(word: &str) -> bool {
    use en::unit::{AMBIG, CODE, CURW, DEG, NATION_ONLY, TIMEW, UWORD};
    en::unit::ENGLISH_UNITS.lexicon().lookup(word).iter().any(|e| {
        [UWORD, TIMEW, DEG].contains(&e.dim) || [CURW, CODE].contains(&e.dim) && e.flags & (AMBIG | NATION_ONLY) == 0
    })
}

/// Whether the word after a half is the half's own unit, by the unit
/// words of the joining word's language: `liter` after `and a half`,
/// `litro` after `y medio`, `liter` after `en een half`. The half is an
/// amount, so an English unit word stands after it though it is also a
/// common word (`cup`, `yard`). Other words with another sense are no
/// units: the `in` of `3 meters and a half in length` and of `3 km y
/// medio in length` is no inch, the `all` of `and a half all told` no
/// currency code, the `of` after an English half not the Spanish `ºF`,
/// and the `o` of `3 km y medio o más` no degree sign. A Spanish half
/// before a noun it heads is that noun's too, though the noun is no unit:
/// `5 euros y medio ambiente`, `80 euros y media pensión`.
pub fn half_opens_unit(link: &str, next: &str) -> bool {
    use crate::engine::{Grammar, fold};
    let next: String = next.chars().flat_map(char::to_lowercase).map(fold).collect();
    let packed = |units: &dyn Grammar| {
        !unit_pack::needs_degree_sign(&next)
            && units.lexicon().lookup(&next).iter().any(|e| e.dim.0 >= unit_pack::NUMBER_DIMS)
    };
    if link.eq_ignore_ascii_case("and") {
        english_count_unit(&next)
    } else if link.eq_ignore_ascii_case("y") {
        // The Spanish pack lists the inch sign `in`. After a half it is
        // the English word of a mixed query: `3 km y medio in 3 days`.
        (next != "in" && packed(&es::unit::SPANISH_UNITS)) || es::unit::half_heads_noun(&next)
    } else {
        link.eq_ignore_ascii_case("en") && packed(&nl::DUTCH_UNITS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Dim;

    #[test]
    fn an_accented_half_starts_a_count_as_the_plain_spelling_does() {
        for word in ["media", "média", "me\u{301}dia", "MEDIA"] {
            assert!(half_starts_count(word, " docena"), "{word:?}");
            assert!(half_starts_count(word, "\ndocena"), "{word:?} across a break");
            assert!(!half_starts_count(word, "\n\ndocena"), "{word:?} across a paragraph");
        }
        for word in ["medio", "médio", "me\u{301}dio"] {
            assert!(half_starts_count(word, " millón"), "{word:?}");
            assert!(half_starts_count(word, "\nmillón"), "{word:?} across a break");
            assert!(half_starts_count(word, " ambiente"), "{word:?} heads a noun");
        }
        assert!(half_starts_count("HALF", "\na dozen"));
        assert!(!half_starts_count("medium", " docena"));
    }

    #[test]
    fn duration_words_supply_their_base_units_scale_and_numeral_style() {
        use crate::time::Unit;
        for (word, base, scale, comma) in [
            ("decades", Unit::Year, 10, false),
            ("décadas", Unit::Year, 10, true),
            ("semestres", Unit::Month, 6, true),
            ("eeuwen", Unit::Year, 100, true),
            ("kwartier", Unit::Minute, 15, true),
            ("weekend", Unit::Weekend, 1, false),
        ] {
            let (unit, times, style) = counted_time_unit(word, None).unwrap();
            assert_eq!((unit, times, style.decimal_comma), (base, scale, comma), "{word}");
        }
        for lang in ["en", "es", "nl"] {
            let (_, _, style) = counted_time_unit("min", Some(lang)).unwrap();
            assert_eq!(style.decimal_comma, lang != "en");
        }
        assert!(counted_time_unit("reports", None).is_none());
    }

    #[test]
    fn the_word_after_a_half_is_a_unit_in_the_joining_words_language() {
        for (link, next, want) in [
            ("and", "liter", true),
            ("AND", "Liters", true),
            ("and", "hour", true),
            ("and", "dollars", true),
            ("and", "degrees", true),
            ("and", "in", false),
            ("and", "of", false),
            ("and", "cups", true),
            ("and", "pound", true),
            ("and", "all", false),
            ("and", "won", false),
            ("and", "bn", false),
            ("and", "litro", false),
            ("and", "two", false),
            ("y", "litro", true),
            ("Y", "LIBRA", true),
            ("y", "año", true),
            ("y", "hora", true),
            ("y", "o", false),
            ("y", "in", false),
            ("Y", "IN", false),
            ("y", "pie", true),
            ("y", "of", false),
            ("y", "liter", false),
            ("y", "dos", false),
            ("y", "ambiente", true),
            ("Y", "PENSIÓN", true),
            ("y", "ambientes", false),
            ("and", "ambiente", false),
            ("en", "ambiente", false),
            ("en", "liter", true),
            ("en", "ons", true),
            ("en", "uur", true),
            ("en", "in", false),
            ("en", "litro", false),
            ("en", "twee", false),
            ("or", "liter", false),
            ("o", "litro", false),
        ] {
            assert_eq!(half_opens_unit(link, next), want, "{link} {next}");
        }
    }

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
