//! Language modules, each a [`crate::Grammar`].

pub mod cjk;
pub mod en;
pub mod es;
pub mod ja;
pub mod nl;
pub mod zh;

pub mod it;

pub mod pt;

mod signed_amount;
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

/// A year after a month belongs to that date. In "July 2026 $ 3"
/// the separated sign can still open a price.
pub fn month_and_year(month: &str, year: &str) -> bool {
    year.len() == 4
        && year.parse::<u16>().is_ok_and(|y| (1000..3000).contains(&y))
        && month_entries(month).next().is_some()
}

fn month_entries(month: &str) -> impl Iterator<Item = u8> + '_ {
    [
        (&en::ENGLISH_TIMES as &dyn Grammar, en::time::MONTH),
        (&es::SPANISH_TIMES, es::time::MONTH),
        (&nl::DUTCH_TIMES, nl::time::MONTH),
    ]
    .into_iter()
    .flat_map(move |(grammar, dim)| {
        grammar.lexicon().lookup(month).iter().filter(move |entry| entry.dim == dim).map(|entry| entry.value as u8)
    })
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
    month_entries(month).any(|m| turbo_analysis_layers::Date::new(2000, m, day).is_none())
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

/// `word` lowercased with accents folded, borrowed when it already
/// has that form: each character is its own one-character lowercase
/// and folds to itself.
fn folded_lower(word: &str) -> std::borrow::Cow<'_, str> {
    use crate::engine::fold;
    let plain = word.chars().all(|c| {
        let mut lower = c.to_lowercase();
        lower.next() == Some(c) && lower.next().is_none() && fold(c) == c
    });
    if plain { word.into() } else { word.chars().flat_map(char::to_lowercase).map(fold).collect::<String>().into() }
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
    let next = folded_lower(next);
    if half {
        matches!(&*next, "a" | "an")
            || en::ENGLISH.lexicon().lookup(&next).iter().any(|e| matches!(e.dim, en::SCALE | en::DOZEN))
            || nl::DUTCH.lexicon().lookup(&next).iter().any(|e| matches!(e.dim, nl::SCALE | nl::DOZEN))
    } else {
        // In `medio ambiente`, `medio` is a noun.
        (word == "medio" && next == "ambiente")
            || es::SPANISH.lexicon().lookup(&next).iter().any(|e| matches!(e.dim, es::SCALE | es::DOZEN))
    }
}

/// Whether `word`, a raw Spanish token, is an adjective that stands
/// between a count and its noun (`buenas` in `las dos buenas personas`),
/// so a query window shows the grammar the noun after it.
pub fn spanish_count_adjective(word: &str) -> bool {
    // Fold as the lexer does: a combining tilde makes `n` an `ñ`, and
    // any other combining mark is dropped with its accent.
    let mut folded = String::with_capacity(word.len());
    for c in word.chars().flat_map(char::to_lowercase) {
        match c {
            '\u{303}' if folded.ends_with('n') => {
                folded.pop();
                folded.push('ñ');
            }
            '\u{300}'..='\u{36f}' => {}
            c => folded.push(crate::engine::fold(c)),
        }
    }
    es::time::is_count_adjective(&folded)
}

/// An unambiguous currency or a unit after an English count.
pub(crate) fn english_count_unit(word: &str) -> bool {
    use en::unit::{AMBIG, CODE, CURW, DEG, NATION_ONLY, TIMEW, UWORD};
    en::unit::ENGLISH_UNITS.lexicon().lookup(word).iter().any(|e| {
        [UWORD, TIMEW, DEG].contains(&e.dim) || [CURW, CODE].contains(&e.dim) && e.flags & (AMBIG | NATION_ONLY) == 0
    })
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
    use crate::engine::Grammar;
    let next = folded_lower(next);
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

/// Whether a match ending in a half (`$5 and a half`, `€5 y medio`,
/// `€5 en een half`) holds a half that belongs to what follows, as
/// [`unit_pack::money_and_half`] asks after word money: a unit of its
/// own after the half (`a half dollars`), a count the half opens
/// (`a half dozen`, `half a liter`), a percent (`a half percent`,
/// `een half procent`, `medio por ciento`), a currency or per mille
/// sign glued after it in one paragraph, or a dash joining it to the
/// next word (`a half-hour`). Prefix money that took the half in with
/// its number must refuse that reading, so the shorter amount and the
/// half with its unit both stand.
pub(crate) fn half_ends_before_own_unit(ctx: &crate::engine::Ctx<'_>, link: &str) -> bool {
    use crate::engine::Kind;
    use turbo_unicode::category::{GeneralCategory, general_category};
    let Some(last) = ctx.end.checked_sub(1) else { return false };
    let half = ctx.word(last);
    if !matches!(half, "half" | "medio" | "media") {
        return false;
    }
    let Some(after) = ctx.after() else { return false };
    // The punctuation and the join are read once for the sign, dash
    // and percent readings of what stands after the half.
    let punct = ctx.punct(after);
    let joined = ctx.joins_previous(after);
    let sign_after = punct.is_some_and(|c| general_category(c) == GeneralCategory::Sc || c == '\u{2030}')
        && joined
        && !(after + 1 < ctx.lexed.len() && ctx.lexeme(after + 1).glued && ctx.lexeme(after + 1).kind == Kind::Numeral);
    let dash_after = punct.is_some_and(|c| general_category(c) == GeneralCategory::Pd)
        && joined
        && after + 1 < ctx.lexed.len()
        && ctx.joins_previous(after + 1)
        && ctx.lexeme(after + 1).kind != Kind::Punct;
    if sign_after || dash_after || ctx.is_punct(after, '%') && joined {
        return true;
    }
    if ctx.lexeme(after).kind != Kind::Word {
        return false;
    }
    let next = ctx.word(after);
    let percent = matches!(next, "percent" | "percents" | "percentage" | "percentages" | "procent" | "procenten")
        || next == "per" && after + 1 < ctx.lexed.len() && ctx.word(after + 1) == "cent"
        || next == "por"
            && after + 1 < ctx.lexed.len()
            && matches!(ctx.word(after + 1), "ciento" | "cien")
            && !(ctx.word(after + 1) == "cien"
                && after + 2 < ctx.lexed.len()
                && half_opens_unit(link, ctx.word(after + 2)));
    percent
        || half_opens_unit(link, ctx.raw(after))
        || half_starts_count(half, &ctx.text[ctx.lexeme(last).end as usize..])
}

/// Whether a count with a half in it (`5 y medio` in `5 y medio
/// litro`) is the count of prefix money right before it, a currency
/// sign or code ending where the count starts (`€5 y medio litro`,
/// `USD 5 and a half liter`): that count is the money's, so reading
/// it again with the unit after the half would spend it twice. The
/// money and the half with its unit are the two amounts there.
///
/// A code opens money here only in capitals, as a word that merely
/// spells one opens none: `all 5 and a half liters` is 5.5 liters.
/// A sign or code right after a count closes the amount before it, so
/// the count after it is free: `20€ 2 y medio litros` is 20 euros and
/// 2.5 liters, `20 USD 2 and a half liters` 20 dollars and 2.5
/// liters, and a count in words closes it the same way (`ten $ 2
/// and a half liters`). Only a count glued to a sign that stands
/// apart from that count is still that sign's: `$20 $2 and a half
/// liters`.
pub(crate) fn half_count_is_prefix_money(ctx: &crate::engine::Ctx<'_>) -> bool {
    use crate::engine::Kind;
    use turbo_unicode::category::{GeneralCategory, general_category};
    // A count with no half in it is never this money's, whatever
    // stands before it, so the sign, code and count-before checks
    // below run only for a count that holds one.
    if !(ctx.start + 1..ctx.end).any(|i| matches!(ctx.word(i), "half" | "medio" | "media")) {
        return false;
    }
    let Some(before) = ctx.before() else { return false };
    let sign = ctx.punct(before).is_some_and(|c| general_category(c) == GeneralCategory::Sc);
    let coded = ctx.lexeme(before).kind == Kind::Word
        && !ctx.raw(before).chars().any(turbo_unicode::props::lowercase)
        && crate::unit::currency::CODES.binary_search_by(|(code, _)| (*code).cmp(ctx.word(before))).is_ok();
    if !sign && !coded {
        return false;
    }
    // The letters of a nation dollar (`US$`, `C$`) open with their sign.
    let lettered = sign && ctx.lexeme(before).glued && before > 0 && ctx.lexeme(before - 1).kind == Kind::Word;
    let opener = if lettered { before - 1 } else { before };
    // A count ending where the sign or code starts closes its amount
    // there, in digits or in words: the last word of a spelled count
    // is a number word (`ten`, `veinte`, `tien`, the `five` of
    // `twenty five`), which the three number lexicons share dims for.
    let spelled_count = opener > 0 && {
        let word = ctx.word(opener - 1);
        [&en::ENGLISH as &dyn Grammar, &es::SPANISH, &nl::DUTCH]
            .iter()
            .any(|g| g.lexicon().lookup(word).iter().any(|e| e.dim.0 <= 5))
    };
    let count_before = opener > 0 && (ctx.lexeme(opener - 1).kind == Kind::Numeral || spelled_count);
    let closes_amount = count_before && !(ctx.lexeme(ctx.start).glued && !ctx.lexeme(opener).glued);
    !closes_amount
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
