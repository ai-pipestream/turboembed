//! Unit, relation, conjunction, and rule tables for [`super::drop_refused_shifts`].

use turbo_analysis::Span;
use turbo_grammar::engine::paragraph_break_in;

use crate::lang_model::{is_despues, with_lowercase};

use super::super::written_amounts::{is_vulgar, joins_words};

/// How many words one part of a length can take after its amount: `1.5
/// business days`, `1,5 días hábiles`.
pub(super) const MAX_PART_WORDS: usize = 3;

pub(in crate::extract) fn is_ago(lower: &str) -> bool {
    matches!(lower, "ago" | "geleden")
}

pub(in crate::extract) fn is_relation(lower: &str) -> bool {
    is_ago(lower)
        || matches!(lower, "after" | "before" | "from" | "antes" | "na" | "voor" | "vanaf")
        || is_despues(lower)
}

/// A word between a relation and its day: `después de hoy`, `after the
/// 2026-07-01`, `después de la navidad`.
pub(in crate::extract) fn is_relation_link(lower: &str) -> bool {
    matches!(lower, "de" | "del" | "the" | "el" | "la" | "het")
}

/// The first word of an English or Dutch weekend filter with no
/// determiner of its own: `weekend` in `after the long weekend`, not
/// `this weekend`.
pub(super) fn is_weekend_noun(lower: &str) -> bool {
    matches!(lower, "weekend" | "weekends")
}

/// In `after the day after tomorrow` the second `after` belongs to
/// the date. Find the relation just before that date.
pub(super) fn outer_relation(src: &str, toks: &[Span], inner: usize) -> Option<usize> {
    let word = |k: usize| &src[toks[k].range()];
    let day = inner.checked_sub(1)?;
    let last = toks.get(inner + 1)?;
    if !word(day).eq_ignore_ascii_case("day")
        || !((word(inner).eq_ignore_ascii_case("after") && src[last.range()].eq_ignore_ascii_case("tomorrow"))
            || (word(inner).eq_ignore_ascii_case("before") && src[last.range()].eq_ignore_ascii_case("yesterday")))
    {
        return None;
    }
    let before = day.checked_sub(1)?;
    let outer = if word(before).eq_ignore_ascii_case("the") { before.checked_sub(1)? } else { before };
    let connected = (outer..=inner).all(|i| joins_words(&src[toks[i].end as usize..toks[i + 1].start as usize]));
    (connected && with_lowercase(word(outer), is_relation)).then_some(outer)
}

/// Whether `gap` holds only whitespace, commas and dashes, so no sentence
/// ends in it. One line break is part of a phrase, as in a grammar
/// mention; `phrase_before` and `joins_parts` refuse a paragraph break.
pub(in crate::extract) fn joins_phrase(gap: &str) -> bool {
    gap.chars().all(|c| c.is_whitespace() || c == ',' || turbo_unicode::props::dash(c))
}

/// A conjunction joins two parts of a length only if the words
/// on both sides belong to the same sentence and paragraph.
pub(super) fn joins_parts(src: &str, toks: &[Span], k: usize) -> bool {
    if k == 0 || k + 1 >= toks.len() {
        return false;
    }
    (k - 1..=k).all(|i| {
        let gap = &src[toks[i].end as usize..toks[i + 1].start as usize];
        // In “and ½ years” the amount sits in the gap before the unit.
        let lead = if i == k { gap.trim_end().strip_suffix(is_vulgar).unwrap_or(gap) } else { gap };
        joins_phrase(lead) && !paragraph_break_in(gap)
    })
}

#[test]
fn conjunction_before_a_fraction_symbol() {
    // A fraction symbol has no word span of its own. One line break joins
    // as a space does, and a paragraph break on either side does not.
    #[rustfmt::skip]
    let cases = [
        (" ½ ", true), (" ⅓ ", true), (" ¼ ", true), ("\n½ ", true), (" ½\n", true),
        (". ½ ", false), ("\n\n½ ", false), (" ½\n\n", false), (" ½! ", false),
    ];
    for (gap, joins) in cases {
        let src = format!("month and{gap}years");
        let end = src.len() as u32;
        let words = [Span::new(0, 5), Span::new(6, 9), Span::new(end - 5, end)];
        assert_eq!(joins_parts(&src, &words, 1), joins, "{src:?}");
    }
}

/// The last word of a length of time, in English, Spanish or Dutch.
pub(crate) fn is_unit(lower: &str) -> bool {
    is_clock_unit(lower) || is_day_unit(lower)
}

/// `lower` as the accent fold of a folding grammar reads it: every
/// combining mark in U+0300..=U+036F drops, except a tilde after `n`,
/// which composes to `ñ`, and a letter written with its accent loses it
/// (`dág` and `da\u{301}g` are `dag`, `día` is `dia`); `ñ` stays a letter
/// of its own. The unit lists hold folded spellings, so a unit matches
/// the way the lexer read it whether its accent is composed or not; a
/// mark never cuts the word before the check.
pub(super) fn fold_word(lower: &str) -> std::borrow::Cow<'_, str> {
    if lower.is_ascii() {
        return lower.into();
    }
    let mut folded = String::with_capacity(lower.len());
    for c in lower.chars() {
        if ('\u{300}'..='\u{36f}').contains(&c) {
            if c == '\u{303}' && folded.ends_with('n') {
                folded.pop();
                folded.push('ñ');
            }
            continue;
        }
        folded.push(turbo_grammar::engine::fold(c));
    }
    folded.into()
}

/// `test` on `token` in lowercase after [`fold_word`]: the words of a
/// half tail match as the lexer read them (`én` as `en`, `hálf` as
/// `half`, `gele\u{301}den` as `geleden`).
pub(super) fn with_folded<R>(token: &str, test: impl FnOnce(&str) -> R) -> R {
    with_lowercase(token, |lower| test(&fold_word(lower)))
}

#[test]
fn a_unit_matches_in_every_accented_spelling() {
    // Composed and combining accents fold alike; `ñ` is a letter.
    for (word, folded) in [
        ("dág", "dag"),
        ("da\u{301}g", "dag"),
        ("däg", "dag"),
        ("da\u{308}g", "dag"),
        ("d\u{300}ag", "dag"),
        ("día", "dia"),
        ("di\u{301}a", "dia"),
        ("año", "año"),
        ("an\u{303}o", "año"),
        ("ano", "ano"),
        ("én", "en"),
        ("gele\u{301}den", "geleden"),
        ("week", "week"),
    ] {
        assert_eq!(fold_word(word), folded, "{word:?}");
    }
    for unit in ["día", "días", "años", "década", "décadas", "hábil", "hábiles", "wéék", "máánden", "jáár"]
    {
        assert!(is_day_unit(unit), "{unit:?}");
    }
    for unit in ["úur", "u\u{301}ur", "minúten", "hóra"] {
        assert!(is_clock_unit(unit) && !is_day_unit(unit), "{unit:?}");
    }
    assert!(!is_unit("ano") && !is_unit("dagé") && !is_unit("ñia"));
}

#[rustfmt::skip]
fn is_clock_unit(lower: &str) -> bool {
    matches!(
        fold_word(lower).as_ref(),
        "second" | "seconds" | "sec" | "secs" | "minute" | "minutes" | "min" | "mins" | "hour" | "hours" | "hr" | "hrs"
            | "night" | "nights" | "segundo" | "segundos" | "seg" | "segs" | "minuto" | "minutos" | "hora" | "horas"
            | "hra" | "hras" | "hs" | "seconde" | "seconden" | "minuut" | "minuten" | "kwartier" | "kwartieren" | "uur" | "uren"
    )
}

/// A second in English, Spanish or Dutch: the clock unit whose fraction
/// comes to no whole second, so the grammar moves a clock by it only to
/// the second it lands in.
pub(super) fn is_second_unit(lower: &str) -> bool {
    matches!(
        lower,
        "second" | "seconds" | "sec" | "secs" | "segundo" | "segundos" | "seg" | "segs" | "seconde" | "seconden"
    )
}

/// The signs a run before a value can hold: ASCII `=`, `!`, `<`, `>`,
/// the equality and inequality signs beyond ASCII and their fullwidth
/// forms.
const SIGNS: [char; 17] = [
    '=', '!', '<', '>', '\u{2260}', '\u{2261}', '\u{2262}', '\u{2264}', '\u{2265}', '\u{2266}', '\u{2267}', '\u{2a7d}',
    '\u{2a7e}', '\u{ff01}', '\u{ff1c}', '\u{ff1d}', '\u{ff1e}',
];

/// The signs of [`SIGNS`] that state or bound the value after them
/// wherever they stand. ASCII `<`, `>` and `!` are left out: alone they
/// can open a tag, a quote or an arrow, or end a sentence.
const STATING: [char; 13] = [
    '=', '\u{2260}', '\u{2261}', '\u{2262}', '\u{2264}', '\u{2265}', '\u{2266}', '\u{2267}', '\u{2a7d}', '\u{2a7e}',
    '\u{ff1c}', '\u{ff1d}', '\u{ff1e}',
];

/// Whether an equality or inequality sign ends `before` on its last
/// line: a run of [`SIGNS`] holding an equals sign (`=`, `==`, `!=`,
/// `=<`, fullwidth `\u{ff1d}`), another sign beyond ASCII (`\u{2260}`,
/// `\u{2261}`, fullwidth `\u{ff1c}`), or `<>`. The sign states the value
/// after it, so a length there is no move (`= 1.5 secs after 5pm`, `!=
/// 1.5 secs after 5pm`).
pub(super) fn ends_in_equality_sign(before: &str) -> bool {
    let line =
        before.trim_end_matches(|c: char| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32));
    let run = &line[line.trim_end_matches(SIGNS).len()..];
    run.contains(STATING) || run.ends_with("<>")
}

/// Whether lowercase words before a length end in a word that states
/// it as a value: `equals`, `equal to`, Spanish `igual a`, Dutch
/// `gelijk aan`, as an equals sign does.
pub(super) fn ends_in_equality_word(words: &[&str]) -> bool {
    matches!(words, [.., "equals"] | [.., "equal", "to"] | [.., "igual", "a"] | [.., "gelijk", "aan"])
}

/// Whether lowercase words before a length end in the link of a range
/// of lengths: `to` or Spanish `a` right after an amount or a unit
/// (`0.5 secs to 1.5 secs`, `de 0,5 a 1,5 segundos`). The length is one
/// end of the range, a value of its own.
pub(super) fn ends_in_range_link(words: &[&str]) -> bool {
    matches!(words, [.., end, "to" | "a"] if is_unit(end) || end.starts_with(|c: char| c.is_ascii_digit()))
}

/// A word that only stresses a value already stated: `= exactly 1.5
/// secs`, `= exactamente`, `= precies`. Alone it states nothing.
pub(super) fn is_exact_word(lower: &str) -> bool {
    matches!(lower, "exactly" | "precisely" | "exactamente" | "precisamente" | "precies" | "exact")
}

/// Whether lowercase words before a length end in a limit or a bound
/// that no comparison rule reads with a move: `until`, `hasta`, Dutch
/// `tot`, `minstens`, `hooguit`, `ten minste`, `op zijn minst`, Spanish
/// `como mucho`, `a lo sumo`, and the opening of a range, `between`,
/// `entre`, `tussen`. Each bounds the length on its own.
pub(super) fn ends_in_limit(words: &[&str]) -> bool {
    matches!(
        words,
        [.., "until" | "till" | "by" | "hasta" | "máximo" | "maximo" | "mínimo" | "minimo"]
            | [.., "between" | "entre" | "tussen"]
            | [.., "tot" | "uiterlijk" | "minstens" | "hoogstens" | "maximaal" | "minimaal" | "hooguit"]
            | [.., "ten", "minste" | "hoogste"]
            | [.., "op", "zijn", "minst" | "hoogst"]
            | [.., "como", "mucho"]
            | [.., "a", "lo", "sumo" | "más" | "mas"]
    )
}

/// The last word of a day-or-longer length in English, Spanish or
/// Dutch. A clock unit is not one: it never reads as a date.
#[rustfmt::skip]
pub(super) fn is_day_unit(lower: &str) -> bool {
    matches!(
        fold_word(lower).as_ref(),
        "day" | "days" | "week" | "weeks" | "wk" | "wks" | "fortnight" | "fortnights" | "weekend" | "weekends" | "weekday" | "weekdays"
            | "month" | "months" | "quarter" | "quarters" | "year" | "years" | "yr" | "yrs" | "decade" | "decades" | "dia" | "dias"
            | "noche" | "noches" | "semana" | "semanas" | "quincena" | "quincenas" | "finde" | "findes" | "mes" | "meses" | "trimestre" | "trimestres" | "semestre" | "semestres"
            | "año" | "años" | "anos" | "decada" | "decadas" | "decenio" | "decenios" | "habil" | "habiles"
            | "laborable" | "laborables" | "laboral" | "laborales" | "dag" | "dagen" | "etmaal" | "nacht" | "nachten" | "werkdag" | "werkdagen" | "weekdag" | "weekdagen"
            | "weken" | "weekenden" | "maand" | "maanden" | "mnd" | "kwartaal" | "kwartalen" | "jaar" | "jaren" | "jr" | "decennium" | "decennia"
    )
}

/// A unit the grammar stores as two weeks. A whole number of its halves
/// is whole weeks: `1.5 fortnights`, `1 quincena y media`.
pub(super) fn is_two_week_unit(lower: &str) -> bool {
    matches!(lower, "fortnight" | "fortnights" | "quincena" | "quincenas")
}

/// A word of one part of a length after its amount: `1.5 business
/// days`, `1,5 días hábiles`.
pub(in crate::extract) fn is_part_word(lower: &str) -> bool {
    is_unit(lower) || matches!(lower, "business" | "working")
}

/// A word joining two parts of one length: `1 month and 1.5 days`, `1
/// mes y 1,5 días`, `1 maand en 1,5 dag`.
pub(super) fn is_joining_word(lower: &str) -> bool {
    matches!(lower, "and" | "y" | "en")
}

/// Whether `cue link` is a comparison the grammar reads before a length:
/// `less than`, `menos de`, `meer dan`.
pub(super) fn is_comparison(cue: &str, link: &str) -> bool {
    matches!(
        (crate::lang_model::compose_es_accents(cue).as_ref(), link),
        ("less" | "more", "than") | ("menos" | "más" | "mas", "de") | ("minder" | "meer" | "langer", "dan")
    )
}

/// Whether the grammar has a rule for the comparison `cue link` moving a
/// day by `relation`. `less than 3 days before christmas` has none, so it
/// is not refused here.
pub(super) fn has_rule(cue: &str, link: &str, relation: &str) -> bool {
    let despues = is_despues(relation);
    match (crate::lang_model::compose_es_accents(cue).as_ref(), link) {
        ("less", "than") => relation == "after",
        ("more", "than") => matches!(relation, "after" | "before"),
        ("menos", "de") => despues,
        ("más" | "mas", "de") => despues || relation == "antes",
        ("minder", "dan") => relation == "na",
        ("meer", "dan") => matches!(relation, "na" | "voor"),
        ("langer", "dan") => relation == "voor",
        _ => false,
    }
}

/// Whether the grammar moves a day by a length with no comparison before
/// it through `relation`: `3 months after today`, `3 meses antes de hoy`,
/// `3 maanden vanaf vandaag`, `3 months ago`. Spanish `desde` has none.
pub(super) fn has_bare_rule(relation: &str) -> bool {
    matches!(relation, "after" | "before" | "from" | "ago" | "antes" | "na" | "voor" | "vanaf") || is_despues(relation)
}

/// Strips a trailing fractional tail (`and a quarter`, `and [a] half`,
/// `y cuarto`, `y media`, `y medio`, `en [een] half`, `en een kwart`)
/// from the end of a length before the relation. Each word matches
/// as the lexer folded it (`én een hálf`, `y me\u{301}dia`).
pub(super) fn strip_trailing_fraction(src: &str, toks: &[Span], end: usize) -> (usize, bool) {
    let word = |k: usize| &src[toks[k].range()];
    if end >= 3 {
        let three = with_folded(word(end - 3), |a| {
            with_folded(word(end - 2), |b| {
                with_folded(word(end - 1), |c| {
                    matches!((a, b, c), ("and", "a", "half" | "quarter") | ("en", "een", "half" | "kwart"))
                })
            })
        });
        if three {
            return (end - 3, true);
        }
    }
    if end >= 2 {
        let two = with_folded(word(end - 2), |a| {
            with_folded(word(end - 1), |b| {
                matches!((a, b), ("and", "half") | ("y", "media" | "medio" | "cuarto") | ("en", "half"))
            })
        });
        if two {
            return (end - 2, true);
        }
    }
    (end, false)
}
