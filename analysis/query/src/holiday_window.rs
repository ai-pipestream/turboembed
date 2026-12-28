//! Holiday names in a query time window. The grammar reads a holiday such
//! as `labor day`, `black friday` or `labor day weekend` only when the
//! window takes the words of the holiday's name that are no time triggers
//! of their own: without them it sees a bare `day`, this week's `friday`
//! or the reference's own weekend. A weekend named by a day the grammar
//! does not know as a holiday (`presidents day weekend`, `fin de semana del
//! día de la madre`) is refused rather than read as the reference's
//! weekend.

use crate::lang_model::with_lowercase;

/// The holiday names of the English grammar's holiday rules whose leading
/// words are not time triggers, as query word tokens: the word tokenizer
/// keeps a possessive in its word (`mother's`).
const NAMES: &[&[&str]] = &[
    &["labor", "day"],
    &["labour", "day"],
    &["memorial", "day"],
    &["veterans", "day"],
    &["independence", "day"],
    &["earth", "day"],
    &["freedom", "day"],
    &["jubilee", "day"],
    &["valentine's", "day"],
    &["mother's", "day"],
    &["father's", "day"],
    &["black", "friday"],
    &["good", "friday"],
    &["new", "year"],
    &["new", "years"],
    &["new", "year's"],
    &["new", "year", "day"],
    &["new", "years", "day"],
    &["new", "year's", "day"],
    &["new", "years", "eve"],
    &["new", "year's", "eve"],
    &["saint", "patrick"],
    &["st", "patrick"],
    &["saint", "patrick's"],
    &["st", "patrick's"],
    &["patrick's", "day"],
    &["saint", "patrick's", "day"],
    &["st", "patrick's", "day"],
    &["international", "workers", "day"],
    &["international", "workers'", "day"],
];

/// The holiday names of the Spanish grammar's holiday rules and lexicon
/// whose words are not all time triggers, unaccented: [`word_eq`] folds
/// the accents.
const SPANISH_NAMES: &[&[&str]] = &[
    &["halloween"],
    &["dia", "del", "trabajo"],
    &["dia", "del", "trabajador"],
    &["dia", "internacional", "de", "los", "trabajadores"],
    &["dia", "de", "la", "independencia"],
    &["dia", "de", "independencia"],
    &["viernes", "negro"],
    &["dia", "de", "la", "tierra"],
    &["dia", "de", "san", "patricio"],
    &["dia", "de", "san", "valentin"],
    &["ano", "nuevo"],
    &["dia", "de", "ano", "nuevo"],
    &["viernes", "santo"],
    &["semana", "santa"],
    &["martes", "de", "carnaval"],
    &["miercoles", "de", "ceniza"],
    &["domingo", "de", "ramos"],
    &["jueves", "santo"],
    &["sabado", "santo"],
    &["domingo", "de", "resurreccion"],
    &["domingo", "de", "pascua"],
    &["lunes", "de", "pascua"],
];

/// Names that are holidays only when joined to a weekend. Alone, `new
/// year` and `año nuevo` can be the coming year (`plans for the new year`).
const WEEKEND_ONLY: &[&[&str]] = &[&["new", "year"], &["new", "years"], &["ano", "nuevo"]];

/// Case-insensitive equality that reads a right single quotation mark as an
/// apostrophe and a Spanish accented vowel or `ñ` as its plain letter.
fn word_eq(token: &str, word: &str) -> bool {
    let fold = |c: char| match c {
        '\u{2019}' => '\'',
        'á' | 'Á' => 'a',
        'é' | 'É' => 'e',
        'í' | 'Í' => 'i',
        'ó' | 'Ó' => 'o',
        'ú' | 'Ú' | 'ü' | 'Ü' => 'u',
        'ñ' | 'Ñ' => 'n',
        c => c.to_ascii_lowercase(),
    };
    token.chars().map(fold).eq(word.chars())
}

fn token<'a>(text: &'a str, starts: &[u32], ends: &[u32], i: usize) -> &'a str {
    text.get(starts[i] as usize..ends[i] as usize).unwrap_or_default()
}

/// Only Spanish names can contain a decomposed accent.
fn name_word_eq(token: &str, word: &str, spanish: bool) -> bool {
    if spanish { word_eq(&crate::lang_model::compose_es_accents(token), word) } else { word_eq(token, word) }
}

/// Whether the holiday name on tokens `first..end` is the new year of
/// another calendar (`chinese new year`, `año nuevo chino`), which is no
/// holiday of the grammar's tables.
fn other_calendar(text: &str, starts: &[u32], ends: &[u32], first: usize, end: usize, spanish: bool) -> bool {
    let is =
        |i: usize, words: &[&str]| i < starts.len() && words.iter().any(|w| word_eq(token(text, starts, ends, i), w));
    if spanish {
        is(end, &["chino", "lunar"])
    } else {
        first.checked_sub(1).is_some_and(|i| is(i, &["chinese", "lunar"]))
    }
}

/// Whether the holiday name on tokens `first..end` is joined to a weekend:
/// `labor day weekend`, `labor day 2025 weekend`, `the weekend of (next)
/// labor day`, `fin de semana de año nuevo`, `finde del día del trabajo`,
/// `fin de semana de la navidad`.
fn joined_to_weekend(text: &str, starts: &[u32], ends: &[u32], first: usize, end: usize, spanish: bool) -> bool {
    let is =
        |i: usize, words: &[&str]| i < starts.len() && words.iter().any(|w| word_eq(token(text, starts, ends, i), w));
    let before = |back: usize| first.checked_sub(back);
    if spanish {
        // `semana de <name>` alone is a week: the weekend is `finde` or
        // the whole `fin de semana`.
        let weekend =
            |i: usize| is(i, &["finde"]) || (i >= 2 && is(i, &["semana"]) && is(i - 1, &["de"]) && is(i - 2, &["fin"]));
        // `de la <name>` too: the grammar takes the article after `de`.
        let article = usize::from(before(1).is_some_and(|i| is(i, &["la"])));
        let de: &[&str] = if article == 1 { &["de"] } else { &["de", "del"] };
        before(1 + article).is_some_and(|i| is(i, de)) && before(2 + article).is_some_and(weekend)
    } else {
        let is_year = |i: usize| {
            i < starts.len() && {
                let t = token(text, starts, ends, i);
                t.len() == 4 && t.bytes().all(|b| b.is_ascii_digit())
            }
        };
        let after = if is_year(end) { end + 1 } else { end };
        let of_at = if before(1).is_some_and(|i| is(i, &["next", "last"])) { before(2) } else { before(1) };
        is(after, &["weekend"])
            || of_at.is_some_and(|o| is(o, &["of"]) && o.checked_sub(1).is_some_and(|w| is(w, &["weekend"])))
    }
}

/// Whether a relative word stands next to the Spanish holiday name on
/// tokens `first..end`: `el próximo año nuevo`, `año nuevo pasado`, `año
/// nuevo que viene`. With it the name is the holiday's last or next date,
/// as the grammar reads it, and not the coming year. The grammar takes the
/// plural words too (`año nuevo pasados`). `anterior a` and `siguiente a`
/// relate the name to what follows and do not count. Only white space may
/// lie between the name and the word, or between the word and its
/// complement: a comma or a full stop starts another clause.
fn relative_next_to(text: &str, starts: &[u32], ends: &[u32], first: usize, end: usize) -> bool {
    #[rustfmt::skip]
    const RELATIVE: &[&str] = &[
        "proximo", "proxima", "proximos", "proximas", "pasado", "pasada", "pasados", "pasadas",
        "ultimo", "ultima", "ultimos", "ultimas", "anterior", "anteriores", "siguiente", "siguientes",
    ];
    let is = |i: usize, words: &[&str]| {
        i < starts.len() && words.iter().any(|w| name_word_eq(token(text, starts, ends, i), w, true))
    };
    let joined = |i: usize| {
        i + 1 < starts.len()
            && text.get(ends[i] as usize..starts[i + 1] as usize).is_some_and(|gap| gap.trim().is_empty())
    };
    let relates = is(end, &["anterior", "anteriores", "siguiente", "siguientes"])
        && joined(end)
        && is(end + 1, &["a", "al", "de", "del"]);
    first.checked_sub(1).is_some_and(|i| is(i, RELATIVE) && joined(i))
        || (is(end, RELATIVE) && joined(end - 1) && !relates)
        || (is(end, &["que"]) && is(end + 1, &["viene"]) && joined(end - 1) && joined(end))
}

/// Whether token `k` leads a holiday's weekday: the `cyber` of `cyber
/// monday`, the `ash` of `ash wednesday` or `ash-wednesday`. The window
/// takes it so that the grammar reads the holiday it knows, or refuses the
/// weekday of one it does not, instead of this week's weekday.
fn leads_holiday_weekday(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let weekday = if k + 2 < starts.len() && token(text, starts, ends, k + 1) == "-" { k + 2 } else { k + 1 };
    weekday < starts.len()
        && with_lowercase(token(text, starts, ends, k), |prefix| {
            with_lowercase(token(text, starts, ends, weekday), |day| {
                turbo_grammar::lang::en::holiday_weekday(prefix, day)
            })
        })
}

/// Whether token `k` is a word of a holiday name, English or with
/// `spanish` Spanish, or leads a holiday's weekday. A name of
/// [`WEEKEND_ONLY`] counts only when the tokens around it join it to a
/// weekend or, in Spanish, to a relative word.
pub(crate) fn in_holiday_name(text: &str, starts: &[u32], ends: &[u32], k: usize, spanish: bool) -> bool {
    if leads_holiday_weekday(text, starts, ends, k) {
        return true;
    }
    let names = if spanish { SPANISH_NAMES } else { NAMES };
    names.iter().any(|name| {
        (0..name.len()).any(|at| {
            k.checked_sub(at).is_some_and(|first| {
                let end = first + name.len();
                end <= starts.len()
                    && name
                        .iter()
                        .enumerate()
                        .all(|(j, w)| name_word_eq(token(text, starts, ends, first + j), w, spanish))
                    && !other_calendar(text, starts, ends, first, end, spanish)
                    && (!WEEKEND_ONLY.contains(name)
                        || joined_to_weekend(text, starts, ends, first, end, spanish)
                        || (spanish && relative_next_to(text, starts, ends, first, end)))
            })
        })
    })
}

/// Whether the weekend mention on bytes `start..end` is joined to a day it
/// leaves out: `presidents day weekend` or `3 day weekend` in English, `fin
/// de semana del día de la madre` in Spanish. The text names a day's
/// weekend, not the reference's. A Spanish mention that already ends in a
/// holiday's name (`fin de semana de halloween del día siguiente`) has its
/// day and stays. So does an English mention that says which weekend it is
/// (`best day this weekend`, `sunny day christmas weekend`), a bare
/// `weekend` that only follows `day` across a comma or a full stop, and one
/// after a `day` that a quantifier keeps from being a name (`open all day
/// weekend`, `per day weekend rate`).
pub(crate) fn weekend_of_day(text: &str, starts: &[u32], ends: &[u32], start: u32, end: u32) -> bool {
    const QUANTIFIERS: &[&str] = &["all", "any", "each", "every", "per", "same"];
    let k = starts.partition_point(|&s| s < start);
    let after = starts.partition_point(|&s| s < end);
    let is = |i: usize, w: &str| i < starts.len() && word_eq(token(text, starts, ends, i), w);
    let bare = after > 0 && (is(after - 1, "semana") || is(after - 1, "finde"));
    let after_day = k > 0
        && starts.get(k) == Some(&start)
        && is(k, "weekend")
        && is(k - 1, "day")
        && !(k > 1 && QUANTIFIERS.iter().any(|w| is(k - 2, w)))
        && text[ends[k - 1] as usize..start as usize].trim().is_empty();
    after_day
        || (bare
            && (is(after, "de") || is(after, "del"))
            && after + 1 < starts.len()
            && name_word_eq(token(text, starts, ends, after + 1), "dia", true))
}

/// Whether token `k` stays in a time window for the phrase around it: a
/// clock's qualifier, a word of a holiday name, a word that picks the day
/// of `day before <date>` ([`crate::day_window::picks_adjacent_day`]), or a
/// saint's name after a counted `semana santa` ([`place_after_counted_week`]).
/// One call, so the window walk tests them all on one line.
pub(crate) fn in_phrase(text: &str, starts: &[u32], ends: &[u32], k: usize, spanish: bool) -> bool {
    crate::clock_window::is_clock_qualifier_ctx(text, starts, ends, k, spanish)
        || in_holiday_name(text, starts, ends, k, spanish)
        || crate::day_window::picks_adjacent_day(text, starts, ends, k)
        || spanish && place_after_counted_week(text, starts, ends, k)
}

/// Whether token `k` goes on a place's name after a counted `semana
/// santa`: the `fe` of `1 semana santa fe` or `por semana santa monica`,
/// where the name ends the phrase. The window takes it so that the grammar
/// reads a week and a place, not Holy Week. A word after the name can make
/// it a person (`cada semana santa isabel cocina`), so the window stops.
fn place_after_counted_week(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let spaced = |i: usize| {
        let gap = &text[ends[i - 1] as usize..starts[i] as usize];
        !gap.is_empty() && gap.chars().all(|c| c == ' ' || c == '\t')
    };
    let is = |i: usize, w: &str| word_eq(token(text, starts, ends, i), w);
    let count = |i: usize| {
        let w = token(text, starts, ends, i);
        w.bytes().all(|b| b.is_ascii_digit()) && !w.is_empty() || ["una", "cada", "por"].iter().any(|c| is(i, c))
    };
    k >= 3
        && k < starts.len()
        && is(k - 1, "santa")
        && is(k - 2, "semana")
        && count(k - 3)
        && (k - 2..=k).all(spaced)
        && turbo_grammar::lang::es::names_saint_place(token(text, starts, ends, k))
        && (k + 1 >= starts.len()
            || !spaced(k + 1)
            || !token(text, starts, ends, k + 1).chars().any(char::is_alphabetic))
}

/// Whether token `k`, outside the trigger of a cached phrase, changes what
/// the phrase means: a time modifier, or a word of a holiday name (`esta
/// semana santa` is no cached `esta semana`).
pub(crate) fn changes_cached(text: &str, starts: &[u32], ends: &[u32], k: usize, spanish: bool) -> bool {
    crate::lang_model::with_lowercase(token(text, starts, ends, k), crate::lang_model::is_time_modifier)
        || in_holiday_name(text, starts, ends, k, spanish)
}

/// Whether the mention `m` on bytes `start..end` is dropped for the
/// weekend words around it: a weekend joined to a day it leaves out
/// ([`weekend_of_day`]), or another mention that takes the `semana` of
/// `fin de semana`.
pub(crate) fn dropped_by_weekend(
    m: &turbo_analysis_layers::TimeMention<'_>,
    text: &str,
    starts: &[u32],
    ends: &[u32],
    start: u32,
    end: u32,
) -> bool {
    if m.grain == turbo_analysis_layers::TimeGrain::Weekend {
        weekend_of_day(text, starts, ends, start, end)
    } else {
        let date_range = m.kind == turbo_analysis_layers::TimeKind::DateRange;
        crate::lang_model::splits_weekend(text, starts, ends, start, end, date_range)
    }
}
