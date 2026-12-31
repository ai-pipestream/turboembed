//! The words that state a bound, a rough value or a range around an
//! amount. They are read around money and measured quantities only, after
//! [`turbo_grammar::time::comparison_cue`] has had its turn, so no time
//! expression changes its reading because of a word here.

use crate::one_pass_types::QueryComparisonOp::{self, Gt, Gte, Lt, Lte};

/// What a phrase around an amount states.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Says {
    Bound(QueryComparisonOp),
    /// A lower bound that a price list opens with (`from $5000`). It is no
    /// bound where a range goes on behind the amount.
    From,
    /// An upper bound (`Lte`) or its negation (`Gt`) that is a distance when
    /// `of` follows the amount (`within $5000 of the asking price`).
    Within(QueryComparisonOp),
    Rough,
}

/// Phrases before the amount. The longest one that matches counts.
#[rustfmt::skip]
const BEFORE: &[(&str, Says)] = &[
    ("upwards of", Says::Bound(Gt)), ("in excess of", Says::Bound(Gt)), ("beyond", Says::Bound(Gt)),
    ("bigger than", Says::Bound(Gt)), ("larger than", Says::Bound(Gt)), ("heavier than", Says::Bound(Gt)),
    ("longer than", Says::Bound(Gt)), ("wider than", Says::Bound(Gt)), ("taller than", Says::Bound(Gt)),
    ("cheaper than", Says::Bound(Lt)), ("smaller than", Says::Bound(Lt)), ("lighter than", Says::Bound(Lt)),
    ("shorter than", Says::Bound(Lt)), ("narrower than", Says::Bound(Lt)),
    ("as low as", Says::Bound(Gte)), ("as little as", Says::Bound(Gte)),
    ("as high as", Says::Bound(Lte)), ("as much as", Says::Bound(Lte)),
    ("within", Says::Within(Lte)),
    ("from", Says::From), ("starting at", Says::From), ("starting from", Says::From),
    ("starts at", Says::From), ("starts from", Says::From),
    ("about", Says::Rough), ("around", Says::Rough), ("roughly", Says::Rough), ("approximately", Says::Rough),
    ("approx", Says::Rough), ("circa", Says::Rough), ("more or less", Says::Rough),
    // Spanish.
    ("más de", Says::Bound(Gt)), ("mas de", Says::Bound(Gt)), ("más del", Says::Bound(Gt)), ("mas del", Says::Bound(Gt)),
    ("más que", Says::Bound(Gt)), ("mas que", Says::Bound(Gt)), ("por encima de", Says::Bound(Gt)),
    ("por encima del", Says::Bound(Gt)), ("mayor de", Says::Bound(Gt)), ("mayor que", Says::Bound(Gt)),
    ("superior a", Says::Bound(Gt)), ("más caro que", Says::Bound(Gt)), ("mas caro que", Says::Bound(Gt)),
    ("menos de", Says::Bound(Lt)), ("menos del", Says::Bound(Lt)), ("menos que", Says::Bound(Lt)),
    ("por debajo de", Says::Bound(Lt)), ("por debajo del", Says::Bound(Lt)), ("menor de", Says::Bound(Lt)),
    ("menor que", Says::Bound(Lt)), ("inferior a", Says::Bound(Lt)), ("más barato que", Says::Bound(Lt)),
    ("mas barato que", Says::Bound(Lt)), ("hasta", Says::Bound(Lte)),
    ("desde", Says::From), ("a partir de", Says::From),
    ("unos", Says::Rough), ("unas", Says::Rough), ("aproximadamente", Says::Rough), ("alrededor de", Says::Rough),
    ("alrededor del", Says::Rough), ("cerca de", Says::Rough), ("cerca del", Says::Rough), ("más o menos", Says::Rough), ("mas o menos", Says::Rough),
    // Dutch. `onder de €200` is `under €200`, not the thing of that price.
    ("onder de", Says::Bound(Lt)), ("boven de", Says::Bound(Gt)), ("rond de", Says::Rough),
    ("meer dan", Says::Bound(Gt)), ("boven", Says::Bound(Gt)), ("minder dan", Says::Bound(Lt)),
    ("goedkoper dan", Says::Bound(Lt)), ("onder", Says::Bound(Lt)), ("tot", Says::Bound(Lte)),
    ("vanaf", Says::From), ("ongeveer", Says::Rough), ("rond", Says::Rough), ("min of meer", Says::Rough),
    // German.
    ("mehr als", Says::Bound(Gt)), ("über", Says::Bound(Gt)), ("weniger als", Says::Bound(Lt)),
    ("unter", Says::Bound(Lt)), ("mindestens", Says::Bound(Gte)), ("wenigstens", Says::Bound(Gte)),
    ("höchstens", Says::Bound(Lte)), ("maximal", Says::Bound(Lte)), ("bis", Says::Bound(Lte)),
    ("bis zu", Says::Bound(Lte)), ("ab", Says::From),
    ("etwa", Says::Rough), ("ungefähr", Says::Rough), ("rund", Says::Rough),
    // French.
    ("plus de", Says::Bound(Gt)), ("moins de", Says::Bound(Lt)), ("au moins", Says::Bound(Gte)),
    ("au plus", Says::Bound(Lte)), ("jusqu'à", Says::Bound(Lte)), ("à partir de", Says::From),
    ("environ", Says::Rough), ("plus ou moins", Says::Rough),
    // Italian.
    ("più di", Says::Bound(Gt)), ("più del", Says::Bound(Gt)), ("meno del", Says::Bound(Lt)), ("oltre", Says::Bound(Gt)), ("sopra", Says::Bound(Gt)),
    ("meno di", Says::Bound(Lt)), ("sotto", Says::Bound(Lt)), ("almeno", Says::Bound(Gte)),
    ("al massimo", Says::Bound(Lte)), ("fino a", Says::Bound(Lte)), ("a partire da", Says::From),
    ("più o meno", Says::Rough),
];

/// What may follow a phrase behind the amount.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Then {
    /// Any word but these: the phrase cannot belong to what follows
    /// (`$5000 or less laptops`), except that a comparison goes on
    /// (`$5000 or less than 3 kg`).
    AnyBut(&'static [&'static str]),
    /// Nothing on the line, or a word that opens another part of the
    /// query: a `max` before a noun is the noun's (`$5000 max speed`).
    Close,
}

const COMPARED: Then = Then::AnyBut(&["than", "expensive", "de", "del", "que", "dan", "als", "di"]);

/// Phrases behind the amount.
#[rustfmt::skip]
const AFTER: &[(&str, Says, Then)] = &[
    ("or less", Says::Bound(Lte), COMPARED), ("or fewer", Says::Bound(Lte), COMPARED),
    ("and less", Says::Bound(Lte), Then::Close),
    ("or under", Says::Bound(Lte), Then::Close), ("and under", Says::Bound(Lte), Then::Close),
    ("or below", Says::Bound(Lte), Then::Close), ("and below", Says::Bound(Lte), Then::Close),
    ("or lower", Says::Bound(Lte), Then::Close), ("and lower", Says::Bound(Lte), Then::Close),
    ("or cheaper", Says::Bound(Lte), Then::Close),
    ("or more", Says::Bound(Gte), COMPARED), ("and more", Says::Bound(Gte), Then::Close),
    ("or over", Says::Bound(Gte), Then::Close), ("and over", Says::Bound(Gte), Then::Close),
    ("or above", Says::Bound(Gte), Then::Close), ("and above", Says::Bound(Gte), Then::Close),
    ("or higher", Says::Bound(Gte), Then::Close), ("and higher", Says::Bound(Gte), Then::Close),
    ("or up", Says::Bound(Gte), Then::Close),
    ("and up", Says::Bound(Gte), Then::AnyBut(&["to", "for", "front", "until"])),
    ("and upwards", Says::Bound(Gte), Then::AnyBut(&["of"])),
    ("max", Says::Bound(Lte), Then::Close), ("maximum", Says::Bound(Lte), Then::Close),
    ("at most", Says::Bound(Lte), Then::Close), ("tops", Says::Bound(Lte), Then::Close),
    ("min", Says::Bound(Gte), Then::Close), ("minimum", Says::Bound(Gte), Then::Close),
    ("at least", Says::Bound(Gte), Then::Close),
    ("or so", Says::Rough, Then::AnyBut(&["that"])), ("or thereabouts", Says::Rough, Then::Close),
    ("more or less", Says::Rough, Then::Close),
    // Spanish.
    ("o menos", Says::Bound(Lte), COMPARED), ("o más", Says::Bound(Gte), COMPARED), ("o mas", Says::Bound(Gte), COMPARED),
    ("y más", Says::Bound(Gte), Then::Close), ("en adelante", Says::Bound(Gte), Then::Close),
    ("máximo", Says::Bound(Lte), Then::Close), ("maximo", Says::Bound(Lte), Then::Close),
    ("como máximo", Says::Bound(Lte), Then::Close), ("como maximo", Says::Bound(Lte), Then::Close),
    ("mínimo", Says::Bound(Gte), Then::Close), ("minimo", Says::Bound(Gte), Then::Close),
    ("como mínimo", Says::Bound(Gte), Then::Close), ("como minimo", Says::Bound(Gte), Then::Close),
    ("al menos", Says::Bound(Gte), Then::Close), ("por lo menos", Says::Bound(Gte), Then::Close),
    ("más o menos", Says::Rough, Then::Close), ("mas o menos", Says::Rough, Then::Close),
    ("aproximadamente", Says::Rough, Then::Close),
    // Dutch.
    ("of minder", Says::Bound(Lte), COMPARED), ("of lager", Says::Bound(Lte), Then::Close),
    ("of meer", Says::Bound(Gte), COMPARED), ("of hoger", Says::Bound(Gte), Then::Close),
    ("en meer", Says::Bound(Gte), Then::Close), ("en hoger", Says::Bound(Gte), Then::Close),
    ("maximaal", Says::Bound(Lte), Then::Close), ("hooguit", Says::Bound(Lte), Then::Close),
    ("minimaal", Says::Bound(Gte), Then::Close), ("minstens", Says::Bound(Gte), Then::Close),
    ("of zo", Says::Rough, Then::Close),
    // German.
    ("oder weniger", Says::Bound(Lte), COMPARED), ("oder mehr", Says::Bound(Gte), COMPARED),
    ("und mehr", Says::Bound(Gte), Then::Close), ("maximal", Says::Bound(Lte), Then::Close),
    ("höchstens", Says::Bound(Lte), Then::Close), ("mindestens", Says::Bound(Gte), Then::Close),
    // French.
    ("ou moins", Says::Bound(Lte), COMPARED), ("ou plus", Says::Bound(Gte), COMPARED),
    ("et plus", Says::Bound(Gte), Then::Close), ("au plus", Says::Bound(Lte), Then::Close),
    ("au maximum", Says::Bound(Lte), Then::Close), ("au moins", Says::Bound(Gte), Then::Close),
    ("au minimum", Says::Bound(Gte), Then::Close), ("environ", Says::Rough, Then::Close),
    // Italian.
    ("o meno", Says::Bound(Lte), COMPARED), ("o più", Says::Bound(Gte), COMPARED),
    ("al massimo", Says::Bound(Lte), Then::Close), ("massimo", Says::Bound(Lte), Then::Close),
    ("in su", Says::Bound(Gte), Then::Close),
];

/// Words that open another part of a query after a bound.
#[rustfmt::skip]
const OPENS_A_PART: &[&str] = &[
    "in", "for", "with", "on", "at", "by", "near", "from", "per", "and", "or", "but", "within", "since", "before", "after",
    "en", "para", "con", "por", "y", "o", "voor", "met", "op", "bij", "of", "für", "mit", "im", "und", "oder", "pour",
    "avec", "dans", "et", "ou", "e",
];

/// Negations that turn the bound after them round.
const NEGATIONS: &[&str] = &[
    "no", "not", "never", "nunca", "jamás", "tampoco", "ni", "niet", "nooit", "nicht", "nie", "pas", "jamais", "non",
    "mai",
];

/// The words of `phrase` against the end of `words`.
fn ends_with(words: &[&str], phrase: &str) -> Option<usize> {
    let n = phrase.split(' ').count();
    let at = words.len().checked_sub(n)?;
    phrase.split(' ').eq(words[at..].iter().copied()).then_some(n)
}

/// What the end of `words`, the lowercase words before an amount, says
/// about it, with how many words it takes.
pub(super) fn before(words: &[&str]) -> Option<(usize, Says)> {
    let (n, says) =
        BEFORE.iter().filter_map(|&(p, says)| Some((ends_with(words, p)?, says))).max_by_key(|&(n, _)| n)?;
    let negated = words[..words.len() - n].last().is_some_and(|w| is_negation(w));
    match says {
        _ if !negated => Some((n, says)),
        Says::Bound(op) => Some((n + 1, Says::Bound(turned(op)))),
        Says::Within(op) => Some((n + 1, Says::Within(turned(op)))),
        // `not from $5000`, `no unos 25 kg` state no bound of their own.
        Says::From | Says::Rough => None,
    }
}

/// The bound a negation before `op` states: `not at most $50` is more than
/// $50.
pub(super) fn turned(op: QueryComparisonOp) -> QueryComparisonOp {
    match op {
        Gt => Lte,
        Gte => Lt,
        Lt => Gte,
        Lte => Gt,
        same => same,
    }
}

/// What the start of `words`, the lowercase words behind an amount, says
/// about it, with how many words it takes and what may come next.
pub(super) fn after(words: &[&str]) -> Option<(usize, Says, Then)> {
    AFTER
        .iter()
        .filter_map(|&(phrase, says, then)| {
            let n = phrase.split(' ').count();
            (n <= words.len() && phrase.split(' ').eq(words[..n].iter().copied())).then_some((n, says, then))
        })
        .max_by_key(|&(n, _, _)| n)
}

pub(super) fn is_negation(word: &str) -> bool {
    NEGATIONS.contains(&word)
}

pub(super) fn opens_a_part(word: &str) -> bool {
    OPENS_A_PART.contains(&word)
}

/// A word that joins the two ends of a range, and the words that may open
/// the range before it. `alone` says that it joins them with no opener.
pub(super) struct Join {
    pub(super) openers: &'static [&'static str],
    pub(super) alone: bool,
    /// The opener names a range by itself (`between`), so whatever number
    /// follows is its end.
    pub(super) sure: bool,
}

pub(super) const DASH: Join = Join {
    openers: &[
        "between", "from", "entre", "de", "desde", "tussen", "van", "vanaf", "zwischen", "von", "ab", "tra", "fra",
        "da",
    ],
    alone: true,
    sure: false,
};

pub(super) fn join(word: &str) -> Option<Join> {
    let (openers, alone, sure): (&[&str], bool, bool) = match word {
        "to" => (&["from", "between"], true, false),
        "and" | "&" => (&["between"], false, true),
        "y" => (&["entre"], false, true),
        "et" => (&["entre"], false, true),
        "e" => (&["entre", "tra", "fra"], false, true),
        "en" => (&["tussen"], false, true),
        "und" => (&["zwischen"], false, true),
        "hasta" => (&["desde", "de"], true, false),
        "tot" => (&["van", "vanaf"], true, false),
        "bis" => (&["von", "ab"], true, false),
        "a" => (&["de", "desde", "entre", "da"], false, false),
        "à" => (&["de"], false, false),
        _ => return None,
    };
    Some(Join { openers, alone, sure })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_longest_phrase_counts_and_a_negation_turns_it() {
        #[rustfmt::skip]
        let cases = [
            ("laptops upwards of", Some((2, Says::Bound(Gt)))), ("as low as", Some((3, Says::Bound(Gte)))),
            ("más o menos", Some((3, Says::Rough))), ("a partir de", Some((3, Says::From))),
            ("no más de", Some((3, Says::Bound(Lte)))), ("nunca más de", Some((3, Says::Bound(Lte)))), ("nunca desde", None), ("niet minder dan", Some((3, Says::Bound(Gte)))),
            ("not within", Some((2, Says::Within(Gt)))), ("within", Some((1, Says::Within(Lte)))), ("not from", None), ("plus", None), ("beyond the", None),
        ];
        for (text, want) in cases {
            let words: Vec<&str> = text.split(' ').collect();
            assert_eq!(before(&words), want, "{text}");
        }
    }

    #[test]
    fn a_phrase_behind_the_amount_starts_with_the_first_word() {
        for (text, want) in [
            ("or less laptops", Some((2, Says::Bound(Lte)))),
            ("más o menos", Some((3, Says::Rough))),
            ("max", Some((1, Says::Bound(Lte)))),
            ("less shipping", None),
            ("or best offer", None),
        ] {
            let words: Vec<&str> = text.split(' ').collect();
            assert_eq!(after(&words).map(|(n, says, _)| (n, says)), want, "{text}");
        }
    }
}
