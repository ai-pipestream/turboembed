//! One amount in two currencies: `C$50 million ($38 million)`.

use turbo_analysis::Span;

/// The most bytes between two amounts that are one. More text than this
/// says something else.
const LONGEST: usize = 48;
/// The most words between an amount and the bracket with the other one
/// (`the A$50 million deal ($38 million)`).
const MOST_WORDS: usize = 3;

/// The words that say that the same amount follows, of which there has to
/// be one where no bracket says it.
const SAME: [&str; 19] = [
    "about",
    "almost",
    "approx",
    "approx.",
    "approximately",
    "around",
    "close",
    "converted",
    "converts",
    "equal",
    "equals",
    "equivalent",
    "i.e.",
    "nearly",
    "or",
    "roughly",
    "some",
    "translates",
    "worth",
];
/// The words that can stand beside them.
const BESIDE: [&str; 25] = [
    "American",
    "U.S.",
    "US",
    "a",
    "at",
    "currently",
    "dollars",
    "in",
    "is",
    "just",
    "less",
    "little",
    "money",
    "more",
    "now",
    "of",
    "over",
    "slightly",
    "than",
    "that",
    "the",
    "then",
    "to",
    "under",
    "was",
];
/// Those of [`SAME`] that say so with a thing or nothing before them and no
/// bracket (`the A$50 million deal, worth $38 million, is off`).
const WORTH: [&str; 6] = ["converts", "equal", "equals", "equivalent", "translates", "worth"];
/// The words behind such an amount that go on with what is paid
/// (`C$50 million, or $38 million in cash`, `$38 million before tax`).
const PAID: [&str; 6] = ["after", "before", "by", "from", "in", "to"];
/// What can stand between such an amount and the end of its bracket.
const TAX: [&str; 2] = ["after tax", "before tax"];
/// The words of a rate or of money, behind `at` and `in`.
const MONEY: [&str; 5] = ["currency", "dollars", "money", "rate", "rates"];
/// Those of the day of the rate.
const THEN: &str = "at the time";

/// An amount of the text.
#[derive(Copy, Clone, Debug)]
pub(super) struct Amount {
    pub(super) span: Span,
    /// The row of the amount, for one that is in the layer.
    pub(super) row: Option<usize>,
}

/// The runs of `amounts`, which are in the order of `text`, that are one
/// amount in several currencies.
pub(super) fn said_again<'a>(text: &str, amounts: &'a [Amount]) -> Vec<&'a [Amount]> {
    let mut runs = Vec::new();
    let mut start = 0;
    while start < amounts.len() {
        let mut end = start + 1;
        while let Some(more) = more(text, &amounts[end - 1..]) {
            end += more;
        }
        if end > start + 1 {
            runs.push(&amounts[start..end]);
        }
        start = end;
    }
    runs
}

/// How many of the amounts behind the first of `amounts` say it again.
fn more(text: &str, amounts: &[Amount]) -> Option<usize> {
    let gap = gap(text, amounts)?;
    if let Some(open) = gap.rfind(['(', '[']) {
        let (before, inside) = (&gap[..open], &gap[open + 1..]);
        let inside = inside.strip_prefix("which ").unwrap_or(inside);
        return (is_short(before) && joins(inside)).then(|| in_brackets(text, amounts)).flatten();
    }
    let rest = &text[amounts[1].span.end as usize..];
    let trimmed = gap.trim();
    let same = match trimmed {
        "=" | "\u{2248}" | "/" => true,
        // `A$50 - $60` is a range.
        "-" | "\u{2013}" | "\u{2014}" => trimmed != gap && rest.trim_start().starts_with(trimmed),
        _ => {
            // A dash stands for a comma (`C$50 million - about $38 million -`).
            let dash = trimmed.strip_prefix(['-', '\u{2013}', '\u{2014}']);
            let split = dash.map(|words| ("", words)).or_else(|| trimmed.split_once(','));
            let (thing, words) = split.unwrap_or(("", trimmed));
            let words = words.trim_start();
            let first = words.split_whitespace().next().unwrap_or_default();
            // `A$50 or $60` are two amounts, and so are `A$50, or $2 a day`.
            let says = has(words, &SAME) || words.starts_with("which ") || words == "that is";
            let comma = split.is_some() && thing.is_empty() && says;
            let is = ["is", "or", "was"].contains(&first) && has(&words[first.len()..], &SAME);
            let thing = has(words, &WORTH) && is_short(thing);
            (comma || is || thing) && joins(words.strip_prefix("which ").unwrap_or(words)) && ends(rest)
        }
    };
    same.then_some(1)
}

/// The text between the first two of `amounts`, when it is short.
fn gap<'t>(text: &'t str, amounts: &[Amount]) -> Option<&'t str> {
    let [first, second, ..] = amounts else { return None };
    text.get(first.span.end as usize..second.span.start as usize).filter(|gap| gap.len() <= LONGEST)
}

/// How many amounts are in the bracket that opens before the second of
/// `amounts`, when it has these and nothing else (`(EUR 30 million, $38
/// million)`), so that it closes behind the last one.
fn in_brackets(text: &str, amounts: &[Amount]) -> Option<usize> {
    let closes = |rest: &str| {
        let words = rest.trim_start_matches([' ', ',']);
        let rest = TAX.iter().find_map(|tax| words.strip_prefix(tax)).unwrap_or(rest);
        rest.trim_start().starts_with([')', ']'])
    };
    for last in 1..amounts.len() {
        let rest = &text[amounts[last].span.end as usize..];
        if closes(rest) || of_money(rest).is_some_and(closes) {
            return Some(last);
        }
        let gap = gap(text, &amounts[last..])?.trim();
        let words = gap.trim_start_matches([',', ';', '/']).trim_start();
        let words = words.strip_prefix("and ").unwrap_or(words);
        if gap != "and" && !joins(words) {
            return None;
        }
    }
    None
}

/// Whether `before` is nothing or some words of one sentence.
fn is_short(before: &str) -> bool {
    !before.contains(|c: char| !c.is_alphabetic() && !matches!(c, ' ' | '\u{A0}' | '-' | '\'' | '\u{2019}'))
        && before.split_whitespace().count() <= MOST_WORDS
}

/// Whether `words` say nothing but that the next amount is the same one.
fn joins(words: &str) -> bool {
    let of_sign = |c: char| matches!(c, '~' | '=' | '\u{2248}' | ',' | ':');
    let mut words = words.split(|c: char| c.is_whitespace() || of_sign(c)).filter(|w| !w.is_empty());
    words.all(|word| SAME.contains(&word) || BESIDE.contains(&word))
}

fn has(words: &str, of: &[&str]) -> bool {
    words.split_whitespace().any(|word| of.contains(&word))
}

/// Whether an amount ends what is said of it with `rest` behind it: no word
/// follows but those of a rate (`$38 million at the current rate`) and of a
/// payment ([`PAID`]).
fn ends(rest: &str) -> bool {
    let word = rest.trim_start().split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default();
    word.is_empty() || PAID.contains(&word) || of_money(rest).is_some()
}

/// The text behind the words of a rate or of money that `rest` starts with
/// (` at the current rate`, ` in American money`, ` at the time`).
fn of_money(rest: &str) -> Option<&str> {
    let words = rest.trim_start();
    if let Some(behind) = words.strip_prefix(THEN) {
        return Some(behind);
    }
    let words = words.strip_prefix("at ").or_else(|| words.strip_prefix("in "))?;
    let near = &words[..words.floor_char_boundary(LONGEST)];
    #[cfg(test)]
    super::tests::BYTES.with(|count| count.set(count.get() + near.len()));
    let end = near.find([',', ';', ')', ']', '(', '\n', '$']).unwrap_or(near.len());
    let mut at = 0;
    for word in near[..end].split_inclusive(' ') {
        let bare = word.trim_end().trim_end_matches('.');
        if MONEY.contains(&bare) {
            return Some(&words[at + bare.len()..]);
        }
        if bare.starts_with(|c: char| c.is_ascii_digit()) {
            return None;
        }
        at += word.len();
    }
    None
}
