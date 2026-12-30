//! The query step that runs the profile language's number and unit
//! grammar for quantities and percentages.

use std::sync::LazyLock;

use turbo_analysis::{Annotator, Bound, Document, Error, Ix, Refs, Span, View};
use turbo_analysis_layers::{
    Money, Numbers, Ordinals, Quantities, QuantityMention, Tokens,
    unit::{Age, Unit},
};
use turbo_grammar::{GRAMMAR, GrammarAnnotator, QuantityWords};

use crate::lang_model::normalize_language_code;

/// The unit grammars a profile can run, each with one parser pool shared
/// by its steps and their skip checks.
static GRAMMARS: [LazyLock<GrammarAnnotator>; 5] = [
    LazyLock::new(GrammarAnnotator::english),
    LazyLock::new(GrammarAnnotator::spanish),
    LazyLock::new(GrammarAnnotator::dutch),
    LazyLock::new(GrammarAnnotator::italian),
    LazyLock::new(GrammarAnnotator::portuguese),
];

const ENGLISH: usize = 0;
const SPANISH: usize = 1;
const DUTCH: usize = 2;
const ITALIAN: usize = 3;
const PORTUGUESE: usize = 4;

/// Each grammar's number and unit words, for the skip check.
static WORDS: [LazyLock<QuantityWords>; 5] = [
    LazyLock::new(|| GRAMMARS[0].quantity_words()),
    LazyLock::new(|| GRAMMARS[1].quantity_words()),
    LazyLock::new(|| GRAMMARS[2].quantity_words()),
    LazyLock::new(|| GRAMMARS[3].quantity_words()),
    LazyLock::new(|| GRAMMARS[4].quantity_words()),
];

/// Query wrapper around [`GrammarAnnotator`] with pre-warmed parser state and
/// forwarded configuration hash.
///
/// The grammar supplies quantities and percentages, so a
/// unit word reads in any case (`3 METER`) and in the profile language's
/// own words (`tres metros`, `drie meter`). Numbers, ordinals and money
/// are chosen only when the query has a grammar trigger
/// (`crate::model::has_grammar_trigger`); without one, money stays with
/// `turbo-numeric`'s money extractor in the cursor step, and a span the
/// grammar reads as money holds no quantity.
pub struct QueryGrammarAnnotator {
    grammar: usize,
    config_hash: u64,
}

impl QueryGrammarAnnotator {
    pub fn english() -> Self {
        Self::of(ENGLISH)
    }

    pub fn spanish() -> Self {
        Self::of(SPANISH)
    }

    pub fn dutch() -> Self {
        Self::of(DUTCH)
    }

    pub fn italian() -> Self {
        Self::of(ITALIAN)
    }

    pub fn portuguese() -> Self {
        Self::of(PORTUGUESE)
    }

    pub fn for_language(lang: &str) -> Self {
        match normalize_language_code(lang).as_str() {
            "spa" | "es" => Self::spanish(),
            "nld" | "nl" => Self::dutch(),
            "ita" | "it" => Self::italian(),
            "por" | "pt" => Self::portuguese(),
            _ => Self::english(),
        }
    }

    fn of(grammar: usize) -> Self {
        let inner = &*GRAMMARS[grammar];
        let _ = inner.find("", turbo_analysis::ViewId::SOURCE);
        Self { grammar, config_hash: inner.config_hash() }
    }

    pub fn bound(self) -> Bound<Self> {
        Bound::new(self).write(0, GRAMMAR).write(1, GRAMMAR).write(3, GRAMMAR)
    }

    /// When the step has nothing to do: the query has no grammar trigger
    /// and no token in the grammar's unit words follows a number
    /// ([`follows_a_number`]).
    pub(crate) fn skip_when(&self) -> fn(&Document) -> bool {
        [skip::<0>, skip::<1>, skip::<2>, skip::<3>, skip::<4>][self.grammar]
    }
}

fn skip<const G: usize>(doc: &Document) -> bool {
    doc.get::<Tokens>().is_some_and(|t| {
        !crate::model::has_grammar_trigger(doc.source(), t) && !follows_a_number(doc.source(), t, &WORDS[G])
    })
}

/// Whether a unit word of `words` stands beside a number: a token after a
/// numeric word or a number word, across any punctuation (`3 metros`,
/// `tres metros`, `½ teaspoon`, `20 (kg)`), a token before one for the
/// rules that open with their word (`age 87`, `aged 87`), or a symbol the
/// tokenizer keeps no token for right after a number (`100%`, `85°`,
/// `las dos %`). Each token is one lookup, and so is each symbol between
/// tokens; a number word is looked up only beside a unit word.
fn follows_a_number(text: &str, tokens: &Tokens, words: &QuantityWords) -> bool {
    let (starts, ends) = tokens.spans.columns();
    let number = |w: &str| w.chars().any(char::is_numeric) || words.is_number(w);
    (0..starts.len()).any(|i| {
        let (start, end) = (starts[i] as usize, ends[i] as usize);
        let gap = text[end..starts.get(i + 1).map_or(text.len(), |&s| s as usize)].trim_start();
        // The tokenizer can leave the symbol and adjacent punctuation
        // together in the gap (`100%, guaranteed`, `85°.`).
        if let Some(symbol) = gap.chars().next()
            && words.is_unit(&gap[..symbol.len_utf8()])
            && number(&text[start..end])
        {
            return true;
        }
        words.is_unit(&text[start..end]) && {
            let other = |c: char| !c.is_alphanumeric();
            number(text[..start].trim_end_matches(other).rsplit(other).next().unwrap_or_default())
                || number(text[end..].trim_start_matches(other).split(other).next().unwrap_or_default())
        }
    })
}

/// The document age model also accepts bare lengths. A query needs
/// explicit age evidence local to the matched amount. Otherwise the
/// length belongs to the time grammar, even if it refuses the shift.
/// This applies to every part of a compound, including integer parts.
fn explicit_age(grammar: usize, text: &str, span: Span) -> bool {
    use crate::one_pass_filters::same_line_gap_char;

    match grammar {
        // Every English age rule already requires an age marker.
        ENGLISH => true,
        // Dutch and Italian grammars include the marker in the match,
        // including hyphenated forms such as `5-jarige`.
        DUTCH | ITALIAN => {
            let word = |c: char| c.is_alphabetic() || turbo_unicode::category::general_category(c).is_mark();
            let last = text[span.range()].rsplit(|c| !word(c)).next().unwrap_or_default();
            crate::lang_model::with_lowercase(last, |w| {
                matches!(w, "oud" | "leeftijd" | "jarige" | "età" | "eta" | "eta\u{300}")
            })
        }
        // The Spanish and Portuguese grammars end at the unit. The
        // complete suffix must be attached without a clause break.
        SPANISH | PORTUGUESE => {
            let tail = &text[span.end as usize..];
            let Some((de, rest)) = tail.trim_start_matches(same_line_gap_char).split_once(same_line_gap_char) else {
                return false;
            };
            let marker = if grammar == SPANISH { "edad" } else { "idade" };
            let rest = rest.trim_start_matches(same_line_gap_char);
            tail.starts_with(same_line_gap_char)
                && de.eq_ignore_ascii_case("de")
                && rest.get(..marker.len()).is_some_and(|w| w.eq_ignore_ascii_case(marker))
                && !rest[marker.len()..].starts_with(|c: char| {
                    c.is_alphanumeric() || c == '_' || turbo_unicode::category::general_category(c).is_mark()
                })
        }
        _ => false,
    }
}

/// Without a grammar trigger, only uppercase storage symbols identify
/// bytes. Keep a search such as `256 gb ssd` in free text. A trigger like
/// the joined number and unit in `16gb` keeps the full grammar's reading.
fn ambiguous_storage(surface: &str) -> bool {
    matches!(
        surface.as_bytes(),
        [.., b'k' | b'm' | b'g' | b't' | b'p', b'b' | b'B'] | [.., b'K' | b'M' | b'G' | b'T' | b'P', b'b']
    )
}

fn price_separator(c: char) -> Option<char> {
    match c {
        '\'' | '’' | '\u{66c}' | '，' => Some(','),
        '\u{66b}' | '．' => Some('.'),
        _ => None,
    }
}

fn digit(c: char) -> bool {
    turbo_unicode::java::digit(c).is_some()
}

fn grouping_space(c: char) -> bool {
    matches!(c, ' ' | '\u{a0}' | '\u{202f}' | '\u{2009}')
}

fn space_group(c: char, tail: &str) -> bool {
    grouping_space(c) && tail.chars().take(4).take_while(|&c| digit(c)).count() == 3
}

/// The query with each decimal digit outside ASCII written as its ASCII
/// twin (`３ kg` with a fullwidth three, `٣ kg` with an Arabic-Indic one),
/// and for every byte of that text, and for its end, the byte of the
/// query it stands for. The grammar's lexer reads ASCII digits only.
/// Also fold Swiss and Arabic separators between digits in a dollar
/// price so that a word such as "minus" applies to the full amount.
fn ascii_digits(text: &str) -> Option<(String, Vec<u32>)> {
    let twin = |c: char| if c.is_ascii() { None } else { turbo_unicode::java::digit(c) };
    let dollars = text.contains('$');
    if !text.chars().any(|c| twin(c).is_some() || dollars && price_separator(c).is_some()) {
        return None;
    }
    let mut folded = String::with_capacity(text.len());
    let mut origin = Vec::with_capacity(text.len() + 1);
    let mut price = usize::MAX;
    let mut grouped = false;
    let mut spaced = false;
    for (at, mut c) in text.char_indices() {
        if c == '$' {
            grouped = false;
            spaced = false;
            price = at + turbo_numeric::money::dollar_prefix(&text[at..]).map_or(1, |m| m.0);
            if let Some(space) = text[price..].chars().next().filter(|c| c.is_whitespace()) {
                price += space.len_utf8();
            }
        } else if at == price {
            let next = at + c.len_utf8();
            if digit(c) {
                price = next;
            } else if text[next..].starts_with(digit) && text[..at].ends_with(digit) {
                // A second grouping style cannot become a decimal comma
                // after a space group, as in 1 200'34.
                spaced |= space_group(c, &text[next..]);
                if let Some(mark) = price_separator(c).filter(|&mark| !spaced || mark != ',') {
                    grouped |= mark == ',';
                    c = mark;
                } else if grouped && c == ',' {
                    // The numeric scanner accepts either decimal mark
                    // after Swiss grouping, as in 1'234,56.
                    c = '.';
                }
                if matches!(c, ',' | '.') || space_group(c, &text[next..]) {
                    price = next;
                }
            }
        }
        let c = twin(c).map_or(c, |digit| char::from(b'0' + digit));
        origin.extend(std::iter::repeat_n(at as u32, c.len_utf8()));
        folded.push(c);
    }
    origin.push(text.len() as u32);
    Some((folded, origin))
}

/// The quantities read in the text of [`ascii_digits`], at their places
/// in the query.
fn at_origin(found: &Quantities, origin: &[u32]) -> Quantities {
    let mut placed = Quantities::new(found.spans.view());
    for (i, span) in found.spans.iter() {
        let span = Span::new(origin[span.start as usize], origin[span.end as usize]);
        let mention = QuantityMention { span, ..found.get(i) };
        match found.parsed_unit(i) {
            Some(unit) => placed.push_with_unit(mention, unit),
            None => placed.push(mention),
        };
    }
    placed
}

/// The digits on either side of a decimal or grouping mark belong
/// to one numeral. Dollars and cents can each use their own script.
fn mixed_numeral(text: &str) -> bool {
    let mut zero = None;
    for (at, c) in text.char_indices() {
        if let Some(digit) = turbo_unicode::java::digit(c) {
            let block = c as u32 - u32::from(digit);
            if *zero.get_or_insert(block) != block {
                return true;
            }
        } else if c.is_whitespace() {
            // A group of three continues the numeral. In "$40 50 cents"
            // the shorter count begins a separate numeral.
            if text[at + c.len_utf8()..].chars().take(4).take_while(|c| digit(*c)).count() != 3 {
                zero = None;
            }
        } else if !matches!(c, ',' | '.' | 'e' | 'E' | '+' | '-') && price_separator(c).is_none() {
            zero = None;
        }
    }
    false
}

/// Validate a Swiss or Arabic separator on the original numeral.
/// Turning an apostrophe into a comma must not turn 1'23 into 1.23.
fn invalid_group(src: &str, span: Span) -> bool {
    use turbo_analysis_layers::NumberNotation;
    let Some((_, amount)) = src[span.range()].split_once('$') else { return false };
    let Some(index) = amount.find(digit) else { return false };
    let at = span.end as usize - amount.len() + index;
    let text = &src[at..];
    let mut end = 0;
    let mut special = false;
    for (i, c) in text.char_indices() {
        let next = i + c.len_utf8();
        if !digit(c) {
            let grouping_space = matches!(c, '\u{a0}' | '\u{2009}' | '\u{202f}');
            let separator = grouping_space || price_separator(c).is_some();
            if (!matches!(c, ',' | '.') && !separator) || !text[next..].starts_with(digit) {
                break;
            }
            special |= separator;
        }
        end = next;
    }
    // Even ordinary punctuation can leave a truncated grammar match
    // (for example, a price of one in "minus $A1.2.3").
    if at + end > span.end as usize {
        return true;
    }
    special
        && [NumberNotation::LatinUs, NumberNotation::LatinEu].iter().all(|&style| {
            turbo_numeric::scan::parse(&text[..end], 0, false, style, &mut String::new())
                .is_none_or(|n| n.numeral_end != end)
        })
}

/// "and" before the cents is optional. A longer word like
/// "centimeters" belongs to another amount.
fn mixed_minor(tail: &str) -> bool {
    let word = |s: &str, prefix: &str| {
        s.get(..prefix.len()).is_some_and(|w| w.eq_ignore_ascii_case(prefix))
            && turbo_numeric::scan::boundary_after(s, prefix.len())
    };
    let mut rest = tail.trim_start();
    if word(rest, "and") {
        rest = rest[3..].trim_start();
    }
    let mut after = rest.trim_start_matches(digit);
    if after.len() < rest.len()
        && let Some(frac) = after.strip_prefix(['.', ',', '．', '\u{66b}'])
        && frac.starts_with(digit)
    {
        after = frac.trim_start_matches(digit);
    }
    let unit = after.trim_start();
    (word(unit, "cent") || word(unit, "cents")) && mixed_numeral(&rest[..rest.len() - after.len()])
}

/// The cursor may have stopped before a malformed continuation that
/// the grammar rejected. Never offer the remaining unsigned fragment.
pub(crate) fn invalid_price(src: &str, span: Span) -> bool {
    let raw = &src[span.range()];
    if invalid_group(src, span) {
        return true;
    }
    if !raw.contains('$') || !raw.ends_with(digit) {
        return false;
    }
    let tail = &src[span.end as usize..];
    let Some(mark) = tail.chars().next() else { return false };
    if mark.is_whitespace() {
        // Only an integer can continue into more groups or take cents.
        // In $40.50 200 pages, 200 is a separate count.
        let Some((_, number)) = raw.split_once('$') else { return false };
        let Some(start) = number.find(digit) else { return false };
        let mut end = span.end as usize;
        let lead = &number[start..];
        // The cursor may already have consumed some groups, stopping
        // at the first ordinary space after a thin or nonbreaking space.
        if !lead.chars().all(|c| digit(c) || grouping_space(c)) {
            use turbo_analysis_layers::NumberNotation;
            return mixed_minor(tail)
                && [NumberNotation::LatinUs, NumberNotation::LatinEu].iter().any(|&style| {
                    // 40.00 can take cents just as 40 can.
                    let mut digits = String::new();
                    turbo_numeric::scan::parse(lead, 0, false, style, &mut digits).is_some_and(|n| {
                        n.numeral_end == lead.len() && digits.bytes().rev().take(n.scale as usize).all(|b| b == b'0')
                    })
                });
        }
        if lead.chars().take_while(|&c| digit(c)).count() <= 3 {
            // Keep every space group, including a fraction attached to
            // the last. The scanner can end at the very first space.
            while let Some(space) = src[end..].chars().next() {
                let group = &src[end + space.len_utf8()..];
                if !space_group(space, group) {
                    break;
                }
                end = src.len() - group.trim_start_matches(digit).len();
            }
            if end > span.end as usize {
                if let Some(mark) = src[end..].chars().next()
                    && price_separator(mark).is_some()
                    && src[end + mark.len_utf8()..].starts_with(digit)
                {
                    return true;
                }
                if let Some(frac) = src[end..].strip_prefix(['.', ','])
                    && frac.starts_with(digit)
                {
                    end = src.len() - frac.trim_start_matches(digit).len();
                }
                if let Some(power) = src[end..].strip_prefix(['e', 'E']) {
                    let digits = power.strip_prefix(['+', '-']).unwrap_or(power);
                    if digits.starts_with(digit) {
                        end = src.len() - digits.trim_start_matches(digit).len();
                    }
                }
                if mixed_numeral(&src[span.start as usize..end]) {
                    return true;
                }
                // A second decimal, group or exponent mark starts a malformed
                // continuation that a shorter cursor prefix must not bypass.
                if let Some(mark) = src[end..].chars().next()
                    && (matches!(mark, ',' | '.' | 'e' | 'E') || price_separator(mark).is_some())
                {
                    let rest = &src[end + mark.len_utf8()..];
                    let digits =
                        if matches!(mark, 'e' | 'E') { rest.strip_prefix(['+', '-']).unwrap_or(rest) } else { rest };
                    if digits.starts_with(digit) {
                        return true;
                    }
                }
            }
        }
        return mixed_minor(&src[end..]);
    }
    if !matches!(mark, ',' | '.' | 'e' | 'E') && price_separator(mark).is_none() {
        return false;
    }
    let digits = &tail[mark.len_utf8()..];
    let after = digits.trim_start_matches(digit);
    after.len() < digits.len()
        && (price_separator(mark).is_some() || mixed_numeral(&src[span.start as usize..src.len() - after.len()]))
}

/// Merge dollar amounts written with non-ASCII digits in source order.
/// Keep the entire price, including a negation, cents or a rate unit.
/// As in the scanner, a single numeral uses one digit block.
fn with_folded_dollars(text: &str, original: Money, folded: &Money, origin: &[u32]) -> Money {
    let mut out = Money::new(original.spans.view());
    let mut unchanged = original.spans.iter().peekable();
    let copy = |out: &mut Money, ix| {
        out.push_with_per(original.get(ix), original.per(ix).unwrap_or_default());
    };
    for (ix, sp) in folded.spans.iter() {
        let per = folded.per(ix).unwrap_or_default();
        let span = Span::new(origin[sp.start as usize], origin[sp.end as usize]);
        let raw = &text[span.range()];
        if !raw.contains('$') || !raw.chars().any(|c| (!c.is_ascii() && digit(c)) || price_separator(c).is_some()) {
            continue;
        }
        // Discard partial readings even if the complete numeral is
        // invalid. Otherwise $A1,２00 can leave a price of one dollar.
        while let Some((j, prior)) = unchanged.next_if(|(_, s)| s.start < span.end) {
            if prior.end <= span.start {
                copy(&mut out, j);
            }
        }
        if mixed_numeral(raw) {
            continue;
        }
        let mut m = folded.get(ix);
        m.span = span;
        out.push_with_per(m, per);
    }
    for (ix, _) in unchanged {
        copy(&mut out, ix);
    }
    out
}

/// The oldest age a query's `age N` or `aged N` states. Past it the
/// number is something else (`age 2024 report`) and keeps its own reading.
const OLDEST_AGE: f64 = 150.0;

/// The words that make the `age` after them an era or a title, not a
/// person's age (`ice age 2`, `stone age 3 tools`, `dragon age 2`). A
/// closed list: a word that also describes what is searched for (`new
/// age 3 toys`) is not in it.
const ERAS: [&str; 12] =
    ["atomic", "bronze", "copper", "dark", "dragon", "gilded", "golden", "ice", "iron", "jazz", "space", "stone"];

/// Whether the quantity at `span` opens with the bare word `age` right
/// after one of [`ERAS`], across spaces alone. A hyphen joins the two
/// into one word the grammar reads no age in.
fn after_an_era(text: &str, span: Span) -> bool {
    let surface = &text[span.range()];
    let opens = surface.get(..3).is_some_and(|w| w.eq_ignore_ascii_case("age"))
        && !surface[3..].starts_with(char::is_alphanumeric);
    let before = text[..span.start as usize].trim_end_matches(' ');
    let word = before.rsplit(|c: char| !c.is_alphanumeric()).next().unwrap_or_default();
    opens && crate::lang_model::with_lowercase(word, |w| ERAS.contains(&w))
}

/// Whether the quantity at `span` is a spelled Spanish half before the
/// inch sign `in` (`medio in`, `media in`) that joins a unit before it
/// with `y`, in one paragraph. After `y` that `in` is the English word of
/// a mixed query (`3 km y medio in length`), as
/// [`turbo_grammar::lang::half_opens_unit`] reads it, so the half there is
/// no inch and leaves the quantity before it refused. A half inch with no
/// `y` before it (`medio in`) still reads.
fn half_after_y_before_in(text: &str, span: Span) -> bool {
    let mut words = text[span.range()].split_whitespace();
    let half = words.next().is_some_and(|w| w.eq_ignore_ascii_case("medio") || w.eq_ignore_ascii_case("media"));
    let inch = words.next().is_some_and(|w| w.eq_ignore_ascii_case("in")) && words.next().is_none();
    let before = &text[..span.start as usize];
    let word = before.trim_end();
    let gap = &before[word.len()..];
    let link = word.rsplit(|c: char| !c.is_alphanumeric()).next().is_some_and(|w| w.eq_ignore_ascii_case("y"));
    half && inch && link && !gap.is_empty() && !turbo_grammar::engine::paragraph_break_in(gap)
}

fn query_quantities(text: &str, quantities: Quantities, grammar: usize, full: bool) -> Quantities {
    let ambiguous = |i: Ix<Quantities>, span: Span| {
        let surface = &text[span.range()];
        (!full && ambiguous_storage(surface))
            || grammar == SPANISH && half_after_y_before_in(text, span)
            || match quantities.parsed_unit(i) {
                Some(Unit::Age(Age::Unstated)) if quantities.value(i).to_f64() > OLDEST_AGE => true,
                Some(Unit::Age(Age::Unstated)) if after_an_era(text, span) => true,
                Some(Unit::Age(_)) => !explicit_age(grammar, text, span),
                _ => false,
            }
    };
    if !quantities.spans.iter().any(|(i, span)| ambiguous(i, span)) {
        return quantities;
    }
    let mut kept = Quantities::new(quantities.spans.view());
    for (i, span) in quantities.spans.iter() {
        if !ambiguous(i, span) {
            kept.push(quantities.get(i));
        }
    }
    kept
}

impl Annotator for QueryGrammarAnnotator {
    const ID: &'static str = "turbo-query:grammar";
    const VERSION: &'static str = GrammarAnnotator::VERSION;
    type Reads = (View, Tokens);
    type Writes = (Numbers, Quantities, Ordinals, Money);

    fn annotate(&self, (view, tokens): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let inner = &*GRAMMARS[self.grammar];
        let full = crate::model::has_grammar_trigger(view.text(), tokens);
        let (numbers, mut quantities, ordinals, mut money) = if full {
            inner.annotate((view,))?
        } else {
            let quantities = inner.find_quantities(view.text(), view.id())?;
            (Numbers::new(view.id()), quantities, Ordinals::new(view.id()), Money::new(view.id()))
        };
        // A quantity written with other decimal digits is read in the
        // query's ASCII twin and keeps its place in the query.
        if let Some((twin, origin)) = ascii_digits(view.text()) {
            let (amounts, folded) = inner.find_quantities_and_money(&twin, view.id())?;
            quantities = at_origin(&amounts, &origin);
            if full && twin.contains('$') {
                money = with_folded_dollars(view.text(), money, &folded, &origin);
            }
        }
        Ok((numbers, query_quantities(view.text(), quantities, self.grammar, full), ordinals, money))
    }

    fn config_hash(&self) -> u64 {
        self.config_hash
    }
}

#[cfg(test)]
#[path = "grammar_step_tests.rs"]
mod tests;
