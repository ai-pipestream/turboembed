//! English numbers with units, built on the number rules: lengths, areas,
//! volumes, weights, speeds, information, angles, temperatures, ages and
//! money (`6 ft 2 in`, `120 km/h`, `2 GB`, `minus 40 degrees`, `a
//! 5-year-old`, `$3.5m`, `C$ 16.4 million`, `13 dollars and 45 cents`).
//!
//! A unit word's lexicon entry points into a table of [`lexicon`]; rules
//! put units together (`square`, `per`, `/`, `cubic`, `metric`, a
//! country before a currency) and a number before or after a unit makes
//! a quantity. All quantities go to one output, [`Output::Quantity`], so
//! one reading wins where a text allows several (`two pounds` is a weight,
//! `361 million pounds` money). A unit named with no amount is a mention
//! too (`convert to fahrenheit`), unless the word has a common other
//! sense. docs/grammar-units.md lists what the rules read.

mod lexicon;
mod rules;

pub(crate) use rules::is_currency_sign;

use std::sync::OnceLock;

use crate::dec::Dec;
use crate::engine::{Ctx, Dim, Grammar, Kind, Lexicon, Node, NumeralStyle, Output, Rule};
use crate::unit::{Angle, CurrencyUnit, Generic, Length, Temperature, Unit, Weight};
use crate::value::Value;

use super::{DIMS as NUMBER_DIMS, ENGLISH, NUMERAL};

// Word classes.
/// A unit of measure (`km`, `pounds`), by its index in [`lexicon::UNITS`].
pub(crate) const UWORD: Dim = Dim(NUMBER_DIMS);
/// A money word or sign (`$`, `euros`, `cents`), by its index in
/// [`lexicon::MONEY`].
pub(crate) const CURW: Dim = Dim(NUMBER_DIMS + 1);
/// A currency code (`usd`), by its index in the code table.
pub(crate) const CODE: Dim = Dim(NUMBER_DIMS + 2);
/// A code for millions of a currency (`musd`).
pub(crate) const MCODE: Dim = Dim(NUMBER_DIMS + 3);
/// A country word (`swiss`), by its first row in [`lexicon::NATIONS`].
pub(crate) const NATION: Dim = Dim(NUMBER_DIMS + 4);
/// An SI prefix written as a word (`kilo`), with its power of ten.
pub(crate) const SIPRE: Dim = Dim(NUMBER_DIMS + 5);
/// A time word, a [`Time`].
pub(crate) const TIMEW: Dim = Dim(NUMBER_DIMS + 6);
/// A temperature scale (`celsius`, `f`).
pub(crate) const TSCALE: Dim = Dim(NUMBER_DIMS + 7);
/// `degree`, `deg`, `°`.
pub(crate) const DEG: Dim = Dim(NUMBER_DIMS + 8);
/// A multiplier glued to an amount of money (`m`, `bn`), with its power
/// of ten.
pub(crate) const MULT: Dim = Dim(NUMBER_DIMS + 9);
/// `in` and `"` for inches.
pub(crate) const INCHW: Dim = Dim(NUMBER_DIMS + 10);
// Pieces and readings.
/// A unit of measure, perhaps of several words.
pub(crate) const UNIT: Dim = Dim(NUMBER_DIMS + 11);
/// A currency.
pub(crate) const CUR: Dim = Dim(NUMBER_DIMS + 12);
/// A currency that may come before its amount (`$`, `USD`, `C$`).
pub(crate) const CURP: Dim = Dim(NUMBER_DIMS + 13);
/// A measured quantity.
pub(crate) const QTY: Dim = Dim(NUMBER_DIMS + 14);
pub(crate) const MONEY: Dim = Dim(NUMBER_DIMS + 15);
pub(crate) const AGE: Dim = Dim(NUMBER_DIMS + 16);
/// A digit number alone after a spaced minus: `- 5.5`. It goes to the
/// numbers output and no unit rule takes it.
pub(crate) const PLAIN_NEG: Dim = Dim(NUMBER_DIMS + 17);
const DIMS: u16 = NUMBER_DIMS + 18;

// Flags on unit words.
/// A word with a common other sense: a unit only after a number.
pub(crate) const AMBIG: u8 = 1;
/// A unit only in lowercase (`m`, not the `M` of a million).
pub(crate) const LOWER: u8 = 1 << 1;
/// An abbreviation that may take a period (`deg.`, `tsp.`).
pub(crate) const DOT: u8 = 1 << 2;
/// Money that may come before its amount.
pub(crate) const PREFIX: u8 = 1 << 3;
/// An information unit whose `b` says bits and `B` bytes.
pub(crate) const BITCASE: u8 = 1 << 4;
/// A unit written as a symbol or abbreviation.
pub(crate) const ABBR: u8 = 1 << 5;
/// Money only after a country word (`won`).
pub(crate) const NATION_ONLY: u8 = 1 << 6;
/// A country's short form that goes only before `$` (`C$`).
pub(crate) const ONLY_DOLLAR: u8 = 1 << 7;

/// A time word's meaning.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Time {
    Millisecond,
    Second,
    Minute,
    Hour,
    Day,
    Week,
    Month,
    Year,
}

impl Time {
    pub(crate) fn of(v: i64) -> Time {
        use Time::*;
        [Millisecond, Second, Minute, Hour, Day, Week, Month, Year][v as usize]
    }
}

/// The English unit grammar: the number grammar's rules and words, and
/// the unit rules after them.
pub struct EnglishUnits {
    lexicon: OnceLock<Lexicon>,
}

/// The one instance; its lexicon and rules are put together on first use.
pub static ENGLISH_UNITS: EnglishUnits = EnglishUnits { lexicon: OnceLock::new() };

/// Whether `word`, in the lexer's lookup form, names an English measure
/// or currency unit: the guard the signed-year bound reads (`> 2016 km`).
pub(crate) fn measure_unit_word(word: &str) -> bool {
    word.len() >= 2
        && (lexicon::UNITS.iter().any(|w| w.word == word && crate::unit::is_measure(w.unit))
            || lexicon::MONEY.iter().any(|w| w.word == word))
}

/// A unit that can take a count, excluding words that only link
/// amounts or qualify currencies. The caller supplies a lowercase word.
pub fn english_measure(word: &str) -> bool {
    ENGLISH_UNITS.lexicon().lookup(word).iter().any(|e| matches!(e.dim, UWORD | TIMEW | TSCALE | DEG))
}

/// An ISO code that the English grammar permits before a numeral.
/// Words such as ALL and TRY can follow an amount but cannot open it.
pub fn english_currency_prefix(raw: &str) -> bool {
    raw.len() == 3
        && raw.bytes().all(|b| b.is_ascii_uppercase())
        && ENGLISH_UNITS
            .lexicon()
            .lookup(&raw.to_ascii_lowercase())
            .iter()
            .any(|e| e.dim == CODE && e.flags & PREFIX != 0)
}

/// A range may start with a sign or code on either side of its price.
fn range_starts_with_price(prior: &str) -> bool {
    let marked = |s: &str| {
        s.ends_with(is_currency_sign)
            || s.split_whitespace()
                .next_back()
                .is_some_and(|w| w.len() == 3 && crate::unit::currency::code(&w.to_ascii_lowercase()).is_some())
    };
    if marked(prior) {
        return true;
    }
    let mut rest = prior;
    while rest.ends_with(|c| turbo_unicode::java::digit(c).is_some()) {
        rest = rest
            .trim_end_matches(|c| turbo_unicode::java::digit(c).is_some() || matches!(c, ',' | '.' | '’' | '\''))
            .trim_end();
        if marked(rest) {
            return true;
        }
    }
    false
}

/// In "under 20 € 12/25" the mark closes 20. A numeral in a
/// preceding phrase such as "July 5" provides no such evidence.
pub fn price_position(before: &str) -> bool {
    let head = before.trim_end();
    let head = head.strip_suffix(['-', '−', '+']).unwrap_or(head).trim_end();
    head.is_empty()
        || head.ends_with(['<', '>', '=', '≤', '≥', '(', ';'])
        || head.split_whitespace().next_back().is_some_and(|word| {
            if word.eq_ignore_ascii_case("and") || word.eq_ignore_ascii_case("to") {
                let prior = head[..head.len() - word.len()].trim_end();
                return range_starts_with_price(prior);
            }
            [
                "under", "over", "below", "above", "than", "between", "least", "most", "max", "min", "price", "pay",
                "cost", "budget", "priced", "minus", "negative",
            ]
            .iter()
            .any(|w| word.eq_ignore_ascii_case(w))
        })
}

pub(super) fn slash_pair_after(ctx: &Ctx<'_>, mark: usize) -> bool {
    let slash = mark + 2;
    slash + 1 < ctx.lexed.len()
        && ctx.is_punct(slash, '/')
        && ctx.lexeme(slash).glued
        && ctx.lexeme(slash + 1).glued
        && ctx.lexeme(slash + 1).kind == Kind::Numeral
}

/// A code or trailing sign between two numbers can close the first
/// price. A sign glued to the next number in "12/25$40 day pass"
/// opens the price instead. The caller has a count after the mark.
pub(super) fn closes_price(ctx: &Ctx<'_>, mark: usize) -> bool {
    mark > 0
        && ctx.lexeme(mark - 1).kind == Kind::Numeral
        && ctx.joins_previous(mark)
        && !ctx.lexeme(mark + 1).glued
        && (crate::unit::currency::code(ctx.word(mark)).is_some()
            || ctx.punct(mark).is_some_and(is_currency_sign)
                && (ctx.lexeme(mark).glued
                    || ctx.raw(mark - 1).contains(char::is_whitespace)
                    || price_position(&ctx.text[..ctx.lexeme(mark - 1).start as usize])))
}

/// The unit after a number may belong to a separate count or fraction
/// next to a price. A rate instead has a link, as in "$40 1/2 per hour".
pub(super) fn measurement_follows(ctx: &Ctx<'_>) -> bool {
    let Some(i) = ctx.after().filter(|&i| ctx.joins_previous(i)) else { return false };
    if measurement_at(ctx, i) {
        return true;
    }
    // The chart already has the fractional part of "500 1/2 hours",
    // "500½ hours" or "500 and a half hours". Even the shorter reading
    // of "€ 500" in "20 € 500½ hours" must see that unit.
    let part = i + usize::from(ctx.word(i) == "and");
    ctx.joins_previous(part)
        && ctx.nodes_at(part, super::NUM).any(|n| {
            super::rules::proper_fraction(&n.value)
                && ctx.joins_previous(n.end as usize)
                && measurement_at(ctx, n.end as usize)
        })
}

fn measurement_at(ctx: &Ctx<'_>, i: usize) -> bool {
    use turbo_unicode::Script::*;
    // An English unit can end where an unspaced script starts ("kg会议").
    let word = ctx
        .word(i)
        .split(|c: char| {
            !c.is_ascii()
                && turbo_unicode::category::general_category(c).is_letter()
                && matches!(
                    turbo_unicode::java::code_point::script(c as u32),
                    Han | Hiragana | Katakana | Hangul | Thai | Lao | Myanmar | Khmer | TaiLe | NewTaiLue | TaiViet
                )
        })
        .next()
        .unwrap_or_default();
    ctx.is_punct(i, '%')
        || ENGLISH.lexicon().lookup(word).iter().any(|e| e.dim == super::PCT_WORD)
        || english_measure(word)
}

/// Whether a word or sign right after a number names a unit there, as
/// this grammar reads it: a unit of measure (one that is only lowercase
/// when written so), a money word or sign other than one read only after
/// a country (`won`), a currency code (an ambiguous one such as `try`
/// only in capitals), a time word, a temperature scale, a degree or a
/// percent word; or a code the money reader takes after an amount (see
/// [`money_code`]). `word` is the lexer's lookup form and `raw` the text
/// as written.
pub(crate) fn unit_after_number(word: &str, raw: &str) -> bool {
    money_code(raw)
        || ENGLISH_UNITS.lexicon().lookup(word).iter().any(|e| match e.dim {
            UWORD => e.flags & LOWER == 0 || !raw.chars().any(char::is_uppercase),
            CURW => e.flags & NATION_ONLY == 0,
            CODE => e.flags & AMBIG == 0 || !raw.chars().any(char::is_lowercase),
            MCODE | TIMEW | TSCALE | DEG | super::PCT_WORD => true,
            _ => false,
        })
}

/// Whether `raw` is an ISO 4217 code that the money reader takes right
/// after an amount: any code it knows in capitals (`XCD`, `XAU`, `LVL`),
/// other than a testing code, or one of the few it also reads in
/// lowercase (`sek`, `usd`). Capitals with another common sense that the
/// unit grammar does not list (`the 2020 TOP 10`, `the 2021 STD report`)
/// are no code here.
fn money_code(raw: &str) -> bool {
    use turbo_numeric::money::{LOWERCASE_ISO_CODES, is_iso_currency, is_test_currency};
    let &[a, b, c] = raw.as_bytes() else { return false };
    let capitals = [a, b, c].iter().all(u8::is_ascii_uppercase);
    !ambiguous_code(raw)
        && (capitals || LOWERCASE_ISO_CODES.contains(&raw))
        && turbo_analysis_layers::Currency::new([a, b, c].map(|x| x.to_ascii_uppercase()))
            .is_some_and(|code| is_iso_currency(code) && !is_test_currency(code))
}

fn ambiguous_code(raw: &str) -> bool {
    matches!(raw, "TOP" | "STD" | "SIT")
}

/// A price noun distinguishes `the 2000 TOP limit` from `the 2020 TOP 10`.
/// The query shows the grammar this extra word only in that case. The query
/// token and the grammar lexeme can cut the noun differently (`limit:value`
/// is one token but two lexemes), so read its leading letters as the word
/// and check what follows that word for a domain or email tail.
pub fn currency_with_noun(code: &str, noun: &str, rest: &str) -> bool {
    if !ambiguous_code(code) {
        return false;
    }
    let len = noun.find(|c: char| !c.is_alphabetic()).unwrap_or(noun.len());
    let word = &noun[..len];
    let tail = if len < noun.len() { &noun[len..] } else { rest };
    let dot_tail = tail.strip_prefix('.').map(|s| if s.is_empty() { rest } else { s });
    if tail.starts_with(['@', '_', '/'])
        || tail.starts_with(char::is_alphanumeric)
        || dot_tail.is_some_and(|s| s.starts_with(char::is_alphanumeric))
    {
        return false;
    }
    let singular = word.strip_suffix(['s', 'S']).unwrap_or(word);
    ["limit", "fee", "price", "budget", "cap", "cost", "charge", "payment", "fine"]
        .iter()
        .any(|w| singular.eq_ignore_ascii_case(w))
}

static RULES: OnceLock<Vec<Rule>> = OnceLock::new();

impl Grammar for EnglishUnits {
    fn name(&self) -> &'static str {
        "en-units"
    }

    fn lexicon(&self) -> &Lexicon {
        self.lexicon.get_or_init(|| {
            let mut entries = super::lexicon::ENTRIES.to_vec();
            entries.extend(lexicon::entries());
            Lexicon::new(&entries)
        })
    }

    fn rules(&self) -> &'static [Rule] {
        crate::lang::signed_amount::unit_rules(&RULES, ENGLISH.rules(), rules::RULES, PLAIN_NEG)
    }

    fn dims(&self) -> u16 {
        DIMS
    }

    fn unit_dims_from(&self) -> u16 {
        NUMBER_DIMS
    }

    fn numeral(&self) -> Dim {
        NUMERAL
    }

    fn style(&self) -> NumeralStyle {
        ENGLISH.style()
    }

    fn output(&self, dim: Dim) -> Option<Output> {
        match dim {
            UNIT | CUR | QTY | MONEY | AGE => Some(Output::Quantity),
            PLAIN_NEG => Some(Output::Number),
            _ => ENGLISH.output(dim),
        }
    }

    fn keep(&self, output: Output, node: &Node, ctx: &Ctx<'_>) -> bool {
        match output {
            Output::Quantity => match node.value {
                Value::Unit(u) => self.bare(u, ctx),
                Value::Quantity(q) => self.stands(q.value(), q.unit(), ctx),
                _ => false,
            },
            _ => ENGLISH.keep(output, node, ctx),
        }
    }

    fn shadows(&self, ordinal: &Node) -> bool {
        ENGLISH.shadows(ordinal)
    }
}

/// Words near a bare `degrees` that make it an angle.
const ANGLE_CUES: &[&str] = &[
    "angle",
    "angled",
    "angles",
    "anticlockwise",
    "arc",
    "bank",
    "bend",
    "clockwise",
    "counterclockwise",
    "incline",
    "inclined",
    "latitude",
    "longitude",
    "pivot",
    "rotate",
    "rotated",
    "rotates",
    "rotating",
    "rotation",
    "slope",
    "spin",
    "tilt",
    "tilted",
    "turn",
    "turned",
    "turning",
    "turns",
];

/// Words near a bare `degrees` that make it a temperature, whatever else
/// is near.
const TEMPERATURE_CUES: &[&str] = &[
    "boil",
    "boiling",
    "boils",
    "cold",
    "colder",
    "cool",
    "fever",
    "freezing",
    "heat",
    "heated",
    "hot",
    "hotter",
    "oven",
    "temperature",
    "temperatures",
    "thermometer",
    "thermostat",
    "warm",
    "warmer",
    "weather",
];

/// Words that bound an amount, which a code never ends in.
const COMPARISON_WORDS: &[&str] = &[
    "above",
    "below",
    "exceeding",
    "fewer",
    "greater",
    "higher",
    "larger",
    "less",
    "lower",
    "more",
    "over",
    "smaller",
    "under",
];

/// Words near `pounds` that make it money.
const MONEY_CUES: &[&str] = &[
    "bid", "bought", "budget", "buy", "charge", "charged", "cost", "costing", "costs", "debt", "earn", "earned",
    "earns", "fee", "fees", "fine", "fined", "invest", "invested", "loan", "offer", "paid", "pay", "pays", "price",
    "priced", "prices", "profit", "profits", "raised", "rent", "revenue", "revenues", "salary", "sell", "sold",
    "spend", "spent", "wage", "wages", "worth",
];

impl EnglishUnits {
    /// Whether any word within a few lexemes of the match is in `cues`.
    fn near(&self, ctx: &Ctx<'_>, cues: &[&str], before: usize, after: usize) -> bool {
        let from = ctx.start.saturating_sub(before);
        let to = (ctx.end + after).min(ctx.lexed.len());
        (from..to).any(|i| ctx.lexeme(i).kind == Kind::Word && cues.contains(&ctx.word(i)))
    }

    /// The flags of lexeme `i`'s entries of category `dim`, or-ed.
    fn flags(&self, ctx: &Ctx<'_>, i: usize, dim: Dim) -> Option<u8> {
        let mut found = None;
        for e in self.lexicon().lookup(ctx.word(i)) {
            if e.dim == dim {
                found = Some(found.unwrap_or(0) | e.flags);
            }
        }
        found
    }

    /// Whether the token ending at lexeme `i`, its glued letters and
    /// digits, holds a word.
    fn word_in_token(&self, ctx: &Ctx<'_>, mut i: usize) -> bool {
        loop {
            let l = ctx.lexeme(i);
            if l.kind == Kind::Word {
                return true;
            }
            if l.kind != Kind::Numeral || !l.glued || i == 0 {
                return false;
            }
            i -= 1;
        }
    }

    /// Whether lexeme `i` is money that may come before an amount: `$`,
    /// `USD`.
    pub(super) fn money_sign(&self, ctx: &Ctx<'_>, i: usize) -> bool {
        self.flags(ctx, i, CURW).is_some_and(|f| f & PREFIX != 0)
            || self.flags(ctx, i, CODE).is_some_and(|f| f & PREFIX != 0)
    }

    /// Whether a unit named with no amount is a mention: its last word is
    /// a unit with no other common sense, and `cent` does not follow
    /// `per`.
    fn bare(&self, unit: Unit, ctx: &Ctx<'_>) -> bool {
        let last = ctx.end - 1;
        if ctx.lexeme(last).kind != Kind::Word {
            return false;
        }
        let plain = |dim: Dim| self.flags(ctx, last, dim).is_some_and(|f| f & (AMBIG | NATION_ONLY) == 0);
        let named = plain(UWORD) || plain(CURW) || plain(CODE) || self.flags(ctx, last, TSCALE) == Some(0);
        let per_cent = matches!(unit, Unit::Currency(CurrencyUnit::Minor(_)))
            && ctx.before().is_some_and(|p| ctx.word(p) == "per");
        named && !per_cent
    }

    /// Whether a quantity stands in its context.
    fn stands(&self, value: Dec, unit: Unit, ctx: &Ctx<'_>) -> bool {
        // A closing sign cannot open another amount in the next paragraph.
        // Reject the crossing match before it can displace either price.
        if matches!(unit, Unit::Currency(_)) && ctx.has_paragraph_break() {
            return false;
        }
        let (first, last) = (ctx.start, ctx.end - 1);
        // Not part of a code: `SCP-173 m`, `scp2-173m`, `24703 L-202`. A
        // comparison word before the hyphen names no code: `over-5 kg`.
        if let Some(p) = ctx.before()
            && p > 0
            && ctx.lexeme(first).glued
            && ctx.is_punct(p, '-')
            && ctx.lexeme(p).glued
            && self.word_in_token(ctx, p - 1)
            && !COMPARISON_WORDS.contains(&ctx.word(p - 1))
        {
            return false;
        }
        // Nor the start of a hyphenated word or code: `3 t-shirts`.
        if let Some(a) = ctx.after()
            && a + 1 < ctx.lexed.len()
            && ctx.is_punct(a, '-')
            && ctx.lexeme(a).glued
            && ctx.lexeme(a + 1).glued
            && ctx.lexeme(a + 1).is_alnum()
            && self.flags(ctx, last, UWORD).is_some_and(|f| f & ABBR != 0)
        {
            return false;
        }
        match unit {
            Unit::Temperature(Temperature::Degree) => {
                self.near(ctx, TEMPERATURE_CUES, 5, 3) || !self.near(ctx, ANGLE_CUES, 5, 3)
            }
            Unit::Angle(Angle::Degree) => !self.near(ctx, TEMPERATURE_CUES, 5, 3) && self.near(ctx, ANGLE_CUES, 5, 3),
            // `pounds` is money in millions, before `sterling`, or near
            // a word about money unless `of` follows (`2 pounds of
            // apples`); a weight otherwise.
            Unit::Weight(Weight::Pound) | Unit::Currency(CurrencyUnit::Generic(Generic::Pound))
                if matches!(ctx.word(last), "pound" | "pounds") =>
            {
                let next = ctx.after().map(|a| ctx.word(a));
                let money = value.abs() >= Dec::from_i64(1_000_000)
                    || next == Some("sterling")
                    || (next != Some("of") && self.near(ctx, MONEY_CUES, 6, 4));
                money == matches!(unit, Unit::Currency(_))
            }
            // A singular `turn` counts one turn or less: `a half turn`,
            // not `2 turn signals`.
            Unit::Angle(Angle::Turn) if ctx.word(last) == "turn" => value <= Dec::ONE,
            // `pm` is a picometer only near a word that makes the context
            // sub-atomic length rather than an afternoon hour (`2 pm is 2
            // picometer`).
            Unit::Length(Length::Picometer) if ctx.word(last) == "pm" => {
                self.near(ctx, &["picometer", "picometers", "picometre", "picometres", "nanometer", "nanometers"], 6, 6)
            }
            Unit::Currency(_) => {
                // A sign glued to a number goes with it: `$10 dollars` is
                // `$10`, `3 USD50` is `USD50`.
                let sign_before = ctx.lexeme(first).kind == Kind::Numeral
                    && ctx.lexeme(first).glued
                    && ctx.before().is_some_and(|p| self.money_sign(ctx, p));
                let sign_after = ctx.after().is_some_and(|a| {
                    ctx.lexeme(a).glued && ctx.lexeme(a).kind == Kind::Numeral && self.money_sign(ctx, last)
                });
                !sign_before && !sign_after
            }
            _ => true,
        }
    }
}

#[cfg(test)]
mod tests;
