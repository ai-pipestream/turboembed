//! Dutch dates, times, durations, ranges and sets, built on the Dutch
//! number rules: `22 april`, `morgen om 8:00`, `half acht`, `kwart voor
//! drie`, `van 5 tot 6 's middags`, `maandagmiddag`, `de komende drie
//! dagen`, `over twee weken`, `elke maandag om 16.00`, `eind van de
//! maand`.
//!
//! The categories, the values and most builders are those of the English
//! time grammar ([`crate::lang::en::time`]): the words, their order and
//! the readings Dutch has of its own (`half acht` is 7:30, a date puts
//! the day first) are Dutch. The lexer cuts a day and a part of it
//! written as one word (`morgenavond`, `vanmiddag`) into glued words.
//! docs/grammar.md lists what the rules read.

mod clock;
mod compose;
mod date;
mod duration;
mod lexicon;
mod range;
mod set;

use std::sync::OnceLock;

use crate::engine::{Ctx, Dim, Grammar, Kind, Lexicon, Node, NumeralStyle, Output, Rule, WordForms};

pub(crate) use crate::lang::en::time::{ABBR, AMBIG, PLURAL, SHORT};

use super::{DIMS as NUMBER_DIMS, DUTCH, NUMERAL};

// Word classes.
pub(crate) const MONTH: Dim = Dim(NUMBER_DIMS);
pub(crate) const WEEKDAY: Dim = Dim(NUMBER_DIMS + 1);
pub(crate) const UNIT: Dim = Dim(NUMBER_DIMS + 2);
pub(crate) const PART: Dim = Dim(NUMBER_DIMS + 3);
pub(crate) const DAYWORD: Dim = Dim(NUMBER_DIMS + 4);
pub(crate) const RELW: Dim = Dim(NUMBER_DIMS + 5);
pub(crate) const SEASON: Dim = Dim(NUMBER_DIMS + 6);
pub(crate) const HOLIDAY: Dim = Dim(NUMBER_DIMS + 7);
pub(crate) const SETWORD: Dim = Dim(NUMBER_DIMS + 8);
// Pieces, as in the English grammar.
pub(crate) const DIG: Dim = Dim(NUMBER_DIMS + 9);
pub(crate) const YEAR: Dim = Dim(NUMBER_DIMS + 10);
pub(crate) const MDAY: Dim = Dim(NUMBER_DIMS + 11);
/// An hour, perhaps with minutes, that is a time only where the text
/// around it says so: `om 5`, `5 tot 6 's middags`.
pub(crate) const BARE: Dim = Dim(NUMBER_DIMS + 12);
pub(crate) const TO: Dim = Dim(NUMBER_DIMS + 13);
pub(crate) const QTR: Dim = Dim(NUMBER_DIMS + 14);
pub(crate) const MD: Dim = Dim(NUMBER_DIMS + 15);
pub(crate) const WD: Dim = Dim(NUMBER_DIMS + 16);
pub(crate) const DOM: Dim = Dim(NUMBER_DIMS + 17);
pub(crate) const AMOUNT: Dim = Dim(NUMBER_DIMS + 18);
pub(crate) const LRANGE: Dim = Dim(NUMBER_DIMS + 19);
pub(crate) const DPOINT: Dim = Dim(NUMBER_DIMS + 20);
pub(crate) const TPOINT: Dim = Dim(NUMBER_DIMS + 21);
/// A part of the day said after a clock time: `'s middags`, `in de
/// avond`.
pub(crate) const OF_PART: Dim = Dim(NUMBER_DIMS + 22);
/// Half an hour before an hour: `half acht` is 7:30.
pub(crate) const HALF: Dim = Dim(NUMBER_DIMS + 23);
// Readings.
pub(crate) const CLOCK: Dim = Dim(NUMBER_DIMS + 24);
pub(crate) const PARTD: Dim = Dim(NUMBER_DIMS + 25);
pub(crate) const DATE: Dim = Dim(NUMBER_DIMS + 26);
pub(crate) const HOL: Dim = Dim(NUMBER_DIMS + 27);
pub(crate) const MONTHD: Dim = Dim(NUMBER_DIMS + 28);
pub(crate) const PERIOD: Dim = Dim(NUMBER_DIMS + 29);
pub(crate) const DT: Dim = Dim(NUMBER_DIMS + 30);
pub(crate) const DTP: Dim = Dim(NUMBER_DIMS + 31);
pub(crate) const DUR: Dim = Dim(NUMBER_DIMS + 32);
pub(crate) const TRANGE: Dim = Dim(NUMBER_DIMS + 33);
pub(crate) const RANGE: Dim = Dim(NUMBER_DIMS + 34);
pub(crate) const SET: Dim = Dim(NUMBER_DIMS + 35);
pub(crate) const MODED: Dim = Dim(NUMBER_DIMS + 36);
pub(crate) const SEP: Dim = Dim(NUMBER_DIMS + 37);
/// `'s`, with a straight or a curly apostrophe.
pub(crate) const APOS: Dim = Dim(NUMBER_DIMS + 38);
/// `eind van de dag` or `einde van de dag`.
pub(crate) const END_DAY: Dim = Dim(NUMBER_DIMS + 39);
/// A bound of an interval, perhaps after an article: `de vorige week`.
pub(crate) const ADPOINT: Dim = Dim(NUMBER_DIMS + 40);
pub(crate) const SHIFT_LENGTH: Dim = Dim(NUMBER_DIMS + 41);
const DIMS: u16 = NUMBER_DIMS + 42;

/// The `-s` form of a part of the day, said after `'s`: `'s avonds`.
pub(crate) const GENITIVE: u8 = 1 << 6;

/// The dims whose values are times.
const TIME_OUTPUT: [Dim; 17] =
    [BARE, CLOCK, PARTD, DATE, HOL, MONTHD, PERIOD, DT, DTP, DUR, TRANGE, RANGE, SET, MODED, WD, DOM, MD];

/// Relation words that bound an extended timestamp, read outside the
/// chart: `vanaf` bounds it as the since bound it reads before a month
/// or a year (`> 5 uur vanaf juli`), and the signed length beside it
/// keeps its own reading.
static ISO_RELATIONS: &[(&[&str], turbo_analysis_layers::Relation)] =
    &[(&["vanaf"], turbo_analysis_layers::Relation::Since)];

/// The Dutch time grammar.
pub struct DutchTimes {
    lexicon: OnceLock<Lexicon>,
    query: bool,
}

/// The document grammar; its lexicon and rules are put together on first use.
pub static DUTCH_TIMES: DutchTimes = DutchTimes { lexicon: OnceLock::new(), query: false };
/// The query grammar: the same rules in the same order, with `tot` before
/// a whole day, month, year or other period taking in that period.
pub(crate) static DUTCH_QUERY_TIMES: DutchTimes = DutchTimes { lexicon: OnceLock::new(), query: true };

static RULES: OnceLock<Vec<Rule>> = OnceLock::new();
static QUERY_RULES: OnceLock<Vec<Rule>> = OnceLock::new();

impl WordForms for DutchTimes {
    fn folds(&self) -> bool {
        true
    }

    fn split(&self, word: &str, cuts: &mut Vec<u32>) {
        DUTCH.split(word, cuts);
        if cuts.is_empty() {
            split_day_part(self.lexicon(), word, cuts);
        }
    }
}

/// Cuts a day and a part of it written as one word: `morgenavond`,
/// `maandagmiddag`, `vanochtend`, `zondagmorgen`.
fn split_day_part(lexicon: &Lexicon, word: &str, cuts: &mut Vec<u32>) {
    if !word.bytes().all(|b| b.is_ascii_lowercase()) || !lexicon.lookup(word).is_empty() {
        return;
    }
    let day = |w: &str| {
        w == "van" || lexicon.lookup(w).iter().any(|e| (e.dim == WEEKDAY || e.dim == DAYWORD) && e.flags & PLURAL == 0)
    };
    let part = |w: &str| lexicon.lookup(w).iter().any(|e| e.dim == PART && e.flags & (PLURAL | GENITIVE) == 0);
    if let Some(i) = (2..word.len().saturating_sub(3)).find(|&i| day(&word[..i]) && part(&word[i..])) {
        cuts.push(i as u32);
    }
}

impl Grammar for DutchTimes {
    fn name(&self) -> &'static str {
        if self.query { "nl-query-times" } else { "nl-times" }
    }

    fn calendar_categories(&self) -> Option<crate::engine::rule::CalendarCategories> {
        Some(crate::engine::rule::CalendarCategories { month: MONTH, day: MDAY, unit: UNIT, join: TO, range: RANGE })
    }

    fn lexicon(&self) -> &Lexicon {
        crate::lang::concat_lexicon(&self.lexicon, super::lexicon::ENTRIES, || lexicon::ENTRIES.to_vec())
    }

    fn rules(&self) -> &'static [Rule] {
        let document = crate::lang::concat_rules(
            &RULES,
            &[
                DUTCH.rules(),
                clock::RULES,
                date::RULES,
                compose::RULES,
                compose::COMPARISONS,
                duration::RULES,
                set::RULES,
                range::RULES,
                range::SIGNED_RULES,
                range::COUNTED_RULES,
            ],
        );
        if !self.query {
            return document;
        }
        let until: crate::engine::Build = crate::lang::en::time::range::b_until_period;
        let through: crate::engine::Build = range::b_until_including;
        let article = range::b_until_after_article;
        let until_counted: crate::engine::Build = range::until_counted_query;
        let builds = [
            ("moded_until", until),
            ("moded_until_including", through),
            ("moded_until_de", article),
            ("moded_until_het", article),
            ("moded_until_counted", until_counted),
            ("moded_until_counted_de", until_counted),
            ("moded_until_counted_het", until_counted),
        ];
        crate::lang::rebuild_rules(&QUERY_RULES, document, &builds)
    }

    fn dims(&self) -> u16 {
        DIMS
    }

    fn numeral(&self) -> Dim {
        NUMERAL
    }

    fn style(&self) -> NumeralStyle {
        DUTCH.style()
    }

    fn words(&self) -> &dyn WordForms {
        self
    }

    fn notation(&self) -> turbo_analysis_layers::NumberNotation {
        DUTCH.notation()
    }

    fn output(&self, dim: Dim) -> Option<Output> {
        TIME_OUTPUT.contains(&dim).then_some(Output::Time)
    }

    fn iso_datetimes(&self) -> bool {
        true
    }

    fn iso_relations(&self) -> &'static [(&'static [&'static str], turbo_analysis_layers::Relation)] {
        ISO_RELATIONS
    }

    fn iso_relation_holds(&self, text: &str, phrase_start: usize) -> bool {
        // `vanaf` binds a timestamp only beside a signed length: the
        // sign compares the length, and the bound reads beside it
        // (`> 5 uur vanaf 2026-07-14T15:00`, as `> 5 uur vanaf juli`).
        // A bare `vanaf` leaves the stamp plain, as it always did.
        let Some(head) = text.get(phrase_start..) else { return false };
        if !(head.get(..5).is_some_and(|word| word.eq_ignore_ascii_case("vanaf"))
            && !head.as_bytes().get(5).is_some_and(u8::is_ascii_alphanumeric))
        {
            return true;
        }
        let space = crate::time::comparison::horizontal_space;
        let signed = |at: usize| {
            let before = text[..at].trim_end_matches(space);
            before.ends_with(['>', '<', '\u{2265}', '\u{2264}', '\u{2a7e}', '\u{2a7d}'])
                || before.ends_with('=') && before[..before.len() - 1].trim_end_matches(space).ends_with(['>', '<'])
        };
        crate::time::iso::counted::words_before(text, phrase_start)
            .get(1)
            .is_some_and(|&(at, w)| w.bytes().all(|b| b.is_ascii_digit()) && signed(at))
    }

    fn time_zone_context(&self, dim: Dim) -> bool {
        dim == LRANGE
    }

    fn keep(&self, output: Output, node: &Node, ctx: &Ctx<'_>) -> bool {
        output == Output::Time && keep(self.rules(), node, ctx, self.query)
    }
}

/// Words before a clock time said as a bare hour: `om 5`, `rond 11 uur`.
const CLOCK_CUES: &[&str] = &["om", "rond", "omstreeks", "tegen"];

/// Whether a bare hour opens a range of hours that ends in `uur`:
/// `tussen 3 en 5 uur`, `van 9 tot 11 uur`.
fn opens_hour_range(ctx: &Ctx<'_>) -> bool {
    let w = |i: usize| (i < ctx.lexed.len()).then(|| ctx.word(i));
    ctx.before().is_some_and(|b| matches!(ctx.word(b), "tussen" | "van"))
        && matches!(w(ctx.end), Some("en" | "tot"))
        && ctx.end + 1 < ctx.lexed.len()
        && ctx.lexeme(ctx.end + 1).kind == Kind::Numeral
        && w(ctx.end + 2) == Some("uur")
}

/// Whether an hour in `uur` closes such a range.
fn closes_hour_range(ctx: &Ctx<'_>) -> bool {
    ctx.start >= 3
        && matches!(ctx.word(ctx.start - 1), "en" | "tot")
        && ctx.lexeme(ctx.start - 2).kind == Kind::Numeral
        && matches!(ctx.word(ctx.start - 3), "tussen" | "van")
}

/// Words that make an ambiguous month or weekday (`zo`, `di`, `jan`) a
/// time.
const CUES: &[&str] = &[
    "op",
    "van",
    "vanaf",
    "tot",
    "tussen",
    "sinds",
    "na",
    "voor",
    "in",
    "elke",
    "iedere",
    "deze",
    "volgende",
    "vorige",
    "komende",
    "afgelopen",
    "aanstaande",
];

/// Whether the first word of the mention is a word with another common
/// sense, as `zo` and `jan` are.
fn starts_ambiguous(ctx: &Ctx<'_>, dim: Dim) -> bool {
    DUTCH_TIMES.lexicon().lookup(ctx.word(ctx.start)).iter().any(|e| e.dim == dim && e.flags & AMBIG != 0)
}

/// Whether a mention ends in an abbreviation's period with the sentence
/// going on after it: `zat. om 5 uur`, not `... in de problemen zat.`.
fn abbreviation_dot(ctx: &Ctx<'_>) -> bool {
    ctx.is_punct(ctx.end - 1, '.') && ctx.after().is_some_and(|a| ctx.lexeme(a).kind == Kind::Word)
}

fn rule_name(rules: &[Rule], node: &Node) -> &'static str {
    rules.get(usize::from(node.rule)).map_or("", |r| r.name)
}

fn is_currency(c: char) -> bool {
    turbo_unicode::category::general_category(c) == turbo_unicode::category::GeneralCategory::Sc
}

/// A number following `decennium` can count a time unit (`5 jaar`,
/// `90 jaar`, `100 jaar`). A full decade year and `00` keep their
/// decade reading even before a unit.
fn counts_after_decennium(ctx: &Ctx<'_>, a: usize) -> bool {
    let word = ctx.word(a);
    let full_decade = word.len() == 4 && !word.starts_with('0') && word.ends_with('0');
    !full_decade
        && word != "00"
        && ctx.joins_previous(a + 1)
        && DUTCH_TIMES.lexicon().lookup(ctx.word(a + 1)).iter().any(|e| e.dim == UNIT)
}

/// Whether the numeral at `a` goes on naming the unit the match ends
/// in. A unit a rule numbers can judge its number, as the English
/// `numbers_the_unit` does: a week number a year has (`week 31`,
/// within two figures), a full year (`jaar 2008`), or a decade's
/// digits (`decennium 90`); a number none of those rules takes
/// (`het jaar 200`) names nothing. Any other unit keeps standing down
/// before a numeral, as `het kwartaal 3` does.
fn numeral_goes_on(ctx: &Ctx<'_>, a: usize) -> bool {
    if ctx.lexeme(a).kind != Kind::Numeral || ctx.end == 0 {
        return false;
    }
    let word = ctx.word(a);
    match ctx.word(ctx.end - 1) {
        "week" => word.len() <= 2 && word.parse::<u8>().is_ok_and(|n| (1..=53).contains(&n)),
        "jaar" | "jr" => word.len() == 4 && word.parse::<i64>().is_ok_and(|n| (1000..3000).contains(&n)),
        "decennium" => {
            !counts_after_decennium(ctx, a)
                && (word.len() == 2 || word.len() == 4 && !word.starts_with('0'))
                && word.parse::<i64>().is_ok_and(|n| n % 10 == 0)
        }
        _ => true,
    }
}

/// Whether a candidate stands as a mention in its context.
fn keep(rules: &[Rule], node: &Node, ctx: &Ctx<'_>, query: bool) -> bool {
    // Two times on either side of a paragraph break are no single
    // mention, as in the English and Spanish keeps.
    if ctx.has_paragraph_break() {
        return false;
    }
    // The lexeme stream hides a skipped web-address chunk, but a match
    // spanning it would surface the address, so it joins no two times.
    if ctx.has_skipped_address() {
        return false;
    }
    let before = ctx.before().map(|p| ctx.word(p));
    let after = ctx.after().map(|a| ctx.word(a));
    // Not inside a run of numbers joined by hyphens or slashes: a phone
    // number, a code, an identifier.
    let joined = |p: usize, q: usize| {
        let (a, b) = (ctx.lexeme(p), ctx.lexeme(q));
        b.glued && matches!(ctx.punct(if a.kind == Kind::Punct { p } else { q }), Some('-' | '/'))
    };
    if let Some(p) = ctx.before()
        && p > 0
        && ctx.lexeme(p).kind == Kind::Punct
        && joined(p - 1, p)
        && ctx.lexeme(ctx.start).glued
        && ctx.lexeme(p - 1).kind == Kind::Numeral
    {
        return false;
    }
    if let Some(a) = ctx.after()
        && a + 1 < ctx.lexed.len()
        && ctx.lexeme(a).kind == Kind::Punct
        && ctx.lexeme(a).glued
        && joined(a, a + 1)
        && ctx.lexeme(a + 1).kind == Kind::Numeral
    {
        return false;
    }
    // `om 14:30 uren` is one clock, not `14` and `30 uren`, and `witte
    // donderdag` one holiday.
    if crate::lang::en::time::clock::starts_inside_clock(ctx) || date::splits_holiday(ctx) {
        return false;
    }
    // Not money: `$12 december`.
    let start = ctx.lexeme(ctx.start);
    if (start.glued || start.kind == Kind::Numeral)
        && let Some(p) = ctx.before()
        && ctx.punct(p).is_some_and(is_currency)
    {
        // In a query like `5,50€ 1/2/2026` the sign closes the price.
        // A separate full date keeps its Dutch day and month order,
        // including when the date opens a longer match with a clock.
        // A duration can also open a shift: 5€ 1/2 uur geleden.
        let after_price = query
            && !start.glued
            && ctx.lexeme(p).glued
            && p > 0
            && ctx.lexeme(p - 1).kind == Kind::Numeral
            && (ctx.nodes_at(ctx.start, DATE).any(|date| {
                date.end <= node.end
                    && matches!(rule_name(rules, date), "date_dmy_slash" | "date_dmy_dash" | "date_dmy_dot")
            }) || (node.dim == DT && ctx.nodes_at(ctx.start, DUR).any(|duration| duration.end < node.end)));
        if !after_price {
            return false;
        }
    }
    let not_amount = !matches!(after, Some("%" | "procent" | "per" | "euro" | "dollar" | "cent" | "€" | "$"));
    match rule_name(rules, node) {
        // `om 5`, `om 6.45`, never `6.45 procent`.
        _ if node.dim == BARE => {
            (before.is_some_and(|b| CLOCK_CUES.contains(&b)) || opens_hour_range(ctx)) && not_amount
        }
        // `om 9 uur of 10 uur`: a list of clock times goes on.
        "clock_uur" => {
            before.is_some_and(|b| CLOCK_CUES.contains(&b))
                || matches!(before, Some("of" | "en")) && ctx.start >= 2 && ctx.word(ctx.start - 2) == "uur"
                || closes_hour_range(ctx)
        }
        "clock_dot" | "clock_om_dot" => not_amount,
        // `op de 18e`, `op 29e`.
        "dom_the" | "dom_ordinal" | "date_dom" => before == Some("op"),
        "monthd_month" | "wd" | "wd_dot" | "date_wd" => {
            !starts_ambiguous(ctx, MONTH) && !starts_ambiguous(ctx, WEEKDAY)
                || before.is_some_and(|b| CUES.contains(&b))
                || (rule_name(rules, node) == "monthd_month"
                    && after.is_some_and(|a| DUTCH_TIMES.lexicon().lookup(a).iter().any(|e| e.dim == MONTH)))
                || abbreviation_dot(ctx)
        }
        "moded_before" => {
            !matches!(before, Some("plan" | "meeting" | "boeking" | "reservering" | "afspraak"))
                || matches!(ctx.word(ctx.start + 1), "dec" | "volgende")
        }
        "moded_from" | "moded_from_de" | "moded_from_het" | "moded_from_hour" | "opening_hours" => {
            // A count of minutes under a sign is a length, not a clock:
            // `pauze > 30 minuten vanaf juli` reads its `vanaf` bound, as
            // `> 5 uur vanaf juli` does. The guard keeps serving minutes
            // of a clock (`10:15 minuten vanaf ...` moves, and binds
            // nothing on its own).
            let signed_count = ctx.start >= 2 && {
                let p = ctx.start - 1;
                let sign = matches!(
                    ctx.word(p.saturating_sub(2)),
                    ">" | "<" | "\u{2265}" | "\u{2264}" | "\u{2a7e}" | "\u{2a7d}"
                ) || p >= 3 && ctx.word(p - 2) == "=" && matches!(ctx.word(p - 3), ">" | "<");
                sign && ctx.lexeme(p - 1).kind == Kind::Numeral
            };
            not_amount
                && (signed_count
                    || !matches!(before, Some("minuut" | "minuten" | "min" | "seconde" | "seconden" | "sec")))
        }
        "moded_until" | "moded_until_including" | "moded_until_de" | "moded_until_het" => before != Some("terug"),
        "moded_the_start" => before != Some("aan"),
        "dt_clock_date" => !(ctx.word(ctx.start) == "om" && ctx.word(ctx.end - 1) == "vandaag"),
        // A meal alone is no time: `lunch eten`.
        "partd" => !matches!(ctx.word(ctx.start), "lunch" | "diner" | "ontbijt" | "avondeten" | "middageten"),
        // `30 minuten later`, but `later deze week`.
        "dt_later" => !matches!(after, Some("deze" | "dit" | "volgende" | "vandaag" | "morgen")),
        // `2018 of later`, a bound that ends the clause.
        "moded_or_later" | "moded_and_later" | "moded_and_after" | "moded_and_higher" => {
            ctx.after().is_none_or(|a| ctx.lexeme(a).kind == Kind::Punct)
        }
        // In `het jaar van vandaag tot vrijdag` the day starts a range.
        "period_the_unit_het" if after == Some("van") && ctx.joins_previous(ctx.end) => {
            !ctx.joins_previous(ctx.end + 1)
                || !DUTCH_TIMES.lexicon().lookup(ctx.word(ctx.end + 1)).iter().any(|e| e.dim == DAYWORD)
        }
        // `de week van 10 april` is the week of a day, `de week 31` the
        // week numbered; when the number opens a moved date (`de week 3
        // dagen vanaf vandaag`), `de week` still stands for this week.
        // A number that numbers no unit (`het jaar 200`) names nothing
        // either. `na`, `erna`, `daarna` and a month name go on naming
        // it too, and `het <unit>` stands down the same way.
        "period_the_unit" | "period_the_unit_het" => {
            let duration_after_van = ctx.after().is_some_and(|a| {
                ctx.word(a) == "van"
                    && ctx.joins_previous(a)
                    && a + 2 < ctx.lexed.len()
                    && ctx.lexeme(a + 1).kind == Kind::Numeral
                    && (a + 1..=a + 2).all(|i| ctx.joins_previous(i))
                    && DUTCH_TIMES.lexicon().lookup(ctx.word(a + 2)).iter().any(|e| e.dim == UNIT)
            });
            let named_van = ctx.after().is_some_and(|a| ctx.word(a) == "van" && ctx.joins_previous(a));
            (!named_van || duration_after_van)
                && ctx.after().is_none_or(|a| {
                    !ctx.joins_previous(a)
                        || (!matches!(ctx.word(a), "na" | "erna" | "daarna")
                            && (!numeral_goes_on(ctx, a)
                                && !crate::lang::en::time::range::NL_MONTHS.contains(&ctx.word(a))
                                || crate::lang::en::time::date::opens_moved_date(ctx, a, &DUTCH_TIMES, DT, DUR)))
                })
        }
        // A bound headed by `na` right after `tot de` or `tot het <unit>`
        // names that unit instead of bounding alone. With no `tot` it
        // bounds: `de dagen na kerst`.
        "moded_after" => {
            !(ctx.start >= 3
                && (ctx.start - 2..=ctx.start).all(|i| ctx.joins_previous(i))
                && ctx.word(ctx.start - 3) == "tot"
                && matches!(ctx.word(ctx.start - 2), "de" | "het")
                && DUTCH_TIMES.lexicon().lookup(ctx.word(ctx.start - 1)).iter().any(|e| e.dim == UNIT))
        }
        // A year in words needs `in`: `in tweeduizend twintig`.
        "period_year_spelled" => before == Some("in"),
        _ => true,
    }
}

/// Whether lexeme `i` opens the end of a `van` range: `tot`, `t/m`, `-`, `~`.
pub(super) fn opens_range_end(ctx: &Ctx<'_>, i: usize) -> bool {
    ctx.joins_previous(i)
        && (matches!(ctx.word(i), "tot" | "-" | "~" | "\u{2013}")
            || ctx.word(i) == "t" && i + 2 < ctx.lexed.len() && ctx.word(i + 1) == "/" && ctx.word(i + 2) == "m")
}

#[cfg(test)]
mod tests;
