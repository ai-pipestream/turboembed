//! English dates, times, durations, ranges and sets, built on the number
//! rules: `May twenty nine`, `tomorrow at 8am`, `from 5 to 6pm of April
//! 22`, `3.5 years`, `every Monday at 4pm`, `before the end of 2018`.
//!
//! A time node's value is a [`TimeValue`] kept in the parse's
//! [`crate::engine::Interned`] table; resolution against a reference date
//! happens after selection ([`fn@crate::time::resolve`]).
//!
//! The categories go from words (`MONTH`, `WEEKDAY`) through pieces that
//! are no mention on their own (`MDAY`, `BARE`) to the readings the
//! output takes: a day (`DATE`), a month (`MONTHD`), a longer period
//! (`PERIOD`), a time of day (`CLOCK`, `PARTD`), both (`DT`, `DTP`), a
//! duration, a range, a set or a modified reading. docs/grammar.md lists
//! what they read.

mod bare_day;
pub(crate) mod clock;
pub(crate) mod compared;
pub(crate) mod compose;
mod context;
pub(crate) mod date;
pub(crate) mod duration;
pub(crate) mod lexicon;
pub(crate) mod range;
pub(crate) mod set;

pub use date::{holiday_name_dash, holiday_weekday};

use std::sync::OnceLock;

use turbo_analysis_layers::Modifier;

use crate::engine::{Ctx, Dim, Grammar, Kind, Lexicon, Node, NumeralStyle, Output, Rule};
use crate::time::TimeValue;
use crate::time::spec::{Clock, DateSpec, Point, TimeOfDay, YearRef};
use crate::value::Value;

use super::{DIMS as NUMBER_DIMS, ENGLISH, NUMERAL};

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
pub(crate) const DECADEW: Dim = Dim(NUMBER_DIMS + 9);
// Pieces.
/// `am`, `p.m.`: 1 for the morning, 2 for the afternoon, 3 for either.
pub(crate) const AMPM: Dim = Dim(NUMBER_DIMS + 10);
/// An integer numeral written in plain digits, with their count.
pub(crate) const DIG: Dim = Dim(NUMBER_DIMS + 11);
pub(crate) const YEAR: Dim = Dim(NUMBER_DIMS + 12);
/// A day of the month, 1 to 31.
pub(crate) const MDAY: Dim = Dim(NUMBER_DIMS + 13);
/// An hour, perhaps with minutes, that is a time only where the text
/// around it says so: `at 5`, `5 to 6pm`.
pub(crate) const BARE: Dim = Dim(NUMBER_DIMS + 14);
/// A range connector: `to`, `-`, `till`, `through`.
pub(crate) const TO: Dim = Dim(NUMBER_DIMS + 15);
/// A quarter number: `q3`.
pub(crate) const QTR: Dim = Dim(NUMBER_DIMS + 16);
/// A month and a day of an open year.
pub(crate) const MD: Dim = Dim(NUMBER_DIMS + 17);
/// A weekday, alone or placed: `Friday`, `next Monday`, `Monday 21`.
pub(crate) const WD: Dim = Dim(NUMBER_DIMS + 18);
/// A day of an open month: `the 18th`.
pub(crate) const DOM: Dim = Dim(NUMBER_DIMS + 19);
/// A count for a duration, in thousandths: `3`, `a few`, `an`.
pub(crate) const AMOUNT: Dim = Dim(NUMBER_DIMS + 20);
/// A clock range that needs a date or a part of the day to stand:
/// `3-8`, `five to seven`.
pub(crate) const LRANGE: Dim = Dim(NUMBER_DIMS + 21);
/// Any reading that names a date or a period, for modifiers and ranges.
pub(crate) const DPOINT: Dim = Dim(NUMBER_DIMS + 22);
/// A clock time or a date with one, for modifiers.
pub(crate) const TPOINT: Dim = Dim(NUMBER_DIMS + 23);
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
/// A separator inside a written date: `/`, `-`.
pub(crate) const SEP: Dim = Dim(NUMBER_DIMS + 37);
pub(crate) const SHIFT_LENGTH: Dim = Dim(NUMBER_DIMS + 38);
/// A mixed clock and working-day duration written out of unit order.
const CLOCK_WORKING_DUR: Dim = Dim(NUMBER_DIMS + 39);
/// The `'s` of a possessive, with a straight or a curly apostrophe.
pub(crate) const POSS: Dim = Dim(NUMBER_DIMS + 40);
const DIMS: u16 = NUMBER_DIMS + 41;

// Flags on lexicon terms and pieces.
/// An abbreviation (`Sept`), which may take a period.
pub(crate) const ABBR: u8 = 1;
/// A word with a common other sense (`may`, `sun`), a time only beside
/// words that make it one.
pub(crate) const AMBIG: u8 = 1 << 1;
/// A plural (`Mondays`, `mornings`).
pub(crate) const PLURAL: u8 = 1 << 2;
/// A year written in two digits; a day of the month written as an
/// ordinal.
pub(crate) const SHORT: u8 = 1 << 3;
pub(crate) const ORDINAL: u8 = 1 << 3;
/// Written in words.
pub(crate) const SPELLED: u8 = 1 << 4;
/// `tonight`: today's night.
pub(crate) const TONIGHT: u8 = 1 << 5;

/// Relation words that bound an extended timestamp, which
/// [`crate::time::iso`] reads outside the chart: each phrase with the
/// relation the chart's point rules and the query give it (#4730).
/// `until`, `till` and `by` bound an instant as `before`, as
/// [`range::b_before`] reads them before a point; `as late as` is the
/// `until` bound an instant takes. A negation cue before a phrase
/// leaves the timestamp unsigned.
pub(crate) static ISO_RELATIONS: &[(&[&str], turbo_analysis_layers::Relation)] = &[
    (&["as", "early", "as"], turbo_analysis_layers::Relation::Since),
    (&["as", "late", "as"], turbo_analysis_layers::Relation::Until),
    (&["no", "later", "than"], turbo_analysis_layers::Relation::Before),
    (&["prior", "to"], turbo_analysis_layers::Relation::Before),
    (&["earlier", "than"], turbo_analysis_layers::Relation::Before),
    (&["later", "than"], turbo_analysis_layers::Relation::After),
    (&["before"], turbo_analysis_layers::Relation::Before),
    (&["after"], turbo_analysis_layers::Relation::After),
    (&["since"], turbo_analysis_layers::Relation::Since),
    (&["until"], turbo_analysis_layers::Relation::Before),
    (&["till"], turbo_analysis_layers::Relation::Before),
    (&["by"], turbo_analysis_layers::Relation::Before),
];

/// The dims whose values are times.
const TIME_OUTPUT: [Dim; 17] =
    [BARE, CLOCK, PARTD, DATE, HOL, MONTHD, PERIOD, DT, DTP, DUR, TRANGE, RANGE, SET, MODED, WD, DOM, MD];

/// The English time grammar.
pub struct EnglishTimes {
    query: bool,
}

/// The document grammar keeps the Recognizers-Text readings; its lexicon
/// and rules are put together on first use.
pub static ENGLISH_TIMES: EnglishTimes = EnglishTimes { query: false };
/// The query grammar: the same rules in the same order, with the builders
/// [`compose::query_rule`] swaps.
pub(crate) static ENGLISH_QUERY_TIMES: EnglishTimes = EnglishTimes { query: true };

static LEXICON: OnceLock<Lexicon> = OnceLock::new();
static RULES: OnceLock<Vec<Rule>> = OnceLock::new();
static QUERY_RULES: OnceLock<Vec<Rule>> = OnceLock::new();

impl Grammar for EnglishTimes {
    fn name(&self) -> &'static str {
        if self.query { "en-query-times" } else { "en-times" }
    }

    fn calendar_categories(&self) -> Option<crate::engine::rule::CalendarCategories> {
        Some(crate::engine::rule::CalendarCategories { month: MONTH, day: MDAY, unit: UNIT, join: TO, range: RANGE })
    }

    fn lexicon(&self) -> &Lexicon {
        crate::lang::concat_lexicon(&LEXICON, super::lexicon::ENTRIES, || lexicon::ENTRIES.to_vec())
    }

    fn rules(&self) -> &'static [Rule] {
        let document = crate::lang::concat_rules(
            &RULES,
            &[
                ENGLISH.rules(),
                clock::RULES,
                date::RULES,
                compose::RULES,
                compared::RULES,
                compared::IN,
                compared::length::RULES,
                duration::RULES,
                set::RULES,
                range::rules(),
                range::HEAD_LOWER,
                range::HEAD_UPPER,
            ],
        );
        if !self.query {
            return document;
        }
        QUERY_RULES
            .get_or_init(|| document.iter().map(|rule| range::loose_query_rule(compose::query_rule(rule))).collect())
    }

    fn dims(&self) -> u16 {
        DIMS
    }

    fn numeral(&self) -> Dim {
        NUMERAL
    }

    fn style(&self) -> NumeralStyle {
        ENGLISH.style()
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

    fn iso_move_units(&self) -> &'static [(&'static str, i64)] {
        crate::time::iso::counted::ENGLISH_UNITS
    }

    fn time_zone_context(&self, dim: Dim) -> bool {
        dim == LRANGE
    }

    fn link_times(&self, text: &str, parser: &crate::engine::Parser, mentions: &mut [crate::engine::Mention]) {
        set::link_clocked_weekdays(text, parser, mentions);
    }

    fn keep(&self, output: Output, node: &Node, ctx: &Ctx<'_>) -> bool {
        output == Output::Time
            && keep(self.rules(), node, ctx)
            && !date::cuts_impossible_spelled_day(ctx)
            && !(node.dim == RANGE && date::clipped_range(ctx, &node.value))
            && !(matches!(node.dim, DOM | DATE) && date::impossible_bare_day(ctx, &node.value))
            && !(matches!(node.dim, MD | DATE) && date::impossible_md(ctx, &node.value))
    }

    fn reserve_time(&self, parser: &crate::engine::Parser, id: u32, ctx: &Ctx<'_>) -> Option<u32> {
        let node = &parser.chart().nodes[id as usize];
        if matches!(node.dim, DATE | MD) && date::impossible_named_day_with_join(ctx, &node.value, true) {
            return Some(ctx.lexeme(ctx.end - 1).end);
        }
        None
    }
}

/// Words that make a bare `may` a month: `in May`, `since May`.
const MONTH_CUES: &[&str] = &[
    "in", "of", "since", "until", "till", "from", "to", "by", "before", "after", "during", "through", "thru", "early",
    "late", "mid", "next", "last",
];

/// Words after which `this may` is a month: the end of a clause.
fn ends_clause(ctx: &Ctx<'_>) -> bool {
    match ctx.after() {
        None => true,
        Some(a) => {
            ctx.lexeme(a).kind != Kind::Word
                || matches!(ctx.word(a), "to" | "and" | "or" | "through" | "thru" | "until")
        }
    }
}

/// Whether the first word of the mention is a word with another common
/// sense, as `may` and `sun` are.
fn starts_ambiguous(ctx: &Ctx<'_>, dim: Dim) -> bool {
    ENGLISH_TIMES.lexicon().lookup(ctx.word(ctx.start)).iter().any(|e| e.dim == dim && e.flags & AMBIG != 0)
}

pub use bare_day::{PICKS_DAY, picks_day};

/// Words before which `last` is a verb: `will last`, `shouldn't last`.
pub const VERB_CUES: &[&str] = &[
    "will", "would", "should", "shall", "can", "could", "may", "might", "must", "to", "t", "not", "does", "did", "do",
    "it", "they", "which", "that",
];

fn rule_name(rules: &[Rule], node: &Node) -> &'static str {
    rules.get(usize::from(node.rule)).map_or("", |r| r.name)
}

/// Where a length under a comparison head may stand.
const HEADED: compared::length::Dims = compared::length::Dims { length: DUR, moved: DT, bound: MODED, range: RANGE };

/// Whether a candidate stands as a mention in its context.
fn keep(rules: &[Rule], node: &Node, ctx: &Ctx<'_>) -> bool {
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
    // The weekday of `black friday`, `good-friday` or `ash wednesday` is no
    // weekday of its own. The two words are one name across a space inside
    // a paragraph or a dash glued on both sides: `all good - friday works`
    // and a `Friday` that opens the next paragraph keep their day.
    let names_holiday = |p: usize| date::holiday_weekday(ctx.word(p), ctx.word(ctx.start));
    let dash = |p: usize| {
        ctx.punct(p).is_some_and(|c| holiday_name_dash(c) && ctx.is_punct(p, c))
            && ctx.lexeme(p).glued
            && ctx.lexeme(ctx.start).glued
    };
    let spaced = |p: usize| names_holiday(p) && ctx.joins_previous(ctx.start);
    if ctx.before().is_some_and(|p| spaced(p) || (dash(p) && p > 0 && names_holiday(p - 1))) {
        return false;
    }
    // Not inside a run of numbers joined by hyphens or slashes: a phone
    // number, a code, an identifier (`138-2010-2015`).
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
        && !crate::lang::follows_impossible_day(ctx)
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
    if clock::starts_inside_clock(ctx) || duration::moves_unread_sum(rules, node, ctx) {
        return false;
    }
    // Not money: `$12 December 27`.
    let start = ctx.lexeme(ctx.start);
    if (start.glued || start.kind == Kind::Numeral) && ctx.before().and_then(|p| ctx.punct(p)).is_some_and(is_currency)
    {
        return false;
    }
    // A shorter reading inside `the day after next Monday` must not
    // reconnect a phrase split by a line break or skipped address.
    let day = if ctx.word(ctx.start) == "the" { ctx.start + 1 } else { ctx.start };
    let comparison = |word: &str| matches!(word, "after" | "before");
    let begins_day = day + 1 < ctx.end && ctx.word(day) == "day" && comparison(ctx.word(day + 1));
    let follows_day = before == Some("day") && comparison(ctx.word(ctx.start))
        || ctx.start >= 2 && before.is_some_and(comparison) && ctx.word(ctx.start - 2) == "day";
    if (begins_day || follows_day) && !crate::time::comparison::horizontal_gaps(ctx, ctx.start) {
        return false;
    }
    match rule_name(rules, node) {
        // `at 6`, `at 6.45`, never `6.45 percent`.
        _ if node.dim == BARE => before == Some("at") && !matches!(after, Some("%" | "percent" | "per")),
        // `on the 18th`, `on 29th`.
        "dom_the" | "dom_ordinal" | "date_dom" => before == Some("on"),
        // `on 5.12`.
        "md_dot" | "date_md_dot" => before == Some("on"),
        // `in May`, not `May I`. A bare lowercase `may` after `through`
        // or `thru` is the verb before a verb (`the drive thru may be
        // closed`); it is the month only where the clause ends or a date
        // word follows (`thru may`, `thru may 5`).
        "monthd_month" => {
            if !starts_ambiguous(ctx, MONTH) {
                true
            } else if matches!(before, Some("through" | "thru")) && ctx.raw(ctx.start) == "may" {
                ends_clause(ctx)
            } else {
                before.is_some_and(|b| MONTH_CUES.contains(&b))
            }
        }
        // `this May`, but not `this may take longer`.
        "monthd_rel" => {
            let ambiguous = ENGLISH_TIMES
                .lexicon()
                .lookup(ctx.word(ctx.start + 1))
                .iter()
                .any(|e| e.dim == MONTH && e.flags & AMBIG != 0);
            !ambiguous || ends_clause(ctx)
        }
        // `on Sun`, not `the sun`.
        "wd" | "date_wd" => {
            (!starts_ambiguous(ctx, WEEKDAY) || !matches!(before, Some("the" | "a")))
                && !(before == Some("easter") && matches!(ctx.word(ctx.start), "monday" | "sunday"))
        }
        "dt_date_at_clock" => !(before == Some("easter") && matches!(ctx.word(ctx.start), "monday" | "sunday")),
        // A competing date reading must respect schedule boundaries too.
        "dtp_date_part" | "date_weekday_md" | "date_weekday_date"
            if matches!(before, Some("every" | "each" | "on" | "and")) =>
        {
            crate::time::comparison::horizontal_gaps(ctx, ctx.start)
        }
        "set_every_weekday" | "set_each_weekday" => crate::time::comparison::horizontal_gaps(ctx, ctx.start),
        // `lunch` alone is a meal, `at lunch` a time.
        "partd" => before != Some("good") && !matches!(ctx.word(ctx.start), "lunch" | "dinner" | "breakfast"),
        // `in the year 2008` names `year 2008`; `before the year 2019`
        // takes the article.
        "period_the_year_word" => false,
        // `the late eighties` stands only after a word such as `by`; alone
        // the mention starts at `late`.
        "moded_the_early" | "moded_the_mid" | "moded_the_late" => false,
        // `at 6.45`, not `at 6.45 percent`.
        "clock_at_dot" | "clock_at_dot_ampm" => !matches!(after, Some("%" | "percent" | "per")),
        // `30 minutes later`, but `30 minutes` and `later this week`.
        "dt_later" => !matches!(after, Some("this" | "next" | "last" | "in" | "today" | "tomorrow")),
        // A suffix bound such as `2018 or later` ends the clause, and it
        // does not cross a line break to reach `or later`. A break inside
        // the two words (`3pm or\nlater`) still leaves them the suffix.
        "moded_or_later" | "moded_and_later" | "moded_and_after" | "moded_or_after" | "moded_and_greater"
        | "moded_or_earlier" | "moded_or_before" | "moded_and_earlier" | "moded_and_before" => {
            crate::time::comparison::horizontal_gaps(&Ctx { end: ctx.end - 1, ..*ctx }, ctx.start)
                && ctx.after().is_none_or(|a| ctx.lexeme(a).kind == Kind::Punct)
                && !range::cuts_longer_point(ctx, DPOINT)
        }
        // `at the end of 2000` is `the end of 2000` without its article.
        // An edge whose unit the next words go on naming stands down, as a
        // bare unit does.
        "moded_end_of_the"
        | "moded_beginning_of_the"
        | "moded_middle_of_the"
        | "moded_start_of_the"
        | "moded_end_of"
        | "moded_beginning_of"
        | "moded_middle_of"
        | "moded_start_of" => {
            !matches!(before, Some("at" | "from"))
                && !(before == Some("by") && ctx.word(ctx.end - 1) == "week")
                && !matches!(after, Some("of" | "after" | "before"))
        }
        "moded_the_eod" => before == Some("at"),
        // The point form is internal to ranges. Its context is checked
        // when built, alongside the standalone modified form.
        "date_to_date" => false,
        "range_the_next_n" => ctx.word(ctx.end - 1) == "decades",
        "wd_on_of_week" => false,
        // `will last two hours` is a duration.
        "range_next_n" | "range_next_dur" | "range_next_unit" if ctx.word(ctx.start) == "last" => {
            !before.is_some_and(|b| VERB_CUES.contains(&b))
        }
        // A following date or name qualifies the period in this paragraph.
        // `the year before 2015` keeps the current year and its bound apart.
        "period_the_unit" => {
            let naming =
                matches!(after, Some("of" | "after")) || (after == Some("before") && ctx.word(ctx.end - 1) != "year");
            !naming || ctx.after().is_none_or(|a| !ctx.joins_previous(a))
        }
        // `the day of the meeting` and `the weekend after` are not this
        // day or weekend, with the same phrase boundary as above.
        "date_the_day" | "period_weekend" => {
            after.is_none_or(|a| !matches!(a, "of" | "after" | "before") || !ctx.joins_previous(ctx.end))
        }
        // A bound headed by `before` or `after` right after `the <unit>`
        // names that unit under a cue that points the other way (`until
        // the week after christmas`). With no cue, or one that points
        // the same way, it bounds alone: `the days before christmas`.
        // `from` names a source as often as a start (`photos from the
        // week before christmas`), so it is no cue here.
        "moded_after" | "moded_after_around" => !cued_unit_before(ctx, &["until", "till", "til", "by", "before"]),
        "moded_before" | "moded_before_around" => !cued_unit_before(ctx, &["since", "after"]),
        // A year in words needs `in`: `in nineteen ninety six`.
        "period_year_spelled" => before == Some("in"),
        name => compared::length::stands(name, ctx, &HEADED),
    }
}

/// Whether lexeme `i` is a word that ends a range: `to`, `until`, `-`.
pub(crate) fn opens_range_end(ctx: &Ctx<'_>, i: usize) -> bool {
    ctx.joins_previous(i)
        && matches!(ctx.word(i), "to" | "till" | "til" | "until" | "through" | "thru" | "-" | "~" | "\u{2013}")
}

/// Whether one of `cues` and `the <unit>` stand right before the match.
fn cued_unit_before(ctx: &Ctx<'_>, cues: &[&str]) -> bool {
    ctx.start >= 3
        && (ctx.start - 2..=ctx.start).all(|i| ctx.joins_previous(i))
        && cues.contains(&ctx.word(ctx.start - 3))
        && ctx.word(ctx.start - 2) == "the"
        && ENGLISH_TIMES.lexicon().lookup(ctx.word(ctx.start - 1)).iter().any(|e| e.dim == UNIT)
}

/// Whether a mention's leading `<` or `>` is the end of another operator
/// (`->`, `=>`, `<>`, `!>`, `>>`, `|>`) or the `>` that closes a markup
/// tag (`<td>`, `</b>`, `<br>`), which compares nothing.
pub(crate) fn sign_in_operator(ctx: &Ctx<'_>) -> bool {
    (ctx.lexeme(ctx.start).glued
        && ctx.before().and_then(|p| ctx.punct(p)).is_some_and(crate::time::iso::operator_char))
        || closes_tag(ctx, ctx.start)
}

/// Whether the lexeme at `sign` is the `>` that closes a markup tag, as
/// [`crate::time::comparison_prefix`] reads it for a timestamp.
pub(crate) fn closes_tag(ctx: &Ctx<'_>, sign: usize) -> bool {
    ctx.is_punct(sign, '>') && crate::time::iso::closes_tag(&ctx.text[..ctx.lexeme(sign).start as usize])
}

fn is_currency(c: char) -> bool {
    turbo_unicode::category::general_category(c) == turbo_unicode::category::GeneralCategory::Sc
}

// Reading children. A rule's items fix each child's category, and each
// category holds one kind of value.

pub(crate) fn term(v: &Value) -> (i64, u8) {
    v.term().unwrap_or((0, 0))
}

pub(crate) fn tval(c: &Ctx<'_>, v: &Value) -> Option<TimeValue> {
    c.time_of(v)
}

/// A child's point when it carries no modifier.
pub(crate) fn plain(c: &Ctx<'_>, v: &Value) -> Option<Point> {
    match tval(c, v)? {
        TimeValue::Point { point, modifier, clip: false } if modifier.is_none() => Some(point),
        _ => None,
    }
}

/// A child's point, modifier or not.
pub(crate) fn any_point(c: &Ctx<'_>, v: &Value) -> Option<(Point, Modifier)> {
    match tval(c, v)? {
        TimeValue::Point { point, modifier, .. } => Some((point, modifier)),
        _ => None,
    }
}

pub(crate) fn clock_of(c: &Ctx<'_>, v: &Value) -> Option<Clock> {
    match plain(c, v)? {
        Point { date: DateSpec::None, time: TimeOfDay::Clock(k), shift } if shift.is_zero() => Some(k),
        _ => None,
    }
}

pub(crate) fn date_of(c: &Ctx<'_>, v: &Value) -> Option<DateSpec> {
    match plain(c, v)? {
        Point { date, time: TimeOfDay::None, shift } if shift.is_zero() && date != DateSpec::None => Some(date),
        _ => None,
    }
}

pub(crate) fn emit(c: &Ctx<'_>, t: TimeValue) -> Option<Value> {
    c.time(t)
}

pub(crate) fn emit_point(c: &Ctx<'_>, p: Point) -> Option<Value> {
    emit(c, TimeValue::point(p))
}

pub(crate) fn emit_date(c: &Ctx<'_>, d: DateSpec) -> Option<Value> {
    emit_point(c, Point::date(d))
}

pub(crate) fn emit_clock(c: &Ctx<'_>, k: Clock) -> Option<Value> {
    emit_point(c, Point::time(TimeOfDay::Clock(k)))
}

pub(crate) fn term_value(value: i64, flags: u8) -> Option<Value> {
    Some(Value::Term { value, flags })
}

/// The year a `YEAR` term names: two digits read as Recognizers-Text
/// reads them, 30 to 39 left open, below that this century, above it the
/// last.
pub(crate) fn year_ref(v: &Value) -> YearRef {
    let (y, f) = term(v);
    if f & SHORT == 0 {
        return YearRef::Abs(y as i16);
    }
    match y {
        30..=39 => YearRef::Short(y as u8),
        0..=29 => YearRef::Abs(2000 + y as i16),
        _ => YearRef::Abs(1900 + y as i16),
    }
}

/// A rule from its parts.
pub(crate) const fn r(
    name: &'static str,
    dim: Dim,
    weight: i16,
    items: &'static [crate::engine::Item],
    build: crate::engine::Build,
) -> Rule {
    Rule { name, dim, items, weight, build }
}

#[cfg(test)]
mod tests;
