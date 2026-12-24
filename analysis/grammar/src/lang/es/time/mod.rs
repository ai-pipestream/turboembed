//! Spanish dates, times, durations, ranges and sets use the Spanish number rules
//! and share categories, values and most builders with [`crate::lang::en::time`].
//! See docs/grammar.md for examples.

mod clock;
mod compose;
mod date;
mod duration;
mod lexicon;
mod range;
mod set;

use std::sync::OnceLock;

use crate::engine::{Ctx, Dim, Grammar, Item, Kind, Lexicon, Node, NumeralStyle, Output, Rule, WordForms};

pub(crate) use crate::lang::en::time::{ABBR, AMBIG, PLURAL, SHORT, TONIGHT};

use super::{DIMS as NUMBER_DIMS, NUMERAL, SPANISH};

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
/// `de`, `del`.
pub(crate) const DE: Dim = Dim(NUMBER_DIMS + 9);
/// `el`, `la`, `los`, `las`.
pub(crate) const ART: Dim = Dim(NUMBER_DIMS + 10);
// Pieces, as in the English grammar.
pub(crate) const AMPM: Dim = Dim(NUMBER_DIMS + 11);
pub(crate) const DIG: Dim = Dim(NUMBER_DIMS + 12);
pub(crate) const YEAR: Dim = Dim(NUMBER_DIMS + 13);
pub(crate) const MDAY: Dim = Dim(NUMBER_DIMS + 14);
/// An hour that is a time only after `las` or `la`: `a las 5`.
pub(crate) const BARE: Dim = Dim(NUMBER_DIMS + 15);
pub(crate) const TO: Dim = Dim(NUMBER_DIMS + 16);
pub(crate) const QTR: Dim = Dim(NUMBER_DIMS + 17);
pub(crate) const MD: Dim = Dim(NUMBER_DIMS + 18);
pub(crate) const WD: Dim = Dim(NUMBER_DIMS + 19);
pub(crate) const DOM: Dim = Dim(NUMBER_DIMS + 20);
pub(crate) const AMOUNT: Dim = Dim(NUMBER_DIMS + 21);
pub(crate) const LRANGE: Dim = Dim(NUMBER_DIMS + 22);
pub(crate) const DPOINT: Dim = Dim(NUMBER_DIMS + 23);
pub(crate) const TPOINT: Dim = Dim(NUMBER_DIMS + 24);
/// A part of the day said after a clock time: `de la tarde`.
pub(crate) const OF_PART: Dim = Dim(NUMBER_DIMS + 25);
// Readings.
pub(crate) const CLOCK: Dim = Dim(NUMBER_DIMS + 26);
pub(crate) const PARTD: Dim = Dim(NUMBER_DIMS + 27);
pub(crate) const DATE: Dim = Dim(NUMBER_DIMS + 28);
pub(crate) const HOL: Dim = Dim(NUMBER_DIMS + 29);
pub(crate) const MONTHD: Dim = Dim(NUMBER_DIMS + 30);
pub(crate) const PERIOD: Dim = Dim(NUMBER_DIMS + 31);
pub(crate) const DT: Dim = Dim(NUMBER_DIMS + 32);
pub(crate) const DTP: Dim = Dim(NUMBER_DIMS + 33);
pub(crate) const DUR: Dim = Dim(NUMBER_DIMS + 34);
pub(crate) const TRANGE: Dim = Dim(NUMBER_DIMS + 35);
pub(crate) const RANGE: Dim = Dim(NUMBER_DIMS + 36);
pub(crate) const SET: Dim = Dim(NUMBER_DIMS + 37);
pub(crate) const MODED: Dim = Dim(NUMBER_DIMS + 38);
pub(crate) const SEP: Dim = Dim(NUMBER_DIMS + 39);
/// The kind of a year: `fiscal`, `escolar`, `calendario`.
pub(crate) const KIND: Dim = Dim(NUMBER_DIMS + 40);
/// Date and clock bounds with optional articles, as in `entre el 1 de diciembre y el 4 de febrero`.
pub(crate) const ADPOINT: Dim = Dim(NUMBER_DIMS + 41);
pub(crate) const ATPOINT: Dim = Dim(NUMBER_DIMS + 42);
/// Only `la` and `las` introduce an hour written as a bare number.
const HOUR_ART: Dim = Dim(NUMBER_DIMS + 43);
pub(crate) const SHIFT_LENGTH: Dim = Dim(NUMBER_DIMS + 44);
/// A Roman numeral, `i` to `xxx`, as a century is written: `siglo XXI`.
pub(crate) const ROMAN: Dim = Dim(NUMBER_DIMS + 45);
const DIMS: u16 = NUMBER_DIMS + 46;

/// Spanish relation words that bound an extended timestamp, which
/// [`crate::time::iso`] reads outside the chart: `antes de`, also
/// written `antes del`, as the chart's `moded_antes` reads it before a
/// point (#4730). A `no` before the phrase leaves the timestamp
/// unsigned.
pub(crate) static ISO_RELATIONS: &[(&[&str], turbo_analysis_layers::Relation)] = &[
    (&["antes", "de"], turbo_analysis_layers::Relation::Before),
    (&["antes", "del"], turbo_analysis_layers::Relation::Before),
];

/// The dims whose values are times.
const TIME_OUTPUT: [Dim; 17] =
    [BARE, CLOCK, PARTD, DATE, HOL, MONTHD, PERIOD, DT, DTP, DUR, TRANGE, RANGE, SET, MODED, WD, DOM, MD];

/// The Spanish time grammar.
pub struct SpanishTimes {
    query: bool,
}

/// The document grammar preserves the Recognizers-Text modifier names.
pub static SPANISH_TIMES: SpanishTimes = SpanishTimes { query: false };
pub(crate) static SPANISH_QUERY_TIMES: SpanishTimes = SpanishTimes { query: true };

static LEXICON: OnceLock<Lexicon> = OnceLock::new();
static RULES: OnceLock<Vec<Rule>> = OnceLock::new();
static QUERY_RULES: OnceLock<Vec<Rule>> = OnceLock::new();

impl WordForms for SpanishTimes {
    fn folds(&self) -> bool {
        true
    }

    fn split(&self, word: &str, cuts: &mut Vec<u32>) {
        SPANISH.split(word, cuts);
    }
}

impl Grammar for SpanishTimes {
    fn name(&self) -> &'static str {
        if self.query { "es-query-times" } else { "es-times" }
    }

    fn calendar_categories(&self) -> Option<crate::engine::rule::CalendarCategories> {
        Some(crate::engine::rule::CalendarCategories { month: MONTH, day: MDAY, unit: UNIT, join: TO, range: RANGE })
    }

    fn lexicon(&self) -> &Lexicon {
        crate::lang::concat_lexicon(&LEXICON, super::lexicon::ENTRIES, lexicon::entries)
    }

    fn rules(&self) -> &'static [Rule] {
        let [before, starting, after] = range::rule_parts(self.query);
        let cell = if self.query { &QUERY_RULES } else { &RULES };
        crate::lang::concat_rules(
            cell,
            &[
                SPANISH.rules(),
                clock::RULES,
                date::RULES,
                compose::RULES,
                compose::HEADS,
                compose::HACE,
                compose::EN,
                compose::HACE_STRICT,
                compose::EN_STRICT,
                compose::HACE_NEGATED,
                compose::EN_NEGATED,
                duration::RULES,
                set::RULES,
                before,
                starting,
                after,
            ],
        )
    }

    fn dims(&self) -> u16 {
        DIMS
    }

    fn numeral(&self) -> Dim {
        NUMERAL
    }

    fn style(&self) -> NumeralStyle {
        SPANISH.style()
    }

    fn words(&self) -> &dyn WordForms {
        self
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
        crate::time::iso::counted::SPANISH_UNITS
    }

    fn time_zone_context(&self, dim: Dim) -> bool {
        dim == LRANGE
    }

    fn reserve_time(&self, parser: &crate::engine::Parser, id: u32, ctx: &Ctx<'_>) -> Option<u32> {
        date::reservation(parser, id, ctx, self.query)
            .or_else(|| range::tail_range_reservation(parser, id, ctx))
            .or_else(|| range::desde_range_reservation(parser, id, ctx))
    }

    fn split_time(&self, parser: &crate::engine::Parser, id: u32, end: u32) -> Option<[crate::engine::Mention; 2]> {
        if self.query { date::split_range(parser, id, end) } else { None }
    }

    fn keep(&self, output: Output, node: &Node, ctx: &Ctx<'_>) -> bool {
        output == Output::Time && keep(self.rules(), node, ctx)
    }
}

/// Whether the lexeme before the match says a clock time follows: `a las
/// 5`, `de la una`.
pub(crate) fn after_article(ctx: &Ctx<'_>) -> bool {
    ctx.before().is_some_and(|p| matches!(ctx.word(p), "las" | "la"))
}

/// `Las dos personas` and `la una persona` count when the hour and noun
/// agree in number. An unfamiliar or disagreeing word can start a clause or
/// agenda entry (`a las tres puedes llamarme`, `a las 10 reunión`), so keep
/// the hour by default.
pub(super) fn counted_noun_at(ctx: &Ctx<'_>, hour: usize, noun: usize) -> bool {
    use crate::time::zone;

    if hour == 0 || noun >= ctx.lexed.len() {
        return false;
    }
    let word = ctx.word(noun);
    if word == "zona" {
        // A complete zone name such as `zona horaria del Pacífico` qualifies the clock.
        return zone::on_line(ctx.text, ctx.lexeme(noun - 1).end as usize, zone::Region::Unspecified).is_none();
    }
    match ctx.word(hour - 1) {
        "las" => !clock::is_hour_one(ctx, hour) && lexicon::PLURAL_COUNTED_NOUNS.contains(&word),
        "la" => clock::is_singular_one(ctx, hour) && lexicon::SINGULAR_COUNTED_NOUNS.contains(&word),
        _ => false,
    }
}

/// Whether the match ends in a bare hour after its article: `las 2`, `la
/// una`. A written clock (`15:00`, `14.45`, `15h`, `3 pm`, `3 de la
/// tarde`) or a date ends in something else, and a noun after one of
/// those does not take it back.
fn ends_in_bare_hour(ctx: &Ctx<'_>) -> bool {
    let Some(i) = ctx.end.checked_sub(1).filter(|&i| i >= 1) else { return false };
    let raw = ctx.raw(i);
    let hour = match ctx.lexeme(i).kind {
        Kind::Numeral => raw.len() <= 2 && raw.bytes().all(|b| b.is_ascii_digit()),
        Kind::Word => SPANISH_TIMES.lexicon().lookup(ctx.word(i)).iter().any(|e| e.dim.0 < NUMBER_DIMS),
        _ => false,
    };
    hour && matches!(ctx.word(i - 1), "la" | "las")
}

fn por_favor(ctx: &Ctx<'_>, noun: usize) -> bool {
    noun + 1 < ctx.lexed.len() && ctx.word(noun) == "por" && ctx.word(noun + 1) == "favor"
}

/// Whether the `por la <part>` at `por` after the bare hour forms a
/// composite the #4019 gap guard refuses: a part of the day follows
/// `por la`, and the span from the hour through the part crosses a
/// skipped address chunk or a paragraph break, so the composite never
/// forms. The bare clock then stands alone beside the part, as the
/// day-plus-part rows keep both singles (#4041).
fn refused_por_part_gap(ctx: &Ctx<'_>, por: usize) -> bool {
    if por + 2 >= ctx.lexed.len() || ctx.word(por + 1) != "la" {
        return false;
    }
    if !SPANISH_TIMES.lexicon().lookup(ctx.word(por + 2)).iter().any(|e| e.dim == PART) {
        return false;
    }
    let span = Ctx { start: ctx.start, end: por + 3, ..*ctx };
    span.has_paragraph_break() || span.has_skipped_address()
}

/// Whether a percent starts at `at`: `%`, `por ciento` or `por cien`.
pub(super) fn percent_at(ctx: &Ctx<'_>, at: usize) -> bool {
    at < ctx.lexed.len()
        && (ctx.word(at) == "%"
            || (ctx.word(at) == "por" && at + 1 < ctx.lexed.len() && matches!(ctx.word(at + 1), "ciento" | "cien")))
}

/// A bare hour at the end of a date, a part of the day, or a set stands
/// when nothing counts it: `hoy a las dos`, not `hoy a las dos personas`
/// or `hoy a las 3 por ciento`.
fn bare_hour_stands(ctx: &Ctx<'_>) -> bool {
    if !ends_in_bare_hour(ctx) {
        return true;
    }
    let Some(noun) = ctx.after() else { return true };
    let percent = matches!(ctx.word(noun), "%") || (ctx.word(noun) == "por" && !por_favor(ctx, noun));
    !(percent || counted_noun_at(ctx, ctx.end - 1, noun))
}

/// After a comparison sign, an unqualified hour needs a clock article and
/// a clause boundary. Otherwise the number can belong to a following noun.
/// A sign that ends another operator (`->`, `=>`) or closes a markup tag
/// (`<td>`) compares nothing, as in
/// [`crate::lang::en::time::sign_in_operator`].
fn symbolic_bare_allowed(ctx: &Ctx<'_>, article: usize) -> bool {
    let Some(sign) = article.checked_sub(1) else { return true };
    let first = match ctx.word(sign) {
        "<" | ">" | "\u{2264}" | "\u{2265}" | "\u{2a7d}" | "\u{2a7e}" => sign,
        "=" if sign > 0 && matches!(ctx.word(sign - 1), "<" | ">") => sign - 1,
        _ => return true,
    };
    if first > 0 && ctx.lexeme(first).glued && ctx.punct(first - 1).is_some_and(crate::time::iso::operator_char) {
        return true;
    }
    // The `>` that closes a markup tag is no sign: `<td>las 3</td>`.
    if crate::lang::en::time::closes_tag(ctx, first) {
        return true;
    }
    if !matches!(ctx.word(article), "la" | "las") {
        return false;
    }
    // Keep the existing bound in "las 3 horas" and at the end of the
    // first comparison in "lunes > las 3 y < las 5".
    let mut end = ctx.end;
    if end < ctx.lexed.len() && matches!(ctx.word(end), "hora" | "horas") {
        end += 1;
    }
    if end + 1 < ctx.lexed.len()
        && matches!(ctx.word(end), "y" | "o")
        && matches!(ctx.word(end + 1), "<" | ">" | "\u{2264}" | "\u{2265}" | "\u{2a7d}" | "\u{2a7e}")
    {
        return true;
    }
    // An exact `por favor` tail ends the clause as punctuation does.
    if por_favor(ctx, end) {
        end += 2;
    }
    let tail = ctx.text[ctx.lexeme(end - 1).end as usize..].trim_start();
    let mut chars = tail.chars();
    match chars.next() {
        None | Some(';' | '!' | '?' | ')' | ']') => true,
        Some('.' | ',') => !chars.next().is_some_and(|c| c.is_ascii_digit()),
        _ => false,
    }
}

fn rule_name(rules: &[Rule], node: &Node) -> &'static str {
    rules.get(usize::from(node.rule)).map_or("", |r| r.name)
}

/// Words that make an ambiguous month or weekday a time: `hasta mar`,
/// but `el mar` is the sea.
const CUES: &[&str] = &["desde", "hasta", "este", "proximo", "cada"];

/// A relative adjective takes its anchor from the following event in
/// `anteriores a la cirugía` and `siguientes al parto`.
fn event_follows(ctx: &Ctx<'_>, adjective: usize) -> bool {
    let link = adjective + 1;
    if link >= ctx.lexed.len() || !matches!(ctx.word(link), "a" | "al") {
        return false;
    }
    let mut event = link + 1;
    if event < ctx.lexed.len() && matches!(ctx.word(event), "el" | "la" | "los" | "las") {
        event += 1;
    }
    event < ctx.lexed.len() && ctx.lexeme(event).kind != Kind::Punct
}

/// Whether the words after the clock `a las 14 horas` count its hours: a
/// word of [`lexicon::COUNTED_HOURS`], `antes de` or `luego de`, or `antes` at the
/// end of a phrase or before `y` or `o` (`a las 6 horas antes.`, `antes y
/// después`). `A las 10 horas luego iremos` keeps the clock.
fn counts_hours(ctx: &Ctx<'_>) -> bool {
    let Some(a) = ctx.after() else { return false };
    let gap = &ctx.text[ctx.lexeme(a - 1).end as usize..ctx.lexeme(a).start as usize];
    if !gap.chars().all(crate::time::comparison::horizontal_space) {
        return false;
    }
    let next = (a + 1 < ctx.lexed.len()).then_some(a + 1);
    let next_is = |words: &[&str]| next.is_some_and(|n| words.contains(&ctx.word(n)));
    match ctx.word(a) {
        "antes" => next.is_none_or(|n| ctx.lexeme(n).kind == Kind::Punct) || next_is(&["de", "del", "y", "o"]),
        "siguiente" | "siguientes" => event_follows(ctx, a),
        "luego" => next_is(&["de", "del"]),
        w => lexicon::COUNTED_HOURS.contains(&w),
    }
}

/// Whether the clock `a las 14 horas` counts hours and no reading can take
/// it in, so its rule need not build it (`empeoró a las 2 horas de nacer`,
/// `tras la dosis`, `diarias`). `de`, `del` and `anterior` can lead on to
/// a date or a day part (`del viernes`, `de la mañana`, `anterior lunes`),
/// so a number or a word of the lexicon after them, past an article,
/// keeps the clock; so does a reading before `a las` that can end in it
/// (`de las 8 a las 20 horas diarias`). `keep` then drops the clock alone.
pub(super) fn counted_clock(ctx: &Ctx<'_>) -> bool {
    if !counts_hours(ctx) {
        return false;
    }
    if leads_on(ctx) {
        return false;
    }
    // The lexeme before `a las`, or the one before a comma or a stop there.
    let before = ctx.start.checked_sub(3).and_then(|p| match ctx.lexeme(p).kind {
        Kind::Punct => p.checked_sub(1),
        _ => Some(p),
    });
    !before.is_some_and(|p| ends_reading(ctx, p))
}

/// Whether `de`, `del` or `anterior` after the match leads on to a date
/// or a day part: see [`counted_clock`].
fn leads_on(ctx: &Ctx<'_>) -> bool {
    if !matches!(ctx.word(ctx.end), "de" | "del" | "anterior" | "anteriores") {
        return false;
    }
    let mut i = ctx.end + 1;
    if i < ctx.lexed.len() && matches!(ctx.word(i), "el" | "la" | "los" | "las") {
        i += 1;
    }
    i == ctx.lexed.len() || time_word(ctx, i) && !counted_number(ctx, i)
}

/// `y media` on the same line as the hour unit at `unit`: `2h y media`,
/// `2 h y media`. A line break leaves the hour to the rule that already
/// read it.
pub(super) fn same_line_half_past(ctx: &Ctx<'_>, unit: usize) -> bool {
    unit + 2 < ctx.lexed.len()
        && ctx.word(unit + 1) == "y"
        && ctx.word(unit + 2) == "media"
        && crate::time::comparison::horizontal_gaps(&Ctx { end: unit + 3, ..*ctx }, unit)
}

/// Whether the words after the hour unit at lexeme `unit` count its hours
/// and lead on to no date: `las 9 horas de viaje`, not `las 9 horas del
/// lunes`.
pub(super) fn counted_after(ctx: &Ctx<'_>, unit: usize) -> bool {
    let hours = Ctx { end: unit + 1, ..*ctx };
    counts_hours(&hours) && !leads_on(&hours)
}

/// Whether lexeme `i` is a number said in words that starts no date: a
/// day said in words is a date only with its month (`del dos de mayo`),
/// so `de una cirugía` and `del segundo día` count hours. A number word
/// that is also a time word other than a unit leads on (`del próximo
/// lunes`).
fn counted_number(ctx: &Ctx<'_>, i: usize) -> bool {
    let lexicon = SPANISH_TIMES.lexicon();
    let entries = lexicon.lookup(ctx.word(i));
    if ctx.lexeme(i).kind != Kind::Word
        || !entries.iter().any(|e| e.dim.0 < NUMBER_DIMS)
        || entries.iter().any(|e| e.dim.0 >= NUMBER_DIMS && e.dim != UNIT)
    {
        return false;
    }
    let month_or_digits = |j: usize| {
        j < ctx.lexed.len()
            && (ctx.lexeme(j).kind == Kind::Numeral || lexicon.lookup(ctx.word(j)).iter().any(|e| e.dim == MONTH))
    };
    !(month_or_digits(i + 1)
        || i + 1 < ctx.lexed.len() && matches!(ctx.word(i + 1), "de" | "del") && month_or_digits(i + 2))
}

/// Whether lexeme `i` is a number, a punctuation mark or a word of the
/// lexicon.
fn time_word(ctx: &Ctx<'_>, i: usize) -> bool {
    ctx.lexeme(i).kind != Kind::Word || !SPANISH_TIMES.lexicon().lookup(ctx.word(i)).is_empty()
}

/// Whether a reading can end at lexeme `i`: see `time_word`, or a word
/// that may end a rule or come before its `a` (`en punto`, `p.m.`,
/// `anterior a`).
fn ends_reading(ctx: &Ctx<'_>, i: usize) -> bool {
    static WORDS: OnceLock<Vec<String>> = OnceLock::new();
    let words = WORDS.get_or_init(|| {
        let mut words = Vec::new();
        for rule in SPANISH_TIMES.rules() {
            for (k, item) in rule.items.iter().enumerate() {
                let Item::Word { text, .. } = item else { continue };
                let rest = &rule.items[k + 1..];
                let last = rest.iter().all(Item::may_trail);
                if last || matches!(rest.first(), Some(Item::Word { text: "a", .. } | Item::Node { dim: TO, .. })) {
                    words.push(text.to_lowercase());
                }
            }
        }
        words.sort_unstable();
        words.dedup();
        words
    });
    time_word(ctx, i) || words.binary_search_by(|w| w.as_str().cmp(ctx.word(i))).is_ok()
}

/// Determiners before which `mañana` is the morning, not tomorrow: `la
/// mañana fue fría`.
const MORNING_CUES: &[&str] = &["la", "una", "esta", "esa", "cada", "toda", "buena", "misma"];

/// Whether a candidate stands as a mention in its context.
fn keep(rules: &[Rule], node: &Node, ctx: &Ctx<'_>) -> bool {
    // Two times on either side of a paragraph break are no single
    // mention, as in the English keep.
    if ctx.has_paragraph_break() {
        return false;
    }
    // The lexeme stream hides a skipped web-address chunk, but a match
    // spanning it would surface the address, so it joins no two times.
    if ctx.has_skipped_address() {
        return false;
    }
    // A cue does not rescue a fully invalid ISO date (`desde 2026-13-01`).
    if range::cued_invalid_iso(ctx, node) || range::takes_clock_cue(ctx, rules) {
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
    // `a las 14:30 horas` is one clock, and `viernes negro` one holiday.
    if crate::lang::en::time::clock::starts_inside_clock(ctx) || date::splits_holiday(ctx) {
        return false;
    }
    match rule_name(rules, node) {
        name if node.dim == BARE => {
            after_article(ctx)
                && !ctx.after().is_some_and(|noun| {
                    matches!(ctx.word(noun), "%")
                        || (ctx.word(noun) == "por" && !por_favor(ctx, noun) && !refused_por_part_gap(ctx, noun))
                })
                && (name == "bare_dot" || !ctx.after().is_some_and(|noun| counted_noun_at(ctx, ctx.start, noun)))
                && symbolic_bare_allowed(ctx, ctx.start - 1)
        }
        // `el día 18`, `el 4.º`.
        "dom_ordinal" | "date_dom" => before == Some("el"),
        "monthd_month" | "wd" | "date_wd" => {
            !lexicon::starts_ambiguous(ctx, MONTH) && !lexicon::starts_ambiguous(ctx, WEEKDAY)
                || before.is_some_and(|b| CUES.contains(&b))
        }
        "date_dayword" => !(ctx.word(ctx.start) == "mañana" && before.is_some_and(|b| MORNING_CUES.contains(&b))),
        // `de la tarde` sets a clock's half of the day; alone it is no
        // mention.
        "partd_of" => false,
        // `el año anterior a la revolución` relates the year to what
        // follows.
        "period_rel_after" => !matches!(after, Some("a" | "al" | "de" | "del")),
        // `la navidad anterior a la boda` relates the holiday in the same
        // way, and `navidad próximo año` opens the next phrase.
        "hol_after" | "period_semana_santa_rel" => !date::relative_opens_next(ctx),
        "period_art_rel_after" => {
            !matches!(after, Some("a" | "al" | "de" | "del"))
                && !(ctx.word(ctx.start + 1) == "trimestre" && matches!(before, Some("en" | "para")))
        }
        "period_art_rel" if ctx.word(ctx.end - 1) == "trimestre" => !matches!(before, Some("en" | "para")),
        "period_el_nth_part" if ctx.word(ctx.start + 2) == "semestre" => false,
        "period_nth_week_month" => {
            !(ctx.end + 1 < ctx.lexed.len()
                && ctx.word(ctx.end) == "el"
                && SPANISH_TIMES.lexicon().lookup(ctx.word(ctx.end + 1)).iter().any(|e| e.dim == WEEKDAY))
        }
        // A waiting time can change from 9 to 14 hours. A day or part
        // of a day after `de` is already part of a longer range.
        _ if node.dim == TRANGE && range::both_hour_bounds(ctx) => !counts_hours(ctx),
        "range_art_next_n" => matches!(ctx.word(ctx.end - 1), "decadas" | "decenios"),
        "moded_ultimos" => before == Some("los"),
        "dt_clock_date" => !matches!(ctx.word(ctx.start), "de" | "del" | "a"),
        // `hoy a las dos personas` is the day, not 02:00. The bare hour
        // alone is already refused; these rules would still attach it.
        "dt_date_a_bare"
        | "dt_dtp_a_bare"
        | "dt_date_around_bare"
        | "set_bare"
        | "moded_alrededor"
        | "moded_cerca"
        | "moded_date" => bare_hour_stands(ctx),
        // `a las 2 horas de nacer` counts hours; a day part or a date after
        // `de` makes a longer clock first (`a las 8 horas de la mañana`).
        // The rule's builder refuses most counted clocks already.
        "clock_hour_word" | "clock_hours_word" | "clock_spaced_h" => clock::keep_hour_word(node, ctx),
        "clock_hour_y_media" | "clock_hours_y_media" | "clock_spaced_h_y_media" | "clock_glued_h_y_media" => {
            !counts_hours(ctx)
        }
        "clock_bare_h" if ctx.start >= 2 && ctx.word(ctx.start - 2) == "a" && after_article(ctx) => {
            clock::keep_hour_word(node, ctx)
        }
        // Unit and weekend guards read only within one phrase.
        "period_the_unit" => matches!(before, Some("el" | "la" | "del")) && after != Some("hasta"),
        "period_el_weekend" | "period_weekend" => {
            after.is_none_or(|a| !matches!(a, "de" | "del") || !ctx.joins_previous(ctx.end))
        }
        "moded_despues" => {
            let w = |back| ctx.start.checked_sub(back).map(|i| ctx.word(i));
            let unit = w(1).is_some_and(|u| SPANISH_TIMES.lexicon().lookup(u).iter().any(|e| e.dim == UNIT));
            let joined = ctx.start >= 3 && (ctx.start - 2..=ctx.start).all(|i| ctx.joins_previous(i));
            !(joined && w(3) == Some("hasta") && matches!(w(2), Some("el" | "la")) && unit)
        }
        // A trailing relation stays on one line and ends the clause.
        // `y después de` and `o posterior a` open the next mention.
        "moded_y_mas_tarde" | "moded_o_mas_tarde" | "moded_y_despues" | "moded_o_despues" | "moded_o_posterior" => {
            crate::time::comparison::horizontal_gaps(ctx, ctx.start)
                && ctx.after().is_none_or(|a| ctx.lexeme(a).kind == Kind::Punct)
        }
        _ => true,
    }
}

#[cfg(test)]
mod tests;
