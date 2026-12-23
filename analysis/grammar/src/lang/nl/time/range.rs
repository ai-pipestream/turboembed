//! Ranges and modified readings: `van 2014 tot 2018`, `tussen 3 en 12
//! sept`, `van 5 tot 6 's middags`, `maandag 8-9 's ochtends`, `de
//! komende drie dagen`, `binnen 9 maanden`, `voor 2010`, `sinds
//! augustus`, `rond 13.00`, `eind van de maand`, `later deze week`.

use turbo_analysis_layers::{Modifier, Portion, TimeGrain};

use crate::engine::rule::opt_separator;
use crate::engine::{Build, Ctx, Grammar, Item, Kind, Rule, node, opt_glued_word, opt_word, word};
use crate::lang::en::time::clock::part_value;
use crate::lang::en::time::date::unit_grain;
use crate::lang::en::time::duration::{duration_of, length};
use crate::lang::en::time::range as en;
use crate::lang::en::time::{clock_of, date_of, emit, r, term, tval};
use crate::time::TimeValue;
use crate::time::duration::MILLI;
use crate::time::spec::{Clock, DateSpec, Part, Point, Range, TimeOfDay, YearRef};
use crate::value::Value;

use super::clock::part_meridiem;
use super::{
    ADPOINT, AMOUNT, BARE, CLOCK, DATE, DPOINT, DT, DTP, DUR, END_DAY, HOL, LRANGE, MDAY, MODED, MONTHD, OF_PART,
    PARTD, PERIOD, PLURAL, RANGE, RELW, TO, TPOINT, TRANGE, UNIT, YEAR,
};

mod counted;
mod signed;

pub(super) use counted::RULES as COUNTED_RULES;
pub(crate) use counted::until_counted_query;
pub(super) use signed::RULES as SIGNED_RULES;

/// Two bounds; a day of an open year does not run to a bare year:
/// `18 nov-2014` is no range.
fn b_range(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (a, b) = (date_of(c, &v[0]), date_of(c, v.last()?));
    if let (Some(DateSpec::Cal { year: YearRef::Any, day: 1.., .. }), Some(DateSpec::Cal { month: 0, day: 0, .. })) =
        (a, b)
    {
        return None;
    }
    en::b_range(v, c)
}

/// A bare hour after `vanaf` can end a clause or open an hour range.
/// A following noun makes the number a count (`vanaf 5 kinderen`).
fn opening_hours_context(c: &Ctx<'_>) -> bool {
    // The lexer can skip an address or a line break between words.
    for pair in c.lexed.lexemes[c.start..c.end].windows(2) {
        let gap = &c.text[pair[0].end as usize..pair[1].start as usize];
        if !gap.chars().all(|ch| ch.is_whitespace() && !turbo_unicode::whitespace::is_line_break(ch as u32)) {
            return false;
        }
    }
    c.after().is_none_or(|i| {
        matches!(c.punct(i), Some('.' | ',' | ';' | '!' | '?' | ')'))
            && (i + 1 == c.lexed.len() || !c.lexeme(i + 1).glued)
    })
}

/// Words that say a bare hour after `vanaf` is an opening time: `open
/// vanaf 10`, `geopend vanaf 9`. Without one, `kinderen vanaf 6.` and
/// `kost vanaf 10.` are an age and a price.
const OPENING_CUES: &[&str] = &["open", "geopend", "opent", "bereikbaar", "beschikbaar"];

/// Whether an opening word stands right before `vanaf` on the same line.
fn opening_cue(c: &Ctx<'_>) -> bool {
    c.before().is_some_and(|i| {
        OPENING_CUES.contains(&c.word(i))
            && c.text[c.lexeme(i).end as usize..c.lexeme(c.start).start as usize]
                .chars()
                .all(|ch| ch.is_whitespace() && !turbo_unicode::whitespace::is_line_break(ch as u32))
    })
}

fn b_from_hour(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (opening_cue(c) && opening_hours_context(c)).then(|| en::b_since(v, c))?
}

/// `vanaf 10 tot 12`. With two bare hours the range needs an opening word
/// or no word before it in its clause: `kinderen vanaf 6 tot 12.` is ages.
fn b_opening_hours(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !opening_hours_context(c) {
        return None;
    }
    let last = c.word(c.end - 1);
    let bare_end = last != "uur" && !last.contains([':', '.']);
    let clause_start = c.before().is_none_or(|i| c.punct(i).is_some());
    if bare_end && !clause_start && !opening_cue(c) {
        return None;
    }
    en::clock_range(c, DateSpec::None, clock_of(c, &v[0])?, clock_of(c, v.last()?)?)
}

/// Two hours, the second in `uur`, read as they are said: `tussen 3 en 5
/// uur`, `van 9 tot 11 uur`.
fn b_hour_range(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (s, e) = (clock_of(c, &v[0])?, clock_of(c, v.last()?)?);
    (c.word(c.end - 1) == "uur" && !en::stands(&s, &e)).then(|| en::clock_range(c, DateSpec::None, s, e))?
}

/// `volgende maand van 4-23`: two days of the month said first.
fn b_month_days(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::days_of(c, &v[1], &v[v.len() - 1], &v[0])
}

/// Two clocks in a part of the day.
fn in_part(s: Clock, e: Clock, p: Part) -> (Clock, Clock) {
    (s.with(part_meridiem(p, s.hour)), e.with(part_meridiem(p, e.hour)))
}

/// A clock range and a part of the day after it, which sets the half of
/// the day of both bounds: `8-9 's ochtends`, `5 tot 7 's avonds`.
fn b_range_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (s, e) = en::clocks(c, &v[0])?;
    let (s, e) = in_part(s, e, part_value(c, &v[1])?);
    en::clock_range(c, DateSpec::None, s, e)
}

/// A clock range on a day, or on a day's part.
fn dated_clocks(c: &Ctx<'_>, day: &Value, range: &Value) -> Option<Value> {
    let (date, part) = en::day_and_part(c, day)?;
    if let Some((k, length)) = en::clock_length(c, range) {
        let start = Point { date, time: TimeOfDay::Clock(k), ..Point::default() };
        return emit(c, TimeValue::range(Range::For { start, length }));
    }
    let (s, e) = en::clocks(c, range)?;
    let (s, e) = match part {
        Some(p) => in_part(s, e, p),
        None => (s, e),
    };
    en::clock_range(c, date, s, e)
}

/// Whether the match ends in two numbers joined by a hyphen, the first
/// the larger: `maandag 12-4` is a date, `maandag 3-8` hours.
fn falling_dash(c: &Ctx<'_>) -> bool {
    let e = c.end;
    e >= c.start + 3
        && c.is_punct(e - 2, '-')
        && c.lexeme(e - 2).glued
        && c.lexeme(e - 1).glued
        && matches!((c.raw(e - 3).parse::<u32>(), c.raw(e - 1).parse::<u32>()), (Ok(a), Ok(b)) if a > b)
}

/// A clock range on a day; a day of an open month only after `op`: `op
/// de 17 van 14.00 tot 16.00`.
fn b_date_trange(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if date_of(c, &v[0]).is_some_and(en::open_day) && c.before().is_none_or(|p| c.word(p) != "op") {
        return None;
    }
    if falling_dash(c) {
        return None;
    }
    dated_clocks(c, &v[0], v.last()?)
}

fn b_trange_date(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    dated_clocks(c, v.last()?, &v[0])
}

/// `de komende weken`: the coming one of the plural unit.
fn b_next_units(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[1]).1 & PLURAL == 0 {
        return None;
    }
    let d = length(i64::from(MILLI), &v[1])?;
    en::next(c, en::direction(&v[0])?, d, en::align_of(&v[1], &d)?)
}

/// `2 uur in de toekomst`: the coming duration.
fn b_in_future(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let d = duration_of(c, &v[0])?;
    en::next(c, true, d, crate::time::resolve::unit_grain(d.finest()?))
}

/// A bound of an open year in `year`.
fn with_year(p: Point, year: YearRef) -> Option<Point> {
    match p.date {
        DateSpec::Cal { year: YearRef::Any, month: month @ 1.., day, weekday } => {
            Some(Point { date: DateSpec::Cal { year, month, day, weekday }, ..p })
        }
        _ => None,
    }
}

/// `26 juni tot 28 juni in 2020`: a year for both bounds.
fn b_range_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let TimeValue::Range { range: Range::Between { start, start_edge, end, end_edge }, modifier } = tval(c, &v[0])?
    else {
        return None;
    };
    let year = crate::lang::en::time::year_ref(&v[1]);
    let (start, end) = (with_year(start, year)?, with_year(end, year)?);
    emit(c, TimeValue::Range { range: Range::Between { start, start_edge, end, end_edge }, modifier })
}

/// A date with a bounded clock time said after it: `om 15.00 of later op
/// maandag`.
fn b_moded_date(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_date_moded(&[v[1], v[0]], c)
}

/// `voor de nacht` without a clock or date is "for the night", not
/// "before today".
fn b_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if c.end - c.start == 3
        && c.word(c.start) == "voor"
        && c.word(c.start + 1) == "de"
        && c.word(c.start + 2) == "nacht"
    {
        return None;
    }
    en::b_before(v, c)
}

/// Whether the point at lexeme `at`, right after an article, is a
/// relative period (`de vorige week`) or a unit named by its number
/// (`de week 31`, `het jaar 2008`).
fn article_point(c: &Ctx<'_>, at: usize) -> (bool, bool) {
    let relative = super::DUTCH_TIMES.lexicon().lookup(c.word(at)).iter().any(|e| e.dim == RELW);
    let numbered =
        matches!(c.word(at), "week" | "jaar" | "jr") && at + 1 < c.end && c.lexeme(at + 1).kind == Kind::Numeral;
    (relative, numbered)
}

/// `sinds de vorige week`, `tot de week 31`: a relation before an article
/// and a relative or numbered point takes the point as it does without
/// the article. `voor` takes only the numbered one: `voor de komende
/// week` is "for the coming week".
fn after_article(v: &[Value], c: &Ctx<'_>, build: Build) -> Option<Value> {
    let (relative, numbered) = article_point(c, c.start + 2);
    (relative || numbered).then(|| build(v, c))?
}

fn before_numbered(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    article_point(c, c.start + 2).1.then(|| b_before(v, c))?
}

/// `de vorige week` as a bound of `.. tot ..`, `van .. tot ..` or
/// `tussen .. en ..`: the article is taken only before a relative or
/// numbered period, so `tussen de 5 en de 10` stays numbers.
fn article_bound(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (relative, numbered) = article_point(c, c.start + 1);
    (relative || numbered).then(|| en::b_point(v, c))?
}

/// A season with its written year after its article: `na de zomer van
/// 2025`. A relative one is a bound only where [`article_bound`] or
/// [`after_article`] takes it: `voor de volgende zomer` is "for the next
/// summer".
fn b_the_season(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!article_point(c, c.start + 1).0).then(|| en::b_the_season(v, c))?
}

/// `tot de volgende week` as the query grammar reads it: the whole period,
/// as `tot volgende week`.
pub(super) fn b_until_after_article(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    after_article(v, c, en::b_until_period)
}

/// `tot en met volgende week` as the query grammar reads it: the bound of
/// English `through`, with Dutch weekdays and parts of the day. A numbered
/// period after its article (`tot en met de week 31`) reads with no cue.
pub(super) fn b_until_including(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if matches!(c.word(c.start + 3), "de" | "het") && article_point(c, c.start + 4).1 {
        return None;
    }
    let joiners = en::Joiners {
        lexicon: super::DUTCH_TIMES.lexicon(),
        weekday: super::WEEKDAY,
        part: super::PART,
        month: super::MONTH,
        hour_words: &[crate::lang::nl::UNIT, crate::lang::nl::TEEN, crate::lang::nl::TENS],
        numbered: en::NUMBERED,
        half: &["half"],
        hour_marks: (&["uur", "u"], 24),
        dutch: true,
    };
    en::through_period(v, c, &joiners)
}

/// `later op de dag`: the second half of today.
fn b_later_in_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if unit_grain(&v[0]) != Some(TimeGrain::Day) || term(&v[0]).1 & PLURAL != 0 {
        return None;
    }
    let point = Point::date(DateSpec::Rel { grain: TimeGrain::Day, n: 0 });
    emit(c, TimeValue::Point { point, modifier: Modifier::portion(Portion::End), clip: true })
}

const fn rr(name: &'static str, dim: crate::engine::Dim, items: &'static [Item], build: crate::engine::Build) -> Rule {
    r(name, dim, 0, items, build)
}

/// The two gaps in `niet minder dan` and `niet meer dan` admit the
/// joiners used by `no less than`, including doubled invisible separators.
/// Keep the source lexemes for spans.
macro_rules! negated_move {
    ($head:literal, $($tail:expr),+) => {
        &[
            word("niet"),
            opt_separator(), opt_separator(), Item::GluedDash,
            word($head),
            opt_separator(), opt_separator(), opt_glued_word("-"),
            word("dan"), node(DUR), $($tail),+
        ]
    };
}

pub(super) static RULES: &[Rule] = &[
    rr("to", TO, &[word("tot")], en::b_empty),
    rr("to_including", TO, &[word("tot"), word("en"), word("met")], en::b_empty),
    rr("to_tm", TO, &[word("t"), word("/"), word("m")], en::b_empty),
    rr("to_dash", TO, &[word("-")], en::b_empty),
    rr("to_en_dash", TO, &[word("\u{2013}")], en::b_empty),
    rr("to_tilde", TO, &[word("~")], en::b_empty),
    // Bounds.
    rr("dpoint_date", DPOINT, &[node(DATE)], en::b_point),
    rr("dpoint_month", DPOINT, &[node(MONTHD)], en::b_point),
    rr("dpoint_period", DPOINT, &[node(PERIOD)], en::b_point),
    rr("dpoint_de_season", DPOINT, &[word("de"), node(PERIOD)], b_the_season),
    rr("dpoint_het_season", DPOINT, &[word("het"), node(PERIOD)], b_the_season),
    rr("dpoint_hol", DPOINT, &[node(HOL)], en::b_point),
    rr("dpoint_dt", DPOINT, &[node(DT)], en::b_point),
    rr("dpoint_dtp", DPOINT, &[node(DTP)], en::b_point),
    rr("dpoint_clock", DPOINT, &[node(CLOCK)], en::b_point),
    rr("dpoint_partd", DPOINT, &[node(PARTD)], en::b_point),
    rr("dpoint_edge", DPOINT, &[node(MODED)], en::b_edge_point),
    rr("adpoint", ADPOINT, &[node(DPOINT)], en::b_point),
    rr("adpoint_de", ADPOINT, &[word("de"), node(DPOINT)], article_bound),
    rr("adpoint_het", ADPOINT, &[word("het"), node(DPOINT)], article_bound),
    rr("tpoint_clock", TPOINT, &[node(CLOCK)], en::b_tpoint),
    rr("tpoint_bare", TPOINT, &[node(BARE)], en::b_tpoint),
    // Date ranges.
    rr("range", RANGE, &[node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_from", RANGE, &[word("van"), node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_since", RANGE, &[word("vanaf"), node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_between", RANGE, &[word("tussen"), node(ADPOINT), word("en"), node(ADPOINT)], b_range),
    rr("range_between_to", RANGE, &[word("tussen"), node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_days_of", RANGE, &[node(MDAY), node(TO), node(MDAY), opt_word("van"), node(DPOINT)], en::b_days_of),
    rr(
        "range_from_days_of",
        RANGE,
        &[word("van"), opt_word("de"), node(MDAY), node(TO), opt_word("de"), node(MDAY), opt_word("van"), node(DPOINT)],
        en::b_days_of,
    ),
    rr(
        "range_on_days_of",
        RANGE,
        &[word("op"), node(MDAY), node(TO), node(MDAY), opt_word("van"), node(DPOINT)],
        en::b_days_of,
    ),
    rr(
        "range_between_days_of",
        RANGE,
        &[
            word("tussen"),
            opt_word("de"),
            node(MDAY),
            word("en"),
            opt_word("de"),
            node(MDAY),
            opt_word("van"),
            node(DPOINT),
        ],
        en::b_days_of,
    ),
    rr("range_month_days_of", RANGE, &[node(DPOINT), word("van"), node(MDAY), node(TO), node(MDAY)], b_month_days),
    rr(
        "range_month_days",
        RANGE,
        &[node(super::MONTH), opt_word("."), node(MDAY), node(TO), node(MDAY)],
        en::b_month_days,
    ),
    rr(
        "range_month_article_days",
        RANGE,
        &[node(super::MONTH), word("de"), node(MDAY), node(TO), word("de"), node(MDAY)],
        en::b_month_days,
    ),
    rr("range_year", RANGE, &[node(RANGE), word("in"), node(YEAR)], b_range_year),
    rr("range_year_van", RANGE, &[node(RANGE), word("van"), node(YEAR)], b_range_year),
    // Clock ranges.
    rr("opening_hours", TRANGE, &[word("vanaf"), node(BARE), word("tot"), node(TPOINT)], b_opening_hours),
    rr("trange", TRANGE, &[node(TPOINT), node(TO), node(TPOINT)], en::b_trange),
    rr("trange_from", TRANGE, &[word("van"), node(TPOINT), node(TO), node(TPOINT)], en::b_trange),
    rr("trange_between", TRANGE, &[word("tussen"), node(TPOINT), word("en"), node(TPOINT)], en::b_trange),
    rr("trange_between_to", TRANGE, &[word("tussen"), node(TPOINT), node(TO), node(TPOINT)], en::b_trange),
    rr("trange_hours_from", TRANGE, &[word("van"), node(TPOINT), word("tot"), node(TPOINT)], b_hour_range),
    rr("trange_hours_between", TRANGE, &[word("tussen"), node(TPOINT), word("en"), node(TPOINT)], b_hour_range),
    rr("lrange", LRANGE, &[node(TPOINT), node(TO), node(TPOINT)], en::b_lrange),
    rr("lrange_from", LRANGE, &[word("van"), node(TPOINT), node(TO), node(TPOINT)], en::b_lrange),
    rr("lrange_between", LRANGE, &[word("tussen"), node(TPOINT), word("en"), node(TPOINT)], en::b_lrange),
    rr("lrange_between_to", LRANGE, &[word("tussen"), node(TPOINT), node(TO), node(TPOINT)], en::b_lrange),
    r("trange_part", TRANGE, 1, &[node(LRANGE), node(OF_PART)], b_range_part),
    r("trange_t_part", TRANGE, 1, &[node(TRANGE), node(OF_PART)], b_range_part),
    r("range_date_trange", RANGE, 2, &[node(DATE), opt_word(","), opt_word("om"), node(TRANGE)], b_date_trange),
    r("range_date_lrange", RANGE, 2, &[node(DATE), opt_word("om"), node(LRANGE)], b_date_trange),
    rr("range_dtp_trange", RANGE, &[node(DTP), node(TRANGE)], b_date_trange),
    rr("range_dtp_lrange", RANGE, &[node(DTP), node(LRANGE)], b_date_trange),
    rr("range_trange_date", RANGE, &[node(TRANGE), opt_word("op"), node(DATE)], b_trange_date),
    rr("range_trange_date_om", RANGE, &[word("om"), node(TRANGE), opt_word("op"), node(DATE)], b_trange_date),
    rr("range_lrange_date", RANGE, &[node(LRANGE), opt_word("op"), node(DATE)], b_trange_date),
    rr("range_lrange_date_om", RANGE, &[word("om"), node(LRANGE), opt_word("op"), node(DATE)], b_trange_date),
    rr("range_trange_dtp", RANGE, &[node(TRANGE), node(DTP)], b_trange_date),
    rr("range_lrange_dtp", RANGE, &[node(LRANGE), node(DTP)], b_trange_date),
    // Stretches from the reference.
    rr("range_next_n", RANGE, &[node(RELW), node(AMOUNT), node(UNIT)], en::b_next_n),
    rr("range_n_next", RANGE, &[node(AMOUNT), node(RELW), node(UNIT)], en::b_n_next),
    rr("range_next_dur", RANGE, &[node(RELW), node(DUR)], en::b_next_dur),
    rr("range_next_unit", RANGE, &[node(RELW), node(UNIT)], en::b_next_unit),
    rr("range_next_units", RANGE, &[node(RELW), node(UNIT)], b_next_units),
    rr("range_within", RANGE, &[word("binnen"), node(DUR)], en::b_within),
    rr("range_within_next", RANGE, &[word("binnen"), word("de"), node(RELW), node(DUR)], en::b_within),
    rr(
        "range_within_clock_working_days",
        RANGE,
        &[word("binnen"), node(DUR), opt_word(","), word("en"), node(DUR)],
        en::b_within_clock_working_days,
    ),
    rr(
        "range_within_clock_working_days_comma",
        RANGE,
        &[word("binnen"), node(DUR), word(","), node(DUR)],
        en::b_within_clock_working_days,
    ),
    rr(
        "range_within_next_clock_working_days",
        RANGE,
        &[word("binnen"), word("de"), node(RELW), node(DUR), opt_word(","), word("en"), node(DUR)],
        en::b_within_clock_working_days,
    ),
    rr(
        "range_within_next_clock_working_days_comma",
        RANGE,
        &[word("binnen"), word("de"), node(RELW), node(DUR), word(","), node(DUR)],
        en::b_within_clock_working_days,
    ),
    rr("range_in_future", RANGE, &[node(DUR), word("in"), word("de"), word("toekomst")], b_in_future),
    // Bounded and modified points.
    rr("moded_before", MODED, &[word("voor"), node(DPOINT)], b_before),
    rr("moded_niet_voor", MODED, &[word("niet"), word("voor"), node(DPOINT)], en::b_negated_before),
    rr("moded_before_de", MODED, &[word("voor"), word("de"), node(DPOINT)], before_numbered),
    rr("moded_before_het", MODED, &[word("voor"), word("het"), node(DPOINT)], before_numbered),
    rr("moded_by", MODED, &[word("tegen"), node(ADPOINT)], en::b_before),
    rr("moded_until", MODED, &[word("tot"), node(DPOINT)], en::b_before),
    // A query reads this as `tot` before a period named from the
    // reference; the document grammar has no bound for it.
    rr("moded_until_including", MODED, &[word("tot"), word("en"), word("met"), node(ADPOINT)], en::b_query_only),
    rr("moded_no_later_than", MODED, &[word("niet"), word("later"), word("dan"), node(ADPOINT)], en::b_until),
    rr("moded_at_the_latest", MODED, &[word("uiterlijk"), node(ADPOINT)], en::b_before),
    rr("moded_after", MODED, &[word("na"), node(DPOINT)], en::b_after),
    rr("moded_niet_na", MODED, &[word("niet"), word("na"), node(DPOINT)], en::b_negated_after),
    rr("moded_later_than", MODED, &[word("later"), word("dan"), node(ADPOINT)], en::b_after),
    rr(
        "moded_year_higher_than",
        MODED,
        &[word("het"), word("jaar"), word("hoger"), word("dan"), node(DPOINT)],
        en::b_after,
    ),
    rr("moded_since", MODED, &[word("sinds"), node(DPOINT)], en::b_since),
    rr("moded_since_de", MODED, &[word("sinds"), word("de"), node(DPOINT)], |v, c| after_article(v, c, en::b_since)),
    rr("moded_since_het", MODED, &[word("sinds"), word("het"), node(DPOINT)], |v, c| after_article(v, c, en::b_since)),
    rr("moded_from_de", MODED, &[word("vanaf"), word("de"), node(DPOINT)], |v, c| after_article(v, c, en::b_since)),
    rr("moded_from_het", MODED, &[word("vanaf"), word("het"), node(DPOINT)], |v, c| after_article(v, c, en::b_since)),
    rr("moded_after_de", MODED, &[word("na"), word("de"), node(DPOINT)], |v, c| after_article(v, c, en::b_after)),
    rr("moded_after_het", MODED, &[word("na"), word("het"), node(DPOINT)], |v, c| after_article(v, c, en::b_after)),
    rr("moded_until_de", MODED, &[word("tot"), word("de"), node(DPOINT)], |v, c| after_article(v, c, en::b_before)),
    rr("moded_until_het", MODED, &[word("tot"), word("het"), node(DPOINT)], |v, c| after_article(v, c, en::b_before)),
    rr("moded_from_hour", MODED, &[word("vanaf"), node(BARE)], b_from_hour),
    rr("moded_from", MODED, &[word("vanaf"), node(DPOINT)], en::b_since),
    rr("moded_as_early_as", MODED, &[word("zo"), word("vroeg"), word("als"), node(ADPOINT)], en::b_since),
    rr(
        "moded_as_early_as_al",
        MODED,
        &[word("al"), word("zo"), word("vroeg"), word("als"), node(ADPOINT)],
        en::b_since,
    ),
    rr("moded_as_late_as", MODED, &[word("zo"), word("laat"), word("als"), node(ADPOINT)], en::b_until),
    rr("moded_as_late_as_al", MODED, &[word("al"), word("zo"), word("laat"), word("als"), node(ADPOINT)], en::b_until),
    rr("moded_or_later", MODED, &[node(DPOINT), word("of"), word("later")], en::b_since_after),
    rr("moded_and_later", MODED, &[node(DPOINT), word("en"), word("later")], en::b_since_after),
    rr("moded_and_after", MODED, &[node(DPOINT), word("en"), word("daarna")], en::b_since_after),
    rr("moded_and_higher", MODED, &[node(DPOINT), word("en"), word("hoger")], en::b_since_after),
    rr("moded_around", MODED, &[word("rond"), node(ADPOINT)], en::b_approx),
    rr("moded_about", MODED, &[word("omstreeks"), node(ADPOINT)], en::b_approx),
    rr("moded_before_around", MODED, &[word("voor"), word("rond"), node(ADPOINT)], en::b_before_around),
    rr("moded_after_around", MODED, &[word("na"), word("rond"), node(ADPOINT)], en::b_after_around),
    rr("moded_date", MODED, &[node(DATE), node(MODED)], en::b_date_moded),
    rr("moded_on_date", MODED, &[node(MODED), word("op"), node(DATE)], b_moded_date),
    rr(
        "moded_more_before",
        MODED,
        &[word("meer"), word("dan"), node(DUR), word("voor"), node(DPOINT)],
        en::b_more_before,
    ),
    rr(
        "moded_longer_before",
        MODED,
        &[word("langer"), word("dan"), node(DUR), word("voor"), node(DPOINT)],
        en::b_more_before,
    ),
    rr("moded_more_after", MODED, &[word("meer"), word("dan"), node(DUR), word("na"), node(DPOINT)], en::b_more_after),
    rr(
        "range_less_before",
        RANGE,
        &[word("minder"), word("dan"), node(DUR), word("voor"), node(DPOINT)],
        en::b_less_before,
    ),
    rr("moded_no_less_after", MODED, negated_move!("minder", word("na"), node(DPOINT)), en::b_no_less_after),
    rr("moded_no_more_after", MODED, negated_move!("meer", word("na"), node(DPOINT)), en::b_no_more_after),
    rr(
        "range_less_after",
        RANGE,
        &[word("minder"), word("dan"), node(DUR), word("na"), node(DPOINT)],
        en::b_less_after,
    ),
    // `vanaf` moves a point as `na` does, so a comparison before it
    // bounds the moved point too: `meer dan 3 uur vanaf vandaag`.
    rr(
        "moded_more_from",
        MODED,
        &[word("meer"), word("dan"), node(DUR), word("vanaf"), node(DPOINT)],
        en::b_more_after,
    ),
    rr("moded_no_less_from", MODED, negated_move!("minder", word("vanaf"), node(DPOINT)), en::b_no_less_after),
    rr("moded_no_more_from", MODED, negated_move!("meer", word("vanaf"), node(DPOINT)), en::b_no_more_after),
    rr(
        "range_less_from",
        RANGE,
        &[word("minder"), word("dan"), node(DUR), word("vanaf"), node(DPOINT)],
        en::b_less_after,
    ),
    rr("moded_no_less_before", MODED, negated_move!("minder", word("voor"), node(DPOINT)), en::b_no_less_before_day),
    rr("moded_no_more_before", MODED, negated_move!("meer", word("voor"), node(DPOINT)), en::b_no_more_before_day),
    rr("moded_no_less_ago", MODED, negated_move!("minder", word("geleden")), en::b_niet_ago),
    rr("moded_no_more_ago", MODED, negated_move!("meer", word("geleden")), en::b_niet_ago),
    // Portions.
    rr("moded_start", MODED, &[word("begin"), opt_word("van"), node(DPOINT)], en::b_start),
    rr("moded_the_start", MODED, &[word("het"), word("begin"), word("van"), node(DPOINT)], en::b_start),
    rr(
        "moded_the_start_aan",
        MODED,
        &[word("aan"), word("het"), word("begin"), word("van"), node(DPOINT)],
        en::b_start,
    ),
    rr("moded_the_start_de", MODED, &[word("de"), word("start"), word("van"), node(DPOINT)], en::b_start),
    rr("moded_early_in_day", MODED, &[node(DPOINT), word("vroeg"), word("op"), word("de"), word("dag")], en::b_start),
    rr("moded_mid_month", MODED, &[word("half"), node(MONTHD)], en::b_mid),
    rr("moded_mid", MODED, &[word("halverwege"), node(DPOINT)], en::b_mid),
    rr("moded_medio", MODED, &[word("medio"), node(DPOINT)], en::b_mid),
    rr("moded_middle", MODED, &[word("midden"), word("van"), node(DPOINT)], en::b_mid),
    rr("moded_middle_het", MODED, &[word("het"), word("midden"), word("van"), node(DPOINT)], en::b_mid),
    rr("moded_end", MODED, &[word("eind"), opt_word("van"), node(DPOINT)], en::b_end),
    rr("moded_end_einde", MODED, &[word("einde"), opt_word("van"), node(DPOINT)], en::b_end),
    rr("moded_the_end", MODED, &[word("het"), word("eind"), word("van"), node(DPOINT)], en::b_end),
    rr("moded_the_end_aan", MODED, &[word("aan"), word("het"), word("eind"), word("van"), node(DPOINT)], en::b_end),
    rr("moded_the_end_einde", MODED, &[word("het"), word("einde"), word("van"), node(DPOINT)], en::b_end),
    rr(
        "moded_the_end_einde_aan",
        MODED,
        &[word("aan"), word("het"), word("einde"), word("van"), node(DPOINT)],
        en::b_end,
    ),
    rr("moded_end_the", MODED, &[word("eind"), word("van"), word("de"), node(DPOINT)], en::b_end),
    rr("moded_end_of_unit", MODED, &[word("eind"), word("van"), word("de"), node(UNIT)], en::b_end_of_unit),
    rr("moded_end_of_unit_einde", MODED, &[word("einde"), word("van"), word("de"), node(UNIT)], en::b_end_of_unit),
    rr(
        "moded_the_end_of_unit",
        MODED,
        &[word("het"), word("eind"), word("van"), word("de"), node(UNIT)],
        en::b_end_of_unit,
    ),
    rr(
        "moded_the_end_of_unit_einde",
        MODED,
        &[word("het"), word("einde"), word("van"), word("de"), node(UNIT)],
        en::b_end_of_unit,
    ),
    rr("end_day", END_DAY, &[word("eind"), word("van"), word("de"), word("dag")], en::b_empty),
    rr("end_day_einde", END_DAY, &[word("einde"), word("van"), word("de"), word("dag")], en::b_empty),
    rr("moded_end_of_day", MODED, &[node(END_DAY)], en::b_end_of_day),
    rr("moded_end_of_day_het", MODED, &[word("het"), node(END_DAY)], en::b_end_of_day),
    rr("moded_end_of_day_aan", MODED, &[word("aan"), opt_word("het"), node(END_DAY)], en::b_end_of_day),
    rr("moded_end_of_day_date", MODED, &[node(END_DAY), node(DPOINT)], en::b_end_of_day_date),
    rr("moded_end_of_day_het_date", MODED, &[word("het"), node(END_DAY), node(DPOINT)], en::b_end_of_day_date),
    rr(
        "moded_end_of_day_aan_date",
        MODED,
        &[word("aan"), opt_word("het"), node(END_DAY), node(DPOINT)],
        en::b_end_of_day_date,
    ),
    rr("moded_earlier", MODED, &[word("eerder"), node(DPOINT)], en::b_earlier),
    rr("moded_later", MODED, &[word("later"), node(DPOINT)], en::b_later),
    rr("moded_earlier_in_de", MODED, &[word("eerder"), word("in"), word("de"), node(UNIT)], en::b_earlier_in_the),
    rr("moded_earlier_in_het", MODED, &[word("eerder"), word("in"), word("het"), node(UNIT)], en::b_earlier_in_the),
    rr("moded_later_in_de", MODED, &[word("later"), word("in"), word("de"), node(UNIT)], en::b_later_in_the),
    rr("moded_later_in_het", MODED, &[word("later"), word("in"), word("het"), node(UNIT)], en::b_later_in_the),
    rr("moded_later_in_day", MODED, &[word("later"), word("op"), word("de"), node(UNIT)], b_later_in_day),
];
