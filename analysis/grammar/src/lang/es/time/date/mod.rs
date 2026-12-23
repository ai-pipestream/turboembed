//! Dates and periods: `3 de enero del 2019`, `27/11`, `31-dic-1994`,
//! `el día 18`, `viernes 6 de julio`, `el lunes que viene`, `marzo de
//! 2015`, `la semana pasada`, `el primer trimestre de 2017`, `los años
//! noventa`, `el año fiscal 2008`, holidays and seasons. Days come before
//! months in digits: `3/5/2018` is the third of May.

use turbo_analysis_layers::{Date, Modifier, Relation, TimeGrain};

use crate::engine::{Ctx, Grammar, Item, Kind, Mention, Parser, Rule, glued, glued_word, node, opt_word, word};
use crate::lang::en::time::clock::{dig_len, dig_zero};
use crate::lang::en::time::date as en;
use crate::lang::en::time::lexicon::{self as words, rel};
use crate::lang::en::time::{emit_date, r, term, term_value, year_ref};
use crate::time::clock::Meridiem;
use crate::time::spec::{DateSpec, Point, Range, TimeOfDay, TimeValue, YearKind, YearRef};
use crate::value::Value;

use crate::lang::en::time::lexicon::{BLACK_FRIDAY, EARTH, INDEPENDENCE, PATRICK, VALENTINE, WORKERS};
use crate::lang::es::time::{
    ABBR, AMOUNT, ART, DATE, DAYWORD, DE, DIG, DOM, DT, DUR, HOL, HOLIDAY, KIND, MD, MDAY, MONTH, MONTHD, PERIOD,
    PLURAL, QTR, RELW, ROMAN, SEASON, SEP, SHORT, UNIT, WD, WEEKDAY, YEAR,
};
use crate::lang::es::{INT, NUMERAL, ORD, TEEN, TENS};

/// A range that supplies a month or year to its first day must outrank
/// a datetime made from just the second day and its attached clock.
pub(super) fn reservation(parser: &Parser, id: u32, ctx: &Ctx<'_>, query: bool) -> Option<u32> {
    let chart = parser.chart();
    let node = &chart.nodes[id as usize];
    let end = ctx.lexeme(ctx.end - 1).end;
    if query && node.dim == super::RANGE {
        let [(_, left), (second, right)] = range_parts(parser, id)?;
        let endpoint = &chart.nodes[second as usize];
        // An ADPOINT may carry an article outside the date itself.
        let day = if endpoint.dim == super::ADPOINT {
            &chart.nodes[*chart.children(second).last()? as usize]
        } else {
            endpoint
        };
        let start = day.start as usize;
        let attached = chart
            .starting_at(start)
            .filter_map(|(dt_id, dt)| {
                if dt.dim != super::DT || dt.end <= node.end {
                    return None;
                }
                let point = crate::lang::en::time::plain(ctx, &dt.value)?;
                let full = Ctx { start, end: dt.end as usize, ..*ctx };
                if point.date != right.date || !super::keep(parser.grammar().rules(), dt, &full) {
                    return None;
                }
                // Give the range priority but leave a joined clock eligible
                // to beat the generic duration on the same bytes (`17h`),
                // and a clock that states its half of the day or a part of
                // the day (`a las 5 de la tarde`) to read as a time of its
                // own. An impossible last day still masks the whole datetime.
                let clock = &chart.nodes[*chart.children(dt_id).last()? as usize];
                let unit = clock.start as usize + 1;
                let joined = clock.dim == super::CLOCK
                    && unit < clock.end as usize
                    && ctx.lexeme(unit).glued
                    && ctx.word(unit) == "h";
                let stated = match point.time {
                    TimeOfDay::Clock(clock) => matches!(clock.meridiem, Meridiem::Am | Meridiem::Pm),
                    TimeOfDay::Part(_) => true,
                    _ => false,
                };
                Some((ctx.lexeme(full.end - 1).end, joined || stated))
            })
            .max()
            .map(|(through, eligible)| if eligible && !impossible(right.date) { end } else { through });
        return attached.or_else(|| (impossible(left.date) || impossible(right.date)).then_some(end));
    }
    if node.dim != DATE && !(query && node.dim == super::DT) {
        return None;
    }
    let point = crate::lang::en::time::plain(ctx, &node.value)?;
    let DateSpec::Cal { day, month, .. } = point.date else { return None };
    if !impossible(point.date) {
        return None;
    }
    // Keep numeric February dates and document datetime composition on
    // their original path. An impossible named query date masks its clock.
    let named = |i| super::SPANISH_TIMES.lexicon().lookup(ctx.word(i)).iter().any(|entry| entry.dim == MONTH);
    (day == 31 || query && month == 2 && (ctx.start..ctx.end).any(named)).then_some(end)
}

fn impossible(date: DateSpec) -> bool {
    let DateSpec::Cal { year, month: month @ 1.., day: day @ 29..=31, .. } = date else { return false };
    // With no fixed year, test possibility in a leap year. Resolution
    // chooses the actual occurrence of February 29 against the reference.
    let year = match year {
        YearRef::Abs(y) => i32::from(y),
        YearRef::Short(y) => 2000 + i32::from(y),
        YearRef::Any | YearRef::Rel(_) => 2000,
    };
    Date::new(year, month, day).is_none()
}

fn calendar_days(value: Option<TimeValue>) -> Option<(Point, Point)> {
    let TimeValue::Range { range: Range::Between { start, end, .. }, .. } = value? else { return None };
    let day = |p: Point| {
        p.time == TimeOfDay::None && p.shift.is_zero() && matches!(p.date, DateSpec::Cal { month: 1.., day: 1.., .. })
    };
    (day(start) && day(end)).then_some((start, end))
}

/// Use the calendar fields assigned by the range builder while keeping
/// the source words of each day. A bare first day takes only its digits.
fn range_parts(parser: &Parser, id: u32) -> Option<[(u32, Point); 2]> {
    let chart = parser.chart();
    let node = &chart.nodes[id as usize];
    if node.dim != super::RANGE {
        return None;
    }
    let (start, end) = calendar_days(parser.times().get(&node.value))?;
    let kids = chart.children(id);
    // `a partir de` keeps its `de` or `del` as the range's first child,
    // ahead of the first endpoint.
    let kids = match kids.split_first() {
        Some((&de, rest)) if chart.nodes[de as usize].dim == DE => rest,
        _ => kids,
    };
    let first = *kids.first()?;
    let left = &chart.nodes[first as usize];
    let second = if left.dim == MDAY {
        // MDAY, [TO], MDAY, DE, DPOINT.
        let [.., second, _, _] = kids else { return None };
        *second
    } else {
        // The range builder has already applied the end year, including
        // the previous year when the range crosses New Year.
        let TimeValue::Point { point, .. } = parser.times().get(&left.value)? else { return None };
        if !matches!(point.date, DateSpec::Cal { year: YearRef::Any, .. }) || start.date == point.date {
            return None;
        }
        *kids.last()?
    };
    Some([(first, start), (second, end)])
}

pub(super) fn split_range(parser: &Parser, id: u32, reserved_end: u32) -> Option<[Mention; 2]> {
    let [(first, start), (second, end)] = range_parts(parser, id)?;
    if !impossible(start.date) && !impossible(end.date) {
        return None;
    }
    let chart = parser.chart();
    let lex = &parser.lexed().lexemes;
    // A range opened by `desde` or `a partir de` keeps a possible
    // first day as the open bound the cue gives alone (`desde el 28 de
    // febrero de 2028` reads `>= 2028-02-28`), not a single day. An
    // impossible first day stays plain, so the binder still sees the
    // split pair and the valid last day keeps its reading. `del`, `de`
    // and `entre` have no open-bound reading and stay a single day.
    let since = !impossible(start.date)
        && matches!(
            super::rule_name(parser.grammar().rules(), &chart.nodes[id as usize]),
            "range_desde"
                | "range_a_partir"
                | "range_desde_days_of"
                | "range_desde_el_days_of"
                | "range_a_partir_days_of"
        );
    let held = if since {
        TimeValue::Point { point: start, modifier: Modifier::relation(Relation::Since), clip: false }
    } else {
        TimeValue::point(start)
    };
    let part = |from: u32, node: u32, end: u32, value: TimeValue| Mention {
        start: lex[chart.nodes[from as usize].start as usize].start,
        end,
        node,
        value: parser.times().intern(value),
    };
    let byte_end = |i: u32| lex[chart.nodes[i as usize].end as usize - 1].end;
    // A failed endpoint must mask any nested clock in other time layers.
    let until = if impossible(end.date) { reserved_end } else { byte_end(id) };
    // The first part starts with the range, so the words that open it
    // (`desde`, `del`) go with the first day and are not left behind.
    Some([part(id, first, byte_end(first), held), part(second, second, until, TimeValue::point(end))])
}

mod builders;
use builders::*;

mod figures;
use figures::*;

mod holiday_near;
use holiday_near::*;

mod impossible;
pub(super) use impossible::takes_day_of_month_before;

mod rules;
pub(super) use rules::RULES;

/// Holiday names that start with a time word of their own: that word and
/// the rest of the name. `viernes negro` is no Friday and `semana santa`
/// no week.
const HOLIDAY_HEADS: &[(&str, &[&str])] = &[
    ("viernes", &["negro"]),
    ("viernes", &["santo"]),
    ("semana", &["santa"]),
    ("martes", &["de", "carnaval"]),
    ("miercoles", &["de", "ceniza"]),
    ("domingo", &["de", "ramos"]),
    ("jueves", &["santo"]),
    ("sabado", &["santo"]),
    ("domingo", &["de", "resurreccion"]),
    ("domingo", &["de", "pascua"]),
    ("lunes", &["de", "pascua"]),
];

/// Whether lexeme `i` is a `semana` that the words before it already hold:
/// the weekend's in `fin de semana` or `fines de semana`, or a counted or
/// quantified week in `1 semana`, `una semana`, `cada semana` or `por
/// semana` before a place named for a saint. Such a word starts no `semana
/// santa`: `fin de semana santa cruz` is a weekend and a place, `1 semana
/// santa fe` a week and a place.
pub(super) fn held_semana(ctx: &Ctx<'_>, i: usize) -> bool {
    if i == 0 || ctx.word(i) != "semana" {
        return false;
    }
    let before = ctx.word(i - 1);
    let counted = matches!(before, "una" | "cada" | "por") || ctx.lexeme(i - 1).kind == Kind::Numeral;
    counted && place_after_santa(ctx, i) || i >= 2 && before == "de" && matches!(ctx.word(i - 2), "fin" | "fines")
}

/// Whether `santa` follows `semana` at `i` and a saint's name joins it and
/// ends the phrase, as in `1 semana santa fe` or `cada semana santa clara,
/// 2026`. Any other word there leaves the holiday (`una semana santa
/// tranquila`), and so does a word after the name, which can make it a
/// person (`cada semana santa isabel cocina`, `una semana santa ana y pedro`).
fn place_after_santa(ctx: &Ctx<'_>, i: usize) -> bool {
    let (santa, name, next) = (i + 1, i + 2, i + 3);
    name < ctx.lexed.len()
        && ctx.word(santa) == "santa"
        && ctx.joins_previous(santa)
        && ctx.joins_previous(name)
        && ctx.lexeme(name).kind == Kind::Word
        && crate::lang::es::names_saint_place(ctx.word(name))
        && (next >= ctx.lexed.len() || !ctx.joins_previous(next) || ctx.lexeme(next).kind != Kind::Word)
}

/// The lexeme after `prev` that joins it as part of one holiday name:
/// either across a space in the same paragraph or across a dash glued on
/// both sides.
fn next_holiday_word(ctx: &Ctx<'_>, prev: usize) -> Option<usize> {
    let a = prev + 1;
    if a >= ctx.lexed.len() {
        return None;
    }
    if ctx.punct(a).is_some_and(|c| crate::lang::en::holiday_name_dash(c) && ctx.is_punct(a, c)) {
        (ctx.lexeme(a).glued && a + 1 < ctx.lexed.len() && ctx.lexeme(a + 1).glued).then_some(a + 1)
    } else {
        ctx.joins_previous(a).then_some(a)
    }
}

/// Whether the relative word that ends a holiday belongs to what follows
/// it: a complement after `anterior` or `siguiente` (`la navidad anterior
/// a la boda`), or a unit or weekday it heads and agrees with, or
/// `mañana`, in the same paragraph (`navidad próximo año`, `halloween
/// próxima semana`, `el viernes santo pasado mañana`). `la navidad pasada`,
/// `la navidad pasada día 3` and a unit past a paragraph break take
/// neither.
pub(super) fn relative_opens_next(ctx: &Ctx<'_>) -> bool {
    let Some(a) = ctx.after() else { return false };
    let (rel, after) = (ctx.word(ctx.end - 1), ctx.word(a));
    if matches!(rel, "anterior" | "anteriores" | "siguiente" | "siguientes")
        && matches!(after, "a" | "al" | "de" | "del")
    {
        return true;
    }
    ctx.joins_previous(a)
        && super::SPANISH_TIMES.lexicon().lookup(after).iter().any(|e| match e.dim {
            super::UNIT | super::WEEKDAY => agrees(rel, e),
            dim => dim == super::DAYWORD && e.value == 1,
        })
}

/// `fin de semana de la <holiday>` and `finde de la <holiday>` as the
/// holiday's weekend, unless a relative word heads the weekend in the
/// same paragraph (`el próximo fin de semana de la navidad`): then the
/// relative rules below name the holiday's weekend in its direction,
/// and this shorter reading stands down so the relative word is never
/// left over.
pub(super) fn b_holiday_weekend_de_la(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if relative_heads(c) { None } else { en::b_holiday_weekend(v, c) }
}

/// Whether a relative word stands right before the match in its
/// paragraph: the `próximo` of `próximo fin de semana de la navidad`.
pub(super) fn relative_heads(c: &Ctx<'_>) -> bool {
    c.before().is_some_and(|b| {
        c.joins_previous(c.start) && super::SPANISH_TIMES.lexicon().lookup(c.word(b)).iter().any(|e| e.dim == RELW)
    })
}

/// `el próximo fin de semana de navidad`, `este finde de la navidad`:
/// the relative word before the weekend points at the holiday's own
/// weekend, as `next christmas weekend` does, so `próximo` and
/// `siguiente` name the next one and `pasado`, `anterior` and `último`
/// the last one. `este` names the reference year's weekend, even after
/// that holiday has passed, as `this September` names the reference's
/// year. Any relative word moves nothing when the holiday carries its
/// year (`el próximo fin de semana de navidad de 2027`). Only a word
/// that heads the weekend counts ([`heads_fin`]).
pub(super) fn holiday_weekend_near(c: &Ctx<'_>, rel: &Value, hol: &Value) -> Option<Value> {
    if !heads_fin(c) {
        return None;
    }
    let (holiday, year) = match crate::lang::en::time::date_of(c, hol)? {
        DateSpec::Holiday { holiday, year } => (holiday, year),
        _ => return None,
    };
    if year != YearRef::Any {
        return emit_date(c, DateSpec::HolidayWeekend { holiday, year });
    }
    if term(rel).1 == rel::THIS {
        return emit_date(c, DateSpec::HolidayWeekend { holiday, year: YearRef::Rel(0) });
    }
    let future = crate::lang::en::time::range::direction(rel)?;
    emit_date(c, DateSpec::HolidayWeekendNear { holiday, future })
}

/// Whether the relative word of a `rel_*` weekend match heads its
/// `fin`: it agrees with singular masculine `fin` or `finde`, as
/// [`agrees`] reads agreement with a unit, and it is no preceding
/// period's tail. A word right before it in its paragraph that it
/// agrees with as a postposed adjective owns it (`semana pasada`,
/// `el mes pasado`, `viernes pasado`, `verano pasado`), so that
/// period keeps it and the weekend reads plain after it. A weekend
/// written out before it owns it through its head `fin` (`el fin de
/// semana pasado fin de semana de navidad`, `fin de la semana`),
/// whatever `semana` wants.
fn heads_fin(c: &Ctx<'_>) -> bool {
    let rel_at = if c.word(c.start) == "el" { c.start + 1 } else { c.start };
    let rel = c.word(rel_at);
    let fin = crate::engine::Entry { word: "fin", dim: super::UNIT, value: 0, flags: 0 };
    if !agrees(rel, &fin) {
        return false;
    }
    let owned = rel_at.checked_sub(1).filter(|_| c.joins_previous(rel_at)).is_some_and(|b| {
        // An abbreviated weekday includes its glued full stop (`vie. pasado`).
        let b = if b > 0
            && c.word(b) == "."
            && matches!(c.word(b - 1), "lun" | "mar" | "mie" | "jue" | "vie" | "sab" | "dom")
            && c.lexeme(b - 1).end == c.lexeme(b).start
        {
            b - 1
        } else {
            b
        };
        let back = |n: usize| b.checked_sub(n).filter(|&i| c.joins_previous(i + 1)).map(|i| c.word(i));
        let la = usize::from(back(1) == Some("la"));
        let weekend = c.word(b) == "semana" && back(1 + la) == Some("de") && back(2 + la) == Some("fin");
        // A holiday before the word takes it whatever its gender, as
        // `hol_after` reads it: `la navidad anterior`, `halloween
        // pasado`, `el día del trabajo pasado`.
        let ends = |name: &[&str]| {
            name.iter().rev().enumerate().all(|(n, &w)| if n == 0 { c.word(b) == w } else { back(n) == Some(w) })
        };
        let holiday = super::SPANISH_TIMES.lexicon().lookup(c.word(b)).iter().any(|e| e.dim == super::HOLIDAY)
            || ends(&["año", "nuevo"])
            || ends(&["dia", "del", "trabajo"])
            || ends(&["dia", "del", "trabajador"])
            || ends(&["dia", "de", "la", "independencia"])
            || ends(&["dia", "de", "la", "tierra"])
            || ends(&["dia", "de", "san", "valentin"])
            || ends(&["dia", "de", "san", "patricio"])
            || HOLIDAY_HEADS.iter().any(|&(head, rest)| ends(rest) && back(rest.len()) == Some(head));
        weekend
            || holiday && rel != "este"
            || super::SPANISH_TIMES
                .lexicon()
                .lookup(c.word(b))
                .iter()
                .any(|e| matches!(e.dim, super::UNIT | super::WEEKDAY | super::SEASON) && agrees(rel, e))
    });
    !owned
}

/// Whether a relative word agrees in gender and number with the unit or
/// weekday `noun`: `próximo año`, `pasada semana`, `siguientes meses`, not
/// `pasada día` or `pasada años`. `siguiente` and `anterior` carry no
/// gender, and `lunes` to `viernes` no number.
fn agrees(rel: &str, noun: &crate::engine::Entry) -> bool {
    let (stem, plural) = rel.strip_suffix('s').map_or((rel, false), |stem| (stem, true));
    let feminine = matches!(
        noun.word.trim_end_matches('s'),
        "semana" | "quincena" | "decada" | "noche" | "hora" | "hra" | "hr" | "h"
    );
    let gender = match stem.chars().last() {
        Some('a') => feminine,
        Some('o') => !feminine,
        _ => true,
    };
    let invariable = noun.dim == super::WEEKDAY && noun.word.ends_with("es");
    gender && (invariable || plural == (noun.flags & super::PLURAL != 0))
}

/// Whether the match ends on the first word of a holiday's name, as in
/// `el próximo viernes negro`, `esta semana santa` or `viernes-santo`: the
/// time word inside the name is no mention of its own. The words are one
/// name across a space inside a paragraph or a dash glued on both sides,
/// so `el viernes - santo remedio` and a `Negro` that opens the next
/// paragraph leave the day alone.
pub(super) fn splits_holiday(ctx: &Ctx<'_>) -> bool {
    if held_semana(ctx, ctx.end - 1) {
        return false;
    }
    let last = ctx.word(ctx.end - 1);
    HOLIDAY_HEADS.iter().any(|&(head, rest)| {
        if head != last {
            return false;
        }
        let mut cur = ctx.end - 1;
        rest.iter().all(|&word| {
            let Some(next) = next_holiday_word(ctx, cur) else { return false };
            cur = next;
            ctx.word(cur) == word
        })
    })
}
