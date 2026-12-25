//! A bare counted offset names the period it lands in: `a month ago` is
//! the whole of last month and `over 3 weken` the whole of that week, as
//! `3 months ago` and `in 3 weeks` are. The time grammars resolve such an
//! offset to the day it lands on; a search filters on the period of the
//! offset's unit, in every query language and however the count is
//! written (`a`, `three`, `un`, `drie`).

use turbo_analysis::Span;
use turbo_analysis_layers::{
    DAY_SECONDS, Date, Granularity, Portion, Relation, TemporalValue, TimeGrain, TimeKind, TimeMention,
};

use super::offset_clock_text::{ends_in_a_listed_hour, is_no_hour, lists, names_clock, repeats};
use super::offset_day_words::names_a_time_of_day;
use super::offset_named_day::is_a_calendar_day;
use super::offset_pointed_day::{named_after, named_before};
use crate::lang_model::compose_es_accents;
use crate::model::{FilterKind, QueryFilter, resolve_temporal_value_range};

/// The language whose time grammar read the mention.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum Language {
    English,
    Spanish,
    Dutch,
}

/// The period a unit word counts, or `Day` for a unit that names no
/// period of days (a day, a clock unit).
fn unit(word: &str, language: Language) -> Option<Granularity> {
    use Granularity::{Day, Month, Quarter, Week, Year};
    Some(match language {
        Language::English => match word {
            "week" | "weeks" | "wk" | "wks" => Week,
            "month" | "months" => Month,
            "quarter" | "quarters" => Quarter,
            "year" | "years" | "yr" | "yrs" => Year,
            "day" | "days" | "hour" | "hours" | "hr" | "hrs" | "minute" | "minutes" | "min" | "mins" | "second"
            | "seconds" | "sec" | "secs" | "decade" | "decades" | "fortnight" | "fortnights" | "weekend"
            | "weekends" => Day,
            _ => return None,
        },
        Language::Spanish => match word {
            "semana" | "semanas" => Week,
            "mes" | "meses" => Month,
            "trimestre" | "trimestres" => Quarter,
            "año" | "años" => Year,
            "día" | "días" | "dia" | "dias" | "hora" | "horas" | "minuto" | "minutos" | "segundo" | "segundos"
            | "década" | "décadas" | "decada" | "decadas" | "quincena" | "quincenas" => Day,
            _ => return None,
        },
        Language::Dutch => match word {
            "week" | "weken" => Week,
            "maand" | "maanden" => Month,
            "kwartaal" | "kwartalen" => Quarter,
            "jaar" | "jaren" => Year,
            "dag" | "dagen" | "uur" | "uren" | "minuut" | "minuten" | "seconde" | "seconden" | "decennium"
            | "decennia" | "weekend" | "weekenden" | "weekeinde" => Day,
            _ => return None,
        },
    })
}

/// Whether `word`, lowercased, is part of a written count: digits, a
/// number word or an article of one of the query languages, or a word
/// that joins them (`a couple of`, `ciento veinte y cinco`, `vijf en
/// twintig`). A word with punctuation on it is none: `2 years, 3 months
/// ago` is a compound.
fn counts(word: &str) -> bool {
    word.bytes().all(|b| b.is_ascii_digit())
        || super::written_amounts::is_number_word(word)
        || crate::lang_model::is_es_cardinal_word(word)
        || matches!(word, "couple" | "of" | "and" | "y" | "mil" | "par" | "de" | "en" | "paar" | "duizend" | "miljoen")
}

/// The words of a bare offset between its cue and its unit: the count
/// and the unit, as `(count words, unit word)`. The cue stands before
/// the count (`in`, `hace`, `en`, `over`) or after the unit (`ago`,
/// `atrás`, `geleden`).
fn counted(words: &[String], language: Language) -> Option<(&[String], &str)> {
    let texts: Vec<&str> = words.iter().map(String::as_str).collect();
    let body = match (language, texts.as_slice()) {
        (Language::English, ["in", ..]) => &words[1..],
        (Language::English, [.., "ago"]) => &words[..words.len() - 1],
        (Language::Spanish, ["hace" | "en", ..]) => &words[1..],
        (Language::Spanish, [.., "atrás" | "atras"]) => &words[..words.len() - 1],
        (Language::Dutch, ["over" | "in", ..]) => &words[1..],
        (Language::Dutch, [.., "geleden"]) => &words[..words.len() - 1],
        _ => return None,
    };
    let (unit, count) = body.split_last()?;
    Some((count, unit))
}

/// A bare counted offset the grammar read: its span, the period of its
/// unit that it lands in, the day it lands on, whether it is an
/// English count in digits (`3 weeks ago`), and whether it is Dutch,
/// where `en` and `of` list, with the language itself.
pub(super) struct Offset {
    span: Span,
    period: TemporalValue,
    day: Date,
    digits: bool,
    dutch: bool,
    language: Language,
}

/// The bare counted offset `m` is, if it is one: a day the grammar moved
/// from the reference by a count of weeks, months, quarters or years,
/// with no day named and no bound on it. A count of days lands on its
/// day, and so does a compound count (`3 months and 2 days ago`, `2
/// years, 3 months ago`), an offset from a named day (`2 weeks from
/// today`, `friday 2 weeks ago`) and an offset under a bound (`since a
/// month ago`).
pub(super) fn bare_offset(span: Span, surface: &str, m: &TimeMention<'_>, language: Language) -> Option<Offset> {
    if m.kind != TimeKind::Date
        || m.grain != TimeGrain::Day
        || !m.relative
        || m.modifier.relation != Relation::None
        || m.modifier.portion != Portion::Whole
        || m.end.is_some()
    {
        return None;
    }
    let start = m.start.filter(|s| s.rem_euclid(DAY_SECONDS) == 0)?;
    // A decomposed accent reads as its composed letter (`años`, `atrás`).
    let words: Vec<String> =
        surface.split_whitespace().map(|w| compose_es_accents(&w.to_lowercase()).into_owned()).collect();
    let (count, unit_word) = counted(&words, language)?;
    let granularity = unit(unit_word, language).filter(|g| *g != Granularity::Day)?;
    // One count of one unit, and nothing else: a second unit or a half
    // makes the offset a compound, and a day named before the count
    // (`friday 2 weeks ago`) is the day the offset lands on.
    if count.is_empty() || !count.iter().all(|w| counts(w)) {
        return None;
    }
    let day = Date::from_epoch_day(start / DAY_SECONDS)?;
    let digits = language == Language::English && count.iter().all(|w| w.bytes().all(|b| b.is_ascii_digit()));
    Some(Offset {
        span,
        period: TemporalValue::of_date(day, granularity),
        day,
        digits,
        dutch: language == Language::Dutch,
        language,
    })
}

/// Whether only words that join a day to its clock or its date stand
/// between two filters, or nothing does: the other filter then names
/// the day or the hour the offset is read with (`a month ago at 5pm`,
/// `hace 3 meses el viernes`, `hace 3 meses desde el lunes`, `the
/// morning of a month ago`). Beside a clock a comma joins too (`a month
/// ago, at 5pm`); beside a day it lists (`a month ago, friday`).
fn joined(gap: &str, comma: bool) -> bool {
    gap.split_whitespace().map(|w| if comma { w.trim_matches(',') } else { w }).filter(|w| !w.is_empty()).all(|w| {
        matches!(
            w.to_lowercase().as_str(),
            "at" | "on"
                | "of"
                | "in"
                | "from"
                | "a"
                | "las"
                | "la"
                | "el"
                | "por"
                | "de"
                | "del"
                | "en"
                | "desde"
                | "om"
                | "op"
                | "van"
                | "vanaf"
        )
    })
}

/// Gives each selected offset in `offsets` its reading: the period it
/// lands in, or the day it lands on when another time filter is joined
/// to it, which is then read with that day, or when the word before it
/// names a day (`this day a year ago`). The reading is the same
/// whether the count is written in digits or in words. `amounts` are the
/// spans that money and quantities hold, which name no clock.
pub(super) fn settle(src: &str, filters: &mut [QueryFilter], offsets: &[Offset], amounts: &[Span]) {
    if offsets.is_empty() {
        return;
    }
    // A repeated time names no day (`every day at 5pm`, `todos los días
    // a las 5`): its text is filled where a clock is looked for. So is an
    // amount, since the `3` of `rates at 3 percent` is no hour, also where
    // the grammar took its number for one (`at 5 million`).
    let no_clock = |f: &QueryFilter| match &f.kind {
        FilterKind::Temporal(t) => {
            let (from, to) = (f.span.start as usize, f.span.end as usize);
            t.kind == TimeKind::Set || repeats(&src[..from]) || is_no_hour(&src[..from], &src[from..to], &src[to..])
        }
        _ => false,
    };
    let mut once = src.to_owned();
    let mut fill = |span: Span| {
        let at = span.start as usize..span.end as usize;
        once.replace_range(at.clone(), &"_".repeat(at.len()));
    };
    // What is filled in stays a word, so that the words around it do not
    // meet (`at 100 dollars a share`, `at 5 million`).
    filters.iter().filter(|f| no_clock(f)).for_each(|f| fill(f.span));
    amounts.iter().for_each(|&amount| fill(amount));
    for i in 0..filters.len() {
        let span = filters[i].span;
        // Where two grammars read the same words (`in 1 week` is English
        // and Dutch), the grammar of the query's own language reads them.
        let read = offsets.iter().filter(|o| o.span == span);
        let Some(offset) = read.min_by_key(|o| o.language == Language::English) else { continue };
        // A day, a part of a day or a clock; a month or a year beside
        // the offset is a filter of its own (`3 months ago in 2025`).
        // A length or a frequency is never the time the offset is read
        // at (`calls over 30 minutes 3 weeks ago`, `every day 3 weeks ago`).
        let within_a_day = |f: &QueryFilter| {
            !offsets.iter().any(|o| o.span == f.span)
                && matches!(
                    &f.kind,
                    FilterKind::Temporal(t)
                        if !matches!(t.kind, TimeKind::Duration | TimeKind::Set | TimeKind::TimeZone)
                            && matches!(
                                t.grain,
                                TimeGrain::Day
                                    | TimeGrain::PartOfDay
                                    | TimeGrain::Hour
                                    | TimeGrain::Minute
                                    | TimeGrain::Second
                            )
                )
        };
        // A clock or a part of a day, which a day is read with on
        // either side of it (`at 5pm a month ago`).
        let clock = |f: &QueryFilter| {
            matches!(
                &f.kind,
                FilterKind::Temporal(t)
                    if !matches!(t.kind, TimeKind::Duration | TimeKind::Set | TimeKind::TimeZone)
                        && matches!(
                            t.grain,
                            TimeGrain::PartOfDay | TimeGrain::Hour | TimeGrain::Minute | TimeGrain::Second
                        )
            )
        };
        // A day that lies in the offset's period picks its day there
        // (`in 3 weeks on the 5th` is August 5), so the period stands. A
        // clock with no date lies in no period: its bounds count from the
        // epoch, which `56 years ago at 5pm` would hold.
        let (from, to, _) = resolve_temporal_value_range(offset.period);
        let in_the_period = |f: &QueryFilter| {
            matches!(
                &f.kind,
                FilterKind::Temporal(t)
                    if !matches!(t.kind, TimeKind::Time | TimeKind::TimeRange)
                        && from.zip(t.start_epoch_seconds).is_some_and(|(from, start)| from <= start)
                        && to.zip(t.end_epoch_seconds).is_some_and(|(to, end)| end <= to)
            )
        };
        // So it does where the day has no year written, which resolves near
        // today (`2 years ago on christmas`), unless the offset counts from
        // that day (`hace 3 meses desde el lunes`).
        let calendar_day = |f: &QueryFilter| {
            let (at, end) = (f.span.start as usize, f.span.end as usize);
            let from = |w: &str| matches!(w, "from" | "since" | "desde" | "vanaf" | "sinds");
            // `of zo` is `or so`, not the short form of Sunday.
            let so = offset.dutch
                && src[..at].to_lowercase().trim_end().ends_with(" of")
                && src[at..end].to_lowercase().starts_with("zo");
            !so && !src[..at].split_whitespace().rev().take(2).any(from)
                && !src[at..end].split_whitespace().any(from)
                && within_a_day(f)
                && matches!(&f.kind, FilterKind::Temporal(t) if is_a_calendar_day(t, &src[at..end], offset.day, offset.digits))
        };
        // A clock joined to such a day is the clock of that day, and not of
        // the day the offset lands on (`2 years ago on christmas morning`,
        // `a month ago friday at 5pm`). A comma, a list or another word
        // parts the two (`a month ago at 5pm and on christmas`). An English
        // count in digits keeps its period beside such a day and a clock
        // wherever they stand.
        let days_clock = |f: &QueryFilter| {
            clock(f)
                && (calendar_day(f)
                    || filters.iter().filter(|d| d.span != f.span && calendar_day(d)).any(|d| {
                        let (first, last) = if d.span.end <= f.span.start { (d, f) } else { (f, d) };
                        let gap = &src[first.span.end as usize..last.span.start.max(first.span.end) as usize];
                        offset.digits || joined(gap, false)
                    }))
        };
        let names_its_day = |f: &QueryFilter| in_the_period(f) || calendar_day(f) || days_clock(f);
        // Before an English count in digits a day needs its joining word
        // written; a day that only stands there (`christmas 2 years ago`)
        // is its own filter. A written count reads the day the same on
        // both sides (`antier hace un año`).
        let before = i.checked_sub(1).map(|p| &filters[p]).is_some_and(|prev| {
            let gap = &src[prev.span.end.min(span.start) as usize..span.start as usize];
            let gap = if clock(prev) { super::offset_clock_tail::after_clock(gap) } else { gap };
            prev.span.end <= span.start
                && within_a_day(prev)
                && !no_clock(prev)
                && !names_its_day(prev)
                && (clock(prev) || !gap.trim().is_empty() || !offset.digits)
                && joined(gap, clock(prev) || !offset.digits)
        });
        let after = filters.get(i + 1).is_some_and(|next| {
            span.end <= next.span.start
                && within_a_day(next)
                && !no_clock(next)
                && !names_its_day(next)
                && joined(&src[span.end as usize..next.span.start as usize], clock(next) || !offset.digits)
        });
        // A clock in the query is read on the day the offset lands on,
        // whatever words stand between them (`a las 17:00 horas hace un
        // mes`, `5pm meeting a month ago`). An English count in digits
        // needs them joined: `5pm meeting 3 weeks ago` is that week.
        // A conjunction alone lists the two (`5pm or a week ago`), and a
        // repeated time is no clock (`every day at 5pm a month ago`).
        let mut rest = once.clone();
        for f in filters.iter().filter(|f| days_clock(f)) {
            let at = f.span.start as usize..f.span.end as usize;
            rest.replace_range(at.clone(), &"_".repeat(at.len()));
        }
        let (text_before, text_after) = (&rest[..span.start as usize], &rest[span.end as usize..]);
        // What is listed on one side is no clock of the offset; a clock on
        // the other side still is (`monday and a month ago at 5pm`).
        let listed_before = i
            .checked_sub(1)
            .map(|p| filters[p].span.end)
            .is_some_and(|end| lists(&src[end.min(span.start) as usize..span.start as usize], offset.dutch))
            || ends_in_a_listed_hour(text_before, offset.dutch);
        let listed_after = filters.get(i + 1).is_some_and(|next| {
            // `of zo` is `or so`, also where the clock took `zo` in.
            let so = offset.dutch && src[next.span.start as usize..].to_lowercase().starts_with("zo ");
            !so && lists(&src[span.end as usize..next.span.start.max(span.end) as usize], offset.dutch)
        });
        let times = |after: bool, text: &str| {
            filters.iter().any(|f| (f.span.start >= span.end) == after && clock(f) && !no_clock(f) && !names_its_day(f))
                || names_clock(text)
                || names_a_time_of_day(text, offset.language)
        };
        let with_a_clock =
            !offset.digits && (!listed_before && times(false, text_before) || !listed_after && times(true, text_after));
        let FilterKind::Temporal(t) = &mut filters[i].kind else { continue };
        if !matches!(t.kind, TimeKind::Date | TimeKind::DateRange) || t.modifier.relation != Relation::None {
            continue;
        }
        // `this day a year ago`, `a year ago at this time`: the words
        // beside the offset point at one day.
        let named = named_before(&src[..span.start as usize], offset.digits, offset.dutch)
            || named_after(&src[span.end as usize..], offset.digits, offset.dutch);
        let keeps_day = named || before && !listed_before || after && !listed_after || with_a_clock;
        let value = if keeps_day { TemporalValue::Day(offset.day) } else { offset.period };
        let (start, end, grain) = resolve_temporal_value_range(value);
        (t.start_epoch_seconds, t.end_epoch_seconds, t.grain) = (start, end, grain);
        t.duration_ms = start.zip(end).map(|(s, e)| e.saturating_sub(s).saturating_mul(1_000));
        t.value_text = value.to_string();
        t.kind = if keeps_day { TimeKind::Date } else { TimeKind::DateRange };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cue_and_the_unit_frame_one_count() {
        let split = |s: &str, language| {
            let words: Vec<String> = s.split_whitespace().map(str::to_lowercase).collect();
            counted(&words, language).map(|(count, unit)| (count.join(" "), unit.to_owned()))
        };
        assert_eq!(split("a month ago", Language::English), Some(("a".into(), "month".into())));
        assert_eq!(split("In Three Weeks", Language::English), Some(("three".into(), "weeks".into())));
        assert_eq!(split("en 3 meses", Language::Spanish), Some(("3".into(), "meses".into())));
        assert_eq!(split("in 3 weken", Language::Dutch), Some(("3".into(), "weken".into())));
        assert_eq!(split("hace un AÑO", Language::Spanish), Some(("un".into(), "año".into())));
        assert_eq!(split("3 maanden geleden", Language::Dutch), Some(("3".into(), "maanden".into())));
        assert_eq!(split("3 months from now", Language::English), None);
        assert_eq!(split("hace 3 meses", Language::English), None);
        assert_eq!(unit("weeks", Language::English), Some(Granularity::Week));
        assert_eq!(unit("days", Language::English), Some(Granularity::Day));
        assert_eq!(unit("weken", Language::English), None);
    }
}
