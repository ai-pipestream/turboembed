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

/// The period a bare counted offset lands in, when `m` is one: a day
/// the grammar moved from the reference by a count of weeks, months,
/// quarters or years, with no day named and no bound on it. A count of
/// days lands on its day, and so does a compound count (`3 months and 2
/// days ago`), an offset from a named day (`2 weeks from today`) and an
/// offset under a bound (`since a month ago`). `before` is the text
/// before the mention: a `from` there bounds it (`from a month ago`).
pub(super) fn landing_period(
    surface: &str,
    before: &str,
    m: &TimeMention<'_>,
    language: Language,
) -> Option<TemporalValue> {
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
    if before.split_whitespace().next_back().is_some_and(|w| w.eq_ignore_ascii_case("from")) {
        return None;
    }
    // A decomposed accent reads as its composed letter (`años`, `atrás`).
    let words: Vec<String> =
        surface.split_whitespace().map(|w| compose_es_accents(&w.to_lowercase()).into_owned()).collect();
    let (count, unit_word) = counted(&words, language)?;
    let granularity = unit(unit_word, language).filter(|g| *g != Granularity::Day)?;
    // One count of one unit: a second unit makes the offset a compound,
    // and so does a half, and both land on their day.
    let half = |w: &str| matches!(w, "half" | "medio" | "media" | "halve");
    if count.is_empty() || count.iter().any(|w| unit(w, language).is_some() || half(w)) {
        return None;
    }
    Some(TemporalValue::of_date(Date::from_epoch_day(start / DAY_SECONDS)?, granularity))
}

/// Whether only words that join a day to its clock or its date stand
/// between two filters, or nothing does: the other filter then names
/// the day or the hour the offset is read with (`a month ago at 5pm`,
/// `hace 3 meses el viernes`, `hace 3 meses desde el lunes`, `the
/// morning of a month ago`).
fn joined(gap: &str) -> bool {
    gap.split_whitespace().all(|w| {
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

/// Turns each selected offset in `offsets` into the period it lands in.
/// An offset another time filter is joined to keeps its day: that
/// filter and the day are read together.
pub(super) fn widen(src: &str, filters: &mut [QueryFilter], offsets: &[(Span, TemporalValue)]) {
    for i in 0..filters.len() {
        let span = filters[i].span;
        let Some(&(_, period)) = offsets.iter().find(|(s, _)| *s == span) else { continue };
        let before = i.checked_sub(1).is_some_and(|p| {
            let end = filters[p].span.end;
            end <= span.start && joined(&src[end as usize..span.start as usize])
        });
        let after = filters.get(i + 1).is_some_and(|next| {
            span.end <= next.span.start && joined(&src[span.end as usize..next.span.start as usize])
        });
        let FilterKind::Temporal(t) = &mut filters[i].kind else { continue };
        if before || after || t.kind != TimeKind::Date {
            continue;
        }
        let (start, end, grain) = resolve_temporal_value_range(period);
        (t.start_epoch_seconds, t.end_epoch_seconds, t.grain) = (start, end, grain);
        t.duration_ms = start.zip(end).map(|(s, e)| e.saturating_sub(s).saturating_mul(1_000));
        (t.value_text, t.kind) = (period.to_string(), TimeKind::DateRange);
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
