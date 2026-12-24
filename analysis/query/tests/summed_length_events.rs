//! Two lengths of one unit under one comparison head, with an event
//! after them: `más de 2 días y 3 días después del parto` states two
//! lengths, since the event takes the last one alone. A day or a clock
//! there moves the summed length instead, as it moves one length. The
//! head itself has to be read with the lengths: a negation that does not
//! join it, or a head of another language, sums nothing.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload};

/// Each filter of `query` as `surface: comparison duration start..end`,
/// durations in hours and bounds as local times, and the free text, with
/// `/` for a line break.
fn read(language: &str, query: &str) -> String {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let mut out: Vec<String> = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            let hours = t.duration_ms.map_or(String::new(), |ms| match (ms / 3_600_000, ms / 60_000 % 60) {
                (hours, 0) => format!(" {hours}h"),
                (hours, minutes) => format!(" {hours}h{minutes}m"),
            });
            let at = |bound: Option<i64>| bound.map_or(String::new(), time);
            let bounds = if t.start_epoch_seconds.or(t.end_epoch_seconds).is_some() {
                format!(" {}..{}", at(t.start_epoch_seconds), at(t.end_epoch_seconds))
            } else {
                String::new()
            };
            format!("{}: {:?}{hours}{bounds}", filter.surface, filter.comparison)
        })
        .collect();
    out.push(plan.free_text.clone());
    out.join(" | ").replace('\n', "/")
}

/// A day of July 2026 as `17` or `17T03`, a clock of any day as `T22`,
/// and any other time as its local seconds.
fn time(local: i64) -> String {
    let july = (local - DateTime::parse("2026-07-01T00:00").unwrap().local_seconds()).div_euclid(86_400) + 1;
    match (july, local % 86_400 / 3600) {
        _ if local < 86_400 => format!("T{:02}", local / 3600),
        (1..=31, 0) => format!("{july}"),
        (1..=31, hour) => format!("{july}T{hour:02}"),
        _ => format!("{local}"),
    }
}

fn check(language: &str, want: &[(&str, &str)]) {
    let failures: Vec<String> = want
        .iter()
        .filter_map(|&(query, want)| {
            let got = read(language, query);
            (got != want).then(|| format!("{query:?}:\n   got {got}\n  want {want}"))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn an_event_takes_the_last_length_alone() {
    check(
        "en",
        &[
            ("over 2 hours and 3 hours after the operation", "over 2 hours: Gt 2h | 3 hours: Eq 3h | operation"),
            ("over 2 days and 3 days before the wedding", "over 2 days: Gt 48h | 3 days: Eq 72h | wedding"),
            ("over 2 hours and 3 hours after 3 meetings", "over 2 hours: Gt 2h | 3 hours: Eq 3h | 3 meetings"),
            ("over 2 hours and 3 hours after three meetings", "over 2 hours: Gt 2h | 3 hours: Eq 3h | three meetings"),
            ("over 2 hours and 3 hours after four meetings", "over 2 hours: Gt 2h | 3 hours: Eq 3h | four meetings"),
            ("over 2 days and 3 days before the 3 meetings", "over 2 days: Gt 48h | 3 days: Eq 72h | 3 meetings"),
            (
                "over 2 hours and 3 hours after 2 hours of surgery",
                "over 2 hours: Gt 2h | 3 hours: Eq 3h | after 2 hours: Gt 2h | surgery",
            ),
            ("over 2 days and 3 days from the signing", "over 2 days: Gt 48h | 3 days: Eq 72h | signing"),
        ],
    );
    check(
        "es",
        &[
            (
                "duró más de 2 horas y 3 horas después de la cirugía",
                "más de 2 horas: Gt 2h | 3 horas después: Range 1h 14T03..14T04 | duró cirugía",
            ),
            (
                "duró más de 2 días y 3 días después del parto",
                "más de 2 días: Gt 48h | 3 días: Eq 72h | duró después parto",
            ),
            (
                "duró mas de 2 dias y 3 dias despues del parto",
                "mas de 2 dias: Gt 48h | 3 dias: Eq 72h | duró despues parto",
            ),
            ("más de 2 semanas y 1 semana antes de la boda", "más de 2 semanas: Gt 336h | 1 semana: Eq 168h | boda"),
            ("más de 2 meses y 1 mes a partir de la firma", "más de 2 meses: Gt 1440h | 1 mes: Eq 720h | partir firma"),
            ("más de 2 días y 3 días tras el parto", "más de 2 días: Gt 48h | 3 días: Eq 72h | tras parto"),
            (
                "más de 20 minutos y 30 minutos después de la cirugía",
                "más de 20 minutos: Gt 0h20m | 30 minutos: Eq 0h30m | después cirugía",
            ),
            (
                "más de dos días y treinta y cinco días después del parto",
                "más de dos días: Gt 48h | treinta y cinco días: Eq 840h | después parto",
            ),
            (
                "más de 2 días y 3 días después de 3 reuniones",
                "más de 2 días: Gt 48h | 3 días después: Range 24h 17..18 | 3 reuniones",
            ),
            (
                "más de 2 horas y 3 horas antes de las 3 reuniones",
                "más de 2 horas: Gt 2h | 3 horas: Eq 3h | 3 reuniones",
            ),
            (
                "más de 2 días y 3 días hábiles después del parto",
                "más de 2 días: Gt 48h | 3 días hábiles: Eq 72h | después parto",
            ),
            ("entre 2 días y 3 días después del parto", "2 días: Eq 48h | 3 días: Eq 72h | después parto"),
        ],
    );
    check(
        "nl",
        &[
            ("meer dan 2 uur en 3 uur na de operatie", "meer dan 2 uur: Gt 2h | 3 uur: Range 1h T03..T04 | operatie"),
            ("meer dan 2 dagen en 3 dagen voor de operatie", "meer dan 2 dagen: Gt 48h | 3 dagen: Eq 72h | operatie"),
            (
                "meer dan 2 dagen en 3 dagen na de 3 vergaderingen",
                "meer dan 2 dagen: Gt 48h | 3 dagen: Eq 72h | 3 vergaderingen",
            ),
            (
                "meer dan 2 uur en 3 uur in de toekomst",
                "meer dan 2 uur: Gt 2h | 3 uur in de toekomst: Range 3h 14..14T03 | ",
            ),
            ("meer dan 2 dagen en 3 dagen eerder", "meer dan 2 dagen: Gt 48h | 3 dagen: Eq 72h | eerder"),
        ],
    );
}

#[test]
fn a_day_or_a_clock_moves_the_summed_length() {
    check(
        "en",
        &[
            ("over 2 hours and 3 hours after 5pm", "over 2 hours and 3 hours after 5pm: Gt T22.. | "),
            ("over 2 days and 3 days after today", "over 2 days and 3 days after today: Gte 20.. | "),
            ("over 2 days and 3 days before july 20", "over 2 days and 3 days before july 20: Lt ..15 | "),
            ("over 2 days and 3 days after Christmas", "over 2 days and 3 days after Christmas: Gte 1798675200.. | "),
            // A period moves no length and keeps its own bound.
            (
                "over 2 days and 3 days after the weekend",
                "over 2 days and 3 days: Gt 120h | after the weekend: Gte 20.. | ",
            ),
        ],
    );
    check(
        "es",
        &[
            ("más de 2 días y 3 días después de hoy", "más de 2 días y 3 días después de hoy: Gte 20.. | "),
            ("más de 2 días y 3 días después del lunes", "más de 2 días y 3 días después del lunes: Gte 26.. | "),
            ("más de 2 días y 3 días antes del lunes", "más de 2 días y 3 días antes del lunes: Lt ..15 | "),
            ("más de 2 días y 3 días a partir de hoy", "más de 2 días y 3 días a partir de hoy: Gte 20.. | "),
            ("más de 2 horas y 3 horas después de las 5", "más de 2 horas y 3 horas después de las 5: Gt T10.. | "),
            ("más de 2 horas y 3 horas antes de las 5", "más de 2 horas y 3 horas antes de las 5: Lt ..T00 | "),
            // A time that moves no length keeps its own bound, and so does
            // a day after minutes, which the query reads apart.
            (
                "más de 2 días y 3 días antes del fin de semana",
                "más de 2 días: Gt 48h | 3 días: Eq 72h | antes del fin de semana: Lt ..18 | ",
            ),
            (
                "más de 2 días y 3 días tras el lunes",
                "más de 2 días: Gt 48h | 3 días: Eq 72h | lunes: Range 24h 20..21 | tras",
            ),
            (
                "más de 20 minutos y 30 minutos antes del 20 de julio",
                "más de 20 minutos: Gt 0h20m | 30 minutos: Eq 0h30m | antes del 20 de julio: Lt ..20 | ",
            ),
        ],
    );
    check(
        "nl",
        &[
            ("meer dan 2 dagen en 3 dagen na maandag", "meer dan 2 dagen en 3 dagen na maandag: Gte 26.. | "),
            ("meer dan 2 dagen en 3 dagen na vandaag", "meer dan 2 dagen en 3 dagen na vandaag: Gte 20.. | "),
            ("meer dan 2 uur en 3 uur na 17:00", "meer dan 2 uur en 3 uur na 17:00: Gt T22.. | "),
        ],
    );
}

/// `no` on the line above a head, or set off by a spaced hyphen, negates
/// nothing, so the head it stands before licenses no sum.
#[test]
fn a_negation_apart_from_its_head_sums_nothing() {
    check(
        "en",
        &[
            ("no\nless 2 days and 3 days", "2 days: Eq 48h | 3 days: Eq 72h | no less"),
            ("no - less 2 days and 3 days", "2 days: Eq 48h | 3 days: Eq 72h | no less"),
            ("no\nmore than 2 days and 3 days", "more than 2 days: Gt 48h | 3 days: Eq 72h | no"),
            ("no-less 2 days and 3 days", "no-less 2 days and 3 days: Gte 120h | "),
            ("no more than\n2 days and 3 days", "no more than/2 days and 3 days: Lte 120h | "),
        ],
    );
}

/// Round 4: an ordinal in the name of an event (`the first dose`,
/// `de eerste dosis`) is no day of the month, so it moves no sum and
/// the pair reads as on main. An ordinal the date grammar anchors to
/// a month, a weekday or this month still moves the summed length.
#[test]
fn an_ordinal_in_an_event_name_moves_no_sum() {
    check(
        "en",
        &[
            ("over 2 hours and 3 hours after the first dose", "over 2 hours: Gt 2h | 3 hours: Eq 3h | first dose"),
            ("over 2 days and 3 days after the second dose", "over 2 days: Gt 48h | 3 days: Eq 72h | second dose"),
            (
                "over 2 weeks and 3 weeks after the first surgery",
                "over 2 weeks: Gt 336h | 3 weeks: Eq 504h | first surgery",
            ),
            ("over 2 days and 3 days before the second wave", "over 2 days: Gt 48h | 3 days: Eq 72h | second wave"),
            ("over 2 days and 3 days after the 21st birthday", "over 2 days: Gt 48h | 3 days: Eq 72h | 21st birthday"),
            ("over 2 days and 3 days after the third round", "over 2 days: Gt 48h | 3 days: Eq 72h | third round"),
            ("over 2 days and 3 days after the 1st session", "over 2 days: Gt 48h | 3 days: Eq 72h | 1st session"),
            (
                "over 2 days and 3 days after the twenty-first birthday",
                "over 2 days: Gt 48h | 3 days: Eq 72h | twenty first birthday",
            ),
            ("over 2 days and 3 days after 21st birthday", "over 2 days: Gt 48h | 3 days: Eq 72h | 21st birthday"),
            ("over 2 days and 3 days after first dose", "over 2 days: Gt 48h | 3 days: Eq 72h | first dose"),
            ("over 2 days and 3 days after the 5th meeting", "over 2 days: Gt 48h | 3 days: Eq 72h | 5th meeting"),
            ("over 2 days and 3 days after the first", "over 2 days: Gt 48h | 3 days: Eq 72h | first"),
            ("over 2 days and 3 days after the 21st", "over 2 days: Gt 48h | 3 days: Eq 72h | 21st"),
            (
                "over 2 days and 3 days after the first monday",
                "over 2 days: Gt 48h | 3 days: Eq 72h | monday: Range 24h 20..21 | first",
            ),
            // A month, a weekday or this month anchors the ordinal.
            (
                "over 2 days and 3 days after the 21st of july",
                "over 2 days and 3 days after the 21st of july: Gte 27.. | ",
            ),
            (
                "over 2 days and 3 days after the first of august",
                "over 2 days and 3 days after the first of august: Gte 1786060800.. | ",
            ),
            (
                "over 2 days and 3 days after the second of july",
                "over 2 days and 3 days after the second of july: Gte 1815004800.. | ",
            ),
            ("over 2 days and 3 days after august 1st", "over 2 days and 3 days after august 1st: Gte 1786060800.. | "),
            (
                "over 2 days and 3 days after the first monday of august",
                "over 2 days and 3 days after the first monday of august: Gte 1786233600.. | ",
            ),
            (
                "over 2 days and 3 days after monday the 21st",
                "over 2 days and 3 days after monday the 21st: Gte 27.. | ",
            ),
            (
                "over 2 days and 3 days after the 21st this month",
                "over 2 days and 3 days after the 21st this month: Gte 27.. | ",
            ),
        ],
    );
    check(
        "es",
        &[
            (
                "más de 2 días y 3 días después de la primera dosis",
                "más de 2 días: Gt 48h | 3 días: Eq 72h | después primera dosis",
            ),
            (
                "más de 2 días y 3 días después del segundo parto",
                "más de 2 días: Gt 48h | 3 días: Eq 72h | después segundo parto",
            ),
            (
                "más de 2 días y 3 días después de la segunda dosis",
                "más de 2 días: Gt 48h | 3 días: Eq 72h | después segunda dosis",
            ),
            ("más de 2 días y 3 días después del primero", "más de 2 días: Gt 48h | 3 días: Eq 72h | después primero"),
            (
                "más de 2 días y 3 días después del primer lunes",
                "más de 2 días: Gt 48h | 3 días: Eq 72h | lunes: Range 24h 20..21 | después primer",
            ),
            (
                "más de 2 días y 3 días después del 1 de mayo",
                "más de 2 días y 3 días después del 1 de mayo: Gte 1809648000.. | ",
            ),
            (
                "más de 2 días y 3 días después del 21 de julio",
                "más de 2 días y 3 días después del 21 de julio: Gte 27.. | ",
            ),
        ],
    );
    check(
        "nl",
        &[
            (
                "meer dan 2 dagen en 3 dagen na de eerste dosis",
                "meer dan 2 dagen: Gt 48h | 3 dagen: Eq 72h | eerste dosis",
            ),
            (
                "meer dan 2 dagen en 3 dagen na de tweede operatie",
                "meer dan 2 dagen: Gt 48h | 3 dagen: Eq 72h | tweede operatie",
            ),
            (
                "meer dan 2 dagen en 3 dagen na de derde ronde",
                "meer dan 2 dagen: Gt 48h | 3 dagen: Eq 72h | derde ronde",
            ),
            (
                "meer dan 2 dagen en 3 dagen na de 21e verjaardag",
                "meer dan 2 dagen: Gt 48h | 3 dagen: Eq 72h | 21e verjaardag",
            ),
            ("meer dan 2 dagen en 3 dagen na de eerste", "meer dan 2 dagen: Gt 48h | 3 dagen: Eq 72h | eerste"),
            ("meer dan 2 dagen en 3 dagen na de 21e", "meer dan 2 dagen: Gt 48h | 3 dagen: Eq 72h | 21e"),
            ("meer dan 2 dagen en 3 dagen na 21e juli", "meer dan 2 dagen en 3 dagen na 21e juli: Gte 27.. | "),
            ("meer dan 2 dagen en 3 dagen na 21 juli", "meer dan 2 dagen en 3 dagen na 21 juli: Gte 27.. | "),
        ],
    );
}
