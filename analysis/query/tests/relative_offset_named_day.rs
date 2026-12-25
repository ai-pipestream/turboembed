//! A day of the calendar with no year written (`on christmas`, `on the
//! 5th`, `el 4 de julio`, `op maandag`) is one of the days in the period
//! an offset lands in, so the offset keeps that period: `2 years ago on
//! christmas` is 2024. The count may be in digits or in words, and the
//! day may stand on either side. Read on Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryProfileBuilder, StructuredFilterPayload, TimeGrain};

/// The bounds and the grain of the filter with this surface.
fn offset(language: &str, query: &str, surface: &str) -> Option<(Option<i64>, Option<i64>, TimeGrain)> {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language(language)
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    plan.filters.iter().find_map(|f| match &f.payload {
        StructuredFilterPayload::Temporal(t) if f.surface == surface => {
            Some((t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
        }
        _ => None,
    })
}

fn day(text: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{text}T00:00")).unwrap().local_seconds())
}

#[rustfmt::skip]
const ENGLISH: &[&str] = &[
    "on christmas", "at christmas", "on christmas day", "on christmas eve", "on new year's day", "on new year's eve",
    "on halloween", "on valentine's day", "on thanksgiving", "on the 4th of july", "on july 4", "on july 4th",
    "on 4 july", "on 7/4", "on the 4th", "on the 5th",
];

#[rustfmt::skip]
const SPANISH: &[&str] = &[
    "en navidad", "el día de navidad", "en nochebuena", "en nochevieja", "el 4 de julio", "el 5 de julio", "el día 5",
    "el lunes", "el viernes", "un lunes",
];

#[rustfmt::skip]
const DUTCH: &[&str] = &[
    "met kerst", "op kerstavond", "op koningsdag", "op 4 juli", "op 5 juli", "op de 4e", "op maandag", "op vrijdag",
    "op een maandag",
];

#[test]
fn a_day_without_its_year_leaves_the_period() {
    use TimeGrain::{Month, Year};
    let year = ("2024-01-01", "2025-01-01", Year);
    let month = ("2026-04-01", "2026-05-01", Month);
    for (language, days, offsets) in [
        (
            "en",
            ENGLISH,
            [("2 years ago", year), ("two years ago", year), ("3 months ago", month), ("three months ago", month)],
        ),
        (
            "es",
            SPANISH,
            [("hace 2 años", year), ("hace dos años", year), ("hace 3 meses", month), ("hace tres meses", month)],
        ),
        (
            "nl",
            DUTCH,
            [
                ("2 jaar geleden", year),
                ("twee jaar geleden", year),
                ("3 maanden geleden", month),
                ("drie maanden geleden", month),
            ],
        ),
    ] {
        for named in days {
            for (surface, (start, end, grain)) in offsets {
                for query in
                    [format!("{surface} {named}"), format!("{named} {surface}"), format!("foto {surface} {named}")]
                {
                    let read = offset(language, &query, surface);
                    assert_eq!(read, Some((day(start), day(end), grain)), "{language} {query}");
                }
            }
        }
    }
}

#[test]
fn the_period_stands_with_a_clock_on_the_named_day() {
    use TimeGrain::{Month, Week, Year};
    for (language, query, surface, start, end, grain) in [
        ("en", "2 years ago on christmas morning", "2 years ago", "2024-01-01", "2025-01-01", Year),
        ("en", "on christmas morning 2 years ago", "2 years ago", "2024-01-01", "2025-01-01", Year),
        ("en", "the 5th at 9am 3 months ago", "3 months ago", "2026-04-01", "2026-05-01", Month),
        ("en", "3 months ago on the 5th at 9am", "3 months ago", "2026-04-01", "2026-05-01", Month),
        ("en", "in 3 months on the 5th", "in 3 months", "2026-10-01", "2026-11-01", Month),
        ("en", "in 2 years on christmas", "in 2 years", "2028-01-01", "2029-01-01", Year),
        ("en", "2 weeks ago on the 1st", "2 weeks ago", "2026-06-29", "2026-07-06", Week),
        ("en", "2 weeks ago on a monday", "2 weeks ago", "2026-06-29", "2026-07-06", Week),
        ("en", "2 years ago on a monday", "2 years ago", "2024-01-01", "2025-01-01", Year),
        ("en", "in 3 weeks on the 20th", "in 3 weeks", "2026-08-03", "2026-08-10", Week),
        ("en", "in 1 week on the 5th", "in 1 week", "2026-07-20", "2026-07-27", Week),
        ("en", "in 2 weeks on august 3", "in 2 weeks", "2026-07-27", "2026-08-03", Week),
        ("en", "in 1 month on september 1", "in 1 month", "2026-08-01", "2026-09-01", Month),
        ("en", "a month ago friday at 5pm", "a month ago", "2026-06-01", "2026-07-01", Month),
        ("en", "a month ago and on friday at 5pm", "a month ago", "2026-06-01", "2026-07-01", Month),
        ("en", "friday at 5pm a month ago", "a month ago", "2026-06-01", "2026-07-01", Month),
        ("en", "three months ago on the 5th at 9am", "three months ago", "2026-04-01", "2026-05-01", Month),
        ("en", "a year ago on christmas morning", "a year ago", "2025-01-01", "2026-01-01", Year),
        ("es", "hace un mes el día 5 a las 9", "hace un mes", "2026-06-01", "2026-07-01", Month),
        ("es", "hace 3 semanas el viernes", "hace 3 semanas", "2026-06-22", "2026-06-29", Week),
        ("es", "el lunes por la mañana hace un mes", "hace un mes", "2026-06-01", "2026-07-01", Month),
        ("nl", "over 3 weken op vrijdag", "over 3 weken", "2026-08-03", "2026-08-10", Week),
        ("nl", "2 weken geleden op maandag", "2 weken geleden", "2026-06-29", "2026-07-06", Week),
        ("nl", "een jaar geleden op zo", "een jaar geleden", "2025-01-01", "2026-01-01", Year),
        ("nl", "4 juli om 5 uur een jaar geleden", "een jaar geleden", "2025-01-01", "2026-01-01", Year),
    ] {
        assert_eq!(offset(language, query, surface), Some((day(start), day(end), grain)), "{language} {query}");
    }
}

#[test]
fn a_day_told_from_today_or_landed_on_keeps_the_day() {
    for (language, query, surface, lands) in [
        ("en", "2 years ago yesterday", "2 years ago", "2024-07-14"),
        ("en", "2 years ago this morning", "2 years ago", "2024-07-14"),
        ("en", "a year ago tonight", "a year ago", "2025-07-14"),
        ("en", "3 weeks ago on june 23", "3 weeks ago", "2026-06-23"),
        ("en", "3 months ago on the 14th", "3 months ago", "2026-04-14"),
        ("es", "hace 3 meses desde el lunes", "hace 3 meses", "2026-04-14"),
        ("nl", "een maand geleden of zo 17:00", "een maand geleden", "2026-06-14"),
        ("en", "a year ago at 5pm, christmas photos", "a year ago", "2025-07-14"),
        ("en", "christmas photos, a year ago at 5pm", "a year ago", "2025-07-14"),
        ("en", "meeting a year ago at 5pm about the july 4 launch", "a year ago", "2025-07-14"),
        ("en", "monday and a month ago at 5pm", "a month ago", "2026-06-14"),
        ("en", "a year ago at sunset, christmas", "a year ago", "2025-07-14"),
        ("es", "fotos de navidad hace un año a las 5", "hace un año", "2025-07-14"),
        ("es", "hace un año a las 5, factura del día 5", "hace un año", "2025-07-14"),
        ("es", "hace 3 meses al amanecer, el lunes", "hace 3 meses", "2026-04-14"),
        ("nl", "een jaar geleden om 5 uur, factuur van 5 juli", "een jaar geleden", "2025-07-14"),
        ("en", "today, a year ago", "a year ago", "2025-07-14"),
        ("en", "yesterday, a year ago", "a year ago", "2025-07-14"),
        ("es", "hoy, hace un año", "hace un año", "2025-07-14"),
        ("es", "hoy mismo hace un año", "hace un año", "2025-07-14"),
        ("es", "ayer mismo hace 3 meses", "hace 3 meses", "2026-04-14"),
        ("nl", "vandaag nog een jaar geleden", "een jaar geleden", "2025-07-14"),
        ("en", "a month ago at 5pm and on christmas", "a month ago", "2026-06-14"),
        ("en", "christmas party photos a month ago at 5pm", "a month ago", "2026-06-14"),
        ("es", "el lunes y hace un mes a las 5", "hace un mes", "2026-06-14"),
        ("nl", "op maandag en een maand geleden om 17:00", "een maand geleden", "2026-06-14"),
        ("en", "a year ago the day before", "a year ago", "2025-07-14"),
        ("en", "a week ago tuesday", "a week ago", "2026-07-07"),
        ("en", "a month ago sunday", "a month ago", "2026-06-14"),
        ("en", "a month ago sunday at 5pm", "a month ago", "2026-06-14"),
        ("en", "a year ago from monday", "a year ago", "2025-07-14"),
        ("en", "a year ago since monday", "a year ago", "2025-07-14"),
        ("es", "hace un año antier", "hace un año", "2025-07-14"),
        ("es", "antier hace un año", "hace un año", "2025-07-14"),
        ("es", "hace una semana el día anterior", "hace una semana", "2026-07-07"),
        ("es", "hace una semana el martes", "hace una semana", "2026-07-07"),
        ("es", "el martes hace una semana", "hace una semana", "2026-07-07"),
        ("es", "hace un mes el domingo", "hace un mes", "2026-06-14"),
        ("es", "hace un año el lunes", "hace un año", "2025-07-14"),
        ("nl", "een jaar geleden de dag ervoor", "een jaar geleden", "2025-07-14"),
        ("nl", "over een week op dinsdag", "over een week", "2026-07-21"),
        ("nl", "drie weken geleden op dinsdag", "drie weken geleden", "2026-06-23"),
        // `in 1 week` is English too; in a Dutch query it is a Dutch count.
        ("nl", "in 1 week vandaag", "in 1 week", "2026-07-21"),
        ("nl", "in 1 week op dinsdag", "in 1 week", "2026-07-21"),
        ("nl", "dinsdag in 1 week", "in 1 week", "2026-07-21"),
        ("nl", "in 1 week bij zonsondergang", "in 1 week", "2026-07-21"),
        ("nl", "in 1 week om 17:00 en met kerst", "in 1 week", "2026-07-21"),
        ("es", "hace un año ayer", "hace un año", "2025-07-14"),
        ("es", "hace 3 meses el 14 de abril", "hace 3 meses", "2026-04-14"),
        ("nl", "een jaar geleden gisteren", "een jaar geleden", "2025-07-14"),
        ("nl", "3 maanden geleden op 14 april", "3 maanden geleden", "2026-04-14"),
    ] {
        let read = (day(lands), day(lands).map(|s| s + 86_400), TimeGrain::Day);
        assert_eq!(offset(language, query, surface), Some(read), "{language} {query}");
    }
}

/// The offset keeps its period and the day stays a filter of its own,
/// through the one-pass analyzer and, in English, the query profile.
#[test]
fn the_named_day_stays_beside_the_period() {
    use TimeGrain::{Month, Week};
    for (language, query, surface, start, end, grain, other) in [
        ("en", "in 3 weeks on the 20th", "in 3 weeks", "2026-08-03", "2026-08-10", Week, "the 20th"),
        ("en", "in 1 week on the 5th", "in 1 week", "2026-07-20", "2026-07-27", Week, "the 5th"),
        ("en", "in 2 weeks on august 3", "in 2 weeks", "2026-07-27", "2026-08-03", Week, "august 3"),
        ("en", "in 1 month on september 1", "in 1 month", "2026-08-01", "2026-09-01", Month, "september 1"),
        ("es", "hace 3 meses el viernes", "hace 3 meses", "2026-04-01", "2026-05-01", Month, "viernes"),
        ("es", "hace 3 semanas el viernes", "hace 3 semanas", "2026-06-22", "2026-06-29", Week, "viernes"),
        ("nl", "over 3 weken op vrijdag", "over 3 weken", "2026-08-03", "2026-08-10", Week, "vrijdag"),
    ] {
        let reference = Date::new(2026, 7, 14).unwrap();
        let one_pass = OnePassQueryAnalyzer::builder()
            .with_reference_date(reference)
            .with_default_language(language)
            .build()
            .unwrap()
            .analyze(query)
            .unwrap();
        let mut readings: Vec<Vec<_>> = vec![
            one_pass
                .filters
                .iter()
                .filter_map(|f| match &f.payload {
                    StructuredFilterPayload::Temporal(t) => {
                        Some((f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
                    }
                    _ => None,
                })
                .collect(),
        ];
        if language == "en" {
            let profile = QueryProfileBuilder::new().with_reference_date(reference).build().unwrap();
            let analysis = profile.analyze(query).unwrap();
            readings.push(
                analysis
                    .temporal_filters()
                    .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
                    .collect(),
            );
        }
        for rows in readings {
            let [first, second] = rows.as_slice() else { panic!("{language} {query}: {rows:?}") };
            assert_eq!(
                (first.0.as_str(), first.1, first.2, first.3),
                (surface, day(start), day(end), grain),
                "{query}"
            );
            assert!(second.0.ends_with(other) && second.3 == TimeGrain::Day, "{language} {query}: {second:?}");
        }
    }
}
