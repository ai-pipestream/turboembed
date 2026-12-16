//! Day-to-day ranges (`monday to friday`, `july 1 to july 10`) include their
//! named last day in the half-open query filter (`[start, next_midnight)`),
//! while ranges that are already exclusive (`the first 10 days of 2026`,
//! `next 3 days`, `from january 1 to the end of march`) stay unchanged.

use turbo_analysis_layers::DAY_SECONDS;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const DAY_MS: i64 = DAY_SECONDS * 1_000;

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn range_row(query: &str) -> (String, QueryComparisonOp, Option<i64>, Option<i64>, Option<i64>) {
    let plan = analyzer().analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms)
}

#[test]
fn day_to_day_ranges_include_their_last_day() {
    for (query, want_surface, start, end, days) in [
        ("monday to friday", "monday to friday", "2026-07-13T00:00", "2026-07-18T00:00", 5),
        ("from monday to friday", "from monday to friday", "2026-07-13T00:00", "2026-07-18T00:00", 5),
        ("between monday and friday", "between monday and friday", "2026-07-13T00:00", "2026-07-18T00:00", 5),
        ("july 1 to july 10", "july 1 to july 10", "2026-07-01T00:00", "2026-07-11T00:00", 10),
        ("2026-07-01 to 2026-07-10", "2026-07-01 to 2026-07-10", "2026-07-01T00:00", "2026-07-11T00:00", 10),
        ("del lunes al viernes", "del lunes al viernes", "2026-07-13T00:00", "2026-07-18T00:00", 5),
    ] {
        assert_eq!(
            range_row(query),
            (
                want_surface.to_owned(),
                QueryComparisonOp::Range,
                Some(local(start)),
                Some(local(end)),
                Some(days * DAY_MS)
            ),
            "{query}"
        );
    }
}

#[test]
fn yearless_day_ranges_stay_in_the_reference_year() {
    // Against the 2026-07-14 reference, a yearless range that is past,
    // straddling or future in 2026 resolves in 2026.
    for (query, start, end, days) in [
        ("july 1 to july 10", "2026-07-01T00:00", "2026-07-11T00:00", 10),
        ("july 10 to july 20", "2026-07-10T00:00", "2026-07-21T00:00", 11),
        ("july 20 to july 25", "2026-07-20T00:00", "2026-07-26T00:00", 6),
        ("december 20 to january 5", "2026-12-20T00:00", "2027-01-06T00:00", 17),
    ] {
        assert_eq!(
            range_row(query),
            (query.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)), Some(days * DAY_MS)),
            "{query}"
        );
    }
}

#[test]
fn exclusive_day_ranges_keep_their_existing_end() {
    for (query, start, end, days) in [
        ("the first 10 days of 2026", "2026-01-01T00:00", "2026-01-11T00:00", 10),
        ("next 3 days", "2026-07-15T00:00", "2026-07-18T00:00", 3),
        ("for 3 days from monday", "2026-07-20T00:00", "2026-07-23T00:00", 3),
        ("from january 1 2026 to the end of march 2026", "2026-01-01T00:00", "2026-04-01T00:00", 90),
    ] {
        assert_eq!(
            range_row(query),
            (query.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)), Some(days * DAY_MS)),
            "{query}"
        );
    }
}

#[test]
fn range_ends_follow_the_parsed_endpoint() {
    for (query, surface, start, end, days) in [
        ("November 18-19 2026", "November 18-19 2026", "2026-11-18T00:00", "2026-11-20T00:00", 2),
        ("monday-friday", "monday-friday", "2026-07-13T00:00", "2026-07-18T00:00", 5),
        ("from 4-23 in next month", "from 4-23 in next month", "2026-08-04T00:00", "2026-08-24T00:00", 20),
        ("de lunes a mar", "de lunes a mar", "2026-07-13T00:00", "2026-07-15T00:00", 2),
        ("from july 1 to late july", "from july 1 to late july", "2026-07-01T00:00", "2026-08-01T00:00", 31),
        ("from july 1 to next week", "from july 1 to next week", "2026-07-01T00:00", "2026-07-27T00:00", 26),
        ("july 1 through july 1", "july 1 through july 1", "2026-07-01T00:00", "2026-07-02T00:00", 1),
    ] {
        assert_eq!(
            range_row(query),
            (surface.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)), Some(days * DAY_MS)),
            "{query}"
        );
    }
}

#[test]
fn named_calendar_periods_include_the_whole_last_period() {
    for (query, start, end, days) in [
        ("from may to july", "2026-05-01T00:00", "2026-08-01T00:00", 92),
        ("de mayo a julio", "2026-05-01T00:00", "2026-08-01T00:00", 92),
        ("from july to august", "2026-07-01T00:00", "2026-09-01T00:00", 62),
        ("from january to march 2026", "2026-01-01T00:00", "2026-04-01T00:00", 90),
        ("from july to july", "2026-07-01T00:00", "2026-08-01T00:00", 31),
        ("from december to january", "2026-12-01T00:00", "2027-02-01T00:00", 62),
        ("from 2020 to 2022", "2020-01-01T00:00", "2023-01-01T00:00", 1096),
        ("between 2026 and 2027", "2026-01-01T00:00", "2028-01-01T00:00", 730),
        ("from week 3 to week 5", "2026-01-12T00:00", "2026-02-02T00:00", 21),
        ("from may to the start of july", "2026-05-01T00:00", "2026-07-01T00:00", 61),
        ("from may to the end of july", "2026-05-01T00:00", "2026-08-01T00:00", 92),
    ] {
        assert_eq!(
            range_row(query),
            (query.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)), Some(days * DAY_MS)),
            "{query}"
        );
    }
}

/// Checks each `(query, surface, free text, start, end)` row as one
/// range filter in the English, Spanish and Dutch profiles.
fn assert_spanish_ranges(rows: &[(&str, &str, &str, &str, &str)]) {
    for language in ["en", "es", "nl"] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for &(query, surface, free, start, end) in rows {
            let plan = analyzer.analyze(query).unwrap();
            let [filter] = plan.filters.as_slice() else { panic!("{language} {query}: {:?}", plan.filters) };
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            assert_eq!(
                (filter.surface.as_str(), &query[filter.span.range()], filter.comparison, plan.free_text.as_str()),
                (surface, surface, QueryComparisonOp::Range, free),
                "{language} {query}"
            );
            assert_eq!(
                (t.start_epoch_seconds, t.end_epoch_seconds),
                (Some(local(start)), Some(local(end))),
                "{language} {query}"
            );
        }
    }
}

/// A Spanish day range opened by `de` or `del` keeps its opener in the
/// filter in every profile, so neither word reaches the free text.
#[test]
fn spanish_range_openers_stay_in_the_filter() {
    assert_spanish_ranges(&[
        ("del lunes al viernes", "del lunes al viernes", "", "2026-07-13T00:00", "2026-07-18T00:00"),
        ("de lunes a viernes", "de lunes a viernes", "", "2026-07-13T00:00", "2026-07-18T00:00"),
        ("del lunes hasta el viernes", "del lunes hasta el viernes", "", "2026-07-13T00:00", "2026-07-18T00:00"),
        ("DEL LUNES AL VIERNES", "DEL LUNES AL VIERNES", "", "2026-07-13T00:00", "2026-07-18T00:00"),
        ("del 1 al 3 de julio", "del 1 al 3 de julio", "", "2026-07-01T00:00", "2026-07-04T00:00"),
        ("del primero al 3 de julio", "del primero al 3 de julio", "", "2026-07-01T00:00", "2026-07-04T00:00"),
        ("de 1 a 3 de julio", "de 1 a 3 de julio", "", "2026-07-01T00:00", "2026-07-04T00:00"),
        ("del uno al tres de julio", "del uno al tres de julio", "", "2026-07-01T00:00", "2026-07-04T00:00"),
        ("Del 10 Al 15 De Agosto", "Del 10 Al 15 De Agosto", "", "2026-08-10T00:00", "2026-08-16T00:00"),
        ("reunión del 1 al 3 de julio", "del 1 al 3 de julio", "reunión", "2026-07-01T00:00", "2026-07-04T00:00"),
    ]);
}

/// Day 31 spelled out is three words, so its range reaches past the
/// window's usual four tokens: the first day and the opener stay in the
/// filter, as they do for `31`.
#[test]
fn a_spelled_day_31_keeps_its_range_and_opener() {
    let whole = |query: &'static str, start: &'static str, end: &'static str| (query, query, "", start, end);
    assert_spanish_ranges(&[
        whole("del uno al treinta y uno de julio", "2026-07-01T00:00", "2026-08-01T00:00"),
        whole("del 1 al treinta y uno de julio", "2026-07-01T00:00", "2026-08-01T00:00"),
        whole("de 1 a treinta y uno de julio", "2026-07-01T00:00", "2026-08-01T00:00"),
        whole("de uno a treinta y uno de julio", "2026-07-01T00:00", "2026-08-01T00:00"),
        whole("entre uno y treinta y uno de julio", "2026-07-01T00:00", "2026-08-01T00:00"),
        whole("entre 1 y treinta y uno de julio", "2026-07-01T00:00", "2026-08-01T00:00"),
        whole("del treinta al treinta y uno de julio", "2026-07-30T00:00", "2026-08-01T00:00"),
        whole("DEL UNO AL TREINTA Y UNO DE JULIO", "2026-07-01T00:00", "2026-08-01T00:00"),
        whole("uno al treinta y uno de julio", "2026-07-01T00:00", "2026-08-01T00:00"),
        whole("5 a treinta y uno de julio", "2026-07-05T00:00", "2026-08-01T00:00"),
        whole("del uno al treinta y uno de julio de 2025", "2025-07-01T00:00", "2025-08-01T00:00"),
        whole("del treinta y uno de julio al dos de agosto", "2026-07-31T00:00", "2026-08-03T00:00"),
        whole("del treinta y uno al treinta y uno de julio", "2026-07-31T00:00", "2026-08-01T00:00"),
        whole("de treinta y uno a treinta y uno de julio", "2026-07-31T00:00", "2026-08-01T00:00"),
        whole("del treinta y uno de mayo al treinta y uno de julio", "2026-05-31T00:00", "2026-08-01T00:00"),
        whole("de treinta y uno de julio a dos de agosto", "2026-07-31T00:00", "2026-08-03T00:00"),
        whole("del treinta y uno de diciembre al dos de enero", "2026-12-31T00:00", "2027-01-03T00:00"),
        whole("del treinta y uno de julio de 2025 al dos de agosto de 2025", "2025-07-31T00:00", "2025-08-03T00:00"),
        (
            "ventas del uno al treinta y uno de julio",
            "del uno al treinta y uno de julio",
            "ventas",
            "2026-07-01T00:00",
            "2026-08-01T00:00",
        ),
    ]);
}

/// A slash (`15/06`) or ISO (`2026-06-15`) date as a range's first day is
/// one day for the window reach: the range keeps its first day and its
/// opener in the filter instead of starting on the date's last figure.
#[test]
fn slash_or_iso_first_day_keeps_its_range_and_opener() {
    let whole = |query: &'static str, start: &'static str, end: &'static str| (query, query, "", start, end);
    assert_spanish_ranges(&[
        whole("del 15/06 al 31 de julio", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("del 15/06 al treinta y uno de julio", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("del 15/06 al 3 de julio", "2026-06-15T00:00", "2026-07-04T00:00"),
        whole("del 2026-06-15 al 31 de julio", "2026-06-15T00:00", "2026-08-01T00:00"),
    ]);
}

/// The longer reach for a spelled day 31 takes only a range's own words:
/// a lone day keeps its one-day reading, and an amount of money or a
/// word inside a web address stays out of the window.
#[test]
fn a_spelled_day_31_takes_no_other_words() {
    for (query, surfaces, free) in [
        ("informe del treinta y uno de julio", &["treinta y uno de julio"][..], "informe del"),
        ("el cinco y treinta y uno de julio", &["treinta y uno de julio"], "el cinco y"),
        ("precio entre cien y treinta y uno de julio", &["treinta y uno de julio"], "precio entre cien y"),
        ("pagos al treinta y uno de julio", &["treinta y uno de julio"], "pagos al"),
        ("$5 a treinta y uno de julio", &["$5", "treinta y uno de julio"], ""),
        (
            "www.sitio.com/del uno al treinta y uno de julio",
            &["www.sitio.com/del", "uno al treinta y uno de julio"],
            "",
        ),
        (
            "www.sitio.com/del treinta y uno de julio al dos de agosto",
            &["www.sitio.com/del", "treinta y uno de julio al dos de agosto"],
            "",
        ),
        ("www.sitio.com/uno al treinta y uno de julio", &["www.sitio.com/uno", "treinta y uno de julio"], "al"),
        (
            "www.sitio.com/entre uno y treinta y uno de julio",
            &["www.sitio.com/entre", "treinta y uno de julio"],
            "uno y",
        ),
    ] {
        let plan = analyzer().analyze(query).unwrap();
        let got: Vec<&str> = plan.filters.iter().map(|f| f.surface.as_str()).collect();
        assert_eq!((got.as_slice(), plan.free_text.as_str()), (surfaces, free), "{query}");
    }
}
