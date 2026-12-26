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

/// A first day in figures keeps the range and its opener in the filter:
/// the window reads a slash, dash, dotted or ISO date as one day.
#[test]
fn first_days_in_figures_keep_the_range_and_its_opener() {
    let whole = |query: &'static str, start: &'static str, end: &'static str| (query, query, "", start, end);
    assert_spanish_ranges(&[
        whole("del 15/06 al 31 de julio", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("del 15-06 al 31 de julio", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("del 15-6 al 31 de julio", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("del 15.06 al 31 de julio", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("del 15/6/26 al 31 de julio", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("del 15/6/26 al 3 de julio", "2026-06-15T00:00", "2026-07-04T00:00"),
        whole("del 06/15 al 31 de julio", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("del 06-15 al 31 de julio", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("del 3/4 al 5 de mayo", "2026-04-03T00:00", "2026-05-06T00:00"),
        whole("del 2026/06/12 al 31 de julio", "2026-06-12T00:00", "2026-08-01T00:00"),
        whole("15/06 al 31 de julio", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("16/9 al 31 de julio", "2025-09-16T00:00", "2026-08-01T00:00"),
    ]);
}

/// A last day in figures joins the range instead of reading on its own,
/// day first, and a bare day beside a full date takes its month.
#[test]
fn last_days_in_figures_join_the_range() {
    let whole = |query: &'static str, start: &'static str, end: &'static str| (query, query, "", start, end);
    assert_spanish_ranges(&[
        whole("del 15/06 al 20/07", "2026-06-15T00:00", "2026-07-21T00:00"),
        whole("del 1/6 al 3/6", "2026-06-01T00:00", "2026-06-04T00:00"),
        whole("del 5 al 15/06", "2026-06-05T00:00", "2026-06-16T00:00"),
        whole("del 15/06 al 31", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("del 15 de junio al 31", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("del 15/06 al 20º", "2026-06-15T00:00", "2026-06-21T00:00"),
        whole("entre el 15/06 y el 31 de julio", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("de 15/06 a 31/07", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("de 5 a 15/06", "2026-06-05T00:00", "2026-06-16T00:00"),
        whole("desde 15/06 hasta 31", "2026-06-15T00:00", "2026-08-01T00:00"),
        whole("5 al 15/06", "2026-06-05T00:00", "2026-06-16T00:00"),
        whole("15/06 al 31", "2026-06-15T00:00", "2026-08-01T00:00"),
    ]);
}

/// A yearless last day ends in the first day's year when that runs the
/// range forward; a backward end rolls to the next year, as before.
#[test]
fn a_dated_first_day_keeps_the_end_in_its_year() {
    let whole = |query: &'static str, start: &'static str, end: &'static str| (query, query, "", start, end);
    assert_spanish_ranges(&[
        whole("del 2026-06-15 al 3 de julio", "2026-06-15T00:00", "2026-07-04T00:00"),
        whole("del 15 de junio de 2026 al 3 de julio", "2026-06-15T00:00", "2026-07-04T00:00"),
        whole("del 2026-06-15 al 3 de enero", "2026-06-15T00:00", "2027-01-04T00:00"),
        whole("del 15 de junio de 2026 al 3 de enero", "2026-06-15T00:00", "2027-01-04T00:00"),
    ]);
    assert_eq!(
        range_row("from June 15 2026 to July 3"),
        (
            "from June 15 2026 to July 3".to_owned(),
            QueryComparisonOp::Range,
            Some(local("2026-06-15T00:00")),
            Some(local("2026-07-04T00:00")),
            Some(19 * DAY_MS)
        ),
    );
}

type SpanishRow = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn spanish_filters(query: &str) -> (Vec<SpanishRow>, String) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

fn spanish_day(surface: &str, date: &str) -> SpanishRow {
    let start = local(&format!("{date}T00:00"));
    (surface.to_owned(), QueryComparisonOp::Range, Some(start), Some(start + DAY_SECONDS))
}

fn spanish_range(surface: &str, start: &str, end: &str) -> SpanishRow {
    (surface.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)))
}

/// Figures after a word that names no date read as days, not as a
/// range: a ratio, a size or a count before them refuses the range,
/// while a dash still joins and a bare day reads as ever.
#[test]
fn figures_after_a_non_date_word_read_no_range() {
    for (query, filters, free) in [
        (
            "ratio 16/9 al 31 de julio",
            vec![spanish_day("16/9", "2026-09-16"), spanish_day("31 de julio", "2026-07-31")],
            "ratio",
        ),
        (
            "talla 10/12 al 31 de julio",
            vec![spanish_day("10/12", "2026-10-12"), spanish_day("31 de julio", "2026-07-31")],
            "talla",
        ),
        (
            "ventas 15/06 al 31 de julio",
            vec![spanish_day("15/06", "2027-06-15"), spanish_day("31 de julio", "2026-07-31")],
            "ventas",
        ),
        ("ratio 15.06 al 31 de julio", vec![spanish_day("31 de julio", "2026-07-31")], "ratio 15.06"),
        ("ratio 16/9 al 31", vec![spanish_day("16/9", "2026-09-16")], "ratio 31"),
        (
            "ratio 9 al 31 de julio",
            vec![spanish_range("9 al 31 de julio", "2026-07-09T00:00", "2026-08-01T00:00")],
            "ratio",
        ),
        ("reunión 15/06-20/07", vec![spanish_range("15/06-20/07", "2026-06-15T00:00", "2026-07-21T00:00")], "reunión"),
        // A stray `no` no filter read stays in the free text (`#4238`).
        ("no 15/06 al 31/07", vec![spanish_range("15/06 al 31/07", "2026-06-15T00:00", "2026-08-01T00:00")], "no"),
    ] {
        assert_eq!(spanish_filters(query), (filters, free.to_owned()), "{query}");
    }
}

/// Figures that name no day keep their old reading: an impossible day
/// or month, a clock separator and a run past two figures never glue to
/// the date, and a backward bare day stays out of the range.
#[test]
fn figure_dates_that_name_no_day_stay_cut_or_split() {
    for (query, filters, free) in [
        (
            "del 32/06 al 31 de julio",
            vec![spanish_range("06 al 31 de julio", "2026-07-06T00:00", "2026-08-01T00:00")],
            "32",
        ),
        (
            "del 13/13 al 31 de julio",
            vec![spanish_range("13 al 31 de julio", "2026-07-13T00:00", "2026-08-01T00:00")],
            "13",
        ),
        (
            "del 15:06 al 31 de julio",
            vec![spanish_range("06 al 31 de julio", "2026-07-06T00:00", "2026-08-01T00:00")],
            "15",
        ),
        (
            "del 007/06 al 31 de julio",
            vec![spanish_range("06 al 31 de julio", "2026-07-06T00:00", "2026-08-01T00:00")],
            "007",
        ),
        ("del 20 al 15/06", vec![spanish_day("15/06", "2027-06-15")], "20"),
        ("del 20/06 al 15", vec![spanish_day("20/06", "2027-06-20")], "15"),
        ("del 20º al 15/06", vec![spanish_day("15/06", "2027-06-15")], "20º"),
    ] {
        assert_eq!(spanish_filters(query), (filters, free.to_owned()), "{query}");
    }
}

/// A decimal, price or version in prose does not become the first day
/// of a range merely because a named date follows it.
#[test]
fn dotted_numbers_in_prose_stay_out_of_date_ranges() {
    for (query, day) in [
        ("precio de 12.05 hasta 3 de agosto", "3 de agosto"),
        ("versión 3.10 y 3 de mayo", "3 de mayo"),
        ("artículo 12.05 y 3 de agosto", "3 de agosto"),
        ("artículo 12.05 a 3 de agosto", "3 de agosto"),
    ] {
        let (filters, free) = spanish_filters(query);
        assert!(filters.iter().all(|(surface, ..)| !surface.contains('.')), "{query}: {filters:?}");
        assert!(filters.iter().any(|(surface, ..)| surface.ends_with(day)), "{query}: {filters:?}");
        let decimal = query.split_whitespace().find(|word| word.contains('.')).unwrap();
        assert!(free.contains(decimal), "{query}: {free:?}");
    }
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

/// A decimal, a price or a version beside a preposition is no day: the
/// dots are a date only as the first day of a range that names its
/// month in words.
#[test]
fn dotted_decimals_read_no_date() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for query in [
        "versión 3.10 de python",
        "python 3.11 de 64 bits",
        "a 1.20 metros",
        "tasa del 3.12",
        "hasta 2.5 veces",
        "desde 1.5 hasta 2.5",
        "kernel 5.15 a 6.1",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(
            plan.filters.iter().all(|f| !matches!(f.payload, StructuredFilterPayload::Temporal(_))),
            "{query}: {:?}",
            plan.filters
        );
    }
}

/// A number after a date and `a` or `hasta` is a distance or a price,
/// not a last day: the date stays one day and the amount keeps its own
/// filter.
#[test]
fn a_number_after_a_date_keeps_its_own_filter() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for (query, surfaces) in [
        ("llegaron el 15 de junio a 20 km de la costa", vec!["15 de junio", "20 km"]),
        ("vendió el 15 de junio a 30 dólares", vec!["15 de junio", "30 dólares"]),
        ("pagó el 15 de junio hasta 30 euros", vec!["15 de junio", "hasta 30 euros"]),
        ("del 15 de junio a 20 euros", vec!["15 de junio", "20 euros"]),
        ("del 15 de junio al 20", vec!["del 15 de junio al 20"]),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<&str> = plan.filters.iter().map(|f| f.surface.as_str()).collect();
        assert_eq!(got, surfaces, "{query}");
    }
}
