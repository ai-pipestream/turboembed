//! A numbered day after a Spanish clock is counted in the week, month or
//! year named after it, also when words describe that period (#5019): `a
//! las 9 del 3 de la muy próxima semana` is nine o'clock and next week, not
//! nine on the third of a month.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

/// Surface and value of each temporal filter, with the free text, read
/// on 2026-07-14.
fn plan(query: &str) -> (Vec<(String, String)>, String) {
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
            assert_eq!(&plan.query[filter.span.range()], filter.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (filter.surface.clone(), t.value_text.clone())
        })
        .collect();
    (rows, plan.free_text)
}

fn document(text: &str) -> Vec<(String, String)> {
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    let mut rows = Vec::new();
    for (i, s) in times.spans.iter() {
        rows.push((text[s.range()].to_owned(), times.get(i).timex.to_string()));
    }
    rows
}

/// Query, the clock's surface and value, the period's surface and value.
type Row = (&'static str, &'static str, &'static str, &'static str, &'static str);

const DESCRIBED: &[Row] = &[
    ("a las 9 del 3 de la muy próxima semana", "9", "T09", "próxima semana", "2026-W30"),
    ("a las 9 del 3 de la ya próxima semana", "9", "T09", "próxima semana", "2026-W30"),
    ("a las 9 del 3 de la ya pasada semana", "9", "T09", "pasada semana", "2026-W28"),
    ("a las 9 del 3 de la recién pasada semana", "9", "T09", "pasada semana", "2026-W28"),
    ("a las 9 del 3 de la tan esperada próxima semana", "9", "T09", "próxima semana", "2026-W30"),
    ("a las 9 del 3 de la MUY PRÓXIMA SEMANA", "9", "T09", "PRÓXIMA SEMANA", "2026-W30"),
    ("a las 9 del 3 de esta misma semana", "9", "T09", "misma semana", "XXXX-WXX"),
    ("a las 9 del tres de la muy próxima semana", "9", "T09", "próxima semana", "2026-W30"),
    ("a las nueve del tres de la muy próxima semana", "nueve", "T09", "próxima semana", "2026-W30"),
    ("a las 9 de la mañana del 3 de la muy próxima semana", "9 de la mañana", "T09", "próxima semana", "2026-W30"),
    ("a las 6:30 del 15 de la muy próxima semana", "6:30", "T06:30", "próxima semana", "2026-W30"),
    ("a las 18 horas del 3 de la muy próxima semana", "18 horas", "T18", "próxima semana", "2026-W30"),
    ("a las 9 del 3 del muy próximo año", "9", "T09", "próximo año", "2027"),
    ("a las 9 del 3 del ya pasado año", "9", "T09", "pasado año", "2025"),
    ("a las 9 en punto del 3 del ya pasado año", "9 en punto", "T09", "pasado año", "2025"),
    ("a las 18 horas del 3 del muy próximo año", "18 horas", "T18", "próximo año", "2027"),
    ("reunión a las 9 del 3 de la muy próxima semana", "9", "T09", "próxima semana", "2026-W30"),
];

#[test]
fn words_that_describe_the_period_keep_the_day_out_of_the_clock() {
    for &(query, clock, time, period, value) in DESCRIBED {
        let want = [(clock.to_owned(), time.to_owned()), (period.to_owned(), value.to_owned())];
        let (rows, free) = plan(query);
        assert_eq!(rows[..2], want, "{query}");
        assert!(rows.iter().all(|(surface, _)| !surface.contains(" del ")), "{query}: {rows:?}");
        assert!(free.split(' ').any(|word| matches!(word, "3" | "tres" | "15")), "{query}: {free:?}");
        assert_eq!(document(query), want, "{query}");
    }
}

#[test]
fn a_day_of_a_described_month_is_a_day_of_that_month() {
    // As before the plain `del próximo mes`, `del mes pasado`, `de este mes`.
    for (query, surface, value, month) in [
        ("a las 9 del 3 del muy próximo mes", "9 del 3", "2026-08-03T09", "2026-08"),
        ("a las 9 del tres del muy próximo mes", "9 del tres", "2026-08-03T09", "2026-08"),
        ("a las 9 del 3 del ya pasado mes", "9 del 3", "2026-06-03T09", "2026-06"),
        ("a las 9 del 3 del tan largo mes pasado", "9 del 3", "2026-06-03T09", "2026-06"),
        ("a las 9 del 3 del muy esperado mes que viene", "9 del 3", "2026-08-03T09", "2026-08"),
        ("a las 9 del 3 de este mismo mes", "9 del 3", "2026-07-03T09", "XXXX-XX"),
        ("a las 6:30 del 15 de este mismo mes", "6:30 del 15", "2026-07-15T06:30", "XXXX-XX"),
        ("a las 18 horas del 3 del muy próximo mes", "18 horas del 3", "2026-08-03T18", "2026-08"),
        ("hasta las 20 del 15 de este mismo mes", "hasta las 20 del 15", "2026-07-15T20", "XXXX-XX"),
        ("hasta las 20 del 15 del ya pasado mes", "hasta las 20 del 15", "2026-06-15T20", "2026-06"),
    ] {
        let (rows, free) = plan(query);
        assert_eq!(rows[0], (surface.to_owned(), value.to_owned()), "{query}");
        assert_eq!(rows[1].1, month, "{query}");
        assert!(!free.split(' ').any(|word| matches!(word, "3" | "tres" | "15")), "{query}: {free:?}");
        let mentions = document(query);
        assert_eq!(mentions[0], (surface.to_owned(), value.to_owned()), "{query}");
        assert_eq!(mentions[1].1, month, "{query}");
    }
}

/// Each row's first mention and its month, on the query and the document.
fn reads_the_day_in_its_month(rows: &[(&str, &str, &str, &str)]) {
    for &(query, surface, value, month) in rows {
        let (rows, free) = plan(query);
        assert_eq!(rows[0], (surface.to_owned(), value.to_owned()), "{query}");
        assert_eq!(rows[1].1, month, "{query}");
        assert!(!free.split(' ').any(|word| matches!(word, "3" | "tres" | "15" | "31")), "{query}: {free:?}");
        let mentions = document(query);
        assert_eq!(mentions[0], (surface.to_owned(), value.to_owned()), "{query}");
        assert_eq!(mentions[1].1, month, "{query}");
    }
}

#[test]
fn one_word_before_a_counted_month_leaves_the_day_in_that_month() {
    // One describing word, and the word that counts the month after it.
    reads_the_day_in_its_month(&[
        ("a las 9 del 3 del largo mes pasado", "9 del 3", "2026-06-03T09", "2026-06"),
        ("a las 9 del 3 del caluroso mes que viene", "9 del 3", "2026-08-03T09", "2026-08"),
        ("a las 9 del tres del largo mes siguiente", "9 del tres", "2026-08-03T09", "2026-08"),
        ("a las 6:30 del 15 del dichoso mes anterior", "6:30 del 15", "2026-06-15T06:30", "2026-06"),
        ("hasta las 20 del 15 de nuestro mes próximo", "hasta las 20 del 15", "2026-08-15T20", "2026-08"),
        // June has no 31st: the next 31st, as before a month with more words.
        ("a las 9 del 31 del largo mes pasado", "9 del 31", "XXXX-XX-31T09", "2026-06"),
    ]);
}

#[test]
fn a_counted_month_after_este_is_the_month_that_is_counted() {
    // `este próximo mes` is next month, not the current one.
    reads_the_day_in_its_month(&[
        ("a las 9 del 3 de este próximo mes", "9 del 3", "2026-08-03T09", "2026-08"),
        ("a las 9 del 3 de este pasado mes", "9 del 3", "2026-06-03T09", "2026-06"),
        ("a las 9 del 3 de este ya pasado mes", "9 del 3", "2026-06-03T09", "2026-06"),
        ("a las 9 del 3 de este largo mes pasado", "9 del 3", "2026-06-03T09", "2026-06"),
        ("hasta las 20 del 15 de este próximo mes", "hasta las 20 del 15", "2026-08-15T20", "2026-08"),
    ]);
}

#[test]
fn a_word_that_counts_the_period_reads_alike_in_a_document() {
    // `una muy próxima semana` is no week of the day, and `otro mes de
    // mayo` no month of it: the day stays with its clock on both paths.
    for query in [
        "a las 9 del 3 de una muy próxima semana",
        "a las 9 del 3 de otra muy próxima semana",
        "a las 9 del 3 de un muy próximo año",
        "a las 9 del 3 de un muy próximo mes",
        "a las 9 del 3 de otro mes de mayo",
        "a las 9 del 3 de otro mes pasado",
    ] {
        let day = ("9 del 3".to_owned(), "XXXX-XX-03T09".to_owned());
        assert_eq!(plan(query).0[0], day, "{query}");
        assert_eq!(document(query)[0], day, "{query}");
    }
}

#[test]
fn a_day_of_a_named_month_is_one_date_with_its_clock() {
    // `del mes de mayo` names the month as `de mayo` does.
    for (query, value) in [
        ("a las 9 del 3 del mes de mayo", "XXXX-05-03T09"),
        ("a las 9 del tres del mes de mayo", "XXXX-05-03T09"),
        ("a las 9 del 3 del mes de mayo de 2025", "2025-05-03T09"),
        ("a las 6:30 del 15 del mes de agosto", "XXXX-08-15T06:30"),
        ("a las 18 horas del 3 del mes de mayo", "XXXX-05-03T18"),
        ("hasta las 20 del 15 del mes de mayo", "XXXX-05-15T20"),
        ("antes de las 9 del 1º del mes de mayo", "XXXX-05-01T09"),
    ] {
        let surface = query.strip_prefix("a las ").unwrap_or(query);
        let (rows, free) = plan(query);
        assert_eq!(rows, [(surface.to_owned(), value.to_owned())], "{query}");
        assert_eq!(free, "", "{query}");
        assert_eq!(document(query), [(surface.to_owned(), value.to_owned())], "{query}");
    }
    assert_eq!(
        plan("a las 9 del 3 del mes de mayo").0,
        plan("a las 9 del 3 de mayo")
            .0
            .iter()
            .map(|(_, v)| ("9 del 3 del mes de mayo".to_owned(), v.clone()))
            .collect::<Vec<_>>()
    );
    // June has no 31st, and a noun is no month: the clock stands alone.
    for query in ["a las 9 del 31 del mes de junio", "a las 9 del 3 del mes de la cosecha"] {
        assert_eq!(plan(query).0[0], ("9".to_owned(), "T09".to_owned()), "{query}");
        assert_eq!(document(query)[0], ("9".to_owned(), "T09".to_owned()), "{query}");
    }
}

#[test]
fn a_word_that_counts_the_period_stays_out_of_the_window() {
    // `otro mes` is no month of the day, and no length the query asks for.
    for query in ["a las 9 del 3 de otro mes", "a las 9 del 3 de un mes", "a las 9 del 3 de otra semana"] {
        let (rows, _) = plan(query);
        assert_eq!(rows[0], ("9 del 3".to_owned(), "XXXX-XX-03T09".to_owned()), "{query}");
        assert!(rows.iter().all(|(surface, _)| !surface.starts_with("otr")), "{query}: {rows:?}");
    }
    let (rows, free) = plan("a las 9 del 3 de otro mes");
    assert_eq!((rows.len(), free.as_str()), (1, "mes"));
}

#[test]
fn a_bound_before_the_clock_ends_at_the_hour_alone() {
    for query in ["hasta las 20 del 12 de la muy próxima semana", "hasta las 20 del 12 del ya pasado año"] {
        let (rows, free) = plan(query);
        assert_eq!(rows[0], ("hasta las 20".to_owned(), "T20".to_owned()), "{query}");
        assert_eq!(rows.len(), 2, "{query}: {rows:?}");
        assert_eq!(free, "12", "{query}");
        assert_eq!(document(query)[0], ("hasta las 20".to_owned(), "T20".to_owned()), "{query}");
    }
}

#[test]
fn a_period_with_no_reading_still_takes_the_day() {
    // The words name a week the grammar does not place: the day is still
    // no day of a month.
    for query in ["a las 9 del 3 de la casi terminada semana", "a las 9 del 3 de la penúltima semana"] {
        let (rows, free) = plan(query);
        assert_eq!(rows, [("9".to_owned(), "T09".to_owned())], "{query}");
        assert!(free.starts_with("3 "), "{query}: {free:?}");
        assert_eq!(document(query), [("9".to_owned(), "T09".to_owned())], "{query}");
    }
}

#[test]
fn a_day_that_another_phrase_follows_stays_with_its_clock() {
    for (query, surface, value) in [
        // A join, a comma or another preposition starts a new phrase.
        ("a las 9 del 3 y la próxima semana", "9 del 3", "XXXX-XX-03T09"),
        ("a las 9 del 3, la próxima semana", "9 del 3", "XXXX-XX-03T09"),
        ("a las 9 del 3 en la próxima semana", "9 del 3", "XXXX-XX-03T09"),
        // So does a noun with its own article or link.
        ("a las 9 del 3 de la reunión de la semana", "9 del 3", "XXXX-XX-03T09"),
        ("a las 9 del 3 de la reunión la semana pasada", "9 del 3", "XXXX-XX-03T09"),
        // A month is the month of the day.
        ("a las 9 del 3 de mayo de la muy próxima semana", "9 del 3 de mayo", "XXXX-05-03T09"),
        // This year is the year of the next such day.
        ("a las 9 del 3 de este mismo año", "9 del 3", "XXXX-XX-03T09"),
    ] {
        let (rows, _) = plan(query);
        assert_eq!(rows[0], (surface.to_owned(), value.to_owned()), "{query}");
        assert_eq!(document(query)[0], (surface.to_owned(), value.to_owned()), "{query}");
    }
}

#[test]
fn a_day_with_no_clock_leaves_the_words_free() {
    // No clock: the words before the period stay search words, as before.
    for (query, free) in [
        ("ventas del 15 de la misma semana", "ventas 15 misma semana"),
        ("reunión del comité de la misma semana", "reunión comité misma semana"),
    ] {
        let (rows, text) = plan(query);
        assert!(rows.is_empty(), "{query}: {rows:?}");
        assert_eq!(text, free, "{query}");
    }
}

#[test]
fn a_year_word_with_no_link_leaves_the_day_with_its_clock() {
    // Only `de` or `del` counts the day in the year.
    for query in [
        "a las 9 del 3 cada año",
        "a las 9 del 3 hace un año",
        "a las 9 del 3 un año después",
        "a las 9 del 3 con un año de retraso",
        "a las 9 del 3 por año",
        "a las 9 del 3 y año nuevo",
        "a las 9 del 3. año 2025",
        "a las 9 del 3 feliz año",
        "a las 9 del 3 todo el año",
        "a las 9 del 3 cada semana",
        "a las 9 del 3 hace un mes",
    ] {
        let day = ("9 del 3".to_owned(), "XXXX-XX-03T09".to_owned());
        assert_eq!(plan(query).0[0], day, "{query}");
        assert_eq!(document(query)[0], day, "{query}");
    }
}

#[test]
fn a_day_before_a_described_named_month_is_a_day_of_that_month() {
    // The clock and the day are one mention, the month stays beside it.
    for (query, surface, value) in [
        ("a las 9 del 3 del caluroso mes de agosto", "9 del 3", "XXXX-08-03T09"),
        ("hasta las 20 del 15 del caluroso mes de agosto", "hasta las 20 del 15", "XXXX-08-15T20"),
        ("a las 9 del 3 del lejano mes de mayo", "9 del 3", "XXXX-05-03T09"),
        ("a las 9 del 3 del muy lejano mes de mayo", "9 del 3", "XXXX-05-03T09"),
        ("a las 9 del 3 del muy próximo mes de mayo", "9 del 3", "XXXX-05-03T09"),
        ("a las 9 del 3 del ya pasado mes de mayo", "9 del 3", "XXXX-05-03T09"),
        ("a las 9 del 3 del hermoso mes de mayo de 2025", "9 del 3", "2025-05-03T09"),
        ("a las 9 del 29 del frío mes de febrero de 2024", "9 del 29", "2024-02-29T09"),
    ] {
        let (rows, free) = plan(query);
        assert_eq!(rows[0], (surface.to_owned(), value.to_owned()), "{query}");
        assert!(!free.split(' ').any(|word| matches!(word, "3" | "15" | "29")), "{query}: {free:?}");
        assert_eq!(document(query)[0], (surface.to_owned(), value.to_owned()), "{query}");
    }
}

#[test]
fn a_month_that_points_back_or_holds_a_year_reads_as_the_open_day() {
    // `este mismo mes de mayo` names no July, and a year is no month.
    for (query, surface, value) in [
        ("a las 9 del 3 de este mismo mes de mayo", "9 del 3", "XXXX-XX-03T09"),
        ("hasta las 20 del 15 de este mismo mes de mayo", "hasta las 20 del 15", "XXXX-XX-15T20"),
        ("a las 6:30 del 15 de este mismo mes de mayo", "6:30 del 15", "XXXX-XX-15T06:30"),
        ("a las 9 del 3 de este mismo mes de 2025", "9 del 3", "XXXX-XX-03T09"),
        ("a las 9 del 3 de ese mismo mes", "9 del 3", "XXXX-XX-03T09"),
    ] {
        assert_eq!(plan(query).0[0], (surface.to_owned(), value.to_owned()), "{query}");
        assert_eq!(document(query)[0], (surface.to_owned(), value.to_owned()), "{query}");
    }
}

#[test]
fn a_day_the_month_lacks_keeps_its_clock() {
    for (query, surface, value) in [
        // June has no 31st: the next 31st, as before this month was read.
        ("a las 9 del 31 del ya pasado mes", "9 del 31", "XXXX-XX-31T09"),
        ("hasta las 20 del 31 del ya pasado mes", "hasta las 20 del 31", "XXXX-XX-31T20"),
        ("a las 9 del 30 del ya pasado mes", "9 del 30", "2026-06-30T09"),
        ("a las 9 del 31 del caluroso mes de junio", "9 del 31", "XXXX-XX-31T09"),
        // 2025 is no leap year: the clock stands alone beside the month.
        ("a las 9 del 29 del mes de febrero de 2025", "9", "T09"),
        ("a las 9 del 29 del mes de febrero de 2024", "9 del 29 del mes de febrero de 2024", "2024-02-29T09"),
        ("a las 9 del 29 del mes de febrero", "9 del 29 del mes de febrero", "XXXX-02-29T09"),
    ] {
        assert_eq!(plan(query).0[0], (surface.to_owned(), value.to_owned()), "{query}");
        assert_eq!(document(query)[0], (surface.to_owned(), value.to_owned()), "{query}");
    }
}
