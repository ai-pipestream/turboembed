//! A bare two-digit number after a Spanish `<day> de <month>` is not a
//! short year, as a bare two-digit number after the month alone is not:
//! `2 de julio 10 kg` is July 2 and the quantity `10 kg`, never July 2,
//! 2010. A short year said with a word still reads (`2 de julio de 10`,
//! `2 de julio del 10`), and the `en <year>` and glued `-<year>` forms
//! keep the day (`28 de febrero en 2032`, `28 de febrero-2032`),
//! as the `de <year>` form does. Reference date 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn day(s: &str) -> i64 {
    DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every filter as a short row, with the free text. A temporal row is
/// `T <surface> <start> <end>` and a quantity row is `Q <surface> <value>`.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<String>, String) {
    let plan = analyzer.analyze(query).unwrap();
    for (i, a) in plan.filters.iter().enumerate() {
        for b in &plan.filters[i + 1..] {
            assert!(a.span.end <= b.span.start || b.span.end <= a.span.start, "{query}: {a:?} overlaps {b:?}");
        }
    }
    let rows = plan
        .filters
        .iter()
        .map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}: {f:?}");
                format!("T {:?} {:?} {:?}", f.surface, t.start_epoch_seconds, t.end_epoch_seconds)
            }
            StructuredFilterPayload::Quantity { si_value_f64, .. } => {
                format!("Q {:?} {si_value_f64}", f.surface)
            }
            other => panic!("{query}: {other:?}"),
        })
        .collect();
    (rows, plan.free_text)
}

fn temporal(surface: &str, start: &str, end: &str) -> String {
    format!("T {surface:?} Some({}) Some({})", day(start), day(end))
}

/// The issue rows: a bare short year after the day and month reads as
/// no year, so the number stays for its own quantity or free text.
#[test]
fn a_bare_short_year_after_a_day_and_month_is_no_year() {
    let es = analyzer("es");
    // July 2 has passed by the reference date, so a yearless July 2 is
    // the coming one, as `2 de julio` alone reads.
    let july2 = temporal("2 de julio", "2027-07-02", "2027-07-03");
    for (query, want, free) in [
        ("2 de julio 10 kg", vec![july2.clone(), "Q \"10 kg\" 10".to_owned()], ""),
        ("el 2 de julio 10 kg", vec![july2.clone(), "Q \"10 kg\" 10".to_owned()], ""),
        ("2 de julio 10", vec![july2.clone()], "10"),
        ("2 de julio 99", vec![july2.clone()], "99"),
        ("2 de julio 00", vec![july2.clone()], "00"),
        // A comma already refused the short year; pin that it still does.
        ("2 de julio, 10", vec![july2.clone()], "10"),
        // One and three digits never read as a year here either.
        ("2 de julio 5 kg", vec![july2.clone(), "Q \"5 kg\" 5".to_owned()], ""),
        ("2 de julio 100 kg", vec![july2.clone(), "Q \"100 kg\" 100".to_owned()], ""),
        (
            "28 de febrero 10 kg",
            vec![temporal("28 de febrero", "2027-02-28", "2027-03-01"), "Q \"10 kg\" 10".to_owned()],
            "",
        ),
    ] {
        assert_eq!(rows(&es, query), (want, free.to_owned()), "{query}");
    }
}

/// A short year said with `de` or `del`, and a full year said bare or
/// with a word, keep reading as they do after the month alone.
#[test]
fn a_said_short_year_and_a_full_year_still_read() {
    let es = analyzer("es");
    for (query, start, end) in [
        ("2 de julio de 10", "2010-07-02", "2010-07-03"),
        ("2 de julio del 10", "2010-07-02", "2010-07-03"),
        ("2 de julio de 99", "1999-07-02", "1999-07-03"),
        ("2 de julio 2010", "2010-07-02", "2010-07-03"),
        ("2 de julio de 2010", "2010-07-02", "2010-07-03"),
        ("2 de julio, 2010", "2010-07-02", "2010-07-03"),
        ("28 de febrero 2032", "2032-02-28", "2032-02-29"),
        ("28 de febrero de 2032", "2032-02-28", "2032-02-29"),
    ] {
        assert_eq!(rows(&es, query), (vec![temporal(query, start, end)], String::new()), "{query}");
    }
    // The month alone, the twins the day rule now matches.
    for (query, start, end) in [
        ("abril de 10", "2010-04-01", "2010-05-01"),
        ("abril del 87", "1987-04-01", "1987-05-01"),
        ("abril 2017", "2017-04-01", "2017-05-01"),
        ("febrero en 2032", "2032-02-01", "2032-03-01"),
        ("febrero-2032", "2032-02-01", "2032-03-01"),
    ] {
        assert_eq!(rows(&es, query), (vec![temporal(query, start, end)], String::new()), "{query}");
    }
    // A bare short year after the month alone is a day of that month,
    // unchanged: `abril 10` is April 10, never April 2010.
    assert_eq!(
        rows(&es, "abril 10"),
        (vec![temporal("abril 10", "2027-04-10", "2027-04-11")], String::new()),
        "abril 10"
    );
}

/// `en <year>` after a day and month keeps the day, as `de <year>` does,
/// instead of reading the whole month and dropping the day.
#[test]
fn en_a_year_after_a_day_and_month_keeps_the_day() {
    let es = analyzer("es");
    for (query, start, end) in [
        ("28 de febrero en 2032", "2032-02-28", "2032-02-29"),
        ("29 de febrero en 2032", "2032-02-29", "2032-03-01"),
        ("2 de julio en 2010", "2010-07-02", "2010-07-03"),
        // A short year after `en` reads, as it does after the month alone.
        ("28 de febrero en 32", "2032-02-28", "2032-02-29"),
    ] {
        assert_eq!(rows(&es, query), (vec![temporal(query, start, end)], String::new()), "{query}");
    }
    // The `en` form and the `de` form give the same day.
    for (en_form, de_form) in
        [("28 de febrero en 2032", "28 de febrero de 2032"), ("29 de febrero en 2032", "29 de febrero de 2032")]
    {
        let bounds =
            |q: &str| rows(&es, q).0.into_iter().map(|r| r.rsplit('"').next().unwrap().to_owned()).collect::<Vec<_>>();
        assert_eq!(bounds(en_form), bounds(de_form), "{en_form}");
    }
}

/// A glued `-<year>` after a day and month keeps the day, as it does
/// after the month alone, instead of spanning years. A glued short
/// year reads nothing, as after the month alone.
#[test]
fn a_glued_year_after_a_day_and_month_keeps_the_day() {
    let es = analyzer("es");
    for (query, start, end) in [
        ("28 de febrero-2032", "2032-02-28", "2032-02-29"),
        ("29 de febrero-2032", "2032-02-29", "2032-03-01"),
        ("2 de julio-2010", "2010-07-02", "2010-07-03"),
    ] {
        assert_eq!(rows(&es, query), (vec![temporal(query, start, end)], String::new()), "{query}");
    }
    for query in ["28 de febrero-32", "febrero-32"] {
        let (got, _) = rows(&es, query);
        assert!(got.is_empty(), "{query}: {got:?}");
    }
}

/// A day that does not fit its month reads nothing with `en` or a glued
/// year either, as with `de`: no bare year or whole month survives.
#[test]
fn an_impossible_day_with_en_or_a_glued_year_reads_nothing() {
    let es = analyzer("es");
    for (query, free) in [
        ("30 de febrero en 2032", "30 febrero 2032"),
        ("30 de febrero-2032", "30 febrero 2032"),
        ("31 de abril en 2026", "31 abril 2026"),
        ("29 de febrero en 2030", "29 febrero 2030"),
    ] {
        assert_eq!(rows(&es, query), (Vec::new(), free.to_owned()), "{query}");
    }
}

/// The `entre` fallbacks named in the issue land on the fixed tail
/// readings: no short year is taken and no day is dropped.
#[test]
fn entre_fallbacks_land_on_the_fixed_tail_readings() {
    let es = analyzer("es");
    let july2 = temporal("2 de julio", "2027-07-02", "2027-07-03");
    assert_eq!(
        rows(&es, "entre el 31 y el 2 de julio 10 kg"),
        (vec![july2, "Q \"10 kg\" 10".to_owned()], "31".to_owned()),
        "entre short year"
    );
    // The inverted day pair reads as its `de` twin does, whatever that
    // is, and never as the whole month with both days in free text.
    let en_form = rows(&es, "entre el 29 y el 28 de febrero en 2032");
    let de_form = rows(&es, "entre el 29 y el 28 de febrero de 2032");
    let strip = |rows: Vec<String>| rows.into_iter().map(|r| r.replace(" en ", " de ")).collect::<Vec<_>>();
    assert_eq!(strip(en_form.0), de_form.0, "entre en/de twin");
    assert_eq!(en_form.1, de_form.1, "entre en/de twin free text");
}

/// The issue rows read the same in every default profile, since the
/// Spanish in them selects the Spanish grammar.
#[test]
fn the_issue_rows_read_the_same_in_every_profile() {
    for language in ["en", "es", "nl"] {
        let a = analyzer(language);
        let feb28 = vec![temporal("28 de febrero en 2032", "2032-02-28", "2032-02-29")];
        assert_eq!(rows(&a, "28 de febrero en 2032"), (feb28, String::new()), "{language}");
        let glued = vec![temporal("28 de febrero-2032", "2032-02-28", "2032-02-29")];
        assert_eq!(rows(&a, "28 de febrero-2032"), (glued, String::new()), "{language}");
        let (got, _) = rows(&a, "2 de julio 10 kg");
        assert_eq!(got.len(), 2, "{language}: {got:?}");
        assert!(got[0].starts_with("T \"2 de julio\""), "{language}: {got:?}");
        assert_eq!(got[1], "Q \"10 kg\" 10", "{language}: {got:?}");
    }
}
