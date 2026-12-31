//! A negation before a Spanish range that a relation word opens (`nunca
//! desde el lunes hasta el viernes`) bars the range as it bars a single
//! bound (`nunca desde el lunes`): no part of it is read, in a query and
//! in a document. A day after a barred clock stands, and a range with no
//! relation word reads as any time after a negation does.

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

fn row(surface: &str, value: &str) -> (String, String) {
    (surface.to_owned(), value.to_owned())
}

#[test]
fn a_negated_range_reads_no_time() {
    for range in [
        "desde las 9 hasta las 11",
        "desde las 9:30 hasta las 11:30",
        "a partir de las 9 hasta las 11",
        "desde el lunes hasta el viernes",
        "desde mayo hasta junio",
        "desde 2020 hasta 2022",
        "desde ayer hasta hoy",
    ] {
        for negation in ["nunca", "jamás", "tampoco", "ni", "nunca más"] {
            let text = format!("{negation} {range}");
            assert_eq!(plan(&text).0, [], "{text}");
            assert_eq!(document(&text), [], "{text}");
        }
        // Without the negation the range is read.
        assert!(!document(range).is_empty(), "{range}");
        assert!(!plan(range).0.is_empty(), "{range}");
    }
    let (rows, free) = plan("vuelos nunca desde las 9 hasta las 11");
    assert_eq!((rows, free.as_str()), (vec![], "vuelos nunca 9 11"));
}

/// The end of the range is read by the English rules of a Spanish query
/// too, and it stands alone where the two ends make no range.
#[test]
fn a_negated_range_leaves_no_end_of_itself() {
    for from in [
        "las 9 de la mañana",
        "las 9 de la noche",
        "las 9 en punto",
        "las 9 h",
        "las 9:30 pm",
        "las nueve y media",
        "el mediodía",
        "navidad",
        "la semana pasada",
        "el lunes por la mañana",
        "el 3 de mayo de 2020 a las 9 de la mañana",
    ] {
        for text in [format!("nunca desde {from} hasta las 11:30"), format!("tampoco desde {from} hasta las 11")] {
            assert_eq!(plan(&text).0, [], "{text}");
            assert_eq!(document(&text), [], "{text}");
        }
    }
    // A time of its own after the bound is read.
    for (text, surface, value) in [
        ("nunca antes de las 9 en 2020", "2020", "2020"),
        ("nunca antes de las 9 de la noche, salvo a las 11:30", "11:30", "T11:30"),
        ("nunca antes de las 9 que a las 11:30", "11:30", "T11:30"),
    ] {
        let want = [row(surface, value)];
        assert_eq!(plan(text).0, want, "{text}");
        assert_eq!(document(text), want, "{text}");
    }
    // `más que nunca` compares and bars nothing, before a dotted hour too.
    for text in ["más que nunca desde 9.30 hasta las 11:30", "más fuerte que nunca a partir de 9.30 hasta 11.30"] {
        assert_eq!(plan(text).0.len(), 1, "{text}");
        assert_eq!(plan(text).0, document(text), "{text}");
    }
}

#[test]
fn the_day_of_a_barred_clock_stands_in_a_range() {
    for (text, surface, value) in [
        ("nunca desde las 9 del 15 hasta las 11", "15", "XXXX-XX-15"),
        ("nunca desde las 9 del 3 de mayo hasta las 11", "3 de mayo", "XXXX-05-03"),
        ("nunca antes de las 9 del 3 de mayo a las 10", "3 de mayo", "XXXX-05-03"),
        ("nunca hasta las 20 del 3 del próximo mes a las 10", "3 del próximo mes", "2026-08-03"),
        ("nunca desde las 9 hasta las 11 del lunes", "lunes", "XXXX-WXX-1"),
        ("nunca desde las 9:30 hasta las 11:30 de mañana", "mañana", "2026-07-15"),
    ] {
        let want = [row(surface, value)];
        assert_eq!(plan(text).0, want, "{text}");
        assert_eq!(document(text), want, "{text}");
    }
}

#[test]
fn only_a_negation_before_the_relation_word_bars_the_range() {
    // A verb between them, a comparison and a stated `no` leave main's readings.
    for text in ["nunca abre desde las 9 hasta las 11", "no desde las 9 hasta las 11"] {
        assert_eq!(plan(text).0.len(), 2, "{text}");
        assert_eq!(document(text).len(), 2, "{text}");
    }
    let whole = [row("desde el lunes hasta el viernes", "(2026-07-13,2026-07-17,P4D)")];
    assert_eq!(document("mejor que nunca desde el lunes hasta el viernes"), whole);
    // A range with no relation word is read after a negation, as a day is (`nunca el lunes`).
    for text in ["nunca de lunes a viernes", "nunca entre mayo y junio", "nunca del 3 al 5 de mayo", "nunca 2020-2022"]
    {
        assert_eq!(plan(text).0.len(), 1, "{text}");
        assert_eq!(document(text).len(), 1, "{text}");
    }
    // What follows the range is read on its own.
    for text in ["nunca desde el lunes hasta el viernes, a las 9", "nunca desde el lunes hasta el viernes y a las 9"] {
        assert_eq!(document(text), [row("9", "T09")], "{text}");
        assert_eq!(plan(text).0, [row("9", "T09")], "{text}");
    }
    assert_eq!(document("nunca desde las 9 hasta las 11, el lunes"), [row("lunes", "XXXX-WXX-1")]);
}

/// The hour or the part of the day of the last day belongs to the range.
#[test]
fn the_hour_of_a_barred_end_is_barred_with_it() {
    for from in ["las 9", "el lunes", "el lunes a las 9", "mayo", "las 9 de la noche"] {
        for to in [
            "el viernes a las 11",
            "el viernes a las 11:30",
            "el viernes a las 11 de la noche",
            "el viernes por la tarde",
            "mañana a las 11",
            "mañana por la mañana",
            "el 15 de agosto a las 11",
        ] {
            let text = format!("nunca desde {from} hasta {to}");
            assert_eq!(plan(&text).0, [], "{text}");
            assert_eq!(document(&text), [], "{text}");
        }
    }
    // Without the negation, and after one that a comma ends, the hour is read.
    for text in
        ["desde el lunes hasta el viernes a las 11", "nunca los lunes, desde el lunes hasta el viernes a las 11"]
    {
        assert!(plan(text).0.iter().any(|(_, value)| value == "T11"), "{text}");
        assert!(document(text).iter().any(|(_, value)| value == "T11"), "{text}");
    }
}

/// `como nunca` and `igual que nunca` compare, as `más que nunca` does.
#[test]
fn a_nunca_that_likens_bars_no_range() {
    for (text, surface, value) in [
        (
            "como nunca desde el lunes hasta el viernes",
            "desde el lunes hasta el viernes",
            "(2026-07-13,2026-07-17,P4D)",
        ),
        (
            "igual que nunca desde el lunes hasta el viernes",
            "desde el lunes hasta el viernes",
            "(2026-07-13,2026-07-17,P4D)",
        ),
        ("canta como nunca desde 2020", "desde 2020", "2020"),
    ] {
        assert_eq!(plan(text).0, [row(surface, value)], "{text}");
        assert_eq!(document(text), [row(surface, value)], "{text}");
    }
}

/// The last day goes with the range however the first day is written, and
/// after `nunca más` as after `nunca`.
#[test]
fn the_last_day_of_a_barred_range_is_barred() {
    for range in [
        "desde el lunes 3 de mayo hasta el viernes 7 de mayo",
        "desde el lunes 3 de mayo hasta el viernes 7 de mayo de 2021",
        "desde el lunes 3 de mayo de 2021 hasta el viernes 7 de mayo de 2021",
        "desde el lunes a las 9 hasta el 15 de mayo",
        "desde el 3 de mayo a las 9 hasta el 7 de mayo",
        "desde hace 3 años hasta hoy",
        "desde hace un año hasta ayer",
        "desde las 9 hasta el viernes a las 11",
        "desde las 9 hasta el viernes a mediodía",
        "desde el lunes hasta el viernes a medianoche",
        "desde el lunes hasta el viernes de mayo",
        "desde enero hasta mayo de 2020 a las 9",
        "hasta el viernes a mediodía",
    ] {
        for negation in ["nunca", "nunca más", "casi nunca", "jamás", "tampoco", "ni"] {
            let text = format!("{negation} {range}");
            assert_eq!(plan(&text).0, [], "{text}");
            assert_eq!(document(&text), [], "{text}");
        }
        assert!(!document(range).is_empty(), "{range}");
    }
}
