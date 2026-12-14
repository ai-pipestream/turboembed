//! A percent after a Spanish bare hour counts it in every query bound
//! and range slot, as a counted noun does. A written clock keeps its
//! bound with a percent after it. A signed bare hour ends its clause
//! with an exact `por favor` tail. Query twin of the document pins in
//! `turbo-grammar/tests/spanish_percent_bounds.rs`.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, String, Option<i64>, Option<i64>);

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("es")
        .build()
        .unwrap()
}

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<Row> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => Some((
                f.surface.clone(),
                f.comparison,
                t.value_text.clone(),
                t.start_epoch_seconds,
                t.end_epoch_seconds,
            )),
            _ => None,
        })
        .collect()
}

#[test]
fn written_clocks_keep_their_bound_with_a_percent_after() {
    use QueryComparisonOp::Lt;
    let analyzer = analyzer();
    // Monday 2026-07-20 at 15:30 and at 15:00 as naive seconds.
    for (text, timex, end) in [
        ("lunes antes de las 15:30 %", "XXXX-WXX-1T15:30", Some(1_784_561_400)),
        ("lunes antes de las 3 pm %", "XXXX-WXX-1T15", Some(1_784_559_600)),
        ("lunes antes de las 3 de la tarde %", "XXXX-WXX-1T15", Some(1_784_559_600)),
        ("lunes antes de las 15.30 %", "XXXX-WXX-1T15:30", Some(1_784_561_400)),
    ] {
        assert_eq!(
            rows(&analyzer, text),
            [(text.trim_end_matches(" %").to_owned(), Lt, timex.to_owned(), None, end)],
            "{text}"
        );
    }
    for plain in [
        "lunes antes de las 15:30",
        "lunes antes de las 3 pm",
        "lunes antes de las 3 de la tarde",
        "lunes antes de las 15.30",
        "lunes antes de las 15h",
        "lunes hasta las 3 pm",
        "lunes despues de las 15:30",
        "entre las 2 y las 3:00",
        "entre las 2 y las 3 pm",
    ] {
        let plain_rows = rows(&analyzer, plain);
        assert!(!plain_rows.is_empty(), "{plain}");
        assert_eq!(rows(&analyzer, &format!("{plain} %")), plain_rows, "{plain} %");
    }
    for plain in [
        "lunes antes de las 15:30",
        "lunes antes de las 3 pm",
        "lunes antes de las 3 de la tarde",
        "lunes antes de las 15h",
        "lunes hasta las 3 pm",
        "lunes despues de las 15:30",
        "entre las 2 y las 3 pm",
    ] {
        let plain_rows = rows(&analyzer, plain);
        assert_eq!(rows(&analyzer, &format!("{plain} por ciento")), plain_rows, "{plain} por ciento");
    }
}

#[test]
fn bare_hour_percent_bounds_match_their_counted_noun_twins() {
    let analyzer = analyzer();
    let slots = [
        "antes de las 3",
        "lunes antes de las 3",
        "lunes antes de las tres",
        "hasta las 3",
        "lunes hasta las 3",
        "desde las 3",
        "despues de las 3",
        "anterior a las 3",
        "anterior de las 3",
        "posterior a las 3",
        "posterior de las 3",
        "a partir de las 3",
        "no mas tarde que las 3",
        "mas tarde de las 3",
        "mas tarde que las 3",
        "tan pronto como las 3",
        "tan temprano como las 3",
        "tan tarde como las 3",
        "alrededor de las 3",
        "cerca de las 3",
        "comenzando las 3",
        "empezando las 3",
        "hoy entre las 2 y las 3",
        "entre las 2 y las 3",
        "hoy de las 2 a las 3",
        "de las 2 a las 3",
        "desde las 2 hasta las 3",
        "hoy desde las 2 hasta las 3",
    ];
    for slot in slots {
        let counted = rows(&analyzer, &format!("{slot} personas"));
        for tail in ["%", "por ciento", "por cien"] {
            assert_eq!(rows(&analyzer, &format!("{slot} {tail}")), counted, "{slot} {tail}");
        }
    }
    assert_eq!(rows(&analyzer, "lunes antes de las 3 por ciento"), rows(&analyzer, "lunes"));
    assert_eq!(rows(&analyzer, "lunes antes de las 3 por cien"), rows(&analyzer, "lunes"));
    assert_eq!(rows(&analyzer, "lunes hasta las 3 %"), rows(&analyzer, "lunes"));
    assert_eq!(rows(&analyzer, "desde las 3 %"), Vec::new());
    assert_eq!(rows(&analyzer, "despues de las 3 %"), Vec::new());
    assert_eq!(rows(&analyzer, "anterior a las 3 %"), Vec::new());
    assert_eq!(rows(&analyzer, "hoy entre las 2 y las 3 %"), rows(&analyzer, "hoy"));
    assert_eq!(rows(&analyzer, "desde las 2 hasta las 3 %"), Vec::new());
    assert_eq!(rows(&analyzer, "antes de la una %"), rows(&analyzer, "antes de la una persona"));
    assert_eq!(rows(&analyzer, "antes de la una %"), Vec::new());
    assert_eq!(rows(&analyzer, "hasta la 1 por ciento"), Vec::new());
    assert!(!rows(&analyzer, "antes de las 3").is_empty());
    assert!(!rows(&analyzer, "hoy entre las 2 y las 3").is_empty());
}

#[test]
fn spelled_minutes_keep_the_percent_refusal_after_them() {
    let analyzer = analyzer();
    let slots = [
        "antes de las dos y cuarto",
        "antes de las dos y veinte",
        "antes de las dos y treinta y cinco",
        "antes de las dos menos cuarto",
        "antes de las dos menos diez",
        "hasta las dos y cuarto",
        "desde las dos y veinte",
        "despues de las dos y veinte",
        "antes de las 2 menos cinco",
        "antes de las dos y media",
    ];
    for slot in slots {
        assert!(!rows(&analyzer, slot).is_empty(), "{slot}");
        let counted = rows(&analyzer, &format!("{slot} personas"));
        for tail in ["%", "por ciento", "por cien"] {
            assert_eq!(rows(&analyzer, &format!("{slot} {tail}")), counted, "{slot} {tail}");
        }
    }
    let signed = "lunes > las dos y cuarto";
    assert_eq!(rows(&analyzer, signed).len(), 1, "{signed}");
    let counted = rows(&analyzer, &format!("{signed} personas"));
    assert_eq!(counted, rows(&analyzer, "lunes"), "{signed} personas");
    for tail in ["%", "por ciento", "por cien"] {
        assert_eq!(rows(&analyzer, &format!("{signed} {tail}")), counted, "{signed} {tail}");
    }
    // The minutes can sit on the last bound of a range, or on a singular hour.
    for slot in ["hoy entre las dos y las tres y cuarto", "desde las dos hasta las tres y veinte"] {
        assert!(!rows(&analyzer, slot).is_empty(), "{slot}");
        let counted = rows(&analyzer, &format!("{slot} personas"));
        for tail in ["%", "por ciento", "por cien"] {
            assert_eq!(rows(&analyzer, &format!("{slot} {tail}")), counted, "{slot} {tail}");
        }
    }
    let singular = "antes de la una y cuarto";
    assert!(!rows(&analyzer, singular).is_empty(), "{singular}");
    let counted = rows(&analyzer, &format!("{singular} persona"));
    for tail in ["%", "por ciento", "por cien"] {
        assert_eq!(rows(&analyzer, &format!("{singular} {tail}")), counted, "{singular} {tail}");
    }
}

#[test]
fn signed_long_spelled_minutes_read_the_full_minute_and_refuse_a_percent() {
    use QueryComparisonOp::*;
    let analyzer = analyzer();
    let lunes = rows(&analyzer, "lunes");
    for (minutes, timex) in [
        ("treinta y cinco", "XXXX-WXX-1T02:35"),
        ("cuarenta y cinco", "XXXX-WXX-1T02:45"),
        ("cincuenta y cinco", "XXXX-WXX-1T02:55"),
    ] {
        for (sign, op) in [(">", Gt), (">=", Gte), ("<", Lt), ("<=", Lte)] {
            let plain = format!("lunes {sign} las dos y {minutes}");
            let plain_rows = rows(&analyzer, &plain);
            assert_eq!(plain_rows.len(), 1, "{plain}");
            assert_eq!(plain_rows[0].0, plain, "{plain}");
            assert_eq!(plain_rows[0].1, op, "{plain}");
            assert_eq!(plain_rows[0].2, timex, "{plain}");
            let counted = rows(&analyzer, &format!("{plain} personas"));
            assert_eq!(counted, lunes, "{plain} personas");
            for tail in ["%", "por ciento", "por cien"] {
                assert_eq!(rows(&analyzer, &format!("{plain} {tail}")), counted, "{plain} {tail}");
            }
        }
    }
    // The same phrase on a digit hour and on the singular hour.
    for plain in ["lunes > las 2 y treinta y cinco", "lunes > la una y treinta y cinco"] {
        let plain_rows = rows(&analyzer, plain);
        assert_eq!(plain_rows.len(), 1, "{plain}");
        assert_eq!(plain_rows[0].0, plain, "{plain}");
        for tail in ["%", "por ciento", "por cien"] {
            assert_eq!(rows(&analyzer, &format!("{plain} {tail}")), lunes, "{plain} {tail}");
        }
    }
}

#[test]
fn a_signed_bare_hour_accepts_an_exact_por_favor_tail() {
    let analyzer = analyzer();
    for plain in ["lunes > las 3", "lunes >= las 3", "lunes < las 3", "lunes <= las 3"] {
        let plain_rows = rows(&analyzer, plain);
        assert_eq!(plain_rows.len(), 1, "{plain}");
        assert_eq!(rows(&analyzer, &format!("{plain} por favor")), plain_rows, "{plain} por favor");
        assert_eq!(rows(&analyzer, &format!("{plain} %")), rows(&analyzer, "lunes"), "{plain} %");
        assert_eq!(rows(&analyzer, &format!("{plain} por ciento")), rows(&analyzer, "lunes"), "{plain} por ciento");
    }
    assert_eq!(rows(&analyzer, "lunes > las 3 por favor personas"), rows(&analyzer, "lunes"));
    assert_eq!(rows(&analyzer, "lunes > las 15:00 por favor"), rows(&analyzer, "lunes > las 15:00"));
}

#[test]
fn readings_outside_the_percent_family_stay_as_they_are() {
    let analyzer = analyzer();
    assert_eq!(rows(&analyzer, "hoy a las 3 por favor"), rows(&analyzer, "hoy a las 3"));
    // Left as they are: politeness sits between the hour and the counted tail.
    assert_eq!(rows(&analyzer, "hoy a las 3 por favor personas"), rows(&analyzer, "hoy a las 3"));
    assert_eq!(rows(&analyzer, "hoy a las 3 por favor %"), rows(&analyzer, "hoy a las 3"));
    assert_eq!(rows(&analyzer, "hoy a las 3 por ciento"), rows(&analyzer, "hoy"));
    assert_eq!(rows(&analyzer, "50 % hoy a las 3"), rows(&analyzer, "hoy a las 3"));
    assert_eq!(rows(&analyzer, "hoy a las 3 con 50 % de descuento"), rows(&analyzer, "hoy a las 3"));
}

/// A skipped web-address chunk after the spelled minutes ends the window
/// at the chunk: the bound keeps the clock before it and no percent after
/// the chunk forms one, on the resolution that merged this window with
/// the address check.
#[test]
fn spelled_minutes_beside_a_skipped_address_chunk_keep_their_window() {
    let analyzer = analyzer();
    assert_eq!(
        rows(&analyzer, "antes de las dos y cuarto https://x.example/a por ciento"),
        rows(&analyzer, "antes de las dos y cuarto")
    );
    assert_eq!(
        rows(&analyzer, "lunes > las dos y cuarto https://x.example/a por ciento"),
        rows(&analyzer, "lunes > las dos y cuarto")
    );
}
