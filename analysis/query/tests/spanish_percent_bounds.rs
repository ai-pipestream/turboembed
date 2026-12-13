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
