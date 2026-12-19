//! Figures beside a Spanish date that are no day. A figure with a dot is
//! a day and month only as the first day of a range whose last day names
//! its month in words; anywhere else it is a decimal, a price or a
//! version. A bare number after a date joins it as a last day only
//! after `al`, or `hasta` under `desde`; after `a` it is a distance, a
//! price or a count. Reference: Tuesday 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, String)> {
    let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
    times.spans.iter().map(|(i, span)| (text[span.range()].to_owned(), times.get(i).timex.to_string())).collect()
}

#[test]
fn a_decimal_beside_a_preposition_is_no_day() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        for text in [
            "un aumento de 3.5 a 4.5 millones",
            "de 1.5 a 2.5 metros",
            "precio de 12.05 euros",
            "versión 3.10 de python",
            "python 3.11 de 64 bits",
            "del 2.5 al 3.5 por ciento",
            "entre 1.5 y 2.5",
            "a 3.5 km del centro",
            "pantalla de 10.5 pulgadas",
            "de iOS 16.4 a 17.2",
            "nota de 8.5",
            "a 1.20 metros",
            "tasa del 3.12",
            "subió de 2.1 a 2.4",
            "hasta 2.5 veces",
            "desde 1.5 hasta 2.5",
            "de 12.5 a 15.5 euros",
            "kernel 5.15 a 6.1",
            "dosis de 2.5 mg",
            "de 4.2 a 5.1 millones de pesos",
            "capítulo 3.4 de la guía",
            "artículo 12.3 del reglamento",
            "sección 2.1 a 2.5",
        ] {
            assert_eq!(mentions(&annotator, text), [], "{text}");
        }
    }
}

#[test]
fn prose_around_a_dotted_number_does_not_make_it_a_range_start() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        for (text, day) in [
            ("precio de 12.05 hasta 3 de agosto", "3 de agosto"),
            ("versión 3.10 y 3 de mayo", "3 de mayo"),
            ("artículo 12.05 y 3 de agosto", "3 de agosto"),
            ("artículo 12.05 a 3 de agosto", "3 de agosto"),
        ] {
            let found = mentions(&annotator, text);
            let [(surface, timex)] = found.as_slice() else { panic!("{text}: {found:?}") };
            assert!(surface.ends_with(day), "{text}: {found:?}");
            assert_eq!(timex, &format!("XXXX-{}-03", if day.ends_with("mayo") { "05" } else { "08" }), "{text}");
        }
    }
}

#[test]
fn a_dotted_first_day_of_a_range_that_names_its_month_is_a_day() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        for (text, surface, timex) in [
            ("del 15.06 al 31 de julio", "del 15.06 al 31 de julio", "(XXXX-06-15,XXXX-07-31,P46D)"),
            ("ventas del 15.06 al 31 de julio", "del 15.06 al 31 de julio", "(XXXX-06-15,XXXX-07-31,P46D)"),
        ] {
            assert_eq!(mentions(&annotator, text), [(surface.to_owned(), timex.to_owned())], "{text}");
        }
    }
}

#[test]
fn a_number_after_a_date_is_a_last_day_only_after_al() {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        for (text, rows) in [
            ("llegaron el 15 de junio a 20 km de la costa", vec![("15 de junio", "XXXX-06-15")]),
            ("vendió el 15 de junio a 30 dólares", vec![("15 de junio", "XXXX-06-15")]),
            ("pagó el 15 de junio hasta 30 euros", vec![("15 de junio", "XXXX-06-15")]),
            ("entregas del 1 de julio a 25 clientes", vec![("1 de julio", "XXXX-07-01")]),
            ("el 15/06 a 20 grados", vec![("15/06", "XXXX-06-15")]),
            ("el 15 de junio de 2026 a 20 grados", vec![("15 de junio de 2026", "2026-06-15")]),
            ("2026-06-15 a 20 grados", vec![("2026-06-15", "2026-06-15")]),
            (
                "reunión el 4 de julio a 10 minutos del centro",
                vec![("4 de julio", "XXXX-07-04"), ("10 minutos", "PT10M")],
            ),
            ("del 15 de junio al 20", vec![("del 15 de junio al 20", "(XXXX-06-15,XXXX-06-20,P5D)")]),
            ("el 15/06 al 20", vec![("15/06 al 20", "(XXXX-06-15,XXXX-06-20,P5D)")]),
        ] {
            let want: Vec<(String, String)> = rows.iter().map(|(s, t)| ((*s).to_owned(), (*t).to_owned())).collect();
            assert_eq!(mentions(&annotator, text), want, "{text}");
        }
    }
}
