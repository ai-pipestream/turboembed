//! A figure with a dot is a day and month only as the first day of a
//! range whose last day names its month in words. Anywhere else it is a
//! decimal, a price or a version, in document text as in queries.
//! Reference: Tuesday 2026-07-14.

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
            assert_eq!(found, [(day.to_owned(), format!("XXXX-{}-03", if day.ends_with("mayo") { "05" } else { "08" }))], "{text}");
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
