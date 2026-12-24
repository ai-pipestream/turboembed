//! `mi` and `in` are the mile and the inch after a number (`15 mi`,
//! `1/4 in`) and as often the Spanish possessive and the opening of a
//! Latin phrase (#4974). `mi` before a word that goes on after no
//! measure is the possessive: `en 2015 mi familia` is no 2015 miles. `in`
//! before the second word of a Latin phrase is no inch: `15 in situ`.
//! Before any other word `in` stays the inch, as a listing writes it.

use turbo_grammar::unit::{Area, Length, Per, Speed, Volume};
use turbo_grammar::{Output, Parser, SPANISH_UNITS, Unit, Value};

/// The quantities read in `text`: the words, the amount and the unit.
fn quantities(text: &str) -> Vec<(&str, f64, Unit)> {
    let mut parser = Parser::new(&SPANISH_UNITS);
    parser.parse(text);
    let mut got = Vec::new();
    parser.select(text, Output::Quantity, &mut got);
    got.iter()
        .filter_map(|m| match m.value {
            Value::Quantity(q) => Some((&text[m.start as usize..m.end as usize], q.value().to_f64(), q.unit())),
            _ => None,
        })
        .collect()
}

const MILE: Unit = Unit::Length(Length::Mile);
const INCH: Unit = Unit::Length(Length::Inch);

#[test]
fn mi_before_a_word_is_the_possessive() {
    for text in [
        "en 2015 mi familia se mudó",
        "el 15 mi hermana llega",
        "a los 15 mi padre murió",
        "tengo 15 mi amor",
        "quince mi hermana",
        "pagar 15 mi hermana",
    ] {
        assert_eq!(quantities(text), [], "{text}");
    }
}

#[test]
fn mi_is_the_mile_where_no_word_follows() {
    assert_eq!(quantities("pagar 15 mi"), [("15 mi", 15.0, MILE)]);
    assert_eq!(quantities("pagar 15 mi."), [("15 mi", 15.0, MILE)]);
    assert_eq!(quantities("15 mi, mi hermana"), [("15 mi", 15.0, MILE)]);
    assert_eq!(quantities("15 mi (24 km)"), [("15 mi", 15.0, MILE), ("24 km", 24.0, Unit::Length(Length::Kilometer))]);
    assert_eq!(quantities("15 mi 300 ft"), [("15 mi", 15.0, MILE), ("300 ft", 300.0, Unit::Length(Length::Foot))]);
    // A word on the next line is no word after the unit.
    assert_eq!(quantities("15 mi\nTotal"), [("15 mi", 15.0, MILE)]);
    assert_eq!(
        quantities("15 mi por hora"),
        [("15 mi por hora", 15.0, Unit::Speed(Speed::Per(Length::Mile, Per::Hour)))]
    );
}

/// Each preposition and conjunction of Spanish, and the `x` of a size,
/// goes on after a measure. So does a word that says when, where or how
/// often (`hoy`, `antes`, `dentro`, `cada`, `todos`, `diarias`, the
/// `ida` of `ida y vuelta`).
#[test]
fn mi_is_the_mile_before_a_word_that_goes_on_after_a_measure() {
    for word in [
        "a",
        "al",
        "alrededor",
        "ante",
        "antes",
        "aunque",
        "ayer",
        "bajo",
        "cada",
        "como",
        "con",
        "contra",
        "cuando",
        "de",
        "del",
        "dentro",
        "desde",
        "después",
        "diarias",
        "diarios",
        "donde",
        "durante",
        "e",
        "en",
        "entre",
        "excepto",
        "fuera",
        "hacia",
        "hasta",
        "hoy",
        "ida",
        "más",
        "mediante",
        "menos",
        "mientras",
        "ni",
        "o",
        "para",
        "pero",
        "por",
        "porque",
        "que",
        "salvo",
        "según",
        "si",
        "sin",
        "sobre",
        "todas",
        "todos",
        "tras",
        "u",
        "x",
        "y",
        "ya",
    ] {
        let text = format!("recorrió 15 mi {word} casa");
        assert_eq!(quantities(&text), [("15 mi", 15.0, MILE)], "{text}");
    }
}

/// The mile stays where a phrase of time, place or manner follows it.
#[test]
fn mi_is_the_mile_before_a_phrase_that_says_when_or_how() {
    for text in [
        "correr 15 mi cada día",
        "correr 15 mi antes del lunes",
        "15 mi después del trabajo",
        "15 mi si es posible",
        "15 mi como máximo",
        "15 mi cuando llueve",
        "15 mi hoy",
        "15 mi ayer",
        "15 mi todos los días",
        "15 mi ida y vuelta",
    ] {
        assert_eq!(quantities(text), [("15 mi", 15.0, MILE)], "{text}");
    }
}

/// The possessive stands before no article, demonstrative, other
/// possessive, `no`, pronoun before a verb, form of `ser` or
/// `equivaler`, verb of a way still to go, or count of two to ten, so
/// `mi` before one is the mile.
#[test]
fn mi_is_the_mile_before_a_word_the_possessive_never_stands_before() {
    #[rustfmt::skip]
    let words = [
        "el", "la", "los", "las", "un", "una", "unos", "unas", "lo",
        "este", "esta", "esto", "estos", "estas", "ese", "esa", "eso", "esos", "esas",
        "aquel", "aquella", "aquello", "aquellos", "aquellas",
        "mis", "tu", "tus", "su", "sus", "no", "me", "te", "se", "nos", "le", "les",
        "es", "son", "fue", "fueron", "era", "eran", "equivale", "equivalen", "faltan", "quedan", "separan",
        "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez",
    ];
    for word in words {
        let text = format!("recorrió 15 mi {word} casa");
        assert_eq!(quantities(&text), [("15 mi", 15.0, MILE)], "{text}");
    }
    let km = |n| Unit::Length(if n == 0 { Length::Mile } else { Length::Kilometer });
    assert_eq!(quantities("15 mi son 24 km"), [("15 mi", 15.0, km(0)), ("24 km", 24.0, km(1))]);
    assert_eq!(quantities("100 mi equivalen a 160 km"), [("100 mi", 100.0, km(0)), ("160 km", 160.0, km(1))]);
    for text in ["corrí 15 mi el lunes", "15 mi la semana pasada", "15 mi esta semana", "15 mi este mes"] {
        assert_eq!(quantities(text), [("15 mi", 15.0, MILE)], "{text}");
    }
    for text in ["15 mi tres veces", "15 mi cuatro veces", "15 mi no es mucho", "solo 15 mi te separan"] {
        assert_eq!(quantities(text), [("15 mi", 15.0, MILE)], "{text}");
    }
}

/// `mi` is the possessive of one thing, and more than one take `mis`.
/// So `mi` before a plural is the mile.
#[test]
fn mi_is_the_mile_before_a_plural() {
    #[rustfmt::skip]
    let words = [
        "totales", "recorridas", "seguidas", "restantes", "lineales", "semanales", "mensuales", "anuales",
        "completas", "exactas", "millas", "kilómetros", "veces", "varias", "muchos",
    ];
    for word in words {
        let text = format!("recorrió 15 mi {word}");
        assert_eq!(quantities(&text), [("15 mi", 15.0, MILE)], "{text}");
    }
}

/// No gerund follows a possessive, so `mi` before one is the mile. A
/// noun or a name that ends as a gerund keeps the possessive.
#[test]
fn mi_is_the_mile_before_a_gerund() {
    for word in ["corriendo", "caminando", "andando", "nadando", "pedaleando", "subiendo"] {
        let text = format!("hice 15 mi {word}");
        assert_eq!(quantities(&text), [("15 mi", 15.0, MILE)], "{text}");
    }
    for word in [
        "Armando",
        "bando",
        "comando",
        "contrabando",
        "Fernando",
        "Hernando",
        "mando",
        "Orlando",
        "Rolando",
        "dividendo",
    ] {
        let text = format!("el 15 mi {word} falla");
        assert_eq!(quantities(&text), [], "{text}");
    }
}

/// A number under a comparison is a measure, whatever follows its `mi`.
/// Four digits stay a year.
#[test]
fn mi_is_the_mile_after_a_comparison() {
    for head in [">", "<", ">=", "<=", "=", "\u{2265}", "\u{2264}", "más de", "menos de", "al menos"] {
        for word in ["máximo", "total", "cerca de casa", "corriendo", "familia"] {
            let text = format!("{head} 15 mi {word}");
            assert_eq!(quantities(&text), [("15 mi", 15.0, MILE)], "{text}");
        }
        let text = format!("{head} 2015 mi familia");
        assert_eq!(quantities(&text), [], "{text}");
    }
    assert_eq!(quantities("más de quince mi total"), [("quince mi", 15.0, MILE)]);
    assert_eq!(quantities("menos de 15,5 mi total"), [("15,5 mi", 15.5, MILE)]);
    // The figure before the comparison word is no part of it.
    assert_eq!(quantities("después de 15 mi hermana llega"), []);
    assert_eq!(quantities("> 15 in situ"), []);
}

/// The comparison is any cue the query filters read from the shared table
/// (`comparison_cue`), in words as well as in signs.
#[test]
fn mi_is_the_mile_after_each_comparison_cue_the_filters_read() {
    #[rustfmt::skip]
    let heads = [
        "como máximo", "como mínimo", "por lo menos", "no menos de", "un máximo de", "un mínimo de", "máximo de",
        "mínimo de", "no menos", "max", "min",
    ];
    for head in heads {
        for word in ["máximo", "total", "cerca de casa", "diario", "familia"] {
            let text = format!("{head} 15 mi {word}");
            assert_eq!(quantities(&text), [("15 mi", 15.0, MILE)], "{text}");
        }
        let text = format!("{head} 2015 mi familia");
        assert_eq!(quantities(&text), [], "{text}");
    }
    // Part of a cue compares nothing.
    for head in ["como", "por lo", "lo menos", "un", "de"] {
        let text = format!("{head} 15 mi familia");
        assert_eq!(quantities(&text), [], "{text}");
    }
}

/// A word that ends in `s` and names one thing keeps the possessive:
/// `en 2015 mi país`, `el 15 mi cumpleaños`.
#[test]
fn mi_before_a_singular_that_ends_in_s_is_the_possessive() {
    #[rustfmt::skip]
    let words = [
        "análisis", "autobús", "bus", "campus", "compás", "crisis", "cumpleaños", "dios", "dosis", "énfasis",
        "estrés", "francés", "gas", "hipótesis", "inglés", "interés", "Jesús", "mes", "país", "paraguas",
        "tenis", "tesis", "tos", "virus",
    ];
    for word in words {
        let text = format!("en 2015 mi {word} cambió");
        assert_eq!(quantities(&text), [], "{text}");
    }
}

/// A word that says when stands after the mile: a day (`mañana`,
/// `anoche`, `el` before it or not), a weekday or a month.
#[test]
fn mi_is_the_mile_before_a_day_or_a_month() {
    #[rustfmt::skip]
    let words = [
        "ahora", "anoche", "anteayer", "luego", "mañana",
        "lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo",
        "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "setiembre",
        "octubre", "noviembre", "diciembre",
    ];
    for word in words {
        let text = format!("correr 15 mi {word}");
        assert_eq!(quantities(&text), [("15 mi", 15.0, MILE)], "{text}");
    }
}

/// So does a word that describes the length. The masculine forms make
/// the area and the volume the unit rules read.
#[test]
fn mi_is_the_mile_before_a_word_that_describes_a_length() {
    for word in [
        "aprox",
        "aproximadamente",
        "extra",
        "cuadrada",
        "cuadradas",
        "cúbica",
        "cúbicas",
        "náutica",
        "náuticas",
        "terrestre",
        "terrestres",
    ] {
        let text = format!("recorrió 15 mi {word}");
        assert_eq!(quantities(&text), [("15 mi", 15.0, MILE)], "{text}");
    }
    for (text, unit) in [
        ("15 mi cuadrado", Unit::Area(Area::Square(Length::Mile))),
        ("15 mi cuadrados", Unit::Area(Area::Square(Length::Mile))),
        ("15 mi cúbico", Unit::Volume(Volume::Cubic(Length::Mile))),
        ("15 mi cúbicos", Unit::Volume(Volume::Cubic(Length::Mile))),
    ] {
        assert_eq!(quantities(text), [(text, 15.0, unit)], "{text}");
    }
}

#[test]
fn in_before_the_second_word_of_a_latin_phrase_is_no_inch() {
    for word in [
        "absentia",
        "aeternum",
        "albis",
        "articulo",
        "crescendo",
        "dubio",
        "extenso",
        "extremis",
        "fraganti",
        "illo",
        "itinere",
        "limine",
        "loco",
        "medias",
        "memoriam",
        "pectore",
        "situ",
        "solidum",
        "utero",
        "vitro",
        "vivo",
        "voce",
    ] {
        let text = format!("pagar 15 in {word}");
        assert_eq!(quantities(&text), [], "{text}");
    }
    assert_eq!(quantities("pagar 15 IN SITU"), []);
    assert_eq!(quantities("accidente 3 in itínere"), []);
    // The feet before it stay.
    assert_eq!(quantities("5 ft 3 in situ"), [("5 ft", 5.0, Unit::Length(Length::Foot))]);
}

#[test]
fn in_is_the_inch_before_any_other_word() {
    assert_eq!(quantities("pagar 15 in"), [("15 in", 15.0, INCH)]);
    assert_eq!(quantities("15 in de ancho"), [("15 in", 15.0, INCH)]);
    assert_eq!(quantities("monitor 27 in curvo"), [("27 in", 27.0, INCH)]);
    assert_eq!(quantities("broca 1/4 in acero"), [("1/4 in", 0.25, INCH)]);
    assert_eq!(quantities("tubo 15 in x 20 in"), [("15 in", 15.0, INCH), ("20 in", 20.0, INCH)]);
    assert_eq!(quantities("15 in\nsitu"), [("15 in", 15.0, INCH)]);
}
