//! A day after a move cue with its article (`después del 15`) keeps its
//! date before a word that is written like a unit but is here another
//! Spanish word (#4974): the possessive `mi` before a word, the `in` of
//! a Latin phrase, `ok` without its degree sign, `MI` in capitals, a
//! chat `tb`, and `peso`, `marco` or `franco` in the singular, since
//! Spanish counts more than one in the plural. The amounts beside them
//! keep the number. Outside a date the amount reader takes the same
//! `mi` and `in` for no unit, so `en 2015 mi familia` is a year and not
//! 2015 miles. Each row is held in both query APIs and in the document
//! annotator. Reference: 2026-07-14.

include!("support/three_paths.rs");

/// The word after the day is no unit here, so the move counts from the
/// 15th. `su hermana` beside `mi hermana` reads the same.
#[test]
fn a_word_written_like_a_unit_leaves_the_day() {
    check(
        "es",
        &[
            (
                "llega 3 días después del 15 mi hermana",
                (&["3 días después del 15|Range|2026-07-18"], "llega hermana"),
                (&["3 días después del 15|2026-07-18"], "llega hermana"),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "3 días después del 15 in situ",
                (&["3 días después del 15|Range|2026-07-18"], "in situ"),
                (&["3 días después del 15|2026-07-18"], "in situ"),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "nos vemos 3 días después del 15 ok",
                (&["3 días después del 15|Range|2026-07-18"], "vemos ok"),
                (&["3 días después del 15|2026-07-18"], "vemos ok"),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "llega 3 días después del 15 Marco",
                (&["3 días después del 15|Range|2026-07-18"], "llega Marco"),
                (&["3 días después del 15|2026-07-18"], "llega Marco"),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "3 días después del 15 Franco sale",
                (&["3 días después del 15|Range|2026-07-18"], "Franco sale"),
                (&["3 días después del 15|2026-07-18"], "Franco sale"),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "3 días después del 15 peso ideal",
                (&["3 días después del 15|Range|2026-07-18"], "peso ideal"),
                (&["3 días después del 15|2026-07-18"], "peso ideal"),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "llega 3 días después del 15 su hermana",
                (&["3 días después del 15|Range|2026-07-18"], "llega hermana"),
                (&["3 días después del 15|2026-07-18"], "llega hermana"),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "3 días después del 15 marco legal",
                (&["3 días después del 15|Range|2026-07-18"], "marco legal"),
                (&["3 días después del 15|2026-07-18"], "marco legal"),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "3 días después del quince peso ideal",
                (&["3 días después del quince|Range|2026-07-18"], "peso ideal"),
                (&["3 días después del quince|2026-07-18"], "peso ideal"),
                &["3 días después del quince|None|2026-07-18"],
            ),
            (
                "3 días después del 15 MI",
                (&["3 días después del 15|Range|2026-07-18"], ""),
                (&["3 días después del 15|2026-07-18"], ""),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "3 días después del 15 Mi hermana",
                (&["3 días después del 15|Range|2026-07-18"], "hermana"),
                (&["3 días después del 15|2026-07-18"], "hermana"),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "informe 3 días después del 15 in vitro",
                (&["3 días después del 15|Range|2026-07-18"], "informe in vitro"),
                (&["3 días después del 15|2026-07-18"], "informe in vitro"),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "nos vemos 3 días después del 15 tb",
                (&["3 días después del 15|Range|2026-07-18"], "vemos tb"),
                (&["3 días después del 15|2026-07-18"], "vemos tb"),
                &["3 días después del 15|None|2026-07-18"],
            ),
        ],
    );
}

/// An amount after the day still takes the number: a plural money word,
/// the singular after the first, `mi` and `in` where no word follows or
/// one that goes on after a measure, `in` before the noun of a listing,
/// a line break after `mi`, a degree sign, and the capital scale letters
/// of a number (`15 M€`).
#[test]
fn an_amount_after_the_day_keeps_the_number() {
    check(
        "es",
        &[
            (
                "3 días después del 15 km",
                (&["3 días después|Range|2026-07-17", "15 km|Eq|15 km"], ""),
                (&["3 días después|2026-07-17", "15 km|15 km"], ""),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 pesos",
                (&["3 días después|Range|2026-07-17"], "15 pesos"),
                (&["3 días después|2026-07-17"], "15 pesos"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 marcos",
                (&["3 días después|Range|2026-07-17"], "15 marcos"),
                (&["3 días después|2026-07-17"], "15 marcos"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 francos",
                (&["3 días después|Range|2026-07-17"], "15 francos"),
                (&["3 días después|2026-07-17"], "15 francos"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 1 peso",
                (&["3 días después|Range|2026-07-17"], "1 peso"),
                (&["3 días después|2026-07-17"], "1 peso"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 mi",
                (&["3 días después|Range|2026-07-17", "15 mi|Eq|15 mi"], ""),
                (&["3 días después|2026-07-17", "15 mi|15 mi"], ""),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 mi.",
                (&["3 días después|Range|2026-07-17", "15 mi|Eq|15 mi"], ""),
                (&["3 días después|2026-07-17", "15 mi|15 mi"], ""),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 mi por hora",
                (&["3 días después|Range|2026-07-17", "15 mi por hora|Eq|15 mi/h"], ""),
                (&["3 días después|2026-07-17", "15 mi por hora|15 mi/h"], ""),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 mi de distancia",
                (&["3 días después|Range|2026-07-17", "15 mi|Eq|15 mi"], "distancia"),
                (&["3 días después|2026-07-17", "15 mi|15 mi"], "distancia"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 mi\nhermana",
                (&["3 días después|Range|2026-07-17", "15 mi|Eq|15 mi"], "hermana"),
                (&["3 días después|2026-07-17", "15 mi|15 mi"], "hermana"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 in",
                (&["3 días después|Range|2026-07-17", "15 in|Eq|15 in"], ""),
                (&["3 días después|2026-07-17", "15 in|15 in"], ""),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 in de ancho",
                (&["3 días después|Range|2026-07-17", "15 in|Eq|15 in"], "ancho"),
                (&["3 días después|2026-07-17", "15 in|15 in"], "ancho"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 in acero",
                (&["3 días después|Range|2026-07-17", "15 in|Eq|15 in"], "acero"),
                (&["3 días después|2026-07-17", "15 in|15 in"], "acero"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 ºK",
                (&["3 días después|Range|2026-07-17", "15 ºK|Eq|15 K"], ""),
                (&["3 días después|2026-07-17", "15 ºK|15 K"], ""),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 M€",
                (&["3 días después|Range|2026-07-17"], "15 M"),
                (&["3 días después|2026-07-17"], "15 M"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 MM",
                (&["3 días después|Range|2026-07-17"], "15 MM"),
                (&["3 días después|2026-07-17"], "15 MM"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 G",
                (&["3 días después|Range|2026-07-17"], "15 G"),
                (&["3 días después|2026-07-17"], "15 G"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 T",
                (&["3 días después|Range|2026-07-17"], "15 T"),
                (&["3 días después|2026-07-17"], "15 T"),
                &["3 días después|None|2026-07-17"],
            ),
        ],
    );
}

/// Outside a date the same `mi` and `in` are no units before a word,
/// and stay the mile and the inch elsewhere.
#[test]
fn mi_and_in_before_a_word_are_no_amounts() {
    check(
        "es",
        &[
            (
                "en 2015 mi familia se mudó",
                (&["2015|Range|2015"], "familia mudó"),
                (&["2015|2015"], "familia mudó"),
                &["2015|None|2015"],
            ),
            ("pagar 15 mi hermana", (&[], "pagar 15 hermana"), (&[], "pagar 15 hermana"), &[]),
            ("el 15 mi hermana llega", (&[], "15 hermana llega"), (&[], "15 hermana llega"), &[]),
            ("a los 15 mi padre murió", (&[], "15 padre murió"), (&[], "15 padre murió"), &[]),
            ("pagar 15 in situ", (&[], "pagar 15 in situ"), (&[], "pagar 15 in situ"), &[]),
            ("pagar 15 mi", (&["15 mi|Eq|15 mi"], "pagar"), (&["15 mi|15 mi"], "pagar"), &[]),
            (
                "pagar 15 mi por hora",
                (&["15 mi por hora|Eq|15 mi/h"], "pagar"),
                (&["15 mi por hora|15 mi/h"], "pagar"),
                &[],
            ),
            (
                "pagar 15 mi de distancia",
                (&["15 mi|Eq|15 mi"], "pagar distancia"),
                (&["15 mi|15 mi"], "pagar distancia"),
                &[],
            ),
            // The mile stays before a phrase of time, and the date after
            // it is read too.
            (
                "correr 15 mi antes del lunes",
                (&["15 mi|Eq|15 mi", "antes del lunes|Lt|XXXX-WXX-1"], "correr"),
                (&["15 mi|15 mi", "antes del lunes|XXXX-WXX-1"], "correr"),
                &["antes del lunes|Before|XXXX-WXX-1"],
            ),
            (
                "correr 15 mi cada día",
                (&["15 mi|Eq|15 mi", "cada día|Eq|P1D"], "correr"),
                (&["15 mi|15 mi", "cada día|P1D"], "correr"),
                &["cada día|None|P1D"],
            ),
            // Nor does an article, a demonstrative, a verb, a day or a
            // plural follow the possessive, so the mile stays before one.
            (
                "corrí 15 mi el lunes",
                (&["15 mi|Eq|15 mi", "lunes|Range|XXXX-WXX-1"], "corrí"),
                (&["15 mi|15 mi", "lunes|XXXX-WXX-1"], "corrí"),
                &["lunes|None|XXXX-WXX-1"],
            ),
            (
                "15 mi la semana pasada",
                (&["15 mi|Eq|15 mi", "la semana pasada|Range|2026-W28"], ""),
                (&["15 mi|15 mi", "la semana pasada|2026-W28"], ""),
                &["la semana pasada|None|2026-W28"],
            ),
            (
                "15 mi mañana",
                (&["15 mi|Eq|15 mi", "mañana|Range|2026-07-15"], ""),
                (&["15 mi|15 mi", "mañana|2026-07-15"], ""),
                &["mañana|None|2026-07-15"],
            ),
            (
                "15 mi son 24 km",
                (&["15 mi|Eq|15 mi", "24 km|Eq|24 km"], ""),
                (&["15 mi|15 mi", "24 km|24 km"], ""),
                &[],
            ),
            (
                "> 15 mi el lunes",
                (&["> 15 mi|Gt|15 mi", "lunes|Range|XXXX-WXX-1"], ""),
                (&["15 mi|15 mi", "lunes|XXXX-WXX-1"], ""),
                &["lunes|None|XXXX-WXX-1"],
            ),
            ("15 mi totales", (&["15 mi|Eq|15 mi"], "totales"), (&["15 mi|15 mi"], "totales"), &[]),
            ("15 mi tres veces", (&["15 mi|Eq|15 mi"], "tres veces"), (&["15 mi|15 mi"], "tres veces"), &[]),
            // A number under a comparison is a measure, and a gerund follows
            // no possessive. Four digits under a sign stay a year.
            ("> 15 mi máximo", (&["> 15 mi|Gt|15 mi"], "máximo"), (&["15 mi|15 mi"], "máximo"), &[]),
            ("al menos 15 mi total", (&["al menos 15 mi|Gte|15 mi"], "total"), (&["15 mi|15 mi"], "menos total"), &[]),
            (
                "como máximo 15 mi total",
                (&["como máximo 15 mi|Lte|15 mi"], "total"),
                (&["15 mi|15 mi"], "máximo total"),
                &[],
            ),
            (
                "por lo menos 15 mi cerca de casa",
                (&["por lo menos 15 mi|Gte|15 mi"], "cerca casa"),
                (&["15 mi|15 mi"], "menos cerca casa"),
                &[],
            ),
            ("15 mi corriendo", (&["15 mi|Eq|15 mi"], "corriendo"), (&["15 mi|15 mi"], "corriendo"), &[]),
            (
                "> 2015 mi familia",
                (&["> 2015|Gte|2015"], "familia"),
                (&["> 2015|2015"], "familia"),
                &["2015|None|2015"],
            ),
            // One thing that ends in `s` keeps the possessive, and the day
            // before it.
            (
                "en 2015 mi país cambió",
                (&["2015|Range|2015"], "país cambió"),
                (&["2015|2015"], "país cambió"),
                &["2015|None|2015"],
            ),
            (
                "3 días después del 15 mi país cambia",
                (&["3 días después del 15|Range|2026-07-18"], "país cambia"),
                (&["3 días después del 15|2026-07-18"], "país cambia"),
                &["3 días después del 15|None|2026-07-18"],
            ),
            ("pagar 15 in", (&["15 in|Eq|15 in"], "pagar"), (&["15 in|15 in"], "pagar"), &[]),
            // A listing writes the inch before a noun.
            ("monitor 27 in curvo", (&["27 in|Eq|27 in"], "monitor curvo"), (&["27 in|27 in"], "monitor curvo"), &[]),
            (
                "tubo 15 in x 20 in",
                (&["15 in|Eq|15 in", "20 in|Eq|20 in"], "tubo x"),
                (&["15 in|15 in", "20 in|20 in"], "tubo x"),
                &[],
            ),
        ],
    );
}
