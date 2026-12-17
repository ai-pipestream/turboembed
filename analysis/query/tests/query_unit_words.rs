//! A query's quantities come from the profile language's unit grammar
//! (#4119): a unit word reads in any case (`3 METER`, `5 KM`), and in the
//! profile language's own words (`tres metros`, `drie meter`), with or
//! without a grammar trigger word in the query. A capital `M` after an
//! amount stays a million, never metres (#4120).

use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language(language)
        .build()
        .unwrap()
}

/// Every filter of `query`: a quantity as its value, unit symbol and value
/// surface, anything else by its kind.
fn filters(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<String> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .map(|f| match &f.payload {
            StructuredFilterPayload::Quantity { raw, .. } => {
                format!("{} {} `{}`", raw.decimal_text, raw.unit, &query[f.value_span.range()])
            }
            StructuredFilterPayload::Money { raw, .. } => format!("money {} {}", raw.decimal_text, raw.currency),
            StructuredFilterPayload::Temporal(_) => "temporal".to_owned(),
            StructuredFilterPayload::Place { .. } => "place".to_owned(),
            StructuredFilterPayload::Glossary(_) => "glossary".to_owned(),
            StructuredFilterPayload::Entity { .. } => "entity".to_owned(),
        })
        .collect()
}

fn check(language: &str, cases: &[(&str, &[&str])]) {
    let analyzer = analyzer(language);
    for &(query, want) in cases {
        assert_eq!(filters(&analyzer, query), want, "{language}: {query}");
    }
}

#[test]
fn an_english_unit_word_reads_in_any_case() {
    check(
        "en",
        &[
            ("3 METER", &["3 m `3 METER`"]),
            ("3 meter", &["3 m `3 meter`"]),
            ("3 Meter", &["3 m `3 Meter`"]),
            ("3 METERS", &["3 m `3 METERS`"]),
            ("4 LITER", &["4 l `4 LITER`"]),
            ("3 KILOMETER", &["3 km `3 KILOMETER`"]),
            ("5 KM", &["5 km `5 KM`"]),
            ("5 Km", &["5 km `5 Km`"]),
            ("runs under 10 KILOMETERS", &["10 km `10 KILOMETERS`"]),
        ],
    );
}

#[test]
fn a_spanish_unit_word_reads_without_a_trigger() {
    check(
        "es",
        &[
            ("3 metros", &["3 m `3 metros`"]),
            ("3 METROS", &["3 m `3 METROS`"]),
            ("3 Metros", &["3 m `3 Metros`"]),
            ("tres metros", &["3 m `tres metros`"]),
            ("TRES METROS", &["3 m `TRES METROS`"]),
            ("3 kilómetros", &["3 km `3 kilómetros`"]),
            ("4 litros", &["4 l `4 litros`"]),
            ("3 km", &["3 km `3 km`"]),
            ("5 KM", &["5 km `5 KM`"]),
            ("cinco kilos", &["5 kg `cinco kilos`"]),
        ],
    );
}

#[test]
fn a_dutch_unit_word_reads_without_a_trigger() {
    check(
        "nl",
        &[
            ("drie meter", &["3 m `drie meter`"]),
            ("DRIE METER", &["3 m `DRIE METER`"]),
            ("3 METER", &["3 m `3 METER`"]),
            ("3 Meter", &["3 m `3 Meter`"]),
            ("5 KM", &["5 km `5 KM`"]),
            ("twee liter", &["2 l `twee liter`"]),
        ],
    );
}

#[test]
fn a_capital_m_after_an_amount_is_no_metre() {
    for language in ["en", "es", "nl", "it", "pt"] {
        check(language, &[("5 M", &[]), ("5 G", &[]), ("5 T", &[]), ("5 m", &["5 m `5 m`"])]);
    }
}

/// Business days are a span of time, never an age, also where the time
/// grammar reads no window from them (#4253).
#[test]
fn a_count_of_business_days_is_no_age() {
    for language in ["es", "en", "nl"] {
        check(
            language,
            &[
                ("dentro de una hora y 2 días hábiles", &[]),
                ("dentro de una hora y un día hábil", &[]),
                ("dentro de 1 hora y 2 dias habiles", &[]),
                ("dentro de una hora, 2 días laborables", &[]),
                ("dentro de una hora y 2 dias laborales", &[]),
            ],
        );
    }
}

#[test]
fn a_storage_symbol_after_digits_keeps_its_case() {
    for language in ["en", "es", "nl", "it", "pt"] {
        let analyzer = analyzer(language);
        for query in
            ["5 kb", "5 mb", "5 gb", "5 tb", "5 pb", "5 kB", "5 Kb", "5 Mb", "5 Gb", "256 gb ssd", "1 tb drive"]
        {
            let plan = analyzer.analyze(query).unwrap();
            assert!(plan.filters.is_empty(), "{language} {query}: {:?}", plan.filters);
            assert_eq!(plan.free_text, query, "{language} {query}");
        }
        check(
            language,
            &[
                ("5 KB", &["5 kB `5 KB`"]),
                ("5 MB", &["5 MB `5 MB`"]),
                ("5 GB", &["5 GB `5 GB`"]),
                ("5 TB", &["5 TB `5 TB`"]),
                ("5 PB", &["5 PB `5 PB`"]),
                ("5 mb 7 GB", &["7 GB `7 GB`"]),
                ("5 gb and 2 kg", &["2 kg `2 kg`"]),
                ("5 m", &["5 m `5 m`"]),
            ],
        );
        assert_eq!(analyzer.analyze("5 mb 7 GB").unwrap().free_text, "5 mb");
    }
}

#[test]
fn the_full_grammar_keeps_its_information_units() {
    for language in ["en", "es", "nl", "it", "pt"] {
        check(
            language,
            &[("16GB ram", &["16 GB `16GB`"]), ("16gb ram", &["16 Gbit `16gb`"]), ("5 gb/s", &["5 Gbit/s `5 gb/s`"])],
        );
    }
    check(
        "en",
        &[
            ("five gb", &["5 Gbit `five gb`"]),
            ("5 megabits", &["5 Mbit `5 megabits`"]),
            ("5 Gbit", &["5 Gbit `5 Gbit`"]),
        ],
    );
}

#[test]
fn language_selects_quantity_notation_and_cursor_money_uses_the_builder_setting() {
    use turbo_query::NumberNotation::{LatinEu, LatinUs};
    for language in ["en", "es", "nl", "it", "pt"] {
        for (notation, money) in [(LatinUs, "money 1.500 USD"), (LatinEu, "money 1500 USD")] {
            let analyzer = OnePassQueryAnalyzer::builder()
                .with_default_language(language)
                .with_number_notation(notation)
                .build()
                .unwrap();
            let quantity = if language == "en" { "1.5 kg `1.500 kg`" } else { "1500 kg `1.500 kg`" };
            assert_eq!(filters(&analyzer, "1.500 kg"), [quantity], "{language} {notation:?}");
            let comma = if language == "en" { "1500 kg `1,500 kg`" } else { "1.5 kg `1,500 kg`" };
            assert_eq!(filters(&analyzer, "1,500 kg"), [comma], "{language} {notation:?}");
            assert_eq!(filters(&analyzer, "1.500 USD"), [money], "{language} {notation:?}");
        }
    }
}

#[test]
fn the_profile_language_selects_the_word_for_metre() {
    for language in ["en", "nl"] {
        check(language, &[("3 meter", &["3 m `3 meter`"])]);
    }
    check("it", &[("3 meter", &[]), ("3 metri", &["3 m `3 metri`"])]);
    for language in ["es", "pt"] {
        check(language, &[("3 meter", &[]), ("3 metros", &["3 m `3 metros`"])]);
    }
}

#[test]
fn adjacent_punctuation_leaves_the_symbol_in_the_quantity() {
    for language in ["en", "es", "nl", "it", "pt"] {
        check(
            language,
            &[
                ("100%", &["100 % `100%`"]),
                ("100%, guaranteed", &["100 % `100%`"]),
                ("(50%)", &["50 % `50%`"]),
                ("50% off", &["50 % `50%`"]),
                ("50 % off", &["50 % `50 %`"]),
                ("50 %!", &["50 % `50 %`"]),
                ("85°", &["85 deg `85°`"]),
                ("85°.", &["85 deg `85°`"]),
                ("85°…", &["85 deg `85°`"]),
            ],
        );
    }
}

#[test]
fn fractional_shifts_are_no_age() {
    for (language, queries) in [
        ("es", ["hace 1,5 meses", "en 1 1/2 años", "1,5 meses antes del 2026-07-01", "hace 1 1/2 días"]),
        ("nl", ["over 1,5 maand", "1,5 maand na 2026-07-01", "1,5 jaar geleden", "1 1/2 jaar geleden"]),
    ] {
        let analyzer = analyzer(language);
        for query in queries {
            let got = filters(&analyzer, query);
            assert!(got.iter().all(|s| s == "temporal"), "{language} {query}: {got:?}");
        }
    }
    check(
        "nl",
        &[
            ("over 1,5 jaar oud", &["1.5 years old `1,5 jaar oud`"]),
            ("1,5 jaar oud", &["1.5 years old `1,5 jaar oud`"]),
            ("1,5 kg", &["1.5 kg `1,5 kg`"]),
        ],
    );
}

#[test]
fn a_fraction_before_a_clock_unit_does_not_supply_a_date() {
    check("en", &[("in 5/6 hours", &[]), ("1/0 hours ago", &[]), ("1/3 hours ago and 4 kg", &["4 kg `4 kg`"])]);
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in ["in 5/6 hours", "1/0 hours ago", "1/3 hours ago and 4 kg"] {
            let plan = analyzer.analyze(query).unwrap();
            for filter in plan.filters {
                assert!(
                    !filter.surface.contains('/') || filter.surface.contains("hours"),
                    "{language} {query}: {filter:?}"
                );
            }
        }
        check(language, &[("1/3", &["temporal"]), ("12/31/2025 hours", &["temporal"]), ("4 kg", &["4 kg `4 kg`"])]);
    }
}

#[test]
fn a_clock_amount_outside_the_time_range_still_has_its_value() {
    check("en", &[("3000000.5 hours ago", &["3000000.5 hours `3000000.5 hours`"])]);
    for lang in ["en", "es"] {
        check(
            lang,
            &[
                ("3000000.5 hours", &["3000000.5 hours `3000000.5 hours`"]),
                ("3000000.5 hours and 4 kg", &["3000000.5 hours `3000000.5 hours`", "4 kg `4 kg`"]),
                ("5 hours ago", &["temporal"]),
                ("5 hours ago and 50% off", &["temporal", "50 % `50%`"]),
            ],
        );
    }
}

#[test]
fn an_unresolved_shift_does_not_give_an_age_for_any_of_its_parts() {
    check(
        "es",
        &[
            ("dentro de 1,5 meses", &[]),
            ("dentro de 1,5 años", &[]),
            ("1,5 meses a partir de hoy", &[]),
            ("1,5 meses a partir del lunes", &[]),
            ("hace 1,5 meses y 2 días", &[]),
            ("hace 1 año y 1,5 meses", &[]),
            ("en 1,5 meses y 2 días", &[]),
            ("hace dos años y 1,5 meses", &[]),
            ("hace 1,5 meses y 2 días, 3 años de edad", &["temporal"]),
            ("hace 1,5 meses y 5 kg/s", &["5 kg `5 kg`"]),
        ],
    );
    check(
        "nl",
        &[
            ("binnen 1,5 jaar", &[]),
            ("1,5 jaar en 3 maanden geleden", &[]),
            ("1,5 jaar en drie maanden geleden", &[]),
            ("1,5 jaar, 3 maanden en 4 dagen geleden", &[]),
            ("binnen 1,5 jaar en 5 kg", &["5 kg `5 kg`"]),
            ("binnen 1,5 jaar, 5 kg/s", &["5 kg `5 kg`"]),
        ],
    );
}

#[test]
fn age_evidence_belongs_to_the_matched_quantity() {
    check(
        "nl",
        &[
            ("5-jarige", &["5 years old `5-jarige`"]),
            ("5-jarige leeftijd", &["5 years old `5-jarige leeftijd`"]),
            ("1,5 jaar geleden en 1,5 jaar oud", &["1.5 years old `1,5 jaar oud`"]),
            ("1,5 jaar oud, 3 maanden geleden", &["1.5 years old `1,5 jaar oud`", "temporal"]),
            ("binnen 1,5 jaar; 2 jaar OUD", &["2 years old `2 jaar OUD`"]),
        ],
    );
    check(
        "es",
        &[
            ("tiene 1,5 años", &["temporal"]),
            ("3 años de edad", &["temporal"]),
            ("1 ano de edad", &["1 years old `1 ano`"]),
            ("1 ano, de edad", &[]),
            ("1 ano de edades", &[]),
        ],
    );
    check("en", &[("3 years old", &["3 years old `3 years old`"])]);
}

#[test]
fn italian_and_portuguese_age_markers_stay_with_their_own_amounts() {
    check(
        "it",
        &[
            ("tra 1,5 mesi", &[]),
            ("entro 1,5 anni", &[]),
            ("tra 1 anno e 2 mesi", &[]),
            ("1,5 mesi fa", &[]),
            ("tra 1,5 mesi, 2 anni di età", &["2 years old `2 anni di età`"]),
            ("3 anni DI ETÀ", &["3 years old `3 anni DI ETÀ`"]),
            ("3 anni di eta\u{300}", &["3 years old `3 anni di eta\u{300}`"]),
        ],
    );
    check(
        "pt",
        &[
            ("dentro de 1,5 meses", &[]),
            ("1,5 ano e 2 meses atrás", &["temporal"]),
            ("1 ano de idade", &["1 years old `1 ano`"]),
            ("1 ano. De idade", &[]),
            ("1 ano\nde idade", &[]),
        ],
    );
}

/// An English age rule that opens with its word (`age 87`, `aged 87`)
/// reads alone as it reads beside another quantity: the grammar step is
/// not skipped for it. A word that only looks like the opener, with no
/// number after it, stays free text.
#[test]
fn a_word_first_age_reads_alone_as_it_does_in_company() {
    check(
        "en",
        &[
            ("age 87", &["87 age `age 87`"]),
            ("aged 87", &["87 age `aged 87`"]),
            ("Age 87", &["87 age `Age 87`"]),
            ("people aged 87", &["87 age `aged 87`"]),
            ("5 kg and age 87", &["5 kg `5 kg`", "87 age `age 87`"]),
            ("aged 87 and 5 kg", &["87 age `aged 87`", "5 kg `5 kg`"]),
            ("age limit", &[]),
            ("aged cheese", &[]),
            ("the age of reason", &[]),
        ],
    );
}

/// A number past any age is no age after `age`: the year in `age 2024
/// report` keeps its own reading, as it has with no unit grammar.
#[test]
fn a_number_past_any_age_is_no_age() {
    check(
        "en",
        &[
            ("age 150", &["150 age `age 150`"]),
            ("age 151", &[]),
            ("age 2024 report", &["temporal"]),
            ("age 2024 report and 5 kg", &["temporal", "5 kg `5 kg`"]),
            ("aged 3000", &[]),
        ],
    );
}

/// `age` right after a word that makes it an era or a title is no
/// person's age: `ice age 2` and `dragon age 2` keep every word as text,
/// as they do with no unit grammar. An age after any other word (`new
/// age 3 toys` is a toy for a child of 3), after a clause break or
/// stated with `aged` still reads.
#[test]
fn an_era_or_a_title_before_age_is_no_age() {
    let english = analyzer("en");
    // The query, and its free text where that is not the query itself.
    for (query, text) in [
        ("ice age 2", None),
        ("Ice Age 2 release date", None),
        ("ice-age 2", Some("ice age 2")),
        ("stone age 3 tools", None),
        ("bronze age 2 sites", None),
        ("golden age 2", None),
        ("dragon age 2", None),
    ] {
        let plan = english.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        assert_eq!(plan.free_text, text.unwrap_or(query), "{query}");
    }
    check(
        "en",
        &[
            ("ice age 2 dvd and 5 kg", &["5 kg `5 kg`"]),
            ("watch ice age 2 tonight", &["temporal"]),
            ("drinking age 21", &["21 age `age 21`"]),
            ("patients age 65", &["65 age `age 65`"]),
            ("the age 30 crisis", &["30 age `age 30`"]),
            ("ice. Age 2", &["2 age `Age 2`"]),
            ("ice, age 2", &["2 age `age 2`"]),
            ("ice\nage 2", &["2 age `age 2`"]),
            ("ice - age 2", &["2 age `age 2`"]),
            ("ice aged 2", &["2 age `aged 2`"]),
            ("price age 2", &["2 age `age 2`"]),
            ("office age 2", &["2 age `age 2`"]),
            ("new age 3 toys", &["3 age `age 3`"]),
        ],
    );
}

/// A decimal digit outside ASCII is a digit to the unit grammar (`３ kg`
/// with a fullwidth three, `٣ kg` with an Arabic-Indic one), alone and
/// after another amount, and the filter keeps the query's own
/// characters. A superscript is no decimal digit.
#[test]
fn a_decimal_digit_outside_ascii_reads_as_its_ascii_twin() {
    for language in ["en", "es", "nl", "it", "pt"] {
        check(
            language,
            &[
                ("\u{ff13} kg", &["3 kg `\u{ff13} kg`"]),
                ("\u{0663} kg", &["3 kg `\u{0663} kg`"]),
                ("\u{ff13}kg", &["3 kg `\u{ff13}kg`"]),
                ("8\u{ff17} kg", &["87 kg `8\u{ff17} kg`"]),
                (
                    "\u{ff11}\u{ff12} km, \u{ff13} kg, 4 l",
                    &["12 km `\u{ff11}\u{ff12} km`", "3 kg `\u{ff13} kg`", "4 l `4 l`"],
                ),
                ("caf\u{e9} \u{ff13} kg, 4 l", &["3 kg `\u{ff13} kg`", "4 l `4 l`"]),
                ("\u{ff11}\u{ff10}\u{ff10}%", &["100 % `\u{ff11}\u{ff10}\u{ff10}%`"]),
                ("1 t/m \u{ff13} kg", &["3 kg `\u{ff13} kg`"]),
                ("\u{b3} kg", &[]),
            ],
        );
    }
    check("en", &[("age \u{ff18}\u{ff17}", &["87 age `age \u{ff18}\u{ff17}`"])]);
}

/// In a Spanish query a spelled half before `in` that joins a unit
/// before it with `y` is no inch: that `in` is the English word of a
/// mixed query (`3 km y medio in length`), so the quantity with the half
/// after its unit stays refused, as #4112 reads it. A half inch with no
/// `y` before it, or after a paragraph break, still reads.
#[test]
fn a_spanish_half_after_y_before_in_is_no_inch() {
    check(
        "es",
        &[
            ("3 km y medio in length", &[]),
            ("3 metros Y MEDIA IN length", &[]),
            ("3 km y\nmedio in length", &[]),
            ("3 metros y medio in length", &[]),
            ("3 km y\n\nmedio in", &["3 km `3 km`", "0.5 in `medio in`"]),
            ("medio in", &["0.5 in `medio in`"]),
            ("MEDIA IN", &["0.5 in `MEDIA IN`"]),
            ("cortar medio in", &["0.5 in `medio in`"]),
            ("media pulgada", &["0.5 in `media pulgada`"]),
            ("3 in", &["3 in `3 in`"]),
            ("3 metros y medio litro", &["3 m `3 metros`", "0.5 l `medio litro`"]),
        ],
    );
}
