//! The metric abbreviations whose capitalised forms mean something else
//! (`DM` Deutsche Mark, `NM` nautical mile, `CL` Chile) are units only in
//! lowercase, in every unit grammar that has them.

use turbo_grammar::{
    DUTCH_UNITS, ENGLISH_UNITS, Grammar, ITALIAN_UNITS, Output, PORTUGUESE_UNITS, Parser, SPANISH_UNITS, Value,
};

const GRAMMARS: [(&str, &dyn Grammar); 5] = [
    ("en", &ENGLISH_UNITS),
    ("es", &SPANISH_UNITS),
    ("nl", &DUTCH_UNITS),
    ("it", &ITALIAN_UNITS),
    ("pt", &PORTUGUESE_UNITS),
];

/// Each selected quantity as `span = value symbol`.
fn quantities(grammar: &'static dyn Grammar, text: &str) -> Vec<String> {
    let mut parser = Parser::new(grammar);
    parser.parse(text);
    let mut out = Vec::new();
    parser.select(text, Output::Quantity, &mut out);
    out.iter()
        .map(|m| {
            let span = &text[m.start as usize..m.end as usize];
            match m.value {
                Value::Quantity(q) => format!("{span} = {} {}", q.value(), q.unit().symbol()),
                v => format!("{span} = {v:?}"),
            }
        })
        .collect()
}

#[test]
fn a_capitalised_abbreviation_is_no_unit() {
    for (lang, grammar) in GRAMMARS {
        for text in [
            "5 HM", "5 Hm", "5 DAM", "5 Dam", "5 DM", "5 Dm", "5 NM", "5 Nm", "5 DL", "5 Dl", "5 CL", "5 Cl", "5 RAD",
            "5 Rad", "5 DM2", "5 NM/h",
        ] {
            assert_eq!(quantities(grammar, text), Vec::<String>::new(), "{lang}: {text}");
        }
    }
}

#[test]
fn the_lowercase_abbreviations_keep_their_units() {
    for (lang, grammar) in GRAMMARS {
        for (text, quantity) in [
            ("5 hm", "5 hm = 5 hm"),
            ("5 dam", "5 dam = 5 dam"),
            ("5 dm", "5 dm = 5 dm"),
            ("5 dm2", "5 dm2 = 5 dm²"),
            ("5 nm", "5 nm = 5 nm"),
            ("5 dl", "5 dl = 5 dl"),
            ("5 cl", "5 cl = 5 cl"),
            ("5 rad", "5 rad = 5 rad"),
            ("5 KM", "5 KM = 5 km"),
            ("5 CM", "5 CM = 5 cm"),
            ("5 ML", "5 ML = 5 ml"),
            ("5 MG", "5 MG = 5 mg"),
        ] {
            assert_eq!(quantities(grammar, text), [quantity], "{lang}: {text}");
        }
    }
}

/// The SI writes the litre `l` or `L`, so `dL` and `cL` (`g/dL` in a
/// clinical result) are the decilitre and centilitre; only a capital
/// prefix letter (`DL`, `Dl`, `CL`, `Cl`) is refused. English still
/// refuses any capital in `dl` and `cl`.
#[test]
fn a_capital_litre_letter_keeps_the_unit() {
    for (lang, grammar) in &GRAMMARS[1..] {
        for (text, quantity) in [("5 dL", "5 dL = 5 dl"), ("75 cL", "75 cL = 75 cl")] {
            assert_eq!(quantities(*grammar, text), [quantity], "{lang}: {text}");
        }
    }
    for text in ["5 dL", "75 cL"] {
        assert!(quantities(&ENGLISH_UNITS, text).is_empty(), "en: {text}");
    }
}
