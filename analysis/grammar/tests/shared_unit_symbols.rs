//! What a query needs of the unit grammars once they are its one reader of
//! quantities (#4119):
//!
//! - every symbol of the shared default unit set reads in every unit
//!   grammar, as the unit [`Unit::from_symbol`] gives it;
//! - a symbol whose SI prefix is told by its case reads only as written
//!   in that table (`MW`, never `mW`);
//! - [`GrammarAnnotator::find_quantities`] gives the layer the full step
//!   writes under [`GRAMMAR_PERCENTS`].

use std::path::PathBuf;

use serde::Deserialize;
use turbo_analysis::{Analyzer, Document, Ix, Layer, ViewId};
use turbo_analysis_layers::unit::{DEFAULT_UNITS, Unit};
use turbo_analysis_layers::{Numbers, Quantities};
use turbo_grammar::{GRAMMAR_PERCENTS, GrammarAnnotator};

fn grammars() -> [(&'static str, GrammarAnnotator); 5] {
    [
        ("English", GrammarAnnotator::english()),
        ("Spanish", GrammarAnnotator::spanish()),
        ("Dutch", GrammarAnnotator::dutch()),
        ("Italian", GrammarAnnotator::italian()),
        ("Portuguese", GrammarAnnotator::portuguese()),
    ]
}

/// Each quantity as `span = value symbol`.
fn quantities(text: &str, q: &Quantities) -> Vec<String> {
    (0..q.len())
        .map(|i| {
            let ix = Ix::new(i as u32);
            format!("{} = {} {}", &text[q.spans.get(ix).range()], q.value(ix).to_plain_string(), q.unit(ix))
        })
        .collect()
}

#[test]
fn every_default_symbol_reads_in_every_unit_grammar() {
    // `min` and `hr` after an amount are a span of time, which the time
    // grammars read.
    let symbols = DEFAULT_UNITS.iter().filter(|s| !matches!(**s, "min" | "hr"));
    for (lang, grammar) in grammars() {
        for symbol in symbols.clone() {
            let text = format!("5 {symbol}");
            let unit = Unit::from_symbol(symbol).unwrap();
            let mut written = String::new();
            unit.write_symbol(&mut written);
            let found = grammar.find_quantities(&text, ViewId::SOURCE).unwrap();
            assert_eq!(quantities(&text, &found), [format!("{text} = 5 {written}")], "{lang}: {text}");
        }
    }
}

#[test]
fn a_symbol_whose_case_tells_its_prefix_reads_only_as_written() {
    for (lang, grammar) in grammars() {
        for text in ["5 mW", "5 Mw", "5 KW", "5 kw", "5 KWH", "5 kwh", "5 MS", "5 NS", "5 mhz", "5 GHZ", "5 hz"] {
            let found = grammar.find_quantities(text, ViewId::SOURCE).unwrap();
            assert_eq!(quantities(text, &found), Vec::<String>::new(), "{lang}: {text}");
        }
        for (text, want) in [("5 MW", "5 MW = 5 MW"), ("5 kWh", "5 kWh = 5 kWh"), ("2.5GHz", "2.5GHz = 2.5 GHz")] {
            let found = grammar.find_quantities(text, ViewId::SOURCE).unwrap();
            assert_eq!(quantities(text, &found), [want], "{lang}: {text}");
        }
    }
}

#[derive(Deserialize)]
struct Case {
    #[serde(rename = "Input")]
    input: String,
}

/// The inputs of every Recognizers-Text specification file of `lang`.
fn inputs(lang: &str) -> Vec<String> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/recognizers-text").join(lang);
    let mut files = Vec::new();
    for kind in std::fs::read_dir(&dir).unwrap() {
        for file in std::fs::read_dir(kind.unwrap().path()).unwrap() {
            files.push(file.unwrap().path());
        }
    }
    files.sort();
    let mut out = Vec::new();
    for file in files {
        let cases: Vec<Case> =
            serde_json::from_str(std::fs::read_to_string(&file).unwrap().trim_start_matches('\u{feff}')).unwrap();
        out.extend(cases.into_iter().map(|c| c.input));
    }
    out
}

#[test]
fn quantities_alone_are_the_full_steps() {
    for ((lang, grammar), (_, step)) in grammars().into_iter().zip(grammars()) {
        // The Dutch step fails the whole document on `nulde` (#4184).
        let texts: Vec<String> = inputs(lang).into_iter().filter(|t| !(lang == "Dutch" && t == "nulde")).collect();
        assert!(texts.len() > 100, "{lang}: {} inputs", texts.len());
        let mut read = 0usize;
        let mut docs: Vec<Document> = texts.iter().map(|t| Document::new(t.as_str())).collect();
        let analyzer = Analyzer::builder().step(step.bound()).build().unwrap();
        let results = analyzer.run(&mut docs);
        let failed: Vec<_> = results.iter().zip(&texts).filter(|(r, _)| r.is_err()).map(|(r, t)| (t, r)).collect();
        assert!(failed.is_empty(), "{lang}: {failed:?}");
        for (text, doc) in texts.iter().zip(&docs) {
            let alone = grammar.find_quantities(text, ViewId::SOURCE).unwrap();
            let full = doc.get_key(&GRAMMAR_PERCENTS).unwrap();
            assert_eq!(quantities(text, &alone), quantities(text, full), "{lang}: {text}");
            read += usize::from(!alone.is_empty());
        }
        assert!(read > 0, "{lang}: no input with a quantity");
    }
}

#[test]
fn documents_keep_lowercase_bits_and_uppercase_bytes() {
    for (lang, grammar) in grammars() {
        for (text, want) in
            [("5 mb", "5 mb = 5 Mbit"), ("5 MB", "5 MB = 5 MB"), ("5 Gb", "5 Gb = 5 Gbit"), ("5 GB", "5 GB = 5 GB")]
        {
            let found = grammar.find(text, ViewId::SOURCE);
            assert_eq!(quantities(text, &found.quantities), [want], "{lang}: {text}");
        }
    }
}

#[test]
fn percent_sign_is_read_in_all_five_unit_grammars() {
    for (lang, grammar) in grammars() {
        for (text, want) in [("50% off", "50% = 50 %"), ("100%, guaranteed", "100% = 100 %"), ("50 %!", "50 % = 50 %")]
        {
            let found = grammar.find(text, ViewId::SOURCE);
            assert_eq!(quantities(text, &found.percents), [want], "{lang}: {text}");
            let found = grammar.find_quantities(text, ViewId::SOURCE).unwrap();
            assert_eq!(quantities(text, &found), [want], "{lang}: {text}");
        }
    }
}

/// Each number as `span = value`.
fn numbers(text: &str, n: &Numbers) -> Vec<String> {
    n.spans.iter().map(|(ix, span)| format!("{} = {}", &text[span.range()], n.value(ix).to_plain_string())).collect()
}

/// A bare `K` before a unit is the thousands of that unit's amount, and
/// the number output reads the amount the quantity reads. The word after
/// the `K` is a unit under the spelling rule of the unit itself: a symbol
/// of the shared table only as written there (`kHz`, never `khz`), and
/// the Spanish tonne only with a lowercase letter (`TM` is the trademark
/// sign). With no unit after it the `K` is kelvin, and the number is the
/// amount alone.
#[test]
fn the_number_before_a_bare_k_reads_the_amount_its_quantity_reads() {
    let check = |lang: &str, grammar: &GrammarAnnotator, text: &str, number: &str, quantity: &str| {
        let found = grammar.find(text, ViewId::SOURCE);
        assert_eq!(
            (numbers(text, &found.numbers), quantities(text, &found.quantities)),
            (vec![number.to_owned()], vec![quantity.to_owned()]),
            "{lang}: {text}"
        );
    };
    for (lang, grammar) in grammars() {
        if !matches!(lang, "Spanish" | "Italian" | "Portuguese") {
            continue;
        }
        for (text, number, quantity) in [
            ("temperatura de 300 K kHz", "300 K = 300000", "300 K kHz = 300000 kHz"),
            ("temperatura de 300 K MW", "300 K = 300000", "300 K MW = 300000 MW"),
            ("temperatura de 300 K Hz", "300 K = 300000", "300 K Hz = 300000 Hz"),
            ("temperatura de 300 K kg", "300 K = 300000", "300 K kg = 300000 kg"),
            ("temperatura de 300 K khz", "300 = 300", "300 K = 300 K"),
            ("temperatura de 300 K mw", "300 = 300", "300 K = 300 K"),
            ("temperatura de 300 K", "300 = 300", "300 K = 300 K"),
        ] {
            check(lang, &grammar, text, number, quantity);
        }
    }
    let spanish = GrammarAnnotator::spanish();
    for (text, number, quantity) in [
        ("la temperatura es de 300 K TM", "300 = 300", "300 K = 300 K"),
        ("la temperatura es de 300 K Tm", "300 K = 300000", "300 K Tm = 300000 t"),
        ("la temperatura es de 300 K tm", "300 K = 300000", "300 K tm = 300000 t"),
    ] {
        check("Spanish", &spanish, text, number, quantity);
    }
}
