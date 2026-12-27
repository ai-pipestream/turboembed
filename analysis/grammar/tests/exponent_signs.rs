//! A run of punctuation must not put every substring into the chart (#5122).
use turbo_analysis::ViewId;
use turbo_grammar::{
    DUTCH, DUTCH_TIMES, DUTCH_UNITS, ENGLISH, ENGLISH_TIMES, ENGLISH_UNITS, Grammar, Output, Parser, SPANISH,
    SPANISH_TIMES, SPANISH_UNITS, TimeAnnotator,
};

const GRAMMARS: [&dyn Grammar; 9] = [
    &ENGLISH_TIMES,
    &SPANISH_TIMES,
    &DUTCH_TIMES,
    &ENGLISH,
    &SPANISH,
    &DUTCH,
    &ENGLISH_UNITS,
    &SPANISH_UNITS,
    &DUTCH_UNITS,
];

#[test]
fn sign_runs_take_linear_chart_space() {
    for grammar in GRAMMARS {
        let mut parser = Parser::new(grammar);
        for signs in ["-".repeat(128), "+".repeat(128), "-++-".repeat(32)] {
            for text in [signs.clone(), format!("2e{signs}"), format!("2e{signs}3")] {
                parser.parse(&text);
                let nodes = parser.chart().nodes.len();
                assert!(nodes < 4 * text.len(), "{}: {nodes} nodes for {} bytes", grammar.name(), text.len());
            }
        }
    }
}

#[test]
fn signs_keep_parity_glue_and_the_full_exponent_span() {
    for grammar in [&ENGLISH as &dyn Grammar, &SPANISH, &DUTCH] {
        let mut parser = Parser::new(grammar);
        for (text, expected) in [("2e+-+3", "0.002"), ("2^--+3", "8"), ("2E--3", "2000")] {
            parser.parse(text);
            let mut out = Vec::new();
            parser.select(text, Output::Number, &mut out);
            assert_eq!(out.len(), 1, "{}: {text}", grammar.name());
            assert_eq!((out[0].start, out[0].end), (0, text.len() as u32));
            assert_eq!(out[0].value.num().unwrap().value.to_string(), expected);
        }
        for text in ["2e- -3", "2e-- 3", "2^ --3"] {
            parser.parse(text);
            let mut out = Vec::new();
            parser.select(text, Output::Number, &mut out);
            assert!(!out.iter().any(|m| m.start == 0 && m.end == text.len() as u32));
        }
    }
}

#[test]
fn punctuation_keeps_the_offsets_of_real_times() {
    let at = TimeAnnotator::english();
    let text = format!("café 2026-07-14 {} 9am to 11am", "-".repeat(128));
    let found = at.find(&text, ViewId::SOURCE, None);
    let spans: Vec<_> = found.spans.iter().map(|(_, span)| &text[span.range()]).collect();
    assert_eq!(spans, ["2026-07-14", "9am to 11am"]);
}
