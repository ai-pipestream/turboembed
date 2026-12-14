//! A zero ordinal names no position counted from the start, so no
//! grammar reads one, and a document holding one keeps its layers.
use turbo_analysis::{Analyzer, Document, Ix, Layer};
use turbo_analysis_layers::Ordinals;
use turbo_grammar::annotator::GrammarAnnotator;

/// A document's ordinals as (surface, base, offset), or the step's error.
type Read = Result<Vec<(String, String, i64)>, String>;
type Language = (fn() -> GrammarAnnotator, &'static [&'static str]);

/// Each text's ordinals.
fn ordinals(annotator: fn() -> GrammarAnnotator, texts: &[&str]) -> Vec<Read> {
    let analyzer = Analyzer::builder().step(annotator().bound()).build().unwrap();
    let mut docs: Vec<Document> = texts.iter().map(|t| Document::new(*t)).collect();
    let results = analyzer.run(&mut docs);
    results
        .iter()
        .zip(&docs)
        .map(|(r, d)| {
            r.as_ref().map_err(|e| format!("{e:?}"))?;
            let o = d.get::<Ordinals>().expect("the grammar writes the ordinals");
            Ok((0..o.len())
                .map(|i| {
                    let m = o.get(Ix::new(i as u32));
                    (d.source()[m.span.range()].to_string(), m.base.name().to_string(), m.offset)
                })
                .collect())
        })
        .collect()
}

fn start(surface: &str, offset: i64) -> Read {
    Ok(vec![(surface.to_string(), "start".to_string(), offset)])
}

#[test]
fn dutch_zero_ordinals_are_refused_and_the_document_keeps_its_layers() {
    let zeros = [
        "nulde",
        "Nulde",
        "NULDE",
        "de nulde keer",
        "een nulde",
        "honderd nulde",
        "0e",
        "0de",
        "00e",
        "de 0e keer",
        "de 0de\nkeer",
        "de 0e, keer",
    ];
    for (text, got) in zeros.iter().zip(ordinals(GrammarAnnotator::dutch, &zeros)) {
        assert_eq!(got, Ok(vec![]), "{text:?}");
    }
    let kept = ["eerste", "1e", "1ste", "2de", "10e", "100ste", "honderdste", "de 0e keer en de 2de"];
    let got = ordinals(GrammarAnnotator::dutch, &kept);
    assert_eq!(got[0], start("eerste", 1));
    assert_eq!(got[1], start("1e", 1));
    assert_eq!(got[2], start("1ste", 1));
    assert_eq!(got[3], start("2de", 2));
    assert_eq!(got[4], start("10e", 10));
    assert_eq!(got[5], start("100ste", 100));
    assert_eq!(got[6], start("honderdste", 100));
    assert_eq!(got[7], start("2de", 2));
}

/// English, Spanish, Italian and Portuguese read no zero ordinal either.
#[test]
fn other_languages_read_no_zero_ordinal() {
    let cases: [Language; 4] = [
        (GrammarAnnotator::english, &["zeroth", "the zeroth time", "0th", "00th", "the 0th row"]),
        (GrammarAnnotator::spanish, &["cero", "0º", "0.º", "0ª", "0o", "el 0º lugar"]),
        (GrammarAnnotator::italian, &["0º", "0°", "0o", "0a"]),
        (GrammarAnnotator::portuguese, &["0º", "0ª", "0o", "0.º"]),
    ];
    for (annotator, texts) in cases {
        for (text, got) in texts.iter().zip(ordinals(annotator, texts)) {
            assert_eq!(got, Ok(vec![]), "{text:?}");
        }
    }
}
