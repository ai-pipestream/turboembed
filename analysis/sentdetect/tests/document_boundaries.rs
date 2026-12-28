//! Authored document-level checks. No whitespace normalization or model fallback.

use std::collections::{BTreeMap, BTreeSet};

use turbo_analysis::{Analyzer, Annotator, Document, Key, Span, ViewId};
use turbo_analysis_layers::Sentences;
use turbo_sentdetect::RuleSentenceDetector;

const GOLD: &str = include_str!("fixtures/document-boundaries.tsv");

type Range = (usize, usize);

struct Case<'a> {
    id: &'a str,
    lang: &'a str,
    bytes: Vec<Range>,
    utf16: Vec<Range>,
    scalars: Vec<Range>,
    text: &'a str,
}

fn parse_ranges(field: &str) -> Vec<Range> {
    field
        .split(',')
        .map(|range| {
            let (start, end) = range.split_once(':').unwrap();
            (start.parse().unwrap(), end.parse().unwrap())
        })
        .collect()
}

fn cases() -> Vec<Case<'static>> {
    let mut ids = BTreeSet::new();
    GOLD.lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let [id, lang, bytes, utf16, scalars, text]: [&str; 6] =
                line.splitn(6, '\t').collect::<Vec<_>>().try_into().expect("six TSV fields");
            assert!(ids.insert(id), "duplicate case {id}");
            Case {
                id,
                lang,
                bytes: parse_ranges(bytes),
                utf16: parse_ranges(utf16),
                scalars: parse_ranges(scalars),
                text,
            }
        })
        .collect()
}

#[test]
fn gold_spans_round_trip_in_every_unit() {
    for case in cases() {
        let bytes = case.text;
        let units: Vec<u16> = bytes.encode_utf16().collect();
        let scalars: Vec<char> = bytes.chars().collect();
        assert_eq!(case.bytes.len(), case.utf16.len(), "{}", case.id);
        assert_eq!(case.bytes.len(), case.scalars.len(), "{}", case.id);
        assert!(case.bytes.len() >= 2, "not a multi-sentence document: {}", case.id);
        let mut previous_end = 0;
        for ((&(b0, b1), &(u0, u1)), &(s0, s1)) in case.bytes.iter().zip(&case.utf16).zip(&case.scalars) {
            let source = &bytes[b0..b1];
            assert!(!source.is_empty() && source == source.trim(), "{}", case.id);
            assert!(bytes[previous_end..b0].chars().all(char::is_whitespace), "{}", case.id);
            previous_end = b1;
            // Prefix lengths fix position even when a substring repeats.
            assert_eq!(
                (bytes[..b0].encode_utf16().count(), bytes[..b1].encode_utf16().count()),
                (u0, u1),
                "{}",
                case.id
            );
            assert_eq!((bytes[..b0].chars().count(), bytes[..b1].chars().count()), (s0, s1), "{}", case.id);
            assert_eq!(String::from_utf16(&units[u0..u1]).unwrap(), source, "{}", case.id);
            assert_eq!(scalars[s0..s1].iter().collect::<String>(), source, "{}", case.id);
        }
        assert!(bytes[previous_end..].chars().all(char::is_whitespace), "{}", case.id);
    }
}

fn native_spans(case: &Case<'_>) -> Vec<Range> {
    let detector = RuleSentenceDetector::new(case.lang);
    let config = detector.config_hash();
    let analyzer = Analyzer::builder().add(detector).build().unwrap();
    let mut docs = [Document::new(case.text)];
    let result = analyzer.run(&mut docs);
    assert!(result.iter().all(Result::is_ok), "{}: {result:?}", case.id);
    let document = &docs[0];
    let provenance = document.provenance(Key::<Sentences>::DEFAULT.id()).unwrap();
    assert_eq!(provenance.annotator, "turbo-sentdetect:rules");
    assert_eq!(provenance.config, config);
    assert!(provenance.model.is_none());
    let spans = &document.get::<Sentences>().unwrap().spans;
    assert_eq!(spans.view(), ViewId::SOURCE);
    spans.iter().map(|(_, Span { start, end })| (start as usize, end as usize)).collect()
}

#[derive(Default)]
struct Totals {
    documents: usize,
    exact: usize,
    tp: usize,
    fp: usize,
    fn_: usize,
}

fn starts(spans: &[Range]) -> BTreeSet<usize> {
    // Do not give credit for the start of the first sentence.
    spans.iter().skip(1).map(|&(start, _)| start).collect()
}

fn metric(numerator: usize, denominator: usize) -> String {
    if denominator == 0 { "n/a".into() } else { format!("{:.4}", numerator as f64 / denominator as f64) }
}

fn native_rules_report() -> String {
    use std::fmt::Write;
    let mut per_language = BTreeMap::<&str, Totals>::new();
    let mut report = String::from("id\tlanguage\texact\tgold-utf8\trules-utf8\n");
    for case in cases() {
        let actual = native_spans(&case);
        let exact = actual == case.bytes;
        let expected = starts(&case.bytes);
        let found = starts(&actual);
        let total = per_language.entry(case.lang).or_default();
        total.documents += 1;
        total.exact += usize::from(exact);
        total.tp += expected.intersection(&found).count();
        total.fp += found.difference(&expected).count();
        total.fn_ += expected.difference(&found).count();
        writeln!(report, "{}\t{}\t{exact}\t{:?}\t{actual:?}", case.id, case.lang, case.bytes).unwrap();
    }
    report.push_str("\nlanguage\tdocs\texact\ttp\tfp\tfn\tprecision\trecall\tf1\texact-doc-rate\n");
    for (lang, t) in per_language {
        let precision = metric(t.tp, t.tp + t.fp);
        let recall = metric(t.tp, t.tp + t.fn_);
        let f1 = metric(2 * t.tp, 2 * t.tp + t.fp + t.fn_);
        let exact_rate = metric(t.exact, t.documents);
        writeln!(
            report,
            "{lang}\t{}\t{}\t{}\t{}\t{}\t{precision}\t{recall}\t{f1}\t{exact_rate}",
            t.documents, t.exact, t.tp, t.fp, t.fn_
        )
        .unwrap();
    }
    report
}

#[test]
fn rules_match_the_measured_document_baseline() {
    let report = native_rules_report();
    eprint!("{report}");
    assert_eq!(report, include_str!("fixtures/document-rules-baseline.tsv"));
}
