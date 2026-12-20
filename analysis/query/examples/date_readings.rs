//! Collect observations for analysis/query/eval/compare.py. The collector
//! receives only case IDs, languages and text, never the expected answers.
use std::io::{self, BufRead};

use turbo_analysis::{Span, ViewId};
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload};

fn position(span: Span) -> String {
    format!("{}:{}", span.start, span.end)
}

fn bound(value: Option<i64>) -> String {
    value.map_or_else(|| "_".to_owned(), |v| v.to_string())
}

fn main() {
    let lines: Vec<_> = io::stdin().lock().lines().map(Result::unwrap).collect();
    for (profile, document, query) in [
        ("en", TimeAnnotator::english(), TimeAnnotator::english_for_queries()),
        ("es", TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()),
        ("nl", TimeAnnotator::dutch(), TimeAnnotator::dutch_for_queries()),
    ] {
        for (month, day) in [(6, 30), (7, 14), (8, 1)] {
            let date = Date::new(2026, month, day).unwrap();
            let analyzer = OnePassQueryAnalyzer::builder()
                .with_default_language(profile)
                .with_reference_date(date)
                .build()
                .unwrap();
            for line in &lines {
                let mut parts = line.splitn(3, '\t');
                let id = parts.next().unwrap();
                let language = parts.next().unwrap();
                let text = parts.next().unwrap();
                let key = format!("{id}\t2026-{month:02}-{day:02}\t{profile}");
                if language == profile {
                    for (layer, grammar) in [("document", &document), ("query", &query)] {
                        let times = grammar.find(text, ViewId::SOURCE, Some(DateTime::midnight(date)));
                        let mut readings = Vec::new();
                        for (ix, span) in times.spans.iter() {
                            let t = times.get(ix);
                            let loc = position(span);
                            readings.push(format!(
                                "{loc}|{loc}|{:?}|{:?}|{},{}",
                                t.kind,
                                t.modifier.relation,
                                bound(t.start),
                                bound(t.end)
                            ));
                        }
                        println!("{key}\t{layer}\t{}\t", readings.join(";"));
                    }
                }

                let plan = analyzer.analyze(text).unwrap();
                let mut filters = Vec::new();
                for f in &plan.filters {
                    assert_eq!(f.surface, &text[f.span.range()]);
                    assert!(f.span.contains(f.value_span));
                    let value = match &f.payload {
                        StructuredFilterPayload::Temporal(t) => format!(
                            "{:?}|{:?}|{}{},{}{}",
                            t.kind,
                            f.comparison,
                            if t.start_inclusive { '[' } else { '(' },
                            bound(t.start_epoch_seconds),
                            bound(t.end_epoch_seconds),
                            if t.end_inclusive { ']' } else { ')' },
                        ),
                        StructuredFilterPayload::Money { raw, .. } => {
                            format!("Money|{:?}|{} {}", f.comparison, raw.decimal_text, raw.currency)
                        }
                        StructuredFilterPayload::Quantity { raw, .. } => {
                            format!("Quantity|{:?}|{} {}", f.comparison, raw.decimal_text, raw.unit)
                        }
                        // The corpus expects no place, glossary or entity.
                        StructuredFilterPayload::Place { .. } => format!("Place|{:?}|_", f.comparison),
                        StructuredFilterPayload::Glossary(_) => format!("Glossary|{:?}|_", f.comparison),
                        StructuredFilterPayload::Entity { .. } => format!("Entity|{:?}|_", f.comparison),
                    };
                    filters.push(format!("{}|{}|{value}", position(f.span), position(f.value_span)));
                }
                println!("{key}\tplanner\t{}\t{}", filters.join(";"), plan.free_text);
            }
        }
    }
}
