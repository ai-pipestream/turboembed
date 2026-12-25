//! Collect observations for analysis/query/eval/compare.py. The collector
//! receives only case IDs, languages and text, never the expected answers.
use std::io::{self, BufRead, Write};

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
    observe(&lines, &mut io::stdout().lock());
}

/// Writes every observation of `lines`, each a case ID, a language and a
/// text with tabs between them.
fn observe(lines: &[String], out: &mut impl Write) {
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
            for line in lines {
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
                        writeln!(out, "{key}\t{layer}\t{}\t", readings.join(";")).unwrap();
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
                writeln!(out, "{key}\tplanner\t{}\t{}", filters.join(";"), plan.free_text).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::observe;

    /// The reviewed labels. The tests read the ID, language and text of a
    /// row and never its expected readings.
    const LABELS: &str = include_str!("../../grammar/eval/date_ranges.tsv");
    /// What this collector wrote for six cases that every profile reads as
    /// labelled. The scorer's own tests read the same file.
    const GOLDEN: &str = include_str!("../eval/golden.tsv");

    /// A renamed kind or relation, a moved field or a changed bound would
    /// otherwise reach the scorer as a missed label on both revisions, so a
    /// change of format would read as a change of score.
    #[test]
    fn the_collector_still_writes_the_golden_lines() {
        let ids: BTreeSet<&str> = GOLDEN.lines().map(|line| line.split('\t').next().unwrap()).collect();
        assert_eq!(ids.len(), 6);
        let inputs: Vec<String> = LABELS
            .lines()
            .skip(1)
            .map(|row| row.split('\t').collect::<Vec<_>>())
            .filter(|row| ids.contains(row[0]))
            .map(|row| format!("{}\t{}\t{}", row[0], row[2], row[4]))
            .collect();
        assert_eq!(inputs.len(), ids.len());
        let mut out = Vec::new();
        observe(&inputs, &mut out);
        let written = String::from_utf8(out).unwrap();
        let (written, golden): (Vec<_>, Vec<_>) = (written.lines().collect(), GOLDEN.lines().collect());
        assert_eq!(written.len(), golden.len());
        for (written, golden) in written.iter().zip(&golden) {
            assert_eq!(written, golden);
        }
    }

    /// The labels were reviewed and frozen before any reading was collected,
    /// and the README's comparison is for these rows. The hash is of each
    /// line and a line feed, so a checkout's line endings do not move it.
    #[test]
    fn the_labels_are_the_reviewed_rows() {
        let mut hash = turbo_analysis::Fnv1a::new();
        for line in LABELS.lines() {
            hash.bytes(line.as_bytes()).u8(b'\n');
        }
        assert_eq!(LABELS.lines().count(), 58);
        assert_eq!(
            hash.finish(),
            0x981c687fe12d23c3,
            "analysis/grammar/eval/date_ranges.tsv changed. Its labels are frozen: a new or \
             changed row needs its own review before any reading is collected, then a new \
             comparison in analysis/query/eval/README.md and this value."
        );
    }
}
