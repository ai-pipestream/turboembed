// The three paths a time reading is held on: `OnePassQueryAnalyzer`,
// `QueryAnalysisProfile` and the document annotator. Included by the
// tests that pin one row on all three. Reference: 2026-07-14.

use turbo_analysis::ViewId;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

/// The filters of one query API and the free text it leaves.
type Reading<'a> = (&'a [&'a str], &'a str);
/// A text, what `OnePassQueryAnalyzer` and `QueryAnalysisProfile` read in
/// it, and the document annotator's readings.
type Row<'a> = (&'a str, Reading<'a>, Reading<'a>, &'a [&'a str]);

/// What the three paths read: the one-pass filters as
/// `surface|comparison|value`, the profile's as `surface|value`, each
/// with its free text, and the document's as `surface|relation|timex`.
/// A temporal value is its timex, an amount its number and unit.
struct Paths {
    one_pass: OnePassQueryAnalyzer,
    profile: QueryAnalysisProfile,
    document: TimeAnnotator,
}

impl Paths {
    fn new(language: &str) -> Self {
        let day = Date::new(2026, 7, 14).unwrap();
        Self {
            one_pass: OnePassQueryAnalyzer::builder()
                .with_default_language(language)
                .with_reference_date(day)
                .build()
                .unwrap(),
            profile: QueryAnalysisProfile::builder()
                .with_default_language(language)
                .with_reference_date(day)
                .build()
                .unwrap(),
            document: if language == "es" { TimeAnnotator::spanish() } else { TimeAnnotator::english() },
        }
    }

    fn one_pass(&self, text: &str) -> (Vec<String>, String) {
        let plan = self.one_pass.analyze(text).unwrap();
        let filters = plan.filters.iter().map(|f| {
            let value = match &f.payload {
                StructuredFilterPayload::Temporal(t) => t.value_text.clone(),
                StructuredFilterPayload::Money { raw, .. } => format!("{} {:?}", raw.decimal_text, raw.currency),
                StructuredFilterPayload::Quantity { raw, .. } => format!("{} {}", raw.decimal_text, raw.unit),
                _ => "?".to_owned(),
            };
            format!("{}|{:?}|{value}", f.surface, f.comparison)
        });
        (filters.collect(), plan.free_text)
    }

    fn profile(&self, text: &str) -> (Vec<String>, String) {
        let analysis = self.profile.analyze(text).unwrap();
        let filters = analysis.filters.iter().map(|f| {
            let value = match &f.kind {
                FilterKind::Temporal(t) => t.value_text.clone(),
                FilterKind::Money(raw) => format!("{} {:?}", raw.decimal_text, raw.currency),
                FilterKind::Quantity(raw) => format!("{} {}", raw.decimal_text, raw.unit),
                _ => "?".to_owned(),
            };
            format!("{}|{value}", f.surface)
        });
        (filters.collect(), analysis.free_text)
    }

    fn document(&self, text: &str) -> Vec<String> {
        let reference = DateTime::parse("2026-07-14T00:00").unwrap();
        let times = self.document.find(text, ViewId::SOURCE, Some(reference));
        times
            .spans
            .iter()
            .map(|(i, span)| {
                let time = times.get(i);
                format!("{}|{:?}|{}", &text[span.range()], time.modifier.relation, time.timex)
            })
            .collect()
    }
}

fn owned(reading: Reading<'_>) -> (Vec<String>, String) {
    (reading.0.iter().map(|f| (*f).to_owned()).collect(), reading.1.to_owned())
}

/// Every row reads as listed on all three paths; each miss is shown
/// with what the paths gave.
fn check(language: &str, rows: &[Row<'_>]) {
    let paths = Paths::new(language);
    let mut misses = Vec::new();
    for &(text, one_pass, profile, document) in rows {
        let got = (paths.one_pass(text), paths.profile(text), paths.document(text));
        let want = (owned(one_pass), owned(profile), document.iter().map(|d| (*d).to_owned()).collect::<Vec<_>>());
        if got != want {
            misses.push(format!("{text:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{} wrong:\n{}", misses.len(), misses.join("\n"));
}
