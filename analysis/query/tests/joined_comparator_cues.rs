//! A comparator head joined into one token by an invisible separator
//! keeps its comparison: `at<U+2060>least 3 days` reads Gte like the
//! spaced form, `over<U+2060>3 days` reads Gt, at either gap and both.
//! The widening path splits the joined token through the shared
//! cue_parts, as the negated path and the window admission already do.

use turbo_analysis_layers::Date;
use turbo_query::{OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

/// (surface, comparison) of the temporal filters.
fn temporal(text: &str) -> Vec<(String, QueryComparisonOp)> {
    let plan = analyzer().analyze(text).unwrap();
    plan.filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(_) => Some((f.surface.clone(), f.comparison)),
            _ => None,
        })
        .collect()
}

#[test]
fn a_joined_comparator_head_keeps_its_comparison() {
    use QueryComparisonOp::{Gt, Gte};
    let j = "\u{2060}";
    let b = "\u{feff}";
    for (text, surface, comparison) in [
        (format!("at{j}least 3 days from the end of the day"), format!("at{j}least 3 days"), Gte),
        (format!("at{b}least 3 days from the end of the day"), format!("at{b}least 3 days"), Gte),
        (format!("over{j}3 days from the end of the day"), format!("over{j}3 days"), Gt),
        (format!("over{b}3 days from the end of the day"), format!("over{b}3 days"), Gt),
        (format!("at{j}least{j}3 days from the end of the day"), format!("at{j}least{j}3 days"), Gte),
        (format!("at{b}least{b}3 days from the end of the day"), format!("at{b}least{b}3 days"), Gte),
        (format!("at{j}least{j}{j}3 days from the end of the day"), format!("at{j}least{j}{j}3 days"), Gte),
    ] {
        let rows = temporal(&text);
        assert_eq!(rows.first(), Some(&(surface, comparison)), "{text}: {rows:?}");
    }
}

#[test]
fn spaced_negated_and_prose_controls_keep_their_readings() {
    use QueryComparisonOp::{Gt, Gte, Lte, Range};
    let j = "\u{2060}";
    for (text, surface, comparison) in [
        ("at least 3 days from the end of the day".to_owned(), "at least 3 days".to_owned(), Gte),
        ("over 3 days from the end of the day".to_owned(), "over 3 days".to_owned(), Gt),
        (format!("no{j}less than 3 days from the end of the day"), format!("no{j}less than 3 days"), Gte),
        (format!("not{j}over 3 days from the end of the day"), format!("not{j}over 3 days"), Lte),
        (format!("at{j}last 3 days from the end of the day"), "3 days from the end of the day".to_owned(), Range),
    ] {
        let rows = temporal(&text);
        assert_eq!(rows.first(), Some(&(surface, comparison)), "{text}: {rows:?}");
    }
}
