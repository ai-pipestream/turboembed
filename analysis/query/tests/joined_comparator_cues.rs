//! A comparator head joined into one token by an invisible separator
//! keeps its comparison and its head reaches the grammar whole.
//! `at<U+2060>least 3 days` reads Gte like the spaced form (the cue
//! table), and the duration-rule heads (`longer<U+2060>than`,
//! `later<U+2060>than`, `más<U+2060>de`) read Gt or Lt like their
//! spaced forms, each beside the day-end reading. The widening, the
//! window admission, and the duration connector all split joined words
//! through the shared cue_parts and head lists.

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
fn a_joined_duration_rule_head_reads_like_its_spaced_form() {
    use QueryComparisonOp::{Gt, Lt};
    let j = "\u{2060}";
    let b = "\u{feff}";
    for (text, surface, comparison) in [
        (format!("longer{j}than 3 days after the end of the day"), format!("longer{j}than 3 days"), Gt),
        (format!("longer{b}than 3 days after the end of the day"), format!("longer{b}than 3 days"), Gt),
        (format!("shorter{j}than 3 days after the end of the day"), format!("shorter{j}than 3 days"), Lt),
        (format!("later{j}than 3 days after the end of the day"), format!("later{j}than 3 days"), Gt),
        (format!("earlier{j}than 3 days after the end of the day"), format!("earlier{j}than 3 days"), Lt),
        (format!("más{j}de 3 days after the end of the day"), format!("más{j}de 3 days"), Gt),
        (format!("menos{j}de 3 days after the end of the day"), format!("menos{j}de 3 days"), Lt),
        (format!("mas{j}de 3 days from the end of the day"), format!("mas{j}de 3 days"), Gt),
    ] {
        let rows = temporal(&text);
        // Two readings: the headed duration and the day end beside it.
        assert_eq!(rows.len(), 2, "{text}: {rows:?}");
        assert_eq!(rows[0], (surface, comparison), "{text}: {rows:?}");
        assert!(rows[1].0.contains("end of the day"), "{text}: {rows:?}");
    }
}

#[test]
fn a_joined_duration_rule_head_keeps_its_comparison_after_a_word() {
    use QueryComparisonOp::{Gt, Gte, Lte};
    let j = "\u{2060}";
    // The independent-review BLOCK rows: a word before the joined head
    // over plain whitespace must not silence it, an intensifier inside
    // the token keeps the head at its tail, and a head glued to its
    // value reads like the spaced form. Each row keeps the day-end
    // reading beside it, and the negated single tokens keep their cue
    // reading.
    for (text, surface, comparison) in [
        (format!("wait longer{j}than 3 days after the end of the day"), format!("longer{j}than 3 days"), Gt),
        (format!("the longer{j}than 3 days after the end of the day"), format!("longer{j}than 3 days"), Gt),
        (format!("much{j}longer{j}than 3 days after the end of the day"), format!("longer{j}than 3 days"), Gt),
        (format!("longer{j}than{j}3 days after the end of the day"), format!("longer{j}than{j}3 days"), Gt),
        (format!("no{j}less{j}than 3 days after the end of the day"), format!("no{j}less{j}than 3 days"), Gte),
        (format!("no{j}more{j}than 3 days after the end of the day"), format!("no{j}more{j}than 3 days"), Lte),
    ] {
        let rows = temporal(&text);
        assert_eq!(rows.len(), 2, "{text}: {rows:?}");
        assert_eq!(rows[0], (surface, comparison), "{text}: {rows:?}");
        assert!(rows[1].0.contains("end of the day"), "{text}: {rows:?}");
    }
    // A paragraph break before the joined head keeps the Gt reading,
    // and the spaced control beside a leading word is unchanged.
    for (text, surface) in [
        (format!("wait\n\nlonger{j}than 3 days after the end of the day"), format!("longer{j}than 3 days")),
        ("wait longer than 3 days after the end of the day".to_owned(), "longer than 3 days".to_owned()),
    ] {
        let rows = temporal(&text);
        assert_eq!(rows.len(), 2, "{text}: {rows:?}");
        assert_eq!(rows[0], (surface, Gt), "{text}: {rows:?}");
        assert!(rows[1].0.contains("end of the day"), "{text}: {rows:?}");
    }
}

#[test]
fn spaced_negated_prose_and_other_joins_keep_their_readings() {
    use QueryComparisonOp::{Eq, Gt, Gte, Lte, Range};
    let j = "\u{2060}";
    for (text, surface, comparison) in [
        ("at least 3 days from the end of the day".to_owned(), "at least 3 days".to_owned(), Gte),
        ("over 3 days from the end of the day".to_owned(), "over 3 days".to_owned(), Gt),
        ("longer than 3 days after the end of the day".to_owned(), "longer than 3 days".to_owned(), Gt),
        (format!("no{j}less than 3 days from the end of the day"), format!("no{j}less than 3 days"), Gte),
        (format!("not{j}over 3 days from the end of the day"), format!("not{j}over 3 days"), Lte),
        (format!("at{j}last 3 days from the end of the day"), "3 days from the end of the day".to_owned(), Range),
        // A hyphen splits the token and U+200B keeps the base reading.
        ("longer-than 3 days after the end of the day".to_owned(), "3 days".to_owned(), Eq),
        ("longer\u{200b}than 3 days after the end of the day".to_owned(), "3 days".to_owned(), Eq),
    ] {
        let rows = temporal(&text);
        assert_eq!(rows.first(), Some(&(surface, comparison)), "{text}: {rows:?}");
    }
    // The pinned newline behavior: a line break breaks the comparison.
    let plan = analyzer().analyze("under\n\n$50").unwrap();
    assert_eq!(plan.filters.len(), 1, "{:?}", plan.filters);
    assert_eq!(plan.filters[0].comparison, Eq, "{:?}", plan.filters);
}

#[test]
fn a_joined_negation_keeps_its_polarity_and_source_case() {
    use QueryComparisonOp::{Gte, Lte};
    for join in ["\u{2060}", "\u{feff}"] {
        for (words, comparison) in [(["NO", "LESS", "THAN"], Gte), (["No", "MoRe", "THAN"], Lte)] {
            let head = words.join(join);
            let surface = format!("{head} 3 days");
            let text = format!("{surface} after the end of the day");
            assert_eq!(temporal(&text).first(), Some(&(surface, comparison)), "{text}");
        }
    }
}
