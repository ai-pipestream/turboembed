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
fn an_unrecognized_joined_than_head_stays_two_readings() {
    use QueryComparisonOp::{Eq, Gte};
    let j = "\u{2060}";
    let b = "\u{feff}";
    let w = "\u{200b}";
    // A joined head the cue table and the duration lists do not know
    // (`sooner`, `rather`, `other` + `than`) keeps both readings the
    // spaced form keeps: the plain duration beside the day end. Every
    // invisible separator reads like whitespace; a `no` before the
    // joined head does not change it. The joined head is not turned
    // into a comparison: the first reading is the plain `3 days`.
    for (text, free) in [
        (format!("sooner{j}than 3 days after the end of the day"), format!("sooner{j}than")),
        (format!("sooner{b}than 3 days after the end of the day"), format!("sooner{b}than")),
        (format!("sooner{w}than 3 days after the end of the day"), "sooner".to_owned()),
        (format!("rather{j}than 3 days after the end of the day"), format!("rather{j}than")),
        (format!("rather{b}than 3 days after the end of the day"), format!("rather{b}than")),
        (format!("other{j}than 3 days after the end of the day"), format!("other{j}than")),
        (format!("no sooner{j}than 3 days after the end of the day"), format!("no sooner{j}than")),
        ("sooner than 3 days after the end of the day".to_owned(), "sooner".to_owned()),
        ("rather than 3 days after the end of the day".to_owned(), "rather".to_owned()),
        ("other than 3 days after the end of the day".to_owned(), String::new()),
        ("no sooner than 3 days after the end of the day".to_owned(), "no sooner".to_owned()),
    ] {
        let plan = analyzer().analyze(&text).unwrap();
        let rows: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((f.surface.clone(), f.comparison, t.duration_ms)),
                _ => None,
            })
            .collect();
        assert_eq!(
            rows,
            [("3 days".to_owned(), Eq, Some(259200000)), ("after the end of the day".to_owned(), Gte, None)],
            "{text}: {rows:?}"
        );
        assert_eq!(plan.free_text, free, "{text}");
    }
}

#[test]
fn joined_cue_and_duration_heads_keep_their_accepted_comparisons() {
    use QueryComparisonOp::{Gt, Lt};
    let j = "\u{2060}";
    // Recognized joined heads are unchanged beside the fix: the shared
    // cue table and the duration lists still own their comparisons, and
    // their words are consumed by the filter, not left in the free text.
    for (text, surface, comparison) in [
        (format!("higher{j}than 3 days after the end of the day"), format!("higher{j}than 3 days"), Gt),
        (format!("more{j}than 3 days after the end of the day"), format!("more{j}than 3 days"), Gt),
        (format!("fewer{j}than 3 days after the end of the day"), format!("fewer{j}than 3 days"), Lt),
    ] {
        let plan = analyzer().analyze(&text).unwrap();
        let rows: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(_) => Some((f.surface.clone(), f.comparison)),
                _ => None,
            })
            .collect();
        assert_eq!(rows.len(), 2, "{text}: {rows:?}");
        assert_eq!(rows[0], (surface, comparison), "{text}: {rows:?}");
        assert_eq!(rows[1], ("after the end of the day".to_owned(), QueryComparisonOp::Gte), "{text}: {rows:?}");
        assert_eq!(plan.free_text, "", "{text}");
    }
}

#[test]
fn the_profile_api_matches_the_one_pass_plan() {
    let j = "\u{2060}";
    let profile = turbo_query::QueryAnalysisProfile::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for (text, free) in [
        (format!("sooner{j}than 3 days after the end of the day"), format!("sooner{j}than")),
        ("sooner than 3 days after the end of the day".to_owned(), "sooner".to_owned()),
    ] {
        let analysis = profile.analyze(&text).unwrap();
        let rows: Vec<_> = analysis.temporal_filters().map(|(f, t)| (f.surface.clone(), t.duration_ms)).collect();
        assert_eq!(
            rows,
            [("3 days".to_owned(), Some(259200000)), ("after the end of the day".to_owned(), None)],
            "{text}: {rows:?}"
        );
        assert_eq!(analysis.free_text, free, "{text}");
    }
}

#[test]
fn a_word_joined_before_a_head_stays_in_the_free_text() {
    // A word glued to a head whose `than` stands apart is no head of its
    // own. A filter that read `later than 3pm` out of the token would
    // take the whole token, and the glued word with it, out of the free
    // text, so the token stays out of the window on both query paths.
    let profile = turbo_query::QueryAnalysisProfile::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for sep in ["\u{2060}", "\u{feff}"] {
        for (text, word) in [
            (format!("flights{sep}later than 3pm"), "flights"),
            (format!("flights{sep}earlier than friday"), "flights"),
            (format!("meeting{sep}later than 3pm tomorrow"), "meeting"),
            (format!("no flights{sep}later than 3pm"), "flights"),
        ] {
            let plan = analyzer().analyze(&text).unwrap();
            assert!(plan.free_text.contains(word), "{text}: plan {:?}", plan.free_text);
            assert_eq!(temporal(&text).len(), 1, "{text}");
            let analysis = profile.analyze(&text).unwrap();
            assert!(analysis.free_text.contains(word), "{text}: profile {:?}", analysis.free_text);
            assert_eq!(analysis.temporal_filters().count(), 1, "{text}");
        }
        // The profile keeps the word glued to a cue-table head too.
        let text = format!("flights{sep}more than 3 days");
        let analysis = profile.analyze(&text).unwrap();
        assert!(analysis.free_text.contains("flights"), "{text}: profile {:?}", analysis.free_text);
    }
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
