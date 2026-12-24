//! A stray `no`, `not` or `niet` that no negated comparison read stays in
//! the free text of both public query APIs (`#4238`).
//!
//! `no meetings later than 3pm` keeps one filter (`later than 3pm`, Gt,
//! 15:00) and free text `no meetings`: the negation word is neither in a
//! filter surface nor dropped from the free text. The same holds when
//! unrelated words separate the negation from the comparison. A negation
//! that actually forms a negated comparison head (`no later than 3pm`) is
//! consumed by its filter as before, so its free text stays empty.

use turbo_analysis_layers::{DateTime, Relation};
use turbo_query::{Date, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload};

const THREE_PM: Option<i64> = Some(54_000);

/// Surface, comparison, bounds and relation of a temporal filter.
type FilterRow = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);
/// Query, surface, comparison, bounds and relation of a negated-head row.
type NegatedRow = (&'static str, &'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation);
/// Query, comparison, bounds and relation of a Dutch negated-head row.
type DutchRow = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

fn one_pass() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().build().unwrap()
}

fn dutch_one_pass() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn profile() -> QueryAnalysisProfile {
    QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap())
}

fn dutch_profile() -> QueryAnalysisProfile {
    QueryAnalysisProfile::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Surface, comparison, bounds and relation of the query's one temporal filter.
fn one_pass_filter(analyzer: &OnePassQueryAnalyzer, query: &str) -> FilterRow {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
}

fn profile_filter(p: &QueryAnalysisProfile, query: &str) -> (String, Option<i64>, Option<i64>, Relation) {
    // Same row as [`one_pass_filter`] without the comparison column.
    let analysis = p.analyze(query).unwrap();
    let temporals: Vec<_> = analysis.temporal_filters().collect();
    let [(filter, t)] = temporals.as_slice() else { panic!("{query}: {temporals:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (filter.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
}

fn one_pass_free_text(analyzer: &OnePassQueryAnalyzer, query: &str) -> String {
    analyzer.analyze(query).unwrap().free_text
}

fn profile_free_text(p: &QueryAnalysisProfile, query: &str) -> String {
    p.analyze(query).unwrap().free_text.clone()
}

/// Every issue row keeps its negation word in the free text of both APIs,
/// with the comparison untouched (Gt 15:00, `After`).
#[test]
fn stray_negation_stays_in_free_text() {
    use QueryComparisonOp::Gt;
    use Relation::After;
    let rows: &[(&str, &str, &str)] = &[
        ("no meetings later than 3pm", "later than 3pm", "no meetings"),
        ("not meetings later than 3pm", "later than 3pm", "not meetings"),
        ("no meetings after 3pm", "after 3pm", "no meetings"),
    ];
    for &(query, surface, free) in rows {
        let want = (surface.to_owned(), Gt, THREE_PM, None, After);
        assert_eq!(one_pass_filter(&one_pass(), query), want, "{query:?}");
        assert_eq!(profile_filter(&profile(), query), (surface.to_owned(), THREE_PM, None, After), "{query:?}");
        assert_eq!(one_pass_free_text(&one_pass(), query), free, "{query:?}");
        assert_eq!(profile_free_text(&profile(), query), free, "{query:?}");
    }
}

/// Dutch `niet` before an unrelated noun and comparison stays in the free
/// text. `na` is no Dutch comparator head, so the filter is the bare clock
/// (`3pm`, 15:00 to 16:00) exactly as without `niet`.
#[test]
fn dutch_stray_niet_stays_in_free_text() {
    let query = "niet vergaderingen na 3pm";
    let want_one_pass = ("3pm".to_owned(), QueryComparisonOp::Range, Some(54_000), Some(57_600), Relation::None);
    assert_eq!(one_pass_filter(&dutch_one_pass(), query), want_one_pass, "{query:?}");
    let want_profile = ("3pm".to_owned(), Some(54_000), Some(57_600), Relation::None);
    assert_eq!(profile_filter(&dutch_profile(), query), want_profile, "{query:?}");
    assert_eq!(one_pass_free_text(&dutch_one_pass(), query), "niet vergaderingen", "{query:?}");
    assert_eq!(profile_free_text(&dutch_profile(), query), "niet vergaderingen", "{query:?}");
}

/// Unrelated words between the negation and the comparison do not change
/// the outcome: the negation stays free and the filter keeps its bound.
#[test]
fn words_between_negation_and_comparison_keep_it_free() {
    use QueryComparisonOp::Gt;
    use Relation::After;
    let rows: &[(&str, &str, &str)] = &[
        ("no urgent meetings later than 3pm", "later than 3pm", "no urgent meetings"),
        ("no team meetings after 3pm", "after 3pm", "no team meetings"),
        ("not the meetings later than 3pm", "later than 3pm", "not meetings"),
    ];
    for &(query, surface, free) in rows {
        let want = (surface.to_owned(), Gt, THREE_PM, None, After);
        assert_eq!(one_pass_filter(&one_pass(), query), want, "{query:?}");
        assert_eq!(profile_filter(&profile(), query), (surface.to_owned(), THREE_PM, None, After), "{query:?}");
        assert_eq!(one_pass_free_text(&one_pass(), query), free, "{query:?}");
        assert_eq!(profile_free_text(&profile(), query), free, "{query:?}");
    }
}

/// A real negated comparison head still takes its negation into the filter
/// surface, and nothing is left in the free text.
#[test]
fn negated_comparison_heads_stay_consumed() {
    use QueryComparisonOp::{Gte, Lte};
    use Relation::Until;
    let rows: &[NegatedRow] = &[
        ("no later than 3pm", "no later than 3pm", Lte, None, THREE_PM, Until),
        ("no earlier than 3pm", "no earlier than 3pm", Gte, THREE_PM, None, Relation::Since),
        ("not before 3pm", "not before 3pm", Gte, THREE_PM, None, Relation::Since),
    ];
    for &(query, surface, op, start, end, relation) in rows {
        let want = (surface.to_owned(), op, start, end, relation);
        assert_eq!(one_pass_filter(&one_pass(), query), want, "{query:?}");
        assert_eq!(profile_filter(&profile(), query), (surface.to_owned(), start, end, relation), "{query:?}");
        assert!(one_pass().analyze(query).unwrap().free_text.is_empty(), "{query:?}");
        assert!(profile().analyze(query).unwrap().free_text.is_empty(), "{query:?}");
    }
}

/// A negated head before a length is one mention with the length, in the
/// one-pass plan and in the profile API, so no cue is left in the free text.
#[test]
fn negated_duration_cues() {
    use QueryComparisonOp::Lte;
    let one_pass_row = one_pass_filter(&one_pass(), "not over 2 weeks");
    assert_eq!(one_pass_row.0, "not over 2 weeks", "{one_pass_row:?}");
    assert_eq!(one_pass_row.1, Lte, "{one_pass_row:?}");
    assert!(one_pass().analyze("not over 2 weeks").unwrap().free_text.is_empty());

    let analysis = profile().analyze("not over 2 weeks").unwrap();
    let temporals: Vec<_> = analysis.temporal_filters().collect();
    let [(filter, length)] = temporals.as_slice() else { panic!("{temporals:?}") };
    assert_eq!(filter.surface, "not over 2 weeks");
    assert_eq!((length.modifier.relation, length.duration_ms), (Relation::Until, Some(14 * 86_400_000)));
    assert_eq!(analysis.free_text, "");
}

/// Dutch `niet` before a real comparator head stays consumed by its filter.
#[test]
fn dutch_negated_heads_stay_consumed() {
    use QueryComparisonOp::{Gte, Lte};
    use Relation::{Since, Until};
    let point = DateTime::parse("2026-07-11T00:00:00").unwrap().local_seconds();
    let rows: &[DutchRow] = &[
        ("niet meer dan 3 dagen geleden", Gte, Some(point), None, Since),
        ("niet minder dan 3 dagen geleden", Lte, None, Some(point), Until),
    ];
    for &(query, op, start, end, relation) in rows {
        let want = (query.to_owned(), op, start, end, relation);
        assert_eq!(one_pass_filter(&dutch_one_pass(), query), want, "{query:?}");
        assert_eq!(profile_filter(&dutch_profile(), query), (query.to_owned(), start, end, relation), "{query:?}");
        assert!(dutch_one_pass().analyze(query).unwrap().free_text.is_empty(), "{query:?}");
        assert!(dutch_profile().analyze(query).unwrap().free_text.is_empty(), "{query:?}");
    }
}

/// A query with no comparison at all keeps its negation word in the free
/// text, like any other word no filter read.
#[test]
fn negation_without_any_comparison_stays_free() {
    assert_eq!(one_pass_free_text(&one_pass(), "no meetings"), "no meetings");
    assert_eq!(profile_free_text(&profile(), "no meetings"), "no meetings");
    assert_eq!(one_pass_free_text(&dutch_one_pass(), "niet vergaderingen"), "niet vergaderingen");
    assert_eq!(profile_free_text(&dutch_profile(), "niet vergaderingen"), "niet vergaderingen");
}

/// Other stopwords keep their old behavior: they drop out of the free
/// text, and so does a comparison the negation never reached across a line
/// break, while the blocked negation itself stays free.
#[test]
fn other_stopwords_and_line_breaks_keep_their_behavior() {
    assert_eq!(one_pass_free_text(&one_pass(), "the meetings later than 3pm"), "meetings");
    assert_eq!(profile_free_text(&profile(), "the meetings later than 3pm"), "meetings");
    assert_eq!(one_pass_free_text(&one_pass(), "no\nlater than 3pm"), "no");
    assert_eq!(profile_free_text(&profile(), "no\nlater than 3pm"), "no");
}

#[test]
fn cleaned_stopword_keeps_its_original_negation_bytes_and_ordinal() {
    for (language, cue, rest, expected) in [
        ("en", "no\u{2060}", "meetings later than 3pm", "meetings"),
        ("en", "n\u{ad}ot", "meetings after 3pm", "meetings"),
        ("es", "no\u{feff}", "reuniones antes de las 3pm", "reuniones"),
        ("nl", "niet\u{2060}", "vergaderingen na 3pm", "vergaderingen"),
    ] {
        let query = format!("{cue} {rest}");
        let analyzer = OnePassQueryAnalyzer::builder().with_default_language(language).build().unwrap();
        let plan = analyzer.analyze(&query).unwrap();
        let term = &plan.fields[0].bm25_terms[0];
        assert!(term.is_stopword && !term.covered_by_filter, "{query:?}: {term:?}");
        assert_eq!(term.ordinal, 0);
        assert_eq!(term.span.range(), 0..cue.len());
        assert_eq!(term.surface, cue);
        assert_eq!(plan.free_text, format!("{cue} {expected}"), "{query:?}");
        assert_eq!(plan.residual_terms.first(), Some(term));
        let profile = QueryAnalysisProfile::builder().with_default_language(language).build().unwrap();
        let analysis = profile.analyze(&query).unwrap();
        assert_eq!(analysis.free_text, plan.free_text);
        assert_eq!(analysis.free_text_spans[0], term.span);
        assert_eq!(analysis.filters[0].span, plan.filters[0].span);
        assert_eq!(&query[plan.filters[0].span.range()], plan.filters[0].surface);
    }
}

#[test]
fn cleaned_negation_still_respects_filter_coverage_and_other_stopwords() {
    let analyzer = one_pass();
    let query = "the\u{2060} no\u{2060} later than 3pm NO\u{2060}";
    let plan = analyzer.analyze(query).unwrap();
    assert_eq!(plan.filters[0].surface, "no\u{2060} later than 3pm");
    assert_eq!(plan.filters[0].comparison, QueryComparisonOp::Lte);
    assert_eq!(plan.free_text, "NO\u{2060}");
    assert_eq!(plan.residual_terms.len(), 1);
    assert_eq!(plan.residual_terms.last(), plan.fields[0].bm25_terms.last());
    assert_eq!(plan.residual_terms[0].span.start as usize, query.rfind("NO").unwrap());
}

#[test]
fn empty_field_token_before_a_stray_cue_keeps_the_ordinal_gap() {
    use turbo_query::{FieldQuerySpec, FieldTokenizerKind};
    let field = FieldQuerySpec::new("words").with_tokenizer(FieldTokenizerKind::Whitespace);
    let analyzer = OnePassQueryAnalyzer::builder().add_field(field).build().unwrap();
    let query = "\u{200b} no\u{2060} meetings after 3pm";
    let plan = analyzer.analyze(query).unwrap();
    assert_eq!(plan.fields[0].empty_normalized_ordinals, [0]);
    let cue = &plan.residual_terms[0];
    assert_eq!(cue.ordinal, 1);
    assert_eq!(&query[cue.span.range()], "no\u{2060}");
    assert_eq!(cue.surface, "no\u{2060}");
    assert_eq!(plan.free_text, "no\u{2060} meetings");
}
