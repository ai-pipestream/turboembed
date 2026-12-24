//! A relation word does not bound across a paragraph break, and a sign
//! before a bare year followed by a physical unit compares nothing
//! (#4731). A mention may cross one line break on both paths; a blank
//! line, U+2029 or two line breaks end the bound, as the document
//! grammar's paragraph test holds it. `> 2016 km` in English and Dutch is
//! a distance: the document drops the year bound, as the query drops the
//! mention. Each row is held on both paths: the document annotator's
//! surface and relation, and the query filter's surface and comparison.
//! Reference: 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// A mention's surface, the document's relation and the query's comparison.
type Want = (&'static str, Relation, QueryComparisonOp);

fn document(lang: &str) -> TimeAnnotator {
    match lang {
        "es" => TimeAnnotator::spanish(),
        "nl" => TimeAnnotator::dutch(),
        _ => TimeAnnotator::english(),
    }
}

fn query(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every row must read `want` on both paths; every miss is listed.
fn check(lang: &str, rows: &[(&str, &[Want])]) {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let (document, query) = (document(lang), query(lang));
    let mut misses = Vec::new();
    for &(text, want) in rows {
        let times = document.find(text, ViewId::SOURCE, Some(reference));
        let doc: Vec<(&str, Relation)> =
            times.spans.iter().map(|(i, span)| (&text[span.range()], times.get(i).modifier.relation)).collect();
        let plan = query.analyze(text).unwrap();
        let filters: Vec<(&str, QueryComparisonOp)> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| (f.surface.as_str(), f.comparison))
            .collect();
        let want_doc: Vec<_> = want.iter().map(|&(s, r, _)| (s, r)).collect();
        let want_query: Vec<_> = want.iter().map(|&(s, _, op)| (s, op)).collect();
        if doc != want_doc || filters != want_query {
            misses.push(format!("{lang} {text:?}: document {doc:?}, query {filters:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A text, its document readings and its query filters, which differ.
type Apart = (&'static str, &'static [(&'static str, Relation)], &'static [(&'static str, QueryComparisonOp)]);

/// Each row reads its document readings in a document and its query
/// filters in a query; every miss is listed.
fn apart(lang: &str, rows: &[Apart]) {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let (document, query) = (document(lang), query(lang));
    let mut misses = Vec::new();
    for &(text, want_doc, want_query) in rows {
        let times = document.find(text, ViewId::SOURCE, Some(reference));
        let doc: Vec<(&str, Relation)> =
            times.spans.iter().map(|(i, span)| (&text[span.range()], times.get(i).modifier.relation)).collect();
        let plan = query.analyze(text).unwrap();
        let filters: Vec<(&str, QueryComparisonOp)> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| (f.surface.as_str(), f.comparison))
            .collect();
        if doc != want_doc || filters != want_query {
            misses.push(format!("{lang} {text:?}: document {doc:?}, query {filters:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// Each row reads its document readings in a document and every query
/// filter of any kind; every miss is listed.
fn claims(lang: &str, rows: &[Apart]) {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let (document, query) = (document(lang), query(lang));
    let mut misses = Vec::new();
    for &(text, want_doc, want_query) in rows {
        let times = document.find(text, ViewId::SOURCE, Some(reference));
        let doc: Vec<(&str, Relation)> =
            times.spans.iter().map(|(i, span)| (&text[span.range()], times.get(i).modifier.relation)).collect();
        let plan = query.analyze(text).unwrap();
        let filters: Vec<(&str, QueryComparisonOp)> =
            plan.filters.iter().map(|f| (f.surface.as_str(), f.comparison)).collect();
        if doc != want_doc || filters != want_query {
            misses.push(format!("{lang} {text:?}: document {doc:?}, query {filters:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A relation word stays on its paragraph on both paths: a blank line,
/// U+2029 or a doubled line break after the word or its article leaves
/// the point plain, and one line break keeps the bound, as the document
/// grammar's paragraph test reads it.
#[test]
fn a_relation_word_does_not_cross_a_paragraph_break() {
    use QueryComparisonOp::{Gte, Lt, Range};
    use Relation::{After, Before, None as Plain, Since};
    check(
        "en",
        &[
            ("before\n\nnext week", &[("next week", Plain, Range)]),
            ("before the\n\n1990s", &[("1990s", Plain, Range)]),
            ("after\n\nmonday", &[("monday", Plain, Range)]),
            ("prior to\n\n2026-07-14", &[("2026-07-14", Plain, Range)]),
            ("since\n\n2016", &[("2016", Plain, Range)]),
            ("any time from\n\n3pm", &[("3pm", Plain, Range)]),
            // U+2029 and a doubled line break end the bound too.
            ("before\u{2029}next week", &[("next week", Plain, Range)]),
            ("before\r\n\r\nnext week", &[("next week", Plain, Range)]),
            // One line break keeps the bound on both paths.
            ("before\nnext week", &[("before\nnext week", Before, Lt)]),
            ("before the\n1990s", &[("before the\n1990s", Before, Lt)]),
            ("after\nmonday", &[("after\nmonday", After, Gte)]),
            ("since\n2016", &[("since\n2016", Since, Gte)]),
            ("prior to\n2026-07-14", &[("prior to\n2026-07-14", Before, Lt)]),
        ],
    );
    check(
        "nl",
        &[
            ("voor\n\n2016", &[("2016", Plain, Range)]),
            ("na\n\nmaandag", &[("maandag", Plain, Range)]),
            ("voor\n2016", &[("voor\n2016", Before, Lt)]),
            ("na\nmaandag", &[("na\nmaandag", After, Gte)]),
        ],
    );
}

/// A `>` or `<` before a bare year that a measure or currency word
/// follows compares nothing, in English, Dutch and Spanish: `2016 km` is
/// a distance, so the document keeps the plain year, as the query keeps
/// no temporal mention. Genuine year signs, `>=` and `<=` bounds, a
/// single-letter unit and time words keep their readings on both paths.
#[test]
fn a_sign_before_a_year_unit_compares_nothing() {
    use QueryComparisonOp::{Gte, Lt};
    use Relation::{After, Before, None as Plain, Since, Until};
    apart(
        "en",
        &[
            ("> 2016 km", &[("2016", Plain)], &[]),
            ("< 2016 km", &[("2016", Plain)], &[]),
            ("> 2016 kilometers", &[("2016", Plain)], &[]),
            ("> 2016 miles", &[("2016", Plain)], &[]),
            ("> 2016 kg", &[("2016", Plain)], &[]),
            ("> 2016 dollars", &[("2016", Plain)], &[]),
            ("range > 2016 km", &[("2016", Plain)], &[]),
        ],
    );
    apart(
        "nl",
        &[
            ("> 2016 km", &[("2016", Plain)], &[]),
            ("> 2016 kilometer", &[("2016", Plain)], &[]),
            ("> 2016 mijl", &[("2016", Plain)], &[]),
            ("> 2016 pond", &[("2016", Plain)], &[]),
        ],
    );
    apart("es", &[("> 2016 km", &[("2016", Plain)], &[]), ("> 2016 kilómetros", &[("2016", Plain)], &[])]);
    check(
        "en",
        &[
            // Genuine year signs keep their bounds.
            ("> 2016", &[("> 2016", After, Gte)]),
            ("< 2016", &[("< 2016", Before, Lt)]),
            (">= 2016", &[(">= 2016", Since, Gte)]),
            ("\u{2264} 2016", &[("\u{2264} 2016", Until, Lt)]),
            // `>=`, `<=` and a single-letter unit keep their bound, as
            // the query keeps them.
            (">= 2016 km", &[(">= 2016", Since, Gte)]),
            ("< 2016 m", &[("< 2016", Before, Lt)]),
        ],
    );
    check(
        "nl",
        &[
            ("> 2016", &[("> 2016", After, Gte)]),
            ("< 2016", &[("< 2016", Before, Lt)]),
            ("sinds 2016", &[("sinds 2016", Since, Gte)]),
        ],
    );
    check("es", &[("> 2016", &[("> 2016", After, Gte)])]);
}

/// A `>` or `<` before a bare year keeps its bound when the next word
/// names a unit only in context, as the query's quantity layer reads the
/// phrase (#4859): English `won`, `real` and `mark` name money only
/// after a nation, the Spanish degree spellings (`ok`, `oc`, `of`, `o`)
/// are temperatures only with their sign, and a currency with no
/// conventional currency (`peso`, `franc`) reaches neither the
/// quantities nor the money layer on either path. The nation-qualified
/// phrases (`korean won`) and `>=` keep their readings as before, and
/// the genuine quantity readings keep theirs: `> 2016 km` still
/// compares nothing on both paths, `> 2016 ºk` and `> 2016 grados`
/// claim a quantity on both paths, and `usd`, `euro` and `euros` keep
/// their own path's claim.
#[test]
fn a_sign_before_a_year_homograph_keeps_its_bound() {
    use QueryComparisonOp::{Gte, Lt};
    use Relation::{After, Before, None as Plain, Since};
    check(
        "en",
        &[
            ("films > 2016 won awards", &[("> 2016", After, Gte)]),
            ("< 2016 real", &[("< 2016", Before, Lt)]),
            ("> 2016 mark", &[("> 2016", After, Gte)]),
            ("> 2016 liras", &[("> 2016", After, Gte)]),
            // A nation-qualified currency and a currency with no
            // conventional currency compare like the query: not at all.
            ("films > 2016 korean won awards", &[("> 2016", After, Gte)]),
            ("films > 2016 francs", &[("> 2016", After, Gte)]),
            // `>=` and `<=` never read the guard.
            (">= 2016 won", &[(">= 2016", Since, Gte)]),
        ],
    );
    check(
        "es",
        &[
            ("> 2016 ok", &[("> 2016", After, Gte)]),
            ("> 2016 peso", &[("> 2016", After, Gte)]),
            ("> 2016 pesos", &[("> 2016", After, Gte)]),
            // The sign apart from its degree spelling compares nothing.
            ("> 2016 \u{ba} ok", &[("> 2016", After, Gte)]),
        ],
    );
    check("nl", &[("> 2016 \u{ba}c", &[("> 2016", After, Gte)])]);
    claims(
        "en",
        &[
            ("films > 2016 dollars", &[("2016", Plain)], &[("> 2016 dollars", QueryComparisonOp::Gt)]),
            ("> 2016 usd", &[("> 2016", After)], &[("> 2016 usd", QueryComparisonOp::Gt)]),
        ],
    );
    claims("nl", &[("> 2016 euro", &[("2016", Plain)], &[("> 2016 euro", QueryComparisonOp::Gt)])]);
    claims(
        "es",
        &[
            ("> 2016 \u{ba}k", &[("2016", Plain)], &[("> 2016 \u{ba}k", QueryComparisonOp::Gt)]),
            ("> 2016 grados", &[("2016", Plain)], &[("> 2016 grados", QueryComparisonOp::Gt)]),
        ],
    );
}

/// The query's own time annotator, the second public query API, reads
/// the paragraph rows as the document does: no bound across a blank
/// line, and one line break keeps the bound. (A `>` before `2016 km`
/// still widens its window at this layer, which the analyzer's quantity
/// step resolves against the distance reading.)
#[test]
fn the_query_time_annotator_reads_the_rows_as_the_document_does() {
    use turbo_analysis::{Analyzer, Document, Key};
    use turbo_analysis_layers::Times;
    use turbo_query::QueryTimeAnnotator;
    use turbo_tokenize::SimpleTokenizer;

    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let step = QueryTimeAnnotator::english(Some(reference));
    let analyzer = Analyzer::builder().add(SimpleTokenizer::default()).add(step).build().unwrap();
    let mut misses = Vec::new();
    for (text, want) in [
        ("before\n\nnext week", &[("next week", Relation::None)][..]),
        ("before\n\nmonday", &[("monday", Relation::None)]),
        ("before\u{2029}next week", &[("next week", Relation::None)]),
        // One line break keeps the bound; a genuine year sign keeps it.
        ("before\nnext week", &[("before\nnext week", Relation::Before)]),
        ("> 2016", &[("> 2016", Relation::After)]),
        ("< 2016 m", &[("< 2016", Relation::Before)]),
    ] {
        let mut doc = Document::new(text);
        analyzer.analyze_incremental(&mut doc).unwrap();
        let times = doc.get_key(&Key::<Times>::DEFAULT).unwrap();
        let got: Vec<(&str, Relation)> =
            times.spans.iter().map(|(i, span)| (&text[span.range()], times.get(i).modifier.relation)).collect();
        if got != want {
            misses.push(format!("{text:?}: query annotator {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
