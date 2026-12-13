//! A spelled clock before the day composes on the query path, as it does
//! on the document path: `a las dos p. m. hoy` is one filter with the
//! clock and the day, for spaced and unpaced meridiems, a minuted clock,
//! and the dayless clock on its own. Followers that count nothing keep
//! the clock with their word free, and the cached-day order is unchanged.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{Date, DateTime};
use turbo_grammar::TimeAnnotator;
use turbo_query::{OnePassQueryAnalyzer, StructuredFilterPayload};

fn document(text: &str) -> Vec<(String, String)> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, Some(reference));
    times.spans.iter().map(|(ix, s)| (text[s.range()].to_owned(), times.get(ix).kind.name().to_owned())).collect()
}

fn query(text: &str) -> (Vec<(String, String)>, String) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(text).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|f| {
            let kind = match &f.payload {
                StructuredFilterPayload::Temporal(_) => "temporal",
                _ => "other",
            };
            (f.surface.clone(), kind.to_owned())
        })
        .collect();
    (rows, plan.free_text)
}

#[test]
fn a_spelled_clock_before_the_day_composes_on_both_paths() {
    for text in [
        "a las dos p. m. hoy",
        "a las dos a. m. hoy",
        "a las dos p. m. mañana",
        "a las dos pm hoy",
        "a las dos p m hoy",
        "dos p. m. hoy",
        "a las dos p. m. hoy puedes llamarme",
        "a las dos p. m., hoy",
        "a las tres de la tarde hoy",
    ] {
        let doc = document(text);
        let (rows, _) = query(text);
        assert_eq!(rows.first().map(|r| r.1.as_str()), Some("temporal"), "{text}: {rows:?}");
        assert_eq!(rows.len(), 1, "{text}: {rows:?}");
        assert_eq!(rows[0].0, doc[0].0, "{text}: query {} vs document {}", rows[0].0, doc[0].0);
    }
}

#[test]
fn a_dayless_spelled_meridiem_clock_reads_on_both_paths() {
    // Unpaced forms: the dotted dayless surface is the open #4025's
    // trailing-period fix, orthogonal to this one.
    for text in ["a las dos pm", "dos pm"] {
        let doc = document(text);
        let (rows, _) = query(text);
        assert_eq!(rows.len(), 1, "{text}: {rows:?}");
        assert_eq!(rows[0].0, doc[0].0, "{text}");
    }
}

#[test]
fn followers_keep_the_clock_with_their_word_free() {
    for (text, free) in [
        ("a las dos pm personas", "personas"),
        ("a las dos pm por favor", "favor"),
        ("a las dos pm por ciento", "ciento"),
        ("a las dos p. m. hoy puedes llamarme", "puedes llamarme"),
    ] {
        let doc = document(text);
        let (rows, got_free) = query(text);
        assert_eq!(rows.len(), 1, "{text}: {rows:?}");
        assert_eq!(rows[0].0, doc[0].0, "{text}");
        assert!(got_free.contains(free), "{text}: {got_free}");
    }
    // The cached-day order keeps its reading (unpaced surface; the
    // dotted one is #4025's).
    let (rows, _) = query("hoy a las dos pm");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].0, document("hoy a las dos pm")[0].0);
}
