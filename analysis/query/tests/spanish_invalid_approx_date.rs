//! An approximate cue does not rescue a fully invalid ISO date, in the
//! article forms as in the direct ones: `cerca de la 2026-13-01` names
//! month 13, which never resolves, so both paths read nothing, as they
//! do without the cue. The look-back reaches the cue through `de`/`del`
//! and the articles. A well-formed but impossible day can still appear
//! in the document. Its approximation cannot supply a query bound.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{Date, DateTime};
use turbo_grammar::TimeAnnotator;
use turbo_query::OnePassQueryAnalyzer;

fn document(text: &str) -> Vec<String> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, Some(reference));
    times.spans.iter().map(|(_, s)| text[s.range()].to_owned()).collect()
}

fn query(text: &str) -> (Vec<String>, String) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(text).unwrap();
    (plan.filters.iter().map(|f| f.surface.clone()).collect(), plan.free_text)
}

#[test]
fn an_approximate_cue_with_an_article_does_not_rescue_a_fully_invalid_iso_date() {
    for (text, free) in [
        ("cerca de 2026-13-01", "cerca 2026 13 01"),
        ("alrededor de 2026-13-01", "alrededor 2026 13 01"),
        ("cerca del 2026-13-01", "cerca 2026 13 01"),
        ("alrededor del 2026-13-01", "alrededor 2026 13 01"),
        ("cerca del 2026-00-01", "cerca 2026 00 01"),
        ("cerca de la 2026-13-01", "cerca 2026 13 01"),
        ("alrededor de la 2026-13-01", "alrededor 2026 13 01"),
        ("cerca de las 2026-13-01", "cerca 2026 13 01"),
        ("cerca de el 2026-13-01", "cerca 2026 13 01"),
        ("cerca de los 2026-13-01", "cerca 2026 13 01"),
        ("cerca de lo 2026-13-01", "cerca 2026 13 01"),
        ("cerca de 2026-00-01", "cerca 2026 00 01"),
        ("alrededor de la 2026-01-32", "alrededor 2026 01 32"),
    ] {
        assert_eq!(document(text), Vec::<String>::new(), "document {text}");
        let (filters, got_free) = query(text);
        assert_eq!(filters, Vec::<String>::new(), "query {text}");
        assert_eq!(got_free, free, "{text}");
    }
}

#[test]
fn an_impossible_february_day_leaves_the_approximation_in_free_text() {
    let text = "cerca de 2026-02-30";
    assert_eq!(document(text), [text]);
    let (filters, free) = query(text);
    assert!(filters.is_empty(), "{filters:?}");
    assert_eq!(free, "cerca 2026 02 30");
}

#[test]
fn approximate_article_controls_keep_their_readings() {
    for text in [
        "cerca de la 2026-12-01",
        "alrededor de las 2026-12-01",
        "cerca de el 15 de agosto",
        "alrededor del 15 de agosto",
        "cerca de 2026",
        "cerca de las 3",
    ] {
        let doc = document(text);
        assert_eq!(doc, vec![text.to_owned()], "document {text}");
        let (filters, _) = query(text);
        assert_eq!(filters, vec![text.to_owned()], "query {text}");
    }
    // The plain malformed readings without the cue are unchanged: the
    // document keeps its range and the query keeps declining it.
    assert_eq!(document("de la 2026-13-01"), vec!["de la 2026-13-01".to_owned()]);
    assert_eq!(query("de la 2026-13-01").0, Vec::<String>::new());
    assert_eq!(document("de 2026-13-01"), vec!["de 2026-13-01".to_owned()]);
    assert_eq!(query("de 2026-13-01").0, Vec::<String>::new());
    assert_eq!(query("2026-13-01").0, Vec::<String>::new());
}

#[test]
fn indefinite_articles_keep_only_resolvable_dates() {
    for cue in ["cerca", "alrededor"] {
        for article in ["un", "una", "unos", "unas"] {
            let text = format!("{cue} de {article} 2026-13-01");
            let free = if article == "unas" { format!("{cue} unas") } else { cue.to_owned() };
            assert_eq!(query(&text), (vec![], format!("{free} 2026 13 01")), "{text}");
            assert!(document(&text).is_empty(), "{text}");

            let valid = format!("{cue} de {article} 2026-12-01");
            assert_eq!(document(&valid), ["2026-12-01"], "{valid}");
            assert_eq!(query(&valid), (vec!["2026-12-01".to_owned()], free), "{valid}");
        }
    }
}

#[test]
fn a_valid_range_ending_in_an_iso_date_survives_the_guard() {
    let text = "cerca de 2026-12-01 a 2026-12-03";
    assert_eq!(document(text), ["de 2026-12-01 a 2026-12-03"]);
    assert_eq!(query(text).0, ["cerca de 2026-12-01", "2026-12-03"]);
}
