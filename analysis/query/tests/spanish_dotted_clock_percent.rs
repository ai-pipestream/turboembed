//! A dotted written clock keeps its range through a spelled percent tail,
//! as the colon clock does: `entre las 2 y las 15.30 por ciento` is a
//! range on the document path, and the query no longer collapses it to a
//! 15.3 percent. The guard refuses a percent base the clock's shape
//! (h.mm, two minute digits within range, as the grammar's bare_dot
//! accepts) only where the grammar reads a clock, the number right after
//! `la`/`las` (`a las 15.30`, a carried range bound); a dotted decimal
//! elsewhere (`el 15.30 por ciento`) stays a quantity, as do labels and
//! non-clock shapes, and the bare-hour refusal is unchanged.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{Date, DateTime};
use turbo_grammar::TimeAnnotator;
use turbo_query::{OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn document(text: &str) -> Vec<String> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, Some(reference));
    times.spans.iter().map(|(_, s)| text[s.range()].to_owned()).collect()
}

fn query(text: &str) -> Vec<(String, String)> {
    let plan = analyzer().analyze(text).unwrap();
    plan.filters
        .iter()
        .map(|f| {
            let kind = match &f.payload {
                StructuredFilterPayload::Temporal(_) => "temporal",
                StructuredFilterPayload::Quantity { .. } => "quantity",
                _ => "other",
            };
            (kind.to_owned(), f.surface.clone())
        })
        .collect()
}

#[test]
fn a_dotted_clock_keeps_its_range_through_a_spelled_percent() {
    for text in [
        "entre las 2 y las 15.30 por ciento",
        "entre las 2 y las 15.30 por cien",
        "de las 15.30 a las 16.30 por ciento",
        "de las 15.30 a las 16.30 por cien",
        "desde las 15.30 hasta las 16.30 por ciento",
    ] {
        let rows = query(text);
        assert!(!rows.is_empty(), "{text}: no filter");
        assert!(rows.iter().all(|r| r.0 == "temporal"), "{text}: {rows:?}");
        assert_eq!(rows[0].1, document(text)[0], "{text}");
    }
}

#[test]
fn a_dotted_decimal_percent_stays_a_quantity() {
    // The merge-mager BLOCK rows: a dotted h.mm base with no clock
    // reading (no la/las before it) keeps its quantity, por ciento and
    // por cien alike.
    for (text, quantity) in [
        ("el 15.30 por ciento", "15.30 por ciento"),
        ("un 15.30 por ciento", "15.30 por ciento"),
        ("subio 6.05 por ciento", "6.05 por ciento"),
        ("el 6.05 por ciento de los casos", "6.05 por ciento"),
        ("el 15.30 por cien", "15.30 por cien"),
        ("15.30 por ciento", "15.30 por ciento"),
    ] {
        let rows = query(text);
        assert!(rows.iter().all(|r| r.0 == "quantity"), "{text}: {rows:?}");
        assert!(rows.iter().any(|r| r.1 == quantity), "{text}: {rows:?}");
        assert!(document(text).is_empty(), "{text}");
    }
}

#[test]
fn a_decimal_or_label_percent_stays_a_quantity() {
    for (text, quantity) in [
        ("el 3.75 por ciento", "3.75 por ciento"),
        ("el 15.3 por ciento", "15.3 por ciento"),
        ("el 1.234 por ciento", "1.234 por ciento"),
        ("treinta por ciento", "treinta por ciento"),
        ("pregunta 1: 40 por ciento", "40 por ciento"),
        ("resultado: 30 por ciento de los casos", "30 por ciento"),
    ] {
        let rows = query(text);
        assert!(rows.iter().all(|r| r.0 == "quantity"), "{text}: {rows:?}");
        assert!(rows.iter().any(|r| r.1 == quantity), "{text}: {rows:?}");
    }
}

#[test]
fn the_colon_clock_and_bare_hour_refusal_still_hold() {
    // The colon shape this branch also carries refuses its percent.
    let rows = query("entre las 2 y las 15:30 por ciento");
    assert_eq!(rows, vec![("temporal".to_owned(), "15:30".to_owned())]);
    // The bare-hour percent refusal stands.
    let rows = query("entre las 2 y las 3 por ciento");
    assert!(rows.iter().all(|r| r.0 == "quantity"), "{rows:?}");
    // A dotted clock after the article before the spelled percent reads
    // nothing on either path: the guard refuses the percent and the
    // bare keep refuses the clock before `por`.
    assert!(query("a las 15.30 por ciento").is_empty());
    assert!(document("a las 15.30 por ciento").is_empty());
}
