//! Boxed provenance charspans on one item must not overlap. `LayoutBoxes`
//! holds non-overlapping spans, so an overlap cannot keep each declared box;
//! it is refused by name instead of collapsing into one whole-item box.

use turbo_analysis_layers::LayoutBoxes;
use turbo_structure::pipestream::{PipestreamError, seed_document};

use crate::wire_enc::{ProtoBuf, TextBaseSpec, enc_bbox, enc_group, enc_prov_charspan, enc_wrapped_text};

/// One body text `Alpha Beta` whose provenance holds one boxed entry per
/// `(page, charspan)` pair, the n-th box at x 10 + 60n.
fn alpha_beta(spans: &[(i32, (i32, i32))]) -> Vec<u8> {
    let prov: Vec<Vec<u8>> = spans
        .iter()
        .enumerate()
        .map(|(n, &(page, cs))| {
            let x = 10.0 + 60.0 * n as f64;
            enc_prov_charspan(Some(page), Some(&enc_bbox(x, 10.0, x + 70.0, 30.0, 0)), Some(cs))
        })
        .collect();
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    let text = TextBaseSpec { prov: &prov, ..TextBaseSpec::simple("#/texts/0", 17, "Alpha Beta") };
    pb.raw_bytes(7, &enc_wrapped_text(6, &text, |_| {}));
    pb.into_bytes()
}

fn refusal(bytes: Vec<u8>) -> (String, String) {
    match seed_document(&bytes) {
        Err(PipestreamError::Invalid { self_ref, detail }) => (self_ref, detail),
        other => panic!("expected an Invalid refusal, got {:?}", other.map(|(d, _)| d.source().to_owned())),
    }
}

#[test]
fn overlapping_boxed_charspans_on_one_page_are_refused_by_name() {
    let (self_ref, detail) = refusal(alpha_beta(&[(1, (0, 6)), (1, (4, 10))]));
    assert_eq!(self_ref, "#/texts/0");
    assert!(detail.contains("[0, 6) and [4, 10) overlap"), "{detail}");
}

#[test]
fn overlapping_boxed_charspans_across_pages_are_refused_by_name() {
    let (self_ref, detail) = refusal(alpha_beta(&[(1, (0, 6)), (2, (4, 10))]));
    assert_eq!(self_ref, "#/texts/0");
    assert!(detail.contains("[0, 6) and [4, 10) overlap"), "{detail}");
}

#[test]
fn one_charspan_boxed_on_two_pages_is_refused_by_name() {
    let (self_ref, detail) = refusal(alpha_beta(&[(1, (0, 10)), (2, (0, 10))]));
    assert_eq!(self_ref, "#/texts/0");
    assert!(detail.contains("[0, 10) and [0, 10) overlap"), "{detail}");
}

#[test]
fn disjoint_charspans_keep_their_own_boxes_and_a_repeated_one_unions_on_its_page() {
    let (doc, _) = seed_document(&alpha_beta(&[(1, (0, 5)), (1, (6, 10)), (1, (6, 10))])).expect("seeds");
    let boxes: Vec<_> = doc.get::<LayoutBoxes>().unwrap().iter().collect();
    let got: Vec<_> = boxes.iter().map(|b| (&doc.source()[b.span.range()], b.page, b.x0, b.x1)).collect();
    assert_eq!(got, vec![("Alpha", 1, 10.0, 80.0), ("Beta", 1, 70.0, 200.0)]);
}
