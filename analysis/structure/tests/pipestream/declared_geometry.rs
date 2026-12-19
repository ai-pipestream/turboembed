//! Geometry and charspans come only from what the document declares: a cell
//! bbox takes a declared page, never an ancestor's; item charspans count in
//! the item's own text; mixed charspan boxes and inconsistent grid repeats
//! are refused instead of dropped or spread.

use turbo_analysis_layers::PageBoundingBox;
use turbo_structure::pipestream::{PipestreamError, seed_document};

use crate::wire_enc::{
    CellSpec, ProtoBuf, TextBaseSpec, enc_bbox, enc_cell, enc_group, enc_prov_charspan, enc_prov_page, enc_ref,
    enc_wrapped_text,
};

fn two_pages(pb: &mut ProtoBuf) {
    for (no, height) in [(1, 800.0), (2, 1000.0)] {
        pb.msg(12, |entry| {
            entry.int32(1, no).msg(2, |pg| {
                pg.msg(1, |sz| {
                    sz.f64_val(1, 612.0).f64_val(2, height);
                })
                .int32(3, no);
            });
        });
    }
}

fn refusal(bytes: Vec<u8>) -> (String, String) {
    match seed_document(&bytes) {
        Err(PipestreamError::Invalid { self_ref, detail }) => (self_ref, detail),
        other => panic!("expected an Invalid refusal, got {:?}", other.map(|(d, _)| d.source().to_owned())),
    }
}

#[test]
fn a_cell_bbox_takes_its_referenced_item_page_over_an_ancestor_page() {
    let heading_prov = [enc_prov_page(1, Some(&enc_bbox(40.0, 40.0, 560.0, 90.0, 1)))];
    let target_prov = [enc_prov_page(2, None)];
    let mut pb = ProtoBuf::new();
    two_pages(&mut pb);
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    let heading =
        TextBaseSpec { prov: &heading_prov, children: &["#/tables/0"], ..TextBaseSpec::simple("#/texts/0", 20, "H") };
    pb.raw_bytes(
        7,
        &enc_wrapped_text(2, &heading, |m| {
            m.int32(2, 1);
        }),
    );
    let target = TextBaseSpec { prov: &target_prov, ..TextBaseSpec::simple("#/texts/1", 17, "Cell") };
    pb.raw_bytes(7, &enc_wrapped_text(6, &target, |_| {}));
    pb.msg(9, |t| {
        t.str_val(1, "#/tables/0").raw_bytes(2, &enc_ref("#/texts/0")).int32(4, 1).int32(6, 21).msg(12, |d| {
            d.int32(2, 1).int32(3, 1);
            d.raw_bytes(
                1,
                &enc_cell(&CellSpec {
                    bbox: Some(enc_bbox(50.0, 700.0, 200.0, 680.0, 2)),
                    ref_item: Some("#/texts/1"),
                    ..CellSpec::new(0, 0, 1, 1, "", false, false, 0)
                }),
            );
        });
    });

    let (_, locator) = seed_document(&pb.into_bytes()).expect("a cell on a declared page seeds");
    let cell = locator.items_for_ref("#/texts/1")[0];
    // Bottom-left flip against page 2's height (1000), not page 1's (800).
    assert_eq!(cell.page, Some(2));
    assert_eq!(cell.bbox, Some(PageBoundingBox::new(2, 50.0, 300.0, 200.0, 320.0)));
}

#[test]
fn item_charspans_count_in_the_item_text() {
    let prov = [enc_prov_charspan(Some(1), None, Some((2, 3)))];
    let mut pb = ProtoBuf::new();
    two_pages(&mut pb);
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    let text = TextBaseSpec { prov: &prov, ..TextBaseSpec::simple("#/texts/0", 17, "  \u{1F600}abc") };
    pb.raw_bytes(7, &enc_wrapped_text(6, &text, |_| {}));

    let (doc, locator) = seed_document(&pb.into_bytes()).expect("a padded item seeds");
    let item = locator.items_for_ref("#/texts/0")[0];
    assert_eq!(&doc.source()[item.span.range()], "\u{1F600}abc");
    assert_eq!(item.charspans, vec![(0, 1)]);
    let span = locator.item_chars_to_source(item, 0, 1).expect("an item-local charspan maps to the source");
    assert_eq!(&doc.source()[span.range()], "\u{1F600}");
}

#[test]
fn boxes_with_and_without_charspan_on_one_item_are_refused() {
    let with_span = enc_prov_charspan(Some(1), Some(&enc_bbox(10.0, 10.0, 50.0, 20.0, 1)), Some((0, 5)));
    let without_span = enc_prov_page(2, Some(&enc_bbox(10.0, 10.0, 50.0, 20.0, 1)));
    let prov = [with_span, without_span];
    let mut pb = ProtoBuf::new();
    two_pages(&mut pb);
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    let text = TextBaseSpec { prov: &prov, ..TextBaseSpec::simple("#/texts/0", 17, "Alpha Beta") };
    pb.raw_bytes(7, &enc_wrapped_text(6, &text, |_| {}));

    let (self_ref, detail) = refusal(pb.into_bytes());
    assert_eq!(self_ref, "#/texts/0");
    assert!(detail.contains("with and without charspan"), "{detail}");
}

fn spanning_grid(repeat: &CellSpec<'_>) -> Vec<u8> {
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    pb.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21).msg(12, |d| {
            d.int32(2, 1).int32(3, 2);
            d.msg(4, |row| {
                row.raw_bytes(1, &enc_cell(&CellSpec::new(0, 0, 1, 2, "wide", false, false, 0)));
                row.raw_bytes(1, &enc_cell(repeat));
            });
        });
    });
    pb.into_bytes()
}

#[test]
fn a_grid_repeat_must_match_its_spanning_cell() {
    let same = CellSpec::new(0, 0, 1, 2, "wide", false, false, 0);
    let (doc, _) = seed_document(&spanning_grid(&same)).expect("an identical repeat seeds");
    assert_eq!(doc.source(), "| wide |");

    let dangling = CellSpec { ref_item: Some("#/texts/99"), ..CellSpec::new(0, 0, 1, 2, "", false, false, 0) };
    let other_text = CellSpec::new(0, 0, 1, 2, "narrow", false, false, 0);
    for repeat in [dangling, other_text] {
        let (self_ref, detail) = refusal(spanning_grid(&repeat));
        assert_eq!(self_ref, "#/tables/0");
        assert!(detail.contains("grid entry at (0, 1) repeats cell (0, 0)"), "{detail}");
    }
}
