//! A table cell bbox is drawn in one page's frame. Its row, the item it
//! references and its table may each declare pages; when two of them
//! disagree the cell is refused by name, never placed on whichever page a
//! precedence order happens to pick.

use turbo_analysis_layers::PageBoundingBox;
use turbo_structure::pipestream::{PipestreamError, seed_document};

use crate::wire_enc::{
    CellSpec, ProtoBuf, TextBaseSpec, enc_bbox, enc_cell, enc_group, enc_prov_page, enc_wrapped_text,
};

/// Where the one boxed cell sits and which pages each level declares.
#[derive(Default)]
struct Layout<'a> {
    table_pages: &'a [i32],
    row_page: Option<i32>,
    item_pages: &'a [i32],
    unplaced: bool,
}

/// Page 1 is 800 high and page 2 is 1000 high, so a bottom-left cell box
/// flips to a different top-left box on each.
fn table_with_boxed_cell(layout: &Layout<'_>) -> Vec<u8> {
    let mut pb = ProtoBuf::new();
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
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    let item_prov: Vec<Vec<u8>> = layout.item_pages.iter().map(|&p| enc_prov_page(p, None)).collect();
    let item =
        TextBaseSpec { parent: Some("#/tables/0"), prov: &item_prov, ..TextBaseSpec::simple("#/texts/0", 17, "Cell") };
    pb.raw_bytes(7, &enc_wrapped_text(6, &item, |_| {}));
    let cell = enc_cell(&CellSpec {
        bbox: Some(enc_bbox(50.0, 700.0, 200.0, 680.0, 2)),
        ref_item: Some("#/texts/0"),
        ..CellSpec::new(0, 0, 1, 1, "", false, false, 0)
    });
    pb.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(4, 1).int32(6, 21);
        for &p in layout.table_pages {
            t.raw_bytes(7, &enc_prov_page(p, None));
        }
        t.msg(12, |d| {
            d.int32(2, 1).int32(3, 1);
            if let Some(p) = layout.row_page {
                d.raw_bytes(8, &enc_prov_page(p, None));
            }
            if layout.unplaced {
                d.raw_bytes(12, &cell);
            } else {
                d.raw_bytes(1, &cell);
            }
        });
    });
    pb.into_bytes()
}

fn refusal(layout: &Layout<'_>) -> String {
    match seed_document(&table_with_boxed_cell(layout)) {
        Err(PipestreamError::Invalid { self_ref, detail }) => {
            assert_eq!(self_ref, "#/tables/0", "{detail}");
            detail
        }
        other => panic!("expected an Invalid refusal, got {:?}", other.map(|(d, _)| d.source().to_owned())),
    }
}

fn cell_box(layout: &Layout<'_>) -> Option<PageBoundingBox> {
    let (_, locator) = seed_document(&table_with_boxed_cell(layout)).expect("consistent cell pages seed");
    let cell = locator.items_for_ref("#/texts/0")[0];
    assert_eq!(cell.page, cell.bbox.map(|b| b.page));
    cell.bbox
}

#[test]
fn a_row_page_that_differs_from_the_referenced_item_page_is_refused_by_name() {
    let detail = refusal(&Layout { row_page: Some(1), item_pages: &[2], ..Layout::default() });
    assert!(detail.contains("row 0 declares page 1"), "{detail}");
    assert!(detail.contains("referenced item #/texts/0 declares page 2"), "{detail}");
}

#[test]
fn a_table_page_that_differs_from_the_referenced_item_page_is_refused_by_name() {
    let detail = refusal(&Layout { table_pages: &[1], item_pages: &[2], ..Layout::default() });
    assert!(detail.contains("referenced item #/texts/0 declares page 2"), "{detail}");
    assert!(detail.contains("the table declares page 1"), "{detail}");
}

#[test]
fn an_unplaced_cell_whose_table_page_differs_from_its_item_page_is_refused_by_name() {
    let detail = refusal(&Layout { table_pages: &[1], item_pages: &[2], unplaced: true, ..Layout::default() });
    assert!(detail.contains("referenced item #/texts/0 declares page 2"), "{detail}");
    assert!(detail.contains("the table declares page 1"), "{detail}");
}

#[test]
fn a_row_page_outside_the_table_pages_is_refused_by_name() {
    let detail = refusal(&Layout { table_pages: &[1], row_page: Some(2), item_pages: &[2], ..Layout::default() });
    assert!(detail.contains("row 0 declares page 2"), "{detail}");
    assert!(detail.contains("the table declares page 1"), "{detail}");
}

#[test]
fn a_cell_in_a_two_page_table_takes_its_referenced_item_page() {
    let got = cell_box(&Layout { table_pages: &[1, 2], item_pages: &[2], ..Layout::default() });
    // Bottom-left flip against page 2's height (1000), not page 1's (800).
    assert_eq!(got, Some(PageBoundingBox::new(2, 50.0, 300.0, 200.0, 320.0)));
}

#[test]
fn a_row_page_that_the_referenced_item_also_declares_places_the_box() {
    let got = cell_box(&Layout { table_pages: &[1, 2], row_page: Some(2), item_pages: &[1, 2], ..Layout::default() });
    assert_eq!(got, Some(PageBoundingBox::new(2, 50.0, 300.0, 200.0, 320.0)));
    let got = cell_box(&Layout { row_page: Some(1), ..Layout::default() });
    assert_eq!(got, Some(PageBoundingBox::new(1, 50.0, 100.0, 200.0, 120.0)));
}
