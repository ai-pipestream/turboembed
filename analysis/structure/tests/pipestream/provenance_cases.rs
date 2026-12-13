//! Focused regression tests for non-inherited `SeededItem` pages, preserved
//! bare `charspan` and `page + charspan` locators, unsupported non-page locator
//! refusals (`byte_range`, `grid`, `line_range`), internal walk context for
//! bottom-left table cells, and non-evicting `orig` `charspan` remapping.

use turbo_analysis_layers::{KeyValuePairs, LayoutBoxes, PageBoundingBox};
use turbo_structure::pipestream::{PipestreamError, decode_document, ingest, seed_document};

use crate::wire_enc::{
    CellSpec, ProtoBuf, TextBaseSpec, enc_bbox, enc_cell, enc_group, enc_prov_charspan, enc_prov_page, enc_ref,
    enc_wrapped_text,
};

fn assert_invalid(bytes: &[u8], want_ref: &str, want_detail: &str) {
    let err = ingest(bytes).err().unwrap_or_else(|| panic!("expected refusal ({want_ref}: {want_detail}), got Ok"));
    match &err {
        PipestreamError::Invalid { self_ref, detail } => {
            assert!(self_ref.contains(want_ref), "expected ref {want_ref:?}, got {self_ref:?} ({detail})");
            assert!(
                detail.to_ascii_lowercase().contains(&want_detail.to_ascii_lowercase()),
                "expected {want_detail:?} in {detail:?}"
            );
        }
        other => panic!("expected PipestreamError::Invalid, got {other:?}"),
    }
}

#[test]
fn bare_charspan_and_page_plus_charspan_preserve_charspans_without_boxes() {
    let bare_cs = [enc_prov_charspan(None, None, Some((2, 5)))];
    let page_cs = [enc_prov_charspan(Some(1), None, Some((2, 5)))];
    let boxed_cs = [enc_prov_charspan(Some(1), Some(&enc_bbox(10.0, 20.0, 110.0, 40.0, 1)), Some((2, 5)))];

    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0", "#/texts/1", "#/texts/2"]));
    pb.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec { prov: &bare_cs, ..TextBaseSpec::simple("#/texts/0", 17, "0123456789") },
            |_| {},
        ),
    );
    pb.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec { prov: &page_cs, ..TextBaseSpec::simple("#/texts/1", 17, "abcdefghij") },
            |_| {},
        ),
    );
    pb.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec { prov: &boxed_cs, ..TextBaseSpec::simple("#/texts/2", 17, "klmnopqrst") },
            |_| {},
        ),
    );

    let (doc, locator) = seed_document(&pb.into_bytes()).expect("bare and page+charspan seed cleanly");
    let boxes = doc.get::<LayoutBoxes>().unwrap();

    let bare = locator.items_for_ref("#/texts/0")[0];
    assert_eq!(bare.page, None);
    assert!(bare.pages.is_empty());
    assert_eq!(bare.bbox, None);
    assert!(bare.bboxes.is_empty());
    assert_eq!(bare.charspans, vec![(2, 5)]);
    assert_eq!(boxes.overlapping(bare.span).count(), 0);

    let paged = locator.items_for_ref("#/texts/1")[0];
    assert_eq!(paged.page, Some(1));
    assert_eq!(paged.pages, vec![1]);
    assert_eq!(paged.bbox, None);
    assert!(paged.bboxes.is_empty());
    assert_eq!(paged.charspans, vec![(2, 5)]);
    assert_eq!(boxes.overlapping(paged.span).count(), 0);

    let boxed = locator.items_for_ref("#/texts/2")[0];
    assert_eq!(boxed.page, Some(1));
    assert_eq!(boxed.pages, vec![1]);
    assert_eq!(boxed.bbox, Some(PageBoundingBox::new(1, 10.0, 20.0, 110.0, 40.0)));
    assert_eq!(boxed.charspans, vec![(2, 5)]);
    let sub_boxes: Vec<_> = boxes.overlapping(boxed.span).collect();
    assert_eq!(sub_boxes.len(), 1);
    assert_eq!(&doc.source()[sub_boxes[0].span.range()], "mno");
}

#[test]
fn refuses_unsupported_non_page_provenance_locators_by_name() {
    for (field, want_name) in [(5u32, "byte_range"), (6, "grid"), (8, "line_range")] {
        for with_page in [false, true] {
            let mut prov = ProtoBuf::new();
            if with_page {
                prov.int32(1, 1);
            }
            prov.msg(field, |loc| {
                loc.int32(1, 1).int32(2, 4);
            });
            let prov_bytes = [prov.into_bytes()];
            let mut pb = ProtoBuf::new();
            pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
            pb.raw_bytes(
                7,
                &enc_wrapped_text(
                    6,
                    &TextBaseSpec { prov: &prov_bytes, ..TextBaseSpec::simple("#/texts/0", 17, "located text") },
                    |_| {},
                ),
            );
            let wire = pb.into_bytes();
            let raw = decode_document(&wire).expect("raw decode records unsupported locator");
            assert_eq!(raw.texts[0].variant.as_ref().unwrap().base().prov[0].unsupported_locator, Some(want_name));
            assert_invalid(&wire, "#/texts/0", want_name);
        }
    }

    // GraphCell carrying a field-5 byte_range locator is also refused by name.
    let mut cell_prov = ProtoBuf::new();
    cell_prov.msg(5, |br| {
        br.uint64(1, 0).uint64(2, 8);
    });
    let mut kv_pb = ProtoBuf::new();
    kv_pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/key_value_items/0"]));
    kv_pb.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").int32(6, 13).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 1).str_val(3, "Key").raw_bytes(5, &cell_prov.into_bytes());
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 2).str_val(3, "Val");
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 1).int32(3, 2);
            });
        });
    });
    assert_invalid(&kv_pb.into_bytes(), "#/key_value_items/0", "byte_range");
}

#[test]
fn pageless_field_item_key_keeps_empty_page_while_value_child_keeps_own_page() {
    let val_prov = [enc_prov_charspan(Some(1), Some(&enc_bbox(140.0, 60.0, 260.0, 80.0, 1)), Some((0, 9)))];
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/field_regions/0"]));
    pb.raw_bytes(
        7,
        &enc_wrapped_text(
            8,
            &TextBaseSpec {
                parent: Some("#/field_items/0"),
                prov: &val_prov,
                ..TextBaseSpec::simple("#/texts/0", 28, "Acme Corp")
            },
            |m| {
                m.str_val(2, "text");
            },
        ),
    );
    pb.msg(14, |fr| {
        fr.str_val(1, "#/field_regions/0")
            .raw_bytes(2, &enc_ref("#/body"))
            .raw_bytes(3, &enc_ref("#/field_items/0"))
            .int32(4, 1)
            .int32(6, 24);
    });
    pb.msg(15, |fi| {
        fi.str_val(1, "#/field_items/0")
            .raw_bytes(2, &enc_ref("#/field_regions/0"))
            .raw_bytes(3, &enc_ref("#/texts/0"))
            .int32(4, 1)
            .int32(6, 26)
            .str_val(10, "CustomerName");
    });

    let (doc, locator) = seed_document(&pb.into_bytes()).expect("pageless FieldItem key seeds cleanly");
    let src = doc.source();
    assert_eq!(doc.get::<KeyValuePairs>().unwrap().pairs().len(), 1);

    let key_item = locator.items.iter().find(|i| i.self_ref == "#/field_items/0").expect("FieldItem key item");
    assert_eq!(&src[key_item.span.range()], "CustomerName");
    assert_eq!(key_item.page, None);
    assert!(key_item.pages.is_empty());
    assert_eq!(key_item.bbox, None);
    assert!(key_item.charspans.is_empty());

    let val_item = locator.items_for_ref("#/texts/0")[0];
    assert_eq!(&src[val_item.span.range()], "Acme Corp");
    assert_eq!(val_item.page, Some(1));
    assert_eq!(val_item.pages, vec![1]);
    assert_eq!(val_item.bbox, Some(PageBoundingBox::new(1, 140.0, 60.0, 260.0, 80.0)));
    assert_eq!(val_item.charspans, vec![(0, 9)]);
}

#[test]
fn walk_context_resolves_bottom_left_cell_under_pageless_table_without_stamping_siblings() {
    let parent_prov = [enc_prov_page(1, Some(&enc_bbox(40.0, 40.0, 560.0, 90.0, 1)))];
    let cell_bl = enc_bbox(50.0, 700.0, 200.0, 680.0, 2);

    let mut pb = ProtoBuf::new();
    pb.msg(12, |entry| {
        entry.int32(1, 1).msg(2, |pg| {
            pg.msg(1, |sz| {
                sz.f64_val(1, 612.0).f64_val(2, 800.0);
            })
            .int32(3, 1);
        });
    });
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    pb.raw_bytes(
        7,
        &enc_wrapped_text(
            2,
            &TextBaseSpec {
                prov: &parent_prov,
                children: &["#/texts/1", "#/tables/0"],
                ..TextBaseSpec::simple("#/texts/0", 20, "Section One")
            },
            |m| {
                m.int32(2, 1);
            },
        ),
    );
    pb.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec { parent: Some("#/texts/0"), ..TextBaseSpec::simple("#/texts/1", 17, "Child note") },
            |_| {},
        ),
    );
    pb.msg(9, |t| {
        t.str_val(1, "#/tables/0").raw_bytes(2, &enc_ref("#/texts/0")).int32(4, 1).int32(6, 21).msg(12, |d| {
            d.int32(2, 1).int32(3, 2);
            d.raw_bytes(
                1,
                &enc_cell(&CellSpec { bbox: Some(cell_bl), ..CellSpec::new(0, 0, 1, 1, "BoxedBL", true, false, 1) }),
            );
            d.raw_bytes(1, &enc_cell(&CellSpec::new(0, 1, 1, 1, "PagelessCell", false, false, 1)));
        });
    });

    let (doc, locator) = seed_document(&pb.into_bytes()).expect("ancestor page context flips bottom-left cell");
    let child = locator.items_for_ref("#/texts/1")[0];
    assert_eq!(child.page, None);
    assert!(child.pages.is_empty());

    let cells = locator.items_for_ref("#/tables/0");
    assert_eq!(cells.len(), 2);
    assert_eq!(cells[0].page, Some(1));
    assert_eq!(cells[0].bbox, Some(PageBoundingBox::new(1, 50.0, 100.0, 200.0, 120.0)));
    assert_eq!(cells[1].page, None);
    assert!(cells[1].pages.is_empty());
    assert_eq!(cells[1].bbox, None);
    assert_eq!(doc.get::<LayoutBoxes>().unwrap().spans.len(), 2);
}

#[test]
fn remap_orig_charspans_keeps_marker_entry_box_when_marker_only_entry_cannot_project() {
    let marker_box = enc_prov_charspan(Some(1), Some(&enc_bbox(40.0, 100.0, 56.0, 118.0, 1)), Some((0, 2)));
    let body_box = enc_prov_charspan(Some(1), Some(&enc_bbox(62.0, 100.0, 260.0, 118.0, 1)), Some((3, 13)));

    let mut base = ProtoBuf::new();
    base.str_val(1, "#/texts/0")
        .raw_bytes(2, &enc_ref("#/body"))
        .int32(4, 1)
        .int32(6, 14)
        .raw_bytes(7, &marker_box)
        .raw_bytes(7, &body_box)
        .str_val(8, "1. Alpha\nBeta")
        .str_val(9, "Alpha\nBeta");
    let mut item = ProtoBuf::new();
    item.msg(3, |li| {
        li.raw_bytes(1, &base.into_bytes()).bool_val(2, true).str_val(3, "1.");
    });

    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    pb.raw_bytes(7, &item.into_bytes());

    let (doc, locator) =
        seed_document(&pb.into_bytes()).expect("ListItem with marker-only charspan entry seeds cleanly");
    let li = locator.items_for_ref("#/texts/0")[0];
    assert_eq!(li.bboxes.len(), 2);
    assert_eq!(li.charspans, vec![(0, 2), (3, 13)]);
    let boxes = doc.get::<LayoutBoxes>().unwrap();
    let lb: Vec<_> = boxes.overlapping(li.span).collect();
    assert_eq!(lb.len(), 1);
    assert_eq!(lb[0].page_box(), PageBoundingBox::new(1, 40.0, 100.0, 260.0, 118.0));
}
