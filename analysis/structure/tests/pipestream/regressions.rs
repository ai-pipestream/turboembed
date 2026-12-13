//! Regression tests for strict `OffsetTable` span bounds and reverse item-local
//! lookups, document-wide table cell budgets, `TableData.unplaced_cells`
//! layout emission, and bottom-left `TableCell.bbox` page-height `f32`
//! overflow validation.

use std::time::Instant;

use turbo_analysis::{Document, Span, ViewId};
use turbo_analysis_layers::{Block, LayoutBoxes, Structure, Tables};
use turbo_structure::pipestream::{PipestreamError, ingest, seed_document};

use crate::wire_enc::{
    CellSpec, ProtoBuf, TextBaseSpec, enc_bbox, enc_cell, enc_group, enc_prov_page, enc_ref, enc_wrapped_text,
};

fn assert_invalid_ref<T>(res: Result<T, PipestreamError>, want_ref: &str, want_detail: &str) {
    let Some(err) = res.err() else {
        panic!("expected PipestreamError::Invalid ({want_ref}: {want_detail}), got Ok");
    };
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
fn strict_offset_table_locator_rejects_mid_codepoint_and_round_trips_reverse_units() {
    // Build a multi-stride (> 768 bytes) item mixing ASCII, 2-byte BMP, 3-byte CJK,
    // and 4-byte astral surrogate-pair scalars followed by a second item.
    let segment = "Café 🚀 東京 Zürich 🧪 𝄞 delta ";
    let long_item_text = segment.repeat(24);
    assert!(long_item_text.len() > 768);

    let mut wire = ProtoBuf::new();
    wire.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0", "#/texts/1"]));
    wire.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/0", 17, long_item_text.trim_end()), |_| {}));
    wire.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/1", 17, "Trailing Café 🚀 tail"), |_| {}));

    let (doc, locator) = seed_document(&wire.into_bytes()).expect("valid document");
    let src = doc.source();
    let len = src.len() as u32;

    // Locate known multi-byte positions in #/texts/0:
    // "Café 🚀 東京":
    // 'C'(0..1), 'a'(1..2), 'f'(2..3), 'é'(3..5), ' '(5..6), '🚀'(6..10), ' '(10..11), '東'(11..14), '京'(14..17)
    let mid_spans = [
        Span::new(4, 5),   // inside 2-byte 'é' (3..5)
        Span::new(3, 4),   // start boundary, mid-char end inside 'é'
        Span::new(7, 9),   // inside 4-byte '🚀' (6..10)
        Span::new(8, 8),   // empty span inside 4-byte '🚀'
        Span::new(12, 15), // cutting across 3-byte '東' and '京'
    ];
    for bad in mid_spans {
        assert_invalid_ref(locator.try_locate(bad), "ViewId::SOURCE", "cuts a character");
        assert_eq!(
            locator.locate_in_view(&doc, ViewId::SOURCE, bad).unwrap_err(),
            doc.map_span(ViewId::SOURCE, ViewId::SOURCE, bad).unwrap_err(),
        );
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| locator.locate(bad)));
        assert!(caught.is_err(), "locate({bad:?}) must panic rather than snap");
    }

    // Out-of-bounds and inverted spans on try_locate and locate_in_view(ViewId::SOURCE).
    for oob in [Span::new(0, len + 1), Span::new(len + 1, len + 1), Span { start: 10, end: 5 }] {
        assert!(matches!(locator.try_locate(oob), Err(PipestreamError::Invalid { .. })));
        assert_eq!(
            locator.locate_in_view(&doc, ViewId::SOURCE, oob).unwrap_err(),
            doc.map_span(ViewId::SOURCE, ViewId::SOURCE, oob).unwrap_err(),
        );
    }
    let wrong_doc = Document::new("short");
    assert!(locator.locate_in_view(&wrong_doc, ViewId::SOURCE, Span::new(0, 5)).is_err());

    // Exhaustively verify O(1) OffsetTable item offsets and reverse round-trips across all strides.
    for item in &locator.items {
        let own = &src[item.span.range()];
        let boundaries: Vec<usize> = own.char_indices().map(|(i, _)| i).chain(std::iter::once(own.len())).collect();
        for pair in boundaries.windows(2) {
            let (a, b) = (pair[0] as u32, pair[1] as u32);
            let q = Span::new(item.span.start + a, item.span.start + b);
            let hits = locator.try_locate(q).expect("valid char boundary span");
            assert_eq!(hits.len(), 1);
            let h = &hits[0];
            let want_u16_a = own[..a as usize].encode_utf16().count() as u32;
            let want_u16_b = want_u16_a + own[a as usize..b as usize].encode_utf16().count() as u32;
            let want_cp_a = own[..a as usize].chars().count() as u32;
            let want_cp_b = want_cp_a + own[a as usize..b as usize].chars().count() as u32;
            assert_eq!(h.bytes, (a, b));
            assert_eq!(h.utf16, (want_u16_a, want_u16_b));
            assert_eq!(h.chars, (want_cp_a, want_cp_b));

            // Reverse item-local lookups round-trip back to the exact ViewId::SOURCE Span.
            assert_eq!(locator.item_bytes_to_source(item, h.bytes.0, h.bytes.1).unwrap(), q);
            assert_eq!(locator.item_utf16_to_source(item, h.utf16.0, h.utf16.1).unwrap(), q);
            assert_eq!(locator.item_chars_to_source(item, h.chars.0, h.chars.1).unwrap(), q);
        }
    }

    // Reverse lookup refusals: unpaired UTF-16 surrogate, item-local out-of-bounds, and inverted ranges.
    let item0 = locator.items_for_ref("#/texts/0")[0];
    // In "Café 🚀 ...", '🚀' occupies item UTF-16 units 5..7; offset 6 splits the surrogate pair.
    assert_invalid_ref(locator.item_utf16_to_source(item0, 5, 6), "#/texts/0", "surrogate");
    assert_invalid_ref(locator.item_utf16_to_source(item0, 6, 7), "#/texts/0", "surrogate");
    assert_invalid_ref(locator.item_utf16_to_source(item0, 6, 6), "#/texts/0", "surrogate");

    let item0_u16_len = src[item0.span.range()].encode_utf16().count() as u32;
    let item0_cp_len = src[item0.span.range()].chars().count() as u32;
    // item0_u16_len + 1 is still < total document UTF-16 length (because #/texts/1 follows),
    // yet must be refused because it exceeds item0's own span.
    assert_invalid_ref(locator.item_utf16_to_source(item0, 0, item0_u16_len + 1), "#/texts/0", "exceeds");
    assert_invalid_ref(locator.item_chars_to_source(item0, 0, item0_cp_len + 1), "#/texts/0", "exceeds");
    assert_invalid_ref(locator.item_bytes_to_source(item0, 0, item0.span.len() + 1), "#/texts/0", "exceeds");
    assert_invalid_ref(locator.item_utf16_to_source(item0, 4, 2), "#/texts/0", "ends before it starts");
    assert_invalid_ref(locator.item_chars_to_source(item0, 4, 2), "#/texts/0", "ends before it starts");
    assert_invalid_ref(locator.item_bytes_to_source(item0, 4, 5), "#/texts/0", "cuts a character");
}

#[test]
fn refuses_multi_table_cell_budget_and_sparse_grid_amplification_fast() {
    // 100 empty 1000x1000 TableItems (100,000,000 declared cells in ~3 KB wire bytes).
    let mut amp = ProtoBuf::new();
    let refs: Vec<String> = (0..100).map(|i| format!("#/tables/{i}")).collect();
    let ref_slices: Vec<&str> = refs.iter().map(String::as_str).collect();
    amp.raw_bytes(5, &enc_group("#/body", 0, 1, &ref_slices));
    for r in &refs {
        amp.msg(9, |t| {
            t.str_val(1, r).int32(6, 21).msg(12, |d| {
                d.int32(2, 1000).int32(3, 1000);
            });
        });
    }
    let payload = amp.into_bytes();
    assert!(payload.len() < 8_192);

    let t0 = Instant::now();
    let res = seed_document(&payload);
    let elapsed = t0.elapsed();
    assert_invalid_ref(res, "#/tables/2", "2000000");
    assert!(elapsed.as_millis() < 500, "table budget check took {elapsed:?} (expected < 500 ms)");

    // Cross-arena budget: two 800x1000 tables (1,600,000) + one 800x1000 picture tabular_chart (2,400,000 > 2,000,000).
    let mut cross = ProtoBuf::new();
    cross.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0", "#/tables/1", "#/pictures/0"]));
    for i in 0..2 {
        cross.msg(9, |t| {
            t.str_val(1, &format!("#/tables/{i}")).int32(6, 21).msg(12, |d| {
                d.int32(2, 800).int32(3, 1000);
            });
        });
    }
    cross.msg(8, |p| {
        p.str_val(1, "#/pictures/0").int32(6, 2).msg(5, |m| {
            m.msg(5, |tc| {
                tc.msg(4, |d| {
                    d.int32(2, 800).int32(3, 1000);
                });
            });
        });
    });
    assert_invalid_ref(ingest(&cross.into_bytes()), "#/pictures/0", "#/tables");

    // Single sparse 1000x1000 table with 1 dummy cell synthesizing 999,999 empty cells (> 250,000 cap).
    let mut sparse = ProtoBuf::new();
    sparse.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    sparse.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21).msg(12, |d| {
            d.int32(2, 1000).int32(3, 1000);
            d.raw_bytes(1, &enc_cell(&CellSpec::new(0, 0, 1, 1, "x", false, false, 0)));
        });
    });
    assert_invalid_ref(ingest(&sparse.into_bytes()), "#/tables/0", "empty cells");
}

#[test]
fn preserves_table_unplaced_cells_text_layout_boxes_and_locator_provenance() {
    let mut doc_pb = ProtoBuf::new();
    doc_pb.msg(12, |entry| {
        entry.int32(1, 1).msg(2, |pg| {
            pg.msg(1, |sz| {
                sz.f64_val(1, 612.0).f64_val(2, 800.0);
            })
            .int32(3, 1);
        });
    });
    doc_pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0", "#/tables/1"]));
    doc_pb
        .raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/0", 17, "Referenced unplaced beta"), |_| {}));

    let tbl_prov = enc_prov_page(1, Some(&enc_bbox(40.0, 100.0, 560.0, 300.0, 1)));
    let unplaced_bl_bbox = enc_bbox(80.0, 700.0, 320.0, 680.0, 2); // bottom-left on height 800 -> y in [100, 120]

    doc_pb.msg(9, |t| {
        t.str_val(1, "#/tables/0")
            .int32(4, 1)
            .int32(6, 21)
            .raw_bytes(3, &enc_ref("#/texts/0"))
            .raw_bytes(7, &tbl_prov)
            .msg(12, |d| {
                d.int32(2, 1).int32(3, 2);
                d.raw_bytes(1, &enc_cell(&CellSpec::new(0, 0, 1, 1, "Key", true, false, 1)));
                d.raw_bytes(1, &enc_cell(&CellSpec::new(0, 1, 1, 1, "42", false, false, 3)));
                // Field 12: unplaced_cells (one inline with bottom-left bbox, one via $ref to #/texts/0).
                d.raw_bytes(
                    12,
                    &enc_cell(&CellSpec {
                        bbox: Some(unplaced_bl_bbox.clone()),
                        ..CellSpec::new(0, 0, 1, 1, "Unplaced margin alpha", false, false, 0)
                    }),
                );
                d.raw_bytes(
                    12,
                    &enc_cell(&CellSpec {
                        ref_item: Some("#/texts/0"),
                        ..CellSpec::new(0, 0, 1, 1, "", false, false, 0)
                    }),
                );
            });
    });

    // #/tables/1: 0x0 grid dimensions carrying only unplaced_cells.
    doc_pb.msg(9, |t| {
        t.str_val(1, "#/tables/1").int32(4, 1).int32(6, 21).msg(12, |d| {
            d.raw_bytes(12, &enc_cell(&CellSpec::new(0, 0, 0, 0, "Unanchored gamma cell", false, false, 0)));
        });
    });

    let (doc, locator) = seed_document(&doc_pb.into_bytes()).expect("seeded with unplaced cells");
    let src = doc.source();
    assert!(src.contains("Unplaced margin alpha"), "missing inline unplaced cell in {src:?}");
    assert_eq!(src.matches("Referenced unplaced beta").count(), 1, "referenced unplaced cell must appear once");
    assert!(src.contains("Unanchored gamma cell"), "missing 0x0 table unplaced cell in {src:?}");

    // Table 0 has 2 placed cells + 2 unplaced cells, all discoverable via items_for_ref("#/tables/0").
    let t0_items = locator.items_for_ref("#/tables/0");
    assert_eq!(t0_items.len(), 4);
    assert_eq!(&src[t0_items[2].span.range()], "Unplaced margin alpha");
    assert_eq!(t0_items[2].container_ref.as_deref(), Some("#/tables/0"));
    assert!(t0_items[2].cell.is_none());
    assert_eq!(&src[t0_items[3].span.range()], "Referenced unplaced beta");
    assert_eq!(t0_items[3].self_ref, "#/texts/0");
    assert_eq!(t0_items[3].container_ref.as_deref(), Some("#/tables/0"));

    // Flipped bottom-left bbox on the inline unplaced cell is recorded in LayoutBoxes.
    let boxes = doc.get::<LayoutBoxes>().unwrap();
    let alpha_box = boxes.covering_at(t0_items[2].span.start).expect("layout box on unplaced cell");
    assert_eq!(
        (alpha_box.page, alpha_box.x0, alpha_box.y0, alpha_box.x1, alpha_box.y1),
        (1, 80.0, 100.0, 320.0, 120.0)
    );

    // Structure records Paragraph blocks for unplaced cells outside Block::Table.
    let st = doc.get::<Structure>().unwrap();
    assert_eq!(st.kind.iter().filter(|&&k| k == Block::Paragraph).count(), 3);
    assert_eq!(doc.get::<Tables>().unwrap().table_bounds.len(), 1);

    let located = locator.try_locate(t0_items[2].span).unwrap();
    assert_eq!(located.len(), 1);
    assert_eq!(located[0].item.container_ref.as_deref(), Some("#/tables/0"));
}

#[test]
fn refuses_bottom_left_table_cell_bbox_overflowing_f32_after_page_height_flip() {
    // Page height 1.0e38 and bottom-left b = -3.0e38 (with t = -20.0 >= b) are each finite in f32 alone,
    // while height - b = 4.0e38 overflows f32::MAX (3.4028235e38).
    let overflow_bl_bbox = enc_bbox(10.0, -20.0, 100.0, -3.0e38, 2);
    let page_prov = enc_prov_page(1, None);

    // 1. Placed cell in TableData.table_cells with TableItem.prov page_no = 1.
    // 2. Placed cell in TableData.grid with TableData.row_prov page_no = 1.
    // 3. Unplaced cell in TableData.unplaced_cells with TableItem.prov page_no = 1.
    for mode in 0..3 {
        let mut pb = ProtoBuf::new();
        pb.msg(12, |entry| {
            entry.int32(1, 1).msg(2, |pg| {
                pg.msg(1, |sz| {
                    sz.f64_val(1, 612.0).f64_val(2, 1.0e38);
                })
                .int32(3, 1);
            });
        });
        pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
        pb.msg(9, |t| {
            t.str_val(1, "#/tables/0").int32(4, 1).int32(6, 21);
            if mode != 1 {
                t.raw_bytes(7, &page_prov);
            }
            t.msg(12, |d| {
                d.int32(2, 1).int32(3, 1);
                let bad_cell = enc_cell(&CellSpec {
                    bbox: Some(overflow_bl_bbox.clone()),
                    ..CellSpec::new(0, 0, 1, 1, "overflow", false, false, 0)
                });
                match mode {
                    0 => {
                        d.raw_bytes(1, &bad_cell);
                    }
                    1 => {
                        d.raw_bytes(8, &page_prov);
                        d.msg(4, |row| {
                            row.raw_bytes(1, &bad_cell);
                        });
                    }
                    _ => {
                        d.raw_bytes(1, &enc_cell(&CellSpec::new(0, 0, 1, 1, "ok", false, false, 0)));
                        d.raw_bytes(12, &bad_cell);
                    }
                }
            });
        });
        assert_invalid_ref(seed_document(&pb.into_bytes()), "#/tables/0", "page-adjusted bbox");
    }
}
