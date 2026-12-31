//! Multi-page boxed provenance `charspan` projection under `orig` remapping,
//! empty `(0, 0)` and whitespace-only `charspan` skipping, table and graph
//! cell-ref targets, single-page union pins, and inline override stamping.

use turbo_analysis_layers::{LayoutBoxes, PageBoundingBox};
use turbo_structure::pipestream::{PipestreamError, seed_document};

use crate::wire_enc::{
    CellSpec, ProtoBuf, TextBaseSpec, enc_bbox, enc_cell, enc_group, enc_group_parent, enc_prov_charspan,
    enc_prov_page, enc_ref, enc_wrapped_text,
};

fn refusal(bytes: Vec<u8>) -> (String, String) {
    match seed_document(&bytes) {
        Err(PipestreamError::Invalid { self_ref, detail }) => (self_ref, detail),
        other => panic!("expected an Invalid refusal, got {:?}", other.map(|(d, _)| d.source().to_owned())),
    }
}

fn enc_orig_text_item(self_ref: &str, parent: Option<&str>, orig: &str, text: &str, prov: &[Vec<u8>]) -> Vec<u8> {
    let mut base = ProtoBuf::new();
    base.str_val(1, self_ref);
    if let Some(p) = parent {
        base.raw_bytes(2, &enc_ref(p));
    }
    base.int32(4, 1).int32(6, 17);
    for pr in prov {
        base.raw_bytes(7, pr);
    }
    base.str_val(8, orig).str_val(9, text);
    let mut outer = ProtoBuf::new();
    outer.msg(6, |inner| {
        inner.raw_bytes(1, &base.into_bytes());
    });
    outer.into_bytes()
}

fn single_text_doc(orig: &str, text: &str, prov: &[Vec<u8>]) -> Vec<u8> {
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    pb.raw_bytes(7, &enc_orig_text_item("#/texts/0", Some("#/body"), orig, text, prov));
    pb.into_bytes()
}

fn p1_p2_marker_and_body_prov(second_page: i32) -> [Vec<u8>; 2] {
    [
        enc_prov_charspan(Some(1), Some(&enc_bbox(5.0, 10.0, 25.0, 30.0, 1)), Some((0, 2))),
        enc_prov_charspan(Some(second_page), Some(&enc_bbox(30.0, 10.0, 130.0, 30.0, 1)), Some((3, 8))),
    ]
}

fn table_cell_ref_doc(orig: &str, text: &str, prov: &[Vec<u8>], inline_text: &str, unplaced: bool) -> Vec<u8> {
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    pb.raw_bytes(7, &enc_orig_text_item("#/texts/0", Some("#/tables/0"), orig, text, prov));
    pb.msg(9, |t| {
        t.str_val(1, "#/tables/0")
            .raw_bytes(2, &enc_ref("#/body"))
            .raw_bytes(3, &enc_ref("#/texts/0"))
            .int32(4, 1)
            .int32(6, 21)
            .msg(12, |d| {
                if unplaced {
                    d.int32(2, 1).int32(3, 1);
                    d.raw_bytes(1, &enc_cell(&CellSpec::new(0, 0, 1, 1, "Hdr", true, false, 1)));
                    d.raw_bytes(
                        12,
                        &enc_cell(&CellSpec {
                            ref_item: Some("#/texts/0"),
                            ..CellSpec::new(0, 0, 0, 0, inline_text, false, false, 0)
                        }),
                    );
                } else {
                    d.int32(2, 1).int32(3, 1);
                    d.raw_bytes(
                        1,
                        &enc_cell(&CellSpec {
                            ref_item: Some("#/texts/0"),
                            ..CellSpec::new(0, 0, 1, 1, inline_text, false, false, 1)
                        }),
                    );
                }
            });
    });
    pb.into_bytes()
}

fn non_leaf_table_cell_doc(prov: &[Vec<u8>]) -> Vec<u8> {
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    let parent = TextBaseSpec {
        parent: Some("#/tables/0"),
        prov,
        children: &["#/texts/1"],
        ..TextBaseSpec::simple("#/texts/0", 17, "AA BB CC")
    };
    pb.raw_bytes(7, &enc_wrapped_text(6, &parent, |_| {}));
    let child = TextBaseSpec { parent: Some("#/texts/0"), ..TextBaseSpec::simple("#/texts/1", 17, "DD") };
    pb.raw_bytes(7, &enc_wrapped_text(6, &child, |_| {}));
    pb.msg(9, |t| {
        t.str_val(1, "#/tables/0")
            .raw_bytes(2, &enc_ref("#/body"))
            .raw_bytes(3, &enc_ref("#/texts/0"))
            .int32(4, 1)
            .int32(6, 21)
            .msg(12, |d| {
                d.int32(2, 1).int32(3, 1);
                d.raw_bytes(
                    1,
                    &enc_cell(&CellSpec {
                        ref_item: Some("#/texts/0"),
                        ..CellSpec::new(0, 0, 1, 1, "", false, false, 1)
                    }),
                );
            });
    });
    pb.into_bytes()
}

fn kv_graph_cell_doc(value_ref: &str, texts_and_groups: impl FnOnce(&mut ProtoBuf)) -> Vec<u8> {
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/key_value_items/0"]));
    texts_and_groups(&mut pb);
    pb.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0")
            .raw_bytes(2, &enc_ref("#/body"))
            .raw_bytes(3, &enc_ref(value_ref))
            .int32(4, 1)
            .int32(6, 13)
            .msg(12, |g| {
                g.msg(1, |c| {
                    c.int32(1, 1).int32(2, 0).str_val(3, "Key");
                });
                g.msg(1, |c| {
                    c.int32(1, 2).int32(2, 1).raw_bytes(6, &enc_ref(value_ref));
                });
                g.msg(2, |l| {
                    l.int32(1, 1).int32(2, 0).int32(3, 1);
                });
            });
    });
    pb.into_bytes()
}

#[test]
fn multi_page_partial_remap_cleared_charspans_are_refused_by_name() {
    let prov = p1_p2_marker_and_body_prov(2);

    // Partial clear: marker [0, 2) clears to None on page 1 while [3, 8) maps to [0, 5) on page 2.
    let (self_ref, detail) = refusal(single_text_doc("1. AA BB CC", "AA BB CC", &prov));
    assert_eq!(self_ref, "#/texts/0");
    assert!(detail.contains("multi-page provenance charspan"), "{detail}");
}

fn boxes(wire: &[u8]) -> Vec<(String, PageBoundingBox)> {
    let (doc, _) = seed_document(wire).expect("seeds");
    doc.get::<LayoutBoxes>().unwrap().iter().map(|b| (doc.source()[b.span.range()].to_owned(), b.page_box())).collect()
}

#[test]
fn charspans_of_a_text_changed_inside_the_item_count_in_the_text() {
    // gRParse read "single-" at the foot of page 1 and "view graphs" at the top of page 2,
    // joined the word in `text`, kept `orig` as read, and moved each charspan with the text.
    let joined = [
        enc_prov_charspan(Some(1), Some(&enc_bbox(5.0, 10.0, 25.0, 30.0, 1)), Some((0, 6))),
        enc_prov_charspan(Some(2), Some(&enc_bbox(30.0, 10.0, 130.0, 30.0, 1)), Some((6, 17))),
    ];
    let want = vec![
        ("single".to_owned(), PageBoundingBox::new(1, 5.0, 10.0, 25.0, 30.0)),
        ("view graphs".to_owned(), PageBoundingBox::new(2, 30.0, 10.0, 130.0, 30.0)),
    ];
    assert_eq!(boxes(&single_text_doc("single- view graphs", "singleview graphs", &joined)), want);
    assert_eq!(boxes(&table_cell_ref_doc("single- view graphs", "singleview graphs", &joined, "", false)), want);

    // An `orig` that shares nothing with the text changes nothing: the slots count in the text.
    let prov = p1_p2_marker_and_body_prov(2);
    assert_eq!(
        boxes(&single_text_doc("ZZZ", "AA BB CC", &prov)),
        vec![
            ("AA".to_owned(), PageBoundingBox::new(1, 5.0, 10.0, 25.0, 30.0)),
            ("BB CC".to_owned(), PageBoundingBox::new(2, 30.0, 10.0, 130.0, 30.0)),
        ]
    );

    // A slot that reaches past the text is refused by name, never clamped: [6, 19) counts in
    // `orig` (19 characters), and the text has 17.
    let past = [
        enc_prov_charspan(Some(1), Some(&enc_bbox(5.0, 10.0, 25.0, 30.0, 1)), Some((0, 6))),
        enc_prov_charspan(Some(2), Some(&enc_bbox(30.0, 10.0, 130.0, 30.0, 1)), Some((6, 19))),
    ];
    let (self_ref, detail) = refusal(single_text_doc("single- view graphs", "singleview graphs", &past));
    assert_eq!(self_ref, "#/texts/0");
    assert!(detail.contains("exceeds item text length 17"), "{detail}");
}

#[test]
fn table_and_graph_cell_refs_refuse_multi_page_remap_cleared_charspans() {
    let prov = p1_p2_marker_and_body_prov(2);

    let (self_ref, detail) = refusal(table_cell_ref_doc("1. AA BB CC", "AA BB CC", &prov, "", false));
    assert_eq!(self_ref, "#/tables/0");
    assert!(detail.contains("multi-page provenance charspan"), "{detail}");

    let (u_ref, u_detail) = refusal(table_cell_ref_doc("1. AA BB CC", "AA BB CC", &prov, "", true));
    assert_eq!(u_ref, "#/texts/0");
    assert!(u_detail.contains("multi-page provenance charspan"), "{u_detail}");

    // KeyValueItem GraphCell.item_ref referencing the same multi-page cleared item also refuses.
    let mut kv_pb = ProtoBuf::new();
    kv_pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/key_value_items/0"]));
    kv_pb.raw_bytes(7, &enc_orig_text_item("#/texts/0", Some("#/key_value_items/0"), "1. AA BB CC", "AA BB CC", &prov));
    kv_pb.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0")
            .raw_bytes(2, &enc_ref("#/body"))
            .raw_bytes(3, &enc_ref("#/texts/0"))
            .int32(4, 1)
            .int32(6, 13)
            .msg(12, |g| {
                g.msg(1, |c| {
                    c.int32(1, 1).int32(2, 0).str_val(3, "Key");
                });
                g.msg(1, |c| {
                    c.int32(1, 2).int32(2, 1).raw_bytes(6, &enc_ref("#/texts/0"));
                });
                g.msg(2, |l| {
                    l.int32(1, 1).int32(2, 0).int32(3, 1);
                });
            });
    });
    let (kv_ref, kv_detail) = refusal(kv_pb.into_bytes());
    assert_eq!(kv_ref, "#/key_value_items/0");
    assert!(kv_detail.contains("multi-page provenance charspan"), "{kv_detail}");
}

#[test]
fn empty_and_whitespace_charspans_skip_cleanly_while_all_empty_multi_page_refuses() {
    let empty_plus_real = [
        enc_prov_charspan(Some(1), Some(&enc_bbox(5.0, 10.0, 25.0, 30.0, 1)), Some((0, 0))),
        enc_prov_charspan(Some(2), Some(&enc_bbox(30.0, 10.0, 130.0, 30.0, 1)), Some((0, 5))),
    ];
    let want_p2 = PageBoundingBox::new(2, 30.0, 10.0, 130.0, 30.0);

    // Direct text item projects (0, 5) on page 2 without collapsing onto page 1.
    let (doc, _) = seed_document(&single_text_doc("AA BB CC", "AA BB CC", &empty_plus_real)).expect("seeds");
    let lb: Vec<_> =
        doc.get::<LayoutBoxes>().unwrap().iter().map(|b| (&doc.source()[b.span.range()], b.page_box())).collect();
    assert_eq!(lb, vec![("AA BB", want_p2)]);

    // TableCell.ref leaf path likewise skips (0, 0) and projects (0, 5) on page 2.
    let (tdoc, _) = seed_document(&table_cell_ref_doc("AA BB CC", "AA BB CC", &empty_plus_real, "", false)).unwrap();
    let tlb: Vec<_> =
        tdoc.get::<LayoutBoxes>().unwrap().iter().map(|b| (&tdoc.source()[b.span.range()], b.page_box())).collect();
    assert_eq!(tlb, vec![("AA BB", want_p2)]);

    // Whitespace-only charspan beside a real charspan drops the whitespace box on both paths.
    let ws_plus_real = [
        enc_prov_charspan(Some(1), Some(&enc_bbox(5.0, 10.0, 25.0, 30.0, 1)), Some((0, 2))),
        enc_prov_charspan(Some(2), Some(&enc_bbox(30.0, 10.0, 130.0, 30.0, 1)), Some((2, 7))),
    ];
    for wire in [
        single_text_doc("  AA BB CC", "  AA BB CC", &ws_plus_real),
        table_cell_ref_doc("  AA BB CC", "  AA BB CC", &ws_plus_real, "", false),
    ] {
        let (wdoc, _) = seed_document(&wire).expect("whitespace charspan drops cleanly");
        let wlb: Vec<_> =
            wdoc.get::<LayoutBoxes>().unwrap().iter().map(|b| (&wdoc.source()[b.span.range()], b.page_box())).collect();
        assert_eq!(wlb, vec![("AA BB", want_p2)]);
    }

    // All-empty charspans across two pages on non-empty text refuse instead of collapsing to page 1.
    let all_empty = [
        enc_prov_charspan(Some(1), Some(&enc_bbox(5.0, 10.0, 25.0, 30.0, 1)), Some((0, 0))),
        enc_prov_charspan(Some(2), Some(&enc_bbox(30.0, 10.0, 130.0, 30.0, 1)), Some((0, 0))),
    ];
    let (e_ref, e_detail) = refusal(single_text_doc("AA BB CC", "AA BB CC", &all_empty));
    assert_eq!(e_ref, "#/texts/0");
    assert!(e_detail.contains("multi-page provenance charspans"), "{e_detail}");
}

#[test]
fn single_page_unions_page_only_multi_page_and_inline_override_stamps_remain_intact() {
    let single_page = p1_p2_marker_and_body_prov(1);
    let want_union = PageBoundingBox::new(1, 5.0, 10.0, 130.0, 30.0);

    // Single-page partial clear (A2) keeps the page-1 union over the whole item.
    assert_eq!(
        boxes(&single_text_doc("1. AA BB CC", "AA BB CC", &single_page)),
        vec![("AA BB CC".to_owned(), want_union)]
    );
    // An `orig` that is not the text with a prefix (J2) leaves the slots counting in the text,
    // so each box keeps its own range.
    assert_eq!(
        boxes(&single_text_doc("ZZZ", "AA BB CC", &single_page)),
        vec![
            ("AA".to_owned(), PageBoundingBox::new(1, 5.0, 10.0, 25.0, 30.0)),
            ("BB CC".to_owned(), PageBoundingBox::new(1, 30.0, 10.0, 130.0, 30.0)),
        ]
    );

    // Multi-page boxes without charspans keep both pages/bboxes on SeededItem and page-1 box in LayoutBoxes.
    let page_only_boxes = [
        enc_prov_page(1, Some(&enc_bbox(5.0, 10.0, 25.0, 30.0, 1))),
        enc_prov_page(2, Some(&enc_bbox(30.0, 10.0, 130.0, 30.0, 1))),
    ];
    let (pdoc, ploc) = seed_document(&single_text_doc("ZZZ", "AA BB CC", &page_only_boxes)).expect("no-charspan pin");
    let item = ploc.items_for_ref("#/texts/0")[0];
    assert_eq!(item.pages, vec![1, 2]);
    assert_eq!(item.bboxes.len(), 2);
    assert_eq!(pdoc.get::<LayoutBoxes>().unwrap().spans.len(), 1);

    // Inline override text on TableCell strips target charspans and stamps the override cell box cleanly.
    let multi_cs = p1_p2_marker_and_body_prov(2);
    let (odoc, _) =
        seed_document(&table_cell_ref_doc("1. AA BB CC", "AA BB CC", &multi_cs, "OverrideCell", false)).unwrap();
    let olb: Vec<_> =
        odoc.get::<LayoutBoxes>().unwrap().iter().map(|b| (&odoc.source()[b.span.range()], b.page)).collect();
    assert_eq!(olb, vec![("OverrideCell", 1)]);

    // Plain single-item control via TextBaseSpec remains unchanged.
    let mut plain = ProtoBuf::new();
    plain.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    plain.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec { prov: &page_only_boxes, ..TextBaseSpec::simple("#/texts/0", 17, "Plain") },
            |_| {},
        ),
    );
    assert!(seed_document(&plain.into_bytes()).is_ok());
}

#[test]
fn non_leaf_subtree_multi_page_stripped_charspans_are_refused() {
    let prov = p1_p2_marker_and_body_prov(2);

    // Non-leaf TableCell target: subtree gathering strips the parent charspans.
    let (self_ref, detail) = refusal(non_leaf_table_cell_doc(&prov));
    assert_eq!(self_ref, "#/tables/0");
    assert!(detail.contains("multi-page provenance charspan"), "{detail}");

    // KV GraphCell referencing the same non-leaf Text target.
    let kv_non_leaf = kv_graph_cell_doc("#/texts/0", |pb| {
        let parent = TextBaseSpec {
            parent: Some("#/key_value_items/0"),
            prov: &prov,
            children: &["#/texts/1"],
            ..TextBaseSpec::simple("#/texts/0", 17, "AA BB CC")
        };
        pb.raw_bytes(7, &enc_wrapped_text(6, &parent, |_| {}));
        let child = TextBaseSpec { parent: Some("#/texts/0"), ..TextBaseSpec::simple("#/texts/1", 17, "DD") };
        pb.raw_bytes(7, &enc_wrapped_text(6, &child, |_| {}));
    });
    let (kv_ref, kv_detail) = refusal(kv_non_leaf);
    assert_eq!(kv_ref, "#/key_value_items/0");
    assert!(kv_detail.contains("multi-page provenance charspan"), "{kv_detail}");

    // Group GraphCell: leaves on page 1 and page 2 each carry a boxed charspan.
    let leaf_p1 = [enc_prov_charspan(Some(1), Some(&enc_bbox(5.0, 10.0, 25.0, 30.0, 1)), Some((0, 5)))];
    let leaf_p2 = [enc_prov_charspan(Some(2), Some(&enc_bbox(30.0, 10.0, 130.0, 30.0, 1)), Some((0, 5)))];
    let group_doc = kv_graph_cell_doc("#/groups/0", |pb| {
        pb.raw_bytes(
            6,
            &enc_group_parent("#/groups/0", Some("#/key_value_items/0"), 4, 1, &["#/texts/0", "#/texts/1"]),
        );
        let t0 = TextBaseSpec {
            parent: Some("#/groups/0"),
            prov: &leaf_p1,
            ..TextBaseSpec::simple("#/texts/0", 17, "AA BB")
        };
        pb.raw_bytes(7, &enc_wrapped_text(6, &t0, |_| {}));
        let t1 = TextBaseSpec {
            parent: Some("#/groups/0"),
            prov: &leaf_p2,
            ..TextBaseSpec::simple("#/texts/1", 17, "CC DD")
        };
        pb.raw_bytes(7, &enc_wrapped_text(6, &t1, |_| {}));
    });
    let (g_ref, g_detail) = refusal(group_doc);
    assert_eq!(g_ref, "#/key_value_items/0");
    assert!(g_detail.contains("multi-page provenance charspan"), "{g_detail}");

    // Valid single-page subtree control keeps the page-1 union over the cell text.
    let single_page = p1_p2_marker_and_body_prov(1);
    let (doc, _) = seed_document(&non_leaf_table_cell_doc(&single_page)).expect("single-page subtree seeds");
    let lb: Vec<_> =
        doc.get::<LayoutBoxes>().unwrap().iter().map(|b| (&doc.source()[b.span.range()], b.page_box())).collect();
    assert_eq!(lb, vec![("AA BB CC DD", PageBoundingBox::new(1, 5.0, 10.0, 130.0, 30.0))]);
}
