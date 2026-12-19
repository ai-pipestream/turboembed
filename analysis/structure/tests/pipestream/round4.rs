//! Regression tests for cross-arena `GraphCell.item_ref` form links vs owned
//! targets, `orig`-indexed `ListItem` `ProvenanceItem.charspan` validation and
//! `LayoutBoxes` projection, PDF checkbox/radio `FieldItem` extraction into
//! `turbo:key-value-pairs`, and `O(N)` parent-child symmetry validation.

use std::time::Instant;

use turbo_analysis_layers::{KeyValuePairs, LayoutBoxes, PageBoundingBox};
use turbo_structure::pipestream::{PipestreamError, ingest, seed_document};

use crate::wire_enc::{
    CellSpec, ProtoBuf, TextBaseSpec, enc_bbox, enc_cell, enc_group, enc_group_parent, enc_prov_charspan, enc_ref,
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

fn enc_orig_list_item(
    self_ref: &str,
    parent: Option<&str>,
    orig: &str,
    text: &str,
    marker: &str,
    enumerated: bool,
    prov: &[Vec<u8>],
) -> Vec<u8> {
    let mut base = ProtoBuf::new();
    base.str_val(1, self_ref);
    if let Some(p) = parent {
        base.raw_bytes(2, &enc_ref(p));
    }
    base.int32(4, 1).int32(6, 14);
    for pr in prov {
        base.raw_bytes(7, pr);
    }
    base.str_val(8, orig).str_val(9, text);
    let mut outer = ProtoBuf::new();
    outer.msg(3, |li| {
        li.raw_bytes(1, &base.into_bytes());
        if enumerated {
            li.bool_val(2, true);
        }
        li.str_val(3, marker);
    });
    outer.into_bytes()
}

fn append_cross_arena_form_texts(pb: &mut ProtoBuf) {
    let k0_prov = [enc_prov_charspan(Some(1), Some(&enc_bbox(40.0, 80.0, 140.0, 100.0, 1)), Some((0, 9)))];
    let v0_prov = [enc_prov_charspan(Some(1), Some(&enc_bbox(150.0, 80.0, 290.0, 100.0, 1)), Some((0, 12)))];
    pb.raw_bytes(
        7,
        &enc_wrapped_text(
            7,
            &TextBaseSpec {
                parent: Some("#/field_items/0"),
                prov: &k0_prov,
                ..TextBaseSpec::simple("#/texts/0", 27, "Applicant")
            },
            |_| {},
        ),
    );
    pb.raw_bytes(
        7,
        &enc_wrapped_text(
            8,
            &TextBaseSpec {
                parent: Some("#/field_items/0"),
                prov: &v0_prov,
                ..TextBaseSpec::simple("#/texts/1", 28, "Ada Lovelace")
            },
            |m| {
                m.str_val(2, "text");
            },
        ),
    );
    pb.raw_bytes(
        7,
        &enc_wrapped_text(
            7,
            &TextBaseSpec { parent: Some("#/field_items/1"), ..TextBaseSpec::simple("#/texts/2", 27, "NDA Signed") },
            |_| {},
        ),
    );
    pb.raw_bytes(
        7,
        &enc_wrapped_text(
            8,
            &TextBaseSpec { parent: Some("#/field_items/1"), ..TextBaseSpec::simple("#/texts/3", 3, "") },
            |m| {
                m.str_val(2, "checkbox");
            },
        ),
    );
    pb.raw_bytes(
        7,
        &enc_wrapped_text(
            8,
            &TextBaseSpec { parent: Some("#/field_items/2"), ..TextBaseSpec::simple("#/texts/4", 28, "Solo Note") },
            |m| {
                m.str_val(2, "text");
            },
        ),
    );
}

fn build_canonical_cross_arena_form(form_first: bool) -> Vec<u8> {
    let mut pb = ProtoBuf::new();
    let order =
        if form_first { ["#/form_items/0", "#/field_regions/0"] } else { ["#/field_regions/0", "#/form_items/0"] };
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &order));
    append_cross_arena_form_texts(&mut pb);

    pb.msg(14, |fr| {
        fr.str_val(1, "#/field_regions/0")
            .raw_bytes(2, &enc_ref("#/body"))
            .raw_bytes(3, &enc_ref("#/field_items/0"))
            .raw_bytes(3, &enc_ref("#/field_items/1"))
            .raw_bytes(3, &enc_ref("#/field_items/2"))
            .int32(4, 1)
            .int32(6, 24);
    });
    pb.msg(15, |fi| {
        fi.str_val(1, "#/field_items/0")
            .raw_bytes(2, &enc_ref("#/field_regions/0"))
            .raw_bytes(3, &enc_ref("#/texts/0"))
            .raw_bytes(3, &enc_ref("#/texts/1"))
            .int32(4, 1)
            .int32(6, 26)
            .str_val(10, "applicant_name");
    });
    pb.msg(15, |fi| {
        fi.str_val(1, "#/field_items/1")
            .raw_bytes(2, &enc_ref("#/field_regions/0"))
            .raw_bytes(3, &enc_ref("#/texts/2"))
            .raw_bytes(3, &enc_ref("#/texts/3"))
            .int32(4, 1)
            .int32(6, 26)
            .str_val(10, "nda_cb");
    });
    pb.msg(15, |fi| {
        fi.str_val(1, "#/field_items/2")
            .raw_bytes(2, &enc_ref("#/field_regions/0"))
            .raw_bytes(3, &enc_ref("#/texts/4"))
            .int32(4, 1)
            .int32(6, 26);
    });

    pb.msg(11, |fm| {
        fm.str_val(1, "#/form_items/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 9).msg(12, |g| {
            for (cid, lbl, txt, iref) in [
                (0, 1, "Applicant", "#/texts/0"),
                (1, 2, "Ada Lovelace", "#/texts/1"),
                (2, 1, "NDA Signed", "#/texts/2"),
                (3, 3, "", "#/texts/3"),
                (4, 2, "Solo Note", "#/texts/4"),
            ] {
                g.msg(1, |c| {
                    c.int32(1, lbl).int32(2, cid).str_val(3, txt).str_val(4, txt).raw_bytes(6, &enc_ref(iref));
                });
            }
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 0).int32(3, 1);
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 2).int32(3, 3);
            });
        });
    });
    pb.into_bytes()
}

#[test]
fn cross_arena_form_graph_and_field_region_succeed_in_both_orders_and_refuse_conflicts() {
    for form_first in [false, true] {
        let (doc, locator) =
            seed_document(&build_canonical_cross_arena_form(form_first)).expect("cross-arena office/PDF form seeds");
        let src = doc.source();
        assert_eq!(src.matches("Applicant").count(), 1, "form_first={form_first} src={src:?}");
        assert_eq!(src.matches("Ada Lovelace").count(), 1, "form_first={form_first} src={src:?}");
        assert_eq!(src.matches("NDA Signed").count(), 1, "form_first={form_first} src={src:?}");
        assert_eq!(src.matches("Solo Note").count(), 1, "form_first={form_first} src={src:?}");

        let kv = doc.get::<KeyValuePairs>().unwrap();
        let pairs: Vec<(&str, &str)> =
            kv.pairs().iter().map(|p| (&src[p.key.range()], &src[p.value.range()])).collect();
        assert_eq!(pairs, vec![("Applicant", "Ada Lovelace"), ("NDA Signed", "checked")]);
        assert_eq!(locator.items_for_ref("#/texts/0").len(), 1);
        assert_eq!(locator.items_for_ref("#/texts/1").len(), 1);
        assert_eq!(doc.get::<LayoutBoxes>().unwrap().spans.len(), 2);
    }

    // Duplicate GraphCell.item_ref inside one FormItem targeting an externally-owned FieldItem child is still refused.
    let mut dup_ext = ProtoBuf::new();
    dup_ext.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/field_regions/0", "#/form_items/0"]));
    dup_ext.raw_bytes(
        7,
        &enc_wrapped_text(
            7,
            &TextBaseSpec { parent: Some("#/field_items/0"), ..TextBaseSpec::simple("#/texts/0", 27, "DupKey") },
            |_| {},
        ),
    );
    dup_ext.msg(14, |fr| {
        fr.str_val(1, "#/field_regions/0").raw_bytes(2, &enc_ref("#/body")).raw_bytes(3, &enc_ref("#/field_items/0"));
    });
    dup_ext.msg(15, |fi| {
        fi.str_val(1, "#/field_items/0")
            .raw_bytes(2, &enc_ref("#/field_regions/0"))
            .raw_bytes(3, &enc_ref("#/texts/0"));
    });
    dup_ext.msg(11, |fm| {
        fm.str_val(1, "#/form_items/0").raw_bytes(2, &enc_ref("#/body")).msg(12, |g| {
            for cid in [0, 1] {
                g.msg(1, |c| {
                    c.int32(1, 1).int32(2, cid).raw_bytes(6, &enc_ref("#/texts/0"));
                });
            }
        });
    });
    assert_invalid(&dup_ext.into_bytes(), "#/form_items/0", "#/texts/0");

    // GraphCell.item_ref sharing a target owned by TableCell.ref is refused.
    let mut shared_tbl = ProtoBuf::new();
    shared_tbl.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0", "#/form_items/0"]));
    shared_tbl.raw_bytes(
        7,
        &enc_wrapped_text(
            6,
            &TextBaseSpec { parent: Some("#/tables/0"), ..TextBaseSpec::simple("#/texts/0", 17, "CellVal") },
            |_| {},
        ),
    );
    shared_tbl.msg(9, |t| {
        t.str_val(1, "#/tables/0").raw_bytes(2, &enc_ref("#/body")).raw_bytes(3, &enc_ref("#/texts/0")).msg(12, |d| {
            d.int32(2, 1).int32(3, 1);
            d.raw_bytes(
                1,
                &enc_cell(&CellSpec { ref_item: Some("#/texts/0"), ..CellSpec::new(0, 0, 1, 1, "", false, false, 0) }),
            );
        });
    });
    shared_tbl.msg(11, |fm| {
        fm.str_val(1, "#/form_items/0").raw_bytes(2, &enc_ref("#/body")).msg(12, |g| {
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
    assert_invalid(&shared_tbl.into_bytes(), "#/form_items/0", "tablecell.ref");
}

#[test]
fn list_item_orig_indexed_charspans_project_exact_layout_boxes_and_refuse_oob() {
    let orig1 = "1. First line\nsecond line";
    let text1 = "First line\nsecond line";
    assert_eq!(orig1.chars().count(), 25);
    assert_eq!(text1.chars().count(), 22);

    let full_prov = [enc_prov_charspan(Some(1), Some(&enc_bbox(60.0, 100.0, 460.0, 140.0, 1)), Some((0, 25)))];
    let split_prov = [
        enc_prov_charspan(Some(1), Some(&enc_bbox(60.0, 160.0, 450.0, 178.0, 1)), Some((0, 14))),
        enc_prov_charspan(Some(1), Some(&enc_bbox(72.0, 182.0, 430.0, 200.0, 1)), Some((14, 25))),
    ];
    let bullet_orig = "• Café line\n東京 line";
    let bullet_text = "Café line\n東京 line";
    assert_eq!(bullet_orig.chars().count(), 19);
    assert_eq!(bullet_text.chars().count(), 17);
    let bullet_prov = [
        enc_prov_charspan(Some(1), Some(&enc_bbox(60.0, 220.0, 380.0, 238.0, 1)), Some((0, 12))),
        enc_prov_charspan(Some(1), Some(&enc_bbox(72.0, 242.0, 360.0, 260.0, 1)), Some((12, 19))),
    ];

    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/groups/0"]));
    pb.raw_bytes(6, &enc_group_parent("#/groups/0", Some("#/body"), 2, 1, &["#/texts/0", "#/texts/1", "#/texts/2"]));
    pb.raw_bytes(7, &enc_orig_list_item("#/texts/0", Some("#/groups/0"), orig1, text1, "1.", true, &full_prov));
    pb.raw_bytes(
        7,
        &enc_orig_list_item(
            "#/texts/1",
            Some("#/groups/0"),
            "2. First line\nsecond line",
            text1,
            "2.",
            true,
            &split_prov,
        ),
    );
    pb.raw_bytes(
        7,
        &enc_orig_list_item("#/texts/2", Some("#/groups/0"), bullet_orig, bullet_text, "•", false, &bullet_prov),
    );

    let (doc, locator) = seed_document(&pb.into_bytes()).expect("ListItems with orig-indexed charspans seed cleanly");
    let src = doc.source();
    let boxes = doc.get::<LayoutBoxes>().unwrap();

    let li0 = locator.items_for_ref("#/texts/0")[0];
    assert_eq!(&src[li0.span.range()], "First line\nsecond line");
    let li0_boxes: Vec<_> = boxes.overlapping(li0.span).collect();
    assert_eq!(li0_boxes.len(), 1);
    assert_eq!(&src[li0_boxes[0].span.range()], "First line\nsecond line");
    assert_eq!(li0_boxes[0].page_box(), PageBoundingBox::new(1, 60.0, 100.0, 460.0, 140.0));

    let li1 = locator.items_for_ref("#/texts/1")[0];
    let li1_boxes: Vec<_> = boxes.overlapping(li1.span).collect();
    assert_eq!(li1_boxes.len(), 2);
    assert_eq!(&src[li1_boxes[0].span.range()], "First line");
    assert_eq!(li1_boxes[0].page_box(), PageBoundingBox::new(1, 60.0, 160.0, 450.0, 178.0));
    assert_eq!(&src[li1_boxes[1].span.range()], "second line");
    assert_eq!(li1_boxes[1].page_box(), PageBoundingBox::new(1, 72.0, 182.0, 430.0, 200.0));

    let li2 = locator.items_for_ref("#/texts/2")[0];
    let li2_boxes: Vec<_> = boxes.overlapping(li2.span).collect();
    assert_eq!(li2_boxes.len(), 2);
    assert_eq!(&src[li2_boxes[0].span.range()], "Café line");
    assert_eq!(&src[li2_boxes[1].span.range()], "東京 line");

    // Out-of-bounds charspan [0, 26) exceeding max(text=22, orig=25) is strictly refused.
    let oob_prov = [enc_prov_charspan(Some(1), Some(&enc_bbox(60.0, 100.0, 460.0, 140.0, 1)), Some((0, 26)))];
    let mut bad_pb = ProtoBuf::new();
    bad_pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    bad_pb.raw_bytes(7, &enc_orig_list_item("#/texts/0", Some("#/body"), orig1, text1, "1.", true, &oob_prov));
    assert_invalid(&bad_pb.into_bytes(), "#/texts/0", "charspan");
}

#[test]
fn pdf_checkbox_and_radio_field_items_emit_key_value_pairs() {
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/field_regions/0"]));

    let box1 = [enc_prov_charspan(Some(1), Some(&enc_bbox(50.0, 90.0, 220.0, 110.0, 1)), Some((0, 12)))];
    let box1_v = [enc_prov_charspan(Some(1), Some(&enc_bbox(230.0, 90.0, 250.0, 110.0, 1)), Some((0, 3)))];
    for (idx, parent, lbl, txt, prov) in [
        (0, "#/field_items/0", 27, "Accept terms", &box1[..]),
        (1, "#/field_items/0", 3, "Yes", &box1_v[..]),
        (2, "#/field_items/1", 27, "Newsletter", &[]),
        (3, "#/field_items/1", 4, "Off", &[]),
        (4, "#/field_items/2", 27, "Billing tier", &[]),
        (5, "#/field_items/2", 3, "", &[]),
        (6, "#/field_items/3", 27, "Auto-renew", &[]),
        (7, "#/field_items/3", 4, "", &[]),
    ] {
        pb.raw_bytes(
            7,
            &enc_wrapped_text(
                6,
                &TextBaseSpec {
                    parent: Some(parent),
                    prov,
                    ..TextBaseSpec::simple(&format!("#/texts/{idx}"), lbl, txt)
                },
                |_| {},
            ),
        );
    }

    pb.msg(14, |fr| {
        fr.str_val(1, "#/field_regions/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 24);
        for fi in 0..4 {
            fr.raw_bytes(3, &enc_ref(&format!("#/field_items/{fi}")));
        }
    });
    for (fi, fname, fval) in [
        (0, "accept_terms", Some("Yes")),
        (1, "newsletter", Some("Off")),
        (2, "tier_radio", Some("Enterprise")),
        (3, "auto_renew", None),
    ] {
        pb.msg(15, |f| {
            f.str_val(1, &format!("#/field_items/{fi}"))
                .raw_bytes(2, &enc_ref("#/field_regions/0"))
                .raw_bytes(3, &enc_ref(&format!("#/texts/{}", fi * 2)))
                .raw_bytes(3, &enc_ref(&format!("#/texts/{}", fi * 2 + 1)))
                .int32(4, 1)
                .int32(6, 26)
                .str_val(10, fname);
            if let Some(v) = fval {
                f.str_val(16, v);
            }
        });
    }

    let (doc, _) = seed_document(&pb.into_bytes()).expect("checkbox and radio FieldItems seed cleanly");
    let src = doc.source();
    let kv = doc.get::<KeyValuePairs>().unwrap();
    let pairs: Vec<(&str, &str)> = kv.pairs().iter().map(|p| (&src[p.key.range()], &src[p.value.range()])).collect();
    assert_eq!(
        pairs,
        vec![
            ("Accept terms", "Yes"),
            ("Newsletter", "Off"),
            ("Billing tier", "Enterprise"),
            ("Auto-renew", "unchecked"),
        ]
    );
    assert_eq!(doc.get::<LayoutBoxes>().unwrap().spans.len(), 2);
}

#[test]
fn large_container_10000_parented_children_validates_in_linear_time() {
    let n = 10_000usize;
    let child_refs: Vec<String> = (0..n).map(|i| format!("#/texts/{i}")).collect();
    let child_slices: Vec<&str> = child_refs.iter().map(String::as_str).collect();
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &child_slices));
    for (i, self_ref) in child_refs.iter().enumerate() {
        let txt = if i % 2 == 0 { "Line alpha" } else { "Line beta" };
        pb.raw_bytes(
            7,
            &enc_wrapped_text(
                6,
                &TextBaseSpec { parent: Some("#/body"), ..TextBaseSpec::simple(self_ref, 17, txt) },
                |_| {},
            ),
        );
    }
    let wire = pb.into_bytes();

    // Warm once, then assert O(N) wall time well below quadratic bounds under parallel test load.
    let (_, warm_loc) = seed_document(&wire).expect("10,000-child #/body seeds cleanly");
    assert_eq!(warm_loc.items.len(), n);

    let mut elapsed = std::time::Duration::MAX;
    for _ in 0..3 {
        let t0 = Instant::now();
        let (_, loc) = seed_document(&wire).expect("10,000-child #/body seeds cleanly");
        elapsed = elapsed.min(t0.elapsed());
        assert_eq!(loc.items.len(), n);
        if elapsed.as_millis() < 500 {
            break;
        }
    }
    assert!(elapsed.as_millis() < 500, "10,000-child symmetry + seed took {elapsed:?} (expected < 500 ms)");
}
