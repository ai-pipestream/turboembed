//! Regression tests for `GraphPlan` external `GraphCell.item_ref` coverage
//! (`FieldHeading(level >= 1)`, `FieldHint`-separated pairs, two-column reading
//! order, `1-to-2` fan-out, external `Group` targets, mixed external/inline
//! links, and cross-`GraphData` unparented duplicate refusals), value-child
//! `FieldItem` pairing, and whitespace-`text` `orig` fallback with exact
//! `charspan` `LayoutBoxes` projection.

use turbo_analysis_layers::{KeyValuePairs, LayoutBoxes, PageBoundingBox};
use turbo_structure::pipestream::{PipestreamError, ingest, seed_document};

use crate::wire_enc::{
    ProtoBuf, TextBaseSpec, enc_bbox, enc_group, enc_group_parent, enc_prov_charspan, enc_ref, enc_wrapped_text,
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

fn enc_orig_text(
    oneof_tag: u32,
    self_ref: &str,
    parent: Option<&str>,
    label: i32,
    orig: &str,
    text: &str,
    prov: &[Vec<u8>],
) -> Vec<u8> {
    let mut base = ProtoBuf::new();
    base.str_val(1, self_ref);
    if let Some(p) = parent {
        base.raw_bytes(2, &enc_ref(p));
    }
    base.int32(4, 1);
    if label != 0 {
        base.int32(6, label);
    }
    for pr in prov {
        base.raw_bytes(7, pr);
    }
    base.str_val(8, orig).str_val(9, text);
    let mut outer = ProtoBuf::new();
    outer.msg(oneof_tag, |inner| {
        inner.raw_bytes(1, &base.into_bytes());
    });
    outer.into_bytes()
}

fn enc_graph_cell_ref(cid: i32, lbl: i32, iref: &str) -> impl FnOnce(&mut ProtoBuf) + '_ {
    move |c| {
        c.int32(1, lbl).int32(2, cid).raw_bytes(6, &enc_ref(iref));
    }
}

fn push_parented_text(pb: &mut ProtoBuf, tag: u32, idx: usize, parent: &str, lbl: i32, txt: &str, lvl: Option<i32>) {
    let self_ref = format!("#/texts/{idx}");
    let spec = TextBaseSpec { parent: Some(parent), ..TextBaseSpec::simple(&self_ref, lbl, txt) };
    pb.raw_bytes(
        7,
        &enc_wrapped_text(tag, &spec, |m| {
            if let Some(l) = lvl {
                m.int32(2, l);
            }
        }),
    );
}

fn build_heading_and_hint_doc(graph_first: bool) -> Vec<u8> {
    let mut pb = ProtoBuf::new();
    let body_order = if graph_first {
        vec!["#/key_value_items/0", "#/form_items/0", "#/texts/0", "#/texts/1", "#/groups/0", "#/field_regions/0"]
    } else {
        vec!["#/texts/0", "#/texts/1", "#/groups/0", "#/field_regions/0", "#/key_value_items/0", "#/form_items/0"]
    };
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &body_order));
    pb.raw_bytes(6, &enc_group_parent("#/groups/0", Some("#/body"), 4, 1, &["#/texts/2", "#/texts/3"]));

    for (tag, idx, parent, lbl, txt, lvl) in [
        (7u32, 0, "#/body", 25, "Reviewer", Some(1)),
        (8u32, 1, "#/body", 28, "Ada Lovelace", None),
        (7u32, 2, "#/groups/0", 25, "Approver", Some(2)),
        (8u32, 3, "#/groups/0", 28, "Grace Hopper", None),
        (6u32, 4, "#/field_items/0", 27, "Work Email", None),
        (6u32, 5, "#/field_items/0", 29, "Use corporate domain", None),
        (8u32, 6, "#/field_items/0", 28, "ada@example.com", None),
        (7u32, 7, "#/field_regions/0", 25, "Badge", Some(1)),
        (6u32, 8, "#/field_regions/0", 29, "Printed on card", None),
        (8u32, 9, "#/field_regions/0", 28, "B-409", None),
    ] {
        push_parented_text(&mut pb, tag, idx, parent, lbl, txt, lvl);
    }

    pb.msg(14, |fr| {
        fr.str_val(1, "#/field_regions/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 24);
        for r in ["#/field_items/0", "#/texts/7", "#/texts/8", "#/texts/9"] {
            fr.raw_bytes(3, &enc_ref(r));
        }
    });
    pb.msg(15, |fi| {
        fi.str_val(1, "#/field_items/0").raw_bytes(2, &enc_ref("#/field_regions/0")).int32(4, 1).int32(6, 26);
        for r in ["#/texts/4", "#/texts/5", "#/texts/6"] {
            fi.raw_bytes(3, &enc_ref(r));
        }
    });
    pb.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 13).msg(12, |g| {
            for (cid, lbl, iref) in [(0, 1, "#/texts/0"), (1, 2, "#/texts/1"), (2, 1, "#/texts/2"), (3, 2, "#/texts/3")]
            {
                g.msg(1, enc_graph_cell_ref(cid, lbl, iref));
            }
            for (s, d) in [(0, 1), (2, 3)] {
                g.msg(2, |l| {
                    l.int32(1, 1).int32(2, s).int32(3, d);
                });
            }
        });
    });
    pb.msg(11, |fm| {
        fm.str_val(1, "#/form_items/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 9).msg(12, |g| {
            g.msg(1, enc_graph_cell_ref(0, 1, "#/texts/4"));
            g.msg(1, enc_graph_cell_ref(1, 2, "#/texts/6"));
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 0).int32(3, 1);
            });
        });
    });
    pb.into_bytes()
}

#[test]
fn field_heading_level_1_and_field_hint_separated_pairs_emit_key_value_pairs() {
    for graph_first in [false, true] {
        let (doc, _) =
            seed_document(&build_heading_and_hint_doc(graph_first)).expect("FieldHeading(level>=1) and FieldHint seed");
        let src = doc.source();
        for needle in ["Ada Lovelace", "Grace Hopper", "Use corporate domain", "ada@example.com", "Printed on card"] {
            assert_eq!(src.matches(needle).count(), 1, "graph_first={graph_first} needle={needle} src={src:?}");
        }
        let kv = doc.get::<KeyValuePairs>().unwrap();
        let pairs: Vec<(&str, &str)> =
            kv.pairs().iter().map(|p| (&src[p.key.range()], &src[p.value.range()])).collect();
        assert_eq!(
            pairs,
            vec![
                ("Reviewer", "Ada Lovelace"),
                ("Approver", "Grace Hopper"),
                ("Work Email", "ada@example.com"),
                ("Badge", "B-409"),
            ]
        );
    }
}

fn build_two_col_fanout_group_and_mixed_graph_doc(graph_first: bool) -> Vec<u8> {
    let mut pb = ProtoBuf::new();
    let mut body_children = vec![
        "#/texts/0",
        "#/texts/1",
        "#/texts/2",
        "#/texts/3",
        "#/texts/4",
        "#/texts/5",
        "#/texts/6",
        "#/groups/0",
        "#/groups/1",
        "#/texts/11",
    ];
    if graph_first {
        body_children.insert(0, "#/key_value_items/0");
    } else {
        body_children.push("#/key_value_items/0");
    }
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &body_children));
    pb.raw_bytes(6, &enc_group_parent("#/groups/0", Some("#/body"), 4, 1, &["#/texts/7", "#/texts/8"]));
    pb.raw_bytes(6, &enc_group_parent("#/groups/1", Some("#/body"), 4, 1, &["#/texts/9", "#/texts/10"]));

    for (idx, parent, lbl, txt, y) in [
        (0, "#/body", 27, "KeyA", 20.0),
        (1, "#/body", 27, "KeyB", 45.0),
        (2, "#/body", 28, "ValA", 20.0),
        (3, "#/body", 28, "ValB", 45.0),
        (4, "#/body", 27, "FanKey", 70.0),
        (5, "#/body", 28, "FanVal1", 70.0),
        (6, "#/body", 28, "FanVal2", 95.0),
        (7, "#/groups/0", 17, "Billing", 120.0),
        (8, "#/groups/0", 17, "Address", 140.0),
        (9, "#/groups/1", 17, "Zurich", 120.0),
        (10, "#/groups/1", 17, "CH", 140.0),
        (11, "#/body", 27, "ExtKey", 170.0),
    ] {
        let pr = [enc_prov_charspan(Some(1), Some(&enc_bbox(10.0, y, 120.0, y + 16.0, 1)), None)];
        let self_ref = format!("#/texts/{idx}");
        let spec = TextBaseSpec { parent: Some(parent), prov: &pr, ..TextBaseSpec::simple(&self_ref, lbl, txt) };
        pb.raw_bytes(7, &enc_wrapped_text(6, &spec, |_| {}));
    }

    let inline_prov = enc_prov_charspan(Some(1), Some(&enc_bbox(140.0, 170.0, 260.0, 186.0, 1)), None);
    pb.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 13).msg(12, |g| {
            for (cid, lbl, iref) in [
                (0, 1, "#/texts/0"),
                (1, 1, "#/texts/1"),
                (2, 2, "#/texts/2"),
                (3, 2, "#/texts/3"),
                (4, 1, "#/texts/4"),
                (5, 2, "#/texts/5"),
                (6, 2, "#/texts/6"),
                (7, 1, "#/groups/0"),
                (8, 2, "#/groups/1"),
                (9, 1, "#/texts/11"),
            ] {
                g.msg(1, enc_graph_cell_ref(cid, lbl, iref));
            }
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 10).str_val(3, "InlineVal").raw_bytes(5, &inline_prov);
            });
            for (src, dst) in [(0, 2), (1, 3), (4, 5), (4, 6), (7, 8), (9, 10)] {
                g.msg(2, |l| {
                    l.int32(1, 1).int32(2, src).int32(3, dst);
                });
            }
        });
    });
    pb.into_bytes()
}

#[test]
fn graph_plan_handles_two_column_fanout_group_and_mixed_links_without_duplicating_text_or_boxes() {
    for graph_first in [false, true] {
        let (doc, locator) =
            seed_document(&build_two_col_fanout_group_and_mixed_graph_doc(graph_first)).expect("GraphPlan seeds");
        let src = doc.source();
        for once in ["KeyA", "KeyB", "ValA", "ValB", "FanVal1", "FanVal2", "Billing Address", "Zurich CH", "ExtKey"] {
            assert_eq!(src.matches(once).count(), 1, "graph_first={graph_first} once={once} src={src:?}");
        }
        assert_eq!(src.matches("FanKey").count(), 2, "1-to-2 fanout emits FanKey on each KV pair");

        let kv = doc.get::<KeyValuePairs>().unwrap();
        let pairs: Vec<(&str, &str)> =
            kv.pairs().iter().map(|p| (&src[p.key.range()], &src[p.value.range()])).collect();
        assert_eq!(
            pairs,
            vec![
                ("KeyA", "ValA"),
                ("KeyB", "ValB"),
                ("FanKey", "FanVal1"),
                ("FanKey", "FanVal2"),
                ("Billing Address", "Zurich CH"),
                ("ExtKey", "InlineVal"),
            ]
        );

        let boxes = doc.get::<LayoutBoxes>().unwrap();
        assert_eq!(boxes.spans.len(), 11, "graph_first={graph_first}");
        assert_eq!(locator.items_for_ref("#/texts/11").len(), 1);
        assert_eq!(locator.items_for_ref("#/groups/0").len(), 1);
    }
}

#[test]
fn refuses_cross_graph_data_duplicate_claims_on_unparented_items() {
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/key_value_items/0", "#/form_items/0"]));
    pb.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/0", 17, "SharedUnparented"), |_| {}));
    for (tag, self_ref, v_txt) in [(10u32, "#/key_value_items/0", "V1"), (11u32, "#/form_items/0", "V2")] {
        pb.msg(tag, |kv| {
            kv.str_val(1, self_ref).raw_bytes(2, &enc_ref("#/body")).msg(12, |g| {
                g.msg(1, enc_graph_cell_ref(0, 1, "#/texts/0"));
                g.msg(1, |c| {
                    c.int32(1, 2).int32(2, 1).str_val(3, v_txt);
                });
                g.msg(2, |l| {
                    l.int32(1, 1).int32(2, 0).int32(3, 1);
                });
            });
        });
    }
    assert_invalid(&pb.into_bytes(), "#/form_items/0", "#/texts/0");

    let mut sub = ProtoBuf::new();
    sub.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/key_value_items/0", "#/key_value_items/1"]));
    sub.raw_bytes(6, &enc_group("#/groups/0", 4, 1, &["#/texts/0"]));
    push_parented_text(&mut sub, 6, 0, "#/groups/0", 17, "Leaf", None);
    for (idx, target_ref) in [(0, "#/groups/0"), (1, "#/texts/0")] {
        sub.msg(10, |kv| {
            kv.str_val(1, &format!("#/key_value_items/{idx}")).raw_bytes(2, &enc_ref("#/body")).msg(12, |g| {
                g.msg(1, enc_graph_cell_ref(0, 1, target_ref));
            });
        });
    }
    assert_invalid(&sub.into_bytes(), "#/key_value_items/1", "#/texts/0");
}

#[test]
fn office_field_item_with_field_name_pairs_single_value_child_without_duplication() {
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/field_regions/0"]));

    let v0_prov = [enc_prov_charspan(Some(1), Some(&enc_bbox(140.0, 60.0, 260.0, 80.0, 1)), Some((0, 9)))];
    let t0_spec = TextBaseSpec {
        parent: Some("#/field_items/0"),
        prov: &v0_prov,
        ..TextBaseSpec::simple("#/texts/0", 28, "Acme Corp")
    };
    pb.raw_bytes(
        7,
        &enc_wrapped_text(8, &t0_spec, |m| {
            m.str_val(2, "text");
        }),
    );
    push_parented_text(&mut pb, 8, 1, "#/field_items/1", 28, "CH", None);
    push_parented_text(&mut pb, 6, 2, "#/field_items/2", 3, "", None);
    push_parented_text(&mut pb, 6, 3, "#/field_items/2", 29, "Attach certificate", None);

    pb.msg(14, |fr| {
        fr.str_val(1, "#/field_regions/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 24);
        for r in ["#/field_items/0", "#/field_items/1", "#/field_items/2"] {
            fr.raw_bytes(3, &enc_ref(r));
        }
    });
    pb.msg(15, |fi| {
        fi.str_val(1, "#/field_items/0")
            .raw_bytes(2, &enc_ref("#/field_regions/0"))
            .raw_bytes(3, &enc_ref("#/texts/0"))
            .int32(4, 1)
            .int32(6, 26)
            .str_val(10, "CustomerName");
    });
    pb.msg(15, |fi| {
        fi.str_val(1, "#/field_items/1")
            .raw_bytes(2, &enc_ref("#/field_regions/0"))
            .raw_bytes(3, &enc_ref("#/texts/1"))
            .int32(4, 1)
            .int32(6, 26)
            .str_val(10, "Country")
            .str_val(11, "DE")
            .str_val(11, "CH")
            .int32(12, 1);
    });
    pb.msg(15, |fi| {
        fi.str_val(1, "#/field_items/2")
            .raw_bytes(2, &enc_ref("#/field_regions/0"))
            .raw_bytes(3, &enc_ref("#/texts/2"))
            .raw_bytes(3, &enc_ref("#/texts/3"))
            .int32(4, 1)
            .int32(6, 26)
            .str_val(10, "TaxExempt");
    });

    let (doc, locator) = seed_document(&pb.into_bytes()).expect("office named FieldItems with value children seed");
    let src = doc.source();
    assert_eq!(src, "CustomerName: Acme Corp\n\nCountry: CH\n\nTaxExempt: checked\n\nAttach certificate");
    let kv = doc.get::<KeyValuePairs>().unwrap();
    let pairs: Vec<(&str, &str)> = kv.pairs().iter().map(|p| (&src[p.key.range()], &src[p.value.range()])).collect();
    assert_eq!(pairs, vec![("CustomerName", "Acme Corp"), ("Country", "CH"), ("TaxExempt", "checked")]);

    let acme_item = locator.items_for_ref("#/texts/0")[0];
    assert_eq!(&src[acme_item.span.range()], "Acme Corp");
    let boxes = doc.get::<LayoutBoxes>().unwrap();
    assert_eq!(boxes.spans.len(), 1);
    assert_eq!(&src[boxes.iter().next().unwrap().span.range()], "Acme Corp");
}

#[test]
fn whitespace_text_falls_back_to_orig_and_projects_full_charspan_layout_boxes() {
    let box_txt = [enc_prov_charspan(Some(1), Some(&enc_bbox(20.0, 30.0, 90.0, 50.0, 1)), Some((0, 4)))];
    let box_fk = [enc_prov_charspan(Some(1), Some(&enc_bbox(20.0, 60.0, 110.0, 80.0, 1)), Some((0, 9)))];
    let box_fv = [enc_prov_charspan(Some(1), Some(&enc_bbox(120.0, 60.0, 190.0, 80.0, 1)), Some((0, 4)))];
    let box_gc = enc_prov_charspan(Some(1), Some(&enc_bbox(120.0, 90.0, 190.0, 110.0, 1)), Some((0, 4)));
    let box_ref = [enc_prov_charspan(Some(1), Some(&enc_bbox(120.0, 120.0, 190.0, 140.0, 1)), Some((0, 4)))];

    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0", "#/field_regions/0", "#/key_value_items/0"]));
    pb.raw_bytes(7, &enc_orig_text(6, "#/texts/0", Some("#/body"), 17, "Ada ", "   ", &box_txt));
    pb.raw_bytes(7, &enc_orig_text(6, "#/texts/1", Some("#/field_regions/0"), 27, "Reviewer ", "   ", &box_fk));
    pb.raw_bytes(7, &enc_orig_text(8, "#/texts/2", Some("#/field_regions/0"), 28, "Ada ", " ", &box_fv));
    pb.raw_bytes(7, &enc_orig_text(6, "#/texts/3", None, 17, "Ada ", "  ", &box_ref));

    pb.msg(14, |fr| {
        fr.str_val(1, "#/field_regions/0")
            .raw_bytes(2, &enc_ref("#/body"))
            .raw_bytes(3, &enc_ref("#/texts/1"))
            .raw_bytes(3, &enc_ref("#/texts/2"))
            .int32(4, 1)
            .int32(6, 24);
    });
    pb.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 13).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 0).str_val(3, "InlineOrig");
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 1).str_val(3, " ").str_val(4, "Ada ").raw_bytes(5, &box_gc);
            });
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 2).str_val(3, "RefOrig");
            });
            g.msg(1, enc_graph_cell_ref(3, 2, "#/texts/3"));
            for (s, d) in [(0, 1), (2, 3)] {
                g.msg(2, |l| {
                    l.int32(1, 1).int32(2, s).int32(3, d);
                });
            }
        });
    });

    let (doc, _) = seed_document(&pb.into_bytes()).expect("whitespace-only text falls back to orig cleanly");
    let src = doc.source();
    assert_eq!(src, "Ada\n\nReviewer: Ada\n\nInlineOrig: Ada\n\nRefOrig: Ada");

    let kv = doc.get::<KeyValuePairs>().unwrap();
    let pairs: Vec<(&str, &str)> = kv.pairs().iter().map(|p| (&src[p.key.range()], &src[p.value.range()])).collect();
    assert_eq!(pairs, vec![("Reviewer", "Ada"), ("InlineOrig", "Ada"), ("RefOrig", "Ada")]);

    let boxes = doc.get::<LayoutBoxes>().unwrap();
    let anchored: Vec<(&str, PageBoundingBox)> = boxes.iter().map(|b| (&src[b.span.range()], b.page_box())).collect();
    assert_eq!(
        anchored,
        vec![
            ("Ada", PageBoundingBox::new(1, 20.0, 30.0, 90.0, 50.0)),
            ("Reviewer", PageBoundingBox::new(1, 20.0, 60.0, 110.0, 80.0)),
            ("Ada", PageBoundingBox::new(1, 120.0, 60.0, 190.0, 80.0)),
            ("Ada", PageBoundingBox::new(1, 120.0, 90.0, 190.0, 110.0)),
            ("Ada", PageBoundingBox::new(1, 120.0, 120.0, 190.0, 140.0)),
        ]
    );
}
