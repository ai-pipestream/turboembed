//! Regression tests for `GraphPlan` external `GraphCell` overrides (`text`,
//! `orig`, and `prov`), recursive `claim_target_boxes` across overlapping
//! `Group` and child `Text` references, and unparented `CodeItem` captions and
//! footnotes across `GraphCell.item_ref`, `TableItem` `TableCell.ref`, and
//! `PictureItem.tabular_chart` `TableCell.ref`.

use turbo_analysis_layers::{Block, KeyValuePairs, LayoutBoxes, PageBoundingBox, Structure};
use turbo_structure::pipestream::seed_document;

use crate::wire_enc::{
    CellSpec, ProtoBuf, TextBaseSpec, enc_bbox, enc_cell, enc_group, enc_group_parent, enc_prov_charspan, enc_ref,
    enc_wrapped_text,
};

struct CodeSpec<'a> {
    self_ref: &'a str,
    parent: Option<&'a str>,
    code: &'a str,
    captions: &'a [&'a str],
    footnotes: &'a [&'a str],
}

fn enc_code_full(spec: &CodeSpec<'_>) -> Vec<u8> {
    let mut outer = ProtoBuf::new();
    outer.msg(4, |c| {
        c.str_val(1, spec.self_ref);
        if let Some(p) = spec.parent {
            c.raw_bytes(2, &enc_ref(p));
        }
        c.int32(4, 1).int32(6, 5).str_val(8, spec.code).str_val(9, spec.code).str_val(19, "sql");
        for cap in spec.captions {
            c.raw_bytes(14, &enc_ref(cap));
        }
        for foot in spec.footnotes {
            c.raw_bytes(16, &enc_ref(foot));
        }
    });
    outer.into_bytes()
}

fn push_body_kv_leaves(pb: &mut ProtoBuf) {
    let b_k2 = [enc_prov_charspan(Some(1), Some(&enc_bbox(10.0, 50.0, 90.0, 68.0, 1)), None)];
    let b_v2 = [enc_prov_charspan(Some(1), Some(&enc_bbox(100.0, 50.0, 190.0, 68.0, 1)), None)];
    let b_k3 = [enc_prov_charspan(Some(1), Some(&enc_bbox(10.0, 80.0, 90.0, 98.0, 1)), None)];
    let b_v3 = [enc_prov_charspan(Some(1), Some(&enc_bbox(100.0, 80.0, 190.0, 98.0, 1)), None)];

    let t0 = TextBaseSpec { parent: Some("#/body"), ..TextBaseSpec::simple("#/texts/0", 27, "Customer") };
    pb.raw_bytes(7, &enc_wrapped_text(6, &t0, |_| {}));

    let mut t1_base = ProtoBuf::new();
    t1_base.str_val(1, "#/texts/1").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 28);
    let mut t1_outer = ProtoBuf::new();
    t1_outer.msg(8, |inner| {
        inner.raw_bytes(1, &t1_base.into_bytes()).str_val(2, "text");
    });
    pb.raw_bytes(7, &t1_outer.into_bytes());

    let t2 = TextBaseSpec { parent: Some("#/body"), prov: &b_k2, ..TextBaseSpec::simple("#/texts/2", 27, "RawKey") };
    pb.raw_bytes(7, &enc_wrapped_text(6, &t2, |_| {}));
    let t3 = TextBaseSpec { parent: Some("#/body"), prov: &b_v2, ..TextBaseSpec::simple("#/texts/3", 28, "Zurich") };
    pb.raw_bytes(7, &enc_wrapped_text(8, &t3, |m| _ = m.str_val(2, "text")));

    let t4 = TextBaseSpec { parent: Some("#/body"), prov: &b_k3, ..TextBaseSpec::simple("#/texts/4", 27, "Account") };
    pb.raw_bytes(7, &enc_wrapped_text(6, &t4, |_| {}));
    let t5 = TextBaseSpec { parent: Some("#/body"), prov: &b_v3, ..TextBaseSpec::simple("#/texts/5", 28, "0CR-99") };
    pb.raw_bytes(7, &enc_wrapped_text(8, &t5, |m| _ = m.str_val(2, "text")));

    let t6 = TextBaseSpec { parent: Some("#/body"), ..TextBaseSpec::simple("#/texts/6", 27, "Currency") };
    pb.raw_bytes(7, &enc_wrapped_text(6, &t6, |_| {}));
    let t7 = TextBaseSpec { parent: Some("#/body"), ..TextBaseSpec::simple("#/texts/7", 28, "CHF") };
    pb.raw_bytes(7, &enc_wrapped_text(8, &t7, |m| _ = m.str_val(2, "text")));
}

fn build_graph_override_doc(graph_first: bool) -> Vec<u8> {
    let mut pb = ProtoBuf::new();
    let mut body =
        vec!["#/texts/0", "#/texts/1", "#/texts/2", "#/texts/3", "#/texts/4", "#/texts/5", "#/texts/6", "#/texts/7"];
    if graph_first {
        body.insert(0, "#/key_value_items/0");
    } else {
        body.push("#/key_value_items/0");
    }
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, &body));
    push_body_kv_leaves(&mut pb);

    let box_k1 = enc_prov_charspan(Some(1), Some(&enc_bbox(10.0, 20.0, 90.0, 38.0, 1)), None);
    let box_v1 = enc_prov_charspan(Some(1), Some(&enc_bbox(100.0, 20.0, 210.0, 38.0, 1)), None);
    let box_v4 = enc_prov_charspan(Some(1), Some(&enc_bbox(100.0, 110.0, 160.0, 128.0, 1)), None);

    pb.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 13).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1)
                    .int32(2, 0)
                    .str_val(3, "Customer")
                    .raw_bytes(5, &box_k1)
                    .raw_bytes(6, &enc_ref("#/texts/0"));
            });
            g.msg(1, |c| {
                c.int32(1, 2)
                    .int32(2, 1)
                    .str_val(3, "Acme Corp")
                    .raw_bytes(5, &box_v1)
                    .raw_bytes(6, &enc_ref("#/texts/1"));
            });
            g.msg(1, |c| {
                c.int32(1, 1)
                    .int32(2, 2)
                    .str_val(3, "   ")
                    .str_val(4, "Billing City")
                    .raw_bytes(6, &enc_ref("#/texts/2"));
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 3).raw_bytes(6, &enc_ref("#/texts/3"));
            });
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 4).raw_bytes(6, &enc_ref("#/texts/4"));
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 5).str_val(3, "ACC-99").raw_bytes(6, &enc_ref("#/texts/5"));
            });
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 6).raw_bytes(6, &enc_ref("#/texts/6"));
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 7).raw_bytes(5, &box_v4).raw_bytes(6, &enc_ref("#/texts/7"));
            });
            for (s, d) in [(0, 1), (2, 3), (4, 5), (6, 7)] {
                g.msg(2, |l| {
                    l.int32(1, 1).int32(2, s).int32(3, d);
                });
            }
        });
    });
    pb.into_bytes()
}

#[test]
fn graph_cell_overrides_on_paired_body_leaves_emit_overridden_text_and_boxes_without_duplicates() {
    for graph_first in [false, true] {
        let (doc, locator) =
            seed_document(&build_graph_override_doc(graph_first)).expect("GraphCell overrides seed cleanly");
        let src = doc.source();
        assert!(!src.contains("RawKey"), "stale target key leaked: {src:?}");
        assert!(!src.contains("0CR-99"), "stale target value leaked: {src:?}");
        for needle in ["Customer", "Acme Corp", "Billing City", "Zurich", "Account", "ACC-99", "Currency", "CHF"] {
            assert_eq!(src.matches(needle).count(), 1, "graph_first={graph_first} needle={needle} src={src:?}");
        }

        let kv = doc.get::<KeyValuePairs>().unwrap();
        let pairs: Vec<(&str, &str)> =
            kv.pairs().iter().map(|p| (&src[p.key.range()], &src[p.value.range()])).collect();
        assert_eq!(
            pairs,
            vec![("Customer", "Acme Corp"), ("Billing City", "Zurich"), ("Account", "ACC-99"), ("Currency", "CHF"),]
        );

        let boxes = doc.get::<LayoutBoxes>().unwrap();
        let anchored: Vec<(&str, PageBoundingBox)> =
            boxes.iter().map(|b| (&src[b.span.range()], b.page_box())).collect();
        assert_eq!(
            anchored,
            vec![
                ("Customer", PageBoundingBox::new(1, 10.0, 20.0, 90.0, 38.0)),
                ("Acme Corp", PageBoundingBox::new(1, 100.0, 20.0, 210.0, 38.0)),
                ("Billing City", PageBoundingBox::new(1, 10.0, 50.0, 90.0, 68.0)),
                ("Zurich", PageBoundingBox::new(1, 100.0, 50.0, 190.0, 68.0)),
                ("Account", PageBoundingBox::new(1, 10.0, 80.0, 90.0, 98.0)),
                ("ACC-99", PageBoundingBox::new(1, 100.0, 80.0, 190.0, 98.0)),
                ("CHF", PageBoundingBox::new(1, 100.0, 110.0, 160.0, 128.0)),
            ]
        );
        assert_eq!(locator.items_for_ref("#/texts/1").len(), 1);
        assert_eq!(&src[locator.items_for_ref("#/texts/1")[0].span.range()], "Acme Corp");
    }
}

fn build_overlapping_group_and_child_doc(body_order: &[&str], two_children: bool) -> Vec<u8> {
    let grp_children: &[&str] = if two_children { &["#/texts/0", "#/texts/1"] } else { &["#/texts/0"] };
    let p0 = [enc_prov_charspan(Some(1), Some(&enc_bbox(20.0, 30.0, 100.0, 48.0, 1)), None)];
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group("#/body", 0, 1, body_order));
    pb.raw_bytes(6, &enc_group_parent("#/groups/0", Some("#/body"), 4, 1, grp_children));

    let mut c0 = ProtoBuf::new();
    c0.msg(4, |c| {
        c.str_val(1, "#/texts/0")
            .raw_bytes(2, &enc_ref("#/groups/0"))
            .int32(4, 1)
            .int32(6, 5)
            .raw_bytes(7, &p0[0])
            .str_val(8, "let alpha = 1;")
            .str_val(9, "let alpha = 1;")
            .raw_bytes(16, &enc_ref(if two_children { "#/texts/2" } else { "#/texts/1" }))
            .str_val(19, "rust");
    });
    pb.raw_bytes(7, &c0.into_bytes());

    if two_children {
        let p1 = [enc_prov_charspan(Some(1), Some(&enc_bbox(20.0, 52.0, 100.0, 70.0, 1)), None)];
        let t1 =
            TextBaseSpec { parent: Some("#/groups/0"), prov: &p1, ..TextBaseSpec::simple("#/texts/1", 17, "beta") };
        pb.raw_bytes(7, &enc_wrapped_text(6, &t1, |_| {}));
        let note = TextBaseSpec { parent: Some("#/texts/0"), ..TextBaseSpec::simple("#/texts/2", 8, "Alpha footnote") };
        pb.raw_bytes(7, &enc_wrapped_text(6, &note, |_| {}));
    } else {
        let note = TextBaseSpec { parent: Some("#/texts/0"), ..TextBaseSpec::simple("#/texts/1", 8, "Alpha footnote") };
        pb.raw_bytes(7, &enc_wrapped_text(6, &note, |_| {}));
    }

    pb.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 13).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 0).raw_bytes(6, &enc_ref("#/groups/0"));
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 1).str_val(3, "GroupScope");
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 0).int32(3, 1);
            });
        });
    });
    pb.msg(11, |fm| {
        fm.str_val(1, "#/form_items/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 9).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 0).raw_bytes(6, &enc_ref("#/texts/0"));
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 1).str_val(3, "LeafScope");
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 0).int32(3, 1);
            });
        });
    });
    pb.into_bytes()
}

#[test]
fn overlapping_group_and_child_text_across_graphs_emit_each_layout_box_once_in_either_order() {
    for order in [
        ["#/groups/0", "#/key_value_items/0", "#/form_items/0"],
        ["#/groups/0", "#/form_items/0", "#/key_value_items/0"],
        ["#/form_items/0", "#/key_value_items/0", "#/groups/0"],
        ["#/key_value_items/0", "#/groups/0", "#/form_items/0"],
    ] {
        let (doc, _) =
            seed_document(&build_overlapping_group_and_child_doc(&order, false)).expect("single-child overlap seeds");
        let src = doc.source();
        assert_eq!(src.matches("Alpha footnote").count(), 1, "order={order:?} src={src:?}");
        let boxes = doc.get::<LayoutBoxes>().unwrap();
        assert_eq!(boxes.spans.len(), 1, "order={order:?} must emit bbox0 once");
        assert_eq!(boxes.iter().next().unwrap().page_box(), PageBoundingBox::new(1, 20.0, 30.0, 100.0, 48.0));

        let (doc2, _) =
            seed_document(&build_overlapping_group_and_child_doc(&order, true)).expect("two-child overlap seeds");
        let boxes2 = doc2.get::<LayoutBoxes>().unwrap();
        let kv_pos = order.iter().position(|&r| r == "#/key_value_items/0").unwrap();
        let fm_pos = order.iter().position(|&r| r == "#/form_items/0").unwrap();
        if kv_pos < fm_pos {
            assert_eq!(boxes2.spans.len(), 1, "group first unions both boxes once");
            assert_eq!(boxes2.iter().next().unwrap().page_box(), PageBoundingBox::new(1, 20.0, 30.0, 100.0, 70.0));
        } else {
            assert_eq!(boxes2.spans.len(), 2, "leaf first emits leaf box then unclaimed sibling box");
            let emitted: Vec<PageBoundingBox> = boxes2.iter().map(|b| b.page_box()).collect();
            assert_eq!(
                emitted,
                vec![
                    PageBoundingBox::new(1, 20.0, 30.0, 100.0, 48.0),
                    PageBoundingBox::new(1, 20.0, 52.0, 100.0, 70.0),
                ]
            );
        }
    }
}

fn append_unparented_code_arenas(pb: &mut ProtoBuf) {
    for spec in [
        CodeSpec {
            self_ref: "#/texts/0",
            parent: Some("#/key_value_items/0"),
            code: "SELECT 1;",
            captions: &["#/texts/1"],
            footnotes: &["#/texts/2"],
        },
        CodeSpec {
            self_ref: "#/texts/3",
            parent: Some("#/groups/0"),
            code: "SELECT 2;",
            captions: &[],
            footnotes: &["#/texts/4", "#/groups/2"],
        },
        CodeSpec {
            self_ref: "#/texts/5",
            parent: Some("#/tables/0"),
            code: "SELECT 3;",
            captions: &["#/texts/6"],
            footnotes: &["#/texts/7"],
        },
        CodeSpec {
            self_ref: "#/texts/8",
            parent: Some("#/groups/1"),
            code: "SELECT 4;",
            captions: &[],
            footnotes: &["#/texts/9"],
        },
        CodeSpec {
            self_ref: "#/texts/10",
            parent: Some("#/pictures/0"),
            code: "SELECT 5;",
            captions: &["#/texts/11"],
            footnotes: &["#/texts/12"],
        },
    ] {
        pb.raw_bytes(7, &enc_code_full(&spec));
        for &(idx, parent, lbl, txt) in match spec.self_ref {
            "#/texts/0" => {
                &[(1usize, "#/texts/0", 1, "Listing 1: KV code"), (2, "#/texts/0", 8, "KV code footnote")][..]
            }
            "#/texts/3" => &[(4, "#/texts/3", 8, "Form group code footnote")][..],
            "#/texts/5" => {
                &[(6, "#/texts/5", 1, "Listing 2: Table code"), (7, "#/texts/5", 8, "Table code footnote")][..]
            }
            "#/texts/8" => &[(9, "#/texts/8", 8, "Unplaced group code footnote")][..],
            "#/texts/10" => {
                &[(11, "#/texts/10", 1, "Listing 3: Chart code"), (12, "#/texts/10", 8, "Chart code footnote")][..]
            }
            _ => &[][..],
        } {
            let sref = format!("#/texts/{idx}");
            let ts = TextBaseSpec { parent: Some(parent), ..TextBaseSpec::simple(&sref, lbl, txt) };
            pb.raw_bytes(7, &enc_wrapped_text(6, &ts, |_| {}));
        }
    }
    let fk = TextBaseSpec { parent: Some("#/groups/2"), ..TextBaseSpec::simple("#/texts/13", 27, "AuditKey") };
    pb.raw_bytes(7, &enc_wrapped_text(6, &fk, |_| {}));
    let fv = TextBaseSpec { parent: Some("#/groups/2"), ..TextBaseSpec::simple("#/texts/14", 28, "AuditVal") };
    pb.raw_bytes(7, &enc_wrapped_text(8, &fv, |m| _ = m.str_val(2, "text")));
}

#[test]
fn unparented_code_item_attachments_walk_across_graph_table_and_picture_chart_cell_refs() {
    let mut pb = ProtoBuf::new();
    pb.raw_bytes(
        5,
        &enc_group("#/body", 0, 1, &["#/key_value_items/0", "#/form_items/0", "#/tables/0", "#/pictures/0"]),
    );
    pb.raw_bytes(6, &enc_group_parent("#/groups/0", Some("#/form_items/0"), 4, 1, &["#/texts/3"]));
    pb.raw_bytes(6, &enc_group_parent("#/groups/1", Some("#/tables/0"), 4, 1, &["#/texts/8"]));
    pb.raw_bytes(6, &enc_group_parent("#/groups/2", Some("#/texts/3"), 8, 1, &["#/texts/13", "#/texts/14"]));
    append_unparented_code_arenas(&mut pb);

    pb.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 13).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 0).str_val(3, "QueryA");
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 1).raw_bytes(6, &enc_ref("#/texts/0"));
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 0).int32(3, 1);
            });
        });
    });
    pb.msg(11, |fm| {
        fm.str_val(1, "#/form_items/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 9).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 0).raw_bytes(6, &enc_ref("#/groups/0"));
            });
        });
    });
    pb.msg(9, |tbl| {
        tbl.str_val(1, "#/tables/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 21).msg(12, |d| {
            d.int32(2, 1).int32(3, 2);
            d.raw_bytes(1, &enc_cell(&CellSpec::new(0, 0, 1, 1, "SQL", true, false, 1)));
            d.raw_bytes(
                1,
                &enc_cell(&CellSpec { ref_item: Some("#/texts/5"), ..CellSpec::new(0, 1, 1, 1, "", false, false, 1) }),
            );
            d.raw_bytes(
                12,
                &enc_cell(&CellSpec { ref_item: Some("#/groups/1"), ..CellSpec::new(0, 0, 0, 0, "", false, false, 0) }),
            );
        });
    });
    pb.msg(8, |pic| {
        pic.str_val(1, "#/pictures/0").raw_bytes(2, &enc_ref("#/body")).int32(4, 1).int32(6, 2).msg(5, |meta| {
            meta.msg(5, |tc| {
                tc.str_val(3, "Query Chart").msg(4, |td| {
                    td.int32(2, 1).int32(3, 2);
                    td.raw_bytes(1, &enc_cell(&CellSpec::new(0, 0, 1, 1, "Expr", true, false, 1)));
                    td.raw_bytes(
                        1,
                        &enc_cell(&CellSpec {
                            ref_item: Some("#/texts/10"),
                            ..CellSpec::new(0, 1, 1, 1, "", false, false, 1)
                        }),
                    );
                });
            });
        });
    });

    let (doc, _) = seed_document(&pb.into_bytes()).expect("all unparented CodeItem cell-ref attachments visited");
    let src = doc.source();
    for expected in [
        "SELECT 1;",
        "Listing 1: KV code",
        "KV code footnote",
        "SELECT 2;",
        "Form group code footnote",
        "SELECT 3;",
        "Listing 2: Table code",
        "Table code footnote",
        "SELECT 4;",
        "Unplaced group code footnote",
        "SELECT 5;",
        "Listing 3: Chart code",
        "Chart code footnote",
    ] {
        assert_eq!(src.matches(expected).count(), 1, "missing or duplicated {expected:?} in {src:?}");
    }
    let st = doc.get::<Structure>().unwrap();
    assert_eq!(st.kind.iter().filter(|&&k| k == Block::Caption).count(), 4);
    assert_eq!(st.kind.iter().filter(|&&k| k == Block::Footnote).count(), 5);
    let kv = doc.get::<KeyValuePairs>().unwrap();
    let pairs: Vec<(&str, &str)> = kv.pairs().iter().map(|p| (&src[p.key.range()], &src[p.value.range()])).collect();
    assert_eq!(pairs, vec![("QueryA", "SELECT 1;"), ("AuditKey", "AuditVal")]);
}
